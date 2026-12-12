"""Cross-direction prediction of recorded heights with a controller law and matched baselines."""
from pathlib import Path
from collections import Counter
import itertools, sys, time, shutil
import numpy as np
from sources import *
from history import audit
from run_control import atomic_write
METHODS=['zero','instant','fir9','unsigned','shuffle','integral','signed','copy']
MAIN=METHODS[:5]
def affine(x):
 t=np.linspace(-1.,1.,x.shape[-1])
 return x-x.mean(axis=1,keepdims=True)-((x@t)/(t@t))[:,None]*t
def integral(e):
 return np.cumsum(np.column_stack((np.zeros(len(e)),(e[:,1:]+e[:,:-1])*.5)),axis=1)
def fit(X,Y):
 A=np.stack([x.ravel() for x in X],axis=1)
 scale=np.linalg.norm(A,axis=0);scale[scale==0]=1
 A/=scale
 w,_,rank,s=np.linalg.lstsq(A,Y.ravel(),rcond=None)
 return w/scale,int(rank),s[-1]
def fir(e,s):
 a=np.pad(e,((0,0),(4,4)),mode='reflect')
 return [affine(a[:,4+s*j:4+s*j+e.shape[1]]) for j in range(-4,5)]
def orient(Y,train):
 a,b=[affine(x[train]) for x in Y]
 return int(np.sum(a*b[:,::-1])>np.sum(a*b))
def evaluate(info,E,Y,chan):
 n,w=Y[0].shape
 assert all(x.shape==(n,w) for x in (*E,*Y)) and n%2==0
 rows=[]
 for block in [0,1]:
  train=slice(block*n//2,(block+1)*n//2)
  test=slice((1-block)*n//2,(2-block)*n//2)
  flip=orient(Y,train)
  def aligned(seq,j,s):return seq[j][s,::-1] if j and flip else seq[j][s]
  for i in (0,1):
   j=1-i; s=1-2*i
   e,f=aligned(E,i,train),aligned(E,j,test)
   h,y=affine(aligned(Y,i,train)),affine(aligned(Y,j,test))
   u,v=affine(e),affine(f)
   a,b=s*affine(integral(e)),-s*affine(integral(f))
   g,r,sv=fit([a,u],h)
   k,_,_=fit([a],h)
   z,_,_=fit([u],h)
   pred=g[0]*b+g[1]*v
   W,_,_=fit(fir(e,s),h)
   out=dict(zero=np.zeros_like(y),instant=z[0]*v,integral=k[0]*b,signed=pred,unsigned=-g[0]*b+g[1]*v,
            shuffle=np.roll(pred,len(y)//2,axis=0),copy=affine(aligned(Y,i,test)),fir9=sum(c*x for c,x in zip(W,fir(f,-s))))
   assert set(out)==set(METHODS)
   t=aligned(Y,j,test)
   sse={m:float(((out[m]-y)**2).sum()) for m in METHODS}
   rows.append(dict(**info,height=chan,train_block=block,train_direction=i,retrace_file_reversed=flip,n_pixels=y.size,
         target_energy=float((y*y).sum()),centered_energy=float(np.sum((t-t.mean())**2)),pi_rank=r,min_scaled_sv=float(sv),
         I_gain_pixel=g[0],P_gain=g[1],gain_second=g[0]*info['rate_hz'],pure_I_gain_pixel=k[0],**{'sse_'+m:q for m,q in sse.items()}))
 return rows
def summarise(rows):
 ids=('dataset','mode','scan','unit','day','size_um','rate_hz','signal_unit','duplicate_amplitude','height')
 a=[]
 for key,folds in itertools.groupby(rows,lambda r:tuple(r[k] for k in ids)):
  v=list(folds);assert len(v)==4
  power=sum(x['target_energy'] for x in v)
  assert power>0
  base=power/sum(x['n_pixels'] for x in v)
  a.append({**dict(zip(ids,key)),'rms_nm':np.sqrt(base),'retained_power':power/sum(x['centered_energy'] for x in v),
       'file_reversed':sum(x['retrace_file_reversed'] for x in v),'gain_second':float(np.median([x['gain_second'] for x in v])),
       **{m:np.sqrt(sum(x['sse_'+m] for x in v)/power) for m in METHODS}})
 return a
def summaries(A):
 keys=sorted(set((q['dataset'],q['mode'],q['height']) for q in A))
 out=[]
 for name,mode,y in keys:
  v=[q for q in A if (q['dataset'],q['mode'],q['height'])==(name,mode,y)]
  for unit in sorted(set(q['unit'] for q in v)):
   g=[q for q in v if q['unit']==unit]
   med=lambda fn:float(np.median([fn(q) for q in g]))
   row=dict(dataset=name,mode=mode,height=y,unit=unit,n=len(g),error_nm=med(lambda q:q['rms_nm']*q['signed']),
          **{m:med(lambda q:q[m]) for m in METHODS},**{'advantage_'+m:med(lambda q:q[m]-q['signed']) for m in METHODS if m!='signed'})
   row['passes_controls']=all(row['advantage_'+m]>0 for m in MAIN)
   out.append(row)
 return out
def controls():
 rng=np.random.default_rng(130)
 a,b=rng.normal(size=(2,48,64));x=np.linspace(-1,1,64)
 line=lambda :rng.normal(size=(48,2))@np.array([np.ones_like(x),x])
 f=affine(a)
 # Common shape, reversed error, exact signed integration.
 Y=(3*integral(f)+line(),3*integral(f)+line())
 info={'rate_hz':10.}
 t=evaluate(info,(f,-f),Y,'test')
 v=evaluate(info,(a,a),(a+line(),a+line()),'test')
 q=evaluate(info,(a,b),tuple(rng.normal(size=a.shape) for _ in range(2)),'test')
 r=lambda a,m:np.sqrt(sum(x['sse_'+m] for x in a)/sum(x['target_energy'] for x in a))
 assert r(t,'signed')<1.e-11 and r(t,'unsigned')>1.99 and r(v,'instant')<1.e-11 and r(q,'signed')>.90
 return dict(signed=r(t,'signed'),wrong_sign=r(t,'unsigned'),instant=r(v,'instant'),unrelated=r(q,'signed'))
def run(z,prep,folder,output):
 t0=time.monotonic()
 root=output.parent
 old=root/'round-33'/'complete_feedback_sources.csv'
 shutil.copyfile(HERE/'protocol.md',output/'protocol.md')
 assert read(root/'round-129'/'verification.json')['count_interval']==[46,50]
 pre=audit(root,z,prep,output)
 controls0=controls()
 assert all(sha(folder/str(r['id']))==r['sha256'] for r in indexed())
 all_folds=[]
 for ix,(info,e,Y) in enumerate(itertools.chain(original_records(z,prep,old),public_records(folder,'external_development')),1):
  for chan,height in Y.items():
   all_folds.extend(evaluate(info,e,height,chan))
  if ix%12==0 or ix==145:
   atomic_write(output/'checkpoint.json',dict(scans=ix,last_scan=info['scan'],folds=len(all_folds),elapsed=time.monotonic()-t0))
 scans=summarise(all_folds)
 units=summaries(scans)
 assert len(scans)==169 and len(all_folds)==676 and len(set(a['scan'] for a in scans))==145
 tests=[a for a in units if a['dataset']!='flt' and a['height']!='Z-Axis']
 assert len(tests)==5
 for data,name in [(all_folds,'folds'),(scans,'scans'),(units,'units')]:csvwrite(output/(name+'.csv'),data)
 d=dict(round=130,historical=pre,cohort_sha256=COHORT,manifest_sha256=MANIFEST,raw_archive_sha256=RAW,public_index_sha256=INDEX,
    source_code_sha256={p.name:sha(p) for p in sorted(HERE.glob('*')) if p.is_file() and not p.name.startswith('verify')},
    program_sha256=sha(__file__),protocol_sha256=sha(output/'protocol.md'),historical_replays=109,new_public_files=36,
    public_reserve=37,measurements_acquired_by_us=0,per_scan_rows=len(scans),technical_fold_rows=len(all_folds),
    external_primary=tests,primary_supported=all(a['passes_controls'] for a in tests),controls=controls0,wall_s=time.monotonic()-t0,
    proof_files_sha256={p.name:sha(p) for p in sorted(output.glob('*')) if p.suffix=='.csv' or p.name=='checkpoint.json'})
 atomic_write(output/'results.json',d)
if __name__=='__main__':
 if sys.argv[1]=='--test':print(controls())
 else:run(*map(Path,sys.argv[1:]))
