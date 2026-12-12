"""R131 paired prediction of the end difference previously lost to row leveling."""
from pathlib import Path
import sys,shutil,time,itertools
from collections import defaultdict
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'feedback_transfer'))
from feedback_transfer import integral
from sources import read,sha,csvread,csvwrite,original_records,public_records,RAW,INDEX,MANIFEST,COHORT
from run_control import atomic_write

FOLD='79186d6de9d82f7d3922387a98b2ccda2ffbeefbc80e32caf3bdda29cd668dc2'
VER='7de73d7b0bb4308b991635b8319ebb284f37c7bbb1e05a4dd7f98545e77c8a89'
METHODS=['zero','carry','single','pair','offset','pure','wrong_row']
def qc(y):return y-y.mean(1,keepdims=True)
def lx(y):
 t=np.linspace(-.5,.5,y.shape[1])
 return (y@t)/(t@t)
def operators(e,g,p,c):
 f,b=e
 whole=qc(g*integral(f-b)+p*(f+b))*.5
 pure=qc(c*integral(f-b))*.5
 one=[qc(s*g*integral(x)+p*x) for x,s in zip(e,[1,-1])]
 return whole,pure,one
def estimate(E,H,block,coeff):
 m,n=H[0].shape
 train=slice(block*m//2,(block+1)*m//2)
 test=slice((1-block)*m//2,(2-block)*m//2)
 g,p,c=coeff
 T=qc((H[0]+H[1])*.5)
 y=lx(T)
 x=np.linspace(-.5,.5,n)
 whole,pure,one=operators(E,g,p,c)
 slope=lx(whole)
 bias=np.mean(y[train]-slope[train])
 offsets=np.array([np.mean(y[train]-lx(a[train])) for a in one])
 chosen=int(np.argmin([np.sum((y[train]-lx(a[train])-h)**2) for a,h in zip(one,offsets)]))
 W=whole[test]
 no_slope=W-slope[test,None]*x
 candidate=dict(zero=no_slope,carry=no_slope+y[train].mean()*x,
     single=one[chosen][test]+offsets[chosen]*x,pair=W,offset=W+bias*x,pure=pure[test],
     wrong_row=np.roll(W,m//4,axis=0))
 assert list(candidate)==METHODS
 d=dict(train_block=block,I_pixel=g,P=p,pure_pixel=c,offset_nm=bias,single_dir=chosen,
        single_offset_nm=offsets[chosen],train_mean_nm=y[train].mean(),n_rows=m//2,n_col=n,
        ends_power=np.sum(y[test]**2),row_power=np.sum(T[test]**2),line_power=np.sum(y[test]**2)*(x@x))
 for name,a in candidate.items():
  d['ends_'+name]=np.sum((y[test]-lx(a))**2)
  d['row_'+name]=np.sum((T[test]-a)**2)
 return d
def scan(info,parts):
 total=lambda k:sum(a[k] for a in parts)
 P=total('row_power');S=total('ends_power');N=total('n_rows')
 assert P>0 and S>0
 r=dict(**info,n_lines=N,n_col=parts[0]['n_col'],line_fraction=total('line_power')/P,
      slope_rms_nm=np.sqrt(S/N),row_rms_nm=np.sqrt(P/(N*parts[0]['n_col'])))
 for name in METHODS:
  r['slope_'+name]=np.sqrt(total('ends_'+name)/N)
  r['rmse_'+name]=np.sqrt(total('row_'+name)/(N*r['n_col']))
  r['err_'+name]=np.sqrt(total('row_'+name)/P)
 return r
def stats(scans):
 out=[]
 for d,m,y,u in sorted(set((a['dataset'],a['mode'],a['height'],a['unit']) for a in scans)):
  q=[a for a in scans if (a['dataset'],a['mode'],a['height'],a['unit'])==(d,m,y,u)]
  a=dict(dataset=d,mode=m,height=y,unit=u,n=len(q))
  for k in q[0]:
   if k.startswith(('slope_','rmse_','err_')) or k in ['row_rms_nm','line_fraction']:
    a[k]=np.median([v[k] for v in q])
  for method,comp in [('pair',['zero','carry']),('offset',['zero','carry','single'])]:
   wins=[]
   for k in comp:
    b=np.median([v['slope_'+k]-v['slope_'+method] for v in q])
    a[method+'_over_'+k]=b
    wins.append(b>0)
   a['pass_'+method]=all(wins)
  out.append(a)
 return out
def controls():
 rng=np.random.default_rng(131)
 n=44;w=75
 x=np.arange(w)
 E=tuple(rng.normal(size=(2,n,w)))
 g,p=1.25,-2.5
 t=rng.normal(size=(n,1));drift=rng.normal(size=(n,1))
 def run(d):
  H=tuple(z*p+s*g*(integral(z)-(t+s*d)*x)+rng.normal(size=(n,1)) for z,s in zip(E,[1,-1]))
  return H,estimate(E,H,0,(g,p,g))
 h,a=run(0.)
 v,b=run(2.)
 u,c=run(drift)
 assert a['ends_pair']<1.e-18 and b['ends_pair']>100 and b['ends_offset']<1.e-18
 assert c['ends_offset']>1 and np.allclose(lx((u[0]+u[1]-h[0]-h[1])/2),-g*drift[:,0]*(w-1))
 return dict(common=a['ends_pair'],fixed_raw=b['ends_pair'],fixed_calibrated=b['ends_offset'],arbitrary=c['ends_offset'])
def main(z,manifest,mirror,out):
 t0=time.monotonic();prior=out.parent/'round-130'
 shutil.copyfile(BASE/'protocol.md',out/'protocol.md')
 assert sha(prior/'verification.json')==VER and sha(prior/'folds.csv')==FOLD
 assert read(prior/'verification.json')['result_sha256']==sha(prior/'results.json')
 assert all(sha(BASE.parent/'feedback_transfer'/n)==h for n,h in read(prior/'results.json')['source_code_sha256'].items())
 old=out.parent/'round-33'/'complete_feedback_sources.csv'
 archived={r['scan']:r for r in csvread(old)}
 co=defaultdict(list)
 for a in csvread(prior/'folds.csv'):
  assert int(a['retrace_file_reversed'])==0
  co[(a['scan'],a['height'],int(a['train_block']))].append([float(a[s]) for s in ('I_gain_pixel','P_gain','pure_I_gain_pixel')])
 assert len(co)==338 and set(map(len,co.values()))=={2}
 tst=controls()
 folds=[];scans=[]
 for j,(info,E,Y) in enumerate(itertools.chain(original_records(z,manifest,old),public_records(mirror,'external_development')),1):
  for chan,H in Y.items():
   ids=dict(**info,height=chan,leveling=archived.get(info['scan'],{}).get('height_leveling','public'))
   parts=[estimate(E,H,k,np.mean(co.pop((info['scan'],chan,k)),axis=0)) for k in (0,1)]
   folds.extend([dict(**ids,**p) for p in parts])
   scans.append(scan(ids,parts))
  if j%15==0 or j==145:atomic_write(out/'checkpoint.json',dict(n=j,channels=len(scans),elapsed_s=time.monotonic()-t0))
 assert not co and len(scans)==169 and len(folds)==338 and j==145
 units=stats(scans)
 for k,v in [('folds',folds),('scans',scans),('units',units)]:csvwrite(out/(k+'.csv'),v)
 ext=[a for a in units if a['dataset']!='flt' and a['height']!='Z-Axis']
 assert len(ext)==5
 primary={k:all(a['pass_'+k] for a in ext) for k in ('pair','offset')}
 r=dict(round=131,program_sha256=sha(__file__),protocol_sha256=sha(BASE/'protocol.md'),theory_sha256=sha(BASE/'theory.md'),
    raw_sha256=RAW,cohort_sha256=COHORT,public_index_sha256=INDEX,manifest_sha256=MANIFEST,
    verification_130=VER,folds_130=FOLD,controls=tst,scans=j,technical_channels=len(scans),technical_folds=len(folds),external=ext,decisions=primary,
    proof_files_sha256={f.name:sha(f) for f in out.iterdir() if f.suffix=='.csv' or f.name=='checkpoint.json'},elapsed_s=time.monotonic()-t0)
 atomic_write(out/'results.json',r)
if __name__=='__main__':
 if sys.argv[1]=='--test':print(controls())
 else:main(*map(Path,sys.argv[1:]))
