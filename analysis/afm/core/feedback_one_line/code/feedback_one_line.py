"""R132 predict a paired height export with one labelled line and paired feedback channels."""
from pathlib import Path
import itertools,time,sys,shutil
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'feedback_transfer'),str(HERE.parent/'feedback_paired_slope')]
from sources import read,sha,original_records,public_records,csvread,csvwrite,RAW,INDEX,MANIFEST,COHORT
from feedback_transfer import integral,fit,affine
from feedback_paired_slope import qc,lx
from run_control import atomic_write

LAST='2e67bfa31be69ade4ba14872528b6e5b8587866e97b992442afd35db4e9ae8c6'
METHODS=['zero','copy','direct','one','separate','pure','shared','wrong']
MAIN={'slope':['copy','one','wrong'],'rmse':['copy','direct','wrong']}
USE={a:['copy','wrong'] for a in MAIN}
def batched_gain(D,Z):
 # D is a pair of tuples of matrices, with predictor order I,P
 A=np.stack([np.hstack([affine(a) for a in col]) for col in zip(*D)],axis=2)
 y=np.hstack([affine(z) for z in Z])
 scale=np.linalg.norm(A,axis=1)
 scale[scale==0]=1
 A/=scale[:,None,:]
 U,s,Vh=np.linalg.svd(A,full_matrices=False)
 keep=s>s[:,0,None]*A.shape[1]*np.finfo(float).eps
 q=np.einsum('mni,mn->mi',U,y)
 weights=np.divide(q,s,out=np.zeros_like(q),where=keep)
 g=np.einsum('mij,mi->mj',Vh,weights)/scale
 return g,keep.sum(axis=1),s[:,-1]
def coeffs(X,h):
 return fit([affine(a[:1]) for a in X],affine(h[:1]))[0]
def correction(Y,T,x):return Y+(lx(T[:1])-lx(Y[:1]))[0]*x
def sensitivity(A,Y,g,K,x):
 n,w=Y.shape
 L=[lx(a) for a in A]
 B=np.column_stack(L)
 c=lx(Y)-np.sum(B*g,axis=1)
 v=np.column_stack((g,c,-np.ones(n)))
 ret=dict(n_choices=n,rank_deficient=int((K<2).sum()))
 for key,data in [('rmse',[*A,np.broadcast_to(x,Y.shape),Y]),('slope',[*L,np.ones(n),lx(Y)])]:
  U=np.stack(data,axis=-1)
  if U.ndim==2:U=U[:,None,:]
  G=np.einsum('nli,nlj->nij',U,U)
  errors=np.einsum('ni,nij,nj->n',v,G.sum(axis=0)-G,v)
  assert errors.min()>=-1e-10*max(1.,np.sum(G[:,-1,-1]))
  errors=np.sqrt(np.maximum(0,errors)/(U.shape[1]*(n-1)))
  for name,h in [('first',errors[0]),('median',np.median(errors)),('worst',np.max(errors))]:ret[key+'_'+name]=h
  ret[key+'_worst_row']=int(np.argmax(errors))
 return ret
def evaluate(E,H):
 n,w=E[0].shape
 X=np.linspace(-.5,.5,w)[None,:]
 D=[(s*qc(integral(e)),qc(e)) for s,e in zip([1,-1],E)]
 A=[(a+b)/2 for a,b in zip(*D)]
 Y=qc((H[0]+H[1])/2)
 G,K,S=batched_gain(D,H)
 g=G[0]
 U=[a for d in D for a in d]
 b=coeffs(U,Y)
 single=[]
 for d,h in zip(D,H):
  r=coeffs(d,h)
  single.append(sum(a*c for a,c in zip(d,r)))
 single_fit=[correction(a,Y,X) for a in single]
 j=int(np.argmin([np.sum((q[0]-Y[0])**2) for q in single_fit]))
 shared=correction(sum(a*c for a,c in zip(A,g)),Y,X)
 pg=fit([np.hstack([affine(a[0][:1]) for a in D])],np.hstack([affine(a[:1]) for a in H]))[0][0]
 ref=np.broadcast_to(Y[:1],(n-1,w))
 test=Y[1:]
 P=dict(zero=np.zeros_like(test),copy=ref,direct=correction(sum(a*c for a,c in zip(U,b)),Y,X)[1:],
        one=single_fit[j][1:],separate=((single_fit[0]+single_fit[1])/2)[1:],pure=correction(pg*A[0],Y,X)[1:],
        shared=shared[1:],wrong=np.roll(shared[1:],(n-1)//2,axis=0))
 assert list(P)==METHODS
 rms=lambda z:np.sqrt(np.mean(z*z))
 z=dict(n_lines=n,n_col=w,ref=0,train_rank=int(K[0]),min_sv=S[0],I_pixel=g[0],P_gain=g[1],dir_used=j,
        ref_bias=lx(Y[:1]-g[0]*A[0][:1]-g[1]*A[1][:1])[0],rms_nm=rms(test))
 for name,y in P.items():
  z['slope_'+name]=rms(lx(y-test))
  z['rmse_'+name]=rms(y-test)
  z['rel_'+name]=z['rmse_'+name]/z['rms_nm']
  z['profile_'+name]=rms(np.sqrt(np.mean(y*y,1))-np.sqrt(np.mean(test*test,1)))
 sens=sensitivity(A,Y,G,K,X)
 for key in ('slope','rmse'):assert np.isclose(sens[key+'_first'],z[key+'_shared'],atol=2e-6,rtol=1e-6)
 return z,sens
def stats(rows):
 cells=sorted(set((r['dataset'],r['mode'],r['height'],r['unit']) for r in rows))
 Q=[]
 for key in cells:
  data=[r for r in rows if (r['dataset'],r['mode'],r['height'],r['unit'])==key]
  x=dict(zip(['dataset','mode','height','unit'],key))
  x['n']=len(data)
  for k in data[0]:
   if k.startswith(('slope_','rmse_','rel_','profile_')):x[k]=np.median([r[k] for r in data])
  for label,condition in [('main',MAIN),('usable',USE)]:
   win=[]
   for v,C in condition.items():
    for c in C:
     a=np.median([r[v+'_'+c]-r[v+'_shared'] for r in data])
     x[v+'_over_'+c]=a;win.append(a>0)
   x[label]=all(win)
  Q.append(x)
 return Q
def controls():
 t=np.random.default_rng(132)
 n,w=32,54
 e=t.normal(size=(2,n,w));x=np.arange(w)
 q=t.normal(size=(n,1))
 def heights(g,delta):
  return [s*b*(integral(f)-(q+s*delta)*x)+.2*f+t.normal(size=(n,1)) for s,b,f in zip((1,-1),g,e)]
 a,_=evaluate(e,heights([1,1],.4))
 b,_=evaluate(e,heights([1,1],t.normal(size=(n,1))))
 c,_=evaluate(e,heights([1,1.35],0.))
 assert a['rmse_shared']<1.e-10 and a['slope_shared']<1.e-10 and b['slope_shared']>1
 assert c['rmse_direct']<c['rmse_shared'] and c['rmse_separate']<c['rmse_shared']
 return dict(common=a['rmse_shared'],unidentified=b['slope_shared'],unequal=c['rmse_shared'],unequal_alternative=c['rmse_separate'])
def main(z,manifest,mirror,out):
 t=time.monotonic();prev=out.parent/'round-131'
 assert sha(prev/'results.json')==read(prev/'verification.json')['result_sha256']==LAST
 shutil.copyfile(HERE/'protocol.md',out/'protocol.md')
 tmp=controls()
 T=[];A=[]
 for i,(info,e,Y) in enumerate(itertools.chain(original_records(z,manifest,out.parent/'round-33'/'complete_feedback_sources.csv'),public_records(mirror,'external_development')),1):
  for name,h in Y.items():
   d,q=evaluate(e,h)
   T.append(dict(**info,height=name,**d))
   A.append(dict(**info,height=name,**q))
  if i%10==0 or i==145:atomic_write(out/'checkpoint.json',dict(scans=i,series=len(T),elapsed=time.monotonic()-t))
 assert len(T)==169 and i==145
 U=stats(T)
 Q=[r for r in U if r['dataset']!='flt' and r['height']!='Z-Axis']
 assert len(Q)==5
 for n,a in [('scans',T),('sensitivity',A),('units',U)]:csvwrite(out/(n+'.csv'),a)
 V=[HERE/'protocol.md',HERE/'theory.md',HERE/'feedback_one_line.py',HERE.parent/'feedback_paired_slope'/'feedback_paired_slope.py']
 V += [HERE.parent/'feedback_transfer'/s for s in ['feedback_transfer.py','sources.py','public_index.json']]
 result=dict(round=132,raw_sha256=RAW,manifest_sha256=MANIFEST,previous=LAST,cohort_sha256=COHORT,index_sha256=INDEX,
     program_sha256=sha(__file__),source_sha256={str(f.relative_to(HERE.parent)):sha(f) for f in V},
     proof_files_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix=='.csv' or p.name=='checkpoint.json'},controls=tmp,
     technical_series=len(T),anchor_choices=sum(q['n_choices'] for q in A),new_real_acquisitions=0,
     endpoints={k:all(r[k] for r in Q) for k in ['main','usable']},external=Q,elapsed=time.monotonic()-t)
 atomic_write(out/'results.json',result)
if __name__=='__main__':
 if sys.argv[1]=='--test':print(controls())
 else:main(*map(Path,sys.argv[1:]))
