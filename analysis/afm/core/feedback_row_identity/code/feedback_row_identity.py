"""Identify co-recorded AFM rows without fitting any gain. All candidate rows are used."""
import sys,time,itertools,csv,hashlib,json,io,re,os,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from igor2.binarywave import load
HERE=Path(__file__).resolve().parent
INDEX='9f1771bf71c338768b1e87bc5c73ad9f910f661ea98ba02496e2b269825a5dca'
NAMES=['local','integral','instant']
def sha(f):
 with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def emit(f,o):
 p=f.with_suffix('.tmp');p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');os.replace(p,f)
def csvout(p,rows):
 with p.open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def signals(data,rec):
 m,n=rec['y'],rec['x']
 if rec['vendor']=='drive':
  h,d=data.split(b'#!',1)
  hd=h.decode('latin1')
  channels=re.findall(r'^\[DataSet-(\d+):(\d+)\]\r\n([^\[]+)',hd,re.M)
  assert len(channels) in [8,10] and len(d)==len(channels)*m*n*4 and (m,n)==(256,256)
  a={}
  for i,(j,k,v) in enumerate(channels):
   s=dict(line.split('=',1) for line in v.splitlines() if '=' in line)
   t=s['Dim2Name']
   assert (s['SaveBits'],s['SaveOrder'],s['SaveSign'])==('32','Intel','Signed') and s['Frame']==('Scan forward','Scan backward')[int(j)]
   if k not in ('0','1','7'):continue
   assert t=={'0':'Deflection' if rec['mode']=='contact' else 'Amplitude','1':'Z-Axis','7':'Z-AxisSensor'}[k]
   x=np.frombuffer(d,dtype='<i4',count=m*n,offset=i*m*n*4).astype(float).reshape(m,n)
   z=(x/2**32+0.5)*float(s['Dim2Range'])+float(s['Dim2Min'])
   if s['Dim2Unit'] in ('m','N'):z*=1e9
   a[int(j),int(k)]=z
  for i in (0,1):
   yield 1-2*i,a[i,0],dict(primary=a[i,7],other=a[i,1])
 else:
  w=load(io.BytesIO(data))['wave']
  names=[t.decode('ascii') for t in w['labels'][2][1:]]
  assert names==[q[0] for q in rec['channels']]
  take=lambda k:w['wData'][:,:,names.index(k)].astype(float).T*1e9
  for s,suffix in [(1,'Trace'),(-1,'Retrace')]:
   if 'Height'+suffix in names:
    z=dict(primary=take('Height'+suffix))
    if 'ZSensor'+suffix in names:z['other']=take('ZSensor'+suffix)
    yield s,take('Amplitude'+suffix),z
def center(A):return A-A.mean(1,keepdims=True)
def P(A):
 x=np.arange(A.shape[1],dtype=float);x-=x.mean()
 q=center(A)-np.outer(A@x,x/(x@x))
 q[np.ptp(np.diff(A,axis=1),axis=1)==0]=0
 return q
def J(a):return np.pad(np.cumsum((a[:,1:]+a[:,:-1])/2,axis=1),((0,0),(1,0)))
def unit(a):
 norm=np.linalg.norm(a,axis=1,keepdims=True)
 return a/np.where(norm==0,1.,norm)
def adjoint(a,kind):
 if kind=='local':
  q=center(a)
  return np.pad(q,((0,0),(1,0)))-np.pad(q,((0,0),(0,1)))
 return P(a)
def transformed(h,kind):
 if kind=='local':return center(np.diff(h,axis=1))
 return P(h)
def templates(e,sign):
 return dict(local=sign*unit(center((e[:,1:]+e[:,:-1])/2)),integral=sign*unit(P(J(e))),instant=unit(P(e)))
def match(h,V,kind,perm):
 n,w=h.shape
 Q=transformed(h,kind)
 # The score matrix is computed with the feedback rows in a different order.
 M=Q@V[perm].T
 M=M[:,np.argsort(perm)]
 if kind=='instant':M=np.abs(M)
 idx=np.arange(n);a=M.diagonal().copy()
 invalid=(np.max(abs(Q),axis=1)==0)|(np.max(abs(V),axis=1)==0)
 M[idx,idx]=-np.inf
 score_gap=a[:,None]-M
 ranks=1+np.sum(score_gap<=0,axis=1)
 ranks[invalid]=n
 adjacent=(a>np.r_[-np.inf,np.diag(M,-1)]) & (a>np.r_[np.diag(M,1),-np.inf]) & ~invalid
 result=dict(rank=ranks,adjacent=adjacent)
 if kind!='instant':
  W=adjoint(V,kind)
  gram=W@W.T;d=gram.diagonal()
  sq=np.maximum(0,d[:,None]+d[None,:]-2*gram)
  # Signed distance using the Gram formula, checked below with direct differences.
  ratio=np.divide(score_gap,np.sqrt(sq),out=np.full_like(M,np.inf),where=sq>0)
  j=ratio.argmin(1);delta=W-W[j]
  denom=np.linalg.norm(delta,axis=1)
  ok=ranks==1
  assert (denom[ok]>0).all()
  dist=np.einsum('ij,ij->i',h,delta)
  rho=np.where(ok,dist/np.maximum(denom,1e-300)/np.sqrt(w),0.)
  assert np.allclose(rho[ok],ratio[idx[ok],j[ok]]/np.sqrt(w),atol=1.e-9,rtol=2.e-6)
  # Exhibit the failing perturbation for each successful assignment.
  tie=h[ok]-delta[ok]*(dist[ok]/denom[ok]**2)[:,None]
  resid=np.einsum('ij,ij->i',tie,delta[ok])
  assert np.all(np.abs(resid)<1e-9*(1+np.linalg.norm(h[ok],axis=1)))
  assert np.allclose(np.linalg.norm(tie-h[ok],axis=1)/np.sqrt(w),rho[ok],rtol=1e-6,atol=1e-10)
  result.update(radius=rho,radius_relative=np.divide(rho,np.sqrt(np.mean(P(h)**2,axis=1)),out=np.zeros_like(rho),where=np.ptp(P(h),axis=1)>0))
 return result
def phase(h,e,sign):
 y=sign*np.diff(h,axis=1)
 a=(e[:,1:]+e[:,:-1])/2
 def corr(z,b):return np.einsum('ij,ij->i',unit(center(z)),unit(center(b)))
 score=corr(y,a)
 half=np.maximum(corr(y,e[:,1:]),corr(y,e[:,:-1]))
 mid=corr(y[:,1:-1],a[:,1:-1])
 alt=np.maximum(corr(y[:,1:-1],a[:,:-2]),corr(y[:,1:-1],a[:,2:]))
 return {'half':score>half,'pixel':mid>alt,'cosine':score}
def scores(h,e,templates0,sign,perm):
 R=phase(h,e,sign)
 for method,v in templates0.items():
  r=match(h,v,method,perm)
  for k,z in r.items():R[method+'_'+k]=z
 return R
def summarise(rows):
 data={k:np.concatenate([x[k] for x in rows]) for k in rows[0]}
 o=dict(rows=len(data['pixel']),correct_half=int(data['half'].sum()),correct_pixel=int(data['pixel'].sum()),
        frac_half=data['half'].mean(),frac_pixel=data['pixel'].mean(),median_cosine=np.median(data['cosine']))
 for method in NAMES:
  a=data[method+'_rank'];adj=data[method+'_adjacent']
  o.update({method+'_first':int(sum(a==1)),method+'_rate':np.mean(a==1),method+'_adjacent':adj.mean(),
     method+'_mean_rank':a.mean(),method+'_median_rank':np.median(a),method+'_worst_rank':int(a.max())})
  if method!='instant':
   r=data[method+'_radius']
   o.update({method+'_nm':np.median(r),method+'_min_nm':np.min(r),method+'_rel':np.median(data[method+'_radius_relative'])})
 return o
def groups(S):
 R=[]
 for u,mode,label in sorted(set((z['unit'],z['mode'],z['label']) for z in S)):
  d=[q for q in S if (q['unit'],q['mode'],q['label'])==(u,mode,label)]
  v=dict(vendor=d[0]['vendor'],unit=u,mode=mode,label=label,exposure=d[0]['exposure'],n=len(d),lines=sum(q['rows'] for q in d))
  for k in ('frac_pixel','frac_half','median_cosine','local_rate','local_adjacent','local_nm','local_rel','integral_rate','integral_adjacent','integral_nm','integral_rel','instant_rate'):
   v[k]=np.median([q[k] for q in d])
  for A,B in [('local_rate','integral_rate'),('local_rate','instant_rate'),('integral_rate','instant_rate'),('local_nm','integral_nm')]:
   v[A+'_vs_'+B]=np.median([q[A]-q[B] for q in d])
  v['local_worst_file']=min(q['local_rate'] for q in d)
  v['pass_main']=all(v[k]>0 for k in ['local_rate_vs_integral_rate','local_rate_vs_instant_rate','local_nm_vs_integral_nm'])
  R.append(v)
 return R
def controls():
 rng=np.random.default_rng(134);e=rng.normal(size=(15,32))
 perm=rng.permutation(15);h=J(e)+rng.normal(size=(15,2))@np.array([np.ones(32),np.arange(32)])
 V=templates(e,1)
 sums={}
 for k in ('local','integral'):
  d=match(h,V[k],k,perm);assert np.all(d['rank']==1) and np.all(d['radius']>0)
  f=V[k].copy();f[3]=f[2]
  t=match(h,f,k,perm);assert t['radius'][2]==0 and t['rank'][2]!=1
  z=match(np.zeros_like(h),V[k],k,perm);assert (z['rank']==15).all()
  sums[k]=int(sum(d['rank']==1))
 return sums
def main(folder,out):
 t=time.monotonic();out.mkdir(exist_ok=True)
 roster=read(HERE/'public_index.json')
 assert sha(HERE/'public_index.json')==INDEX and len(set(r['sha256'] for r in roster))==136
 shutil.copyfile(HERE/'protocol.md',out/'protocol.md')
 rng=np.random.default_rng(134);ctl=controls();D=[];S=[]
 for i,r in enumerate(roster,1):
  data=(folder/str(r['id'])).read_bytes();assert hashlib.sha256(data).hexdigest()==r['sha256']
  labels=defaultdict(list)
  for s,e,Y in signals(data,r):
   sign=s*(1 if r['mode']=='contact' else -1)
   assert np.isfinite(e).all() and e.shape==(r['y'],r['x'])
   V=templates(e,sign);perm=rng.permutation(len(e))
   for label,h in Y.items():
    assert h.shape==e.shape and np.isfinite(h).all()
    q=scores(h,e,V,sign,perm);labels[label].append(q)
    D.append(dict(id=r['id'],s=s,label=label,**summarise([q])))
  for label,T in labels.items():
   S.append(dict(id=r['id'],vendor=r['vendor'],unit=r['specimen'],mode=r['mode'],label=label,exposure=r['exposure'],
      ncols=r['x'],nrows=r['y'],directions=len(T),**summarise(T)))
  if i%5==0 or i==len(roster):emit(out/'checkpoint.json',dict(files=i,sets=len(S),directions=len(D),elapsed=time.monotonic()-t))
 G=groups(S)
 assert len(D)==376 and len(S)==266
 new=[q for q in G if q['label']=='primary' and q['exposure']=='new_samples']
 assert len(new)==4
 for k,v in [('directions',D),('scans',S),('groups',G)]:csvout(out/(k+'.csv'),v)
 result=dict(round=134,public_index=INDEX,program_sha256=sha(__file__),protocol_sha256=sha(out/'protocol.md'),theory_sha256=sha(HERE/'theory.md'),
   proof_files_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix=='.csv' or p.name=='checkpoint.json'},
   new_samples=new,main=all(q['pass_main'] for q in new),
   beats_instant={k:all(q[k+'_rate_vs_instant_rate']>0 for q in new) for k in NAMES[:2]},
   controls=ctl,files=len(roster),elapsed=time.monotonic()-t,primary_lines=sum(r['rows'] for r in S if r['label']=='primary'))
 emit(out/'results.json',result)
if __name__=='__main__':
 if sys.argv[1]=='--test':print(controls())
 else:main(*map(Path,sys.argv[1:]))
