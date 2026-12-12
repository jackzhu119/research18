"""R134. Independent binary readers, unpermuted exhaustive ranking, QR and reverse integration."""
import sys, re, csv, hashlib, struct,json
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import cdist
import numpy as np
HERE=Path(__file__).resolve().parent
PIN='a935680eb7c10f58bb0cacc2943f7f7da5dd22ab92f0b622bb07e870103d2c5b'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_bytes())
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def check(x,y,label=None):
 if not np.isclose(float(x),float(y),rtol=3e-6,atol=5e-9):raise AssertionError((label,x,y))
def inputs(path,row):
 data=(path/str(row['id'])).read_bytes()
 assert hashlib.sha256(data).hexdigest()==row['sha256']
 if data.startswith(b'[DataSet]'):
  header,raw=data.split(b'#!',1);h=header.decode('latin1')
  shape=np.frombuffer(raw,dtype='<i4').reshape(-1,256,256)
  labels=re.findall(r'^Gr(\d)-Ch(\d)=DataSet-.+:.*?\r$',h,re.M)
  mapping={}
  for (i,c),a in zip(labels,shape,strict=True):
   st=h.split(f'[DataSet-{i}:{c}]')[1].split('\r\n\r\n')[0]
   get=lambda k:re.search(r'\r\n'+k+r'=(.*?)(?:\r\n|$)',st)[1]
   lo=float(get('Dim2Min'));span=float(get('Dim2Range'))
   mapping[int(i),int(c)]=(a.astype(float)*(span/2**32)+(lo+span/2))*(1e9 if get('Dim2Unit') in ('m','N') else 1)
  for i in range(2):yield 1-2*i,mapping[i,0],{'primary':mapping[i,7],'other':mapping[i,1]}
 else:
  n,m,l,k=struct.unpack_from('<4i',data,132)
  assert k==0 and struct.unpack_from('<h',data,80)[0]==2
  h=64+sum(struct.unpack_from('<10i',data,4))
  a=np.frombuffer(data,dtype='<f4',count=l*m*n,offset=384).reshape(l,m,n)
  d={data[h+32*(i+1):h+32*(i+2)].split(b'\0')[0].decode():a[i].astype(float)*1.e9 for i in range(l)}
  for sign,suffix in ((1,'Trace'),(-1,'Retrace')):
   if 'Amplitude'+suffix in d:
    z={'primary':d['Height'+suffix]}
    if 'ZSensor'+suffix in d:z['other']=d['ZSensor'+suffix]
    yield sign,d['Amplitude'+suffix],z
def ortho(Y):
 V=np.column_stack((np.arange(Y.shape[1]),np.ones(Y.shape[1])))
 T=np.linalg.qr(V)[0]
 A=Y-(Y@T)@T.T
 A[(np.diff(Y,n=2,axis=1)==0).all(1)]=0.
 return A
def U(A):
 L=np.linalg.norm(A,axis=1)
 return np.divide(A,L[:,None],out=np.zeros_like(A),where=L[:,None]>0)
def C(A):return A-np.mean(A,axis=1,keepdims=True)
def measure(h,e,s):
 m,n=h.shape
 y=ortho(h);dy=C(h[:,1:]-h[:,:-1])
 v=C((e[:,1:]+e[:,:-1])*.5)*s
 q=ortho(cumulative_trapezoid(e[:,::-1],axis=1,initial=0)[:,::-1])*(-s)
 corr=lambda a,b:np.sum(U(C(a))*U(C(b)),axis=1)
 co=corr(dy,v)
 hgap=co>np.maximum(corr(dy,e[:,:-1]*s),corr(dy,e[:,1:]*s))
 a=dy[:,1:-1]
 full=corr(a,v[:,1:-1])>np.maximum(corr(a,v[:,:-2]),corr(a,v[:,2:]))
 z=dict(half=hgap,pixel=full,co=co)
 for lab,target,tpl in [('integral',y,q),('instant',y,ortho(e)),('local',dy,v)]:
  prototypes=U(tpl)
  M=U(target)@prototypes.T
  if lab=='instant':M=abs(M)
  diag=np.diag(M).copy()
  invalid=(np.linalg.norm(target,axis=1)==0)|(np.linalg.norm(tpl,axis=1)==0)
  both=(diag[:-1]>np.diag(M,1)) & ~invalid[:-1]
  other=(diag[1:]>np.diag(M,-1)) & ~invalid[1:]
  z[lab+'adj']=np.r_[True,other]&np.r_[both,True]
  rank=np.count_nonzero(M>=diag[:,None],axis=1);rank[invalid]=m
  z[lab+'r']=rank
  if lab=='instant':continue
  if lab=='integral':adj=ortho(prototypes)
  else:adj=-np.diff(C(prototypes),axis=1,prepend=0.,append=0.)
  # Compute all pairwise distances directly, independently of the Gram routine.
  D=cdist(adj,adj,metric='euclidean')
  D[D==0]=np.inf
  gap=(diag[:,None]-M)*np.linalg.norm(target,axis=1)[:,None]
  cost=np.divide(gap,D,out=np.full_like(D,np.inf),where=np.isfinite(D))
  np.fill_diagonal(cost,np.inf)
  arg=np.argmin(cost,axis=1)
  rho=np.where(rank==1,cost.min(axis=1)/np.sqrt(n),0)
  ok=(rank==1)
  assert (rho[ok]>0).all()
  j=arg[ok];normal=adj[ok]-adj[j]
  step=rho[ok,None]*np.sqrt(n)*U(normal)
  mod=h[ok]-step
  trans=C(np.diff(mod,axis=1)) if lab=='local' else ortho(mod)
  margin=np.sum(trans*(prototypes[ok]-prototypes[j]),axis=1)
  assert np.all(np.abs(margin)<1e-7*(np.linalg.norm(target[ok],axis=1)+1))
  z[lab+'nm']=rho;z[lab+'rel']=np.divide(np.sqrt(n)*rho,np.linalg.norm(y,axis=1),out=np.zeros_like(rho),where=np.linalg.norm(y,axis=1)!=0)
 return z
def audit_summaries(seq,row):
 z={k:np.concatenate([a[k] for a in seq]) for k in seq[0]}
 a=dict(rows=len(z['co']),correct_pixel=z['pixel'].sum(),correct_half=z['half'].sum(),frac_half=z['half'].mean(),frac_pixel=z['pixel'].mean(),median_cosine=np.median(z['co']))
 for l in ('instant','local','integral'):
  r=z[l+'r']
  data=dict(first=sum(r==1),rate=np.mean(r==1),adjacent=z[l+'adj'].mean(),mean_rank=r.mean(),median_rank=np.median(r),worst_rank=r.max())
  if l!='instant':data.update(nm=np.median(z[l+'nm']),min_nm=np.min(z[l+'nm']),rel=np.median(z[l+'rel']))
  a.update({l+'_'+k:v for k,v in data.items()})
 for k,v in a.items():check(row[k],v,(row['id'],row['label'],k))
 return a
def verify(run,path):
 v=rd(run/'results.json')
 assert sha(run/'results.json')==PIN
 if (run/'status.json').is_file():assert rd(run/'status.json')['result_sha256']==PIN
 assert v['program_sha256']==sha(HERE/'feedback_row_identity.py')
 assert v['theory_sha256']==sha(HERE/'theory.md') and sha(HERE/'protocol.md')==v['protocol_sha256']==sha(run/'protocol.md')
 assert sha(HERE/'public_index.json')==v['public_index']
 for n,h in v['proof_files_sha256'].items():assert sha(run/n)==h
 assert rd(run/'checkpoint.json')['files']==136 and v['controls']=={'local':15,'integral':15}
 D={(int(z['id']),int(z['s']),z['label']):z for z in rows(run/'directions.csv')}
 S={(int(z['id']),z['label']):z for z in rows(run/'scans.csv')}
 groups=defaultdict(list);counts=defaultdict(Counter)
 count=0
 for j,r in enumerate(rd(HERE/'public_index.json')):
  q=defaultdict(list)
  for s,e,Y in inputs(path,r):
   for label,h in Y.items():
    t=measure(h,e,s if r['mode']=='contact' else -s)
    audit_summaries([t],D.pop((r['id'],s,label)))
    q[label].append(t)
    count+=len(h)**2
  for label,t in q.items():
   a=audit_summaries(t,S.pop((r['id'],label)))
   groups[r['specimen'],r['mode'],label].append(a)
   counts[(r['exposure']+'_'+label)].update({k:int(a[k]) for k in ['rows','local_first','integral_first','instant_first','correct_half','correct_pixel']})
  if (j+1)%20==0:print('independent binary replay',j+1,flush=True)
 assert not D and not S
 new=[]
 for r in rows(run/'groups.csv'):
  g=groups.pop((r['unit'],r['mode'],r['label']))
  assert len(g)==int(r['n']) and sum(row['rows'] for row in g)==int(r['lines'])
  for k in r:
   if k in g[0]:check(r[k],median(a[k] for a in g))
   if '_vs_' in k:
    a,b=k.split('_vs_');check(r[k],median(z[a]-z[b] for z in g))
  check(r['local_worst_file'],min(z['local_rate'] for z in g))
  success=all(float(r[k])>0 for k in ('local_rate_vs_integral_rate','local_rate_vs_instant_rate','local_nm_vs_integral_nm'))
  assert str(success)==r['pass_main']
  if r['exposure']=='new_samples' and r['label']=='primary':new.append(r)
 assert not groups and len(new)==4 and v['main']==all(q['pass_main']=='True' for q in new)
 assert v['beats_instant']=={a:all(float(r[a+'_rate_vs_instant_rate'])>0 for r in new) for a in ('local','integral')}
 assert v['primary_lines']==sum(c['rows'] for l,c in counts.items() if l.endswith('_primary'))
 o=dict(verification_status='completed',result_sha256=PIN,verifier_sha256=sha(__file__),proof_files_sha256=v['proof_files_sha256'],
      score_matrices=376*3,comparisons_per_method=count,summary=counts,new_real_acquisitions=0)
 return o
if __name__=='__main__':
 run=Path(sys.argv[1]).resolve();p=Path(sys.argv[2]) if len(sys.argv)>2 else Path(rd(run/'job.json')['args'][0])
 v=verify(run,p)
 (run/'verification.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
