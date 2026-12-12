"""Direction parity of co-recorded digital channels. No fit to externally calibrated height."""
from raster_readers import *
from scipy.fft import rfft,irfft,next_fast_len
INDEX='abc5f8fd34305556285abd27818886f23a114fbbe48df33921c834fc73c32b00'
def center(a):return a-a.mean(axis=1,keepdims=True)
def corr(a,b):
 m,n=a.shape
 pad=next_fast_len(n*2-1,real=True)
 x=irfft(np.sum(np.conj(rfft(a,pad,axis=1))*rfft(b,pad,axis=1),axis=0),pad)
 ab=np.r_[x[-n+1:],x[:n]]
 aa=float(np.sum(a*a));bb=float(np.sum(b*b))
 return ab,aa,bb,m*n
def best(record):
 p,aa,bb,k=record;n=p.size//2
 if aa*bb==0:return 0
 return int(min(np.flatnonzero(p==p.max())-n,key=lambda d:(abs(d),d)))
def at(record,d):
 p,aa,bb,k=record;v=float(p[p.size//2+d])
 return (v/(aa*bb)**0.5 if aa*bb else 0.), (max(0,aa+bb-2*v)/k)**.5
def measures(C,Z,E):
 return dict(cz=corr(C,Z),ez=corr(E,Z),ec=corr(E,C))
def combine(a,b):
 return {k:tuple(x+y for x,y in zip(a[k],b[k])) for k in a}
def controls():
 x=np.zeros((9,128));x[:,10:20]=np.array([1.,-2,3,2,3,-4,-1,0,0,-2]);assert x.sum()==0
 examples=[]
 for b,t in [(0,4),(-3,0),(2,-4),(0,0)]:
  ds=[best(corr(x,np.roll(x,b+s*t,axis=1))) for s in (1,-1)]
  assert (ds[0]+ds[1],ds[0]-ds[1])==(2*b,2*t)
  examples.append([b,t,*ds])
 assert best(corr(x,x*0))==0 and at(corr(x,x*0),0)[0]==0
 return examples
def scan(rec,path):
 assert sha(path)==rec['sha256']
 dat=path.read_bytes();bank={};heads=[]
 for s,e,z in signals(dat,rec):
  if 'other' not in z:continue
  c,y=z['primary'],z['other']
  if rec['vendor']=='drive':c,y=y,c
  C,Z=map(lambda a:center(np.diff(a,axis=1)),(c,y))
  E=s*(1 if rec['mode']=='contact' else -1)*center(0.5*(e[:,:-1]+e[:,1:]))
  m=len(E);assert e.shape==c.shape==y.shape==(rec['y'],rec['x'])
  v=[measures(C[r],Z[r],E[r]) for r in (slice(None,m//2),slice(m//2,None))]
  bank[s]=v
  heads.append(dict(direction=s,rows=m,**{p:best(q) for p,q in combine(*v).items()}))
 common=dict(id=rec['id'],vendor=rec['vendor'],specimen=rec['specimen'],mode=rec['mode'],paired=int(len(bank)==2))
 assert len(heads)==1+(rec['vendor'] in ('drive','asylum_pair'))
 folds=[]
 for s,v in bank.items():
  t=-s if -s in bank else s
  for h in (0,1):
   u=bank[t][1-h]['cz'];truth=best(u)
   ds=best(v[h]['ez']);dc=best(v[h]['cz'])
   model=dict(temporal=t*s*ds,spatial=ds,zero=0,one=t,minus=-t,direct=t*s*dc,oracle=truth)
   row=dict(**common,source_s=s,half=h,target_s=t,target_edges=u[-1],train_ez=ds,train_cz=dc,train_ec=best(v[h]['ec']))
   for k,d in model.items():
    r,rms=at(u,d);row[k+'_lag']=d;row[k+'_corr']=r;row[k+'_rms_nm']=rms;row[k+'_ae']=abs(d-truth)
   folds.append(row)
 out=dict(**common,**{'odd_px':(heads[0]['cz']-heads[1]['cz'])/2,'even_px':(heads[0]['cz']+heads[1]['cz'])/2} if len(heads)==2 else dict(odd_px='',even_px=''))
 for k in row:
  if k.endswith(('_corr','_rms_nm','_ae')):out[k]=float(np.mean([r[k] for r in folds]))
 for k in model:
  out['beats_'+k]=out['temporal_corr']-out[k+'_corr']
 out['rms_improvement_nm']=out['zero_rms_nm']-out['temporal_rms_nm']
 return [dict(**common,**h) for h in heads],folds,out
def aggregate(r):
 d=dict(files=len(r))
 for k in r[0]:
  z=[a[k] for a in r if a[k]!='']
  if z and k.endswith(('_corr','_ae','_nm','_px')) or k.startswith('beats_'):
   d[k+'_median']=float(np.median(z))
  if k.startswith('beats_') or k=='rms_improvement_nm':
   d[k+'_win_tie_loss']=[int(sum(np.sign(v)==j for v in z)) for j in [1,0,-1]]
 return d
def main(mirror,out):
 out.mkdir(exist_ok=True);shutil.copyfile(HERE/'protocol.md',out/'protocol.md')
 start=time.monotonic();ids=HERE/'public_index.json';assert sha(ids)==INDEX
 controls0=controls();records=read(ids)
 heads=[];folds=[];scans=[]
 for a in records:
  b,c,d=scan(a,mirror/str(a['id']));heads.extend(b);folds.extend(c);scans.append(d)
  emit(out/'checkpoint.json',dict(files=len(scans),directions=len(heads),folds=len(folds),last_id=a['id']))
 assert (len(scans),len(heads),len(folds))==(154,227,454)
 groups=defaultdict(list)
 for r in scans:groups[(r['vendor'],r['mode'],r['specimen'])].append(r)
 rows=[dict(vendor=k[0],mode=k[1],specimen=k[2],**aggregate(v)) for k,v in sorted(groups.items())]
 keys=list(dict.fromkeys(k for r in rows for k in r))
 for r in rows:
  for k in keys:r.setdefault(k,'')
 for nm,items in zip(['directions','folds','scans','groups'],[heads,folds,scans,rows]):csvout(out/(nm+'.csv'),items)
 emit(out/'results.json',dict(index_sha256=INDEX,program_sha256=sha(Path(__file__)),protocol_sha256=sha(out/'protocol.md'),controls=controls0,summary={k:aggregate([r for r in scans if r['vendor']==k]) for k in sorted({r['vendor'] for r in scans})},files=len(scans),directions=len(heads),folds=len(folds),elapsed_s=time.monotonic()-start))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
