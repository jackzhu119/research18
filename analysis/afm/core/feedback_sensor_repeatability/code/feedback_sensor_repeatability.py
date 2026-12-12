"""Paired directional consistency of the sensor output at a frozen displacement."""
from raster_readers import *
INDEX='4043b4ec4be56f0d0227569ae5fd56722b61922163519b20866f90c72bc5a16e'
def center(a):return a-a.mean(axis=1,keepdims=True)
def stats(f,r,u,v):
 m,n=f.shape
 a=center(f[:,1+u:n-1+u]);b=center(r[:,1+v:n-1+v]);d=a-b
 S=np.mean((a*a+b*b)/2,axis=1);M=np.mean(((a+b)/2)**2,axis=1);H=np.mean(d*d,axis=1)
 assert np.allclose(S,M+H/4,rtol=1e-12,atol=1.e-18)
 return np.stack([H,np.mean(np.diff(d,axis=1)**2,axis=1),M,S],axis=1)
def compare(f,r):
 A=np.stack([stats(f,r,u,v) for u,v in ((0,0),(1,-1),(-1,1),(1,1))])
 split=len(f)//2
 a,b=[int(np.argmin(A[:3,t,0].mean(axis=1))) for t in (slice(0,split),slice(split,None))]
 rows=[*A,np.vstack([A[b,:split],A[a,split:]])]
 ret=dict(use_first=[0,1,-1][b],use_second=[0,1,-1][a])
 for name,c in zip(['zero','plus','minus','common','adaptive'],rows):
  for metric,rms in zip(['height','edge','meanrq','rmsrq'],np.sqrt(c.mean(axis=0))):
   ret[name+'_'+metric]=float(rms)
 return ret
def controls():
 rng=np.random.default_rng(136);X=rng.standard_normal((12,64));Y=X+3*np.arange(12)[:,None]
 out=[]
 for sensor,command in [(1,0),(0,-1)]:
  a,b=(np.roll(X,sensor,axis=1),np.roll(Y,-sensor,axis=1))
  u,v=(np.roll(X,command,axis=1),np.roll(Y,-command,axis=1))
  assert np.allclose(a[:,2:],u[:,1:-1]) and np.allclose(b[:,:-2],v[:,1:-1])
  t=compare(a,b);assert int(t['plus_height']<t['zero_height'])==sensor and t['adaptive_height']<1e-12
  out.append([t['zero_height'],t['plus_height']])
 assert compare(X*0,Y*0)['use_first']==0
 return out
def summary(rows):
 result=dict(n=len(rows))
 for k in ['height','edge','meanrq','rmsrq']:
  for name in ['plus','zero','minus','common','adaptive']:
   x=np.array([t[name+'_'+k] for t in rows])
   d=np.array([t['plus_'+k] for t in rows])-x
   result[name+'_'+k+'_median']=float(np.median(x))
   result['plus_minus_'+name+'_'+k+'_median']=float(np.median(d))
   result['plus_below_'+name+'_'+k]=int(np.sum(d<0))
   result['plus_equal_'+name+'_'+k]=int(np.sum(d==0))
 return result
def main(mirror,out):
 out.mkdir(exist_ok=True);idx=HERE/'public_index.json';assert sha(idx)==INDEX
 shutil.copyfile(HERE/'protocol.md',out/'protocol.md')
 tic=time.monotonic();ctrl=controls();rows=[];groups=defaultdict(list)
 for rec in read(idx):
  path=mirror/str(rec['id']);assert sha(path)==rec['sha256']
  a={s:z['other' if rec['vendor']=='asylum_pair' else 'primary'] for s,_,z in signals(path.read_bytes(),rec)}
  assert a[1].shape==a[-1].shape==(rec['y'],rec['x'])
  row={k:rec[k] for k in ['id','vendor','mode','specimen','x','y']}
  row.update(compare(a[1],a[-1]))
  groups[row['vendor'],row['mode'],row['specimen']].append(row);rows.append(row)
  emit(out/'checkpoint.json',dict(files=len(rows),last_id=row['id']))
 assert len(groups)==12 and len(rows)==73
 g=[dict(vendor=k[0],mode=k[1],specimen=k[2],**summary(v)) for k,v in sorted(groups.items())]
 csvout(out/'scans.csv',rows);csvout(out/'groups.csv',g)
 emit(out/'results.json',dict(program_sha256=sha(Path(__file__)),index_sha256=INDEX,protocol_sha256=sha(out/'protocol.md'),controls=ctrl,files=len(rows),n_rowpairs=sum(t['y'] for t in rows),pixels=sum(t['y']*(t['x']-2) for t in rows),summary={k:summary([r for r in rows if r['vendor']==k]) for k in ('asylum_pair','drive')},elapsed_s=time.monotonic()-tic))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
