"""Independent R135 check. Direct raw readers, explicit pair products over every lag."""
from binary_check import *
PIN='01379b8f74e5bdb755aecbde1c4b2c14e4fda6440d7dd71257454c3a4222c992'
from functools import lru_cache
@lru_cache(None)
def offsets(n):return np.subtract.outer(-np.arange(n),-np.arange(n)).ravel()+(n-1)
def profile(x,y):
 h=x.T @ y
 w=np.bincount(offsets(h.shape[0]),weights=h.ravel())
 return w,float(np.vdot(x,x)),float(np.vdot(y,y))
def peak(x):
 a,b,c=x
 return min([int(i)-len(a)//2 for i in np.where(a==max(a))[0]],key=lambda d:(abs(d),d))
def center(u):return u-u.sum(1)[:,None]/u.shape[1]
def test(out,mirror):
 res=rd(out/'results.json')
 assert PIN==sha(out/'results.json') and sha(HERE/'public_index.json')==res['index_sha256'] and sha(HERE/'feedback_relative_clock.py')==res['program_sha256']
 assert sha(HERE/'protocol.md')==sha(out/'protocol.md')==res['protocol_sha256']
 if (out/'status.json').exists():assert rd(out/'status.json')['result_sha256']==PIN
 dirs=rows(out/'directions.csv'); folds=rows(out/'folds.csv');scans=rows(out/'scans.csv')
 assert res['controls']==[[0,4,4,-4],[-3,0,-3,-3],[2,-4,-2,6],[0,0,0,0]]
 assert rd(out/'checkpoint.json')==dict(files=154,directions=227,folds=454,last_id=32191)
 counts=Counter()
 for scan,rec in zip(scans,rd(HERE/'public_index.json'),strict=True):
  assert scan['id']==str(rec['id'])
  bank={};both={}
  for s,e,z in inputs(mirror,rec):
   if 'other' not in z:continue
   c,y=list(z.values())[::(-1 if rec['vendor']=='drive' else 1)]
   x=center(c[:,1:]-c[:,:-1]);s0=center(y[:,1:]-y[:,:-1])
   a=center(e[:,1:]+e[:,:-1])*(s/2 if rec['mode']=='contact' else -s/2)
   m=len(x)//2
   k=dirs.pop(0)
   assert k['id']==scan['id'] and s==int(k['direction']) and len(x)==int(k['rows'])
   for h,cut in enumerate((slice(m),slice(m,None))):
    bank[s,h]={name:profile(u[cut],v[cut]) for name,u,v in [('ec',a,x),('ez',a,s0),('cz',x,s0)]}
    counts['lags']+=3*(2*x.shape[1]-1)
   for name in ['cz','ec','ez']:
    r=tuple(a+b for a,b in zip(bank[s,0][name],bank[s,1][name]))
    assert int(k[name])==peak(r)
   both[s]=int(k['cz']);counts['directions']+=1
  if len(both)==2:
   check(scan['odd_px'],(both[1]-both[-1])/2);check(scan['even_px'],(both[1]+both[-1])/2)
  p=defaultdict(list)
  for (s,i),meas in bank.items():
   test=-s if len(both)==2 else s
   row=folds.pop(0)
   assert (int(row['source_s']),int(row['half']),int(row['target_s']))==(s,i,test)
   for q in meas:assert int(row['train_'+q])==peak(meas[q])
   ev=bank[test,1-i]['cz'];pred=peak(meas['ez']);gt=peak(ev)
   for label,d in zip(['temporal','spatial','zero','one','minus','direct','oracle'],[pred*test*s,pred,0,test,-test,peak(meas['cz'])*test*s,gt]):
    assert int(row[label+'_lag'])==d
    ab,xx,yy=ev;xy=ab[len(ab)//2+d]
    assert int(row['target_edges'])==(rec['y']//2+(1-i)*(rec['y']%2))*(rec['x']-1)
    for suffix,value in [('ae',abs(gt-d)),('rms_nm',np.sqrt((xx+yy-2*xy)/int(row['target_edges']))),('corr',xy/np.sqrt(xx*yy))]:
     q=label+'_'+suffix;check(row[q],value);p[q].append(value)
   counts['folds']+=1
  for key,series in p.items():check(scan[key],sum(series)/len(series))
  for key in list(scan):
   if key.startswith('beats_'):check(scan[key],float(scan['temporal_corr'])-float(scan[key[6:]+'_corr']))
  check(scan['rms_improvement_nm'],float(scan['zero_rms_nm'])-float(scan['temporal_rms_nm']))
  counts['files']+=1
 assert not dirs and not folds and counts['files']==154
 for k,items in [(k,[x for x in scans if x['vendor']==k]) for k in res['summary']]:
  q=res['summary'][k]
  assert q['files']==len(items)
  for key,m in q.items():
   if key.endswith('_median'):check(m,median(float(x[key[:-7]]) for x in items))
   if key.endswith('_win_tie_loss'):assert m==[sum(int(np.sign(float(x[key[:-13]])))==j for x in items) for j in [1,0,-1]]
 for g in rows(out/'groups.csv'):
  items=[x for x in scans if all(x[k]==g[k] for k in ('specimen','mode','vendor'))]
  assert int(g['files'])==len(items)
  for k,v in g.items():
   if not v:continue
   if k.endswith('_median'):check(v,median(float(x[k[:-7]]) for x in items))
   if k.endswith('_win_tie_loss'):assert json.loads(v)==[sum(int(np.sign(float(x[k[:-13]])))==j for x in items) for j in [1,0,-1]]
 print(dict(counts))
 if (out/'job.json').exists():
  d=dict(verification_status='completed',result_sha256=PIN,proof_files_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix=='.csv' or p.name in ('protocol.md','checkpoint.json')},direct_cross_products=dict(counts),raw_files_sha256_checked=154,program_sha256=res['program_sha256'],index_sha256=res['index_sha256'])
  (out/'verification.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':test(*map(Path,sys.argv[1:]))
