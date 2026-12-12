"""Re-evaluate each file directly from paired raw Z, separating within- and between-sweep energies."""
from binary_check import *
PIN='2a9fd24edab3760a38e2114f8506935f5041bf5b0741509e03850672f9176242'
def test(out,mirror):
 res=rd(out/'results.json')
 assert PIN==sha(out/'results.json') and sha(HERE/'public_index.json')==res['index_sha256'] and sha(HERE/'feedback_sensor_repeatability.py')==res['program_sha256']
 assert sha(HERE/'protocol.md')==sha(out/'protocol.md')==res['protocol_sha256']
 if (out/'status.json').exists():assert rd(out/'status.json')['result_sha256']==PIN
 scans=rows(out/'scans.csv')
 assert res['controls'][0][0]>1 and res['controls'][0][1]<1e-12 and res['controls'][1]==res['controls'][0][::-1]
 assert rd(out/'checkpoint.json')==dict(files=73,last_id=32191)
 count=Counter()
 for scan,rec in zip(scans,rd(HERE/'public_index.json'),strict=True):
  assert scan['id']==str(rec['id'])
  ch='primary' if rec['vendor']=='drive' else 'other'
  z={s:h[ch] for s,_,h in inputs(mirror,rec)};m,n=z[1].shape
  a,b=z[1],z[-1]
  I=np.arange(1,n-1)
  pred={}
  for name,u,v in [('zero',0,0),('plus',1,-1),('minus',-1,1),('common',1,1)]:
   t,r=a[:,I+u],b[:,I+v]
   e=t-r
   pred[name]=np.array([e.var(1),np.mean(np.diff(e,axis=1)**2,axis=1),((t+r)/2).var(1),(t.var(1)+r.var(1))/2])
  shifts=[0,1,-1]
  q=[slice(0,m//2),slice(m//2,None)]
  parts=[]
  for j in range(2):
   train=q[1-j];test=q[j]
   name=min(('zero','plus','minus'),key=lambda nm:sum(pred[nm][0,train]))
   assert int(scan[['use_first','use_second'][j]])=={'zero':0,'plus':1,'minus':-1}[name]
   parts.append(pred[name][:,test])
  pred['adaptive']=np.hstack(parts)
  for name,v in pred.items():
   assert np.allclose(v[0]/4+v[2],v[3],atol=1e-13,rtol=1e-10)
   for k,s in zip(('height','edge','meanrq','rmsrq'),np.sqrt(v.mean(1))):check(scan[name+'_'+k],s)
  count.update(dict(files=1,n_rowpairs=m,pixels=m*(n-2)))
 for k,x in count.items():assert res[k]==x
 def compare(rows,q):
  assert len(rows)==int(q['n'])
  for name in ['zero','plus','minus','common','adaptive']:
   for term in ['height','edge','meanrq','rmsrq']:
    l=name+'_'+term
    x=[float(a[l]) for a in rows]
    y=[float(a['plus_'+term])-b for a,b in zip(rows,x)]
    check(q[l+'_median'],median(x))
    check(q['plus_minus_'+l+'_median'],median(y))
    assert int(q['plus_below_'+l])==sum(a<0 for a in y)
    assert int(q['plus_equal_'+l])==sum(a==0 for a in y)
 for v,q in res['summary'].items():compare([r for r in scans if r['vendor']==v],q)
 for q in rows(out/'groups.csv'):compare([r for r in scans if all(r[i]==q[i] for i in ('specimen','vendor','mode'))],q)
 print(dict(count))
 if (out/'job.json').exists():
  d=dict(verification_status='completed',result_sha256=PIN,proof_files_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix=='.csv' or p.name in ('protocol.md','checkpoint.json')},raw_replay=dict(count),raw_files_sha256_checked=73,program_sha256=res['program_sha256'],index_sha256=res['index_sha256'])
  (out/'verification.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':test(*map(Path,sys.argv[1:]))
