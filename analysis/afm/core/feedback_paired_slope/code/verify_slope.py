"""R131 independent end-contrast calculation, plus full row reconstruction by reversed-time integration."""
import sys,itertools,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.integrate import cumulative_trapezoid
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'feedback_transfer'))
from verify_transfer import archived,outside,near,sha,rd,csvrows
from run_control import atomic_write
PIN='2e67bfa31be69ade4ba14872528b6e5b8587866e97b992442afd35db4e9ae8c6'
meth=('zero','carry','single','pair','offset','pure','wrong_row')
def center(a):return a-np.mean(a,axis=1)[:,None]
def moment(a):
 n=a.shape[1];j=np.arange(1,n)
 return ((a[:,1:]+a[:,:-1])@(j*(n-j)))*(3/(n*(n+1)))
def contrast(a):
 n=a.shape[1];x=np.arange(n)-(n-1)/2
 return a@x*(12/(n*(n+1)))
def fold(e,h,k,weights,r):
 n,L=h[0].shape
 target=(center(h[0])+center(h[1]))/2
 y=contrast(target)
 i=np.arange(n)
 fit=(i<n//2) if k==0 else (i>=n//2)
 test=~fit
 v,p,u=np.mean(weights,axis=0)
 for a,w in zip([v,p,u],['I_pixel','P','pure_pixel']):near(a,r[w])
 J=[center(cumulative_trapezoid(f[:,::s],axis=1,initial=0)[:,::s]) for s,f in zip([1,-1],e)]
 A=[v*g+p*center(f) for g,f in zip(J,e)]
 slopes=[p*contrast(f)+sign*v*moment(f) for f,sign in zip(e,[1,-1])]
 for q,z in zip(A,slopes):assert np.allclose(contrast(q),z,atol=1.e-7,rtol=1.e-7)
 C=(A[0]+A[1])*.5;z=(slopes[0]+slopes[1])/2
 adj=[np.mean(y[fit]-a[fit]) for a in (*slopes,z)]
 j=min(range(2),key=lambda l:np.std((y-slopes[l])[fit]))
 assert j==int(r['single_dir'])
 avg=y[fit].mean()
 for a,w in zip((adj[j],adj[2],avg),('single_offset_nm','offset_nm','train_mean_nm')):near(a,r[w])
 X=(np.arange(L)/(L-1)-.5)[None,:]
 b=C[test]-z[test,None]*X
 P=[b,b+avg*X,A[j][test]+adj[j]*X,C[test],C[test]+adj[2]*X,(J[0]+J[1])[test]*(u/2),np.roll(C[test],n//4,axis=0)]
 S=[np.zeros(n//2),np.full(n//2,avg),slopes[j][test]+adj[j],z[test],z[test]+adj[2],u*(moment(e[0])-moment(e[1]))[test]/2,np.roll(z[test],n//4)]
 values={'row_power':np.sum(target[test]**2),'ends_power':np.sum(y[test]**2),'line_power':np.sum((y[test,None]*X)**2)}
 for a,Y,D in zip(meth,P,S):
  values['ends_'+a]=np.sum((D-y[test])**2)
  values['row_'+a]=np.sum((Y-target[test])**2)
 for a,v in values.items(): near(v,r[a],a)
 return values
def verify(run):
 r=rd(run/'results.json')
 assert sha(run/'results.json')==rd(run/'status.json')['result_sha256']==PIN
 for a,s in r['proof_files_sha256'].items():assert sha(run/a)==s
 assert sha(here/'feedback_paired_slope.py')==r['program_sha256']
 assert sha(here/'protocol.md')==r['protocol_sha256']==sha(run/'protocol.md')
 assert sha(here/'theory.md')==r['theory_sha256']
 assert rd(run/'checkpoint.json')['channels']==169
 old=run.parent/'round-130';table=run.parent/'round-33'/'complete_feedback_sources.csv'
 assert r['folds_130']==sha(old/'folds.csv') and sha(old/'verification.json')==r['verification_130']
 z,manifest,mirror=map(Path,rd(run/'job.json')['args'])
 assert sha(z)==r['raw_sha256'] and sha(manifest)==r['manifest_sha256'] and sha(table)==r['cohort_sha256']
 assert sha(here.parent/'feedback_transfer'/'public_index.json')==r['public_index_sha256']
 co=defaultdict(list)
 def key(a):return (a['scan'],a['height'],int(a['train_block']))
 for x in csvrows(old/'folds.csv'):co[key(x)].append([float(x[a]) for a in ('I_gain_pixel','P_gain','pure_I_gain_pixel')])
 F={key(x):x for x in csvrows(run/'folds.csv')}
 T={(x['scan'],x['height']):x for x in csvrows(run/'scans.csv')}
 records=defaultdict(list);count=Counter()
 for meta,e,H in itertools.chain(archived(z,manifest,table),outside(mirror)):
  for label,h in H.items():
   k=(str(meta['id']),label)
   w=T.pop(k)
   assert (meta['vendor'],meta['mode'],meta['specimen'])==(w['dataset'],w['mode'],w['unit'])
   pieces=[fold(e,h,b,co.pop((*k,b)),F.pop((*k,b))) for b in (0,1)]
   S=lambda a:sum(q[a] for q in pieces)
   stats=dict(line_fraction=S('line_power')/S('row_power'),slope_rms_nm=np.sqrt(S('ends_power')/len(e[0])),row_rms_nm=np.sqrt(S('row_power')/e[0].size))
   for a in meth:
    stats['slope_'+a]=np.sqrt(S('ends_'+a)/len(e[0]))
    stats['rmse_'+a]=np.sqrt(S('row_'+a)/e[0].size)
    stats['err_'+a]=np.sqrt(S('row_'+a)/S('row_power'))
   for a,v in stats.items():near(v,w[a])
   records[meta['vendor'],meta['mode'],label,meta['specimen']].append(stats)
   if meta['vendor']!='flt' and label!='Z-Axis':
    count['paired_scans']+=int(stats['slope_pair']<min(stats['slope_zero'],stats['slope_carry']))
    count['corrected_scans']+=int(stats['slope_offset']<min(stats['slope_zero'],stats['slope_carry'],stats['slope_single']))
 assert not co and not F and not T
 units=csvrows(run/'units.csv')
 assert len(records)==len(units)
 for a in units:
  rows=records.pop((a['dataset'],a['mode'],a['height'],a['unit']))
  assert len(rows)==int(a['n'])
  for name in rows[0]:near(np.median([q[name] for q in rows]),a[name])
  for method,base in [('pair',('zero','carry')),('offset',('zero','carry','single'))]:
   gain=[]
   for b in base:
    d=np.median([q['slope_'+b]-q['slope_'+method] for q in rows]);gain.append(d)
    near(d,a[method+'_over_'+b])
   ok=bool(min(gain)>0)
   assert str(ok)==a['pass_'+method]
   if a['dataset']!='flt' and a['height']!='Z-Axis':count[method]+=int(ok)
 assert {m:count[m]==5 for m in ('pair','offset')}==r['decisions']
 assert np.isclose(r['controls']['fixed_raw'],22*(2*1.25*74)**2)
 assert r['controls']['fixed_calibrated']<1.e-18 and r['controls']['common']<1.e-18 and r['controls']['arbitrary']>1
 return dict(verification_status='completed',result_sha256=PIN,proof_files_sha256=r['proof_files_sha256'],verifier_sha256=sha(__file__),technical_folds=338,replayed_contrasts=338*len(meth),replayed_row_scores=338*len(meth),external_group_total=5,external_scan_total=36,passes=count,new_real_acquisitions=0)
if __name__=='__main__':
 run=Path(sys.argv[1]).resolve()
 v=verify(run);atomic_write(run/'verification.json',v);print(v)
