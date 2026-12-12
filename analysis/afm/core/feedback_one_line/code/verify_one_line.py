"""Independent moment and centered cumulative quadrature checks of all anchor choices."""
from pathlib import Path
import itertools,sys
from collections import defaultdict,Counter
import numpy as np
from scipy.linalg import lstsq
from scipy.integrate import cumulative_trapezoid
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'feedback_transfer'),str(HERE.parent/'feedback_paired_slope')]
from verify_transfer import archived,outside,csvrows,sha,near,rd,Q
from verify_slope import contrast,center
from run_control import atomic_write

PIN='a93e963f9d164ba69dc64a41a15e6200b3f5da5842e4919de6292ad00c48adf2'
def replay(E,H,refrow=0):
 n,w=E[0].shape
 x=np.arange(w)/(w-1)-.5
 T=(center(H[0])+center(H[1]))/2
 D=[(center(cumulative_trapezoid(a[:,::s],initial=0,axis=-1)[:,::s]),center(a)) for s,a in zip((1,-1),E)]
 B=[(a+b)/2 for a,b in zip(*D)]
 P=[[Q(y) for y in d] for d in D]
 Y=[Q(h) for h in H]
 dot=lambda a,b:np.einsum('ij,ij->i',a,b)
 def IP(i,j):
  return sum(dot(u[i],u[j]) for u in P)
 a=IP(0,0);b=IP(0,1);c=IP(1,1)
 f,g=[sum(dot(v[j],h) for v,h in zip(P,Y)) for j in (0,1)]
 det=a*c-b*b
 assert np.all(det>0)
 d=(f*c-b*g)/det;e=(g*a-b*f)/det
 s=contrast(T)-d*contrast(B[0])-e*contrast(B[1])
 k=refrow
 select=np.arange(n)!=k
 val=T[select]
 def adjust(V):return (V+contrast((T-V)[k:k+1])[0]*x)
 def exactfit(u,h):
  m=np.column_stack([a[k] for a in u]+[x])
  w=lstsq(m,h[k],lapack_driver='gelsy')[0][:-1]
  return sum(y*t for y,t in zip(u,w))
 joint=exactfit([*D[0],*D[1]],T)
 single=[adjust(exactfit(u,center(h))) for u,h in zip(D,H)]
 j=np.argmin([np.linalg.norm(T[k]-z[k]) for z in single])
 shared=d[k]*B[0]+e[k]*B[1]+s[k]*x
 q=dict(zero=val*0,copy=np.broadcast_to(T[k],val.shape),direct=adjust(joint)[select],one=single[j][select],
        separate=((single[0]+single[1])/2)[select],pure=adjust(f[k]/a[k]*B[0])[select],shared=shared[select],wrong=np.roll(shared[select],(n-1)//2,0))
 rms=lambda v:np.linalg.norm(v)/np.sqrt(v.size)
 r=dict(I_pixel=d[k],P_gain=e[k],dir_used=j,ref_bias=s[k],rms_nm=rms(val),min_sv=np.sqrt(1-abs(b[k])/np.sqrt(a[k]*c[k])))
 for name,V in q.items():
  r['rmse_'+name]=rms(val-V)
  r['slope_'+name]=rms(contrast(val)-contrast(V))
  r['profile_'+name]=rms((np.linalg.norm(V,axis=1)-np.linalg.norm(val,axis=1))/np.sqrt(w))
  r['rel_'+name]=rms(val-V)/r['rms_nm']
 sensitivity={}
 for metric,Z in [('rmse',[*B,np.broadcast_to(x,T.shape),T]),('slope',[contrast(v)[:,None] for v in [*B,np.broadcast_to(x,T.shape),T]])]:
  R=[d,e,s,-np.ones(n)]
  err=np.zeros(n,np.longdouble)
  for i in range(4):
   for j in range(i+1):
    z=np.sum(Z[i]*Z[j],axis=1,dtype=np.longdouble)
    err+=np.longdouble(R[i])*R[j]*(z.sum()-z)*(1+(i!=j))
  err=np.sqrt(np.maximum(err,0)/(Z[0].shape[1]*(n-1)))
  sensitivity[metric+'_median']=np.median(err)
  sensitivity[metric+'_worst']=err.max()
  sensitivity[metric+'_first']=err[0]
  sensitivity[metric+'_worst_row']=np.argmax(err)
  h=int(np.argmax(err))
  test=np.arange(n)!=h
  direct=Z[0]*d[h]+Z[1]*e[h]+Z[2]*s[h]-Z[3]
  near(rms(direct[test]),err[h])
 return r,sensitivity
def verify(run):
 p=rd(run/'results.json')
 assert sha(run/'results.json')==rd(run/'status.json')['result_sha256']==PIN
 assert sha(run/'protocol.md')==sha(HERE/'protocol.md')
 assert sha(HERE/'feedback_one_line.py')==p['program_sha256']
 for base,tag in [(HERE.parent,'source_sha256'),(run,'proof_files_sha256')]:
  for name,h in p[tag].items():assert sha(base/name)==h
 assert p['previous']==sha(run.parent/'round-131'/'results.json')
 z,m,folder=map(Path,rd(run/'job.json')['args'])
 tab=run.parent/'round-33'/'complete_feedback_sources.csv'
 assert p['raw_sha256']==sha(z) and p['manifest_sha256']==sha(m) and p['cohort_sha256']==sha(tab)
 scans={(r['scan'],r['height']):r for r in csvrows(run/'scans.csv')}
 choices={(r['scan'],r['height']):r for r in csvrows(run/'sensitivity.csv')}
 total=0;groups=defaultdict(list)
 counts=Counter()
 for meta,E,Y in itertools.chain(archived(z,m,tab),outside(folder)):
  for label,H in Y.items():
   k=(str(meta['id']),label)
   A=scans.pop(k);B=choices.pop(k);n=len(E[0])
   assert n==int(B['n_choices'])==int(A['n_lines']) and A['ref']=='0' and A['train_rank']=='2' and B['rank_deficient']=='0'
   total+=n
   r,s=replay(E,H)
   for name,value in r.items():near(value,A[name],name)
   for name,value in s.items():
    if not np.isclose(float(value),float(B[name]),rtol=1.e-6,atol=2.e-7):raise AssertionError((name,k,value,B[name]))
   groups[meta['vendor'],meta['mode'],label,meta['specimen']].append(r)
   if meta['vendor']!='flt' and label!='Z-Axis':
    counts['ext']+=1
    counts['rmse_better_direct']+=int(r['rmse_shared']<r['rmse_direct'])
    counts['slope_better_one']+=int(r['slope_shared']<r['slope_one'])
    counts['both_copy_and_wrong']+=int(all(r[a+'_shared']<r[a+'_'+m] for m in ['copy','wrong'] for a in ['slope','rmse']))
 assert not scans and not choices and total==p['anchor_choices']
 for row in csvrows(run/'units.csv'):
  g=groups.pop((row['dataset'],row['mode'],row['height'],row['unit']))
  assert len(g)==int(row['n'])
  for s in g[0]:
   if s.startswith(('rmse_','slope_','profile_','rel_')):near(np.median([x[s] for x in g]),row[s])
  for label,items in [('usable',[]),('main',[('rmse','direct'),('slope','one')])]:
   passed=True
   for a,b in items+list(itertools.product(['slope','rmse'],['copy','wrong'])):
    diff=np.median([x[a+'_'+b]-x[a+'_shared'] for x in g])
    passed=passed and diff>0;near(diff,row[a+'_over_'+b])
   assert str(passed)==row[label]
   if row['dataset']!='flt' and row['height']!='Z-Axis':counts[label]+=int(passed)
 assert not groups and counts['ext']==36 and p['endpoints']=={l:counts[l]==5 for l in ['main','usable']}
 assert rd(run/'checkpoint.json')['series']==169
 return dict(verification_status='completed',result_sha256=PIN,proof_files_sha256=p['proof_files_sha256'],verifier_sha256=sha(__file__),
     scans=145,technical_sets=169,all_anchor_choices=total,score_replays=169*8*4,counts=counts,new_real_acquisitions=0)
if __name__=='__main__':
 run=Path(sys.argv[1]).resolve();v=verify(run);atomic_write(run/'verification.json',v);print(v)
