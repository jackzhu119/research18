"""R130 cross-check. Separate binary extraction, QR projection and regression, exact roster."""
import io, hashlib, json, sys, struct, csv, re
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import lstsq
from run_control import atomic_write

ROOT=Path(__file__).resolve().parent
PIN='97a0da4b40bf724f35ad8a0c28fe1bd8516673616e37aaa92273b7da75203242'
ALT=('zero','instant','fir9','unsigned','shuffle','integral','signed','copy')
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text())
def csvrows(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def near(x,y,why=''):
 if not np.isclose(float(x),float(y),rtol=2e-7,atol=1e-8): raise AssertionError((why,x,y))
def outside(folder,split='external_development'):
 for row in rd(ROOT/'public_index.json'):
  p=folder/str(row['id'])
  assert sha(p)==row['sha256']
  if row['split']!=split:continue
  u=p.read_bytes()
  if u[:2]==b'[D':
   head,body=u.split(b'#!',1);h=head.decode('latin1')
   N=len(body)//(256*256*4)
   y=np.frombuffer(body,dtype='<i4').reshape(N,256,256)
   key=re.findall(r'^Gr(\d)-Ch(\d)=DataSet-.+:.*?\r$',h,re.M)
   assert len(key)==N
   a={}
   for (i,c),v in zip(key,y,strict=True):
    st=h.split(f'[DataSet-{i}:{c}]')[1].split('\r\n\r\n')[0]
    get=lambda k:re.search(r'\r\n'+k+r'=(.*?)(?:\r\n|$)',st)[1]
    val=v.astype(float)*(float(get('Dim2Range'))/2**32)+(float(get('Dim2Min'))+float(get('Dim2Range'))/2)
    if get('Dim2Unit') in ('N','m'):val=val*1.e9
    a[int(i),int(c)]=val
   pair=lambda k:(a[0,k],a[1,k])
   yield row,pair(0),dict(zip(('Z-AxisSensor','Z-Axis'),(pair(7),pair(1))))
  else:
   assert struct.unpack_from('<h',u)[0]==5
   assert struct.unpack_from('<h',u,80)[0]==2
   cols,rows,n,zero=struct.unpack_from('<4i',u,132)
   assert (cols,rows)==(1024,1024) and n in (6,7) and not zero
   assert all(tag in u[384+4*n*rows*cols:] for tag in [b'HeightTrace',b'HeightRetrace',b'AmplitudeTrace',b'AmplitudeRetrace'])
   a=np.frombuffer(u,dtype='<f4',count=cols*rows*4,offset=384).reshape(4,rows,cols).astype(float)*1.e9
   yield row,(a[2],a[3]),{'Height':(a[0],a[1])}
def archived(z,manifest,table):
 m={r['id']:r for r in rd(manifest)['entries']}
 with ZipFile(z) as raw:
  def field(k):
   r=m[k];u=raw.read(r['path'])
   assert hashlib.sha256(u).hexdigest()==r['sha256']
   w,h=r['width'],r['height']
   x=np.frombuffer(u[-4*w*h:],'<f4').reshape(h,w).astype(float)
   if r['channel']=='Height Sensor':x*=r['z_coefficient']*(1 if r['z_unit']=='nm' else 1000.)
   return np.flipud(x)
  for row in csvrows(table):
   get=lambda tag:tuple(field(row[tag+'_'+v]) for v in ('forward','backward'))
   yield dict(id=row['scan'],specimen=row['day'],mode=row['mode'],vendor='flt'),get('feedback'),{'Height Sensor':get('sensor')}
def Q(x):
 k=np.arange(x.shape[1],dtype=float)
 H=np.linalg.qr(np.column_stack((k,np.ones_like(k))))[0]
 return x-(x@H)@H.T
def features(u,s):
 A=Q(cumulative_trapezoid(u[:,::s],axis=1,initial=0)[:,::s])
 b=Q(u)
 X=np.stack((A.flatten(),b.flatten()),axis=1)
 return X
def taps(e,s):
 w=np.pad(e[:,::s],[(0,0),(4,4)],mode='reflect')
 a=np.lib.stride_tricks.sliding_window_view(w,9,axis=1)[:,::s,:]
 return np.array([Q(z).ravel() for z in a.transpose(2,0,1)]).T
def scorefold(E,H,train,idx,rec):
 sl=[slice(None,len(E[0])//2),slice(len(E[0])//2,None)]
 f,b=sl[train],sl[1-train]
 s=(-1)**idx
 h0,h1=Q(H[0][f]),Q(H[1][f])
 assert np.sum(h0*h1)>=np.sum(h0*h1[:,::-1]) and int(rec['retrace_file_reversed'])==0
 e,g=E[idx][f],E[1-idx][b]; a,h=Q(H[idx][f]).ravel(),Q(H[1-idx][b])
 U,V=features(e,s),features(g,-s)
 theta=lstsq(U,a,lapack_driver='gelsy')[0]
 near(theta[0],rec['I_gain_pixel']);near(theta[1],rec['P_gain'])
 y=h.ravel(); pred=V@theta
 rr=dict(signed=pred,unsigned=V@([-theta[0],theta[1]]),zero=np.zeros_like(y),copy=Q(H[idx][b]).ravel(),
   shuffle=np.roll(pred.reshape(h.shape),len(h)//2,axis=0).ravel())
 for k,m in enumerate(['integral','instant']):
  rr[m]=V[:,k]*((U[:,k]@a)/(U[:,k]@U[:,k]))
 B=taps(e,s)
 w=lstsq(B,a,lapack_driver='gelsy')[0]
 rr['fir9']=taps(g,-s)@w
 near(y@y,rec['target_energy']);assert y.size==int(rec['n_pixels'])
 for m,v in rr.items():
  near((v-y)@(v-y),rec['sse_'+m],m)
 return y@y,{m:(v-y)@(v-y) for m,v in rr.items()}
def verify(run):
 d=rd(run/'results.json')
 assert rd(run/'status.json')['result_sha256']==sha(run/'results.json')==PIN
 assert all(sha(ROOT/k)==v for k,v in d['source_code_sha256'].items())
 assert d['protocol_sha256']==sha(run/'protocol.md') and all(sha(run/k)==v for k,v in d['proof_files_sha256'].items())
 z,manifest,folder=map(Path,rd(run/'job.json')['args'])
 table=run.parent/'round-33'/'complete_feedback_sources.csv'
 assert (sha(z),sha(manifest),sha(table))==(d['raw_archive_sha256'],d['manifest_sha256'],d['cohort_sha256'])
 assert sha(ROOT/'public_index.json')==d['public_index_sha256']
 h=csvrows(run/'history.csv');assert len(h)==129
 for row in h:
  i=int(row['round']);p=run.parent/('round-%02d'%i)
  if row['state']!='completed':assert i in [1,2,54];continue
  s=rd(p/'status.json')
  assert s['result_sha256']==row['result_sha256']==sha(p/'results.json')
  assert sha(p/'review.md')==row['review_sha256'] and sha(s['program'])==row['program_sha256']
 attempts=run.parent/'attempts'/'round-130'/'01'
 assert rd(attempts/'status.json')['state']=='failed' and sha(attempts/'protocol.md')==d['protocol_sha256']
 assert not (attempts/'results.json').exists() and sha(attempts/'feedback_transfer.py')==d['program_sha256']
 assert rd(run/'checkpoint.json')['scans']==145
 scores={(x['scan'],x['height']):x for x in csvrows(run/'scans.csv')}
 assert len(scores)==d['per_scan_rows']==169
 F={(x['scan'],x['height'],int(x['train_block']),int(x['train_direction'])):x for x in csvrows(run/'folds.csv')}
 assert len(F)==d['technical_fold_rows']==676
 groups=defaultdict(list)
 outliers=[]
 count=Counter()
 import itertools
 for row,E,Y in itertools.chain(archived(z,manifest,table),outside(folder)):
  for target,H in Y.items():
   key=(str(row['id']),target)
   scan=scores.pop(key)
   assert scan['unit']==row['specimen'] and scan['dataset']==row['vendor'] and scan['mode']==row['mode']
   A=[scorefold(E,H,k,j,F.pop((*key,k,j))) for k in range(2) for j in range(2)]
   power=sum(v[0] for v in A)
   R={m:np.sqrt(sum(v[1][m] for v in A)/power) for m in ALT}
   for m,v in R.items():near(v,scan[m])
   near(scan['rms_nm'],np.sqrt(power/(2*H[0].size)))
   groups[scan['dataset'],row['mode'],target,scan['unit']].append(R)
   if target!='Z-Axis':
    count['original' if row['vendor']=='flt' else 'external']+=1
    if R['signed']>=min(R[m] for m in ALT[:5]):outliers.append(key[0])
    elif row['vendor']!='flt':count['external_win']+=1
 assert not scores and not F and len(groups)==len(csvrows(run/'units.csv'))
 prim=[]
 for r in csvrows(run/'units.csv'):
  L=groups[r['dataset'],r['mode'],r['height'],r['unit']]
  assert len(L)==int(r['n'])
  for m in ALT:
   near(np.median([a[m] for a in L]),r[m])
   if m!='signed':near(np.median([a[m]-a['signed'] for a in L]),r['advantage_'+m])
  passes=all(np.median([a['signed']-a[m] for a in L])<0 for m in ALT[:5])
  assert str(passes)==r['passes_controls']
  if r['dataset']!='flt' and r['height']!='Z-Axis':prim.append(bool(passes))
 assert len(prim)==5 and all(prim)==d['primary_supported']
 return dict(verification_status='completed',result_sha256=PIN,verification_implementation_sha256=sha(__file__),
  proof_files_sha256=d['proof_files_sha256'],replayed_folds=676,recomputed_outputs=169*4*8,sample_mode_endpoints=5,
  primary_supported=all(prim),scan_counters=count,scan_control_exceptions=outliers,prior_attempt_files={q.name:sha(q) for q in attempts.iterdir() if q.is_file()},
  historical_receipts=126,historical_program_pins=80,new_real_acquisitions=0)
if __name__=='__main__':
 run=Path(sys.argv[1]).resolve();v=verify(run);atomic_write(run/'verification.json',v)
 print({k:z for k,z in v.items() if k not in ('prior_attempt_files','proof_files_sha256')})
