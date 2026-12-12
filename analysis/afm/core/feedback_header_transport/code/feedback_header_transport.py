"""R133. Forecast controller exports on new AFM observations using header calibration only."""
from pathlib import Path
import sys,time,shutil,csv,hashlib,json,io,re,os
import numpy as np
from igor2.binarywave import load

ROOT=Path(__file__).resolve().parent
INDEX='a3de55a1f6fec840c29e2d3b68d66bba6d5b6ee2d3311901eeb7bf6ce55985e6'
CONST='a904a07988843b7286b1a2262c543bc886757ce1e2b3cd7cf3d74d875c9d8bb1'
METHODS=['zero','flip','wrong','raw','nominal','initial','calibrated','delay','physics']
def read(p):return json.loads(Path(p).read_bytes())
def write(p,a):
 p=Path(p);tmp=p.with_suffix('.part')
 tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 os.replace(tmp,p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(path,data):
 with path.open('w',newline='') as f:
  u=csv.DictWriter(f,fieldnames=list(data[0]));u.writeheader();u.writerows(data)
def metadata(w):
 vals={};changes=[]
 for line in w['note'].decode('latin1').split('\r'):
  if ':' not in line:continue
  k,t=map(str.strip,line.split(':',1))
  if '@Line:' in t:
   v,i=t.split('@Line:');changes.append([k,int(i),float(v)])
  else:vals[k]=t
 return vals,changes
def extract(folder,rec):
 data=(Path(folder)/str(rec['id'])).read_bytes()
 assert hashlib.sha256(data).hexdigest()==rec['sha256']
 b=load(io.BytesIO(data));assert b['version']==5
 w=b['wave'];v=w['wData']
 n,m=rec['x'],rec['y']
 labels=[a.decode('ascii') for a in w['labels'][2][1:]]
 assert labels==[j[0] for j in rec['channels']] and v.shape==(n,m,len(labels))
 d,e=metadata(w)
 assert d['ImagingMode']=='AC Mode' and float(d['ProportionalGain'])==0
 assert int(d['ScanPoints'])==n and int(d['ScanLines'])>=m
 def channel(label):
  assert rec['channels'][labels.index(label)][1]=='m'
  z=v[:,:,labels.index(label)].T.astype(np.float64)*1e9
  assert np.isfinite(z).all()
  return z
 return d,e,{a:channel(a) for a in labels if a.startswith(('Height','ZSensor','Amplitude'))}
def factors(d,events,n,m):
 down=int(d['ScanDown'])
 assert down in (0,1)
 line=np.arange(int(d['ScanLines'])-m,int(d['ScanLines'])) if down else np.arange(m)
 gain=float(d['IntegralGain'])*np.ones(m)
 for key,j,value in events:
  if key=='IntegralGain':gain[line<=j if down else line>=j]=value
 f=float(d['Sample Rate']) if 'Sample Rate' in d else n*float(d['ScanSpeed'])/float(d['ScanSize'])
 ratio=float(d['ZPiezoSens'])/float(d['AmpInvOLS'])
 assert gain.min()>0 and f>0 and ratio>0
 return gain,f,ratio
def P(a):
 t=np.arange(a.shape[1],dtype=float);t-=t.mean()
 return a-a.mean(axis=1,keepdims=True)-np.outer(a@t,t/(t@t))
def PI(a,s,G,f,ratio,K,ig0,nominal):
 q=np.cumsum((a[:,1:]+a[:,:-1])*.5,axis=1)
 base=P(np.pad(q,((0,0),(1,0))))*s
 w=K['fixed_ratio']*ratio
 gain=G[:,None]
 X=w*gain/f*base
 return dict(zero=np.zeros_like(X),flip=-X,wrong=np.roll(X,len(X)//2,axis=0),raw=K['calibration']['uncorrected']*gain/f*base,
             nominal=w*gain/nominal*base,initial=w*ig0/f*base,calibrated=X*(K['calibration']['ratio']/K['fixed_ratio']),
             delay=X-w*gain*K['calibration']['delay']*P(a),physics=X)
def dot(a,b):return float(np.einsum('ij,ij->',a,b))
def evaluate(info,G,f,ratio,K,d,S):
 lines=[]
 for lab,s in [('Trace',1),('Retrace',-1)]:
  if 'Amplitude'+lab not in S:continue
  A=S['Amplitude'+lab]
  V=PI(A,s,G,f,ratio,K,float(d['IntegralGain']),2*A.shape[1]*float(d['ScanRate']))
  for chan in ['Height','ZSensor']:
   if chan+lab not in S:continue
   z=S[chan+lab];y=P(z)
   centered=z-z.mean(axis=1,keepdims=True)
   x=V['physics']
   assert dot(x,x)>0 and dot(y,y)>0
   v=dict(**info,target=chan,direction=lab,pixels=z.size,centered_power=dot(centered,centered),yy=dot(y,y),xx=dot(x,x),xy=dot(y,x))
   for method,a in V.items():v['sse_'+method]=dot(y-a,y-a)
   lines.append(v)
 return lines
def combine(info,rows,channel):
 subset=[v for v in rows if v['target']==channel]
 assert subset
 total=lambda k:sum(r[k] for r in subset)
 xy,xx,yy=map(total,('xy','xx','yy'))
 scale=xy/xx
 orth=yy-xy*xy/xx
 assert np.isclose(orth+(1.-scale)**2*xx,total('sse_physics'),rtol=1.e-8)
 r=dict(**info,target=channel,dirs=len(subset),n=total('pixels'),row_rms_nm=np.sqrt(yy/total('pixels')),
        retained=yy/total('centered_power'),scale=scale,oracle=np.sqrt(max(0.,orth)/yy),scale_err=np.sqrt(xx/yy)*abs(scale-1.),
        error_nm=np.sqrt(total('sse_physics')/total('pixels')))
 for k in METHODS:r[k]=np.sqrt(total('sse_'+k)/yy)
 return r
def groups(scans):
 out=[]
 for unit,label in sorted(set((v['unit'],v['target']) for v in scans)):
  Q=[r for r in scans if r['unit']==unit and r['target']==label]
  key=Q[0]['instrument']
  z=dict(instrument=key,unit=unit,target=label,n=len(Q))
  for k in ['row_rms_nm','retained','error_nm','scale','scale_err','oracle']+METHODS:
   z[k]=np.median([r[k] for r in Q])
  for k in METHODS[:-1]:z['over_'+k]=np.median([r[k]-r['physics'] for r in Q])
  z['basic']=all(z['over_'+k]>0 for k in ['zero','flip','wrong'])
  z['transfer']=bool(z['over_raw']>0)
  z['worst']=max(r['physics'] for r in Q)
  out.append(z)
 return out
def controls(K):
 d=dict(ScanDown='1',ScanLines='11',IntegralGain='8',ScanSize='.000004',ScanSpeed='.000012',ZPiezoSens='6e-8',AmpInvOLS='3e-8')
 G,f,r=factors(d,[('IntegralGain',9,12),('IntegralGain',6,11),('IntegralGain',6,3)],20,6)
 assert list(G)==[3,3,12,12,12,8] and np.isclose(f,60) and r==2
 rnd=np.random.default_rng(133);e=rnd.normal(size=(6,20));x=np.arange(20)
 v=PI(e,-1,G,f,r,K,8,50)
 # Integrate in descending time with the same trapezoids, add a nuisance line.
 z=np.zeros_like(e)
 for j in range(18,-1,-1):z[:,j]=z[:,j+1]-100*G*r*(e[:,j]+e[:,j+1])/(2*f)
 z+=rnd.normal(size=(6,1))*x+rnd.normal(size=(6,1))
 a=np.linalg.norm(P(z)-v['physics'])/np.linalg.norm(P(z))
 b=np.linalg.norm(P(z)-v['flip'])/np.linalg.norm(P(z))
 assert a<1e-12 and b>1.99 and np.linalg.norm(v['initial']-P(z))>1.
 return dict(known=a,flip=b)
def main(folder,out):
 t=time.monotonic();out.mkdir(exist_ok=True)
 assert sha(ROOT/'public_index.json')==INDEX and sha(ROOT/'frozen_constants.json')==CONST
 K=read(ROOT/'frozen_constants.json')
 roster=read(ROOT/'public_index.json')
 assert len(set(a['sha256'] for a in roster))==len(roster)==123
 shutil.copyfile(ROOT/'protocol.md',out/'protocol.md')
 samples=[a for a in roster if a['split']=='prospective']
 assert len(samples)==111
 controls0=controls(K)
 scans=[];directions=[];events={}
 for i,a in enumerate(samples,1):
  d,e,S=extract(folder,a);n,m=a['x'],a['y']
  G,f,r=factors(d,e,n,m)
  events[str(a['id'])]=e
  info=dict(id=a['id'],unit=a['specimen'],instrument=a['vendor'],x=n,y=m,full_lines=int(d['ScanLines']),
     down=int(d['ScanDown']),width_um=float(d['ScanSize'])*1.e6,f=f,source='recorded' if 'Sample Rate' in d else 'speed',
     scan_hz=float(d['ScanRate']),z_over_amp=r,first_gain=float(d['IntegralGain']),min_gain=G.min(),max_gain=G.max(),
     updates=sum(k=='IntegralGain' for k,_,_ in e))
  W=evaluate(info,G,f,r,K,d,S)
  directions.extend(W)
  for label in sorted(set(v['target'] for v in W)):scans.append(combine(info,W,label))
  if i%10==0 or i==len(samples):write(out/'checkpoint.json',dict(files=i,series=len(scans),elapsed=time.monotonic()-t))
 summary=groups(scans)
 heights=[r for r in summary if r['target']=='Height']
 assert len(heights)==13 and len(directions)==276
 assert sum(r['target']=='Height' for r in directions)==147
 for name,w in [('directions',directions),('scans',scans),('groups',summary)]:table(out/(name+'.csv'),w)
 write(out/'events.json',events)
 v=dict(round=133,files=len(samples),primary_direction_records=147,sensor_direction_records=129,controls=controls0,
   verdict=dict(basic=all(a['basic'] for a in heights),transfer=all(a['transfer'] for a in heights if a['instrument']!='cypher')),
   groups=heights,elapsed=time.monotonic()-t,new_real_acquisitions=0,program_sha256=sha(__file__),
   source_sha256={p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and not p.name.startswith('verify')},
   proof_files_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix=='.csv' or p.name in ['events.json','checkpoint.json']})
 write(out/'results.json',v)
if __name__=='__main__':
 if sys.argv[1]=='--test':print(controls(read(ROOT/'frozen_constants.json')))
 else:main(*map(Path,sys.argv[1:]))
