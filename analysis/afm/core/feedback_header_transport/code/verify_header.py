"""Reconstruct binarywave v5 channels, header rules and all primary scores without the forecasting module."""
import csv,json,sys,hashlib,re,struct
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import detrend
ROOT=Path(__file__).resolve().parent
PIN='61ac0c49ea3e8267ac072a48834a362ed45d77fd18705fa01e1b9beba9254c2b'
METHODS=('zero','flip','wrong','raw','nominal','initial','calibrated','delay','physics')
def rd(p):return json.loads(Path(p).read_bytes())
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def near(x,y):
 if not np.isclose(float(x),float(y),rtol=3e-7,atol=2e-10):raise AssertionError((x,y))
def binary(p,row):
 buf=(p/str(row['id'])).read_bytes()
 assert hashlib.sha256(buf).hexdigest()==row['sha256'] and len(buf)==row['bytes']
 get=lambda spec,off:struct.unpack_from('<'+spec,buf,off)
 L=get('15i',4)
 x,y,c,n=get('4i',132)
 assert x==row['x'] and y==row['y'] and c==len(row['channels']) and n==0
 assert get('h',0)[0]==5 and get('h',80)[0]==2 and L[0]==320+x*y*c*4
 start=64+L[0]+L[1]
 note=buf[start:start+L[2]].decode('latin1')
 start=64+sum(L[:10])
 labs=[buf[start+32*k:start+32*(k+1)].split(b'\x00')[0].decode() for k in range(1,c+1)]
 assert L[10]==32*(c+1) and labs==[a for a,u in row['channels']]
 cube=np.frombuffer(buf,'<f4',x*y*c,384).reshape(c,y,x)
 fields={}
 updates=[]
 for l in note.split('\r'):
  s=re.fullmatch(r'([^:]+):\s*(.*?)\s*',l)
  if not s:continue
  k,v=s[1].strip(),s[2]
  if '@Line:' in v:
   n,t=v.split('@Line:')
   updates.append([k,int(t),float(n)])
  else:fields[k]=v
 arr={s:cube[i].astype(float)*1.e9 for i,s in enumerate(labs) if s.startswith(('Height','Amplitude','ZSensor'))}
 return fields,updates,arr
def schedule(d,ev,n,m):
 hz=float(d['Sample Rate']) if d.get('Sample Rate') else float(d['ScanSpeed'])/(float(d['ScanSize'])/n)
 down=int(d['ScanDown'])
 origin=int(d['ScanLines'])-m if down else 0
 G=[]
 for pos in range(origin,origin+m):
  valid=[value for k,j,value in ev if k=='IntegralGain' and ((j>=pos) if down else (j<=pos))]
  G.append(valid[-1] if valid else float(d['IntegralGain']))
 return np.array(G)[:,None],hz,float(d['ZPiezoSens'])/float(d['AmpInvOLS'])
def proj(a):return detrend(a,type='linear',axis=1)
def verify(run,p):
 v=rd(run/'results.json')
 assert PIN==sha(run/'results.json')
 if (run/'status.json').exists():assert rd(run/'status.json')['result_sha256']==PIN
 for k,f in [('source_sha256',ROOT),('proof_files_sha256',run)]:
  for name,h in v[k].items():assert sha(f/name)==h
 assert sha(run/'protocol.md')==sha(ROOT/'protocol.md') and rd(run/'checkpoint.json')['files']==111
 roster=rd(ROOT/'public_index.json')
 assert len(set(q['sha256'] for q in roster))==123
 C=rd(ROOT/'frozen_constants.json')
 assert set(a['id'] for a in C['files'])==set(a['id'] for a in roster if a['specimen']=='C47')
 assert C['fixed_ratio']==-100
 for key,formula in [('ratio',lambda a:a['gain']*a['sample_hz']/a['gain_set']/a['scale']),('uncorrected',lambda a:a['uncorrected']),('delay',lambda a:-a['instant']/a['sample_hz']/a['gain'])]:
  near(median(formula(a) for a in C['files']),C['calibration'][key])
 K=C['calibration']
 D={(int(a['id']),a['target'],a['direction']):a for a in rows(run/'directions.csv')}
 S={(int(a['id']),a['target']):a for a in rows(run/'scans.csv')}
 E=rd(run/'events.json')
 groups=defaultdict(list);counts=Counter()
 for r in roster:
  if r['split']!='prospective':continue
  ix=r['id'];n=r['x'];m=r['y']
  d,ev,z=binary(p,r)
  assert E.pop(str(ix))==ev and d['ImagingMode']=='AC Mode'
  G,f,R=schedule(d,ev,n,m)
  stats=defaultdict(Counter)
  for direction,s in [('Trace',1),('Retrace',-1)]:
   if 'Amplitude'+direction not in z:continue
   a=z['Amplitude'+direction]
   integ=proj(cumulative_trapezoid(a[:,::s],axis=1,initial=0)[:,::s])
   x=integ*G*(-100*R/f)
   solo=integ*G*K['uncorrected']/f
   pred=dict(zero=x*0,flip=-x,wrong=x[(np.arange(m)-m//2)%m],raw=solo,nominal=x*(f/(2*float(d['ScanRate'])*n)),initial=x*(float(d['IntegralGain'])/G),
     calibrated=x*(-K['ratio']/100),delay=x+100*R*G*K['delay']*proj(a),physics=x)
   for lab in ('Height','ZSensor'):
    if lab+direction not in z:continue
    t=z[lab+direction];y=proj(t)
    row=D.pop((ix,lab,direction))
    for key,value in [('f',f),('z_over_amp',R),('min_gain',G.min()),('max_gain',G.max()),('x',n),('y',m),('down',int(d['ScanDown'])),('updates',sum(k=='IntegralGain' for k,j,u in ev))]:near(value,row[key])
    calc=dict(yy=np.sum(y*y),xx=np.sum(x*x),xy=np.sum(y*x),centered_power=np.sum((t-t.mean(axis=1,keepdims=True))**2),pixels=x.size)
    for key,q in pred.items():calc['sse_'+key]=np.sum((q-y)**2)
    for key,value in calc.items():near(value,row[key])
    stats[lab].update(calc);counts['directions_'+lab]+=1
  for lab,w in stats.items():
   a=S.pop((ix,lab));assert a['unit']==r['specimen'] and a['instrument']==r['vendor']
   scale=w['xy']/w['xx'];yy=w['yy']
   b=dict(row_rms_nm=np.sqrt(yy/w['pixels']),retained=yy/w['centered_power'],scale=scale,
    oracle=np.sqrt(max(0,1-scale*w['xy']/yy)),scale_err=abs(scale-1)*np.sqrt(w['xx']/yy),
    error_nm=np.sqrt(w['sse_physics']/w['pixels']))
   for k in METHODS:b[k]=np.sqrt(w['sse_'+k]/yy)
   for k,u in b.items():near(a[k],u)
   groups[r['specimen'],lab].append(b)
   counts['files_'+lab]+=1
   if lab=='Height':
    for k in METHODS[:-1]:counts['wins_'+k]+=int(b['physics']<b[k])
    if any(k=='IntegralGain' for k,j,u in ev):
     counts['changed']+=1;counts['event_wins']+=int(b['physics']<b['initial'])
 assert not D and not S and not E
 for z in rows(run/'groups.csv'):
  q=groups.pop((z['unit'],z['target']))
  assert int(z['n'])==len(q)
  for k in q[0]:near(z[k],median(x[k] for x in q))
  near(z['worst'],max(x['physics'] for x in q))
  diffs={}
  for k in METHODS[:-1]:
   diffs[k]=median(x[k]-x['physics'] for x in q)
   near(z['over_'+k],diffs[k])
  b=bool(min(diffs[k] for k in ['zero','flip','wrong'])>0);t=bool(diffs['raw']>0)
  assert str(b)==z['basic'] and str(t)==z['transfer']
  if z['target']=='Height':
   counts['basic_units']+=int(b)
   if z['instrument']!='cypher':counts['transfer_units']+=int(t)
 assert not groups and v['verdict']==dict(basic=counts['basic_units']==13,transfer=counts['transfer_units']==12)
 assert counts['directions_Height']==147 and counts['directions_ZSensor']==129
 assert v['controls']['known']<1e-12 and abs(v['controls']['flip']-2)<1e-12
 return dict(verification_status='completed',verifier_sha256=sha(__file__),proof_files_sha256=v['proof_files_sha256'],result_sha256=PIN,
    new_real_acquisitions=0,public_only=True,counters=counts,errors_checked=276*9)
if __name__=='__main__':
 r=Path(sys.argv[1]).resolve();p=Path(sys.argv[2]) if len(sys.argv)>2 else Path(rd(r/'job.json')['args'][0])
 v=verify(r,p);(r/'verification.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
