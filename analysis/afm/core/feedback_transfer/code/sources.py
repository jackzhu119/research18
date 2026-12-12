"""Access exact records in their deposited format. No downsampling or data selection."""
import csv, re, hashlib, json, io, zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RAW='0059afb1bb9c61377918903fe5847ce3f4cccf4cfead521de56ad3235899ff88'
INDEX='5b81072aec0c27957d2a77812d9cb43f7988168af410611c293cf11d5c582e95'
MANIFEST='56339b9a84dac7fbfea90cbb72774f1c63d99094ce2cdada5deb40410e9d58ed'
COHORT='cc9b0d2cc2103c06add7ede2d7210aa3d49c0ed6816a395e203fbf20b768e833'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def indexed():
 assert sha(HERE/'public_index.json')==INDEX
 D=read(HERE/'public_index.json')
 assert len({a['id'] for a in D})==len({a['sha256'] for a in D})==len(D)==73
 return D
def csvread(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_nid(buf):
 b,mark,t=buf.partition(b'#!')
 h=b.decode('latin1')
 rows=re.findall(r'^\[DataSet-(\d+):(\d+)\]\r\n([^\[]+)',h,re.M)
 assert mark and len(rows) in (8,10)
 n=256
 assert len(t)==len(rows)*n*n*4
 channels={}
 header=[]
 for j,(fr,c,details) in enumerate(rows):
  f=dict(x.split('=',1) for x in details.splitlines() if '=' in x)
  assert (f['Lines'],f['Points'],f['SaveBits'],f['SaveOrder'],f['SaveSign'])==('256','256','32','Intel','Signed')
  assert f['Frame']==('Scan forward','Scan backward')[int(fr)]
  assert f['Dim0Unit']==f['Dim1Unit']=='m' and float(f['Dim0Range'])==float(f['Dim1Range'])==2e-6
  name=f['Dim2Name'];unit=f['Dim2Unit']
  raw=np.frombuffer(t,dtype='<i4',count=n*n,offset=j*n*n*4).reshape(n,n)
  v=(raw.astype(float)/2**32+.5)*float(f['Dim2Range'])+float(f['Dim2Min'])
  if unit in ('m','N'):v*=1.e9
  channels[int(fr),int(c)]=v
  header.append((int(fr),int(c),name,unit))
 assert len(channels)==len(rows) and 'ScanTime=V[0.5,0.5,0]*[s,s,s]' in h
 assert all((s,1,'Z-Axis','m') in header and (s,7,'Z-AxisSensor','m') in header for s in range(2))
 mode='contact' if len(rows)==8 else 'tapping'
 feed=('Deflection','N') if mode=='contact' else ('Amplitude','V')
 assert all((s,0,*feed) in header for s in range(2))
 day=re.search(r'^Date=(\d+-\d+-\d+)',h,re.M)[1]
 date='-'.join(day.split('-')[::-1])
 dup=int(all(np.array_equal(channels[s,0],channels[s,2]) for s in range(2))) if mode=='tapping' else -1
 def pair(c):return tuple(channels[s,c] for s in range(2))
 return date,mode,512.,2.,'nN' if mode=='contact' else 'V',dup,pair(0),{'Z-AxisSensor':pair(7),'Z-Axis':pair(1)}
def load_ibw(buf):
 from igor2 import binarywave
 b=binarywave.load(io.BytesIO(buf))
 v=b['wave']
 assert b['version']==5 and v['wData'].shape in [(1024,1024,6),(1024,1024,7)]
 assert v['wData'].shape[2]==6 or v['labels'][2][7]==b'ZSensorRetrace'
 assert v['labels'][2][1:5]==[b'HeightTrace',b'HeightRetrace',b'AmplitudeTrace',b'AmplitudeRetrace']
 par={s.split(':',1)[0].strip():s.split(':',1)[1].strip() for s in v['note'].decode('latin1').split('\r') if ':' in s}
 def pair(i):return tuple(v['wData'][:,:,j].astype(float).T*1.e9 for j in (i,i+1))
 return par['Date'],'tapping',float(par['ScanRate'])*2048,float(par['ScanSize'])*1.e6,'nm',-1,pair(2),{'Height':pair(0)}
def public_records(folder,split):
 for row in indexed():
  if row['split']!=split:continue
  raw=(Path(folder)/str(row['id'])).read_bytes()
  assert hashlib.sha256(raw).hexdigest()==row['sha256']
  day,mode,rate,width,unit,dup,e,Y=(load_nid if row['vendor']=='drive' else load_ibw)(raw)
  assert mode==row['mode'] and all(np.isfinite(a).all() for a in (*e,*Y[next(iter(Y))]))
  yield dict(dataset=row['vendor'],mode=mode,scan=str(row['id']),unit=row['specimen'],day=day,
     size_um=width,rate_hz=rate,signal_unit=unit,duplicate_amplitude=dup),e,Y
def original_records(zip_path,prep,previous):
 assert sha(zip_path)==RAW and sha(prep)==MANIFEST and sha(previous)==COHORT
 m={x['id']:x for x in read(prep)['entries']}
 records=csvread(previous);assert len(records)==109 and len(set(r['scan'] for r in records))==109
 with zipfile.ZipFile(zip_path) as z:
  def source(k,kind,d):
   r=m[k];b=z.read(r['path']);assert hashlib.sha256(b).hexdigest()==r['sha256']
   assert r['direction']==d and r['channel']==kind
   pos=int(re.search(rb'DataOffset\s*=\s*(\d+)',b[:4096])[1])
   a=np.frombuffer(b,dtype='<f4',offset=pos).reshape(r['height'],r['width'])[::-1].astype(float)
   assert np.isfinite(a).all()
   return a*(r['z_coefficient']*{'µm':1000.,'nm':1.}[r['z_unit']] if kind=='Height Sensor' else 1.)
  for r in records:
   mode=r['mode']
   def pair(k,c):return tuple(source(r[k+'_'+s],c,s.upper()) for s in ['forward','backward'])
   e=pair('feedback','Deflection Signal' if mode=='contact' else 'Tapping Amplitude')
   Y={'Height Sensor':pair('sensor','Height Sensor')}
   yield dict(dataset='flt',mode=mode,scan=r['scan'],unit=r['day'],day=r['day'],size_um=float(r['pitch_nm'])*int(r['width'])*.001,
     rate_hz=float(r['pixels_per_second']),signal_unit='V',duplicate_amplitude=-1),e,Y
