"""Pinned R134 source readers and serialization helpers."""
import sys,time,itertools,csv,hashlib,json,io,re,os,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from igor2.binarywave import load
HERE=Path(__file__).resolve().parent
def sha(f):
 with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def emit(f,o):
 p=f.with_suffix('.tmp');p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');os.replace(p,f)
def csvout(p,rows):
 with p.open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def signals(data,rec):
 m,n=rec['y'],rec['x']
 if rec['vendor']=='drive':
  h,d=data.split(b'#!',1)
  hd=h.decode('latin1')
  channels=re.findall(r'^\[DataSet-(\d+):(\d+)\]\r\n([^\[]+)',hd,re.M)
  assert len(channels) in [8,10] and len(d)==len(channels)*m*n*4 and (m,n)==(256,256)
  a={}
  for i,(j,k,v) in enumerate(channels):
   s=dict(line.split('=',1) for line in v.splitlines() if '=' in line)
   t=s['Dim2Name']
   assert (s['SaveBits'],s['SaveOrder'],s['SaveSign'])==('32','Intel','Signed') and s['Frame']==('Scan forward','Scan backward')[int(j)]
   if k not in ('0','1','7'):continue
   assert t=={'0':'Deflection' if rec['mode']=='contact' else 'Amplitude','1':'Z-Axis','7':'Z-AxisSensor'}[k]
   x=np.frombuffer(d,dtype='<i4',count=m*n,offset=i*m*n*4).astype(float).reshape(m,n)
   z=(x/2**32+0.5)*float(s['Dim2Range'])+float(s['Dim2Min'])
   if s['Dim2Unit'] in ('m','N'):z*=1e9
   a[int(j),int(k)]=z
  for i in (0,1):
   yield 1-2*i,a[i,0],dict(primary=a[i,7],other=a[i,1])
 else:
  w=load(io.BytesIO(data))['wave']
  names=[t.decode('ascii') for t in w['labels'][2][1:]]
  assert names==[q[0] for q in rec['channels']]
  take=lambda k:w['wData'][:,:,names.index(k)].astype(float).T*1e9
  for s,suffix in [(1,'Trace'),(-1,'Retrace')]:
   if 'Height'+suffix in names:
    z=dict(primary=take('Height'+suffix))
    if 'ZSensor'+suffix in names:z['other']=take('ZSensor'+suffix)
    yield s,take('Amplitude'+suffix),z
