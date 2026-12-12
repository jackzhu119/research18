"""R134 independent direct readers and numerical verification helpers."""
import sys, re, csv, hashlib, struct,json
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import cdist
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_bytes())
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def check(x,y,label=None):
 if not np.isclose(float(x),float(y),rtol=3e-6,atol=5e-9):raise AssertionError((label,x,y))
def inputs(path,row):
 data=(path/str(row['id'])).read_bytes()
 assert hashlib.sha256(data).hexdigest()==row['sha256']
 if data.startswith(b'[DataSet]'):
  header,raw=data.split(b'#!',1);h=header.decode('latin1')
  shape=np.frombuffer(raw,dtype='<i4').reshape(-1,256,256)
  labels=re.findall(r'^Gr(\d)-Ch(\d)=DataSet-.+:.*?\r$',h,re.M)
  mapping={}
  for (i,c),a in zip(labels,shape,strict=True):
   st=h.split(f'[DataSet-{i}:{c}]')[1].split('\r\n\r\n')[0]
   get=lambda k:re.search(r'\r\n'+k+r'=(.*?)(?:\r\n|$)',st)[1]
   lo=float(get('Dim2Min'));span=float(get('Dim2Range'))
   mapping[int(i),int(c)]=(a.astype(float)*(span/2**32)+(lo+span/2))*(1e9 if get('Dim2Unit') in ('m','N') else 1)
  for i in range(2):yield 1-2*i,mapping[i,0],{'primary':mapping[i,7],'other':mapping[i,1]}
 else:
  n,m,l,k=struct.unpack_from('<4i',data,132)
  assert k==0 and struct.unpack_from('<h',data,80)[0]==2
  h=64+sum(struct.unpack_from('<10i',data,4))
  a=np.frombuffer(data,dtype='<f4',count=l*m*n,offset=384).reshape(l,m,n)
  d={data[h+32*(i+1):h+32*(i+2)].split(b'\0')[0].decode():a[i].astype(float)*1.e9 for i in range(l)}
  for sign,suffix in ((1,'Trace'),(-1,'Retrace')):
   if 'Amplitude'+suffix in d:
    z={'primary':d['Height'+suffix]}
    if 'ZSensor'+suffix in d:z['other']=d['ZSensor'+suffix]
    yield sign,d['Amplitude'+suffix],z
