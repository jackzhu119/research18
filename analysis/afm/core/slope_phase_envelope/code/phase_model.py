"""Fixed spectral prediction and full-shift oracle enclosures for bidirectional AFM."""
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
def inner(c,u):
 return np.sum(np.real(2*c*u),axis=-1)
def phasor(c):
 return np.divide(np.conj(c),abs(c),out=np.ones_like(c),where=abs(c)>0)
def shift(c,n,subdivision=64):
 m=next_fast_len(n*subdivision,real=True)
 k=2*np.pi*np.arange(c.shape[-1])/n
 x=irfft(c,n=m,axis=-1,norm='forward')
 idx=np.argmax(x,axis=-1)
 peak=np.max(x,axis=-1)
 disp=np.where(idx<=m/2,idx,idx-m)*n/m
 err=np.sum(2*abs(c)*k**2,axis=-1)*(n/m)**2/8
 return disp,peak,np.minimum(peak+err,2*np.sum(abs(c),axis=-1))
def slope(q):
 a=np.diff(q,axis=1)
 return a-a.mean(axis=1,keepdims=True)
def cross(x,y):
 m,l=x.shape;n=2*l+1
 a,b=(rfft(z,n=n,norm='ortho',axis=1) for z in (x,y))
 c=np.conj(a)*b
 c[:,0]=0
 E=np.sum(x*x+y*y)
 return c,n,float(E)
def phase_score(train,test,E,n):
 c0=train.sum(axis=0);c1=test.sum(axis=0)
 d,_,_=shift(c0,n)
 dt,shared,shared_upper=shift(c1,n)
 omega=2*np.pi*np.arange(len(c1))/n
 at=lambda q:float(inner(c1,np.exp(1j*omega*q)))
 rowlo=rowhi=0.
 for i in range(0,len(test),32):
  _,a,b=shift(test[i:i+32],n)
  rowlo+=float(a.sum());rowhi+=float(b.sum())
 q=dict(zero=at(0),fixed=at(-2),reverse=at(2),trainshift=at(d),phase=float(inner(c1,phasor(c0))),shared_grid=float(shared),shared_upper=float(shared_upper),row_grid=rowlo,row_upper=rowhi,ceiling=float(np.sum(2*abs(c1))),cap=E/2)
 assert q['phase']<=q['ceiling']+max(E,1.)*1e-12 and q['row_upper']<=q['cap']+max(E,1.)*1e-12
 return q,float(d),float(dt)
def controls():
 x=np.zeros((4,48));x[:,9:13]=[1,-1,2,-2]
 c,n,e=cross(x,np.roll(x,3,axis=1))
 a,d,t=phase_score(c,c,e,n)
 assert abs(d-3)<.01 and np.isclose(a['phase'],e/2) and a['shared_upper']>=a['phase']-1e-12
 z=np.zeros_like(c);b,_,_=phase_score(z,z,0,n);assert max(map(abs,b.values()))==0
 v=np.zeros((4,9),complex);v[:,1]=1;v[:,2]=-1
 g,_,_=phase_score(v,v,32.,17)
 # max 2*4*(cos(t)−cos(2t))=9 at cos(t)=1/4
 assert g['shared_grid']<=9<=g['shared_upper']<g['phase']==16
 assert g['row_upper']<g['phase']
 assert np.isclose(inner(c.sum(0),np.exp(1j*np.arange(c.shape[1])*2*np.pi*3/n)),e/2)
 return dict(pure_delay=d,phase=e/2,zero=b['phase'],two_tone=g)
def scan(x,y,dx):
 assert np.isfinite(x).all() and np.isfinite(y).all() and x.shape==y.shape
 A,B=slope(x),slope(y)
 m,l=A.shape
 bank=[cross(A[t],B[t]) for t in [slice(0,m//2),slice(m//2,None)]]
 folds=[]
 for i,(C,n,E) in enumerate(bank):
  q,d,dt=phase_score(bank[1-i][0],C,E,n)
  folds.append(dict(test_half=i,E=E,d_train=d,d_oracle_grid=dt,**q))
 E=sum(r['E'] for r in folds)
 raw={k:sum(v[k] for v in folds) for k in q}
 result=dict(energy=E,dx_nm=dx)
 for k,t in raw.items():
  result[k]=2*t/E if E else 0.
  result[k+'_rms_slope']=(max(0.,E+2*t)/(4*m*l))**.5/dx
 for k in ['zero','fixed','trainshift','shared_upper','row_upper']:
  result['gain_'+k]=result['phase']-result[k]
 result['phase_gap']=result['ceiling']-result['phase']
 return folds,result
