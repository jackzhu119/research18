"""R144 deterministic certificates. No image or physical inputs."""
import csv, sys, signal, hashlib, json, shutil, time
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from functools import lru_cache
import sympy as sp

BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/'design.json').read_bytes())
Z=F(0)
O=F(1)
FILES=[]
LOC={}
def qseq(a):return tuple(map(F,a))
def sg(x):return int(x>0)-int(x<0)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def encode(v):return json.dumps(v,default=str,allow_nan=False,ensure_ascii=False,separators=(',',':'))
def dot(a,b):return sum((x*y for x,y in zip(a,b,strict=True)),Z)
def here(**fields):
    LOC.clear()
    LOC.update(fields)
def dump(name,body,keep=True):
    p=OUT/('.'+name+'.tmp')
    p.write_text(json.dumps(body,default=str,allow_nan=False,indent=2)+'\n')
    p.replace(OUT/name)
    if keep:FILES.append(name)
def save(name,rows):
    assert rows
    p=OUT/('.'+name+'.tmp')
    with p.open('w',newline='') as out:
        w=csv.DictWriter(out,list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:encode(v) if isinstance(v,(tuple,list,dict)) else v for k,v in row.items()})
    p.replace(OUT/name)
    FILES.append(name)
def progress(phase):
    dump('checkpoint.json',dict(phase=phase,sha256={n:sha(OUT/n) for n in FILES}),False)
    print(phase,len(FILES),flush=True)

def algebra():
    b,r,t,u,z,x,h,p,v=sp.symbols('b r t u z x h p v',real=True)
    den=1-6*b*b+4*b**3
    T=2/den
    a=3*T*(1-4*b+2*b*b)/2
    f0=a*r*r+T*r**3
    f1=f0-2*T*(r-b)**3
    K0=-1+(1-r)**2/(1-z)
    K1=-r**2/z
    chi=10*x**3-15*x**4+6*x**5
    W=t*t*((1-z)**2-(1-z/t)**2)
    W1=t*t*(1-z)**2
    lam=t*(1-t)-(1-t)**2*b/(2*(1-b))
    V0=W-2*lam*z*(1-z)
    V1=W1-2*lam*z*(1-z)
    def integrate(poly,l,r):
        x=sp.Symbol('z',real=True)
        prim=sp.integrate(sp.expand(poly),x)
        return prim.subs(x,r)-prim.subs(x,l)
    mass=2*integrate(V0,0,b)-integrate(V0,0,t)-integrate(V1,t,1)
    Jt=f1.subs(r,t)/t**2-2-u-u*t
    profile=lambda b:2/(1-6*b*b+4*b**3)
    vals={
        'moment':T/2*(1-6*b**2+4*b**3)-1,
        'unit_value':f1.subs(r,1)-1,
        'end_slope':sp.diff(f1,r).subs(r,1),
        'third_left':sp.diff(f0,r,3)-6*T,
        'third_right':sp.diff(f1,r,3)+6*T,
        'kernel_left':z*(1-z)*K0-((r-z)**2-r*r*(1-z)),
        'kernel_right':z*(1-z)*K1+r*r*(1-z),
        'kernel_joint':(K0-K1).subs(z,r),
        'kernel_order0':sp.diff(K0,z)-(1-r)**2/(1-z)**2,
        'kernel_order1':sp.diff(K1,z)-r*r/z**2,
        'obstacle_derivative':sp.diff(f1/r**2-u*r,r)-T+u+2*T*(1-b/r)**2*(1+2*b/r),
        'rho_monotone':sp.diff((1-x)**2*(1+2*x),x)+6*x*(1-x),
        'cap':profile(sp.Rational(1,6))-sp.Rational(54,23),
        'maximum_at_cap':(f1/r**2).subs({r:sp.Rational(1,3),b:sp.Rational(1,6)})-sp.Rational(45,23),
        'equality_factor':den*Jt.subs({t:2*b,u:0})-(1-2*b)*(4*b*b-7*b+1),
        'smoothstep':sp.diff(chi,x)-30*x*x*(1-x)**2,
        'high_limit':2*sp.Rational(3,5)**2+sp.Rational(3,5)**3-sp.Rational(117,125),
        'low_limit':(2+u-u*r)*r**2-(3*r**2-2*r**3)-r**2*(u-1+(2-u)*r),
        'variation_left':W/(2*z*(1-z))-t*(1-t)+(1-t)**2*z/(2*(1-z)),
        'variation_right':W1/(2*z*(1-z))-t*t*(1-z)/(2*z),
        'variation_joint':V0.subs(z,b),
        'variation_gain':t*t*(1+u+u*t)-2*lam+3*T*mass+t*t*Jt,
        'second_remainder':sp.diff((1-z/p)**2,p,2)*p*p+4*z/p-6*(z/p)**2,
        'remainder_min':6*v*v-4*v+sp.Rational(2,3)-6*(v-sp.Rational(1,3))**2,
        'remainder_max':2-6*v*v+4*v-(1-v)*(6*v+2),
        'repeat':(1+h*t*t)-h-(1-h*(1-t*t)),
    }
    for n in [0,1,2]:
        vals['spline_join_'+str(n)]=sp.diff(f0-f1,r,n).subs(r,b)
        vals['switch_left_'+str(n)]=sp.diff(chi,x,n).subs(x,0)
        vals['switch_right_'+str(n)]=sp.diff(chi-1,x,n).subs(x,1)
    root=(7-sp.sqrt(33))/8
    assert 0<root<sp.Rational(1,6)
    vals['interior_equality']=Jt.subs({t:2*b,u:0}).subs(b,root)
    out={key:str(sp.simplify(sp.cancel(v))) for key,v in vals.items()}
    assert set(out.values())=={'0'},out
    dump('algebra.json',dict(checks=out,exact_contact=dict(u=0,b=str(root),t=str(2*root),
        T=str(sp.simplify(profile(root))),J='0',decision='saturated')))
    return len(out)

def bisect(fn,left,right):
    # fn nonnegative on the left, nonpositive on the right.
    assert fn(left)>=0>=fn(right)
    if not fn(left):return left,left
    if not fn(right):return right,right
    for _ in range(CFG['root_bits']):
        m=(left+right)/2
        v=fn(m)
        if not v:return m,m
        if v>0:left=m
        else:right=m
    return left,right

def profile(b):return 2/(1-6*b*b+4*b**3)
def axial(r,a,U,b):
    z=r if r<=1 else 2-r
    return a*z*z+U*z**3-2*U*max(Z,z-b)**3
def switch(r):
    x=min(O,max(Z,10*r-5))
    return x**3*(10-15*x+6*x*x)
def obstacle(u,b,T):
    U=profile(b)
    assert 0<=u<=1 and 0<=b<=F(1,6) and U==min(T,F(54,23))
    a=3*U*(1-4*b+2*b*b)/2
    assert a>=F(7,6) and axial(O,a,U,b)==1
    assert 2*a+3*U-6*U*(1-b)**2==0
    assert 2<=U<=T
    B=2+u
    def J(r):
        return (axial(r,a,U,b)/r**2 if r else a)-B-u*r
    if b==0:
        rho=()
        tlo=thi=Z
        lower=upper=J(Z)
    else:
        w=lambda p:2*U*(1-p)**2*(1+2*p)-U+u
        rho=bisect(w,O/2,O)
        tlo,thi=b/rho[1],b/rho[0]
        assert b<=tlo<=thi<=2*b
        center=b/((rho[0]+rho[1])/2)
        lower=J(center)
        upper=lower+(2*U+u)*(thi-tlo)
        assert lower<=upper and upper-lower<=F(CFG['maximum_radius_gap'])
    assert upper<=0 or lower>0
    if upper<=0:
        t,score,regime=Z,Z,'saturated'
    else:
        t=(1-u)/(2*B) if b==0 else center
        score=J(t)
        assert b<=t<=F(1,3) and t>0 and score>0 and U==T
        regime='finite_improvement'
    return dict(u=u,b=b,T=T,U=U,a=a,B=B,rho=rho,argmax=[tlo,thi],
                Jmax=[lower,upper],regime=regime,t=t,Jt=score)

def worlds(idx,par,geom,kind,records):
    m,X,L,eps=geom
    a,U,b,u,B=(par[k] for k in ('a','U','b','u','B'))
    n=CFG['locations_per_half_line']
    long=kind=='entire'
    if long:assert par['Jmax'][1]<=0
    # At unit reach only, a quadratic longitudinal term is sufficient.
    for s in (-1,0,1):
        cap=L/X if (long and s==0) else O
        for j,z in enumerate([cap*i/n for i in range(-n,n+1)]+[-O,Z,O]):
            r=abs(z)
            f=axial(r,a,U,b) if long else r*r
            k=B+u*r*(1-2*switch(r)) if long else B-u*r
            assert Z<=f<=1 and abs(k-B)<=u*r
            if long and r<=1:
                assert r*r<=f<=3*r*r-2*r**3
                assert f<=(B+u*r)*r*r
                if r<=F(3,5):assert (B+u*r)*r*r-f<=1
                if r>=O/2:assert (B-u*r)*r*r>=f
            height=k*(s*z)**2-f
            offset=F(-1,2) if s else F(1,2)
            pre=height+offset
            assert abs(pre)<=O/2
            assert all(w*height+w*offset-w*pre==0 for w in [-1,1])
            if j>=2*n+1:assert abs(pre)==O/2
            records.append(dict(case=idx,kind=kind,s=s,slot=j,z=z,f=f,k=k,pre=pre))
def sites(t,q):
    return [(s,z) for s in (-1,0,1) for z in ((-O,-t,Z,t,O) if s else (-q,Z,q))]
def weights(t,q,h):
    outer=[(1+h*t*t)/4,-h/4,-(1-h*(1-t*t))/2,-h/4,(1+h*t*t)/4]
    return outer+[ -O/(2*q*q),O/(q*q),-O/(2*q*q) ]+outer
@lru_cache(None)
def least_squares(t,q):
    A=sp.Matrix([[z*z,s*z*z,s*s*z*z]+[x*int(j==s) for j in (-1,0,1) for x in (O,z)] for s,z in sites(t,q)])
    w=qseq(A*((A.T*A).inv(method='DM')*sp.eye(9)[:,2]))
    h=(2-3*t*t)/(3-4*t*t+3*t**4)
    assert w==tuple(weights(t,q,h))
    return h

def actual(idx,kind,t,h,q,par,geom):
    m,X,L,e=geom
    u,T,B=par['u'],par['T'],par['B']
    P=sites(t,q)
    w=weights(t,q,h)
    assert 0<h<=1/(1-t*t) and O<q<=L/X
    for s in (-1,0,1):
        assert sum(a for (k,x),a in zip(P,w) if s==k)==0
        assert sum(a*x for (k,x),a in zip(P,w) if s==k)==0
    for x in set(j for s,j in P):
        assert sum(a*s*z for (s,z),a in zip(P,w) if z==x)==0
    for (s,z),a in zip(P,w):
        assert (X*z)**2*(1+(m*s)**2)<=L*L
    for i,j,target in [(2,0,0),(1,1,0),(0,2,1)]:
        assert dot(w,[z**i*(s*z)**j for s,z in P])==target
    noise=sum(map(abs,w))/2
    trans=dot(w,[u*abs(z)**3*s*s*(1 if abs(z)==1 else -1) for s,z in P])
    assert noise==1+h*t*t+1/q**2
    assert trans==u*(1+h*t*t+h*t**3)
    # K(z)/z is linear up to t. Beyond t the ratio (1-z)/(1-z/q)
    # strictly decreases to zero. There is a single sign change.
    K=lambda z:(1+h*t*t)*max(Z,1-z)**2-h*max(Z,t-z)**2-max(Z,1-z/q)**2
    d0=2*(h*t*(1-t)+1/q-1)
    assert d0>0 and K(1)<0
    if K(t)<=0:
        l=r=-d0/(1+h*t*t-h-1/q**2)
        assert 0<l<=t and K(l)==0
    else:
        l,r=bisect(K,t,O)
    assert Z<l<=r<1 and K(l)>=0>=K(r)
    # Integrate from z to infinity. A switch at l gives a feasible lower
    # witness. Since |K|<=2, replacing the switch costs at most 4(r-l).
    tail=lambda z:((1+h*t*t)*max(Z,1-z)**3-h*max(Z,t-z)**3-max(Z,q-z)**3/q**2)/3
    error=3*T*(tail(Z)-2*tail(l))
    lo=noise+trans+error
    hi=lo+12*T*(r-l)
    assert error>=0 and hi-lo<=F(CFG['maximum_radius_gap'])
    # Opposing worlds for this contrast. The surface has c=0, with
    # v²-coefficient extended by C² bumps at |z|=t and 1.
    raw=[]
    for (s,z),coef in zip(P,w):
        x=abs(z)
        g=T*(x**3-2*max(Z,x-l)**3)
        shift=u*x*(1 if x==1 else -1) if x in (t,1) else Z
        raw.append(g+shift*(s*z)**2+F(sg(coef),2))
    assert dot(w,raw)==lo and dot(w,[-x for x in raw])==-lo
    return dict(case=idx,method=kind,h=h,q=q,t=t,weights=w,root=[l,r],noise=noise,
        transverse=trans,axial_lower=error,lo=lo,hi=hi,reference=B,raw_world=raw)

def improved(idx,par,geom,records):
    m,X,L,e=geom
    t,u,T,b,Jt,B=[par[k] for k in ('t','u','T','b','Jt','B')]
    lam=t*(1-t)-(1-t)**2*b/(2*(1-b))
    assert lam>0 and t>=b and Jt>0 and L>X
    # Check the first variation again using the integrated tail at b.
    k=t*t*((1-b)**3-t*(1-b/t)**3)/3
    intV=t*t*(1-t)/3-lam/3
    after=k-lam*(O/3-b*b+2*b**3/3)
    slope=t*t*(1+u+u*t)-2*lam+3*T*(intV-2*after)
    assert slope==-t*t*Jt<0
    curvature=(3+6*T)*lam**2
    h=min(O/2,(L/X-1)/(2*lam),-slope/(2*curvature))
    q=1+h*lam
    assert 0<h<=O/2 and O<q<L/X
    cap=B+h*slope+curvature*h*h
    assert cap<B
    comp={}
    for method,H in [('finite',h),('OLS',least_squares(t,q)),('full_exchange',1/(1-t*t))]:
        row=actual(idx,method,t,H,q,par,geom)
        records.append(row)
        comp[method]=[row['lo'],row['hi']]
    assert comp['finite'][1]<=cap
    comp['repeat_nine']=[B,B]
    rank={}
    for method in ('OLS','full_exchange','repeat_nine'):
        p1,p2=comp['finite']
        c1,c2=comp[method]
        rank[method]='better' if p2<c1 else 'worse' if c2<p1 else 'tie' if p1==p2==c1==c2 else 'unresolved'
    assert rank['repeat_nine']=='better'
    return dict(case=idx,lam=lam,slope=slope,curvature=curvature,h=h,q=q,strict_cap=cap,
                radii=comp,position=rank)

def limits(*args):
    raise TimeoutError("predeclared R144 wall limit")
def main():
    start=time.monotonic()
    here(phase='sealed')
    seal=json.loads((BASE/'frozen.json').read_bytes())
    for name,digest in seal.items():assert sha(BASE/name)==digest,name
    for name in ['protocol.md','theory.md','design.json','data_citations.csv','frozen.json']:
        shutil.copyfile(BASE/name,OUT/name)
        FILES.append(name)
    dump('exposure.json',dict(public_only=True,origin=CFG['source'],new_acquisitions=0,
          old_scans_rescored=0,physical_validation=False,independent_specimens=0,
          independent_instruments=0,independent_laboratories=0,prior_open_controls=CFG['historical_open_controls'],
          units='consistent abstract lateral and height units, no instrument parameter estimated'))
    progress('sealed')
    here(phase='analytic')
    n_id=algebra()
    progress('algebra')
    us=qseq(CFG['dimensionless_u'])
    bt=[(b,profile(b)) for b in qseq(CFG['profile_b'])]+[(F(1,6),t) for t in qseq(CFG['additional_T'])]
    templates=[]
    for i,((b,T),u) in enumerate(product(bt,us)):
        here(phase='obstacle',template=i)
        templates.append(dict(template=i,**obstacle(u,b,T)))
    assert len(templates)==25
    for u in us:
        run=[p for p in templates if p['u']==u]
        for r,s in zip(run,run[1:]):
            assert s['T']>r['T']
            if s['U']>r['U']:assert s['Jmax'][1]<r['Jmax'][0]
            else:assert s['Jmax']==r['Jmax']
    save('profiles.csv',templates)
    progress('obstacle')
    cases=[]
    traces=[]
    trial=[]
    alts=[]
    signs=[]
    hist=[]
    num=0
    for gi,geom in enumerate(map(qseq,CFG['geometry'])):
        m,X,L,eps=geom
        assert 0<m<=1 and X>0 and X*X*(1+m*m)==L*L and 1<L/X<2 and eps>0
        A=2*eps/m**2
        for par in templates:
            idx=len(cases)
            here(phase='worlds',case=idx)
            B,T,u=par['B'],par['T'],par['u']
            M,G=A*u/X**3,6*m**2*A*T/X**3
            assert (u-4)<=0 and T>=2
            # Nine-site upper and all-mask lower under no extra reach.
            worlds(idx,par,geom,'limited',traces)
            if par['regime']=='saturated':
                num+=1
                worlds(idx,par,geom,'entire',traces)
                lo=hi=B
            else:
                here(phase='thirteen',case=idx)
                record=improved(idx,par,geom,trial)
                alts.append(record)
                lo,hi=record['radii']['finite']
                assert hi<B
            if u==0 and T==4:
                for group,prior in CFG['historical_open_controls']:
                    if group==gi:hist.append(dict(case=idx,prior=prior,classification=par['regime']))
            for j in CFG['sign_offsets']:
                # Multiples of a common exact contrast radius. Keep dependencies
                # at the equality boundary instead of subtracting two rounded numbers.
                endpoints=[sorted([n*lo,n*hi]) for n in [j-1,j+1]]
                decision='positive' if endpoints[0][0]>0 else 'negative' if endpoints[1][1]<0 else 'withhold'
                assert (decision=='withhold')==(abs(j)<=1)
                signs.append(dict(case=idx,multiple=j,lower=endpoints[0],upper=endpoints[1],decision=decision))
            cases.append(dict(case=idx,scale=gi,template=par['template'],u=u,T=T,M=M,G=G,
                        radius_unit=A/X**2,nine=B,nine_dimensional=B*A/X**2,
                        state=par['regime'],contrast=[lo,hi],dimensional=[lo*A/X**2,hi*A/X**2]))
        progress('scale_'+str(gi))
    assert len(cases)==75 and len(hist)==2 and len(trial)==3*len(alts)
    assert len(signs)==5*len(cases)
    assert 300*(len(cases)+num)==len(traces) and num+len(alts)==len(cases)
    assert all(x['classification']=='saturated' for x in hist)
    save('case_summary.csv',cases)
    save('surface_controls.csv',traces)
    save('finite_step.csv',alts)
    save('raw_contrasts.csv',trial)
    save('decisions.csv',signs)
    progress('complete')
    FILES.append('checkpoint.json')
    counts={k:{s:sum(row['position'][k]==s for row in alts) for s in ['better','worse','tie','unresolved']}
                  for k in ['OLS','full_exchange','repeat_nine']}
    dump('results.json',dict(round=144,status='completed_pending_review',
        program_sha256=sha(Path(__file__)),proof_files_sha256={f:sha(OUT/f) for f in FILES},
        physical_measurements=0,sympy_version=sp.__version__,templates=len(templates),cases=len(cases),
        analytic_identities=n_id,continuous_lower_count=num,finite_strict_count=len(alts),
        thirteen_reading_contrasts=len(trial),surface_checks=len(traces),sign_controls=len(signs),
        withheld=sum(x['decision']=='withhold' for x in signs),prior_cases=hist,comparisons=counts,
        elapsed_seconds=time.monotonic()-start),False)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('assertions and a fresh output directory required')
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/'results.json').exists()
    signal.signal(signal.SIGALRM,limits)
    signal.alarm(CFG['time_limit_seconds'])
    try:
        main()
    except BaseException as e:
        signal.alarm(0)
        dump('failure.json',dict(error=type(e).__name__,message=str(e),location=LOC,completed=FILES),False)
        raise
    finally:
        signal.alarm(0)
