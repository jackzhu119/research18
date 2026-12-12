"""Independent replay. Pass run directory and optionally the R143 run directory.
The mathematical checks use exact polynomial extrema, raw signed-axis Peano
kernels and centered within-line regressions. No code from the run is used.
"""
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
import sys,csv,hashlib,json
import sympy as S
if not __debug__: raise RuntimeError("enable assertions")
C=Path(__file__).resolve().parent
R=Path(sys.argv[1])
prior=Path(sys.argv[2]) if len(sys.argv)>2 else None
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(name,d=R):return json.loads((d/name).read_bytes())
def csvrows(name,d=R):
    with (d/(name+'.csv')).open(newline='') as fp:
        yield from csv.DictReader(fp)
def vector(data):return list(map(Q,json.loads(data) if isinstance(data,str) else data))
def take(row,keys):return [Q(row[k]) for k in keys.split()]
def seal():
    assert sha(C/'frozen.json')=='f07f299f3bc6ebc943e4c0a9672910380d252abc15b7145a11bec359056f9498'
    for n,h in js('frozen.json',C).items(): assert sha(C/n)==h
    rs=js('results.json')
    assert sha(R/'results.json')=='e94d2d18a35662c8ec56d280fdc44f13d1e13a36e1cd017d284c76cf639ff6a3'
    assert rs['program_sha256']==sha(C/'saturation.py')
    cp=js('checkpoint.json')
    assert cp['phase']=='complete' and len(cp['sha256'])==13
    assert dict(cp['sha256'],**{'checkpoint.json':sha(R/'checkpoint.json')})==rs['proof_files_sha256']
    for n,h in rs['proof_files_sha256'].items():
        assert sha(R/n)==h and (not (C/n).exists() or sha(C/n)==h)
    if (R/'status.json').is_file():
        st,job=js('status.json'),js('job.json')
        assert st['round']==job['round']=='round-144' and st['state']=='completed' and st['return_code']==0
        assert st['program']==job['program'] and Path(st['program']).name=='saturation.py' and job['args']==[]
        assert st['pid']==14779 and str(st['identity'])=='7427054' and not (R/'failure.json').exists()
        assert st['result_sha256']==sha(R/'results.json')
        assert (R/'run.log').read_text().splitlines()==['sealed 6','algebra 7','obstacle 8','scale_0 8','scale_1 8','scale_2 8','complete 13']
    assert 0<rs['elapsed_seconds']<120 and not rs['physical_measurements']
    ex=js('exposure.json')
    assert ex['public_only'] and not any(ex[n] for n in ['new_acquisitions','old_scans_rescored','physical_validation','independent_specimens','independent_instruments','independent_laboratories'])
    if prior:
        for what,key in [('results','result'),('verification','audit')]:
            assert sha(prior/(what+'.json'))==js('design.json')['previous_'+key+'_sha256']
        for n in ('design.json','optimum.csv'):
            assert sha(prior/n)==js('results.json',prior)['proof_files_sha256'][n]
    return rs
res=seal()
cfg=js('design.json')
one=Q(1)
def symbolic():
    # Eliminate the initial acceleration using the terminal derivative.
    r,x,u,b,t,p=S.symbols('r x u b t p')
    U=2/(1-6*b*b+4*b**3)
    w=x*(1-x)
    c0=S.integrate(1-x,(x,0,b))*6*U-S.integrate(1-x,(x,b,1))*6*U
    a=-c0/2
    left=a*r**2+U*r**3
    right=left-2*U*(r-b)**3
    assert S.cancel(a-3*U*(1-4*b+2*b**2)/2)==0
    assert S.cancel(3*U*(S.integrate(w,(x,b,1))-S.integrate(w,(x,0,b)))-1)==0
    # Compare the kernels after factoring out the positive weight w.
    k0=S.cancel(((r-x)**2-r*r*(1-x))/w)
    k1=S.cancel(-r*r*(1-x)/w)
    assert S.cancel((k0-k1).subs(x,r))==0
    assert S.cancel(S.diff(k0,x)*(1-x)**2-(1-r)**2)==0
    assert S.cancel(S.diff(k1,x)*x**2-r**2)==0
    switch=S.integrate(30*x**2*(1-x)**2,(x,0,r))
    assert S.expand(switch)==10*r**3-15*r**4+6*r**5
    for j in range(3):
        assert S.diff(left-right,r,j).subs(r,b)==0
        assert S.diff(switch,r,j).subs(r,0)==S.diff(switch-1,r,j).subs(r,1)==0
    assert S.cancel(right.subs(r,1)-1)==S.cancel(S.diff(right,r).subs(r,1))==0
    assert S.simplify(S.diff(right,r,3)+6*U)==S.simplify(S.diff(left,r,3)-6*U)==0
    # Strictly decreasing divided-difference derivative on b<r<1.
    J=right/r**2-(2+u)-u*r
    assert S.cancel(S.diff(J,r,2)+12*U*b**2*(r-b)/r**4)==0
    assert S.cancel(S.diff(J,r).subs(r,2*b)+u)==0
    assert S.cancel(S.diff(J,r).subs(r,b)-U+u)==0
    contact=js('algebra.json')['exact_contact']
    rt=(7-S.sqrt(33))/8
    assert 0<rt<S.Rational(1,6)
    assert S.factor(J.subs({r:2*b,u:0})*2/U)==S.factor((1-2*b)*(4*b*b-7*b+1))
    assert S.simplify(J.subs({r:2*rt,u:0,b:rt}))==0
    assert [S.simplify(S.sympify(contact[k])-v) for k,v in zip(['b','T','t','u','J'],[rt,U.subs(b,rt),2*rt,0,0])]==[0]*5
    assert contact['decision']=='saturated'
    assert U.subs(b,S.Rational(1,6))==S.Rational(54,23)
    assert (J+2).subs({b:S.Rational(1,6),r:S.Rational(1,3),u:0})==S.Rational(45,23)
    # The two derivative kernels divided by x(1-x) are decreasing.
    F=t**2*(1-x)**2
    Y=F-(t-x)**2
    L=S.cancel((Y/(2*x*(1-x))).subs(x,b))
    assert S.cancel(L-t*(1-t)+(1-t)**2*b/(2*(1-b)))==0
    assert S.cancel(S.diff(Y/(x*(1-x)),x)+(1-t)**2/(1-x)**2)==0
    assert S.cancel(S.diff(F/(x*(1-x)),x)+t**2/x**2)==0
    # Simpson is exact for each quadratic piece.
    def integ(f,i,j):
        return (j-i)*(f.subs(x,i)+4*f.subs(x,(i+j)/2)+f.subs(x,j))/6
    pre=Y-2*L*w
    post=F-2*L*w
    mass=integ(pre,0,b)-integ(pre,b,t)-integ(post,t,S.Integer(1))
    assert S.cancel(3*U*mass+t*t*(1+u+u*t)-2*L+t*t*J.subs(r,t))==0
    D=S.diff((1-x/p)**2,p,2).subs(x,p*r)*p*p
    assert S.cancel(2-D-(1-r)*(6*r+2))==S.cancel(3*D+2-18*(r-S.Rational(1,3))**2)==0
    checks=js('algebra.json')['checks']
    assert len(checks)==res['analytic_identities']==36 and set(checks.values())=={'0'}
symbolic()

def nonneg(poly,x,l,r):
    # Continuous proof for degree <=3, including both endpoints.
    P=S.Poly(poly,x,domain='QQ')
    assert P.degree()<=3 and l<=r
    sites=[l,r]
    if P.degree()>1:
        sites += [z for z in P.diff().real_roots() if l<z<r]
    return all(S.simplify(P.as_expr().subs(x,z))>=0 for z in sites)
def check_template(i,row):
    u,b,T,U,a,B,t,val=take(row,'u b T U a B t Jt')
    assert (int(row['template']),u,b)==(i,Q(i%5,4),[0,Q(1,12),Q(1,8),Q(1,6),Q(1,6)][i//5])
    assert B==2+u and U*(1-6*b**2+4*b**3)==2 and U==min(T,Q(54,23)) and T==(U if i<20 else 4)
    assert a==1-U+2*U*(1-b)**3 and 2*a==6*U*(1-b)**2-3*U
    x=S.Symbol('x')
    zero=Q(0)
    F=a*x*x+U*x**3
    G=F-2*U*(x-b)**3
    holds=True
    for f,l,r in ((F,zero,b),(G,b,one)):
        for P in [S.diff(f,x), f-x*x, 3*x*x-2*x**3-f]:
            assert nonneg(P,x,l,r)
        holds &= nonneg((B+u*x)*x*x-f,x,l,r)
        assert nonneg(1-(B+u*x)*x*x+f,x,l,min(r,Q(3,5)))
        if r>=Q(1,2):
            assert nonneg((B-u*x)*x*x-f,x,Q(1,2),r)
            assert nonneg(1-(B-u*x)*x*x+f,x,Q(1,2),r)
    assert holds==(row['regime']=='saturated')
    def obs(r):
        if not r:return a-B
        return a-B+(U-u)*r-2*U*max(0,r-b)**3/r**2
    lo,hi=vector(row['Jmax'])
    l,r=vector(row['argmax'])
    rho=vector(row['rho'])
    if b:
        assert Q(1,2)<=rho[0]<=rho[1]<=1 and rho[1]-rho[0]<=one/2**101
        assert (l,r)==(b/rho[1],b/rho[0]) and b<=l<=r<=2*b
        der=lambda y:2*U*b*b*(3*y-2*b)-(U+u)*y**3
        assert der(l)>=0>=der(r)
        mid=2*l*r/(l+r)
        assert lo==obs(mid) and hi-lo==(2*U+u)*(r-l)
        assert hi>=obs(l)+der(l)/l**3*(r-l)
    else:
        assert not rho and l==r==0 and lo==hi==1-u
        mid=(1-u)/(2*B)
    assert 0<=hi-lo<=one/2**60 and (hi<=0 if holds else lo>0)
    if holds: assert t==val==0
    else:assert b<=t==mid<=one/3 and val==obs(t)>0 and 0<t and T==U
    return (u,b,T,U,a,B,t,val,holds,lo,hi)
pars=[check_template(i,d) for i,d in enumerate(csvrows('profiles'))]
assert len(pars)==25
for i in range(20):
    if i<15: assert pars[i][9]>pars[i+5][10]
    else: assert pars[i][9:]==pars[i+5][9:]
def traces(idx,kind,ell,par,stream):
    u,b,T,U,a,B,*_=par
    for s in [-1,0,1]:
        length=ell if kind=='entire' and not s else one
        for j,z in enumerate([i*length/48 for i in range(-48,49)]+[-one,Q(0),one]):
            rec=next(stream)
            assert rec['kind']==kind and take(rec,'case s slot z')==[idx,s,j,z]
            r=abs(z)
            if kind=='entire':
                d=1-abs(1-r)
                # Endpoint Taylor form of the right cubic.
                f=a*d*d+U*d**3 if d<b else 1+(a+6*U*b-3*U)*(1-d)**2+U*(1-d)**3
                y=min(one,max(Q(0),6-10*r))
                k=B+u*r*(2*(y**5+5*y**4*(1-y)+10*y**3*(1-y)**2)-1)
            else:
                f=r*r
                k=B-u*r
            raw=k*(s*z)**2-f+one/2-s*s
            assert take(rec,'f k pre')==[f,k,raw]
            assert 0<=f<=1 and abs(k-B)<=u*r and abs(raw)<=one/2
            assert (r not in (0,1)) or abs(raw)==one/2
            for side in (-1,1):
                e=-side*raw
                assert side*(k*s*s*z*z-f)+side*(one/2-s*s)+e==0 and abs(e)<=one/2
def sign(x):return (x>0)-(x<0)
def kernel(nodes,weights,br,T):
    # Direct raw third-order functional over the full signed axis.
    l,r=br
    assert 0<l<=r<1 and r-l<=one/2**100
    def K(x):
        return sum(w*max(0,z-x)**2 for (s,z),w in zip(nodes,weights))/2
    assert K(l)>=0>=K(r)
    net=uncertain=Q(0)
    knots=sorted({z for _,z in nodes}|{l,r,-l,-r})
    for a,b in zip(knots,knots[1:]):
        mid=(a+b)/2
        f,g,h=K(a),K(mid),K(b)
        assert K(-a)==-f and K(-mid)==-g and K(-b)==-h
        # Compute all values at possible extrema of this raw piece.
        A=2*(f+h-2*g)
        D=h-f-A
        vals=[f,h]
        if A and 0<-D/(2*A)<1: vals.append(f-D*D/(4*A))
        direction=sign(mid)*(1 if abs(mid)<l else -1)
        area=direction*(b-a)*(f+4*g+h)/6
        if l<abs(mid)<r:
            uncertain+=max(map(abs,vals))*(b-a)-area
        else:
            assert all(y*direction>=0 for y in vals)
        net+=area
    assert 0<=6*T*uncertain<=12*T*(r-l)
    return 6*T*net,6*T*uncertain
def contrast(i,method,par,geo,h,q,record):
    m,X,L,e=geo
    u,b,T,U,a,B,t,*_=par
    assert record['method']==method and take(record,'case q t reference')==[i,q,t,B]
    w=vector(record['weights'])
    raw=vector(record['raw_world'])
    assert len(w)==len(raw)==13
    nodes=[]
    for s in (-1,0,1):
        zlist=[-one,-t,Q(0),t,one] if s else [-q,Q(0),q]
        wrow=w[len(nodes):len(nodes)+len(zlist)]
        assert sum(wrow)==sum(z*v for v,z in zip(wrow,zlist))==0
        m2=sum(v*z*z for v,z in zip(wrow,zlist))
        assert m2==(one/2 if s else -1)
        assert all((X*x)**2+(s*m*X*x)**2<=L*L for x in zlist)
        if method=='OLS':
            centered=[z*z-sum(x*x for x in zlist)/len(zlist) for z in zlist]
            assert wrow==[m2*y/sum(c*c for c in centered) for y in centered]
        nodes.extend((s,z) for z in zlist)
    for x in set(z for s,z in nodes):
        assert sum(v*s*z for (s,z),v in zip(nodes,w) if z==x)==0
    assert w==w[::-1] and w[:5]==w[-5:]
    assert 0<Q(record['h'])==-4*w[1]<=1/(1-t*t)
    if method=='full_exchange':assert w[2]==0
    if method=='finite':assert -4*w[1]==h
    br=vector(record['root'])
    n=sum(map(abs,w))/2
    d=u*sum(abs(c*z**3)*s*s for (s,z),c in zip(nodes,w))
    err,gap=kernel(nodes,w,br,T)
    assert take(record,'noise transverse axial_lower')==[n,d,err]
    low,high=take(record,'lo hi')
    assert low==n+d+err and gap<=high-low==12*T*(br[1]-br[0])<=one/2**60
    for (s,z),c,val in zip(nodes,w,raw):
        noise=Q(sign(c),2)
        long=T*(abs(z)**3-2*max(0,abs(z)-br[0])**3)
        assert val==long+sign(c)*u*abs(z)**3*s*s+noise
    for side in (1,-1):
        assert sum(c*y*side for c,y in zip(w,raw))==side*low
    return [low,high]
def step(i,par,geo,stream,records):
    m,X,L,e=geo
    u,b,T,U,a,B,t,val,*_=par
    d=next(stream)
    lam,slope,k,h,q,lim=take(d,'lam slope curvature h q strict_cap')
    assert int(d['case'])==i and 0<lam==t*(1-t)-(1-t)**2*b/(2*(1-b))
    assert slope==-t*t*val<0 and k==(3+6*T)*lam**2
    assert 0<h==min(one/2,(L-X)/(2*X*lam),-slope/(2*k)) and 1<q==1+h*lam<L/X
    assert lim==B+h*(slope+h*k)<B
    intervals={name:contrast(i,name,par,geo,h,q,next(records)) for name in ['finite','OLS','full_exchange']}
    intervals['repeat_nine']=[B,B]
    assert intervals=={name:vector(v) for name,v in json.loads(d['radii']).items()}
    out=intervals.pop('finite')
    assert out[1]<=lim
    for name,(a0,b0) in intervals.items():
        rank='better' if a0>out[1] else 'worse' if b0<out[0] else 'tie' if a0==b0==out[0]==out[1] else 'unresolved'
        assert json.loads(d['position'])[name]==rank
        count[name][rank]+=1
        if name!='repeat_nine':lost[name]+=int(a0>B)
    gains.append(((B-out[1])/B,(B-out[0])/B,i))
    return out
count={k:Counter() for k in ['OLS','full_exchange','repeat_nine']}
lost=Counter()
gains=[]
geos=[vector(row) for row in cfg['geometry']]
assert len(geos)==3
S0,St,W,Ca,De=[csvrows(n) for n in ['surface_controls','finite_step','raw_contrasts','case_summary','decisions']]
history=[]
refuse=0
for i in range(75):
    j,k=divmod(i,25)
    ix=next(Ca)
    m,X,L,e=geos[j]
    A=2*e/m**2
    assert e>0 and X>0 and 0<m<=1 and X*X*(1+m*m)==L*L
    u,b,T,U,a,B,t,val,holds,*_=pars[k]
    assert take(ix,'case scale template u T nine')==[i,j,k,u,T,B]
    M,G,cunit,nine=take(ix,'M G radius_unit nine_dimensional')
    assert M*X**3==A*u and G*X**3==6*m*m*A*T and cunit*X**2==A and nine==cunit*B
    assert 0<=u<=1 and T>=2 and u-4<0
    assert ix['state']==('saturated' if holds else 'finite_improvement')
    traces(i,'limited',L/X,pars[k],S0)
    if holds:
        traces(i,'entire',L/X,pars[k],S0)
        bounds=[B,B]
    else:
        bounds=step(i,pars[k],geos[j],St,W)
    assert bounds==vector(ix['contrast']) and vector(ix['dimensional'])==[cunit*v for v in bounds]
    for num in (-2,-1,0,1,2):
        row=next(De)
        assert take(row,'case multiple')==[i,num]
        for label,mult in [('lower',num-1),('upper',num+1)]:
            assert vector(row[label])==sorted(v*mult for v in bounds)
        assert row['decision']=={-2:'negative',2:'positive'}.get(num,'withhold')
        refuse+=abs(num)<=1
    if k==20 and j<2:
        num=11+16*j
        assert T==4 and u==0 and holds
        if prior:
            old=list(csvrows('optimum',prior))[num]
            assert vector(js('design.json',prior)['geometries'][j])==geos[j]
            assert take(old,'case scale A M G p q R')==[num,j,A,M,G,X,X,nine]
            assert old['dense']=='open' and Q(old['beta'])<0
        history.append(dict(case=i,prior=num,classification=ix['state']))
for it in (S0,St,W,Ca,De): assert next(it,None) is None
assert history==res['prior_cases']
for name,ctr in count.items():
    assert ctr==Counter(res['comparisons'][name])
facts=dict(templates=len(pars),cases=75,finite_strict_count=len(gains),continuous_lower_count=75-len(gains),
           thirteen_reading_contrasts=3*len(gains),surface_checks=300*(150-len(gains)),sign_controls=375,withheld=refuse)
for k,n in facts.items():assert n==res[k]
out=dict(verification_status='completed',round=144,independent_verifier_sha256=sha(Path(__file__)),result_sha256=sha(R/'results.json'),
         proof_files_sha256=res['proof_files_sha256'],previous_hashes_and_controls_replayed=bool(prior),**facts,
         nine_to_finite_relative_gain_extremes=[min(gains),max(gains)],comparisons=count,baseline_strictly_worse_than_nine=lost,
         equal_contact=js('algebra.json')['exact_contact'],prior=history,method='Polynomial critical points, signed raw third-order quadrature with extrema, within-line projection and two-world substitution',
         independent_physical_units=0)
print(json.dumps(out,default=str,indent=2))
