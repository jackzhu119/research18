"""R149 independent verifier. Supply R149 and R148 output directories. Requires SymPy."""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
import json,hashlib,sys,ast,csv
import sympy as sp
if not __debug__:raise RuntimeError('enable assertions')
run,prior=map(Path,sys.argv[1:])
src=Path(__file__).resolve().parent
def j(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def norm(o):return json.loads(json.dumps(o,default=str))
def check(row,**obj):
    for k,v in norm(obj).items():assert row[k]==v,(k,row[k],v)
cfg,res,exp,cp=[j(run/(t+'.json')) for t in ('design','results','exposure','checkpoint')]
seal=j(src/'frozen.json')
assert sha(src/'frozen.json')=='dd921eacf426c899d05ee9bd58a8b76686a18b898ac95ec057193380555c7cb8'
assert len(seal)==6 and all(sha(src/x)==v for x,v in seal.items())
assert res['program_sha256']==seal['position_information.py']
assert sha(run/'results.json')=='fe0067756d38966a9843e616cf6a5bc01583fad6a190d77243e3fd4b4cc39a54'
if (run/'status.json').exists():
    st,job=j(run/'status.json'),j(run/'job.json')
    assert st['state']=='completed' and st['result_sha256']==sha(run/'results.json') and st['return_code']==0
    assert st['round']==job['round']=='round-149' and st['program']==job['program']
    assert Path(st['program']).name=='position_information.py' and job['args']==[]
    assert st['identity']=='11029018' and st['pid']==18718
    assert st['started_at_utc']==job['launch_mark_utc']=='2026-12-13T05:55:33+00:00'
    assert st['ended_at_utc']=='2026-12-13T05:55:36+00:00'
    logs=(run/'run.log').read_text().splitlines()
    assert [line.split()[0] for line in logs]==['preliminaries']+['model_%02d'%i for i in range(20)]+['complete']
    assert ast.literal_eval(logs[-1].split(' ',1)[1])==res['counts']
assert res['status']=='completed_pending_review' and res['physical_measurements']==0
assert cfg['round']==res['round']==149 and 0<=res['elapsed_seconds']<cfg['time_limit_seconds']==120
assert cfg['previous_result_sha256']==sha(prior/'results.json')==j(prior/'verification.json')['result_sha256']
assert cfg['previous_verification_sha256']==sha(prior/'verification.json')
proof=res['proof_files_sha256']
assert len(proof)==49 and all(sha(run/n)==v for n,v in proof.items())
assert cp==dict(phase='complete',counts=res['counts'],files={n:v for n,v in proof.items() if n!='checkpoint.json'})
assert all(sha(src/n)==sha(run/n) for n in (set(seal)&set(proof))|{'frozen.json'})
assert len(list(csv.DictReader((run/'data_citations.csv').open())))==5
assert exp['public_only'] and not any(exp[n] for n in ('physical_measurements','physical_validation','independent_specimens',
    'independent_instruments','independent_laboratories','old_scans_rescored'))
Z,U,h=F(0),F(1),F(1,2)
m,X,L,eps,rho=(F(cfg['geometry'][k]) for k in ('m','X','L','epsilon','rho'))
unit=2*eps/(m*X)**2
assert L*L==X*X*(1+m*m) and F(exp['unit'])==F(res['unit'])==unit==F(2,9)
count,notes=Counter(),Counter()
def sgn(a):return (a>0)-(a<0)
def dot(a,b):return sum((x*y for x,y in zip(a,b,strict=True)),Z)
def vec(x):return tuple(map(F,x))
@lru_cache(None)
def geometry(s):
    return [(j,z) for j,t in [(-1,Z),(0,Z),(1,s)] for z in (-U,t,U)]
def interpolate(s,y):
    # Independent sequential interpolation in position and then row direction.
    d=[];aff=[]
    for i,t in enumerate((Z,Z,s)):
        l,b,r=y[3*i:3*i+3]
        first=(b-l)/(1+t)
        second=(r-b)/(1-t)
        k=(second-first)*h
        d.append(k)
        aff.extend((l+first-k*t,first+k*(1-t)))
    return [d[1],(d[2]-d[0])*h,(d[0]+d[2])*h-d[1]]+aff
def forward(s,theta):
    a,b,c,*f=theta
    return [f[2*(i+1)]+z*f[2*(i+1)+1]+(a+b*i+c*i*i)*z*z for i,z in geometry(s)]
@lru_cache(None)
def raw_weights(s):
    # C row of left inverse by the saturated full normal equations.
    A=sp.Matrix([[z*z,i*z*z,(i*z)**2]+[v if i==k else Z for k in (-1,0,1) for v in (U,z)] for i,z in geometry(s)])
    W=(A.T*A).inv()*A.T
    assert W*A==sp.eye(9)
    return vec(W.row(2))
@lru_cache(None)
def prices(s):
    w=raw_weights(s)
    g=geometry(s)
    noise=h*sum(map(abs,w))
    transverse=sum(abs(t)*abs(z)**3 for t,(i,z) in zip(w,g) if i)
    knots=sorted(set(z for _,z in g))
    axial=mixed=Z
    sw=[]
    for l,r in zip(knots,knots[1:]):
        # Bernstein coefficients of six times the axial Peano kernel.
        a,b,c=[sum(3*v*(z-x)*(z-y) for v,(i,z) in zip(w,g) if z>=r) for x,y in [(l,l),(l,r),(r,r)]]
        assert all(t*sgn(s)>=0 for t in (a,b,c))
        axial+=(r-l)*(abs(a)+abs(b)+abs(c))/3
        t=sum(v*i*z for v,(i,z) in zip(w,g) if z>=r)
        if t and (not sw or t!=sw[-1]):sw.append(t)
        mixed+=abs(t)*(r-l)
    if s:assert len(sw)==2 and sw[0]*sw[1]<0
    assert axial==mixed==abs(s)/2
    return noise,transverse,axial,mixed
def R(s,p):
    u,T,V,A,D=p
    return dot(prices(s),(1,u,T,V))
def G(s,p):return dot(raw_weights(s),obs(p,1,1))-dot(raw_weights(Z),obs(p,1,1))
def obs(p,a,b):return [Z]*6+[-b*p[4],-a*p[3],b*p[4]]

# C² interpolation conditions of the rounded absolute value, in t/delta.
x=sp.Symbol('x')
ps=sp.symbols('p0:3')
P=sum(t*x**(2*i) for i,t in enumerate(ps))
Q=sp.expand(P.subs(sp.solve([P.subs(x,1)-1,P.diff(x).subs(x,1)-1,P.diff(x,2).subs(x,1)],ps)))
assert sp.expand(Q.diff(x,2)-3*(1-x*x)/2)==0
assert Q.subs(x,-1)==1 and Q.diff(x).subs(x,-1)==-1 and Q.diff(x,2).subs(x,-1)==0
bump=(1-x*x)**3
assert all(bump.diff(x,k).subs(x,x0)==0 for x0 in (1,-1) for k in range(3))
def smooth(t,d):
    if abs(t)>=d:return abs(t)
    # Factor the excess over the exact absolute value.
    return abs(t)+(d-abs(t))**3*(3*d+abs(t))/(8*d**3)
assert sp.expand(Q-x-(1-x)**3*(3+x)/8)==0
def world(w,p,Y,s,side,k):
    u,T,V,A,D=p
    delta=(1-abs(s))*F(1,2**k)
    traw=geometry(s)
    W=raw_weights(s)
    nxt=interpolate(s,Y)
    assert forward(s,nxt)==Y and nxt[2]==dot(W,Y)
    c=nxt[2];limit=c+side*R(s,p)
    theta=vec(w['theta']);noise=vec(w['noise'])
    knots=sorted(set(z for _,z in traw))
    vals=sorted((z,side*u*abs(z)*(1 if abs(z)<1 else -1)) for z in knots)
    check(w,s=s,side=side,power=k,delta=delta,center=c,limit=limit,cubic=-side*sgn(s)*T,
          soft_multiplier=-side*sgn(s)*V,adjustments=vals,physical_C=unit*theta[2])
    assert all(abs(t)==h and v*t*side<0 for v,t in zip(W,noise,strict=True))
    radii={z:min(abs(q-z) for q in knots if q!=z)/3 for z in knots if z}
    assert all(d<abs(z) for z,d in radii.items())
    assert all(abs(a-b)>radii[a]+radii[b] for a,b in combinations(radii,2))
    g=[];q=[];rem=[]
    for i,z in traw:
        assert (1+i*i*m*m)*(X*z)**2<=L*L
        a=sum(amt/abs(y)*abs(z)*max(Z,1-((z-y)/radii[y])**2)**3 for y,amt in vals if y)
        assert a==dict(vals)[z] and abs(a)<=u*abs(z)
        g.append(F(w['cubic'])*z**3)
        q.append(i*z*F(w['soft_multiplier'])*smooth(z-s,delta))
        rem.append(a*(i*z)**2)
    part=[-side*dot(W,v) for v in (noise,rem,g,q)]
    gap=R(s,p)-sum(part)
    assert gap==F(3,16)*V*delta*abs(s)/(1-s*s) and (gap>0)==bool(V*s)
    check(w,gap=gap,parts=part)
    assert theta[2]==limit-side*gap
    net=[sum(r) for r in zip(g,q,rem,noise,strict=True)]
    assert list(theta)==interpolate(s,[y-v for y,v in zip(Y,net)])
    for base,extra,y in zip(forward(s,theta),net,Y,strict=True):
        assert 2*eps*(base+extra)==2*eps*y
        count['raw_checks']+=1
    count['unattained_worlds']+=int(bool(gap))
    return theta[2],limit

def controls():
    rows=j(run/'counterexamples.json')
    assert len(rows)==6
    for k,(r,a) in zip(cfg['scale_powers'],zip(rows[::2],rows[1::2]),strict=True):
        s=F(1,2**k); W=1/s**2
        y=[Z]*6+[-W,Z,W]
        check(r,kind='unknown_location',power=k,data=y,positions=[Z,s],theta=[interpolate(t,y) for t in (Z,s)])
        for t,pars in zip([Z,s],r['theta']):
            assert forward(t,vec(pars))==y and F(pars[2])==W*t/2/(1-t*t)
        check(a,kind='no_mixed_cap',location=s,power=k,extra_v_z2=-W,opposite='negate',data=[Z]*9)
        assert F(a['theta'][2])==s*W/2
        for mult in (-1,1):
            assert all(x==mult*W*i*z**3 for x,(i,z) in zip(forward(s,[mult*t for t in vec(a['theta'])]),geometry(s)))
        count['nonfinite_controls']+=2
controls()
def models():
    S=cfg['proportional']
    for u,k in product(map(F,S['u']),map(F,S['kappa'])):
        yield 'proportional',(u,u/2,u/2,k*(1+u),k*u),k,k<=1,'increasing' if k<=1 else 'decreasing'
    for label,u,T,V,A,D,ok,rule in cfg['general']:yield label,vec((u,T,V,A,D)),None,ok,rule
n=cfg['tiles']
locations=[rho*i/n for i in range(n+1)]
def coefficients(p,a,b):
    # R(s)+a*H*s²/[2(1-s²)]+b*D*s/[2(1-s²)] subtracting the common center at zero.
    u,T,V,H,D=p
    return (2+u, T+V+b*D,1+u+a*H,u-T-V)
def evaluate(coeff,l,r):
    c,*poly=coeff
    lo=sum(min(v*l**i,v*r**i) for i,v in enumerate(poly,1))
    hi=sum(max(v*l**i,v*r**i) for i,v in enumerate(poly,1))
    bounds=[c+t/(2*(1-z*z)) for t,z in product((lo,hi),(l,r))]
    return min(bounds),max(bounds)
@lru_cache(None)
def critical(coeff):
    c,*v=coeff
    num=sum(t*x**i for i,t in enumerate(v,1))
    poly=sp.Poly(sp.expand(sp.diff(num,x)*(1-x*x)+2*x*num),x)
    if poly.is_zero:return [],True
    # Determine the sign of Q' approaching rho from the left, even at a horizontal tangent.
    slope=next(F(poly.diff((x,k)).eval(rho))*(-1)**k for k in range(poly.degree()+1) if poly.diff((x,k)).eval(rho))
    return [(F(a),F(b)) for (a,b),mult in poly.intervals(eps=sp.Rational(1,10**40)) if 0<a<=b<rho],slope>0
def extrema(p,l,r):
    # Directly maximize the two opposite limits at each of the four data corners.
    tests={}
    for a,b in product([-1,1],repeat=2):
        cf=coefficients(p,a,b)
        cuts=[(l,l),(r,r)]
        for A,B in critical(cf)[0]:
            if B<=l or A>=r:continue
            assert l<A<=B<r
            cuts.append((A,B))
        allpoints=[(evaluate(cf,A,B),A,B) for A,B in cuts]
        best=max(v[0] for v,_,_ in allpoints)
        worst=max(v[1] for v,_,_ in allpoints)
        tests[a,b]=(best,worst,[A for (lo,hi),A,B in allpoints if lo==best and A==B])
        notes['corner_maxima']+=1
    w=max(tests[a,b][1]+tests[-a,-b][1] for a,b in tests)/2
    val,P,att=tests[1,1];lo,Q,sites=tests[-1,-1]
    assert P==val and r in att and lo==Q and (P+Q)/2==w and sites
    assert P==R(r,p)+G(r,p) and Q==R(sites[0],p)-G(sites[0],p)
    return w,sites[0],P,Q
def raw_audit(i,p):
    with (run/('worlds_%02d.jsonl'%i)).open() as f:lines=list(map(json.loads,f))
    pairs=product(map(F,cfg['world_offsets']),cfg['signed_data'],cfg['smoothing_powers'])
    for (s,ds,k),d in zip(pairs,lines[:24],strict=True):
        y=obs(p,ds,ds)
        c=dot(raw_weights(s),y); base=dot(raw_weights(Z),y)
        radius=R(s,p)
        check(d,kind='point',model=i,Y=y,nominal=base,nominal_required=radius+abs(c-base),
              translate=radius-c,zero_attained=not bool(p[2]*s),positive_margin=False)
        vals=[world(w,p,y,s,side,k) for w,side in zip(d['worlds'],(-1,1),strict=True)]
        assert vals[1][1]-vals[0][1]==2*radius
        moved=[v+(radius-c)*(t*z)**2 for v,(t,z) in zip(y,geometry(s))]
        assert dot(raw_weights(s),moved)==radius
        notes['zero_only_as_limit']+=int(vals[0][0]>vals[0][1])
        notes['nominal_interval_insufficient']+=int(radius+abs(c-base)>R(Z,p))
        count['main_world_pairs']+=1
    costs={}
    for (j,k),d in zip(combinations(range(n+1),2),lines[24:],strict=True):
        l,r=locations[j],locations[k]
        v,s,P,Q=extrema(p,l,r)
        check(d,kind='span',model=i,tiles=[j,k],Y=obs(p,1,1),left=l,right=r,low_site=s,P=P,max_Q=Q,radius=v,physical_radius=v*unit)
        vals=[world(w,p,obs(p,1,1),t,side,24) for w,side,t in zip(d['worlds'],(-1,1),(s,r),strict=True)]
        assert vals[1][1]-vals[0][1]==2*v
        if Q>max(R(t,p)-G(t,p) for t in [l,r]):count['interior_maxima']+=1
        costs[j,k]=v
        count['cell_world_pairs']+=1
        count['cells']+=1
    return costs

def patterns():
    # Independent restricted growth words, ordered lexicographically for the archived digest.
    for seq in product(*(range(i+1) for i in range(n))):
        if any(k>1+max(seq[:i]) for i,k in enumerate(seq) if i):continue
        blocks=[tuple(j for j,k in enumerate(seq) if k==b) for b in range(max(seq)+1)]
        yield tuple(sum(2**x for x in B) for B in blocks),tuple((min(B),max(B)+1) for B in blocks),list(seq)==sorted(seq)
allwords=list(patterns())
assert len(allwords)==4140 and sum(a[-1] for a in allwords)==128
def partition_audit(costs,general,tab):
    counts=Counter();ties=Counter();best={};stream=hashlib.sha256()
    for B,inds,con in allwords:
        if general and not con:continue
        cost=max(costs[ind] for ind in inds)
        stream.update((json.dumps([B,str(cost)],separators=(',',':'))+'\n').encode())
        count['tested_tile_partitions']+=1
        for typ in ['all']+['contiguous']*con:
            key=typ+str(len(B))
            counts[key]+=1
            if key not in best or cost<best[key][0]:best[key]=(cost,B);ties[key]=1
            elif cost==best[key][0]:ties[key]+=1
    check(tab,scanned=128 if general else 4140,counts=counts,optima=best,tie_counts=ties,sha256=stream.hexdigest())
    dp={(0,0):Z}
    for k in range(1,n+1):
        for r in range(k,n+1):
            dp[k,r]=min(max(dp[k-1,l],costs[l,r]) for l in range(r) if (k-1,l) in dp)
        assert dp[k,n]==best['all'+str(k)][0]==best['contiguous'+str(k)][0]
    for val,(label,ends) in zip(sorted(set(costs.values())),tab['greedy'],strict=True):
        assert F(label)==val and ends[0]==0
        for l,r in zip(ends,ends[1:]):
            assert costs[l,r]<=val and (r==n or costs[l,r+1]>val)
        sat=ends[-1]==n
        assert sat or costs[ends[-1],ends[-1]+1]>val
        assert sat==(dp[n,n]<=val)
        if sat:assert min(k for k in range(1,n+1) if dp[k,n]<=val)==len(ends)-1
        notes['greedy_checks']+=1
    return [Z]+[dp[k,n] for k in range(1,n+1)]
def design_audit(i,p,kappa,retains):
    t=j(run/('design_%02d.json'%i));assert t['model']==i
    costs=raw_audit(i,p)
    frontier=partition_audit(costs,kappa is None,t['table'])
    oracle=R(rho,p)
    assert critical(coefficients(p,-1,-1))[1]==retains
    if retains:notes['finite_oracle_models']+=1
    for K,rec in zip(cfg['code_sizes'],t['plans'],strict=True):
        uniform=max(costs[a,a+n//K] for a in range(0,n,n//K))
        r0=R(Z,p)
        check(rec,model=i,K=K,oracle=oracle,grid_best=frontier[K],uniform=uniform,nominal_assumed=r0,
            nominal_honest=oracle+G(rho,p),finite_oracle=retains)
        count['design']+=1
        if kappa is None:
            check(rec,scope='grid optimum only')
            notes['general_grid_strict']+=int(frontier[K]<uniform)
            continue
        k=kappa
        cap=oracle-r0
        if k<=1:
            cuts=[cap*l/K for l in range(K+1)]
            q=Z
        else:
            # Equal costs imply successive distances shrink by the ratio of the two endpoint multipliers.
            q=(k-1)/(1+k)
            lengths=[q**a for a in range(K)]
            cuts=[sum(lengths[:a],Z)*cap/sum(lengths) for a in range(K+1)]
        def cell(a,b):return r0+max(2*b,(1+k)*b+(1-k)*a)/2
        vals=[cell(a,b) for a,b in zip(cuts,cuts[1:])]
        opt=max(vals)
        equal=max(cell(j*cap/K,(j+1)*cap/K) for j in range(K))
        assert oracle<=opt<=frontier[K] and opt<=min(equal,uniform)
        if k>1:
            assert len(set(vals))==1 and (opt-r0)*(1-q**K)==cap and (opt-r0)*(1-q**(K-1))<cap
        strict=(k>1 and K>1)
        assert (uniform>opt)==(equal>opt)==strict
        count['strict_over_both']+=int(strict)
        check(rec,scope='all location codes',q=q,optimum=opt,x_cuts=cuts,cell_radii=vals,
            equal_radius=equal,physical_optimum=unit*opt,bits=(K-1).bit_length(),least_labels_at_this_radius=K if k>1 else 1)
        for y,pair in zip(cuts[1:-1],rec['site_brackets'],strict=True):
            a,b=vec(pair)
            def poly(t):return (1+p[0]+2*y)*t*t+p[0]*t-2*y
            assert 0<=a<=b<=rho and b-a<=rho/2**cfg['bracket_steps'] and poly(a)<=0<=poly(b)
            notes['inverse_cuts']+=1
for i,((name,p,k,ok,rule),raw) in enumerate(zip(models(),j(run/'models.json'),strict=True)):
    check(raw,name=name,u=p[0],T=p[1],V=p[2],H=p[3],D=p[4],kappa=k,retains=ok,rule=rule)
    count['general' if k is None else 'proportional']+=1
    design_audit(i,p,k,ok)
assert count==Counter(res['counts']) and all(count[k]==v for k,v in cfg['labels'].items())
result=dict(round=149,verification_status='completed',result_sha256=sha(run/'results.json'),proof_files_sha256=proof,
    independent_verifier_sha256=sha(Path(__file__)),frozen_sha256=sha(src/'frozen.json'),previous_verification_sha256=sha(prior/'verification.json'),
    counts=count,extra=notes,method='Per-trace interpolation and normal equations, Bernstein kernels, exact stationary root isolation, growth words, independent interval DP and algebraic inverse checks.',
    scope='A single displaced coordinate, exact readout codes, stated deterministic model. No physical validation.')
print(json.dumps(result,indent=2))
