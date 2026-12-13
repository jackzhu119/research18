"""Independent R150 replay. Requires SymPy. Arguments are R150 and R149 output dirs."""
import ast
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
import sympy as sp

src=Path(__file__).resolve().parent
root,old=map(Path,sys.argv[1:])
def read(name):return json.loads((root/name).read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def encode(v):return json.loads(json.dumps(v,default=str))
def match(observed,expected):
    assert observed==encode(expected),(str(observed)[:240],str(expected)[:240])

assert __debug__
status,job,res,cp,design=map(read,['status.json','job.json','results.json','checkpoint.json','design.json'])
assert status['state']=='completed' and status['return_code']==0
assert status['round']==job['round']=='round-150' and job['args']==[]
assert status['pid']==21194 and status['identity']=='11775081'
assert job['launch_mark_utc']<=status['started_at_utc']<=status['ended_at_utc']
assert Path(status['program']).name==Path(job['program']).name=='signed_position.py'
assert digest(root/'results.json')==status['result_sha256']=='f2408e0486ee659f94a145f288825ef35da0461699dac93ada1ebcb4781fbfb0'
assert 0<res['elapsed_seconds']<design['wall_seconds']==120 and res['physical_measurements']==0
assert digest(src/'frozen.json')==digest(root/'frozen.json')=='0454a41e2b279e72592326cc8e277a293ecade152f51ef205c3f004237ffb751'
for name,h in read('frozen.json').items():
    assert digest(src/name)==h
    if name.endswith('.py'):assert res['program_sha256']==h
    else:assert digest(root/name)==h
assert cp['phase']=='complete' and cp['counts']==res['counts']
assert dict(cp['files'],**{'checkpoint.json':digest(root/'checkpoint.json')})==res['proof_files_sha256']
for name,h in res['proof_files_sha256'].items():assert digest(root/name)==h
exp=read('exposure.json')
assert exp['public_only'] and not any(exp[k] for k in ('raw_inputs','physical_measurements','physical_validation',
 'prior_scans_rescored','independent_laboratories','independent_instruments','independent_specimens','independent_calibration'))
for k,n in [('result','results'),('verification','verification'),('theory','theory')]:
    file=old/(n+('.md' if n=='theory' else '.json'))
    assert digest(file)==res['prior_sha256'][k]==exp['previous_hashes'][k]==design['previous_'+k+'_sha256']
assert json.loads((old/'verification.json').read_bytes())['verification_status']=='completed'
geom=design['geometry']
m,X,L0,e=(F(geom[k]) for k in ('m','X','L','epsilon'))
unit=2*e/(m*m*X*X)
assert unit==F(2,9)==F(res['unit'])==F(exp['unit']) and L0**2==(1+m*m)*X*X
rho=F(design['rho'])
assert rho==F(1,2)
Z=F(0)
grid=[F(i,8) for i in range(-4,5)]
half=grid[4:]
log=[(x.split()[0],ast.literal_eval(x.split(' ',1)[1])) for x in (root/'run.log').read_text().splitlines()]
assert log[0]==('sealed',{}) and len(log)==10 and log[-1]==('complete',res['counts'])
totals=Counter()
more=Counter()
records=[]

def bell(n):
    if n==0:return 1
    return sum(comb(n-1,k)*bell(n-1-k) for k in range(n))

def indices(mask):
    return [i for i in range(mask.bit_length()) if (mask>>i)&1]

def programs(mtx,kind):
    # Minimax values with exactly k cells. No list of set partitions is generated.
    size=len(mtx)
    whole=(1<<size)-1
    costs={}
    for mask in range(1,whole+1):
        ids=indices(mask)
        if kind=='separate' and ids[0]<4<=ids[-1]:continue
        if kind=='magnitude' and any(8-i not in ids for i in ids):continue
        if kind=='contiguous' and ids[-1]-ids[0]+1!=len(ids):continue
        costs[mask]=max(mtx[i][j] for i in ids for j in ids)
    def choices(mask):
        rest=mask
        while rest:
            if rest&(mask&-mask) and rest in costs:yield rest
            rest=(rest-1)&mask
    @lru_cache(None)
    def dp(mask):
        if not mask:return {0:(Z,1)}
        frontier={}
        for group in choices(mask):
            for k,(price,num) in dp(mask^group).items():
                v=max(price,costs[group])
                old,cnt=frontier.get(k+1,(v,0))
                frontier[k+1]=min(old,v),cnt+num
        return frontier
    def minimum(mask,target):
        return min(k for k,(v,_) in dp(mask).items() if v<=target)
    def budget(k):
        scores=[v for j,(v,_) in dp(whole).items() if j<=k]
        if not scores:return None
        price=min(scores)
        # Lexicographically first admissible certificate, including every tie.
        rem=whole
        path=[]
        while rem:
            x=min(t for t in choices(rem) if costs[t]<=price and
                  any(q<k-len(path) and v<=price for q,(v,n) in dp(rem^t).items()))
            rem^=x
            path.append(x)
        assert max(costs[h] for h in path)==price
        return [price,path]
    return minimum,budget,sum(n for _,n in dp(whole).values()),costs

def check_model(params,doc,summary):
    name=params[0]
    u,T,V,H,D=map(F,params[1:6])
    match(doc['parameters'],params)
    match(summary,doc['summary'])
    def slopes(s):
        # Solve interpolation moment equations for the weights.
        a=1/(1-s*s)
        return ((1-s)*a/2,-a,(1+s)*a/2)
    @lru_cache(None)
    def R(r):
        r=abs(r)
        return 2+u+((1+u+u*r)*r*r)/(2*(1-r*r))+(V+T)*r/2
    def check_support(s):
        box=wedge=mixed=axial=Z
        for j,factor in [(-1,F(1,2)),(0,F(-1)),(1,F(1,2))]:
            t=s if j==1 else Z
            sites=[F(-1),t,F(1)]
            w=slopes(t)
            assert [sum(h*x**i for h,x in zip(w,sites)) for i in range(3)]==[0,0,1]
            for x,h in zip(sites,w):
                box+=abs(h*factor)/2
                wedge+=u*abs(h*factor)*x*x*abs(x)*j*j
                axial+=T*h*factor*x**3
                mixed+=V*j*x*h*factor*abs(x-s)
        # Mixed variation contributes zero from z=0 on the negative row.
        # Integrating the tent derivative supplies the limiting value.
        assert abs(mixed)==V*abs(s)/2 and abs(axial)==T*abs(s)/2
        assert box+wedge+abs(axial)+abs(mixed)==R(s)
    def even(t):return H*t*t/(2-2*t*t)
    def odd(t):return D*t/(2-2*t*t)
    def P(t):return R(t)+even(t)+odd(t)
    def Q(t):return R(t)-even(t)-odd(t)
    def U(t):return R(t)+odd(t)
    def J(s,t):
        return (R(s)+R(t)+abs(even(s)-even(t))+abs(odd(s)-odd(t)))/2
    def pair(s,t):
        for r in (s,t):check_support(r)
        candidates=[]
        for a,b in product((1,-1),repeat=2):
            y=(-b*D,-a*H,b*D)
            z=[sum(w*v for w,v in zip(slopes(r),y))/2 for r in (s,t)]
            diam=max(z[0]+R(s)-z[1]+R(t),z[1]+R(t)-z[0]+R(s))
            candidates.append((diam/2,a,b,*z))
        v,a,b,c,d=max(candidates)
        assert J(s,t)==v
        more['corners']+=4
        return dict(s=s,t=t,radius=v,physical_radius=v*unit,corner=[a,b],
                    centers=[c,d],endpoints_open=[bool(V and r) for r in [s,t]])
    gr=doc['grid']
    match(gr['grid'],grid)
    match(gr['pairs'],[pair(s,t) for i,s in enumerate(grid) for t in grid[i:]])
    mat=[[J(s,t) for t in grid] for s in grid]
    assert J(-rho,rho)==U(rho)
    assert summary['name']==name and F(summary['oracle'])==R(rho) and F(summary['magnitude_floor'])==U(rho)
    if name=='unsafe_merge':
        counter=pair(-F(1,16),rho)
        lam=F(19,8)
        assert (P(rho)+Q(Z))/2==lam and U(rho)<lam
        assert counter['radius']-lam==F(1,510)
        match(doc['extra'],dict(limit=lam,one_label_each_side=lam,largest_same_magnitude=U(rho),
              pair=counter,strict_excess=F(1,510),N=1,n=0,S=2))
        totals['off_grid']+=1
    else:assert doc['extra'] is None
    totals['pair_costs']+=45
    codes={k:programs(mat,k) for k in ('free','separate','magnitude','contiguous')}
    assert gr['compared']=={k:v[2] for k,v in codes.items()}==dict(
         free=bell(9),separate=bell(4)*bell(5),magnitude=bell(5),contiguous=256)
    small=programs([a[4:] for a in mat[4:]],'free')
    assert small[2]==bell(5)==52
    totals.update(signed_partitions=bell(9),positive_partitions=bell(5))
    delta=Counter()
    assert len(gr['budgets'])==9
    for k,record in enumerate(gr['budgets'],1):
        values={k0:c[1](k) for k0,c in codes.items()}
        bins=[sum(1<<i for i,t in enumerate(grid)
                 if j*(2*rho)/k-rho<=t< (j+1)*(2*rho)/k-rho or (i==8 and j==k-1)) for j in range(k)]
        bins=[v for v in bins if v]
        values['uniform']=[max(codes['free'][3][t] for t in bins),bins]
        match(record,dict(k=k,optimal=values))
        for k0 in ('separate','magnitude','contiguous','uniform'):
            if values[k0] is None:assert k==1 and k0=='separate'
            else:
                assert values[k0][0]>=values['free'][0]
                delta[k0]+=int(values[k0][0]>values['free'][0])
        if D==0:assert values['magnitude'][0]==values['free'][0]
        totals['budget_labels']+=1
    for k in ('magnitude','uniform','contiguous'):totals['strict_vs_'+k]+=delta[k]
    more['strict_vs_separate']+=delta['separate']
    thresholds=sorted({v for row in mat for v in row if v>=R(rho)})
    assert len(gr['decisions'])==len(thresholds)
    for price,dec in zip(thresholds,gr['decisions']):
        outer=sum(1<<i for i,r in enumerate(half) if U(r)>price)
        N,n=small[0](31,price),small[0](outer,price)
        S=codes['free'][0](511,price)
        assert N+n<=S<=2*N
        if D==0 or params[-1]:assert S==N+n
        assert (F(dec['radius']),dec['N'],dec['n'],dec['S'])==(price,N,n,S)
        for key,mask,needed in [('greedy',31,N),('outer',outer,n)]:
            paths=dec[key]
            assert len(paths)==needed
            for path in paths:
                ids=indices(mask)
                x=[half[i] for i in ids]
                l=max(j for j in range(1,len(x)+1) if max(J(a,b) for a in x[:j] for b in x[:j])<=price)
                match(path,x[:l])
                mask-=sum(1<<i for i in ids[:l])
            assert not mask
    totals['thresholds']+=len(thresholds)
# Verify the piecewise shapes without using the proposed polynomial coefficients.
    x=sp.Symbol('x')
    R0=2+u+((1+u+u*x)*x*x)/(2*(1-x*x))+(V+T)*x/2
    functions=[R0+(h*H*x*x+d*D*x)/(2-2*x*x) for h,d in ((-1,-1),(-1,1),(1,1))]
    dr=doc['derivatives']
    polys=[]
    for index,f in enumerate(functions):
        pol=sp.Poly(sp.cancel(sp.diff(f,x)*2*(1-x*x)**2),x,domain=sp.QQ)
        polys.append(pol)
        if index==2:continue
        match(dr[['Pi','PiL'][index]],[F(pol.nth(i)) for i in range(5)])
        roots=[] if pol.is_zero else [r for r in pol.real_roots() if 0<r<rho]
        pts=sorted({sp.Integer(0),*roots,sp.Rational(rho)})
        changes=[int(sp.sign(pol.eval((a+b)/2))) for a,b in zip(pts,pts[1:])]
        if index==0:
            peak=F(params[-2])
            assert sp.Rational(peak) in pts
            assert all(s==0 or (s==1 and b<=peak) or (s==-1 and a>=peak)
                       for s,a,b in zip(changes,pts,pts[1:]))
        else:assert all(v>=0 for v in changes)==params[-1]
        pieces=dr['bernstein_Q'] if index==0 else [(Z,rho,1,dr['bernstein_L'])]
        for a,b,sgn,weights in pieces:
            a,b=F(a),F(b)
            rebuilt=sum(F(w)*comb(4,i)*x**i*(1-x)**(4-i) for i,w in enumerate(weights))
            assert sp.expand(rebuilt-pol.as_expr().subs(x,a+x*(b-a)))==0
            if not index or params[-1]:assert all(sgn*F(w)>=0 for w in weights)
    assert F(dr['P_derivative'])==F(sp.diff(functions[2],x).subs(x,rho))
    match(dr['Pi_at_end'],[F(polys[0].shift(sp.Rational(rho)).nth(i)) for i in range(5)])
    coeff=sp.cancel(functions[0].subs(x,rho-x)-functions[0].subs(x,rho))
    if coeff==0:
        j,c=0,Z
    else:
        lead=coeff.as_leading_term(x)
        j=int(lead.as_powers_dict()[x])
        c=F(sp.cancel(lead/(x**j)))
    assert j<=3 and dr['order']==j and F(dr['leading_coefficient'])==c
    order=j if c>0 else 0
    assert order==params[6]==summary['order']==dr['divergent_order']
    if order==1:assert c<F(dr['P_derivative'])
    assert dr['leading_multiplier']==(None if not order else 2 if D else 1)
    assert summary['exact_rule']==(D==0 or params[-1])
    if order:zero_case=dict(N='infinite',S='infinite')
    else:
        assert peak==rho
        zero_case=dict(N=1,S=2 if D>0 else 1)
    assert zero_case==dr['exact_precision']==summary['zero_excess']
    def inverse(fn,limit,values,bits):
        lo,hi=map(F,values)
        assert Z<=lo<=hi<=rho and (lo*2**bits).denominator==(hi*2**bits).denominator==1
        if lo==rho:assert fn(rho)<=limit
        elif lo==hi:assert fn(lo)==limit
        else:
            assert fn(lo)<limit<fn(hi)
            assert hi-lo==F(1,2**bits)
        more['inverse_brackets']+=1
        return lo,hi
    assert len(doc['continuum'])==5
    for slot,(k,sample) in enumerate(zip([4,12,32,64,128],doc['continuum'])):
        tol=F(1,2**k)
        y=R(rho)+tol
        assert (sample['k'],F(sample['eta']),F(sample['limit']),sample['dyadic_bits'])==(k,tol,y,k+48)
        tail=inverse(U,y,sample['tail_start'],k+48)
        for key,begin,outcome in [('N',(Z,Z),'one_side'),('n',tail,'tail')]:
            paths=sample['paths'][key]
            assert len(paths)==2
            limits=[]
            for i,path in enumerate(paths):
                p=begin[1-i]
                assert path['count']==len(path['moves'])<=1024
                for move in path['moves']:
                    a1,arg,lo,hi=map(F,move)
                    assert p==a1<rho and a1<=arg<=rho
                    qmax=max([Q(a1),Q(rho)]+([Q(peak)] if peak>=a1 else []))
                    assert qmax==Q(arg)
                    inverse(P,2*y-qmax,(lo,hi),k+48)
                    assert lo>=arg and P(lo)+qmax<=2*y
                    if lo<hi:assert P(hi)+qmax>2*y
                    p=lo if i==1 else hi
                    assert p>a1
                assert p==rho
                limits.append(path['count'])
            assert limits==sample[outcome] and limits[0]<=limits[1]
        nl,nh=sample['one_side']
        tl,th=sample['tail']
        assert sample['one_side']==summary['one_side'][slot]
        assert 1<=nl<=nh and 0<=tl<=th<=nh
        if D==0:assert th==0
        expected=[nl+tl,nh+th if summary['exact_rule'] else 2*nh]
        assert expected==sample['signed']==summary['signed_counts'][slot]
        totals['continuum_exact']+=int(expected[0]==expected[1])
        totals['continuum']+=1
        more['single_counts_exact']+=int(nl==nh and tl==th)
    totals['models']+=1
    records.append(dict(name=name,order=order,strict=dict(delta),counts=summary['signed_counts']))
    assert log[len(records)]==(name,dict(totals))

assert len(design['models'])==len(res['summary'])==8
for row,summ in zip(design['models'],res['summary']):
    check_model(row,read(row[0]+'.json'),summ)
assert dict(totals)==res['counts']
audit=dict(round=150,verification_status='completed',result_sha256=digest(root/'results.json'),
    audit_sha256=digest(Path(__file__)),proof_files_sha256=res['proof_files_sha256'],
    counts=dict(totals),extras=dict(more),records=records,
    method='Raw interpolants, independent signed and nonnegative subset programs, exact real roots and inverse checks.',
    scope='Conditional deterministic bounds. No new sample or physical validation.')
print(json.dumps(audit,indent=2))
