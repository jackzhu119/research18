"""R148 independent audit. Run with assertions and the R148, R147 run directories."""
import csv, json, hashlib, sys
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
from functools import lru_cache
from math import isqrt,comb
from collections import Counter,defaultdict
if not __debug__: raise RuntimeError("assertions required")
run,prior=map(Path,sys.argv[1:])
src=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f):return json.loads(f.read_bytes())
def rows(n):
    with (run/(n+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def check(r,**fields):
    for k,x in fields.items():assert r[k]==str(x),(r.get('case'),k,r[k],x)
def vals(r,k):return tuple(map(F,json.loads(r[k])))
def counter(r,k):return {F(x):F(y) for x,y in json.loads(r[k])}
def mask(r):return frozenset((int(j),F(z)) for j,z in r)
Z,U,H=F(0),F(1),F(1,2)
def sign(x):return (x>0)-(x<0)
cfg,res,exp,cp=(js(run/(s+'.json')) for s in ('design','results','exposure','checkpoint'))
seal=js(src/'frozen.json')
assert sha(src/'frozen.json')=='dded83a3f5bad2cc8af108c2ca8bcf9c0e6eea3bd5735476b0f328851d3c1a3e'
assert len(seal)==6 and all(sha(src/n)==v for n,v in seal.items())
assert res['program_sha256']==seal['unequal_columns.py']
assert sha(run/'results.json')=='0d3a73f6f86260b76ea0c3b5e0dd2ec78cefd6d71fc7ae411b4763c4d2d64ac8'
if (run/'status.json').exists():
    st,job=js(run/'status.json'),js(run/'job.json')
    assert st['result_sha256']==sha(run/'results.json') and st['state']=='completed' and st['return_code']==0
    assert job['round']==st['round']=='round-148' and job['program']==st['program']
    assert Path(st['program']).name=='unequal_columns.py' and job['args']==[]
    assert st['identity']=='10351930' and st['pid']==18082 and st['started_at_utc']==st['ended_at_utc']=='2026-12-13T04:02:43+00:00'
    assert job['launch_mark_utc']=='2026-12-13T04:02:42+00:00'
    assert (run/'run.log').read_text().splitlines()[-1]=='complete 12'
assert res['round']==cfg['round']==148 and res['status']=='completed_pending_review'
assert res['physical_measurements']==0 and 0<=res['elapsed_seconds']<cfg['time_limit_seconds']==120
assert cfg['previous_result_sha256']==sha(prior/'results.json')==js(prior/'verification.json')['result_sha256']
assert cfg['previous_verification_sha256']==sha(prior/'verification.json')
proof=res['proof_files_sha256']
assert len(proof)==13 and all(sha(run/n)==v for n,v in proof.items())
assert cp==dict(phase='complete',sha256={n:v for n,v in proof.items() if n!='checkpoint.json'})
assert all(sha(run/n)==sha(src/n) for n in (set(seal)&set(proof))|{'frozen.json'})
assert len(rows('data_citations'))==5 and exp['public_only'] and not any(exp[n] for n in
    ('physical_measurements','old_scans_rescored','independent_specimens','physical_validation','independent_instruments','independent_laboratories'))
m,X,L,e=(F(cfg['geometry'][k]) for k in ('m','X','L','epsilon'))
unit=2*e/(m*X)**2
assert X*X*(1+m*m)==L*L and F(exp['unit'])==unit==F(2,9)
count=Counter()
detail=Counter()
families=Counter()

def solve(mat,y):
    n=len(y)
    M=[[F(t) for t in r]+[F(s)] for r,s in zip(mat,y,strict=True)]
    for i in range(n):
        p=next(j for j in range(i,n) if M[j][i])
        M[i],M[p]=M[p],M[i]
        M[i]=[x/M[i][i] for x in M[i]]
        for j in range(n):
            if i!=j:M[j]=[x-M[j][i]*v for x,v in zip(M[j],M[i])]
    return [r[-1] for r in M]
@lru_cache(None)
def fit(nodes):
    # Full normal equations for coefficient two on one trace.
    gram=[[sum(x**(i+k) for x in nodes) for i in range(3)] for k in range(3)]
    a,b,c=solve(gram,[0,0,1])
    return {x:a+b*x+c*x*x for x in nodes if a+b*x+c*x*x}
def core(h):return tuple(sorted({-U,-h,h,U}))
def union(A,B,z):return A.get(z,Z)+B.get(z,Z)
def combine(A,B,p):
    d={x:A.get(x,Z)+p*(B.get(x,Z)-A.get(x,Z)) for x in A.keys()|B.keys()}
    return {x:y for x,y in d.items() if y}
def raw(M,N):
    return {(0,x):-y for x,y in M.items()}|{(j,x):w/2 for j in (-1,1) for x,w in N.items()}
def atom(h,q):
    return combine(fit((-U,-h,U)),fit((-U,h,U)),(1+q)/2)
def radius(a,b,u,T):
    return 1/(1-a*a)+(1+u*(1+b**3))/(1-b*b)+T*abs((1-b**3)/(1-b*b)-(1-a**3)/(1-a*a))
def discrim_sqrt(d):
    r=d.numerator*d.denominator
    n=isqrt(r)
    if n*n==r:return (F(n,d.denominator),)*2
    P=1<<360
    x=isqrt(r*P*P)
    return F(x,P*d.denominator),F(x+1,P*d.denominator)
@lru_cache(None)
def integrals(delta):
    # 6K from the left atoms by the three zero moments. Enclose roots algebraically.
    sites=sorted({-U,Z,U}|{x for x,_ in delta})
    low=high=k0=Z
    signs=set()
    for l,r in zip(sites,sites[1:]):
        coef=[-3*sum((w*z**j for z,w in delta if z<=l),Z) for j in range(3)]
        a,b,c=coef[0],-2*coef[1],coef[2]
        def P(t):return (a*t+b)*t+c
        def G(t):return t*(c+t*(b/2+t*a/3))
        if l==0:k0=c/6
        roots=[]
        if a!=0 and b*b>4*a*c:
            d=discrim_sqrt(b*b-4*a*c)
            for s in (-1,1):roots.append(sorted((-b+s*v)/(2*a) for v in d))
        elif not a and b:roots=[(-c/b,)*2]
        prev=l
        for x,y in sorted(roots)+[(r,r)]:
            if y<=l or x>r:continue
            assert prev<=x<=y<=r
            if x>prev:
                value=G(x)-G(prev)
                if value:signs.add((sign(l+x),sign(value)))
                low+=abs(value)
                high+=abs(value)
            high+=(y-x)*(abs(a)+abs(b)+abs(c))
            prev=y
        assert prev==r
    return low,high,k0,signs
def score(rec,A,B,u,T,orientation=None):
    W=raw(A,B)
    for j in (-1,0,1):
        assert [sum((w*z**k for (i,z),w in W.items() if i==j),Z) for k in range(3)]==[0,0,H if j else -U]
    assert all(W.get((-1,z),0)==W.get((1,z),0) for _,z in W)
    noise=H*sum(map(abs,W.values()))
    var=u*sum(abs(w)*abs(z)**3 for (i,z),w in W.items() if i)
    delta=tuple(sorted((x,B.get(x,Z)-A.get(x,Z)) for x in A.keys()|B.keys() if B.get(x,Z)!=A.get(x,Z)))
    lo,hi,k0,signs=integrals(delta)
    if orientation is not None:
        assert k0==0 and signs==({(1,orientation),(-1,-orientation)} if orientation else set()),signs
    kl,kh=F(rec['kernel_lo']),F(rec['kernel_hi'])
    assert 0<=kl<=lo<=hi<=kh and kh-kl<F(1,2**145),(kl,lo,hi,kh)
    detail['kernel_checks']+=1
    detail['kernel_nonsingletons']+=int(kl<kh)
    check(rec,noise=noise,variation=var,K0=k0,lower=noise+var+T*kl,upper=noise+var+T*kh)
    return noise+var+T*kl,noise+var+T*kh
def world(a,b,u,T,single=False):
    # Solve the four contact equations for g's even part, C, and both edges' affine offset.
    def residual(z):return T*(z**3-z if single else sign(a-b)*abs(z)**3)
    M=[[1,1,0,0],[1,a*a,0,0],[1,1,1,1],[1,b*b,b*b,1]]
    p,q,C,d=solve(M,[-H-residual(U),H-residual(a),H+u-residual(U),-H-u*b**3-residual(b)])
    g=lambda x:p+q*x*x+residual(x)
    return g,C,d
def replay_pair(rec,I,J,a,b,u,t,T,strict,single=False):
    g,C,d=world(a,b,u,t,single)
    assert 0<=t<=T
    check(rec,witness_C=C,witness_T=t,intercept=d)
    def lines(k):return [tuple(map(F,r)) for r in (json.loads(rec[k]) if type(rec[k])==str else rec[k])]
    center,edges=lines('center'),lines('each_edge')
    assert tuple(x for x,_ in center)==I and tuple(x for x,*_ in edges)==J
    for x,y in center:
        assert g(x)==y and abs(y)<=H
        if strict and abs(x) not in (a,U):assert abs(y)<H
    delta={}
    for x,y,change,h in edges:
        nominal=g(x)+C*x*x+d
        assert y==g(x) and abs(change)<=u*abs(x) and h==nominal/(1+2*u*abs(x)**3)
        assert h==nominal+change*x*x and abs(h)<=H
        if strict and abs(x) not in (b,U):assert abs(h)<H
        delta[x]=change
    # Recreate the physical data, both signs, including every trace's free level.
    for si in (-1,1):
        for j in (-1,0,1):
            for x in J if j else I:
                assert X**2*x*x*(1+j*j*m*m)<=L*L
                v=j*x
                height=si*2*e*(g(x)+(C+delta.get(x,Z))*v*v)
                baseline=si*2*e*d if j else Z
                err=-si*2*e*(dict(center)[x] if not j else next(w for z,_,_,w in edges if z==x))
                assert abs(err)<=e and height+baseline+err==0
                detail['raw_signed' if not single else 'raw_control']+=1
    detail['world_pairs']+=1
    return C
def face(a,b,u,T,role,z):
    g,C,d=world(a,b,u,T)
    return (g(z),H) if role=='axis' else (g(z)+C*z*z+d,H+u*abs(z)**3)
def boundary(a,b,u,role,z):
    y,r=face(a,b,u,Z,role,z)
    slope=face(a,b,u,U,role,z)[0]-y
    cut=min(v for v in ((r-y)/slope,(-r-y)/slope) if v>0)
    assert abs(y)<r and cut>1
    return cut,sign(slope)*(1 if role=='axis' else -1)
def grids():
    p=cfg['core']
    for a,b,u,T in product(*[map(F,p[k]) for k in ('a_and_b','a_and_b','u','T')]):
        yield 'core','core',a,b,u,T,'none',None,None,None,None
    for d in cfg['extra_columns']:
        a,b,u,z=[F(d[k]) for k in ('a','b','u','z')]
        role=d['row']
        cap,s=boundary(a,b,u,role,z)
        for lab,T in zip(cfg['extra_T'],(U,cap/2,cap,cap*2),strict=True):
            yield 'extra',d['id'],a,b,u,T,lab,role,z,cap,s
    for pow2,role in product(cfg['near_zero']['power'],cfg['near_zero']['roles']):
        h=F(1,2**pow2)
        yield 'near_zero',role,h if role=='axis' else Z,h if role=='edge' else Z,U,1/h**2,'h^-2',None,None,None,None
@lru_cache(None)
def candidates(pool):
    return [frozenset(s) for n in range(len(pool)+1) for s in combinations(pool,n)]
@lru_cache(None)
def interval(S,h):
    # Allowed values of the right half second moment of the contrast.
    values=[sum(c*x*x for x,c in fit((-U,y,U)).items() if x>0) for y in {-h,h} if {-U,y,U}<=S]
    return (min(values),max(values)) if values else None
def supports(I,J,a,b,T):
    by_size=[0]*(1+len(I)+2*len(J))
    good=set()
    for axis,left,right in product(candidates(I),candidates(J),candidates(J)):
        detail['strict_subsets']+=1
        L=interval(axis,a)
        R=interval(left&right,b)
        if not L or not R or (T and max(L[0],R[0])>min(L[1],R[1])):continue
        s=frozenset((j,x) for j,p in enumerate((left,axis,right),-1) for x in p)
        by_size[len(s)]+=1
        good.add(s)
    minimal={s for s in good if all(s-{x} not in good for x in s)}
    detail['strict_optimal_subsets']+=len(good)
    detail['minimal_supports']+=len(minimal)
    return min(map(len,minimal)),by_size,minimal
def nine_all(I,J,u,T,records):
    available=[(j,x) for j in (-1,0,1) for x in (J if j else I)]
    scores={}
    nshort=unmatched=0
    for sub in combinations(available,9):
        left,cent,right=[tuple(x for j,x in sub if j==k) for k in (-1,0,1)]
        if min(map(len,(left,cent,right)))<3:
            nshort+=1
        elif left!=right:unmatched+=1
        else:scores[(cent,left)]=None
    assert len(records)==len(scores)
    for r in records:
        key=vals(r,'central'),vals(r,'edge')
        assert scores[key] is None
        scores[key]=score(r,*map(fit,key),u,T)
    sizes=dict(all_nine=comb(len(available),9),short_row=nshort,unmatched_edges=unmatched,finite_nine=len(scores))
    assert sizes['all_nine']==nshort+unmatched+len(scores)
    count.update(sizes)
    return dict(**sizes,best9_lo=min(v[0] for v in scores.values()),best9_hi=min(v[1] for v in scores.values()))
def sided(A,B,u,T,role,z,s,a,b):
    P=fit((-U,z,U))
    cur=A if role=='axis' else B
    ch={x:s*(P.get(x,Z)-cur.get(x,Z)) for x in cur.keys()|P.keys()}
    # one-sided variation of each raw atom and pairing with the base kernel sign
    box=sum((H+(u*abs(x)**3 if role=='edge' else Z))*(sign(cur.get(x,Z))*c if cur.get(x,Z) else abs(c)) for x,c in ch.items())
    axial=T*sign(b-a)*(1 if role=='edge' else -1)*sum(abs(x)**3*v for x,v in ch.items())
    return box+axial
def scan_trials(rec,a,b,u,T,role,z,s,base,low):
    A,B=fit(core(a)),fit(core(b))
    rate=sided(A,B,u,T,role,z,s,a,b)
    assert rate<0 and 0<len(rec)<=cfg['max_dyadic_steps']
    for power,r in enumerate(rec,1):
        check(r,power=power,derivative=rate,direction=s)
        P=fit((-U,z,U))
        step=F(s,1<<power)
        M,N=(combine(A,P,step),B) if role=='axis' else (A,combine(B,P,step))
        assert M==counter(r,'central') and N==counter(r,'edge')
        l,v=score(r,M,N,u,T)
        assert v>=low and (v<base)==(power==len(rec))
        detail['dyadic_steps']+=1
    return v
def index(name):
    a=defaultdict(list)
    for r in rows(name):
        i=int(r['case'])
        assert 0<=i<68
        a[i].append(r)
    return a
designs,worlds=rows('designs'),rows('worlds')
nine,fits,trials=map(index,('nine','fits','directions'))
boundaries={}
for i,(sample,rec,w) in enumerate(zip(grids(),designs,worlds,strict=True)):
    group,name,a,b,u,T,tag,role,z,cap,s=sample
    families[group]+=1
    I,J=core(a),core(b)
    if role=='axis':I=tuple(sorted(I+(z,)))
    elif role=='edge':J=tuple(sorted(J+(z,)))
    n=len(I)+2*len(J)
    assert vals(rec,'central')==I and vals(rec,'edge')==J
    mode='strict' if cap is None or T<cap else 'at' if cap==T else 'past'
    count.update(['cases','regime_'+mode])
    count['raw_per_sign']+=n
    rstar=radius(a,b,u,T)
    check(rec,case=i,group=group,name=name,a=a,b=b,u=u,T=T,label=tag,boundary=cap or 'infinite',regime=mode,core=rstar,raw_total=n)
    check(w,case=i)
    lower=replay_pair(w,I,J,a,b,u,cap if mode=='past' else T,T,mode=='strict')
    upper=rstar
    excess=Z
    bridge=name in ('bridge4','bridge32') and mode!='strict'
    if cap:
        boundaries[name]=str(cap)
        v,tol=face(a,b,u,T,role,z)
        excess=max(Z,abs(v)-tol)
        assert sign(abs(v)-tol)==sign(T-cap)
    if mode=='past':
        upper=scan_trials(trials[i],a,b,u,T,role,z,s,rstar,lower)
        count['strict_improvements']+=1
    else:assert not trials[i] and upper==lower
    if bridge:
        assert cap==1/(1-b)
        q=fit((-U,z,U))
        upper=sum(abs(c)*(1+u*abs(x)**3) for x,c in q.items())
        assert upper==lower
        count['bridge_nine']+=1
    assert lower<=upper<=rstar and vals(rec,'physical_interval')==(unit*lower,unit*upper)
    check(rec,full_lower=lower,full_upper=upper,rejected_face_excess=excess)
    detail['unclosed_radii']+=int(lower<upper)
    seen=nine_all(I,J,u,T,nine[i])
    check(rec,**seen)
    assert seen['best9_hi']>=lower
    if group=='near_zero':
        h=max(a,b)
        assert seen['best9_lo']==seen['best9_hi']==radius(a,b,u,Z)+1/h
        assert rstar==radius(a,b,u,Z)+1/(1+h)
    Mset=mask(json.loads(rec['core_sparse']))
    if mode=='strict':
        nmin,dist,mins=supports(I,J,a,b,T)
        assert nmin==(9 if a==b or T==0 else 10 if a>b else 11)
        assert json.loads(rec['strict_optimal_counts'])==dist and Mset in mins and len(Mset)==nmin
        bases=json.loads(rec['strict_minimal_sets'])
        assert len(bases)==len(mins) and {mask(st) for st in bases}==mins
        check(rec,minimum=nmin)
        count['minimum_'+str(nmin)]+=1
        if nmin>9:assert seen['best9_lo']>upper
        else:assert seen['best9_hi']==lower
    else:
        assert rec['strict_optimal_counts']==rec['strict_minimal_sets']=='[]'
        check(rec,minimum=9 if bridge else 'not_claimed')
        if bridge:assert seen['best9_hi']==lower
    fset={f['fit']:f for f in fits[i]}
    assert len(fits[i])==4 and set(fset)=={'sparse','sparse_OLS','all_OLS','core_OLS'}
    for tag,r in fset.items():
        M,N=counter(r,'central'),counter(r,'edge')
        if tag=='sparse':
            assert frozenset(raw(M,N))==Mset
            assert set(M)<=set(core(a)) and set(N)<=set(core(b))
            assert all((c>0)==(abs(x)==1) for P in (M,N) for x,c in P.items())
            assert a in M and b in N
            budget=len(Mset)
        else:
            if tag=='core_OLS':S,V=core(a),core(b)
            elif tag=='all_OLS':S,V=I,J
            else:S,V=[tuple(sorted(x for k,x in Mset if k==j)) for j in (0,1)]
            assert (M,N)==(fit(S),fit(V))
            budget=len(S)+2*len(V)
        l,h=score(r,M,N,u,T,sign(b-a) if T and tag in ('sparse','core_OLS') else None)
        label='tie' if l==h==rstar else 'below' if h<rstar else 'above' if l>rstar else 'unresolved'
        assert h>=lower
        check(r,budget=budget,relative_to_core=label)
        count[tag+'_'+label]+=1
        if tag in ('sparse','core_OLS'):assert label=='tie'
        if tag=='sparse_OLS':
            assert label==('above' if min(a,b)>0 and a!=b and T>0 else 'tie')
            detail[mode+'_matched_OLS_'+label]+=1
        if tag=='all_OLS' and mode=='strict':detail['strict_pool_OLS_'+label]+=1
        detail['fit_records']+=1

neg=js(run/'unpaired.json')
a,b,u,T=(F(cfg['unpaired_control'][k]) for k in ('a','b','u','T'))
I=tuple(x for x in core(a) if x!=F(cfg['unpaired_control']['omit_axis']))
J=core(b)
v=replay_pair(neg['raw'],I,J,a,b,u,T,T,True,True)
l,h=score(neg['contrast'],fit(I),fit(J),u,T)
assert l==v==h==F(23,6) and F(neg['wrong_paired'])==radius(a,b,u,T)==F(7,2)
assert res['families']==dict(families)=={k:cfg['label_counts'][k] for k in ('core','extra','near_zero')}
assert count==Counter(res['counts']) and res['unpaired']==1 and count['cases']==cfg['label_counts']['main']==68
assert res['fit_records']==detail['fit_records']==272 and res['dyadic_trials']==detail['dyadic_steps']
result=dict(round=148,verification_status='completed',result_sha256=sha(run/'results.json'),
    proof_files_sha256=proof,independent_verifier_sha256=sha(Path(__file__)),frozen_sha256=sha(src/'frozen.json'),
    previous_verification_sha256=sha(prior/'verification.json'),counts=count,independent_counts=detail,
    families=families,boundaries=boundaries,unpaired_control=['7/2','23/6'],
    method='Contact system, signed raw worlds, normal equations, left kernels with 360-bit integer square-root enclosures, all subset masks and all nine-site layouts.',
    scope='Uniform minimax error under declared assumptions. No physical validation. Four past-contact radii not closed.')
print(json.dumps(result,indent=2))
