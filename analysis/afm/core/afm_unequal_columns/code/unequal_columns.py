"""R148. Analytical weights, exact witness checks and certified Peano integrals."""
import csv,json,hashlib,signal,shutil,sys,time
from collections import Counter
from pathlib import Path
from fractions import Fraction as Q
from itertools import combinations,product
from math import comb
from functools import lru_cache

src=Path(__file__).resolve().parent
cfg=json.loads((src/'design.json').read_bytes())
Z,O,H=Q(0),Q(1),Q(1,2)
files=[]
where={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(o):return json.dumps(o,default=str,separators=(',',':'),allow_nan=False)
def dump(f,obj,register=True):
    p=out/('.'+f+'.part')
    p.write_text(json.dumps(obj,default=str,indent=2,allow_nan=False)+'\n')
    p.replace(out/f)
    if register:files.append(f)
def put(f,rows):
    p=out/('.'+f+'.part')
    with p.open('w',newline='') as g:
        writer=csv.DictWriter(g,fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:encode(v) if isinstance(v,(list,tuple,dict)) else v for k,v in r.items()})
    p.replace(out/f)
    files.append(f)
def checkpoint(name):
    dump('checkpoint.json',dict(phase=name,sha256={f:sha(out/f) for f in files}),False)
    print(name,len(files),flush=True)
def sgn(y):return int(y>0)-int(y<0)
def A(t):return 1/(1-t*t)
def B(t,u):return A(t)*(1+u*(1+t**3))
def f(t):return 1+t*t/(1+t)
def m(t):return t/(1+t)
def R(a,b,u,T):return A(a)+B(b,u)+T*abs(f(b)-f(a))
def grid(h):return tuple(sorted({-O,-h,h,O}))
def sparse(w):return {z:c for z,c in sorted(w.items()) if c}
def listed(w):return list(w.items())
def diff(h,q):
    assert abs(q)<=1
    w={-O:H*A(h)*(1-h*q),O:H*A(h)*(1+h*q)}
    for sign in (-1,1):
        z=sign*h
        w[z]=w.get(z,Z)-H*A(h)*(1+sign*q)
    return sparse(w)
def mix(old,new,p):
    return sparse({z:(1-p)*old.get(z,Z)+p*new.get(z,Z) for z in set(old)|set(new)})
def trip(nodes):
    x,y,z=nodes
    return {x:1/((y-x)*(z-x)),y:-1/((y-x)*(z-y)),z:1/((z-y)*(z-x))}
def fit(nodes):
    # Quadratic fit to an individual row, returned as weights for the z² coefficient.
    mean=sum(nodes)/len(nodes)
    sq=sum(x*x for x in nodes)/len(nodes)
    slope=sum((x-mean)*(x*x-sq) for x in nodes)/sum((x-mean)**2 for x in nodes)
    r={x:x*x-sq-(x-mean)*slope for x in nodes}
    norm=sum(v*v for v in r.values())
    return sparse({x:v/norm for x,v in r.items()})
def moments(w):
    assert [sum(q*z**i for z,q in w.items()) for i in (0,1,2)]==[0,0,1]
def abs_part(c,b,a,l,r):
    # The polynomial is monotone on this piece. Integrate all except a possible sign bracket.
    def val(t):return c+t*(b+t*a)
    def prim(t):return t*(c+t*(b/2+t*a/3))
    if val(l)*val(r)>=0:
        area=abs(prim(r)-prim(l))
        return area,area
    lo,hi=l,r
    for _ in range(cfg['kernel_bisections']):
        mid=(lo+hi)/2
        if val(mid)==0:
            lo=hi=mid
            break
        if sgn(val(lo))==sgn(val(mid)):lo=mid
        else:hi=mid
    area=abs(prim(lo)-prim(l))+abs(prim(r)-prim(hi))
    return area,area+(hi-lo)*max(abs(val(lo)),abs(val(hi)))
@lru_cache(None)
def kernel(items):
    nodes=sorted(set(z for z,v in items)|{-O,Z,O})
    lo=hi=Z
    for l,r in zip(nodes,nodes[1:]):
        a=b=c=Z
        for z,v in items:
            if z>=r:
                c+=v*z*z/2
                b-=v*z
                a+=v/2
        knots=[l,r]
        if a and l< -b/(2*a)<r:knots.insert(1,-b/(2*a))
        for l1,r1 in zip(knots,knots[1:]):
            x,y=abs_part(c,b,a,l1,r1)
            lo+=x
            hi+=y
    return 6*lo,6*hi
def score(mu,nu,u,T):
    moments(mu)
    moments(nu)
    noise=(sum(map(abs,mu.values()))+sum(map(abs,nu.values())))/2
    var=sum(abs(w)*abs(z)**3*u for z,w in nu.items())
    delta=sparse({z:nu.get(z,Z)-mu.get(z,Z) for z in set(mu)|set(nu)})
    k0=sum(w*z*z*H for z,w in delta.items() if z>0)+Z
    lo,hi=kernel(tuple(delta.items()))
    return dict(noise=noise,variation=var,K0=k0,kernel_lo=lo,kernel_hi=hi,
           lower=noise+var+T*lo,upper=noise+var+T*hi)
def compare(result,v):
    lo,hi=result['lower'],result['upper']
    assert lo<=hi
    return 'tie' if lo==hi==v else 'above' if lo>v else 'below' if hi<v else 'unresolved'
def threshold(a,b,u,row,z):
    assert a!=b
    t=abs(z)
    if row=='axis':
        h=a
        positive=b>a
        price=A(t)-A(h) if positive else A(h)
    else:
        assert row=='edge'
        h=b
        positive=a>b
        price=B(t,u)-B(h,u) if positive else B(h,u)-u*f(t)
    assert h<t<1 and price>f(t)-f(h)>0
    return price/(f(t)-f(h)),(O if positive else -O),price

def chosen(a,b,T):
    if T==0 or a==b:return O,O
    if a>b:return m(b)/m(a),O
    return O,m(a)/m(b)
def support(mu,nu):
    return frozenset([(0,z) for z in mu]+[(j,z) for j in (-1,1) for z in nu])
def optimal_masks(a,b,T,N):
    # All distinguishable supports. Nonzero unsaturated q carries both interior points.
    samples={-O,Z,O}
    if a>b:samples.update([m(b)/m(a),-m(b)/m(a)])
    if b>a:samples.update([m(a)/m(b),-m(a)/m(b)])
    family={support(diff(a,r),diff(b,s)) for r,s in product(samples,repeat=2) if not T or r*m(a)==s*m(b)}
    bases=[p for p in family if not any(v<p for v in family)]
    size=min(map(len,bases))
    # Inclusion-exclusion over all supersets of each inclusion-minimal support.
    counts=[0]*(N+1)
    for n in range(1,len(bases)+1):
        for sub in combinations(bases,n):
            t=len(frozenset.union(*sub))
            for k in range(t,N+1):counts[k]+=(-1)**(n+1)*comb(N-t,k-t)
    assert counts[size]>0 and counts[-1]==1 and all(0<=v<=comb(N,i) for i,v in enumerate(counts))
    assert size==(9 if T==0 or a==b else 10 if a>b else 11)
    return size,counts,sorted([sorted(v) for v in bases])
def lower_pair(I,J,a,b,u,T,missing=False):
    C=R(a,b,u,T) if not missing else A(a)+B(b,u)+T*a
    sigma=sgn(a-b)
    def g(z):
        cubic=z**3-z+a*(1-z*z) if missing else sigma*(abs(z)**3-1+f(a)*(1-z*z))
        return -H+A(a)*(1-z*z)+T*cubic
    alpha=1+u-C
    axes=[]
    edges=[]
    for z in I:
        v=g(z)
        assert abs(v)<=H and (abs(z) not in (a,1) or v==(H if abs(z)==a else -H))
        axes.append([z,v])
    for z in J:
        y=g(z)+C*z*z+alpha
        delta=(y/(1+2*u*abs(z)**3)-y)/(z*z) if z else Z
        value=g(z)+(C+delta)*z*z+alpha
        assert abs(delta)<=u*abs(z) and abs(value)<=H
        assert abs(z) not in (b,1) or value==(H if abs(z)==1 else -H)
        edges.append([z,g(z),delta,value])
    for sign in (-1,1):
        for z,h in axes:
            err=-sign*h
            assert abs(err)<=H and sign*h+err==0
        for z,y,delta,v in edges:
            for j in (-1,1):
                err=-sign*v
                assert abs(err)<=H and sign*(y+(C+delta)*(j*z)**2+alpha)+err==0
    return dict(witness_T=T,witness_C=C,intercept=alpha,center=axes,each_edge=edges)

def source():
    c=cfg['core']
    for a,b,u,T in product(*[tuple(map(Q,t)) for t in [c['a_and_b'],c['a_and_b'],c['u'],c['T']]]):
        yield 'core','core',a,b,u,T,'none',None,None
    for obj in cfg['extra_columns']:
        a,b,u,z=[Q(obj[k]) for k in ('a','b','u','z')]
        cap,_,_=threshold(a,b,u,obj['row'],z)
        for tag,T in zip(cfg['extra_T'],(O,cap/2,cap,2*cap),strict=True):
            yield 'extra',obj['id'],a,b,u,T,tag,obj['row'],z
    stress=cfg['near_zero']
    for p in stress['power']:
        h=Q(1,2**p)
        for role in stress['roles']:
            a,b=(h,Z) if role=='axis' else (Z,h)
            yield 'near_zero',role,a,b,Q(stress['u']),1/(h*h),'h^-2',None,None
def better(a,b,u,T,row,z,cap,idx,trials):
    mu,nu=diff(a,Z),diff(b,Z)
    base=R(a,b,u,T)
    cutoff,sign,cost=threshold(a,b,u,row,z)
    rate=cost-T*(f(abs(z))-f(a if row=='axis' else b))
    assert cutoff==cap and rate<0
    for k in range(1,cfg['max_dyadic_steps']+1):
        step=Q(1,2**k)
        new=diff(abs(z),sgn(z))
        ma,mb=(mix(mu,new,sign*step),nu) if row=='axis' else (mu,mix(nu,new,sign*step))
        rec=score(ma,mb,u,T)
        trials.append(dict(case=idx,power=k,direction=sign,derivative=rate,central=listed(ma),edge=listed(mb),**rec))
        if rec['upper']<base:return rec['upper']
    return None
def nine_scores(idx,I,J,u,T,rows):
    lo,hi=None,None
    hits=0
    for c,e in product(combinations(I,3),combinations(J,3)):
        metric=score(trip(c),trip(e),u,T)
        rows.append(dict(case=idx,central=c,edge=e,**metric))
        lo=metric['lower'] if lo is None else min(lo,metric['lower'])
        hi=metric['upper'] if hi is None else min(hi,metric['upper'])
        hits+=1
    n=len(I)+2*len(J)
    eligible=comb(len(I),3)*comb(len(J),3)**2
    total=comb(n,9)
    assert hits==comb(len(I),3)*comb(len(J),3)
    return dict(all_nine=total,short_row=total-eligible,unmatched_edges=eligible-hits,finite_nine=hits,best9_lo=lo,best9_hi=hi)
def unpaired():
    sp=cfg['unpaired_control']
    a,b,u,T=[Q(sp[k]) for k in ('a','b','u','T')]
    I=tuple(y for y in grid(a) if y!=Q(sp['omit_axis']))
    J=grid(b)
    assert b==0 and a>0 and len(I)==len(J)==3
    cert=lower_pair(I,J,a,b,u,T,True)
    upper=score(trip(I),trip(J),u,T)
    assert upper['lower']==upper['upper']==cert['witness_C']>R(a,b,u,T)
    dump('unpaired.json',dict(wrong_paired=R(a,b,u,T),raw=cert,contrast=upper))
def run():
    start=time.monotonic()
    where.update(stage='seal')
    for n,h in json.loads((src/'frozen.json').read_bytes()).items():assert sha(src/n)==h
    for n in ('design.json','protocol.md','theory.md','frozen.json','data_citations.csv'):
        shutil.copyfile(src/n,out/n)
        files.append(n)
    m0,X,L,eps=[Q(cfg['geometry'][k]) for k in ('m','X','L','epsilon')]
    unit=2*eps/(m0*X)**2
    assert L**2==X**2*(1+m0*m0) and unit==Q(2,9)
    dump('exposure.json',dict(public_only=True,physical_validation=False,physical_measurements=0,independent_specimens=0,
         independent_instruments=0,independent_laboratories=0,old_scans_rescored=0,unit=unit,
         evidence='Analytic grids and two-world counterexamples only. R143 to R147 theory exposed. No private inputs.',
         limits='Known registered coordinates and row masks. Labels are deterministic tests and do not count as independent samples.'))
    checkpoint('sealed')
    where.update(stage='missing_mirror')
    unpaired()
    checkpoint('unpaired')
    designs=[]
    pairs=[]
    nine=[]
    fits=[]
    trials=[]
    count=Counter()
    families=Counter()
    for idx,(group,name,a,b,u,T,tag,row,z) in enumerate(source()):
        where.clear()
        where.update(stage='case',index=idx,group=group,a=a,b=b,u=u,T=T)
        I,J=grid(a),grid(b)
        cap=None
        if row:
            cap=threshold(a,b,u,row,z)[0]
            if row=='axis':I=tuple(sorted(I+(z,)))
            else:J=tuple(sorted(J+(z,)))
        n=len(I)+2*len(J)
        regime='strict' if cap is None or T<cap else ('at' if T==cap else 'past')
        available=support({i:1 for i in I},{j:1 for j in J})
        assert len(available)==n
        bound=R(a,b,u,T)
        ca,cb=chosen(a,b,T)
        mu,nu=diff(a,ca),diff(b,cb)
        initial=score(mu,nu,u,T)
        assert compare(initial,bound)=='tie'
        assert support(mu,nu)<=available
        if T>0:
            assert initial['K0']==0 and initial['kernel_lo']==initial['kernel_hi']==abs(f(a)-f(b))
        certificate=lower_pair(I,J,a,b,u,T if regime!='past' else cap)
        pairs.append(dict(case=idx,**certificate))
        lower=certificate['witness_C']
        if regime=='strict':
            assert all(abs(y)<H for t,y in certificate['center'] if abs(t) not in (1,a))
            assert all(abs(v)<H for t,y,d,v in certificate['each_edge'] if abs(t) not in (1,b))
        upper=bound
        if regime=='past':
            improved=better(a,b,u,T,row,z,cap,idx,trials)
            if improved is None:count['no_constructive_upper']+=1
            else:
                upper=improved
                count['strict_improvements']+=1
            witness_nominal=lower_pair(grid(a),grid(b),a,b,u,T)
            sigma=sgn(a-b)
            g=-H+A(a)*(1-z*z)+sigma*T*(abs(z)**3-1+f(a)*(1-z*z))
            excess=abs(g)-H if row=='axis' else abs(g+bound*z*z+witness_nominal['intercept'])-H-u*abs(z)**3
            assert excess>0
        else:excess=Z
        bridge=name.startswith('bridge') and regime!='strict'
        if bridge:
            assert cap==1/(1-b)
            same=trip((-O,z,O))
            upper=score(same,same,u,T)['upper']
            assert lower==upper==A(b)+B(b,u)
            count['bridge_nine']+=1
        assert lower<=upper<=bound
        if regime=='strict':
            minimum,by_size,bases=optimal_masks(a,b,T,n)
            assert len(support(mu,nu))==minimum and all(set(g)<=available for g in bases)
            count['minimum_'+str(minimum)]+=1
        else:
            minimum=9 if bridge else None
            by_size=[]
            bases=[]
        comparison=nine_scores(idx,I,J,u,T,nine)
        lo,hi=comparison['best9_lo'],comparison['best9_hi']
        assert lo<=hi and hi>=lower
        if minimum==9:assert lo==hi==lower
        if minimum and minimum>9:
            assert hi>lower
            if lo<=lower:count['nine_interval_unresolved']+=1
        if group=='near_zero':
            h=max(a,b)
            assert lo==hi==A(a)+B(b,u)+T*h and bound==A(a)+B(b,u)+1/(1+h)
        for k in ('all_nine','short_row','unmatched_edges','finite_nine'):count[k]+=comparison[k]
        den=sorted(support(mu,nu))
        plans=[('sparse',mu,nu),('sparse_OLS',fit(tuple(mu)),fit(tuple(nu))),
               ('core_OLS',fit(grid(a)),fit(grid(b))),('all_OLS',fit(I),fit(J))]
        for tag_fit,M,N in plans:
            s=score(M,N,u,T)
            assert s['upper']>=lower and support(M,N)<=available
            label=compare(s,bound)
            if tag_fit in ('core_OLS','sparse'):assert label=='tie'
            if tag_fit=='sparse_OLS':
                if a!=b and min(a,b)>0 and T>0:assert label in ('above','unresolved')
                else:assert label=='tie'
            count[tag_fit+'_'+label]+=1
            fits.append(dict(case=idx,fit=tag_fit,budget=len(den) if tag_fit.startswith('sparse') else
                  len(grid(a))+2*len(grid(b)) if tag_fit=='core_OLS' else n,
                  central=listed(M),edge=listed(N),relative_to_core=label,**s))
        count['cases']+=1
        count['raw_per_sign']+=n
        count['regime_'+regime]+=1
        families[group]+=1
        designs.append(dict(case=idx,group=group,name=name,central=I,edge=J,a=a,b=b,u=u,T=T,label=tag,
               boundary=cap if cap is not None else 'infinite',regime=regime,core=bound,full_lower=lower,full_upper=upper,
               rejected_face_excess=excess,raw_total=n,core_sparse=den,minimum=minimum if minimum else 'not_claimed',
               strict_optimal_counts=by_size,strict_minimal_sets=bases,physical_interval=[unit*lower,unit*upper],**comparison))
        if idx%10==9:print('completed cases',idx+1,len(nine),flush=True)
    assert all(families[k]==cfg['label_counts'][k] for k in ('core','extra','near_zero'))
    assert len(designs)==cfg['label_counts']['main']==len(pairs)==68
    assert count['all_nine']==count['short_row']+count['unmatched_edges']+len(nine)
    where.clear()
    where.update(stage='write')
    for name,rows in [('designs',designs),('worlds',pairs),('nine',nine),('fits',fits),('directions',trials)]:
        put(name+'.csv',rows)
    checkpoint('complete')
    files.append('checkpoint.json')
    dump('results.json',dict(round=148,status='completed_pending_review',physical_measurements=0,
         program_sha256=sha(Path(__file__)),proof_files_sha256={k:sha(out/k) for k in files},
         counts=count,families=families,unpaired=1,fit_records=len(fits),dyadic_trials=len(trials),
         elapsed_seconds=time.monotonic()-start),False)
def timeout(*_):raise TimeoutError('preset wall time limit')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('supply a fresh output directory with assertions on')
    out=Path(sys.argv[-1])
    assert out.is_dir() and not (out/'failure.json').exists() and not (out/'results.json').exists()
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(cfg['time_limit_seconds'])
    try:run()
    except BaseException as exc:
        signal.alarm(0)
        dump('failure.json',dict(kind=type(exc).__name__,error=str(exc),stage=where,
             partial_hashes={p:sha(out/p) for p in files if (out/p).exists()}),False)
        raise
    finally:signal.alarm(0)
