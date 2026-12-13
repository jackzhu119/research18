"""R146. Exact finite-column designs. No external observations or model fitting."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
from math import comb
import csv,hashlib,json,shutil,signal,sys,time

BASE=Path(__file__).resolve().parent
cfg=json.loads((BASE/'design.json').read_bytes())
one=F(1)
phase={}
outputs=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compact(x):return json.dumps(x,default=str,separators=(',',':'),allow_nan=False)
def mark(**fields):
    phase.clear()
    phase.update(fields)
def dump(name,obj,keep=True):
    tmp=OUT/('.'+name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n')
    tmp.replace(OUT/name)
    if keep:outputs.append(name)
def save(name,rows):
    assert rows
    tmp=OUT/('.'+name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:compact(v) if isinstance(v,(tuple,list,dict)) else v for k,v in row.items()})
    tmp.replace(OUT/name)
    outputs.append(name)
def checkpoint(label):
    dump('checkpoint.json',dict(phase=label,sha256={f:sha(OUT/f) for f in outputs}),False)
    print(label,len(outputs),flush=True)

def grid(p):
    if 'nodes' in p:return tuple(map(F,p['nodes']))
    N=p['intervals']
    return tuple(F(2*i-N,N) for i in range(N+1) if i not in p.get('remove',[]))
def ids(n):return tuple(range(n))
def bits(seq):return sum(1<<i for i in seq)
def subsets(mask,n):return tuple(i for i in range(n) if mask>>i&1)
def signed(X,t):
    x,y,z=(X[j] for j in t)
    assert x<y<z
    w=(one/((x-y)*(x-z)),one/((y-x)*(y-z)),one/((z-x)*(z-y)))
    assert sum(w)==sum(X[j]*v for j,v in zip(t,w))==0
    assert sum(X[j]**2*v for j,v in zip(t,w))==1
    return w
def score(X,t,u,box=one):
    return sum(abs(v)*(box+u*abs(X[j])**3) for j,v in zip(t,signed(X,t)))
def fit(X,t,C,u,box=one):
    pos=[X[j] for j in t]
    vals=[a*(box+u*abs(z)**3)-C*z*z for a,z in zip([1,-1,1],pos)]
    b=(vals[2]-vals[0])/(pos[2]-pos[0])
    a=vals[0]-b*pos[0]
    assert a+b*pos[1]==vals[1]
    return a,b

def demands(S,k):
    assert len(S)>=k+3
    for i in range(k+1):
        for j in range(k-i+1):
            yield i,j,k+1-i-j,S[i],S[len(S)-1-j]
def tail(S,k,lookup,save_rows=None):
    # Lookup can return either an exact radius or its monotone ordinal.
    worst=None
    for i,j,q,l,h in demands(S,k):
        ranked=sorted((lookup(l,m,h),m) for m in S[i+1:len(S)-1-j])
        value,y=ranked[q-1]
        if save_rows is not None:
            save_rows.append(dict(i=i,j=j,need=q,left=l,right=h,value=value,middle=y,
                removed=list(S[:i])+[v[1] for v in ranked[:q-1]]+list(S[len(S)-j:])))
        if worst is None or value>worst:
            worst=value
            indices=(i,j)
    return worst,indices

def intervals(L,H,k,allids,lookup,P):
    # The fixed ends can overlap when a small set is used.
    required=[]
    for i in range(k+1):
        for j in range(k+1-i):
            l,h=L[i],H[-1-j]
            good=tuple(m for m in allids if l<m<h and lookup(l,m,h)<=P)
            if good:assert len(good)==good[-1]-good[0]+1
            required.append((i,j,k+1-i-j,good))
    return required
def compress(n,k,lookup,P):
    full=ids(n)
    req=intervals(full[:k+1],full[-k-1:],k,full,lookup,P)
    V=set(full)
    for v in reversed(full):
        V.remove(v)
        if any(len(V.intersection(g))<need for i,j,need,g in req): V.add(v)
    tight=[(i,j) for i,j,q,g in req if len(V.intersection(g))==q]
    minima=[(i,j) for i,j in tight if all(a>i or b>j or (a,b)==(i,j) for a,b in tight)]
    assert minima==sorted(minima)
    covered=set()
    U={(i,j):set(g) for i,j,q,g in req}
    for ix,(i,j) in enumerate(minima):
        added=(U[i,j]&V)-covered
        if ix:
            a,b=minima[ix-1]
            assert a<i and b>j and len(added)<=b-j
            if i+b<=k:assert U[i,b]<=U[a,b]&U[i,j]
        covered.update(added)
    assert covered==V and len(V)==k+1
    fixed=set(full[:k+1]+full[-k-1:])
    keep=tuple(sorted(fixed|V))
    assert k+3<=len(keep)<=3*(k+1) and tail(keep,k,lookup)[0]==P
    return dict(centers=sorted(V),tight=tight,chain=minima,keep=keep)
def minimum(n,k,lookup,P):
    # This procedure never accesses the exhaustive subset risk ledger.
    sites=ids(n)
    solutions=[]
    tries=[0,0]
    for size in range(k+3,min(2*k+2,n+1)):
        for S in combinations(sites,size):
            tries[0]+=1
            if tail(S,k,lookup)[0]<=P:solutions.append(S)
    for ends in combinations(sites,2*k+2):
        tries[1]+=1
        L,H=ends[:k+1],ends[k+1:]
        pending=[]
        feasible=True
        for i,j,need,good in intervals(L,H,k,sites,lookup,P):
            need-=len(set(ends).intersection(good))
            if need<=0:continue
            choices=tuple(v for v in good if L[-1]<v<H[0])
            if len(choices)<need:
                feasible=False
                break
            pending.append((choices[-1],choices[0],need,i,j))
        if not feasible:continue
        picked=set()
        for r,l,need,i,j in sorted(pending):
            chosen=picked.intersection(range(l,r+1))
            deficit=max(0,need-len(chosen))
            free=[a for a in range(r,l-1,-1) if a not in picked]
            assert len(free)>=deficit
            picked.update(free[:deficit])
        S=tuple(sorted(ends+tuple(picked)))
        assert len(S)>=k+3 and tail(S,k,lookup)[0]==P
        solutions.append(S)
    assert solutions
    return min(solutions,key=lambda v:(len(v),v)),tries,len(solutions)

def witness(X,S,loss,name,u,k,kind,C,output):
    alive=tuple(v for v in S if v not in loss)
    assert len(S)-len(alive)==len(loss)==k
    best,t=min((score(X,(alive[0],m,alive[-1]),u),(alive[0],m,alive[-1])) for m in alive[1:-1])
    assert best==C
    a,b=fit(X,t,C,u)
    # Specify F by axial interpolation, an unknown common quadratic and
    # signed transverse bumps. At u=0 the interpolant may be quadratic.
    truth={}
    for idx in S:
        x=X[idx]
        y=C*x*x+a+b*x
        if idx not in loss:
            assert abs(y)<=1+u*abs(x)**3
            clipped=max(-one,min(one,y))
            delta=(clipped-y)/x**2 if x else F(0)
            g=-clipped/2
        else:
            g=F(0) if u else -y/2
            delta=F(0)
        assert abs(delta)<=u*abs(x)
        values=[g+(C+delta)*(s*x)**2+int(s!=0)*(a+b*x) for s in (-1,0,1)]
        if idx not in loss:assert max(map(abs,values))<=one/2
        truth[idx]=(g,delta,values)
    for d in range(k//2+1):
        e=k-2*d
        record=[]
        flagged=set(loss[:e])
        exposed=[set(),set()]
        for idx in S:
            g,delta,v=truth[idx]
            if idx in flagged:y=None
            elif idx in loss[e:e+d]:y=[-w for w in v]
            elif idx in loss[e+d:]:y=v
            else:y=[F(0)]*3
            if y is not None:
                for i,sign in enumerate([1,-1]):
                    if any(abs(y[j]-sign*v[j])>one/2 for j in range(3)):exposed[i].add(idx)
            record.append([idx,g,delta,v,y])
        assert len(flagged)==e and len(exposed[0])<=d and len(exposed[1])<=d
        output.append(dict(pool=name,u=u,k=k,role=kind,lost=loss,e=e,d=d,active=t,C=C,a=a,b=b,
                    flag=sorted(flagged),bad_plus=sorted(exposed[0]),bad_minus=sorted(exposed[1]),
                    raw_values=len(S)*3,world_sha256=hashlib.sha256(compact(record).encode()).hexdigest()))

def controls():
    tests=cfg['controls']
    X=grid(tests[0])
    u=F(tests[0]['u'])
    full=min((score(X,t,u),t) for t in combinations(ids(len(X)),3))
    ends=min((score(X,(0,j,len(X)-1),u),j) for j in range(1,len(X)-1))
    assert full[0]<ends[0]
    a,b=fit(X,full[1],full[0],u)
    assert all(abs(full[0]*x*x+a+b*x)<=1+u*abs(x)**3 for x in X)
    X=grid(tests[1])
    u=F(tests[1]['u'])
    assert tests[1]['axial_T']==0
    def option(box,variation):
        R,t=min((score(X,t,variation,box),t) for t in combinations(ids(len(X)),3))
        a,b=fit(X,t,R,variation,box)
        assert all(abs(R*x*x+a+b*x)<=box+variation*abs(x)**3 for x in X)
        return dict(value=R,triple=t,intercept=a,slope=b)
    edge=option(one/2,u)
    axis=option(one/2,0)
    shared=option(one,u)
    B=edge['value']+axis['value']
    assert B<shared['value']
    raw=[]
    for x in X:
        axial=-axis['value']*x*x
        center=axial-axis['intercept']-axis['slope']*x
        y=axial+B*x*x+edge['intercept']+edge['slope']*x
        d=(max(-one/2,min(one/2,y))-y)/(x*x) if x else F(0)
        assert abs(d)<=u*abs(x) and max(abs(center),abs(y+d*x*x))<=one/2
        raw.append([x,axial,d,center,y+d*x*x])
    dump('controls.json',dict(excess_variation=dict(best=full,extremes=ends),
          quadratic_axis=dict(edge=edge,axis=axis,joint=shared,separate=B,raw=raw)))
def ls(X,S,u):
    # Exact quadratic least-squares projection on matched survivor columns.
    n=len(S)
    y=[X[j] for j in S]
    mu=sum(y)/n
    square=sum(x*x for x in y)/n
    b=(sum(x**3 for x in y)/n-mu*square)/(square-mu*mu)
    residual=[x*x-square-b*(x-mu) for x in y]
    norm=sum(v*v for v in residual)
    assert norm>0 and sum(residual)==sum(v*x for v,x in zip(residual,y))==0
    assert sum(x*x*v for v,x in zip(residual,y))==norm
    return sum(abs(v)*(1+u*abs(x)**3) for v,x in zip(residual,y))/norm
def ls_all(X,S,u,k):
    best=F(0)
    record=None
    tested=0
    for depth in range(k+1):
        for loss in combinations(S,depth):
            value=ls(X,tuple(j for j in S if j not in loss),u)
            if value>best:best,record=value,loss
            tested+=1
    return best,record,tested
def regular(N,k,S,P):
    step=F(2,N)
    assert N>=k+2 and P==2/(step**2*((N-k)**2//4))
    if (N-k)%2:return []
    h=(N-k)//2
    forced=tuple(sorted(set(i+j*h for i in range(k+1) for j in range(3))))
    assert len(forced)==min(N+1,3*(k+1)) and tuple(S)==forced
    return forced
def even_indices(n,m):
    return tuple((2*i*(n-1)+(m-2))//(2*(m-1)) for i in range(m))

def study(info,u,outcomes,worlds,ledger,detail):
    X=grid(info)
    name=info['name']
    n=len(X)
    assert tuple(sorted(set(X)))==X and -1<=X[0]<X[-1]<=1 and n>=max(cfg['k'])+3
    full=ids(n)
    raw={t:score(X,t,u) for t in combinations(full,3)}
    val=sorted(set(raw.values()))
    order={p:i for i,p in enumerate(val)}
    tbl={t:order[x] for t,x in raw.items()}
    def lookup(l,y,r):return tbl[l,y,r]
    # Independent comparator within the run: enumerate all triples for each
    # clean mask, then adversarially delete one more selected column per level.
    design={m:subsets(m,n) for m in range(1<<n) if m.bit_count()>=3}
    risk={m:min(tbl[t] for t in combinations(S,3)) for m,S in design.items()}
    for k in cfg['k']:
        mark(phase='small',pool=name,u=str(u),k=k)
        if k:
            risk={m:max(risk[m^(1<<j)] for j in S) for m,S in design.items() if len(S)>=k+3}
        P,marginal=tail(full,k,lookup)
        assert risk[(1<<n)-1]==P
        compression=compress(n,k,lookup,P)
        chosen,tries,trials=minimum(n,k,lookup,P)
        size=len(chosen)
        assert size<=len(compression['keep'])
        groups=Counter()
        smaller=[]
        for mask,v in risk.items():
            S=design[mask]
            found,pair=tail(S,k,lookup)
            assert found==v and v>=P
            ledger.append((name,str(u),k,mask,str(val[v]),pair[0],pair[1]))
            if len(S)==size:groups[v]+=1
            if len(S)==size-1:smaller.append(v)
            if v==P:assert len(S)>=size
        assert groups[P]>0 and sum(groups.values())==comb(n,size)
        assert not smaller or min(smaller)>P
        assert risk[bits(chosen)]==P
        # A zero-based, nearest-rank evenly spaced subset. Exact ties round down.
        spaced=even_indices(n,size)
        assert len(set(spaced))==size and spaced[0]==0 and spaced[-1]==n-1
        avg=sum(val[v]*cnt for v,cnt in groups.items())/comb(n,size)
        assert avg>=val[P]
        comp=ls_all(X,chosen,u,k)
        assert comp[0]>=val[P]
        force=[]
        if not u and info.get('intervals') and not info.get('remove'):
            force=regular(info['intervals'],k,chosen,val[P])
        witnesses=[]
        for role,subset in [('full',full),('minimum',chosen)]:
            log=[]
            assert tail(subset,k,lookup,log)[0]==P
            for z in log:
                z['value']=val[z['value']]
                detail.append(dict(pool=name,u=u,k=k,role=role,**z))
            totals=0
            for lost in combinations(subset,k):
                rem=bits(subset)^bits(lost)
                actual=min(tbl[t] for t in combinations(design[rem],3))
                if actual==P:
                    witness(X,subset,lost,name,u,k,role,val[P],worlds)
                    totals+=1
            assert totals>=1
            witnesses.append(totals)
        outcomes.append(dict(pool=name,u=u,k=k,full_size=n,worst=val[P],min_size=size,chosen=chosen,
                smaller_best=val[min(smaller)] if smaller else 'infinite',same_budget=comb(n,size),
                tied=groups[P],random_mean=avg,random_worst=val[max(groups)],uniform_indices=spaced,
                uniform=val[risk[bits(spaced)]],OLS_flagged=comp[0],OLS_loss=comp[1],OLS_tested=comp[2],
                finite_masks=len(risk),unbounded_masks=2**n-len(risk),tight_chain=compression,
                tail_trials=tries,feasible_candidates=trials,forced=force,active_masks=witnesses))
def large(worlds,detail):
    spec=cfg['large_raster']
    X=grid(spec)
    N,k,u=spec['intervals'],spec['k'],F(spec['u'])
    assert u==0 and (N-k)%2==0 and N>=3*k+2
    h=(N-k)//2
    full=ids(N+1)
    chosen=tuple(sorted(i+j*h for j in range(3) for i in range(k+1)))
    lookup=lambda i,j,l:2/((X[j]-X[i])*(X[l]-X[j]))
    P=tail(full,k,lookup)[0]
    assert regular(N,k,chosen,P)==chosen
    allbad=[]
    for role,S in [('full',full),('minimum',chosen)]:
        log=[]
        assert tail(S,k,lookup,log)[0]==P
        for z in log:detail.append(dict(pool='large',u=u,k=k,role=role,**z))
        # Equality of the survivor-median product requires consecutive indices
        # when N-k is even. Check all endpoint splits on the full grid.
        if role=='full':
            bad=[S[:i]+S[len(S)-k+i:] for i in range(k+1)]
        else:
            bad=[]
            for loss in combinations(S,k):
                R=tuple(j for j in S if j not in loss)
                v=min(lookup(R[0],j,R[-1]) for j in R[1:-1])
                assert v<=P
                if v==P:bad.append(loss)
        assert bad
        for loss in bad:witness(X,S,loss,'large',u,k,role,P,worlds)
        allbad.append(len(bad))
    even=even_indices(N+1,len(chosen))
    comparison=tail(even,k,lookup)[0]
    ols=ls_all(X,chosen,u,k)
    assert min(comparison,ols[0])>=P
    dump('large.json',dict(N=N,k=k,u=u,radius=P,selected=chosen,listed_cases=allbad,
         equal_rank=even,equal_rank_loss=comparison,OLS_flagged=ols[0],OLS_loss=ols[1],OLS_tested=ols[2],
         same_budget_subsets_enumerated=False,certificate='forced unique triples on every endpoint split'))
def timeout(*args):raise TimeoutError('predeclared wall limit')
def run():
    start=time.monotonic()
    mark(phase='seal')
    for name,v in json.loads((BASE/'frozen.json').read_bytes()).items():
        assert sha(BASE/name)==v
    for name in ('design.json','protocol.md','theory.md','data_citations.csv','frozen.json'):
        shutil.copyfile(BASE/name,OUT/name)
        outputs.append(name)
    geom=cfg['geometry']
    m,L,X,e=(F(geom[k]) for k in ('m','L','X','epsilon'))
    assert L**2==(1+m*m)*X**2 and e>0 and cfg['k']==[0,1,2,3]
    dump('exposure.json',dict(public_only=True,physical_validation=False,physical_measurements=0,
          independent_specimens=0,independent_instruments=0,independent_laboratories=0,old_scans_rescored=0,
          data='finite rational coordinates, analytic surfaces and adversarial replacements only',
          prior='exposed R142 and R145 analytic models',radius_unit=2*e/(m*X)**2,
          boundary='exact coordinates, fixed row baselines, common columns, no quantitative axial cap'))
    checkpoint('sealed')
    mark(phase='controls')
    controls()
    checkpoint('controls')
    cases=[]
    worlds=[]
    detail=[]
    for spec in cfg['pools']:
        ledger=[]
        for u in map(F,cfg['u']):
            study(spec,u,cases,worlds,ledger,detail)
        name='masks_'+spec['name']+'.csv'
        tmp=OUT/('.'+name+'.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['pool','u','k','mask','worst','left_drop','right_drop'])
            writer.writerows(ledger)
        tmp.replace(OUT/name)
        outputs.append(name)
        checkpoint(spec['name'])
    mark(phase='large')
    large(worlds,detail)
    checkpoint('large')
    mark(phase='summary')
    assert len(cases)==72
    save('designs.csv',cases)
    save('endpoints.csv',detail)
    save('pairs.csv',worlds)
    checkpoint('complete')
    outputs.append('checkpoint.json')
    summary=dict(primary=len(cases),finite=sum(r['finite_masks'] for r in cases),
                 unbounded=sum(r['unbounded_masks'] for r in cases),order_records=len(detail),raw_pairs=len(worlds),
                 primary_OLS=sum(r['OLS_tested'] for r in cases),primary_equal_cost_designs=sum(r['same_budget'] for r in cases),
                 primary_uniform_ties=sum(r['uniform']==r['worst'] for r in cases),
                 primary_OLS_ties=sum(r['OLS_flagged']==r['worst'] for r in cases),
                 primary_strict_compression=sum(r['min_size']<r['full_size'] for r in cases))
    dump('results.json',dict(round=146,status='completed_pending_review',physical_measurements=0,
         program_sha256=sha(Path(__file__)),proof_files_sha256={f:sha(OUT/f) for f in outputs},counts=summary,
         elapsed_seconds=time.monotonic()-start,large_controls=1,scope_controls=2),False)
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('assertions and output directory required')
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/'results.json').exists() and not (OUT/'failure.json').exists()
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(cfg['time_limit_seconds'])
    try:run()
    except BaseException as exc:
        signal.alarm(0)
        dump('failure.json',dict(kind=type(exc).__name__,reason=str(exc),phase=phase,
             partial_hashes={f:sha(OUT/f) for f in outputs if (OUT/f).is_file()}),False)
        raise
    finally:signal.alarm(0)
