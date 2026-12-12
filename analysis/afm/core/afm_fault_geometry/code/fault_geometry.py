"""Deterministic AFM R145. Usage: python fault_geometry.py NEW_OUTPUT_DIR.
Only reads local protocol files. No prior run contributes observations.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
from math import comb,gcd
from collections import Counter
import csv,json,sys,hashlib,shutil,time,signal
import sympy as S

BASE=Path(__file__).resolve().parent
cfg=json.loads((BASE/'design.json').read_bytes())
one=Q(1)
rows=(-1,0,1)
files=[]
stage={}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(**kw):
    stage.clear()
    stage.update(kw)
def dump(name,data,track=True):
    p=out/('.'+name+'.tmp')
    p.write_text(json.dumps(data,default=str,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    p.replace(out/name)
    if track:files.append(name)
def save(name,records):
    assert records
    p=out/('.'+name+'.tmp')
    with p.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(records[0]))
        w.writeheader()
        for rec in records:
            w.writerow({k:json.dumps(x,default=str,separators=(',',':')) if isinstance(x,(dict,list,tuple)) else x for k,x in rec.items()})
    p.replace(out/name)
    files.append(name)
def finish(label):
    dump('checkpoint.json',dict(phase=label,sha256={f:digest(out/f) for f in files}),False)
    print(label,len(files),flush=True)
def tern(x):return int(x>0)-int(x<0)
def coeff(x):
    l,m,h=x
    assert l<m<h
    return (one/((l-m)*(l-h)),one/((m-l)*(m-h)),one/((h-l)*(h-m)))
def value_at(w,x,deg):return sum(a*z**deg for a,z in zip(w,x,strict=True))
def tight(x,u):
    w=coeff(x)
    assert [value_at(w,x,p) for p in range(3)]==[0,0,1]
    return sum(abs(v)*(1+u*abs(z)**3) for z,v in zip(x,w))

def algebra():
    p,u=S.symbols('p u',real=True)
    z,v=S.symbols('z v')
    low=1/(2*(1-p))
    mid=1/(1-2*p)
    high=1/(2*(1-p)*(1-2*p))
    rad=(low+high)*(1+u*(1-p)**3)+mid*(1+u*p**3)
    assert S.cancel(rad-(2+u*((1-p)**3+p**3))/(1-2*p))==0
    assert S.limit(rad,p,0)==2+u
    assert S.limit((rad-2-u)/p,p,0)==4-u
    # Homogeneous impulse extensions and row affine remainders.
    pol={s:S.prod((z-j)/S.Integer(s-j) for j in rows if s!=j).expand() for s in rows}
    b={s:pol[s].coeff(z,2) for s in rows}
    assert b=={-1:S.Rational(1,2),0:-1,1:S.Rational(1,2)}
    cert=[]
    for s,j in product(rows,repeat=2):
        W=S.cancel(b[j]*z**2*pol[s].subs(z,v/z)).expand()
        A=pol[j]-b[j]*z*z
        assert S.diff(A,z,2)==0 and S.diff(W,v,2)==2*b[s]*b[j]
        for r in rows:
            on=W.subs(v,r*z)+A*int(s==r)
            assert S.expand(on-int(s==r)*pol[j])==0
        cert.append(dict(row=s,position=j,homogeneous=str(W),affine=str(A),gain=str(b[s]*b[j])))
    # Pair weights for even and odd numbers of gaps.
    j,n=S.symbols('j n',integer=True,positive=True)
    even=lambda i:(n-i)/(n*(n+1))
    odd=lambda i:(i+1)/(n*(n+1))
    assert S.cancel(even(j)+odd(j)-1/n)==0
    assert S.cancel(odd(j-1)+even(j)-1/(n+1))==0
    assert S.cancel(even(0)-1/(n+1))==S.cancel(odd(n-1)-1/(n+1))==0
    assert S.cancel(1/(2*n)+1/(2*n)-1/n)==0
    assert S.expand((2*n+1)**2-4*n*(n+1))==1
    dump('algebra.json',dict(impulses=cert,cluster_limit=str(2+u),first_order=str(4-u),
         gap_weight_even_count='even pair indices 1/n, others zero',odd_count_pair=[str(even(j)),str(odd(j))]))

def rank(matrix):
    # Integer row reduction, including nonzero pivots only.
    piv={}
    for src in matrix:
        a=list(src)
        for i in range(len(a)):
            if not a[i]:continue
            if i in piv:
                b=piv[i]
                t=a[i]
                a=[x*b[i]-t*y for x,y in zip(a,b)]
            else:
                g=gcd(*a)
                piv[i]=[x//g for x in a]
                break
    return len(piv)
def mono_zeros(sites):
    assert len(sites)<=2
    a,b=list(sites)+[Q(0)]*(2-len(sites))
    return a*b,-a-b
def raw_null(active,U,V):
    # Record g's quadratic, the three affine pairs, and h-values to interpolate.
    ab=[(Q(0),Q(0)) for _ in rows]
    h={}
    if len(U)<3:
        a,b=mono_zeros(sorted(U))
        ab[1]=(-a,-b)
        g=-1
    else:
        a,b=mono_zeros(sorted(V))
        g=0
        aleft=Q(0) if (-1,Q(0)) in active else 2*a
        ab[0],ab[2]=(aleft,b),(2*a-aleft,b)
        for s,z in active:
            if s*z:
                t,w=ab[s+1]
                val=-(z*z+t+w*z)/(s*z)
                assert h.setdefault(z,val)==val
    for s,z in active:
        a,b=ab[s+1]
        assert g*z*z+(s*z)**2+s*z*h.get(z,0)+a+b*z==0
    return [g,ab,[(k,h[k]) for k in sorted(h)]]
def ranks():
    pts=list(map(Q,cfg['rank_sites']))
    grid=list(product(rows,pts))
    assert len(grid)==12
    X=[]
    for s,x in grid:
        z=int(3*x)
        assert z==3*x
        X.append([z*z,s*z,s*z*z,s*z**3]+[v*int(s==j) for j in rows for v in (1,z)]+[(s*z)**2])
    dp=[]
    records=[]
    for mask in range(4096):
        ids=[i for i in range(12) if mask>>i&1]
        mat=[X[i] for i in ids]
        r0=rank([a[:-1] for a in mat])
        r1=rank(mat)
        A=[grid[i] for i in ids]
        sets=[{x for s,x in A if s==j} for j in rows]
        U,V=sets[1],sets[0]&sets[2]
        ok=len(U)>=3 and len(V)>=3
        assert r1-r0==int(ok)
        copies=lambda s,x:1+((5*(s+1)+pts.index(x))%2)
        def cost(c):return sum(sorted(c)[:-2])
        cp=min(cost([copies(0,x) for x in U]),cost([min(copies(-1,x),copies(1,x)) for x in V]))
        cc=max(0,min(len(U),len(V))-2)
        if ok:
            # A distance DP via deleting single row-sites or whole columns.
            ap=min(copies(*grid[i])+dp[mask^(1<<i)][0] for i in ids)
            ac=min(1+dp[mask&~(273<<(i%4))][1] for i in ids)
            ax=sorted(U)[:3]
            ed=sorted(V)[:3]
            lam=dict(zip(ax,coeff(ax)))
            mu=dict(zip(ed,coeff(ed)))
            w=[mu.get(z,0)/Q(2) if s else -lam.get(z,0) for s,z in A]
            assert [sum(v*a[j] for a,v in zip(mat,w)) for j in range(11)]==[0]*10+[9]
            witness=w
        else:
            ap=ac=0
            witness=raw_null(A,U,V)
        assert (ap,ac)==(cp,cc) and ok==(cp>0 and cc>0)
        dp.append((ap,ac))
        records.append(dict(mask=mask,rank_without=r0,rank_with=r1,point_cost=ap,column_cost=ac,
                            finite=int(ok),certificate=witness))
    save('rank.csv',records)
    return dict(patterns=len(records),finite=sum(r['finite'] for r in records))
def contacts():
    # Inward two-world pairs over all but one critical row-site.
    j0=(7-S.sqrt(33))/8
    profiles=[(0,S.Integer(4),S.Rational(1,6)),(0,S.Rational(5,3)+S.sqrt(33)/9,j0),(1,S.Integer(2),S.Integer(0))]
    mix=S.Rational(cfg['mixture'])
    eta=S.Rational(cfg['impulse'])
    J={-1:S.Rational(1,2),0:S.Integer(-1),1:S.Rational(1,2)}
    records=[]
    for case,(u,T,b) in enumerate(profiles):
        mark(phase='contact',case=case)
        U=S.simplify(2/(1-6*b*b+4*b**3))
        assert 2<=U<=T
        assert U==min(S.Rational(54,23),T)
        B=2+u
        a=S.simplify(3*U*(1-4*b+2*b*b)/2)
        common=[S.Rational(i) for i in ['-1','-1/2','-1/3','0','1/3','1/2','1']]
        if case==1:common.extend([-2*b,2*b])
        probes=[(s,x) for s in rows for x in sorted(common+([] if s else [S.Rational(-5,4),S.Rational(5,4)]))]
        raw=[]
        for s,x in probes:
            r=abs(x)
            y=min(r,2-r)
            f=S.simplify(a*y**2+U*y**3-2*U*max(0,y-b)**3)
            if case==1 and s and S.simplify(r-2*b)==0:assert S.simplify(f-2*y**2)==0
            # Here u is either 0 or 1 and the low coefficient itself suffices.
            f0=S.expand((1-mix)*f+mix*r**2)
            p=S.simplify(-f0+(B-u*r)*(s*x)**2+S.Rational(1,2)-s*s)
            assert abs(p)<=S.Rational(1,2)
            if x not in rows:assert abs(p)<S.Rational(1,2)
            raw.append(p)
        assert 0<(1-mix)*U<=T
        for s,j in product(rows,repeat=2):
            change=eta*S.sign(J[s]*J[j])
            gain=eta*abs(J[s]*J[j])
            inward=(B+gain/2)/(B+gain)
            assert 0<inward<1 and inward*(B+gain)>B
            new=[]
            for (r,x),v in zip(probes,raw):
                L=J[j]*S.prod(x-i for i in rows if i!=j)
                val=S.expand(inward*(v+int(r==s)*change*L))
                if (r,x)==(s,j):assert abs(val)>S.Rational(1,2)
                else:assert abs(val)<S.Rational(1,2)
                new.append(val)
            records.append(dict(profile=case,missing_s=s,missing_z=j,cubic=U,b=b,delta=change,scale=inward,
                        target=S.simplify(inward*(B+gain)),locations=probes,raw_before=raw,raw_after=new))
    save('contacts.csv',records)
    return dict(contact_pairs=len(records),probe_instances=sum(len(r['locations'])-1 for r in records))

def uniform(n):return tuple(-1+Q(2*i,n-1) for i in range(n))
def alternating(n):
    a,b=n//2,(n-1)//2
    gaps=[one/(b if j%2 else a) for j in range(n-1)]
    dual=[(one/b if i%2==0 else Q(0)) if a==b else Q(i//2+1 if i%2 else b-i//2,a*b) for i in range(n-2)]
    assert min(dual)>=0 and sum(dual)==1
    assert [u+v for u,v in zip([0]+dual,dual+[0])]==gaps
    assert sum(gaps)==2
    return tuple(-one+sum(gaps[:j]) for j in range(n)),dual
def shifted(k,width):
    return [(-1+p,p,1-p) for p in (width*j/(k+1) for j in range(1,k+2))]
def pairs(k):
    return [(k-2*d,d) for d in range(k//2+1)]

def damage(name,k,columns,unit):
    # Separate bit positions for raw copies, even at coincident locations.
    n=len(columns)
    origin=(1<<n)-1
    group_count=3*n if unit=='point' else len(set(columns))
    if unit=='point':
        masks=[(i//n,1<<(i%n)) for i in range(3*n)]
    else:
        masks=[(-1,sum(1<<i for i,z in enumerate(columns) if z==x)) for x in sorted(set(columns))]
    key=[sum(1<<i for i,z in enumerate(columns) if z==x) for x in rows]
    isrep=(len(set(columns))!=n)
    counts=Counter()
    examples={}
    N=min(k,group_count)
    for loss in combinations(range(group_count),N):
        rem=[origin]*3
        for g in loss:
            s,bit=masks[g]
            if s<0:rem=[a&~bit for a in rem]
            else: rem[s]&=~bit
        exact=all((active&m)!=0 for m in key for active in rem)
        if exact: state='B'
        elif isrep:state='unbounded'
        elif min(rem[1].bit_count(),(rem[0]&rem[2]).bit_count())<3:state='unbounded'
        else:state='finite_above'
        counts[state]+=1
        examples.setdefault(state,loss)
    assert sum(counts.values())==comb(group_count,N)
    if name=='short':assert counts['unbounded']>0
    elif name=='copies' and unit=='column' and k>0:assert counts['unbounded']==sum(counts.values())
    elif name=='copies':assert counts['B']==sum(counts.values())
    else:
        assert counts['unbounded']==0
        if k>0:assert counts['finite_above']>0
    return dict(plan=name,k=k,unit=unit,readings=3*n,columns=columns,groups=group_count,deletions=N,
                masks=sum(counts.values()),unbounded=counts['unbounded'],finite_above_B=counts['finite_above'],
                equal_B=counts['B'],first_examples=examples)

def diameter(x):
    # Best three-point denominator and affine residual weights.
    l,h=x[0],x[-1]
    mid=max(x[1:-1],key=lambda t:(t-l)*(h-t))
    return (mid-l)*(h-mid),mid
def common_grid(x):
    P,m=diameter(x)
    n=len(x)
    mu=sum(x)/n
    nu=sum(a*a for a in x)/n
    slope=(sum(a**3 for a in x)/n-mu*nu)/(nu-mu*mu)
    residual=[(v*v-nu)-slope*(v-mu) for v in x]
    rss=sum(y*y for y in residual)
    assert rss>0 and sum(residual)==value_at(residual,x,1)==0 and value_at(residual,x,2)==rss
    norm=sum(map(abs,residual))/rss
    # Linear upper and an independent quadratic zero-reading world.
    assert norm>=2/P==tight([x[0],m,x[-1]],0)
    assert all(abs((v-x[0])*(v-x[-1])/P+one/2)<=one/2 for v in x)
    return 2/P,norm

def twin(name,unit,k,e,d,x,deleted):
    # Explicit common data on the undeclared indices, including replacements.
    rem=tuple(z for i,z in enumerate(x) if i not in deleted)
    Pe=diameter(rem if unit=='column' else x)[0]
    Pc=diameter(rem)[0]
    cost=one/Pe+one/Pc
    left,right=rem[0],rem[-1]
    Y=[]
    pre=[]
    for s in rows:
        small=(unit=='column' or s==0)
        l,h=(left,right) if small else (x[0],x[-1])
        P=Pc if s==0 else Pe
        direction=2*s*s-1
        for i,z in enumerate(x):
            pure=cost*(s*z)**2-z*z/Pc
            a=direction*(l*h/P+one/2)
            b=-direction*(l+h)/P
            y=pure+a+b*z
            assert y==direction*((z-l)*(z-h)/P+one/2)
            pre.append(y)
            if small and i in deleted:
                idx=deleted.index(i)
                Y.append(None if idx<e else -y if idx<e+d else y)
            else:Y.append(Q(0))
    for side in (-1,1):
        lost=set()
        bad=set()
        for j,(v,y) in enumerate(zip(pre,Y)):
            g=j%len(x) if unit=='column' else j
            if y is None:lost.add(g)
            elif abs(y-side*v)>one/2:bad.add(g)
        assert len(lost)==e and len(bad)<=d and not lost&bad
    assert len(deleted)==k==e+2*d
    return dict(plan=name,unit=unit,k=k,e=e,d=d,columns=x,deleted=deleted,P_axis=Pc,P_edge=Pe,
                target=cost,pre=pre,observation=Y)

def grids():
    countrows=[]
    bounds=[]
    lower=[]
    stats=[]
    random=[]
    for k in cfg['effective_losses']:
        mark(phase='grids',k=k)
        n=k+3
        large=3*(k+1)
        alt,dual=alternating(n)
        plans={'short':uniform(n-1),'uniform_min':uniform(n),'alternate':alt,
               'copies':tuple([t for _ in range(k+1) for t in (-one,Q(0),one)]),
               'uniform_high':uniform(large),'cluster':tuple(sorted(z for b in shifted(k,Q(cfg['cluster_scales'][-1])) for z in b))}
        worst={}
        for name,x in plans.items():
            for unit in cfg['unit_types']:
                countrows.append(damage(name,k,x,unit))
            if name in ('short','copies'):continue
            best=0
            ls=0
            ties=0
            tested=0
            for count in range(k+1):
                for indices in combinations(range(len(x)),count):
                    retained=tuple(z for j,z in enumerate(x) if j not in indices)
                    optimal,ols=common_grid(retained)
                    if count==k and optimal>best:best,which=optimal,indices
                    ls=max(ls,ols)
                    ties+=int(ols==optimal)
                    tested+=1
                    bounds.append(dict(plan=name,k=k,deleted=indices,minimax=optimal,OLS=ols))
            assert tested==sum(comb(len(x),i) for i in range(k+1))
            assert max(item['minimax'] for item in bounds[-tested:])==best
            worst[name]=best
            if name=='alternate':
                assert best==2*(n//2)*((n-1)//2)
            if name.startswith('uniform'):
                dx=x[1]-x[0]
                Pk=dx**2*((len(x)-k-1)**2//4)
                assert best==2/Pk
                which=tuple(range(len(x)-k,len(x)))
            for e,d in pairs(k):
                lower.append(twin(name,'column',k,e,d,x,which))
                assert lower[-1]['target']==best
                if name=='uniform_high':
                    lower.append(twin(name,'point',k,e,d,x,which))
                    assert lower[-1]['target']==one/Pk+one/diameter(x)[0]
            stats.append(dict(k=k,plan=name,n=len(x),column_worst=best,OLS_flagged_worst=ls,OLS_ties=ties,
                          tested=tested,worst_loss=which,dual=dual if name=='alternate' else []))
        assert (worst['alternate']<worst['uniform_min'])==bool(k%2)
        assert k%2 or worst['alternate']==worst['uniform_min']
        # All endpoint-containing subsets from the stated finite pool.
        pool=uniform(2*n-1)
        values=[]
        for choice in combinations(pool[1:-1],n-2):
            xs=(-one,)+choice+(one,)
            values.append(max(tight(xs[j:j+3],0) for j in range(n-2)))
        assert len(values)==comb(2*n-3,n-2) and min(values)>=worst['alternate']
        random.append(dict(k=k,pool=len(pool),layouts=len(values),minimum=min(values),
                           mean=sum(values)/len(values),maximum=max(values),at_optimum=values.count(worst['alternate'])))
    save('damage.csv',countrows)
    save('column_bounds.csv',bounds)
    save('comparisons.csv',stats)
    save('adversaries.csv',lower)
    save('uniform_subgrids.csv',random)
    return dict(maximal_masks=sum(r['masks'] for r in countrows),named_plans=len(countrows),
                column_radii=len(bounds),mixed_pairs=len(lower),random_designs=sum(r['layouts'] for r in random))
def raw_block(x,u,C,side):
    weights=coeff(x)
    y=[]
    w=[]
    for s in rows:
        for z,l in zip(x,weights):
            v=s*z
            a=l*(one/2 if s else -1)
            # Same transverse sign on opposite edges. At zero the correction vanishes.
            zterm=C+side*tern(l)*u*abs(z)
            raw=zterm*v*v+side*tern(a)*one/2
            y.append(raw)
            w.append(a)
    val=sum(r*a for r,a in zip(y,w))
    assert val==C+side*tight(x,u)
    return w,y,val
def estimate(xs,u,C,side,offset):
    w,y,v=raw_block(xs,u,C,side)
    # One individual replacement can force a chosen block estimate.
    if offset:
        y[0]+=(C+offset-v)/w[0]
        v=sum(r*a for r,a in zip(y,w))
        assert v==C+offset
    return v
def median_ledger():
    records=[]
    comp=[]
    C=Q(cfg['block_target'])
    bad=Q(cfg['bad_estimate_offset'])
    for k,u in product(cfg['effective_losses'],[0,1]):
        mark(phase='median',k=k,u=u)
        grid=uniform(3*(k+1))
        P0=diameter(grid)[0]
        Pk=diameter(grid[:len(grid)-k])[0]
        B=2+u
        for width in [Q(0)]+list(map(Q,cfg['cluster_scales'])):
            blocks=shifted(k,width)
            assert all(-1<=r<=1 for block in blocks for r in block)
            if width: assert len(set(z for x in blocks for z in x))==3*(k+1)
            caps=[tight(x,u) for x in blocks]
            for j,radius in enumerate(caps):
                p=width*(j+1)/(k+1)
                assert radius==(2+u*((1-p)**3+p**3))/(1-2*p)
            bound=max(caps)
            assert B<=bound<bad
            assert (width==0)==(B==bound)
            point_bound=one/Pk+one/P0
            stripe_bound=2/Pk
            if k and width==Q(cfg['cluster_scales'][-1]):
                assert bound<stripe_bound
                if u==0:assert bound<point_bound
            comp.append(dict(k=k,u=u,width=width,readings=9*(k+1),blocks=blocks,block_radii=caps,upper=bound,
                        uniform_point_lower=point_bound,uniform_column_lower=stripe_bound,
                        valid_units='point' if not width and k else 'both'))
            labels=range(k+1)
            # All marked block subsets and disjoint bad blocks at the full budget.
            for e,d in pairs(k):
                for erase in combinations(labels,e):
                    remain=[j for j in labels if j not in erase]
                    assert len(remain)==2*d+1
                    for badset in combinations(remain,d):
                        for signs in product((-1,1),repeat=d):
                            shift={j:s*bad for j,s in zip(badset,signs)}
                            for side in (-1,1):
                                values=[estimate(blocks[j],u,C,side,shift.get(j,0)) for j in remain]
                                med=sorted(values)[d]
                                assert abs(med-C)<=bound
                                if width==0:assert med==C+side*B
                                records.append(dict(k=k,u=u,width=width,e=e,d=d,erased=erase,
                                                    replaced=badset,signs=signs,clean_sign=side,
                                                    values=values,median=med,cap=bound))
    save('blocks.csv',comp)
    save('injections.csv',records)
    return dict(block_plans=len(comp),median_trials=len(records))
def failures():
    data=[]
    for missing in rows:
        # A quadratic of unit target vanishing along the two other rows.
        a,b=[s for s in rows if s!=missing]
        for r,x in product((a,b),map(Q,cfg['rank_sites'])):
            assert (r*x)**2-(a+b)*r*x*x+a*b*x*x==0
        data.append(dict(lost=missing,zz=a*b,zv=-a-b,vv=1))
    dump('row_loss.json',data)
    return dict(row_loss_worlds=len(data))
def limit(*args):raise TimeoutError('R145 wall clock exceeded')
def run():
    start=time.monotonic()
    mark(phase='seal')
    manifest=json.loads((BASE/'frozen.json').read_bytes())
    for f,h in manifest.items():assert digest(BASE/f)==h
    for f in ('protocol.md','design.json','theory.md','data_citations.csv','frozen.json'):
        shutil.copyfile(BASE/f,out/f)
        files.append(f)
    dump('exposure.json',dict(public_only=True,origin='analytic and adversarial digital controls only',
        physical_validation=False,new_acquisitions=0,independent_specimens=0,independent_instruments=0,
        independent_laboratories=0,old_measurements_rescored=0,reused_models=['R143','R144'],
        assumptions='known alignment and scales, a single affine term per row, group partitions, no spacing floor',
        truth='specified latent functions and height boxes, no physical truth or fault frequencies inferred'))
    m,X,L,e=map(Q,[cfg['geometry'][k] for k in ('m','X','L','epsilon')])
    assert L*L==X*X*(1+m*m) and X==1 and e>0 and L==Q(5,4)
    assert tuple(cfg['directions'])==rows and len(cfg['controls_u_T'])==3
    finish('sealed')
    counts={}
    mark(phase='algebra')
    algebra()
    counts.update(failures())
    finish('algebra')
    mark(phase='ranks')
    counts.update(ranks())
    finish('ranks')
    counts.update(contacts())
    finish('contacts')
    counts.update(grids())
    finish('grids')
    counts.update(median_ledger())
    mark(phase='summary')
    costs=[dict(k=k,budgets=pairs(k),finite_min=3*(k+3),sharp_point_min=9*(k+1),
                sharp_column_min=9 if k==0 else None,column_infimum_min=9*(k+1)) for k in cfg['effective_losses']]
    dump('budgets.json',costs)
    finish('complete')
    files.append('checkpoint.json')
    dump('results.json',dict(round=145,status='completed_pending_review',physical_measurements=0,
         method='analytic proof obligations with exact finite tests',counts=counts,thresholds=costs,
         units='C is transverse half derivative divided by A/X^2',activation='R144 saturation with exactly three fixed affine rows',
         program_sha256=digest(Path(__file__)),proof_files_sha256={f:digest(out/f) for f in files},
         elapsed_seconds=time.monotonic()-start,sympy_version=S.__version__),False)
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('need assertions and fresh output directory')
    out=Path(sys.argv[-1])
    assert out.is_dir() and not (out/'results.json').exists() and not (out/'failure.json').exists()
    signal.signal(signal.SIGALRM,limit)
    signal.alarm(cfg['time_limit_seconds'])
    try:run()
    except BaseException as exc:
        signal.alarm(0)
        dump('failure.json',dict(error=type(exc).__name__,message=str(exc),location=stage,
            completed={f:digest(out/f) for f in files if (out/f).is_file()}),False)
        raise
    finally:signal.alarm(0)
