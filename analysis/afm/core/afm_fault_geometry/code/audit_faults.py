"""Independent R145 verifier. Usage: python audit_faults.py RUN [PRIOR_RUN].
Works from receipts and recorded raw coordinates only. Does not import the study program.
Use with assertions on and Python 3.12 plus SymPy.
"""
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from math import lcm,comb
from statistics import median
import csv,sys,hashlib,json
import sympy as sp
if not __debug__:raise RuntimeError('assertions required')
D=Path(__file__).resolve().parent
R=Path(sys.argv[1])
O=Path(sys.argv[2]) if len(sys.argv)==3 else None
def H(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def J(name,path=R):return json.loads((path/(name+'.json')).read_bytes())
def table(name):
    with (R/(name+'.csv')).open(newline='') as f:
        yield from csv.DictReader(f)
def vec(s):return tuple(map(F,json.loads(s) if isinstance(s,str) else s))
def nums(r,keys):return tuple(F(r[k]) for k in keys.split())
def dot(v,w):return sum(a*b for a,b in zip(v,w,strict=True))
def exact(s):return sp.sympify(s)
def check_receipts():
    assert H(R/'results.json')=='1829d2a2a2a7d21ba992f30390027354c1d9440d222b4dc27586e7e2a96403cc'
    assert H(D/'frozen.json')=='9ec78ab092e57a918134ab35698b2012638363e42c3cfb93bccae62aad4f79f7'
    for k,v in J('frozen',D).items():assert H(D/k)==v
    r=J('results')
    assert r['program_sha256']==H(D/'fault_geometry.py') and r['round']==145
    assert r['status']=='completed_pending_review' and r['physical_measurements']==0 and 0<r['elapsed_seconds']<120
    assert J('checkpoint')['phase']=='complete' and len(r['proof_files_sha256'])==19
    assert {**J('checkpoint')['sha256'],'checkpoint.json':H(R/'checkpoint.json')}==r['proof_files_sha256']
    for k,v in r['proof_files_sha256'].items():
        assert H(R/k)==v
        if (D/k).exists():assert H(D/k)==v
    if (R/'status.json').exists():
        s,j=J('status'),J('job')
        assert s['round']==j['round']=='round-145' and s['program']==j['program'] and not j['args']
        assert Path(s['program']).name=='fault_geometry.py' and s['pid']==15263 and s['identity']=='8141965'
        assert s['result_sha256']==H(R/'results.json') and s['return_code']==0 and s['state']=='completed'
        assert s['started_at_utc']==j['launch_mark_utc']=='2026-12-12T21:54:23+00:00'
        assert (R/'run.log').read_text().splitlines()==['sealed 6','algebra 8','ranks 9','contacts 10','grids 15','complete 18']
    assert not (R/'failure.json').exists()
    exp=J('exposure')
    assert exp['public_only'] and not any(exp[k] for k in ('new_acquisitions','physical_validation','independent_specimens','independent_instruments','independent_laboratories','old_measurements_rescored'))
    if O:
        assert H(O/'results.json')==J('design')['previous_result_sha256']
        assert H(O/'verification.json')==J('design')['previous_verification_sha256']
        assert J('verification',O)['verification_status']=='completed'
        for k in ('theory.md','design.json','algebra.json'):assert H(O/k)==J('results',O)['proof_files_sha256'][k]
    return r
result=check_receipts()
cfg=J('design')
counts=Counter()
facts={}
one=F(1)
lines=(-1,0,1)
targetgrid=set(lines)
def ixrank():
    # At each distinct nonzero abscissa use a different free column for v*h.
    xs=vec(cfg['rank_sites'])
    cell=list(product(lines,xs))
    mult=[1+(i//4+i%4)%2 for i in range(12)]
    A=[]
    for s,x in cell:
        a=[int(s==t)*c for t in lines for c in (one,x)]
        a+=[x*x]+[int(x==v)*s*x for v in xs if v]+[(s*x)**2]
        A.append(a)
    mat=sp.Matrix([[int(9*y) for y in row] for row in A])
    survivors=[]
    costs=[]
    for mask,r in enumerate(table('rank')):
        ids=[i for i in range(12) if mask&(1<<i)]
        sub=mat[ids,:]
        base=sub[:,:-1].to_DM().rank()
        aug=sub.to_DM().rank()
        ok=aug>base
        assert nums(r,'mask rank_without rank_with finite')==(mask,base,aug,int(ok))
        sets=[{cell[i][1] for i in ids if cell[i][0]==s} for s in lines]
        assert ok==(len(sets[1])>=3 and len(sets[0]&sets[2])>=3)
        cert=json.loads(r['certificate'])
        if ok:
            w=vec(cert)
            assert len(w)==len(ids) and [dot(w,(A[i][j] for i in ids)) for j in range(11)]==[0]*10+[1]
            counts['finite']+=1
        else:
            g,ab,values=cert
            h={F(z):F(y) for z,y in values}
            assert len(h)==len(values) and 0 not in h
            for i in ids:
                s,z=cell[i]
                a,b=vec(ab[s+1])
                assert (s*z)**2+F(g)*z*z+s*z*h.get(z,0)+a+b*z==0
        survivors.append(ok)
        costs.append(nums(r,'point_cost column_cost'))
    assert len(survivors)==4096
    # Every subset of occupied sites is considered, including the empty complement.
    visited=0
    for m,expected in enumerate(costs):
        n=m
        cp=cc=100
        while True:
            visited+=1
            if not survivors[n]:
                erased=m^n
                cp=min(cp,sum(mult[i] for i in range(12) if erased&(1<<i)))
                cc=min(cc,((erased|(erased>>4)|(erased>>8))&15).bit_count())
            if not n:break
            n=(n-1)&m
        assert (cp,cc)==expected
    assert visited==3**12
    facts['occupied_subsets']=visited
    counts['patterns']=len(survivors)
    for i,r in zip(lines,J('row_loss'),strict=True):
        assert r['lost']==i and r['vv']==1
        assert all(r['zz']+s*r['zv']+s*s==0 for s in lines if s!=i)
        counts['row_loss_worlds']+=1
ixrank()

@lru_cache(None)
def et(s):return sp.sympify(s)
def contact():
    z,v=sp.symbols('z v')
    def row(s,x):
        return [x*x,s*x*x,(s*x)**2]+[c*int(t==s) for t in lines for c in (1,x)]
    nodes=list(product(lines,repeat=2))
    A=sp.Matrix([row(s,x) for s,x in nodes])
    W=A.inv()
    assert A*W==sp.eye(9)
    for i,entry in enumerate(J('algebra')['impulses']):
        s,j=nodes[i]
        w=W[:,i]
        assert (s,j)==(entry['row'],entry['position']) and w[2]==F(entry['gain'])!=0
        assert sp.expand(et(entry['homogeneous'])-dot(w[:3],(z*z,z*v,v*v)))==0
        assert sp.expand(et(entry['affine'])-dot(row(s,z)[3:],w[3:]))==0
    root=(7-sp.sqrt(33))/8
    t=0
    seen=set()
    for r in table('contacts'):
        ci,s,j=map(int,nums(r,'profile missing_s missing_z'))
        assert (ci,s,j) not in seen
        seen.add((ci,s,j))
        B=2+int(ci==2)
        U,b,delta,scale,c=[et(r[k]) for k in ('cubic','b','delta','scale','target')]
        assert b==[sp.Rational(1,6),root,0][ci]
        assert sp.expand(U*(1-6*b*b+4*b**3)-2)==0
        cap=et(cfg['controls_u_T'][ci][1])
        assert 0<scale<1 and 0<U<=cap and scale*U*(1-et(cfg['mixture']))<=cap
        jcol=W[:,nodes.index((s,j))]
        assert abs(delta)==et(cfg['impulse'])
        assert c==scale*(B+jcol[2]*delta)>B and c-B==abs(delta*jcol[2])/2
        xs=[et(i) for i in [-1,'-1/2','-1/3',0,'1/3','1/2',1]]
        if ci==1:xs+=[-2*b,2*b]
        pos=[(l,x) for l in lines for x in sorted(xs+([] if l else [et('-5/4'),et('5/4')]))]
        assert pos==[(l,et(x)) for l,x in json.loads(r['locations'])]
        for (l,x),old,new in zip(pos,map(et,json.loads(r['raw_before'])),map(et,json.loads(r['raw_after'])),strict=True):
            q=abs(x)
            a=1-abs(q-1)
            # Reconstruct the spline from terminal value, slope and curvature.
            initial=sp.expand(1-U+2*U*(1-b)**3)
            quadratic=initial-3*U+6*U*b
            f=sp.expand(1+quadratic*(1-a)**2+U*(1-a)**3+2*U*min(0,a-b)**3)
            if ci==1 and l and a==2*b:
                assert sp.expand(f-2*a*a)==0
                t+=1
            mix=(15*f+x*x)/16
            expected=(B-int(ci==2)*q)*(l*x)**2-mix+sp.Rational(1,2)-l*l
            assert sp.expand(expected-old)==0 and abs(old)<=sp.Rational(1,2)
            if x not in lines:assert abs(old)<sp.Rational(1,2)
            assert sp.expand((old+delta*dot(row(l,x),jcol))*scale-new)==0
            if (l,x)==(s,j):assert abs(new)>sp.Rational(1,2)
            else:
                for a0 in [new,-new]:
                    assert abs(a0)<sp.Rational(1,2)
                counts['probe_instances']+=1
        counts['contact_pairs']+=1
    assert seen==set(product(range(3),lines,lines)) and t==36
    facts['tangent_instances']=t
contact()
def uniform(n):
    return tuple(F(2*i+1-n,n-1) for i in range(n))
def bunch(k,width):
    return [(-one+i*width/(k+1),i*width/(k+1),one-i*width/(k+1)) for i in range(1,k+2)]
def plan(k,name):
    n=k+3
    if name=='short':return uniform(n-1)
    if name=='copies':return (F(-1),F(0),one)*(k+1)
    if name=='alternate':
        return tuple(-1+F((i+1)//2,n//2)+F(i//2,(n-1)//2) for i in range(n))
    if name=='cluster':return tuple(sorted(z for block in bunch(k,one/256) for z in block))
    if name=='uniform_high':return uniform(3*(k+1))
    assert name=='uniform_min'
    return uniform(n)
def masks():
    seen=set()
    totals=Counter()
    for r in table('damage'):
        k=int(r['k'])
        name=r['plan']
        col=r['unit']=='column'
        X=plan(k,name)
        assert X==vec(r['columns']) and (k,name,col) not in seen
        seen.add((k,name,col))
        sites=sorted(set(X))
        key={sites.index(z) for z in lines if z in sites}
        ids=[sites.index(z) for z in X]
        u=len(sites)
        multiplicity=len(X)//u
        assert all(ids.count(j)==multiplicity for j in range(u))
        n=u if col else 3*len(X)
        d=min(n,k)
        assert nums(r,'groups readings deletions masks')==(n,3*len(X),d,comb(n,d))
        count=Counter()
        first={}
        allpos=set(range(u))
        raw=[(i,idx) for i in range(3) for idx in ids]
        for failure in combinations(range(n),d):
            if col:
                axis=shared=allpos.difference(failure)
            else:
                lost=[set(),set(),set()]
                if multiplicity==1:
                    for j in failure:
                        line,pos=raw[j]
                        lost[line].add(pos)
                else:
                    for (line,pos),num in Counter(raw[j] for j in failure).items():
                        if num==multiplicity:lost[line].add(pos)
                axis=allpos-lost[1]
                shared=allpos-lost[0]-lost[2]
            label=('unbounded' if min(len(shared),len(axis))<3 else
                   'B' if len(key)==3 and key<=shared and key<=axis else 'finite_above')
            count[label]+=1
            if label not in first:first[label]=list(failure)
        assert first==json.loads(r['first_examples'])
        assert nums(r,'unbounded finite_above_B equal_B')==(count['unbounded'],count['finite_above'],count['B'])
        assert bool(count['unbounded'])==(name=='short' or (name=='copies' and col and k>0))
        if k>0:assert (count['B']==comb(n,d))==(name=='copies' and not col)
        totals.update(count)
        counts['named_plans']+=1
        counts['maximal_masks']+=sum(count.values())
    assert len(seen)==60
    facts['mask_counts']=dict(totals)
masks()

def denom(x):
    # Compare EVERY triple, with no preferred endpoints or midpoint.
    scaled=lcm(*(z.denominator for z in x))
    ints=[int(y*scaled) for y in x]
    return F(max((b-a)*(c-b) for a,b,c in combinations(ints,3)),scaled**2)
@lru_cache(None)
def regression(x):
    # Last column of the inverse Hankel normal matrix, by cofactors.
    h=lcm(*(q.denominator for q in x))
    z=[int(y*h) for y in x]
    a,b,c,d,f=(sum(t**p for t in z) for p in range(5))
    v=(b*d-c*c,b*c-a*d,a*c-b*b)
    det=dot(v,[c,d,f])
    assert det>0
    W=[(v[0]+v[1]*t+v[2]*t*t)*h*h for t in z]
    assert sum(W)==dot(W,z)==0 and dot(W,[t*t for t in z])==det*h*h
    # Matched grid: the edge and axial coefficients cancel at every position.
    assert dot([1,-2,1],[1,1,1])==dot([1,-2,1],lines)==0
    return F(sum(map(abs,W)),det)
def gaps():
    alg=J('algebra')
    n,j=sp.symbols('n j')
    even,odd=[et(t) for t in alg['odd_count_pair']]
    assert sp.cancel(even+odd-1/n)==0 and sp.cancel(even+odd.subs(j,j-1)-1/(n+1))==0
    assert sp.cancel(odd.subs(j,n-1)-even.subs(j,0))==0
    assert sp.cancel(even.subs(j,0)-1/(n+1))==0
    for k in range(5):
        grid=plan(k,'alternate')
        a,b=(len(grid)//2,(len(grid)-1)//2)
        D=[y-x for x,y in zip(grid,grid[1:])]
        assert set(x*y for x,y in zip(D,D[1:]))=={one/(a*b)}
        assert (2*a*b<one/2*(k+2)**2)==(k%2==1)
    # For odd k the AM-GM certificate implies a difference of exactly 1/2.
    assert sp.expand((2*n+1)**2/2-2*n*(n+1))==sp.Rational(1,2)
gaps()
def allgrids():
    log=defaultdict(dict)
    for r in table('column_bounds'):
        k=int(r['k'])
        name=r['plan']
        x=plan(k,name)
        bad=tuple(json.loads(r['deleted']))
        s=tuple(z for i,z in enumerate(x) if i not in bad)
        val=2/denom(s)
        ls=regression(s)
        assert ls>=val and nums(r,'minimax OLS')==(val,ls)
        assert bad not in log[k,name]
        log[k,name][bad]=(val,ls)
        counts['column_radii']+=1
    known={}
    strict=0
    for r in table('comparisons'):
        k=int(r['k'])
        name=r['plan']
        x=plan(k,name)
        vals=log[k,name]
        assert set(vals)=={s for v in range(k+1) for s in combinations(range(len(x)),v)}
        W=max(a for a,b in vals.values())
        L=max(b for a,b in vals.values())
        equal=sum(a==b for a,b in vals.values())
        strict+=len(vals)-equal
        assert nums(r,'n column_worst OLS_flagged_worst OLS_ties tested')==(len(x),W,L,equal,len(vals))
        loss=tuple(json.loads(r['worst_loss']))
        assert vals[loss][0]==W and len(loss)==k
        if name=='alternate':
            dual=vec(r['dual'])
            gaps=[b-a for a,b in zip(x,x[1:])]
            assert min(dual)>=0 and sum(dual)==1
            assert list(map(sum,zip((0,)+dual,dual+(0,))))==gaps
            assert W==2*((k+2)**2//4)
        else:assert not vec(r['dual'])
        if name.startswith('uniform'):
            assert W==F((len(x)-1)**2,2*((len(x)-1-k)**2//4))
        assert (k,name) not in known
        known[k,name]=W
    assert len(known)==20 and set(known)==set(log)
    facts['OLS_strictly_larger']=strict
    facts['OLS_equal']=counts['column_radii']-strict
    for k,r in enumerate(table('uniform_subgrids')):
        n=k+3
        pool=uniform(2*n-1)
        risks=[]
        for interior in combinations(pool[1:-1],n-2):
            X=(-one,)+interior+(one,)
            risks.append(max(2/((y-x)*(z-y)) for x,y,z in combinations(X,3)))
        best=known[k,'alternate']
        assert best<=min(risks)
        assert known[k,'uniform_min']-best==F(k%2,2)
        assert nums(r,'k pool layouts minimum mean maximum at_optimum')==(k,len(pool),len(risks),min(risks),sum(risks)/len(risks),max(risks),risks.count(best))
        counts['random_designs']+=len(risks)
    assert k==4
    return known
known=allgrids()
budgets={k:[(e,d) for e,d in product(range(k,-1,-1),range(k+1)) if e+2*d==k] for k in range(5)}
def twins():
    seen=set()
    for r in table('adversaries'):
        name,unit=r['plan'],r['unit']
        k,e,d=map(int,nums(r,'k e d'))
        X=plan(k,name)
        assert X==vec(r['columns']) and (e,d) in budgets[k]
        deleted=tuple(json.loads(r['deleted']))
        assert len(set(deleted))==len(deleted)==k
        A=tuple(y for j,y in enumerate(X) if j not in deleted)
        E=X if unit=='point' else A
        p,q=denom(A),denom(E)
        C=one/p+one/q
        assert nums(r,'P_axis P_edge target')==(p,q,C)
        if unit=='column': assert C==known[k,name]
        else:assert unit=='point' and name=='uniform_high'
        pre=vec(r['pre'])
        obs=json.loads(r['observation'])
        assert 3*len(X)==len(pre)==len(obs)
        for l,s in enumerate(lines):
            # Recover the nuisance on the full raw row, verify zero second differences.
            y=[pre[l*len(X)+i]-(C*s*s-one/p)*z*z for i,z in enumerate(X)]
            assert all((y[i]-y[0])*(X[-1]-X[0])==(x-X[0])*(y[-1]-y[0]) for i,x in enumerate(X))
        for side in (-1,1):
            flagged=set()
            altered=set()
            for j,(y,z) in enumerate(zip(obs,pre)):
                index=j if unit=='point' else j%len(X)
                ix=j%len(X)
                if ix in deleted and (unit=='column' or j//len(X)==1):
                    pos=deleted.index(ix)
                    if pos<e:assert y is None
                    else:assert F(y)==(-z if pos<e+d else z)
                else:assert F(y)==0
                if y is None:flagged.add(index)
                elif abs(F(y)-side*z)>one/2:altered.add(index)
            assert len(flagged)==e and len(altered)<=d and flagged.isdisjoint(altered)
        assert (k,e,d,name,unit) not in seen
        seen.add((k,e,d,name,unit))
    assert len(seen)==45
    counts['mixed_pairs']=len(seen)
twins()
@lru_cache(None)
def block(X):
    # Solve the raw 9 by 9 system for the target row of the inverse.
    pts=list(product(lines,X))
    A=sp.Matrix([[x*x,s*x*x,(s*x)**2]+[q*int(a==s) for a in lines for q in (1,x)] for s,x in pts])
    return tuple(F(y) for y in A.inv()[2,:])
def sgn(x):return int(x>0)-int(x<0)
def radius(X,u):
    return sum(abs(a)*(one/2+u*abs(x)**3*s*s) for a,(s,x) in zip(block(X),product(lines,X)))
def check_blocks():
    h,u=sp.symbols('h u')
    denominators=[2*(1-h),1-2*h,2*(1-h)*(1-2*h)]
    rad=sum((1+u*z**3)/d for z,d in zip([1-h,h,1-h],denominators))
    assert sp.cancel(rad-(u+2)-(h*(4-u)+3*u*h*h)/(1-2*h))==0
    alg=J('algebra')
    assert sp.limit(rad,h,0)==et(alg['cluster_limit'])==2+u
    assert sp.diff(rad,h).subs(h,0)==et(alg['first_order'])==4-u
    caps={}
    unresolved=[]
    for r in table('blocks'):
        k=int(r['k'])
        u,width=nums(r,'u width')
        group=bunch(k,width)
        assert [vec(block0) for block0 in json.loads(r['blocks'])]==group
        if width:assert len({y for b in group for y in b})==3*(k+1)
        radii=tuple(radius(x,u) for x in group)
        assert vec(r['block_radii'])==radii
        B=max(radii)
        uniform=plan(k,'uniform_high')
        ub=known[k,'uniform_high']
        lb=ub/2+one/denom(uniform)
        assert nums(r,'readings upper uniform_point_lower uniform_column_lower')==(9*(k+1),B,lb,ub)
        assert r['valid_units']==('point' if k and not width else 'both')
        assert (width==0)==(B==2+u)
        if width==one/256 and k:
            assert B<ub
            if not u:assert B<lb
            elif B>=lb:unresolved.append(k)
        assert (k,u,width) not in caps
        caps[k,u,width]=B
    assert set(caps)==set(product(range(5),(0,1),(0,one/16,one/64,one/256)))
    facts['u1_finest_point_uniform_lower_does_not_rank']=unresolved
    counts['block_plans']=len(caps)
    trials=set()
    for r in table('injections'):
        k,u,e,d,side=map(int,nums(r,'k u e d clean_sign'))
        width=F(r['width'])
        marked,hidden,signs=[tuple(json.loads(r[t])) for t in ('erased','replaced','signs')]
        index=(k,u,width,e,d,marked,hidden,signs,side)
        assert index not in trials
        trials.add(index)
        X=bunch(k,width)
        measured=[]
        for j,x in enumerate(X):
            if j in marked:continue
            weights=block(x)
            y=[]
            for c,(s,z) in zip(weights,product(lines,x)):
                bias=side*sgn(c)*u*abs(z)**3*s*s
                y.append(3*s*s*z*z+bias+side*sgn(c)*one/2)
            baseline=dot(weights,y)
            assert baseline==3+side*radius(x,u)
            if j in hidden:
                move=(3+1000*signs[hidden.index(j)]-baseline)/weights[0]
                y[0]+=move
                assert abs(move)>1
            measured.append(dot(weights,y))
        assert vec(r['values'])==tuple(measured)
        mid=median(measured)
        assert nums(r,'median cap')==(mid,caps[k,u,width]) and abs(mid-3)<=caps[k,u,width]
        if not width:assert mid==3+side*(2+u)
    for k,u,width in caps:
        for e,d in budgets[k]:
            for mark in combinations(range(k+1),e):
                for hide in combinations(sorted(set(range(k+1))-set(mark)),d):
                    for signs in product((-1,1),repeat=d):
                        for side in (1,-1):
                            trials.remove((k,u,width,e,d,mark,hide,signs,side))
                            counts['median_trials']+=1
    assert not trials
check_blocks()
assert J('budgets')==result['thresholds']
for k,row in zip(range(5),J('budgets'),strict=True):
    assert k==row['k'] and list(map(tuple,row['budgets']))==budgets[k]
    assert row['finite_min']==3*(k+3) and row['sharp_point_min']==row['column_infimum_min']==9*(k+1)
    assert row['sharp_column_min']==(9 if not k else None)
assert result['counts']==dict(counts)
print(json.dumps(dict(round=145,verification_status='completed',independent_verifier_sha256=H(Path(__file__)),
            result_sha256=H(R/'results.json'),proof_files_sha256=result['proof_files_sha256'],
            prior_receipts_checked=O is not None,counts=dict(counts),details=facts,uniform_and_alternate=[
            [k,known[k,'uniform_min'],known[k,'alternate']] for k in range(5)],
            evidence='analytic and digital only, no independent physical validation',
            methods=['free nuisance rank and exhaustive submasks','raw critical impulse and quadratic field',
                     'full triple search and normal-equation minors','matched worlds and block fingerprints']),
            default=str,indent=2))
