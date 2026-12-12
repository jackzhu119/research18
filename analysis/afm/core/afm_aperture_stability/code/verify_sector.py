"""Independent R141 replay from the labelled raw sites. No imports from the generator.
Use Python 3.12, SymPy 1.14, mpmath 1.3. Pass the run directory as argv[1].
The optional --record writes verification.json only after all tests pass.
"""
import csv
from collections import Counter
from fractions import Fraction as F
import hashlib
from itertools import product, combinations, combinations_with_replacement
from math import comb, factorial, prod
from pathlib import Path
from random import Random
import json,sys
import sympy as S
import mpmath as M

code=Path(__file__).resolve().parent
run=Path(sys.argv[1])
j=json.loads
Q=S.Rational
def read(n):
    return j((run/n).read_text())
def rows(n):
    with (run/(n+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def h(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def vec(s):
    return [Q(x) for x in j(s)]
def norm(w):
    return sum(abs(x) for x in w)
def flat(xs):
    return [Q(v) for line in xs for v in line]
def expect_zero(xs):
    assert all(S.expand(z)==0 for z in xs)
def basis(x,y,d):
    return [x**(d-k)*y**k for k in range(d+1)]
def raw(axes,T,d,one=1):
    mat=[]
    for i,((x,y),ts) in enumerate(zip(axes,T,strict=True)):
        for t in ts:
            v=basis(x*t,y*t,d)
            # nuisance columns arranged first by power then by trace
            v.extend(t**k*one if i==l else 0 for k in range(d) for l in range(len(axes)))
            mat.append(v)
    return mat

assert __debug__
report={}
cfg=read('design.json')
a=read('results.json')
seal=h(run/'frozen.json')
assert seal==h(code/'frozen.json')=='17a9d863fdda212f63cafc359aac646a0a906100343f7a6c936b40db7dd81e05'
for f,v in read('frozen.json').items():
    assert h(code/f)==v and (not (run/f).exists() or h(run/f)==v)
assert a['program_sha256']==h(code/'sector_stability.py')
assert a['status']=='checks_complete_pending_independent_review' and 0<a['elapsed_seconds']<=120
if (run/'status.json').exists():
    s=read('status.json')
    assert s['state']=='completed' and s['return_code']==0 and s['result_sha256']==h(run/'results.json')
    assert s['pid']==12732 and s['identity']=='4536226' and s['started_at_utc']=='2026-12-12T11:53:25+00:00'
    assert read('job.json')['program']==s['program'] and read('job.json')['args']==[]
else:
    assert h(run/'results.json')=='dd513bfea0e7e097a00b5a9681c25042b334e683a42d76aaa3b812f22286fbd2'
assert read('checkpoint.json')['phase']=='complete'
hashes=read('checkpoint.json')['evidence']|{'checkpoint.json':h(run/'checkpoint.json')}
assert hashes==a['proof_files_sha256'] and len(hashes)==16
for file,digest in hashes.items():
    assert digest==h(run/file)
assert not any(read('exposure.json')[k] for k in ['raw_physical_readings','independent_specimens','independent_instruments','independent_labs','history_rescored','independent_physical_verification'])
assert a['physical_measurements']==0

def certs():
    T=S.chebyshevt
    z=S.symbols('z')
    nobs=0
    combos=set(product(range(1,5),map(Q,cfg['sin_half_angle']),[1,2]))
    for row in rows('optimal_certificates'):
        d,L,b=int(row['d']),int(row['L']),Q(row['sin_alpha'])
        combos.remove((d,b,L))
        knots=[S.cos(k*S.pi/d) for k in range(d+1)]
        assert [v*v for v in knots]==vec(row['squared_extrema'])
        axes=[(S.sqrt(1-(b*v)**2),b*v) for v in knots]
        times=[v*L for v in knots]
        V=S.Matrix(raw(axes,[times]*(d+1),d))
        l=S.eye(V.cols)[:,d]
        w=S.Matrix([p*q for p in vec(row['angular_weights']) for q in vec(row['row_weights'])])
        expect_zero(V.T*w-l)
        # Rebuild the homogeneous world without using the array's assumed signs.
        X,Y=S.symbols('X Y')
        poly=S.Poly(T(d,z/b),z)
        P=S.Poly(S.expand(sum(c*Y**k[0]*(X*X+Y*Y)**((d-k[0])//2) for k,c in poly.terms())),X,Y)
        eta=Q(2**(d-1),L**d)
        coeff=[eta*P.coeff_monomial(X**(d-i)*Y**i) for i in range(d+1)]
        u=S.Matrix([S.expand(P.as_expr().subs({X:x,Y:y})) for x,y in axes])
        q=S.Poly(T(d,z/L),z)
        params=coeff+[q.nth(k)*e for k in range(d) for e in u]
        unperturbed=S.Matrix(vec(row['world_plus_raw']))
        expect_zero(V*S.Matrix(params)-unperturbed)
        assert all(abs(x)==1 for x in unperturbed)
        assert unperturbed==-S.Matrix(vec(row['plus_error']))
        assert row['minus_world']=='negate both arrays'
        assert coeff[-1]==w.dot(unperturbed)==norm(w)==Q(row['transverse_radius'])
        assert eta==Q(row['direct']) and coeff[-1]/eta==Q(row['angular_multiplier'])
        assert int(row['readings'])==len(w)==(d+1)**2
        nobs+=len(w)
    assert not combos and a['optimal_arrays']==24
    report.update(optimal_arrays=24,paired_world_raw_readings_per_sign=nobs)

def phase():
    left=set(map(Q,cfg['d2_special_sine_squared']))
    for row in rows('phase_d2'):
        b=Q(row['sin_alpha_sq'])
        left.remove(b)
        assert Q(row['longitudinal_r2'])==1
        if not b:
            invisible=S.Matrix([[1,0,0]]).nullspace()
            assert all(any(v.dot(g) for v in invisible) for g in [[0,0,1],[1,0,1],[0,1,0]])
            assert all(row[k]=='unbounded' for k in ('transverse_r2','trace_r2','mixed_r2'))
            assert j(row['effective_rows_y_trace_xy'])==[None]*3
            continue
        B=sorted({Q(0),b,min(b,Q(1,2))})
        mat=[]
        for p in B:
            for sig in (-1,1):
                u=(1-p,sig*S.sqrt(p*(1-p)),p)
                if u not in mat:
                    mat.append(u)
        # Solve each independent subdesign. Check a matching hidden polynomial on these axes.
        fields=['transverse_r2','trace_r2','mixed_r2']
        for i,t in enumerate(([0,0,1],[1,0,1],[0,1,0])):
            fits=[]
            for k in range(1,4):
                for subset in combinations(mat,k):
                    A=S.Matrix(subset)
                    if A.rank()!=k:
                        continue
                    u=(A*A.T).inv()*A*S.Matrix(t)
                    if A.T*u==S.Matrix(t):
                        fits.append((k,norm(u)**2))
            best=min(v for k,v in fits)
            assert min(k for k,v in fits)==j(row['effective_rows_y_trace_xy'])[i]
            m=min(b,Q(1,2))
            hidden=[[-1,0,2/b-1],[-1,0,2/b-1] if b<Q(1,2) else [1,0,1],[0,1/S.sqrt(m*(1-m)),0]][i]
            assert max(map(abs,S.Matrix(mat)*S.Matrix(hidden)))==1
            assert S.Matrix(t).dot(hidden)**2==best==Q(row[fields[i]])
    assert not left and a['d2_phases']==5
    report['phase_tests']=5

def cluster():
    expect=set()
    for d in range(1,5):
        for family,dd,label in product(cfg['cluster_nodes'],map(Q,cfg['delta']),range(d+2)):
            expect.add((d,family,dd,label))
    last=[]
    for row in rows('cluster'):
        d=int(row['d'])
        dd=Q(row['delta'])
        mode=row['chart']
        l=vec(row['target'])
        assert len(l)==d+1 and (set(l)=={1} or set(l)=={0,1} and sum(l)==1)
        k=max(i for i,w in enumerate(l) if w)
        assert k==int(row['order'])
        expect.remove((d,mode,dd,d+1 if all(l) else k))
        knots=[Q(2*i,d)-1 for i in range(d+1)]
        xi=knots if mode.startswith('symmetric') else [Q(i,d+1)**2 for i in range(1,d+2)]
        assert xi==vec(row['xi'])
        axes=[(2/(1+z**2)-1,2*z/(1+z*z)) for z in [x*dd for x in xi]]
        V=S.Matrix(raw(axes,[knots]*(d+1),d))
        g=S.Matrix(l+[0]*(V.cols-d-1))
        # The whole dual on raw readings is uniquely fixed.
        w=V.T.inv(method='DM')*g
        assert list(w)==[v*u for v in vec(row['direction_weights']) for u in vec(row['row_weights'])]
        eta=Q(d**d,factorial(d))
        R=norm(w)
        assert eta==Q(row['eta']) and R==Q(row['radius'])
        p=V.inv(method='DM')*w.applyfunc(S.sign)
        assert p.dot(g)==R and p[:d+1,:]==S.Matrix(vec(row['primal']))
        z=S.Symbol('z')
        limit=0
        for j0,site in enumerate(xi):
            f=prod((z-2*other)/(2*site-2*other) for other in xi if other!=site)
            limit+=abs(S.expand(f).coeff(z,k))
        assert limit==Q(row['limit'])>0
        assert R*dd**k/eta==Q(row['normalized'])
        gap=abs(R*dd**k/(eta*limit)-1)
        assert gap==Q(row['relative_error'])
        if dd==Q(1,4096):
            assert gap<=Q(1,100) and row['last_pass']=='True'
            last.append(gap)
        else:
            assert row['last_pass']==''
    assert not expect and len(last)==36
    c=a['coalescence']
    assert (c['rows'],c['last_scale_checks'],c['last_scale_failures'])==(108,36,0)
    assert max(last)==Q(c['largest_last_relative_error'])
    report.update(cluster_cells=108,angular_limits=len(last),largest_last_relative_error=float(max(last)))
def budgets():
    cases=set(product(range(1,5),range(5)))
    visited=0
    for row in rows('erasure_budgets'):
        d,r=map(int,[row['d'],row['r']])
        cases.remove((d,r))
        s=r+1
        upper=(d+1)*(d+s)
        possible=[]
        count=0
        for n in range(d+1,upper//(d+1)+1):
            for cost in combinations_with_replacement(range(1,s+1),n):
                N=n*d+sum(cost)
                if N>upper:
                    continue
                count+=1
                # Independent deletion dynamic program, taking or dropping a complete direction.
                remain=[n+1]*(r+1)
                remain[0]=0
                for v in cost:
                    remain=[min(remain[t]+1,remain[t-v] if t>=v else n+1) for t in range(r+1)]
                if min(remain)>d:
                    possible.append((N,cost))
        assert count==int(row['profiles_checked'])
        visited+=count
        optimum=min(N for N,c in possible)
        assert optimum==int(row['finite_budget'])
        assert sorted(c for N,c in possible if N==optimum)==sorted(map(tuple,j(row['minimizing_direction_costs'])))
        assert int(row['sharp_budget'])==s*(d+1)**2
        m=0
        while m*m<4*s:
            m+=1
        assert optimum==d*d+s+d*m
    assert not cases and a['erasure_budget_cells']==20
    report.update(budget_pairs=20,direction_cost_profiles=visited)

def axes5():
    rational=[(Q(4,5),-Q(3,5)),(Q(35,37),-Q(12,37)),(1,0),(Q(35,37),Q(12,37)),(Q(4,5),Q(3,5))]
    assert all(x*x+y*y==1 and Q(y)/(1+x)==Q(t) for (x,y),t in zip(rational,cfg['dictionary_half_tangents'],strict=True))
    return rational

def dictionary():
    sites=[Q(t) for t in cfg['dictionary_sites']]
    U=axes5()
    nset=Counter()
    # Group by labelled number of observations in each of the five rows.
    for counts in product(range(6),repeat=5):
        if sum(counts)==9:
            nset[sum(k>=3 for k in counts)]+=prod(comb(5,t) for t in counts)
    assert sum(nset.values())==comb(25,9) and nset[3]==10000
    rows3=list(combinations(range(5),3))
    A={}
    B={}
    for ids in rows3:
        # Solve the normalizations on the ambient monomials by exact matrices.
        A[ids]=S.Matrix([basis(*U[i],2) for i in ids]).inv(method='DM')[2,:]
        B[ids]=S.Matrix([[1,sites[i],sites[i]**2] for i in ids]).inv(method='DM')[2,:]
    pool=set(product(rows3,repeat=4))
    answer=[]
    for z in rows('dictionary'):
        I=tuple(j(z['direction_indices']))
        J=tuple(map(tuple,j(z['site_indices'])))
        pool.remove((I,)+J)
        w=[F(g)*F(v) for g,J0 in zip(A[I],J) for v in B[J0]]
        R=norm(w)
        V=sum(x*x for x in w)
        assert R==F(z['radius']) and V==F(z['variance_factor'])
        answer.append((R,V,I,J))
    assert not pool
    best=min(answer)
    var=min(answer,key=lambda x:x[1])
    assert best==var
    b=a['dictionary']
    assert b['estimable']==nset[3] and b['total']==sum(nset.values()) and b['unbounded']==b['total']-nset[3]
    assert F(b['radius'])==best[0] and F(b['variance_factor'])==best[1]
    for i,key in [(0,'number_box_optima'),(1,'number_c_optima')]:
        assert sum(rec[i]==best[i] for rec in answer)==b[key]==1
    assert all(F(x)==best[0] for x in b['box_at_c_optima'])
    assert all(F(x)==best[1] for x in b['variance_at_box'])
    report.update(dictionary_by_effective_row_count=dict(nset),common_best_indices=best[2:],dictionary_estimable=len(answer))

def check_witness(U,t,z):
    R=z['radius']
    V=S.Matrix(raw(U,t,2))
    l=S.eye(V.cols)[:,2]
    c=S.Matrix([Q(x) for x in z['primal']]+flat(zip(*z['nuisance'])))
    v=V*c
    assert list(v)==flat(z['observed_before_error'])
    assert [len(r) for r in z['observed_before_error']]==list(map(len,t))
    if R=='unbounded':
        assert v.is_zero_matrix and c.dot(l)==1 and z['ols_box']==R and not z['box_weights'] and not z['ols_weights']
        return None
    rad=Q(R)
    assert max(map(abs,v))<=1 and c.dot(l)==rad
    for key in ['box_weights','ols_weights']:
        assert [len(r) for r in z[key]]==list(map(len,t))
        w=S.Matrix(flat(z[key]))
        assert V.T*w==l
        if key=='box_weights':
            assert w.dot(v)==norm(w)==rad
        else:
            # Among all unbiased estimators the raw OLS vector is uniquely in col(V).
            # This also works when unused nuisance columns make the gram matrix singular.
            K=V.to_DM()
            assert K.rank()==V.row_join(w).to_DM().rank()
            assert norm(w)==Q(z['ols_box'])>=rad
    return rad,Q(z['ols_box'])

def losses():
    U=axes5()
    X=list(map(Q,cfg['dictionary_sites']))
    best,ols=check_witness(U,[X]*5,read('dense.json'))
    assert best==Q(a['losses']['dense_box'])==Q(82,9) and ols==Q(a['losses']['dense_ols'])
    pool={}
    for z in rows('known_erasures'):
        name=z['name']
        key=tuple(j(z['loss_counts']))
        assert (name,key) not in pool
        pool[name,key]=z
    n=0
    total=0
    raw_count=0
    expanded=0
    for cell in cfg['erasure_d2']:
        name,c,r=cell['name'],cell['copies'],cell['r']
        u=[U[i] for i in cell['direction_indices']]
        x=list(map(Q,cell['sites']))
        sites=len(x)*len(u)
        nr=sites*c
        index=range(sites)
        count=tie=unbounded=plateau=classes=0
        worst=worst_ols=0
        for q in range(r+1):
            for ids in combinations_with_replacement(index,q):
                k=tuple(ids.count(i) for i in index)
                if max(k)>c:
                    continue
                z=pool.pop((name,k))
                data={field:j(z[field]) for field in ['primal','nuisance','observed_before_error','box_weights','ols_weights']}
                m=prod(comb(c,a0) for a0 in k)
                assert m==int(z['raw_masks'])
                count+=m
                classes+=1
                t=[[v for j0,v in enumerate(x) for _ in range(c-k[len(x)*i+j0])] for i in range(len(u))]
                assert sum(map(len,t))==nr-q
                raw_count+=nr-q
                expanded+=(nr-q)*m
                result=check_witness(u,t,z|data)
                if result is None:
                    unbounded+=m
                else:
                    radius,o=result
                    assert radius>=best
                    if radius==o:tie+=m
                    if radius==best:plateau+=m
                    worst=max(worst,radius)
                    worst_ols=max(worst_ols,o)
        assert count==sum(comb(nr,i) for i in range(r+1))
        n+=classes
        total+=count
        assert a['losses']['arrays'][name]==dict(readings=nr,at_most_losses=r,masks=count,classes=classes,unbounded=unbounded,
            sharp=plateau,finite_ols_ties=tie,worst_box='unbounded' if unbounded else str(worst),worst_ols='unbounded' if unbounded else str(worst_ols))
        if name.startswith('optimum'):
            assert count==plateau
        if name.startswith('finite'):
            assert not unbounded and worst>best
        if name=='saturated_loss':
            assert unbounded==nr and count==nr+1
    assert not pool and total==8546 and n==950
    report.update(loss_classes=n,loss_masks=total,raw_rows_checked=raw_count,expanded_rows=expanded,dense_ols_over_optimum=str(ols/best))

def mismatch():
    X,Y=S.symbols('X Y')
    b=read('mismatch.json')
    P=Y**2*sum(Q(c)*(X**2+Y**2)**i for i,c in enumerate(b['radial_polynomial_coefficients']))
    assert S.diff(P,Y,2).subs({X:0,Y:0})/2==b['free_transverse_taylor_coefficient']==1
    positions=[(x*Q(s),y*Q(s)) for x,y in axes5() for s in cfg['dictionary_sites']]
    for (x,y),v in zip(positions,b['all_raw_positions_and_net'],strict=True):
        assert [x,y,0]==list(map(Q,v)) and P.subs({X:x,Y:y})==0
    for d in b['additional_baseline_orders']:
        for u in axes5():
            direction=S.Matrix([basis(*u,d)])
            assert direction.rank()==1
            t=S.symbols('t')
            assert S.expand((u[1]*t)**d-t**d*direction[0,d])==0
    assert a['analytic_mismatch_sites']==25
    report.update(unrestricted_polynomial_degree=S.total_degree(P),mismatch_positions=len(positions))
def reflection_solve(A,b):
    """Real Householder QR with a nonzero reflection sign at zero diagonal."""
    n=A.rows
    work=[[A[i,j] for j in range(n)]+[b[i]] for i in range(n)]
    for k in range(n):
        u=[work[i][k] for i in range(k,n)]
        size=M.sqrt(M.fdot(u,u))
        assert size>0
        u[0]+=size if u[0]>=0 else -size
        beta=2/M.fdot(u,u)
        for col in range(k,n+1):
            v=beta*M.fsum(uk*work[i][col] for i,uk in enumerate(u,k))
            for i,uk in enumerate(u,k):
                work[i][col]-=v*uk
    ans=[M.mpf(0)]*n
    for k in reversed(range(n)):
        ans[k]=(work[k][-1]-M.fdot(work[k][k+1:n],ans[k+1:]))/work[k][k]
    return M.matrix(ans)


def high_precision():
    M.mp.dps=110
    rng=Random(cfg['prng_seed'])
    layouts={}
    def draw(d):
        ints=[rng.getrandbits(53) for _ in range(d-1)]
        return [M.mpf(1)]+[M.mpf(2*x+1-2**53)/2**53 for x in sorted(ints,reverse=True)]+[M.mpf(-1)]
    for d in range(1,5):
        groups=[(draw(d),draw(d)) for i in range(8)]
        for aq,L in product(cfg['sin_half_angle'],[1,2]):
            p=F(aq)
            a0=M.mpf(p.numerator)/p.denominator
            alpha=M.atan2(a0,M.sqrt(1-a0**2))
            u=[M.mpf(d-2*i)/d for i in range(d+1)]
            e=[M.sinpi(z/2) for z in u]
            for nu,angles in [('equal_angle',[alpha*z for z in u]),('sine_extrema',[M.asin(z*a0) for z in e])]:
                for nv,k in [('extrema',e),('equidistant',u)]:
                    layouts[d,aq,L,nu+'_'+nv]=(angles,[x*L for x in k])
            for i,(theta,t) in enumerate(groups):
                layouts[d,aq,L,'random_'+str(i)]=([alpha*x for x in theta],[L*x for x in t])
    largest=M.mpf(0)
    rho=M.mpf(0)
    recorded=M.mpf(0)
    for z in rows('same_budget'):
        d,L=int(z['d']),int(z['L'])
        alpha,t=layouts.pop((d,z['sin_alpha'],L,z['layout']))
        U=[(M.cos(x),M.sin(x)) for x in alpha]
        assert all(abs(M.mpf(y)-x)<M.mpf('1e-64') for x,y in zip(alpha+t,j(z['angles_rad'])+j(z['sites']),strict=True))
        V=M.matrix(raw(U,[t]*(d+1),d))
        assert V.rows==V.cols==int(z['reading_count'])==(d+1)**2
        g=M.eye(V.cols)[:,d]
        # Householder factorization with permuted nuisance columns, no angular interpolation.
        w=reflection_solve(V.T,g)
        rad=norm(w)
        truth=M.cosh(d*M.acosh(1/M.sin(alpha[0])))*2**(d-1)/L**d
        assert rad>=truth*(1-M.mpf('1e-70'))
        if z['layout']=='sine_extrema_extrema':
            assert abs(rad/truth-1)<M.mpf('1e-70')
        for k,q in [('box',rad),('raw_ols',rad),('normalized',rad/truth),('variance_factor',M.fdot(w,w))]:
            largest=max(largest,abs(M.mpf(z[k])-q)/max(1,abs(q)))
        rho=max(rho,M.norm(V.T*w-g, M.inf))
        recorded=max(recorded,M.mpf(z['weight_discrepancy']))
        assert z['diagnostic_pass']=='True'
    c=a['same_budget']
    assert c['rows']==288 and c['failures']==0 and not layouts
    assert recorded==M.mpf(c['max_relative_discrepancy'])
    assert max(largest,rho,recorded)<M.mpf(cfg['max_ols_relative_discrepancy'])
    report.update(raw_qr_layouts=288,qr_decimal_digits=M.mp.dps,max_raw_replay_difference=M.nstr(largest,14),max_raw_dual_residual=M.nstr(rho,14))


if __name__=='__main__':
    for fn in [certs,phase,cluster,budgets,dictionary,losses,mismatch,high_precision]:
        fn()
        print(fn.__name__,'ok',flush=True)
    obj=dict(verification_status='completed',result_sha256=h(run/'results.json'),
             program_sha256=a['program_sha256'],frozen_sha256=seal,proof_files_sha256=hashes,
             independent_verifier_sha256=h(Path(__file__)),**report,physical_validation=0)
    out=json.dumps(obj,default=str,indent=2)+'\n'
    print(out)
    if '--record' in sys.argv:
        with (run/'verification.json').open('x') as f:
            f.write(out)
