"""R141. Finite calibrated line scans, raw box noise, angle loss and known erasures."""
import csv
import hashlib
import itertools as it
import json
import math
import random
import shutil
import signal
import sys
import time
import traceback
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "design.json").read_text())
COMB = it.combinations
PROD = math.prod
ONE = Q(1)
ZERO = Q(0)
PROOFS = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=str, separators=(",", ":"))


def emit(name, value, proof=True):
    temp = OUT / ("." + name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n")
    temp.replace(OUT / name)
    if proof:
        PROOFS.append(name)


def table(name, rows):
    assert rows
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: encode(v) if isinstance(v, (list, tuple, dict)) else v for k,v in r.items()})
    PROOFS.append(name)


def checkpoint(phase):
    emit("checkpoint.json", {"phase": phase, "evidence": {f: sha(OUT / f) for f in PROOFS}}, False)
    print("stage", phase, "artifacts", len(PROOFS), flush=True)


def dot(a, b):
    return sum((i*j for i,j in zip(a,b,strict=True)), ZERO)


def l1(x):
    return sum(map(abs,x),ZERO)


def powers(x, y, d):
    return [x**(d-j) * y**j for j in range(d+1)]


def tr(m):
    return [list(row) for row in zip(*m,strict=True)]


def solve(M, rhs):
    n = len(M)
    assert n == len(rhs) and all(len(row) == n for row in M)
    a = [list(map(Q, row)) + [Q(y)] for row,y in zip(M,rhs)]
    for k in range(n):
        p = next(i for i in range(k,n) if a[i][k])
        a[k], a[p] = a[p], a[k]
        b = a[k][k]
        a[k] = [z / b for z in a[k]]
        for i in range(n):
            if i != k and a[i][k]:
                c = a[i][k]
                a[i] = [z-c*g for z,g in zip(a[i],a[k])]
    return [row[-1] for row in a]


def unit(v):
    return (1-v*v)/(1+v*v), 2*v/(1+v*v)


def lag(xs, i, z=None):
    den = PROD((xs[i]-x for k,x in enumerate(xs) if k!=i),start=ONE)
    num = ONE if z is None else PROD((z-x for k,x in enumerate(xs) if k!=i),start=ONE)
    return num/den


def cheb(n,x):
    a,b = ONE,x
    for _ in range(n):
        a,b = b,2*x*b-a
    return a


def check_interpolation():
    x = [Q(-1),Q(0),Q(1)]
    assert [lag(x,i) for i in range(3)] == [Q(1,2),Q(-1),Q(1,2)]
    assert solve([[0,1],[2,3]],[1,5]) == [1,1]
    assert unit(Q(1,3)) == (Q(4,5),Q(3,5))
    assert cheb(3,Q(2)) == 26


# Exact certificates use reflection pairs. All squared extrema through d=4 are rational.
COS2 = {1:[ONE], 2:[ONE,ZERO], 3:[ONE,Q(1,4)], 4:[ONE,Q(1,2),ZERO]}


def rootq(x):
    v = Q(math.isqrt(x.numerator),math.isqrt(x.denominator))
    assert v*v == x
    return v


def optimal_cert(d,a,L):
    half = COS2[d]
    cos2 = half + list(reversed(half[:(d+1)//2]))
    assert len(cos2) == d+1
    scales = [Q((-1)**j * 2**(d-1), d*L**d*(2 if j in (0,d) else 1)) for j in range(d+1)]
    eta = Q(2**(d-1),L**d)
    assert l1(scales)==eta
    # Verify signed abscissa moments, with any square root cancelling in opposite pairs.
    for k in range(d+1):
        if (k-d)%2:
            assert all(scales[d-i]*(-1)**k == -w for i,w in enumerate(scales))
            if not d%2:
                assert k>0 and cos2[d//2]==0
            continue
        val = sum(w*L**k*s**(k//2)*(rootq(s)*(1 if 2*i<d else -1) if k%2 else 1)
                  for i,(w,s) in enumerate(zip(scales,cos2)))
        assert val==int(k==d)
    v2 = [a*a*x for x in half]
    angular = [ZERO]*(d+1)
    for i,x in enumerate(v2):
        w = lag(v2,i,ONE) / (rootq(x) if d%2 else ONE)
        if 2*i==d:
            angular[i] = w
        else:
            angular[i],angular[d-i] = w/2,(-1)**d*w/2
    assert all((-1)**i*w>0 for i,w in enumerate(angular))
    for k in range(d+1):
        if (k-d)%2:
            assert all(angular[d-i]*(-1)**k == -w for i,w in enumerate(angular))
            if not d%2:
                assert k>0 and v2[-1]==0
            continue
        val=ZERO
        for i,(w,c2) in enumerate(zip(angular,cos2)):
            z2=c2*a*a
            val+=w*(1-z2)**((d-k)//2)*z2**(k//2)*(rootq(z2)*(1 if 2*i<d else -1) if k%2 else 1)
        assert val==int(k==d)
    # Check T_d and every original raw row in the two indistinguishable worlds.
    for i,s in enumerate(cos2):
        if d%2:
            val=cheb(d,(1 if 2*i<d else -1)*rootq(s))
        else:
            val=cheb(d//2,2*s-1)
        assert val==(-1)**i
    ext = cheb(d,1/a)
    assert l1(angular)==ext
    weights=[v*w for v in angular for w in scales]
    noiseless=[Q((-1)**(i+j)) for i in range(d+1) for j in range(d+1)]
    assert dot(weights,noiseless)==eta*ext==l1(weights)
    # The two raw vectors are opposite, and the cancelling errors have magnitude one.
    return dict(d=d,sin_alpha=a,L=L,squared_extrema=cos2,row_weights=scales,angular_weights=angular,
                world_plus_raw=noiseless,plus_error=[-x for x in noiseless],minus_world="negate both arrays",
                direct=eta,transverse_radius=eta*ext,angular_multiplier=ext,readings=len(noiseless))


def cluster():
    cells=[]
    for d in CFG["orders"]:
        rowx=[Q(2*i-d,d) for i in range(d+1)]
        roww=[lag(rowx,i) for i in range(d+1)]
        eta=l1(roww)
        assert eta==Q(d**d,math.factorial(d))
        for fam in CFG["cluster_nodes"]:
            xi=rowx if fam=="symmetric_uniform" else [Q(i+1,d+1)**2 for i in range(d+1)]
            V=[[ (2*x)**j for j in range(d+1)] for x in xi]
            targets=[[Q(i==k) for i in range(d+1)] for k in range(d+1)]+[[ONE]*(d+1)]
            for l in targets:
                j=max(i for i,x in enumerate(l) if x)
                limit=l1(solve(tr(V),[l[j]*int(k==j) for k in range(d+1)]))
                assert limit>0
                for dd in CFG["delta"]:
                    delta=Q(dd)
                    axes=[unit(delta*x) for x in xi]
                    A=[powers(x,y,d) for x,y in axes]
                    w=solve(tr(A),l)
                    R=eta*l1(w)
                    # Matching primal, realizing an extremum by a linewise bounded raw trace.
                    vals=[eta*((x>0)-(x<0)) for x in w]
                    c=solve(A,vals)
                    assert dot(c,l)==R
                    signs=[(x>0)-(x<0) for x in roww]
                    assert all(dot(roww,[v*s/eta for s in signs])==dot(c,z) for z,v in zip(A,vals))
                    norm=R*delta**j/eta
                    gap=abs(norm/limit-1)
                    cells.append(dict(d=d,chart=fam,xi=xi,delta=delta,target=l,order=j,eta=eta,
                                      direction_weights=w,row_weights=roww,primal=c,radius=R,
                                      normalized=norm,limit=limit,relative_error=gap,
                                      last_pass=bool(gap<=Q(CFG["last_scale_relative_tolerance"])) if dd==CFG["delta"][-1] else ""))
    table("cluster.csv",cells)
    return {"rows":len(cells),"last_scale_checks":sum(a["last_pass"]!="" for a in cells),
            "last_scale_failures":sum(a["last_pass"] is False for a in cells),
            "largest_last_relative_error":max(a["relative_error"] for a in cells if a["last_pass"]!="")}


def d2_phases():
    # Radius squared in units of eta^2 avoids rounding at the orthogonality transition.
    records=[]
    for b in map(Q,CFG["d2_special_sine_squared"]):
        if not b:
            parallel = powers(ONE,ZERO,2)
            for hidden in [[ZERO,ZERO,ONE],[ZERO,ONE,ZERO]]:
                assert dot(parallel,hidden)==0
            assert dot([1,0,1],[ZERO,ZERO,ONE])==1
            records.append(dict(sin_alpha_sq=b,transverse_r2="unbounded",trace_r2="unbounded",
                                mixed_r2="unbounded",effective_rows_y_trace_xy=[None]*3,longitudinal_r2=ONE))
            continue
        m=min(Q(1,2),b)
        e=[1-m,m]
        transverse=[1-1/b,1/b]
        trace=[2-1/m,1/m]
        for L,w,z in [([0,1],transverse,b),([1,1],trace,m)]:
            assert [w[0]+w[1]*(1-z),w[1]*z]==L
            assert dot(L,[-ONE,2/z-1])==l1(w)
        # Mixed response squared on a positive edge is m(1-m), and changes sign at the negative edge.
        assert dot(e,[-ONE,2/m-1])==1
        # Work in units of the positive mixed response sqrt(m(1-m)).
        positive=[1-m,ONE,m]
        negative=[1-m,-ONE,m]
        assert [(x-y)/2 for x,y in zip(positive,negative)]==[0,1,0]
        assert b*(1-b)<=m*(1-m) and m*(1-m)>0
        assert (trace[0]==0)==(b>=Q(1,2))
        assert (transverse[0]==0)==(b==1)
        records.append(dict(sin_alpha_sq=b,transverse_r2=l1(transverse)**2,trace_r2=l1(trace)**2,
                            mixed_r2=1/(m*(1-m)),effective_rows_y_trace_xy=[1 if b==1 else 3,2 if b>=Q(1,2) else 3,2],
                            longitudinal_r2=ONE))
    table("phase_d2.csv",records)
    return len(records)


def numeric_layouts():
    mp.mp.dps=CFG["mp_dps"]
    eps=mp.mpf(CFG["max_ols_relative_discrepancy"])
    prng=random.Random(CFG["prng_seed"])
    records=[]
    def fmt(x):
        return mp.nstr(x,68)
    def knots(n):
        return [mp.mpf(1)]+sorted([mp.mpf(2*prng.getrandbits(53)+1)/(2**53)-1 for _ in range(n-1)],reverse=True)+[mp.mpf(-1)]
    def weight(xs,i):
        return 1/mp.fprod([xs[i]-x for k,x in enumerate(xs) if k!=i])
    for d in CFG["orders"]:
        n=d+1
        randoms=[(knots(d),knots(d)) for _ in range(CFG["uniform_random_interior_layouts"])]
        for aq,L in it.product(CFG["sin_half_angle"], CFG["trace_half_lengths"]):
            q=Q(aq)
            a=mp.mpf(q.numerator)/q.denominator
            alpha=mp.asin(a)
            floor=2**(d-1)*mp.chebyt(d,1/a)/(L**d)
            knots_c=[mp.cos(mp.pi*i/d) for i in range(n)]
            knots_u=[1-mp.mpf(2*i)/d for i in range(n)]
            layouts=[]
            for af,tf in it.product(CFG["angle_families"],CFG["row_families"]):
                phi=[mp.asin(a*x) for x in knots_c] if af=="sine_extrema" else [alpha*x for x in knots_u]
                layouts.append((af+"_"+tf,phi,knots_c if tf=="extrema" else knots_u))
            layouts += [("random_"+str(k),[alpha*x for x in z],t) for k,(z,t) in enumerate(randoms)]
            for name,phi,tx in layouts:
                t=[L*b for b in tx]
                # Direct homogeneous angular Lagrange coefficients and along-line weights.
                ang=[mp.fprod(mp.cos(phi[j])/mp.sin(phi[i]-phi[j]) for j in range(n) if i!=j) for i in range(n)]
                wl=[weight(t,j) for j in range(n)]
                w=[a0*b0 for a0 in ang for b0 in wl]
                R=mp.fsum(abs(c) for c in w)
                # Unreduced square design includes a separate full nuisance block on every line.
                A=[]
                for i,th in enumerate(phi):
                    v=powers(mp.cos(th),mp.sin(th),d)
                    for site in t:
                        A.append([x*site**d for x in v]+[site**(k%d) if k//d==i else 0 for k in range(d*n)])
                g=mp.matrix([int(i==d) for i in range(n*n)])
                ols=mp.lu_solve(mp.matrix(A).T,g)
                error=max(abs(w[i]-ols[i]) for i in range(n*n))/max(1,R)
                Rols=mp.fsum(abs(x) for x in ols)
                discrepancy=max(error,abs(Rols-R)/max(1,R))
                ok=(discrepancy<=eps and R>=floor-eps*max(1,floor)
                    and (name!="sine_extrema_extrema" or abs(R/floor-1)<=eps))
                records.append(dict(d=d,sin_alpha=aq,L=L,layout=name,angles_rad=[fmt(x) for x in phi],
                                    sites=[fmt(x) for x in t],reading_count=n*n,box=fmt(R),
                                    raw_ols=fmt(Rols),weight_discrepancy=fmt(discrepancy),
                                    normalized=fmt(R/floor),variance_factor=fmt(mp.fsum(x*x for x in ols)),
                                    diagnostic_pass=bool(ok)))
    table("same_budget.csv",records)
    return {"rows":len(records),"failures":sum(not z["diagnostic_pass"] for z in records),
            "max_relative_discrepancy":fmt(max(mp.mpf(z["weight_discrepancy"]) for z in records))}


def dict_axes():
    return [unit(Q(h)) for h in CFG["dictionary_half_tangents"]]


def dictionary():
    axes=dict_axes()
    ts=list(map(Q,CFG["dictionary_sites"]))
    B=CFG["dictionary_budget"]
    assert B==9 and len(axes)==len(ts)==5
    sets=list(COMB(range(5),3))
    def facts(w):
        return l1(w),dot(w,w)
    info={}
    for ids in sets:
        knots=[ts[i] for i in ids]
        info[ids]=facts([lag(knots,j) for j in range(3)])
    vals=[]
    for I in sets:
        w=solve(tr([powers(*axes[i],2) for i in I]),[0,0,1])
        for patterns in it.product(sets,repeat=3):
            vals.append((I,patterns,sum(abs(w[j])*info[s][0] for j,s in enumerate(patterns)),
                         sum(w[j]**2*info[s][1] for j,s in enumerate(patterns))))
    total=math.comb(25,B)
    assert len(vals)==math.comb(5,3)**4
    # Any omitted layout has fewer than three rows with three distinct sites.
    records=[dict(direction_indices=i,site_indices=t,radius=r,variance_factor=v) for i,t,r,v in vals]
    table("dictionary.csv",records)
    radius=min(row[2] for row in vals)
    variance=min(row[3] for row in vals)
    assert radius==2*cheb(2,Q(5,3))
    opts=[r for r in vals if r[2]==radius]
    variance_opts=[r for r in vals if r[3]==variance]
    return dict(total=total,estimable=len(vals),unbounded=total-len(vals),radius=radius,
                number_box_optima=len(opts),variance_at_box=[min(z[3] for z in opts),max(z[3] for z in opts)],
                variance_factor=variance,number_c_optima=len(variance_opts),
                box_at_c_optima=[min(z[2] for z in variance_opts),max(z[2] for z in variance_opts)])


def integer_budgets():
    def allocations(total,n,lo=1):
        if n==0:
            if total==0:
                yield ()
            return
        for x in range(lo,1+total//n):
            for tail in allocations(total-x,n-1,x):
                yield (x,)+tail
    rows=[]
    for d,r in it.product(CFG["orders"],CFG["erasure_counts"]):
        s=r+1
        # Independent search over ALL nondominated loss-cost profiles (truncate at s).
        upper=(d+1)*(d+s)
        solutions=[]
        considered=0
        for n in range(d+1,upper//(d+1)+1):
            for total in range(n,upper-n*d+1):
                for y in allocations(total,n):
                    if y[-1]>s:
                        continue
                    considered+=1
                    if sum(y[:n-d])>=s:
                        solutions.append((n*d+total,y))
        value=min(x for x,y in solutions)
        formula=d*d+s+d*(math.isqrt(4*s-1)+1)
        assert value==formula
        profiles=[y for x,y in solutions if x==value]
        assert all(sum(y[:len(y)-d])>=s for y in profiles)
        rows.append(dict(d=d,r=r,profiles_checked=considered,finite_budget=value,
                         sharp_budget=s*(d+1)**2,minimizing_direction_costs=profiles))
    table("erasure_budgets.csv",rows)
    return len(rows)


@lru_cache(None)
def actual_row(ts):
    # Duplicates are distinct for OLS. The product-box minimax dual may use one copy.
    sites=sorted(set(ts))
    if len(sites)<3:
        return None
    best=None
    for idx in COMB(sites,3):
        vals=[lag(idx,j) for j in range(3)]
        if best is None or l1(vals)<best[0]:
            w=[ZERO]*len(ts)
            for site,val in zip(idx,vals):
                w[ts.index(site)]=val
            best=l1(vals),w
    eta,w=best
    lo,hi=sites[0],sites[-1]
    assert eta*max((x-lo)*(hi-x) for x in sites)==2
    b0,b1=solve([[len(ts),sum(ts)],[sum(ts),dot(ts,ts)]],[dot(ts,ts),sum(x**3 for x in ts)])
    rem=[x*x-b0-b1*x for x in ts]
    assert sum(rem)==dot(rem,ts)==0
    return eta,w,rem,dot(rem,rem)


@lru_cache(None)
def angular_d2(basis,eta):
    # Match the optimum dual selection with a primal vertex, using all directional slabs.
    m=len(basis)
    best=None
    for I in COMB(range(m),3):
        A=[basis[i] for i in I]
        chosen=solve(tr(A),[0,0,1])
        value=sum(abs(w)*eta[i] for i,w in zip(I,chosen))
        if best is None or value<best[0]:
            g=[ZERO]*m
            for i,w in zip(I,chosen):
                g[i]=w
            best=value,g,I
    R,g,I=best
    C=solve([basis[i] for i in I],[eta[i]*((g[i]>0)-(g[i]<0)) for i in I])
    assert C[2]==R and all(abs(dot(C,b))<=v for b,v in zip(basis,eta))
    return R,g,C


def raw_box(axes,rows):
    """Check every raw ordinate. P is homogeneous at the shared origin in this control."""
    basis=[powers(x,y,2) for x,y in axes]
    fitted=[actual_row(tuple(t)) for t in rows]
    active=[i for i,a in enumerate(fitted) if a]
    finite=len(active)>=3
    if finite:
        B=tuple(tuple(basis[i]) for i in active)
        R,g,C=angular_d2(B,tuple(fitted[i][0] for i in active))
        gram=[[sum(fitted[i][3]*basis[i][u]*basis[i][v] for i in active) for v in range(3)] for u in range(3)]
        ols=solve(gram,[0,0,1])
        weights=[[ZERO]*len(ts) for ts in rows]
        olsw=[[ZERO]*len(ts) for ts in rows]
        for i,a in zip(active,g):
            weights[i]=[a*w for w in fitted[i][1]]
            olsw[i]=[dot(basis[i],ols)*r for r in fitted[i][2]]
        for matrix in [weights,olsw]:
            projection=[ZERO]*3
            for b,ts,ws in zip(basis,rows,matrix):
                assert sum(ws)==dot(ts,ws)==0
                P=dot([t*t for t in ts],ws)
                projection=[v+P*z for v,z in zip(projection,b)]
            assert projection==[0,0,1]
        r_ols=sum(map(l1,olsw))
        assert sum(map(l1,weights))==R<=r_ols
    else:
        # y^(2-k) times product_i(y-z_i x), with unit coefficient for y squared.
        z=[axes[i][1]/axes[i][0] for i in active]+[ZERO]*(2-len(active))
        C=[PROD(z),-sum(z),ONE]
        R,r_ols="unbounded","unbounded"
        weights,olsw=[],[]
    residuals=[]
    nuisance=[]
    for i,(b,t) in enumerate(zip(basis,rows)):
        val=dot(b,C)
        if not t:
            nuisance.append([ZERO,ZERO])
            residuals.append([])
            continue
        lo,hi=min(t),max(t)
        width=max((x-lo)*(hi-x) for x in t)
        q0=val*(lo*hi+width/2)
        q1=-val*(lo+hi)
        r=[val*x*x+q1*x+q0 for x in t]
        assert all(abs(v)<=int(finite) for v in r)
        nuisance.append([q0,q1])
        residuals.append(r)
    if finite:
        assert sum(dot(e,w) for e,w in zip(residuals,weights))==R
    else:
        assert C[2]==1
    return dict(radius=R,ols_box=r_ols,primal=C,nuisance=nuisance,observed_before_error=residuals,
                box_weights=weights,ols_weights=olsw)


def erasures():
    axes=dict_axes()
    base=raw_box(axes, [list(map(Q,CFG["dictionary_sites"])) for _ in axes])
    eta_min=2*cheb(2,Q(5,3))
    assert base["radius"]==eta_min
    emit("dense.json",base)
    summaries={}
    allcases=[]
    for spec in CFG["erasure_d2"]:
        label,r=spec["name"],spec["r"]
        U=[axes[i] for i in spec["direction_indices"]]
        t=list(map(Q,spec["sites"]))
        nsites=len(t)*len(U)
        copies=spec["copies"]
        N=copies*nsites
        masks=Counter()
        # Enumerate labelled erasures first, then pool interchangeable copies.
        for lost in range(r+1):
            for indices in COMB(range(N),lost):
                m=[0]*nsites
                for i in indices:
                    m[i//copies]+=1
                masks[tuple(m)]+=1
        expected=sum(math.comb(N,i) for i in range(r+1))
        assert sum(masks.values())==expected
        nonfinite=plateau=ols_ties=0
        worst=worst_ols=ZERO
        for m,count in masks.items():
            assert count==PROD(math.comb(copies,i) for i in m)
            rows=[[x for j,x in enumerate(t) for _ in range(copies-m[len(t)*i+j])] for i in range(len(U))]
            proof=raw_box(U,rows)
            R=proof["radius"]
            if R=="unbounded":
                nonfinite+=count
            else:
                assert R>=eta_min
                if R==eta_min:
                    plateau+=count
                if R==proof["ols_box"]:
                    ols_ties+=count
                worst=max(worst,R)
                worst_ols=max(worst_ols,proof["ols_box"])
            allcases.append(dict(name=label,loss_counts=m,raw_masks=count,**proof))
        summaries[label]=dict(readings=N,at_most_losses=r,masks=expected,classes=len(masks),
                              unbounded=nonfinite,sharp=plateau,finite_ols_ties=ols_ties,
                              worst_box=worst if not nonfinite else "unbounded",
                              worst_ols=worst_ols if not nonfinite else "unbounded")
        if label=="saturated_loss":
            assert nonfinite==N and plateau==1
        if label.startswith("finite_loss"):
            assert nonfinite==0 and plateau<expected
        if label.startswith("optimum_loss"):
            assert plateau==expected
    table("known_erasures.csv",allcases)
    return {"dense_box":base["radius"],"dense_ols":base["ols_box"],"arrays":summaries}


def mismatch():
    # For each positive squared radius z, introduce 1-(x^2+y^2)/z.
    # The transverse degree-d Taylor coefficient is determined by the constant term.
    t=list(map(Q,CFG["dictionary_sites"]))
    z2=sorted({x*x for x in t if x})
    C=[ONE]
    for v in z2:
        C=[p-q/v for p,q in zip(C+[ZERO],[ZERO]+C)]
    assert C[0]==1
    witness=[]
    for x,y in dict_axes():
        for h in t:
            net=(h*y)**2*sum(c*(h*h*(x*x+y*y))**i for i,c in enumerate(C))
            assert net==0
            witness.append([h*x,h*y,net])
    # Unknown degree-d line baselines can cancel the complete derivative response.
    for d in CFG["orders"]:
        for x,y in dict_axes():
            assert all((h*y)**d-y**d*h**d==0 for h in t)
        xs=[Q(i,d) for i in range(d+1)]
        assert sum(lag(xs,i) for i in range(d+1))==0
    obj={"d":2,"radial_polynomial_coefficients":C,"all_raw_positions_and_net":witness,
         "free_transverse_taylor_coefficient":1,"additional_baseline_orders":CFG["orders"],
         "uniform_shared_offset":"absorbed into row intercept, unlike a product box"}
    emit("mismatch.json",obj)
    return len(witness)


def alarm(*_):
    raise TimeoutError("Frozen wall budget exhausted")


def run():
    started=time.monotonic()
    assert CFG["per_readout_error"]=="1"
    frozen=json.loads((HERE/"frozen.json").read_text())
    assert all(sha(HERE/name)==value for name,value in frozen.items())
    for name in ["protocol.md","design.json","theory.md","data_citations.csv","frozen.json"]:
        shutil.copyfile(HERE/name,OUT/name)
        PROOFS.append(name)
    exposure=dict(public_only=True,source="Analytic polynomial models and designed numerical controls",
                  raw_physical_readings=0,independent_specimens=0,independent_instruments=0,independent_labs=0,
                  history_rescored=0,independent_physical_verification=False,
                  units="Normalized height and length, no measured scanner error assigned",
                  limitations="Product box, exact line angles and scale, degree cap, per-row independent polynomial nuisance. Repeated sites are technical readings.")
    emit("exposure.json",exposure)
    checkpoint("sealed")
    check_interpolation()
    certs=[optimal_cert(d,Q(a),L) for d,a,L in it.product(CFG["orders"],CFG["sin_half_angle"],CFG["trace_half_lengths"])]
    table("optimal_certificates.csv",certs)
    results={"optimal_arrays":len(certs),"d2_phases":d2_phases(),"coalescence":cluster(),
             "erasure_budget_cells":integer_budgets(),"analytic_mismatch_sites":mismatch()}
    checkpoint("rational_certificates")
    results["dictionary"]=dictionary()
    checkpoint("dictionary")
    results["losses"]=erasures()
    checkpoint("raw_erasures")
    results["same_budget"]=numeric_layouts()
    failed=bool(results["same_budget"]["failures"] or results["coalescence"]["last_scale_failures"])
    checkpoint("diagnostic_failure" if failed else "complete")
    PROOFS.append("checkpoint.json")
    elapsed=time.monotonic()-started
    results.update(status="diagnostic_failure" if failed else "checks_complete_pending_independent_review",
                   program_sha256=sha(Path(__file__)),proof_files_sha256={name:sha(OUT/name) for name in PROOFS},
                   elapsed_seconds=elapsed,mpmath_version=mp.__version__,physical_measurements=0)
    emit("results.json",results,False)


if __name__=="__main__":
    if len(sys.argv)!=2 or not __debug__:
        raise RuntimeError("Use an output directory, assertions enabled")
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/"results.json").exists()
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(CFG["time_limit_s"])
    try:
        run()
    except BaseException:
        signal.alarm(0)
        emit("failure.json",dict(reason=traceback.format_exc(),finished=PROOFS),False)
        raise
    finally:
        signal.alarm(0)
