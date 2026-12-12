"""Exact rank and point design checks for AFM polynomial scan nuisance."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import hashlib
from itertools import combinations
import json
from math import comb, gcd
from pathlib import Path
import random
import shutil
import signal
import time

HERE = Path(__file__).resolve().parent
DESIGN = "e2e8ff943af6818cd240b2641531fe02e67a08d07b71d4172e44d2f159fa4251"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def csv_write(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rank(rows, columns):
    matrix = [[F(x) for x in row] for row in rows]
    active = 0
    for j in range(columns):
        pivot = next((i for i in range(active, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            continue
        matrix[active], matrix[pivot] = matrix[pivot], matrix[active]
        for i in range(active+1, len(matrix)):
            if matrix[i][j]:
                multiple = matrix[i][j] / matrix[active][j]
                for k in range(j, columns):
                    matrix[i][k] -= multiple * matrix[active][k]
        active += 1
    return active


def canonical(x, y):
    g = gcd(abs(x), abs(y))
    assert g > 0
    x, y = x//g, y//g
    return (-x, -y) if x < 0 or (x == 0 and y < 0) else (x, y)


def unique_scans(scans):
    order = {}
    for a, b, p in scans:
        key = canonical(a, b)
        order[key] = min(p, order.get(key, p))
    return [(a, b, p) for (a, b), p in order.items()]


def mul_poly(a, b):
    out = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def factor_basis(scans, d):
    coefficient = [1]
    for a, b, p in unique_scans(scans):
        multiplicity = max(0,d-p)
        for _ in range(multiplicity):
            coefficient = mul_poly(coefficient, [-b,a])
    remaining = d-(len(coefficient)-1)
    return [[0]*j + coefficient + [0]*(remaining-j) for j in range(remaining+1)]


def line_constraints(scans, d):
    rows = []
    for a, b, p in scans:
        # x=a*t−b*u and y=b*t+a*u. Expand x^(d−j)y^j in the transverse u exponent.
        rotated = []
        for j in range(d+1):
            left = [comb(d-j,k)*a**(d-j-k)*(-b)**k for k in range(d-j+1)]
            right = [comb(j,k)*b**(j-k)*a**k for k in range(j+1)]
            rotated.append(mul_poly(left,right))
        rows.extend([list(row) for row in zip(*rotated,strict=True)][:max(0,d-p)])
    return rows


def planned_cases(design):
    for p in design["uniform_levels"]:
        for count in range(2,p+4):
            slopes = design["directions_sorted_slopes"][:count]
            for delta in design["angle_scales"]:
                yield f"uniform_{p}_{count}_{delta}", [(delta,b,p) for b in slopes], 2*p+2
    for i, scans in enumerate(design["mixed_cases"]):
        orders = sorted(p for _,_,p in unique_scans(scans))
        yield f"mixed_{i}", scans, sum(orders[:2])+3


def kernel_experiment(design):
    results = []
    for name, scans, maximum in planned_cases(design):
        for d in range(maximum+1):
            rows = line_constraints(scans,d)
            basis = factor_basis(scans,d)
            actual = d+1-rank(rows,d+1)
            assert actual==len(basis)
            assert rank(basis,d+1)==len(basis)
            assert all(sum(x*y for x,y in zip(row,v,strict=True))==0 for row in rows for v in basis)
            results.append(dict(case=name,degree=d,scans=json.dumps(scans),distinct=len(unique_scans(scans)),
                                rank=d+1-actual,nullity=actual,factor_basis=json.dumps(basis)))
    return results


def sampling_layout(case):
    D=case["cap"]
    observations=[]
    for index,(a,b,p) in enumerate(case["scans"]):
        for offset in range(max(0,D-p)):
            xs=list(range(D+1))
            if case["drop_diagonal"] and index==2:
                xs.remove(D)
            points=[(t*a-offset*b,t*b+offset*a) for t in xs]
            observations.append(dict(scan=index,offset=offset,order=p,positions=xs,points=points))
    return observations


def finite_experiment(design):
    output=[]
    for case in design["polynomial_sampling_cases"]:
        D=case["cap"]
        terms=[(d-j,j) for d in range(D+1) for j in range(d+1)]
        scans=case["scans"]
        obs=sampling_layout(case)
        A=[]
        for line in obs:
            xs,points,p=line["positions"],line["points"],line["order"]
            values=[[x**j*y**k for j,k in terms] for x,y in points]
            for index in range(p+1,len(xs)):
                weights=[]
                for j in range(p+1):
                    value=F(1)
                    for k in range(p+1):
                        if k!=j:
                            value*=F(xs[index]-xs[k],xs[j]-xs[k])
                    weights.append(value)
                A.append([values[index][k]-sum(w*v[k] for w,v in zip(weights,values[:p+1],strict=True)) for k in range(len(terms))])
        coequal=sum(len(factor_basis(scans,d)) for d in range(D+1))
        measured=len(terms)-rank(A,len(terms))
        if case["drop_diagonal"]:
            assert coequal==3 and measured==4
            xy=[int(t==(1,1)) for t in terms]
            assert all(sum(x*y for x,y in zip(row,xy,strict=True))==0 for row in A)
        else:
            assert measured==coequal
        output.append(dict(case=case["name"],total_degree=D,readings=sum(len(x["positions"]) for x in obs),
                           finite_nullity=measured,continuous_nullity_at_cap=coequal,layouts=json.dumps(obs)))
    return output


def add(a,b):
    return tuple(x+y for x,y in zip(a,b,strict=True))


def scale(x,c):
    return tuple(c*t for t in x)


def diff(a,b):
    return add(a,scale(b,-1))


def triangle(a,b,c):
    u,v=diff(b,a),diff(c,a)
    return u[0]*v[1]-u[1]*v[0]


def extrema(vertices,q):
    candidates=set(vertices)
    for a,b in zip(vertices,vertices[1:]+vertices[:1],strict=True):
        step=diff(b,a)
        A=q(step)
        B=q(b)-q(a)-A
        if A:
            t=-B/(2*A)
            if 0<t<1:
                candidates.add(add(a,scale(step,t)))
    xmax=max(sorted(candidates),key=q)
    xmin=min(sorted(candidates),key=q)
    return xmax,xmin


def error_weights(x,qvals,areas=None):
    n=len(x)
    if n<3:
        return None
    if n==4 and areas is None:
        areas=[triangle(*[pt for i,pt in enumerate(x) if i!=j]) for j in range(4)]
    if n==4 and any(areas):
        null=[((-1)**i)*a for i,a in enumerate(areas)]
        den=sum(a*b for a,b in zip(null,qvals,strict=True))
        if not den:
            return None
        w=[a/den for a in null]
        return w,w
    if n==3 and triangle(*x):
        return None
    axis=int(all(a[0]==x[0][0] for a in x))
    t=[a[axis] for a in x]
    best=None
    for sites in combinations(range(n),3):
        a,b,c=sites
        z=[F(0)]*n
        z[a],z[b],z[c]=t[b]-t[c],t[c]-t[a],t[a]-t[b]
        response=sum(a*b for a,b in zip(z,qvals,strict=True))
        if response:
            w=[a/response for a in z]
            if best is None or sum(map(abs,w))<sum(map(abs,best)):
                best=w
    if best is None:
        return None
    center=sum(t)/n
    mean=sum(qvals)/n
    slope=sum((u-center)*(v-mean) for u,v in zip(t,qvals,strict=True))/sum((u-center)**2 for u in t)
    residual=[v-mean-slope*(u-center) for u,v in zip(t,qvals,strict=True)]
    variance=sum(s**2 for s in residual)
    return best,[s/variance for s in residual]


def validate_weights(points,qvals,weights):
    assert sum(weights)==0
    assert sum(w*pt[0] for w,pt in zip(weights,points,strict=True))==0
    assert sum(w*pt[1] for w,pt in zip(weights,points,strict=True))==0
    assert sum(w*v for w,v in zip(weights,qvals,strict=True))==1


def as_point_list(points):
    return [[str(t) for t in pt] for pt in points]


def record_layout(name,budget,method,points,q):
    values=[q(x) for x in points]
    ans=error_weights(points,values)
    row=dict(footprint=name,budget=budget,method=method,points=json.dumps(as_point_list(points)),
             identifiable=ans is not None,radius="",ols_box_radius="",ols_variance="",weights="[]",ols_weights="[]")
    if ans is not None:
        w,ols=ans
        validate_weights(points,values,w)
        validate_weights(points,values,ols)
        row.update(radius=str(sum(map(abs,w))),ols_box_radius=str(sum(map(abs,ols))),
                   ols_variance=str(sum(a*a for a in ols)),weights=json.dumps(list(map(str,w))),
                   ols_weights=json.dumps(list(map(str,ols))))
    return row


def ref_experiment(design):
    intervals=[]
    comparisons=[]
    optima=[]
    for entry in design["footprints"]:
        name=entry["name"]
        vertices=[tuple(map(F,p)) for p in entry["vertices"]]
        assert set(vertices)=={scale(x,-1) for x in vertices}
        (a,b),(c,d)=entry["normals"]

        def q(x): return (a*x[0]+b*x[1])*(c*x[0]+d*x[1])

        x_hi,x_lo=extrema(vertices,q)
        M,m=q(x_hi),q(x_lo)
        assert M>0>m
        max_abs=x_hi if M>=-m else x_lo
        core={
            3: (scale(max_abs,-1),(F(0),F(0)),max_abs),
            4: (scale(x_hi,-1),x_hi,scale(x_lo,-1),x_lo),
        }
        theoretical={3:2/max(M,-m),4:2/(M-m)}
        for bgt, points in core.items():
            out=record_layout(name,bgt,"analytic_optimum",points,q)
            result=F(out["radius"])
            assert result==theoretical[bgt]==F(out["ols_box_radius"])
            mean=q(max_abs)/2 if bgt==3 else (M+m)/2
            half_width=1/result
            assert max(abs(q(x)-mean) for x in points)==half_width
            signs=[F(w) for w in json.loads(out["weights"])]
            # Test the entire reference noise box, and the identical observations from two worlds.
            for sign_set in range(1<<bgt):
                obs=[1 if (sign_set>>i)&1 else -1 for i in range(bgt)]
                assert abs(sum(w*e for w,e in zip(signs,obs,strict=True)))<=result
            assert max(abs((q(x)-mean)*result) for x in points)==1
            assert sum(w*(q(x)-mean)*result for w,x in zip(signs,points,strict=True))==result
            optima.append(dict(footprint=name,budget=bgt,q_min=str(m),q_max=str(M),
                              radius=str(result),witness_coefficients=[str(-result),str(result)],
                              witness_affine_constant=str(mean),points=as_point_list(points)))
            comparisons.append(out)

        uniform={}
        for k in design["reference_budgets"]:
            full_perimeter=[]
            for j in range(k):
                t=F(j*len(vertices),k)
                i=int(t)
                p0,p1=vertices[i],vertices[(i+1)%len(vertices)]
                full_perimeter.append(add(p0,scale(diff(p1,p0),t-i)))
            uniform[k,"uniform_perimeter"]=tuple(full_perimeter)
            uniform[k,"uniform_diameter"]=tuple(scale(vertices[0],F(2*j,k-1)-1) for j in range(k))
        in_pool=set(vertices)
        in_pool.update(scale(add(x,y),F(1,2)) for x,y in zip(vertices,vertices[1:]+vertices[:1],strict=True))
        for points in list(core.values())+list(uniform.values()):
            in_pool.update(points)
            in_pool.update(scale(x,-1) for x in points)
        pool=sorted(in_pool)
        val=[q(x) for x in pool]
        triples={idx:triangle(*(pool[i] for i in idx)) for idx in combinations(range(len(pool)),3)}
        generator=random.Random(design["seed"])
        for budget in design["reference_budgets"]:
            allocations=list(combinations(range(len(pool)),budget))
            lottery=set(generator.sample(allocations,min(len(allocations),design["random_subsets_per_budget"])))
            best_min=None
            best_var=None
            n_ok=0
            random_ok=0
            random_best=None
            for ids in allocations:
                sites=[pool[i] for i in ids]
                qvals=[val[i] for i in ids]
                areas=[triples[ids[:j]+ids[j+1:]] for j in range(4)] if budget==4 else None
                weights=error_weights(sites,qvals,areas)
                if weights is None:
                    continue
                n_ok+=1
                w,w_ls=weights
                radius=sum(map(abs,w))
                variance=sum(x*x for x in w_ls)
                if best_min is None or (radius,ids)<best_min:
                    best_min=(radius,ids)
                if best_var is None or (variance,ids)<best_var:
                    best_var=(variance,ids)
                if ids in lottery:
                    random_ok+=1
                    random_best=radius if random_best is None else min(random_best,radius)
            if budget==2:
                assert best_min is None
            else:
                assert best_min[0]==theoretical[budget]
                for method,best in (("finite_box_optimal",best_min),("finite_variance_optimal",best_var)):
                    comparisons.append(record_layout(name,budget,method,[pool[i] for i in best[1]],q))
            for tag in ("uniform_perimeter","uniform_diameter"):
                comparisons.append(record_layout(name,budget,tag,uniform[budget,tag],q))
            for draw, ids in enumerate(sorted(lottery)):
                comparisons.append(record_layout(name,budget,"random_"+str(draw+1),[pool[i] for i in ids],q))
            intervals.append(dict(footprint=name,budget=budget,pool=len(pool),tested=len(allocations),
                                  identifiable=n_ok,random=len(lottery),random_identifiable=random_ok,
                                  random_best="" if random_best is None else str(random_best),
                                  optimum="" if best_min is None else str(best_min[0]),
                                  pool_sites=json.dumps(as_point_list(pool))))
    return intervals,comparisons,optima


def angle_map():
    results=[]
    for t in map(F,[0,"1/16","1/4","1/2",1,2,16]):
        c=(1-t*t)/(1+t*t)
        s=2*t/(1+t*t)
        for target,beta in (("inner_minus_annulus",-c/4),("mixed_second_moment",s)):
            parallel=(s==0)
            exact=(beta==0 and not parallel)
            results.append(dict(t=str(t),cos=str(c),sin=str(s),target=target,beta=str(beta),
                                gauge_dimension="infinite" if parallel else "4",
                                unanchored="point" if exact else "unbounded",
                                minimum_points="" if parallel else ("0" if exact else "3"),
                                width_radius_three="" if parallel else str(4*abs(beta)/(1+abs(c))),
                                width_radius_four="" if parallel else str(2*abs(beta))))
    return results


def counterexamples():
    square=tuple((F(x),F(y)) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)])
    assert error_weights(square,[x*x-y*y for x,y in square]) is None
    # The affine x−y approximates q=x²−y² on the positive triangle with error ≤1/4.
    # Each term s−s² is in [0,1/4] for s in [0,1], and their difference stays in [−1/4,1/4].
    losses=[]
    for i in range(17):
        for j in range(17-i):
            x,y=F(i,16),F(j,16)
            losses.append(abs((x*x-y*y)-(x-y)))
    assert max(losses)==F(1,4)
    return dict(missing_corners_unbounded=True, triangular_lower_radius="4", unjustified_symmetric_radius="1",
                quadratic_target_unbounded_witness="h+t*q gives nonzero quadratic growth if B(q) is nonzero",
                no_prior_finite_sampling="smooth bump away from a finite set",
                triangle_samples_checked=len(losses))


def run(output):
    signal.alarm(120)
    start=time.monotonic()
    assert sha(HERE/"design.json")==DESIGN
    design=json.loads((HERE/"design.json").read_text())
    assert design["normalized_reference_error"]==1
    output.mkdir(exist_ok=True)
    for item in ("protocol.md","design.json"):
        shutil.copyfile(HERE/item,output/item)
    kernels=kernel_experiment(design)
    placements=finite_experiment(design)
    csv_write(output/"homogeneous_kernels.csv",kernels)
    csv_write(output/"finite_sampling.csv",placements)
    json_write(output/"checkpoint.json",dict(phase="kernels_and_sampling",homogeneous_records=len(kernels),sampling_cases=len(placements)))
    setups, comparators, witnesses=ref_experiment(design)
    csv_write(output/"reference_search.csv",setups)
    csv_write(output/"same_budget_comparison.csv",comparators)
    json_write(output/"endpoint_witnesses.json",witnesses)
    phase=angle_map()
    csv_write(output/"angle_targets.csv",phase)
    controls=counterexamples()
    json_write(output/"checkpoint.json",dict(phase="complete",homogeneous_records=len(kernels),sampling_cases=len(placements),
                                            reference_subsets=sum(s["tested"] for s in setups),endpoint_witnesses=len(witnesses)))
    files=("protocol.md","design.json","homogeneous_kernels.csv","finite_sampling.csv","reference_search.csv",
           "same_budget_comparison.csv","endpoint_witnesses.json","angle_targets.csv","checkpoint.json")
    json_write(output/"results.json",dict(
        reference_footprints=len(design["footprints"]),direction_cases=len({r["case"] for r in kernels}),
        homogeneous_records=len(kernels),finite_sampling_cases=len(placements),reference_subsets=sum(s["tested"] for s in setups),
        candidate_layout_checks=len(comparators),angle_records=len(phase),endpoint_witnesses=len(witnesses),controls=controls,
        optimal_radii={v["footprint"]+"_"+str(v["budget"]):v["radius"] for v in witnesses},
        status="all_frozen_positive_and_negative_controls_pass",
        new_acquisitions=0,prior_real_data_rescored=0,program_sha256=sha(Path(__file__)),
        proof_files_sha256={p:sha(output/p) for p in files},elapsed_seconds=time.monotonic()-start,
    ))
    signal.alarm(0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
