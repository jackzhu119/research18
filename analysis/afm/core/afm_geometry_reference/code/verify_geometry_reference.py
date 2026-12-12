"""Audit R140 by direct differentiation, nuisance augmentation, and integer design checks."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
import hashlib
from itertools import combinations, product
import json
from math import comb, factorial, lcm
from pathlib import Path
import random

from sympy import Matrix, Poly, Rational, symbols

HERE = Path(__file__).resolve().parent
RESULT = "42b227a2a2817cb8332890050a31948dd9190a66a67387379132336b36808026"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def points(data):
    return tuple(tuple(F(x) for x in point) for point in data)


def differentiate(scans, degree):
    """Apply directional derivatives to each homogeneous monomial directly."""
    all_rows = []
    for x, y, p in scans:
        k = p + 1
        if k > degree:
            continue
        block = [[0]*(degree+1) for _ in range(degree-k+1)]
        for j in range(degree+1):
            i = degree-j
            for a in range(max(0,k-j),min(k,i)+1):
                b = k-a
                coefficient = comb(k,a)*factorial(i)//factorial(i-a)
                coefficient = coefficient*factorial(j)//factorial(j-b)
                block[j-b][j] += coefficient*x**a*y**b
        all_rows.extend(block)
    return all_rows


def audit_kernel(directory, config):
    groups = defaultdict(list)
    for row in rows(directory/"homogeneous_kernels.csv"):
        scans = json.loads(row["scans"])
        d = int(row["degree"])
        matrix = differentiate(scans,d)
        equation_rank = Matrix(matrix).rank() if matrix else 0
        vectors = json.loads(row["factor_basis"])
        assert equation_rank==int(row["rank"]) and len(vectors)==int(row["nullity"])==d+1-equation_rank
        if vectors:
            assert Matrix(vectors).rank()==len(vectors)
        for r in matrix:
            assert all(sum(a*b for a,b in zip(r,v,strict=True))==0 for v in vectors)
        groups[row["case"]].append((d, scans))
    expected = {}
    for p in config["uniform_levels"]:
        for m in range(2,p+4):
            for a in config["angle_scales"]:
                expected[f"uniform_{p}_{m}_{a}"]=(
                    [[a,b,p] for b in config["directions_sorted_slopes"][:m]],2*p+2)
    for i, scans in enumerate(config["mixed_cases"]):
        # Collinearity by determinant, independent of a signed primitive form.
        reps = []
        for a,b,p in scans:
            existing = next((n for n,(x,y,k) in enumerate(reps) if x*b==y*a),None)
            if existing is None:
                reps.append((a,b,p))
            else:
                x,y,k = reps[existing]
                reps[existing]=(x,y,min(k,p))
        orders=sorted(r[2] for r in reps)
        expected[f"mixed_{i}"]=(scans,sum(orders[:2])+3)
    assert set(groups)==set(expected)
    for key,(scans,maxd) in expected.items():
        assert groups[key]==[(i,scans) for i in range(maxd+1)]
    return len(groups),sum(map(len,groups.values()))


def audit_finite(directory, config):
    registered = {r["case"]:r for r in rows(directory/"finite_sampling.csv")}
    assert set(registered)=={q["name"] for q in config["polynomial_sampling_cases"]}
    for case in config["polynomial_sampling_cases"]:
        out = registered[case["name"]]
        D = case["cap"]
        layout = json.loads(out["layouts"])
        assert int(out["total_degree"])==D
        counter=0
        A,N,mixed=[],[],[]
        degree_columns=sum(range(1,D+2))
        for index,(x,y,order) in enumerate(case["scans"]):
            for line in range(max(0,D-order)):
                item=layout[counter]
                assert (item["scan"],item["offset"],item["order"])==(index,line,order)
                n_pos=D if case["drop_diagonal"] and index==2 else D+1
                assert item["positions"]==list(range(n_pos))
                for t,(a,b) in zip(item["positions"],item["points"],strict=True):
                    assert (a,b)==(x*t-y*line,y*t+x*line)
                    A.append([a**(d-j)*b**j for d in range(D+1) for j in range(d+1)])
                    mixed.append(a*b)
                    N.append((counter,[t**r for r in range(order+1)]))
                counter+=1
        assert counter==len(layout) and len(A)==int(out["readings"])
        block=[]
        for line,values in N:
            block.append([a for i,site in enumerate(layout) for a in (
                values if i==line else [0]*(site["order"]+1)
            )])
        rank_n=Matrix(block).rank()
        joint=Matrix([n+a for n,a in zip(block,A,strict=True)]).rank()
        assert degree_columns-(joint-rank_n)==int(out["finite_nullity"])
        continuous=0
        for d in range(D+1):
            deriv=differentiate(case["scans"],d)
            continuous+=d+1-(Matrix(deriv).rank() if deriv else 0)
        assert continuous==int(out["continuous_nullity_at_cap"])
        if case["name"] in ("full_diagonal","one_missing_diagonal"):
            resolved=Matrix([x+[y] for x,y in zip(block,mixed,strict=True)]).rank()>rank_n
            assert resolved!=case["drop_diagonal"]
    return len(registered)


def q_function(normals):
    (a,b),(c,d)=normals
    def evaluate(site):
        x,y=site
        return (a*x+b*y)*(c*x+d*y)
    return evaluate


def exact_polygon_extrema(vertices, normals):
    u=symbols("u")
    (a,b),(c,d)=normals
    values=[]
    for (x,y),(z,w) in zip(vertices,vertices[1:]+vertices[:1],strict=True):
        p=Rational(x)+u*(z-x)
        q=Rational(y)+u*(w-y)
        curve=Poly((a*p+b*q)*(c*p+d*q),u)
        values.extend((F(curve.eval(0)),F(curve.eval(1))))
        der=curve.diff()
        if der.degree()==1:
            t=-der.nth(0)/der.nth(1)
            if 0<t<1:
                values.append(F(curve.eval(t)))
    return min(values),max(values)


def area(a,b,c):
    return a[0]*(b[1]-c[1])+b[0]*(c[1]-a[1])+c[0]*(a[1]-b[1])


class FinitePool:
    """Clear denominators once and audit every candidate with integer circuits."""
    def __init__(self, pool, q):
        self.spatial=lcm(*(x.denominator for p in pool for x in p))
        self.xy=[tuple(int(t*self.spatial) for t in p) for p in pool]
        vals=[q(p) for p in pool]
        self.vertical=lcm(*(q.denominator for q in vals))
        self.q=[int(v*self.vertical) for v in vals]
        self.area={group:area(*(self.xy[j] for j in group))
                   for group in combinations(range(len(pool)),3)}

    def score(self,index):
        k=len(index)
        if k<3:
            return None
        if k==3:
            if self.area[index]:
                return None
        else:
            signed=[((-1)**j)*self.area[index[:j]+index[j+1:]] for j in range(4)]
            if any(signed):
                dot=sum(self.q[i]*w for i,w in zip(index,signed,strict=True))
                if not dot:
                    return None
                l1=F(self.vertical*sum(map(abs,signed)),abs(dot))
                l2=F(self.vertical**2*sum(w*w for w in signed),dot**2)
                return l1,l1,l2
        columns=list(zip(*(self.xy[i] for i in index),strict=True))
        t=columns[0] if len(set(columns[0]))>1 else columns[1]
        v=[self.q[j] for j in index]
        alts=[]
        for i,j,l in combinations(range(k),3):
            selected=sorted((i,j,l),key=lambda r:t[r])
            i,j,l=selected
            linear=(t[l]-t[i])*v[j]-(t[l]-t[j])*v[i]-(t[j]-t[i])*v[l]
            if linear:
                alts.append(F(2*(t[l]-t[i])*self.vertical,abs(linear)))
        if not alts:
            return None
        S,V,S2,SV=sum(t),sum(v),sum(x*x for x in t),sum(x*y for x,y in zip(t,v,strict=True))
        determinant=k*S2-S*S
        a,b=V*S2-S*SV,k*SV-S*V
        residual=[w*determinant-a-b*x for x,w in zip(t,v,strict=True)]
        R2=sum(z*z for z in residual)
        return (min(alts),
                F(self.vertical*determinant*sum(map(abs,residual)),R2),
                F(self.vertical**2*determinant**2,R2))


def audit_references(directory, config):
    witness=read(directory/"endpoint_witnesses.json")
    summaries=rows(directory/"reference_search.csv")
    proofs=defaultdict(list)
    for row in rows(directory/"same_budget_comparison.csv"):
        proofs[row["footprint"],int(row["budget"])].append(row)
    specs={e["name"]:e for e in config["footprints"]}
    radius={}
    witness_number=0
    box_vertex_count=0
    total=0
    for item in witness:
        e=specs[item["footprint"]]
        vertex=points(e["vertices"])
        q=q_function(e["normals"])
        m,M=exact_polygon_extrema(vertex,e["normals"])
        assert (m,M)==(F(item["q_min"]),F(item["q_max"]))
        budget=item["budget"]
        expected=2/(max(abs(m),abs(M)) if budget==3 else M-m)
        assert F(item["radius"])==expected
        xs=points(item["points"])
        for x in xs:
            assert all(area(a,b,x)>=0 for a,b in zip(vertex,vertex[1:]+vertex[:1],strict=True))
        for s in map(F,item["witness_coefficients"]):
            assert abs(s)==expected
            assert max(abs(s*(q(x)-F(item["witness_affine_constant"]))) for x in xs)==1
        radius[e["name"],budget]=expected
        witness_number+=1

    for si in summaries:
        e=specs[si["footprint"]]
        budget=int(si["budget"])
        q=q_function(e["normals"])
        vertex=points(e["vertices"])
        pool=points(json.loads(si["pool_sites"]))
        assert all(area(a,b,x)>=0 for x in pool for a,b in zip(vertex,vertex[1:]+vertex[:1],strict=True))
        assert len(set(pool))==len(pool)==int(si["pool"])
        evaluator=FinitePool(pool,q)
        ids=list(combinations(range(len(pool)),budget))
        if budget==2:
            random_generator=random.Random(config["seed"])
        sampled=set(random_generator.sample(ids,min(len(ids),config["random_subsets_per_budget"])))
        feasible={j:score for j in ids if (score:=evaluator.score(j)) is not None}
        assert len(ids)==comb(len(pool),budget)==int(si["tested"])
        assert len(feasible)==int(si["identifiable"])
        assert len(sampled)==int(si["random"]) and len(set(feasible)&sampled)==int(si["random_identifiable"])
        draw_radii=[feasible[j][0] for j in sampled if j in feasible]
        assert si["random_best"]==(str(min(draw_radii)) if draw_radii else "")
        if budget==2:
            assert not feasible and si["optimum"]==""
        else:
            best_box=min(feasible.values(),key=lambda s:s[0])[0]
            assert best_box==F(si["optimum"])==radius[e["name"],budget]
            best_stat=min(v[2] for v in feasible.values())
        draws=[row for row in proofs[e["name"],budget] if row["method"].startswith("random_")]
        assert [points(json.loads(r["points"])) for r in draws]==[tuple(pool[i] for i in j) for j in sorted(sampled)]
        for layout in proofs[e["name"],budget]:
            site=points(json.loads(layout["points"]))
            if all(x in pool for x in site):
                score=feasible.get(tuple(sorted(pool.index(x) for x in site)))
            else:
                score=FinitePool(site,q).score(tuple(range(budget)))
            assert layout["identifiable"]==str(score is not None)
            if score is None:
                continue
            for k,out in zip(("radius","ols_box_radius","ols_variance"),score,strict=True):
                assert F(layout[k])==out
            for key in ("weights","ols_weights"):
                weights=list(map(F,json.loads(layout[key])))
                assert sum(weights)==sum(w*x[0] for w,x in zip(weights,site,strict=True))==sum(w*x[1] for w,x in zip(weights,site,strict=True))==0
                assert sum(w*q(x) for w,x in zip(weights,site,strict=True))==1
                assert sum(map(abs,weights))==score[key=="ols_weights"]
            kw=layout["method"]
            if kw=="analytic_optimum":
                encoded=list(map(F,json.loads(layout["weights"])))
                discrepancies=[sum(w*e for w,e in zip(encoded,signs,strict=True))
                               for signs in product([-1,1],repeat=budget)]
                assert (min(discrepancies),max(discrepancies))==(-score[0],score[0])
                assert score[0]==score[1] and score[2]==best_stat
                box_vertex_count+=len(discrepancies)
            if kw=="finite_variance_optimal":
                assert score[2]==best_stat
            elif kw in ("analytic_optimum","finite_box_optimal"):
                assert score[0]==radius[e["name"],budget]
        total+=len(ids)
    return total,sum(map(len,proofs.values())),witness_number,box_vertex_count


def audit_angles(directory):
    table=rows(directory/"angle_targets.csv")
    assert len(table)==14
    for r in table:
        cosine,sine=F(r["cos"]),F(r["sin"])
        assert cosine*cosine+sine*sine==1
        t=F(r["t"])
        assert sine*(1+t*t)==2*t and cosine*(1+t*t)==1-t*t
        beta=-cosine/4 if r["target"]=="inner_minus_annulus" else sine
        assert F(r["beta"])==beta
        if not sine:
            assert r["gauge_dimension"]=="infinite" and r["unanchored"]=="unbounded"
        else:
            assert int(r["gauge_dimension"])==4
            assert r["unanchored"]==("point" if beta==0 else "unbounded")
            assert F(r["width_radius_three"])==4*abs(beta)/(1+abs(cosine))
            assert F(r["width_radius_four"])==2*abs(beta)
    return len(table)


def verify(directory):
    res=read(directory/"results.json")
    assert digest(directory/"results.json")==RESULT
    if (directory/"status.json").exists():
        s=read(directory/"status.json")
        assert s["state"]=="completed" and s["result_sha256"]==RESULT
    assert digest(HERE/"geometry_reference.py")==res["program_sha256"]
    for name,checksum in res["proof_files_sha256"].items():
        assert digest(directory/name)==checksum
    for name in ("design.json","protocol.md"):
        assert digest(HERE/name)==digest(directory/name)
    config=read(HERE/"design.json")
    a,b=audit_kernel(directory,config)
    f=audit_finite(directory,config)
    population,comparisons,witnesses,vertices=audit_references(directory,config)
    angle=audit_angles(directory)
    count=dict(direction_cases=a,homogeneous_records=b,finite_sampling_cases=f,
               reference_subsets=population,candidate_layout_checks=comparisons,endpoint_witnesses=witnesses,angle_records=angle)
    assert all(res[k]==v for k,v in count.items())
    assert res["controls"]["triangular_lower_radius"]=="4"
    assert res["controls"]["missing_corners_unbounded"]
    audit=dict(verification_status="completed",result_sha256=RESULT,program_sha256=res["program_sha256"],
               theorem_sha256=digest(HERE/"theory.md"),independent_verifier_sha256=digest(Path(__file__)),
               proof_files_sha256=res["proof_files_sha256"],**count,analytic_design_noise_vertices=vertices,
               method="symbolic directional derivatives, augmented raw sampling rank, integer circuits and independent weighted projection",
               experimental_physical_acquisitions=0)
    tmp=directory/"verification.tmp"
    tmp.write_text(json.dumps(audit,indent=2)+"\n")
    tmp.replace(directory/"verification.json")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    verify(parser.parse_args().run)
