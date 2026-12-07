"""Compare a trace and the full five-point contrast on the same certified surfaces."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import curve_envelopes, curvature_certificate, time_limit
from p95_global_curvature import FixedReadings, INNER_SECONDS, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import K, NORMAL, SCALE_NM
from reference_lines import TOL, endpoints, p95
from verify_cross_reference import RESULT_SHA as R73_SHA, read_r72_shape
from verify_exact_segment import basis_at, decode, encode_step, raster, rat, surface_coefficients, to_matrix
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_two_coefficient import RESULT_SHA as R72_SHA
from verify_witness import RESULT_SHA as R62_SHA


RANKS = (7,6)
MIX = (Fraction(7,20),Fraction(13,20))
K_EXACT = rat(K)
QUADRATIC = K_EXACT/(1+K_EXACT**2)
CROSS_TERM = (1-K_EXACT**2)/(1+K_EXACT**2)
CURVATURE_G = abs(2*QUADRATIC/rat(SCALE_NM)**2)
FRACTION_ZERO = Fraction(0)
SIMPLEX = [(Fraction(-1),FRACTION_ZERO,FRACTION_ZERO),
           (FRACTION_ZERO,Fraction(-1),FRACTION_ZERO),(Fraction(1),Fraction(1),Fraction(1))]


def harmonic(x,y):
    return CROSS_TERM*x*y+QUADRATIC*(x*x-y*y)


def simultaneous_five(local):
    center = local[0]
    first,second = (local[1]+local[2])/2,(local[3]+local[4])/2
    intercept = (max(center,first,second)+min(center,first,second))/2
    residual = [center-intercept]+[first-intercept]*2+[second-intercept]*2
    plane = [v-e for v,e in zip(local,residual,strict=True)]
    assert plane[1]+plane[2]==plane[3]+plane[4]==2*plane[0]
    return (first-center,second-center),residual,plane


def halfspaces(rows):
    """Merge duplicate two-dimensional halfspaces without changing the polytope."""
    reduced = {}
    for a,b,h in rows:
        scale = max(abs(a),abs(b))
        if not scale:
            assert h>=0
            continue
        key = (a/scale,b/scale)
        reduced[key] = min(reduced.get(key,h/scale),h/scale)
    return [(*k,h) for k,h in reduced.items()]


def project(rows):
    pos,neg,flat = [],[],[]
    for a,b,g,h in rows:
        if not g:
            flat.append((a,b,h))
        elif g>0:
            pos.append((a/g,b/g,h/g))
        else:
            neg.append((a/-g,b/-g,h/-g))
    pairs = [(a+c,b+d,h+j) for a,b,h in pos for c,d,j in neg]
    return halfspaces(flat+pairs)


def lift(p, rows):
    bounds = [((h-a*p[0]-b*p[1])/q,q) for a,b,q,h in rows if q]
    lo = max(v for v,s in bounds if s<0)
    hi = min(v for v,s in bounds if s>0)
    if lo>hi or any(a*p[0]+b*p[1]>h for a,b,q,h in rows if not q):
        return None
    tau = min(max(FRACTION_ZERO,lo),hi)
    assert all(a*p[0]+b*p[1]+q*tau<=h for a,b,q,h in rows)
    return tau,lo,hi


def point_intersection(first,second):
    a,b,h = first
    c,d,j = second
    det = a*d-b*c
    return ((d*h-b*j)/det,(a*j-c*h)/det) if det else None


def allowed(p,rows):
    return all(a*p[0]+b*p[1]<=h for a,b,h in rows)


def minimum(rows,forms,ranks=RANKS,weight=MIX):
    vertices = {p for a,b in combinations(rows,2) if (p:=point_intersection(a,b)) is not None and allowed(p,rows)}
    assert vertices

    def value(form,p):
        return form[0]+form[1]*p[0]+form[2]*p[1]

    scores = [[value(f,p) for p in vertices] for f in forms]
    cutoff = sorted(min(v) for v in scores)[-max(ranks)]
    keep = [i for i,v in enumerate(scores) if max(v)>=cutoff]
    lines = set()
    for i,j in combinations(keep,2):
        diffs = [a-b for a,b in zip(scores[i],scores[j],strict=True)]
        if min(diffs)>0 or max(diffs)<0:
            continue
        zero,a,b = [x-y for x,y in zip(forms[i],forms[j],strict=True)]
        leading = a or b
        if leading:
            lines.add((a/leading,b/leading,-zero/leading))
    points = set(vertices)
    points.update(p for l,m in combinations(sorted(lines)+rows,2)
                  if (p:=point_intersection(l,m)) is not None and allowed(p,rows))

    def objective(p):
        ranked = sorted(value(forms[i],p) for i in keep)
        return sum(w*ranked[-r] for r,w in zip(ranks,weight,strict=True))

    optimal = min(points,key=lambda p:(objective(p),p))
    return optimal,objective(optimal),{'polygon_vertices':len(vertices),'retained_apertures':keep,
                                       'rank_switch_lines':len(lines),'feasible_tested_points':len(points)}


def controls():
    f = Fraction
    local = [f(0),f(3,10),f(3,10),f(-3,10),f(-3,10)]
    pair,residue,_ = simultaneous_five(local)
    assert sum(pair)==0 and max(map(abs,residue))==f(3,10)>f(1,10)
    corrected = [x+y*f(-3,10) for x,y in zip(local,[0,1,1,-1,-1],strict=True)]
    assert max(map(abs,simultaneous_five(corrected)[1]))==0
    shape = [(f(0),f(1),f(0)),(f(0),f(0),f(1)),(f(1),f(-1),f(-1))]
    point,value,stats = minimum(SIMPLEX,shape,(1,),(f(1),))
    assert point==(f(1,3),f(1,3)) and value==f(1,3)
    obs = [(f(1),f(0),f(1),f(1)),(f(0),f(0),f(-1),f(0))]
    assert project(obs)==[(f(1),f(0),f(1))] and lift((f(1),f(0)),obs)==(0,0,0)
    return {'trace_only_counterexample_linf_nm':.3,'after_harmonic_adjustment_linf_nm':0.,
            'known_interior_rank_minimum':encode_step(value),'rank_control_vertex_count':stats['feasible_tested_points']}


def ref_coordinates(g):
    x = np.r_[g.tx.ravel(),g.zx.ravel()]
    y = np.r_[g.ty.ravel(),g.zy.ravel()]
    line = np.r_[np.tile(np.arange(3),len(g.active)),3+np.repeat(np.arange(2),3)]
    return list(zip(map(rat,x),map(rat,y),line,strict=True))


def read_spline(knots,u,q,y,x,cache=None):
    if cache is None:
        ry,rx = basis_at(knots,float(y)),basis_at(knots,float(x))
    else:
        ry,rx = cache[y],cache[x]
    return sum(a*b*u[i,j] for i,a in ry for j,b in rx)+sum(a*sum(q[i,k]*x**k for k in range(3)) for i,a in ry)


def harmonic_remainders(positions):
    measured = [harmonic(x,y) for x,y,_ in positions]
    along = [y if j<3 else x for x,y,j in positions]
    remainder = [None]*len(positions)
    lines = []
    for j in range(5):
        active = [i for i,(_,_,label) in enumerate(positions) if label==j]
        begin,end = active[0],active[-1]
        slope = (measured[end]-measured[begin])/(along[end]-along[begin])
        constant = measured[begin]-slope*along[begin]
        lines.append((constant,slope))
        for i in active:
            remainder[i] = measured[i]-(constant+slope*along[i])
    return remainder,lines


def load_anchors(root,spline):
    r67 = checked_result(root/'round-67',R67_SHA)
    r72 = checked_result(root/'round-72',R72_SHA)
    r69 = checked_result(root/'round-69',R69_SHA)
    paths = [root/'round-67'/r67['coefficient_witness_file'],root/'round-69'/r69['best_witness_file'],
             root/'round-72'/r72['methods']['two_coefficients']['certificate_npz']]
    planned = [r67['coefficient_witness_sha256'],r72['R69_source_npz_sha256'],r72['methods']['two_coefficients']['certificate_npz_sha256']]
    assert [digest(p) for p in paths]==planned
    knots = [rat(t)/rat(SCALE_NM) for t in spline.knots]
    n = len(knots)-4
    with np.load(paths[0],allow_pickle=False) as z:
        early = (to_matrix(z['readout_coefficients_nm'],(n,n)),
                 to_matrix(z['row_polynomial_coefficients_nm'],(n,3)),to_matrix(z['reference_baseline'],(10,)))
    late_knots,late_u,late_q = read_r72_shape(root,r72)
    assert late_knots==knots
    with np.load(paths[1],allow_pickle=False) as r,np.load(paths[2],allow_pickle=False) as z:
        t = decode(z['exact_radial_multiplier'])
        late = late_u,late_q,t*to_matrix(r['reference_baseline'],(10,))
        p72 = z['p95_nm'].tolist()
    return knots,[early,late],planned,p72


class Readouts:
    def __init__(self, root, fixed, spline):
        self.fixed = fixed
        self.knots,self.anchors,self.hashes,self.p72 = load_anchors(root,spline)
        self.norm = [rat(x) for x in NORMAL]
        self.basis = {x:basis_at(self.knots,float(x)) for x in self.norm}
        self.native = [self.basis[x] for x in self.norm]
        positions = ref_coordinates(fixed.geometry)
        self.g_remainder,self.g_lines = harmonic_remainders(positions)
        self.g_raster = np.array([float(harmonic(x,y)) for y in self.norm for x in self.norm])
        self.g_depth = fixed.aperture@self.g_raster
        assert np.max(abs(self.g_depth))<TOL
        self.g_bounds = [max(map(abs,self.g_remainder[:696])),max(map(abs,self.g_remainder[696:]))]
        env = curve_envelopes(self.knots)
        self.curve = [[max(v) for v in env]]
        self.errors = list(map(rat,fixed.error))
        self.native_anchor = []
        self.reference_anchor = []
        self.margin = [[rat(EPS[k])-max(map(abs,self.errors[a:b])) for k,a,b in ((1,N*N,N*N+696),(2,N*N+696,N*N+702))]]
        all_scores = [fixed.truth]
        for u,q,ref in self.anchors:
            raw = raster(u,self.native)
            assert all(abs(e-z)<=rat(EPS[0]) for e,z in zip(self.errors[:N*N],raw,strict=True))
            actual = []
            for x,y,j in positions:
                z = read_spline(self.knots,u,q,y,x)+ref[2*j]+(y if j<3 else x)*ref[2*j+1]
                actual.append(z)
            allowances = []
            for kind,a,b in ((1,0,696),(2,696,702)):
                err = [abs(self.errors[N*N+i]-actual[i]) for i in range(a,b)]
                allowances.append(rat(EPS[kind])-max(err))
            assert min(allowances)>0
            cert = curvature_certificate(self.knots,surface_coefficients(self.knots,u,q),env,fixed)
            assert cert['full_continuous_curvature_pass']
            self.curve.append([rat(nextafter(v,inf)) for v in cert['continuous_curvature_upper_nm_inverse']])
            self.margin.append(allowances)
            self.native_anchor.append(raw)
            self.reference_anchor.append(actual)
            all_scores.append(endpoints(self.height(raw,q,0).reshape(N,N))[0].ravel())
        self.depths = np.asarray(all_scores)
        np.testing.assert_allclose(p95(self.depths[-1].reshape(2,4,27)),self.p72,atol=TOL,rtol=0)

    def height(self, raw, q, tau):
        poly = np.array([[float(sum(v*q[i,j] for i,v in row)) for j in range(3)] for row in self.native])
        known = np.asarray(raw,dtype=float)+(poly@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()
        return self.fixed.base+known+float(tau)*self.g_raster

    def physical_rows(self):
        rows = [(a,b,FRACTION_ZERO,h) for a,b,h in SIMPLEX]
        for axis,c in enumerate(self.fixed.caps):
            anchor,a,b = [v[axis] for v in self.curve]
            rows.extend((a-anchor,b-anchor,s*CURVATURE_G,rat(c)-anchor) for s in (-1,1))
        for kind in range(2):
            anchor,a,b = [v[kind] for v in self.margin]
            rows.extend((anchor-a,anchor-b,s*self.g_bounds[kind],anchor) for s in (-1,1))
        return rows

    def local(self,sites):
        s = [(self.norm[x],self.norm[y]) for y,x in sites]
        perturbations = [[read_spline(self.knots,u,q,y,x,self.basis) for x,y in s] for u,q,_ in self.anchors]
        perturbations.append([harmonic(x,y) for x,y in s])
        forms = np.array([simultaneous_five(v)[0] for v in perturbations],dtype=object)
        assert forms[2,0]==-forms[2,1] and forms[2,0]!=0
        return perturbations,forms

    def validate(self,xy,tau,local,w,total_required):
        a,b = xy
        raw = [a*x+b*y for x,y in zip(*self.native_anchor,strict=True)]
        errors = [abs(e-x) for e,x in zip(self.errors[:N*N],raw,strict=True)]
        assert max(errors)<=rat(EPS[0])
        original_ref = [abs(e-a*x-b*y-tau*g) for e,x,y,g in zip(self.errors[N*N:],*self.reference_anchor,self.g_remainder,strict=True)]
        maxima = [max(original_ref[:696]),max(original_ref[696:])]
        assert all(v<=rat(cap) for v,cap in zip(maxima,EPS[1:],strict=True))
        curvature = [(1-a-b)*c+a*x+b*y+abs(tau)*CURVATURE_G for c,x,y in zip(*self.curve,strict=True)]
        assert all(v<=rat(cap) for v,cap in zip(curvature,self.fixed.caps,strict=True))
        samples = [a*x+b*y+tau*g for x,y,g in zip(*local,strict=True)]
        contrasts,residue,plane = simultaneous_five(samples)
        discrepancy = max(map(abs,residue))
        if total_required:
            assert discrepancy<=w
        else:
            assert abs(sum(contrasts)/2)<=2*w
        q = a*self.anchors[0][1]+b*self.anchors[1][1]
        image = self.height(raw,q,tau)
        depths = endpoints(image.reshape(N,N))[0]
        mix = (1-float(a)-float(b))*self.depths[0]+float(a)*self.depths[1]+float(b)*self.depths[2]
        np.testing.assert_allclose(depths.ravel(),mix,atol=TOL,rtol=0)
        target = p95(depths)
        return depths,{'p95_nm':target.tolist(),'verified_native_readouts':len(errors),
                       'maximum_native_error_nm':float(max(errors)),'maximum_original_reference_error_nm':[float(x) for x in maxima],
                       'maximum_native_error_shift_nm':float(max(map(abs,raw))),
                       'whole_field_curvature_upper_nm_inverse':[float(x) for x in curvature],
                       'exact_five_point_contrasts_nm':[encode_step(v) for v in contrasts],
                       'exact_five_point_compensating_plane_samples_nm':[encode_step(v) for v in plane],
                       'exact_five_point_remaining_difference_nm':[encode_step(v) for v in residue],
                       'whole_five_linf_discrepancy_nm':float(discrepancy),'all_five_compatible':discrepancy<=w}


def compatible_rows(physical,forms,w,full):
    x,y = forms.T
    directions = [x,y,x-y] if full else [(x+y)/2]
    rows = list(physical)
    for row in directions:
        rows.extend((*tuple(s*c for c in row),2*w) for s in (-1,1))
    return rows


def encode_rows(rows):
    return [[encode_step(v) for v in row] for row in rows]


def evaluate_case(read,local,geometry,w,forms,arrays,key):
    data = {}
    physical = read.physical_rows()
    for label,full in (('trace',False),('all_five',True)):
        constraints = compatible_rows(physical,geometry,w,full)
        polygon = project(constraints)
        point,score,counts = minimum(polygon,forms)
        lifted = lift(point,constraints)
        assert lifted is not None
        z,lo,hi = lifted
        depths,verified = read.validate(point,z,local,w,full)
        actual = verified['p95_nm'][1]
        np.testing.assert_allclose(actual,float(score),atol=TOL,rtol=0)
        arrays[f'{key}_{label}_depth_nm'] = depths
        data[label] = {'point_weights_H0_R67_R72': [encode_step(1-sum(point)),*map(encode_step,point)],
                       'harmonic_parameter_nm':encode_step(z),'harmonic_interval_nm':[encode_step(v) for v in (lo,hi)],
                       'rank_minimum_from_affine_scores_nm':float(score),'rank_minimum_exact_from_binary_scores':encode_step(score),
                       'rank_status':'exact_polygon_arrangement','rank_details':counts,
                       'projected_halfspaces':encode_rows(polygon),'full_3_variable_rows':encode_rows(constraints),
                       **verified}
        if not full:
            witness_full = lift(point,compatible_rows(physical,geometry,w,True))
            data[label]['full_five_lift_at_trace_optimum'] = None if witness_full is None else [encode_step(v) for v in witness_full]
    delta = data['all_five']['rank_minimum_from_affine_scores_nm']-data['trace']['rank_minimum_from_affine_scores_nm']
    assert delta>=-TOL
    return {'per_point_compatibility_halfwidth_nm':float(w),'compared_methods':data,'full_minus_trace_minimum_nm':delta}


def run(parent,r73,output,base):
    root = parent.parent
    original = FixedReadings(checked_result(root/'round-62',R62_SHA))
    spline = SplineDesign(original)
    read = Readouts(root,original,spline)
    template = np.array([[rat(x) for x in row] for row in read.depths[:,108:]],dtype=object)
    forms = list(zip(template[0],template[1]-template[0],template[2]-template[0],strict=True))
    sizes = {'anchor_hashes_R67_R69_R72':read.hashes,
             'anchor_p95_H0_R67_R72_nm':[p95(v.reshape(2,4,27)).tolist() for v in read.depths],
             'reference_gauge_remainders_absolute_nm_per_nm':[float(v) for v in read.g_bounds],
             'harmonic_curvature_absolute_nm_inverse_per_nm':float(CURVATURE_G),
             'reference_gauge_secants':encode_rows(read.g_lines),
             'anchor_curvature_upper_nm_inverse':[[float(x) for x in a] for a in read.curve],
             'anchor_original_reference_margins_nm':[[float(x) for x in a] for a in read.margin]}
    result, arrays = {},{}
    for label,v in r73['methods'].items():
        sites = v['native_sites_yx']
        local,geometry = read.local(sites)
        assert float(sum(geometry[1])/2)==v['R72_minus_analytic_new_cross_nm']
        result[label] = {'native_sites_yx':sites,'original_R73_robust_joint_lower_nm':v['robust_joint_lower_nm'],
                         'two_contrast_coefficients_R67_R72_G':encode_rows(geometry)}
        for condition,w in (('nominal',rat(EPS[1])),('any_allowed_new_error',2*rat(EPS[1]))):
            case = evaluate_case(read,local,geometry,w,forms,arrays,f'{label}_{condition}')
            result[label][condition] = case
            witness = case['compared_methods']['all_five']
            actual = witness['p95_nm'][1]
            assert actual>=v['robust_joint_lower_nm']-TOL
            case['full_model_minimum_bracket_by_verified_five_point_witness_nm'] = [
                v['robust_joint_lower_nm'],nextafter(actual+TOL,inf)]
            if actual+TOL<0:
                r69 = checked_result(root/'round-69',R69_SHA)
                assert witness['maximum_native_error_shift_nm']>=r69['R66_required_shift_lower_nm']-TOL
            print(json.dumps({'layout':label,'error_case':condition,'full_five_replayed_p95_nm':actual,
                              'full_minus_trace_minimum_nm':case['full_minus_trace_minimum_nm']}),flush=True)
            atomic_json(output/'checkpoint.json',{**base,'stage':'running_layouts','methods':result,**sizes})
    path = output/'full-cross-witnesses.npz'
    np.savez_compressed(path,anchor_depths_nm=read.depths,**arrays)
    return {**sizes,'methods':result,'scientific_scope':'restricted_certified_convex_hull_plus_harmonic_mode',
            'new_real_measurements':0,'simulated_new_points_per_layout':5,
            'old_support_R73_sha256':r73['conditional_support_sha256'],'original_first_fold_outer_nm':r73['first_fold_inherited_outer_nm'],
            'endpoint_archive':path.name,'endpoint_archive_sha256':digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    old = checked_result(args.parent,R73_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R73_SHA and old['actual_new_measurements']==0
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R73_SHA,'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'source_archive_sha256':old['source_archive_sha256'],
            'original_readouts':old['original_readouts'],'controls':controls(),'fixed_budget_seconds':INNER_SECONDS}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,INNER_SECONDS)
    try:
        result = run(args.parent,old,args.output,base)
        result['certification_status']='completed'
    except TimeoutError:
        result={'certification_status':'budget_exhausted','new_real_measurements':0}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**result,'elapsed_seconds':time.monotonic()-started,
                'checkpoint_sha256':digest(args.output/'checkpoint.json')})
    print(json.dumps({'certification_status':result['certification_status']}),flush=True)


if __name__=='__main__':
    main()
