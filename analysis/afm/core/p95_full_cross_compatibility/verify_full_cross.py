"""Replay R74 geometry, rank switches, and the original readouts from archived surfaces."""

import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from math import inf, nextafter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import curve_envelopes
from p95_global_curvature import FixedReadings, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import K, NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_cross_reference import RESULT_SHA as R73_SHA, read_r72_shape
from verify_exact_segment import (basis_at, check_curvature, decode, raster, rat,
                                  surface_coefficients, to_matrix)
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_two_coefficient import RESULT_SHA as R72_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = '3b748c2fe63f7fb65d8a28d0b3ea6d8a581665b13d2f588695448308201acc18'
EPS_NATIVE = rat(EPS[0])
EPS_REFERENCE = rat(EPS[1])
KAPPA = rat(K)


def harmonic(x,y):
    z = x-KAPPA*y
    return z*y + KAPPA*z*z/(1+KAPPA*KAPPA)


def observe(knots,u,q,x,y):
    wy,wx = basis_at(knots,float(y)),basis_at(knots,float(x))
    return sum(a*b*u[i,j] for i,a in wy for j,b in wx)+sum(a*sum(q[i,j]*x**j for j in range(3)) for i,a in wy)


def old_reference_geometry(fixed):
    g = fixed.geometry
    xs = np.r_[g.tx.ravel(),g.zx.ravel()]
    ys = np.r_[g.ty.ravel(),g.zy.ravel()]
    line = [i%3 for i in range(696)]+[3]*3+[4]*3
    pts = [(rat(x),rat(y),j) for x,y,j in zip(xs,ys,line,strict=True)]
    values = [harmonic(x,y) for x,y,j in pts]
    offset = [y if i<3 else x for x,y,i in pts]
    fits = []
    for j in range(5):
        idx = [i for i,k in enumerate(line) if k==j]
        first,last = idx[0],idx[-1]
        rise = values[last]-values[first]
        span = offset[last]-offset[first]
        fits.append((values[first]-rise*offset[first]/span,rise/span))
    rem = [v-fits[j][0]-fits[j][1]*t for v,t,j in zip(values,offset,line,strict=True)]
    return pts,fits,rem


def replay_curve_sources(root,fixed):
    r67 = checked_result(root/'round-67',R67_SHA)
    r69 = checked_result(root/'round-69',R69_SHA)
    r72 = checked_result(root/'round-72',R72_SHA)
    cert = r72['methods']['two_coefficients']['certificate_npz']
    paths = [root/'round-67'/r67['coefficient_witness_file'],root/'round-69'/r69['best_witness_file'],root/'round-72'/cert]
    fingerprints = list(map(digest,paths))
    assert fingerprints == [r67['coefficient_witness_sha256'],r72['R69_source_npz_sha256'],
                            r72['methods']['two_coefficients']['certificate_npz_sha256']]
    spline = SplineDesign(fixed)
    knots = [rat(v)/rat(SCALE_NM) for v in spline.knots]
    n = len(knots)-4
    with np.load(paths[0],allow_pickle=False) as z:
        np.testing.assert_array_equal(z['knots_nm'],spline.knots)
        early = (to_matrix(z['readout_coefficients_nm'],(n,n)),to_matrix(z['row_polynomial_coefficients_nm'],(n,3)),
                 to_matrix(z['reference_baseline'],(10,)))
    late_knots,late_u,late_q = read_r72_shape(root,r72)
    assert late_knots==knots
    with np.load(paths[1],allow_pickle=False) as q,np.load(paths[2],allow_pickle=False) as r:
        late = late_u,late_q,decode(r['exact_radial_multiplier'])*to_matrix(q['reference_baseline'],(10,))
    return knots,[early,late],fingerprints


def merged_limits(rows):
    normalized = {}
    for a,b,c in rows:
        norm = max(abs(a),abs(b))
        if norm == 0:
            assert c>=0
            continue
        key = (a/norm,b/norm)
        h = c/norm
        normalized[key] = min(normalized.get(key,h),h)
    return {(*k,v) for k,v in normalized.items()}


def projected_rows(rows):
    kept = [(a,b,h) for a,b,t,h in rows if t==0]
    for x,y in combinations(rows,2):
        if x[2]*y[2]>=0:
            continue
        a,b,t,h = x
        c,d,s,k = y
        kept.append((abs(s)*a+abs(t)*c,abs(s)*b+abs(t)*d,abs(s)*h+abs(t)*k))
    return merged_limits(kept)


def interval_at(point,rows):
    pairs = [(t,h-a*point[0]-b*point[1]) for a,b,t,h in rows]
    if any(not t and d<0 for t,d in pairs):
        return None
    lo = max(d/t for t,d in pairs if t<0)
    hi = min(d/t for t,d in pairs if t>0)
    return None if lo>hi else (lo,hi)


def line_vertex(l,m):
    a,b,h = l
    c,d,k = m
    det = a*d-b*c
    return ((h*d-k*b)/det,(a*k-h*c)/det) if det else None


def verify_rank(poly,forms,reported):
    def is_in(p):
        return p is not None and all(a*p[0]+b*p[1]<=h for a,b,h in poly)

    def at(f,p):
        return f[0]+p[0]*f[1]+p[1]*f[2]

    vertices = {pt for l,m in combinations(sorted(poly),2) if is_in(pt:=line_vertex(l,m))}
    table = [[at(f,p) for p in vertices] for f in forms]
    cutoff = sorted(min(v) for v in table)[-7]
    kept = [i for i,v in enumerate(table) if max(v)>=cutoff]
    lines = set()
    for i,j in combinations(kept,2):
        d,u,v = [a-b for a,b in zip(forms[i],forms[j],strict=True)]
        if (u or v) and min(at((d,u,v),p) for p in vertices)<=0<=max(at((d,u,v),p) for p in vertices):
            pivot = u if u else v
            lines.add((u/pivot,v/pivot,-d/pivot))
    pts = set(vertices)
    pts.update(p for l,m in combinations(sorted(lines)+sorted(poly),2) if is_in(p:=line_vertex(l,m)))

    def score(p):
        values = sorted(at(forms[i],p) for i in kept)
        return (7*values[-7]+13*values[-6])/20

    assert reported['rank_details']=={'polygon_vertices':len(vertices),'retained_apertures':kept,
                                      'rank_switch_lines':len(lines),'feasible_tested_points':len(pts)}
    optimum = min(map(score,pts))
    at_min = {p for p in pts if score(p)==optimum}
    point = tuple(decode(x) for x in reported['point_weights_H0_R67_R72'][1:])
    assert point in at_min and point==min(at_min)
    assert decode(reported['point_weights_H0_R67_R72'][0])==1-sum(point)
    assert optimum==decode(reported['rank_minimum_exact_from_binary_scores'])
    return point,len(at_min),float(optimum)


def independent_replay(root,run,result,r73):
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    knots,anchors,hashes = replay_curve_sources(root,fixed)
    assert hashes==result['anchor_hashes_R67_R69_R72']
    x = list(map(rat,NORMAL))
    basis = [basis_at(knots,float(t)) for t in x]
    g = np.array([float(harmonic(xx,yy)) for yy in x for xx in x])
    assert np.max(abs(fixed.aperture@g))<TOL
    positions,secants,remain = old_reference_geometry(fixed)
    assert [[decode(v) for v in row] for row in result['reference_gauge_secants']]==[list(v) for v in secants]
    miss = [max(map(abs,remain[:696])),max(map(abs,remain[696:]))]
    assert list(map(float,miss))==result['reference_gauge_remainders_absolute_nm_per_nm']
    curv_g = abs(2*KAPPA/(1+KAPPA**2)/rat(SCALE_NM)**2)
    assert float(curv_g)==result['harmonic_curvature_absolute_nm_inverse_per_nm']
    stress = list(map(rat,fixed.error))
    raw = []
    ref = []
    margins = [[EPS_REFERENCE-max(map(abs,stress[N*N:N*N+696])),EPS_REFERENCE-max(map(abs,stress[N*N+696:]))]]
    curvature = [[max(v) for v in curve_envelopes(knots)]]
    for u,q,noise in anchors:
        v = raster(u,basis)
        assert max(abs(e-b) for e,b in zip(stress[:N*N],v,strict=True))<=EPS_NATIVE
        raw.append(v)
        r = [observe(knots,u,q,x,y)+noise[2*i]+(y if i<3 else x)*noise[2*i+1] for x,y,i in positions]
        ref.append(r)
        dif = [abs(a-b) for a,b in zip(stress[N*N:],r,strict=True)]
        margins.append([EPS_REFERENCE-max(dif[:696]),EPS_REFERENCE-max(dif[696:])])
        bounds = check_curvature(knots,surface_coefficients(knots,u,q),fixed.caps)
        curvature.append([rat(nextafter(v,inf)) for v in bounds])
    np.testing.assert_array_equal(np.asarray(curvature,dtype=float),result['anchor_curvature_upper_nm_inverse'])
    np.testing.assert_array_equal(np.asarray(margins,dtype=float),result['anchor_original_reference_margins_nm'])
    file = run/result['endpoint_archive']
    assert digest(file)==result['endpoint_archive_sha256']
    proof = {}
    with np.load(file,allow_pickle=False) as z:
        unit = z['anchor_depths_nm']
        assert unit.shape==(3,216)
        np.testing.assert_allclose(unit[0],fixed.truth,atol=TOL,rtol=0)
        for i,((_,q,_),native) in enumerate(zip(anchors,raw,strict=True)):
            row = np.array([[float(sum(w*q[j,k] for j,w in v)) for k in range(3)] for v in basis])
            height = fixed.base+np.asarray(native,dtype=float)+(row@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()
            np.testing.assert_allclose(unit[i+1],endpoints(height.reshape(N,N))[0].ravel(),atol=TOL,rtol=0)
        for i,p in enumerate(unit):
            np.testing.assert_allclose(p95(p.reshape(2,4,27)),result['anchor_p95_H0_R67_R72_nm'][i],atol=TOL,rtol=0)
        columns = [list(map(rat,v[108:])) for v in unit]
        forms = [(a,b-a,c-a) for a,b,c in zip(*columns,strict=True)]
        for layout,cases in result['methods'].items():
            sites = [(x[col],x[row]) for row,col in cases['native_sites_yx']]
            assert cases['native_sites_yx']==r73['methods'][layout]['native_sites_yx']
            local = [[observe(knots,u,q,x,y) for x,y in sites] for u,q,r in anchors]
            local.append([harmonic(x,y) for x,y in sites])
            contrasts = [((v[1]+v[2])/2-v[0],(v[3]+v[4])/2-v[0]) for v in local]
            assert [list(x) for x in contrasts]==[[decode(v) for v in row] for row in cases['two_contrast_coefficients_R67_R72_G']]
            assert contrasts[-1][0]==-contrasts[-1][1]!=0
            proof[layout]={}
            for condition in ('nominal','any_allowed_new_error'):
                data=cases[condition]
                w = EPS_REFERENCE*(1 if condition=='nominal' else 2)
                assert float(w)==data['per_point_compatibility_halfwidth_nm']
                found={}
                for mode,record in data['compared_methods'].items():
                    rows=[tuple(map(decode,r)) for r in record['full_3_variable_rows']]
                    expected = [(Fraction(-1),Fraction(0),Fraction(0),Fraction(0)),
                                (Fraction(0),Fraction(-1),Fraction(0),Fraction(0)),
                                (Fraction(1),Fraction(1),Fraction(0),Fraction(1))]
                    for col,c in enumerate(fixed.caps):
                        h0,h1,h2 = [r[col] for r in curvature]
                        expected.extend((h1-h0,h2-h0,s*curv_g,rat(c)-h0) for s in (-1,1))
                    for col in range(2):
                        m0,m1,m2 = [r[col] for r in margins]
                        expected.extend((m0-m1,m0-m2,s*miss[col],m0) for s in (-1,1))
                    functionals = ((1,0),(0,1),(1,-1)) if mode=='all_five' else ((Fraction(1,2),Fraction(1,2)),)
                    for fa,fb in functionals:
                        expected.extend((*tuple(s*(fa*a+fb*b) for a,b in contrasts),2*w) for s in (-1,1))
                    assert rows==expected
                    poly = projected_rows(rows)
                    assert poly=={tuple(map(decode,r)) for r in record['projected_halfspaces']}
                    point,multiplicity,approx = verify_rank(poly,forms,record)
                    a,b = point
                    span = interval_at(point,rows)
                    tau = decode(record['harmonic_parameter_nm'])
                    assert list(span)==list(map(decode,record['harmonic_interval_nm']))
                    assert span[0]<=tau<=span[1]
                    d = [a*i+b*j for i,j in zip(*raw,strict=True)]
                    old_errors = [abs(e-v) for e,v in zip(stress[:N*N],d,strict=True)]
                    assert len(d)==record['verified_native_readouts']==65536 and max(old_errors)<=EPS_NATIVE
                    assert float(max(old_errors))==record['maximum_native_error_nm']
                    old_refs = [abs(e-a*i-b*j-tau*r) for e,i,j,r in zip(stress[N*N:],*ref,remain,strict=True)]
                    ref_max = [max(old_refs[:696]),max(old_refs[696:])]
                    assert max(ref_max)<=EPS_REFERENCE
                    assert list(map(float,ref_max))==record['maximum_original_reference_error_nm']
                    c = [(1-a-b)*x+a*y+b*z+abs(tau)*curv_g for x,y,z in zip(*curvature,strict=True)]
                    assert all(v<=rat(h) for v,h in zip(c,fixed.caps,strict=True))
                    assert list(map(float,c))==record['whole_field_curvature_upper_nm_inverse']
                    h = [a*x+b*y+tau*z for x,y,z in zip(*local,strict=True)]
                    err = list(map(decode,record['exact_five_point_remaining_difference_nm']))
                    plane = list(map(decode,record['exact_five_point_compensating_plane_samples_nm']))
                    assert all(x==y+z for x,y,z in zip(h,err,plane,strict=True))
                    assert plane[1]+plane[2]==plane[3]+plane[4]==2*plane[0]
                    arm = [(h[1]+h[2])/2-h[0],(h[3]+h[4])/2-h[0]]
                    assert arm==list(map(decode,record['exact_five_point_contrasts_nm']))
                    width = (max(0,*arm)-min(0,*arm))/2
                    assert width==max(map(abs,err))
                    assert float(width)==record['whole_five_linf_discrepancy_nm']
                    assert (width<=w)==record['all_five_compatible']
                    if mode=='all_five':
                        assert width<=w
                    else:
                        assert abs(sum(arm)/2)<=2*w
                    q=a*anchors[0][1]+b*anchors[1][1]
                    per_row=np.array([[float(sum(w*q[i,k] for i,w in v)) for k in range(3)] for v in basis])
                    surface=fixed.base+np.asarray(d,dtype=float)+(per_row@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()+float(tau)*g
                    depths=endpoints(surface.reshape(N,N))[0]
                    np.testing.assert_allclose(depths,z[f'{layout}_{condition}_{mode}_depth_nm'],atol=TOL,rtol=0)
                    score=np.sort(depths.reshape(2,108),axis=1)[:,-7:-5]@[.35,.65]
                    np.testing.assert_allclose(score,record['p95_nm'],atol=TOL,rtol=0)
                    np.testing.assert_allclose(score[1],approx,atol=TOL,rtol=0)
                    found[mode]={'p95_nm':score.tolist(),'tau_nm':float(tau),'tie_vertices_at_minimum':multiplicity,
                                 'rank_minimum_nm':approx,'max_five_raw_difference_nm':float(width),'point':point}
                a,b=found['trace'].pop('point')
                found['all_five'].pop('point')
                lifted=interval_at((a,b),[tuple(map(decode,r)) for r in data['compared_methods']['all_five']['full_3_variable_rows']])
                sz=list(map(decode,data['compared_methods']['trace']['full_five_lift_at_trace_optimum']))
                assert min(max(0,lifted[0]),lifted[1])==sz[0] and list(lifted)==sz[1:]
                assert found['all_five']['rank_minimum_nm']==found['trace']['rank_minimum_nm']
                assert data['full_minus_trace_minimum_nm']==0.0
                proof[layout][condition]=found
    return proof


def verify(run,archive):
    r=checked_result(run,RESULT_SHA)
    own=Path(__file__).with_name('p95_full_cross_compatibility.py')
    source=digest(archive)
    assert source==r['source_archive_sha256'] and digest(own)==r['program_sha256']
    assert digest(own.with_name('protocol.md'))==digest(run/'protocol.md')==r['protocol_sha256']
    assert digest(own.with_name('theory.md'))==r['theory_sha256']
    cp=run/'checkpoint.json'
    assert digest(cp)==r['checkpoint_sha256']
    assert json.loads(cp.read_text())['methods']==r['methods'] and r['certification_status']=='completed'
    root=run.parent
    r73=checked_result(root/'round-73',R73_SHA)
    assert json.loads((root/'round-73'/'archive_receipt.json').read_text())['results_sha256']==r['parent_result_sha256']==R73_SHA
    assert r['old_support_R73_sha256']==r73['conditional_support_sha256']
    assert r['original_readouts']==r73['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    checked_result(root/'round-39',R39_SHA)
    checked_result(root/'round-55',R55_SHA)
    table=root/'round-39'/'nested_curvature_sources.csv'
    assert digest(table)==R39_SOURCES_SHA
    with table.open(newline='') as s:
        records=list(csv.DictReader(s))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as s:
        replays=list(csv.DictReader(s))
    assert len(records)==len({p['scan'] for p in records})==18 and len(replays)==4
    assert {p['scan']:p['sensor_forward_id'] for p in records if float(p['size_um'])==1}==SOURCES
    assert {p['original_acquisition']:p['sensor_forward'] for p in replays}==SOURCES
    box=linprog([0,0,0,1],A_ub=[[1,0,0,-1],[-1,0,0,-1],[1,1,0,-1],[-1,-1,0,-1],
                 [1,-1,0,-1],[-1,1,0,-1],[1,0,1,-1],[-1,0,-1,-1],[1,0,-1,-1],[-1,0,1,-1]],
                b_ub=[0,0,.3,-.3,.3,-.3,-.3,.3,-.3,.3],bounds=[(None,None)]*3+[(0,None)],method='highs')
    assert box.success and abs(box.fun-r['controls']['trace_only_counterexample_linf_nm'])<TOL
    proof=independent_replay(root,run,r,r73)
    return {'result_sha256':RESULT_SHA,'program_sha256':digest(own),'verifier_sha256':digest(Path(__file__)),
            'source_archive_sha256':source,'protocol_sha256':r['protocol_sha256'],'theory_sha256':r['theory_sha256'],
            'checkpoint_sha256':r['checkpoint_sha256'],'endpoint_npz_sha256':r['endpoint_archive_sha256'],
            'real_registered_R39':len(records),'previous_R55_replays':len(replays),'new_real_measurements':0,
            'verified_methods':proof}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
