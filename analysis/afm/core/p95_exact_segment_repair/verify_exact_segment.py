"""Replay R71 using direct rational tensor evaluations and box intersections."""

import argparse
import csv
from fractions import Fraction
from functools import cache
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import curve_envelopes
from p95_global_curvature import FixedReadings, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = 'aba6ca4ba38277eba7e013972296da6e8e57a8ad9f2362750596d329d67a6bbc'


def rat(value):
    return Fraction(float(value))


def decode(parts):
    return Fraction(*map(int, parts))


def basis_at(knots, value):
    x = rat(value)
    if x == knots[-1]:
        return [(len(knots)-5, Fraction(1))]

    @cache
    def b(i, degree):
        if degree == 0:
            return Fraction(knots[i] <= x < knots[i+1])
        l, r = knots[i+degree]-knots[i], knots[i+degree+1]-knots[i+1]
        left = (x-knots[i]) * b(i, degree-1) / l if l else 0
        right = (knots[i+degree+1]-x) * b(i+1, degree-1) / r if r else 0
        return left + right

    row = [(i, b(i, 3)) for i in range(len(knots)-4) if knots[i] <= x < knots[i+4]]
    row = [(i, w) for i, w in row if w]
    assert sum(w for _, w in row) == 1 and min(w for _, w in row) > 0
    return row


def raster(array, native):
    partial = [[sum(w*array[y, x] for x, w in rx) for y in range(array.shape[0])] for rx in native]
    return [sum(w*column[y] for y, w in ry) for ry in native for column in partial]


def check_segments(result, fields, stress, native, candidate):
    count = len(stress)
    eps = rat(EPS[0])
    boxes = [(rat(e)-eps, rat(e)+eps) for e in stress]
    invalid = {i for i, (b, (lo, hi)) in enumerate(zip(fields['R69'], boxes, strict=True)) if not lo <= b <= hi}
    assert len(invalid) == 301
    excursion = max(max(fields['R69'][i]-boxes[i][1], boxes[i][0]-fields['R69'][i]) for i in invalid)
    assert float(excursion) == result['exact_candidate_native_excess_nm']
    zero = [Fraction(0)] * count
    starts = {'R67': fields['R67'], 'analytic': zero, 'midpoint': [a/2 for a in fields['R67']]}
    discovered = {}
    for label, a in starts.items():
        ratios = []
        for i, (lo, hi) in enumerate(boxes):
            assert lo <= a[i] <= hi
            if i in invalid:
                b = fields['R69'][i]
                edge = hi if b > hi else lo
                ratios.append(((edge-a[i])/(b-a[i]), i))
        t = min([Fraction(1)] + [v for v, _ in ratios])
        blockers = [i for z, i in ratios if z == 0]
        saved = result[f'{label}_to_R69']
        assert t == decode(saved['maximum_step']) and float(t) == saved['fraction']
        assert blockers == saved['same_side_blocked_pixels']
        assert sorted(invalid) == saved['candidate_violating_pixels']
        assert [i for z, i in ratios if z == t] == saved['limiting_pixels']
        discovered[label] = (t, blockers)
    selected_step, common = discovered['midpoint']
    assert common == sorted(set(discovered['R67'][1]) & set(discovered['analytic'][1]))
    errors, edge_distance = [], []
    for a, b, (lo, hi), e in zip(starts['midpoint'], fields['R69'], boxes, stress, strict=True):
        value = a + selected_step*(b-a)
        errors.append(abs(rat(e)-value))
        edge_distance.append(min(value-lo, hi-value))
    assert min(edge_distance) >= 0 and min(edge_distance) == decode(result['exact_minimum_native_slack_nm'])
    assert float(max(errors)) == result['maximum_native_readout_error_nm']
    homogeneous = [i for i in invalid if abs(rat(stress[i])) == eps and i in discovered['analytic'][1]]
    touched = {(y, x) for i in homogeneous for y, _ in native[i//N] for x, _ in native[i%N]}
    return {'exact_candidate_violations': len(invalid), 'exact_maximum_excess_nm': float(excursion),
            'max_native_error_nm': float(max(errors)), 'native_readouts_replayed': count,
            'blocked_by_anchor_counts': {k: len(v[1]) for k,v in discovered.items()},
            'common_blocking_original_indices': common,
            'wrong_side_at_saturated_analytic_indices': sorted(homogeneous),
            'maximum_coeff_at_analytic_blocked_support_nm': float(max((abs(candidate[i,j]) for i,j in touched), default=0)),
            'minimal_step_origin': encode_step(selected_step)}


def encode_step(step):
    return [str(step.numerator), str(step.denominator)]


def to_matrix(arr, shape):
    return np.array([rat(v) for v in arr.ravel()], dtype=object).reshape(shape)


def surface_coefficients(knots, raw, q):
    poly = []
    for j in range(raw.shape[1]):
        t = knots[j+1:j+4]
        poly.append([Fraction(1), sum(t)/3, sum(t[a]*t[b] for a,b in ((0,1),(0,2),(1,2)))/3])
    return raw + q @ np.transpose(np.asarray(poly, dtype=object))


def check_reference(knots, raw, q, baseline, fixed):
    g = fixed.geometry
    x = np.r_[g.tx.ravel(), g.zx.ravel()]
    y = np.r_[g.ty.ravel(), g.zy.ravel()]
    index = list(np.tile(np.arange(3), len(g.active))) + [3, 3, 3, 4, 4, 4]
    maximum = [Fraction(0), Fraction(0)]
    for px, py, i, e in zip(x, y, index, fixed.error[N*N:], strict=True):
        xx, yy = basis_at(knots, px), basis_at(knots, py)
        physical = sum(w*v*raw[a,b] for a,w in yy for b,v in xx)
        physical += sum(w*sum(q[a,j]*rat(px)**j for j in range(3)) for a,w in yy)
        physical += baseline[i*2] + rat(py if i < 3 else px)*baseline[i*2+1]
        kind = int(i >= 3)
        maximum[kind] = max(maximum[kind], abs(rat(e)-physical))
    return [float(x) for x in maximum]


def check_curvature(knots, coeff, caps):
    physical = [k*rat(SCALE_NM) for k in knots]
    caps = [rat(c) for c in caps]
    env = curve_envelopes(knots)
    summaries = []
    for axis, img in enumerate((coeff, coeff.T)):
        out = np.empty((len(img), len(img)-2), dtype=object)
        for row, line in zip(out, img, strict=True):
            for i, (u,v,w) in enumerate(zip(line[:-2], line[1:-1], line[2:], strict=True)):
                left = (v-u)/(physical[i+4]-physical[i+1])
                right = (w-v)/(physical[i+5]-physical[i+2])
                row[i] = 6*(right-left)/(physical[i+4]-physical[i+2])
        peak = max(abs(c)+b for c,b in zip((out if axis == 0 else out.T).ravel(), env[axis], strict=True))
        assert peak < caps[axis]
        summaries.append(float(peak))
    return summaries


def verify(run, archive):
    result = checked_result(run, RESULT_SHA)
    core = Path(__file__).with_name('p95_exact_segment_repair.py')
    assert digest(core) == result['program_sha256']
    assert digest(core.with_name('protocol.md')) == digest(run/'protocol.md') == result['protocol_sha256']
    assert digest(core.with_name('theory.md')) == result['theory_sha256']
    raw_sha = digest(archive)
    assert raw_sha == result['inherited_source_archive_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == result['checkpoint_sha256']
    check = json.loads(checkpoint.read_text())
    for k in ('stage', 'R67_to_R69', 'analytic_to_R69', 'midpoint_to_R69', 'reference_certificate', 'curvature_certificate'):
        assert check[k] == result[k]
    assert all(check['p95'][k] == result[k] for k in check['p95'])
    path = run/result['witness_npz_file']
    assert digest(path) == check['witness_sha256'] == result['witness_npz_sha256']
    root = run.parent
    r70 = checked_result(root/'round-70', R70_SHA)
    assert result['parent_result_sha256'] == R70_SHA
    assert result['original_error_box_nm'] == EPS.tolist()
    r67, r69 = (checked_result(root/f'round-{i}', h) for i,h in ((67,R67_SHA),(69,R69_SHA)))
    for roundid, old in ((67, r67), (69,r69)):
        old_receipt = json.loads((root/f'round-{roundid}'/'archive_receipt.json').read_text())
        assert old_receipt['results_sha256'] == result[f'R{roundid}_result_sha256']
    paths = [root/'round-67'/r67['coefficient_witness_file'], root/'round-69'/r69['best_witness_file']]
    for i,p in zip((67,69),paths,strict=True):
        assert digest(p) == result[f'R{i}_source_npz_sha256']

    r39 = root/'round-39'
    checked_result(r39, R39_SHA)
    checked_result(root/'round-55', R55_SHA)
    table = r39/'nested_curvature_sources.csv'
    assert digest(table) == R39_SOURCES_SHA
    with table.open(newline='') as f:
        original = list(csv.DictReader(f))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as f:
        reused = list(csv.DictReader(f))
    assert len(original) == len({r['scan'] for r in original}) == 18
    assert {r['scan']:r['sensor_forward_id'] for r in original if float(r['size_um']) == 1} == SOURCES
    assert len(reused) == 4 and {r['original_acquisition']:r['sensor_forward'] for r in reused} == SOURCES

    fixed = FixedReadings(checked_result(root/'round-62', R62_SHA))
    s = SplineDesign(fixed)
    assert result['original_global_curvature_nm_inverse'] == fixed.caps.tolist()
    dims = (s.count, s.count)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['knots_nm'], s.knots)
        arrays = []
        for label,parent in zip(('anchor','candidate'), paths,strict=True):
            with np.load(parent, allow_pickle=False) as data:
                for suffix,key in (('u','readout_coefficients_nm'),('q','row_polynomial_coefficients_nm'),
                                   ('reference','reference_baseline')):
                    np.testing.assert_array_equal(saved[f'{label}_{suffix}'],data[key])
                arrays.append((to_matrix(saved[f'{label}_u'],dims), to_matrix(saved[f'{label}_q'],(s.count,3)),
                               to_matrix(saved[f'{label}_reference'],(10,))))
        exact_weights = saved['exact_weights'].tolist()
        weights = [decode(exact_weights[:2]),decode(exact_weights[2:])]
        archived_depths, archived_scores = saved['depths_nm'], saved['p95_nm']
    t = decode(result['midpoint_to_R69']['maximum_step'])
    assert weights == [(1-t)/2, t]
    knots = [rat(k)/rat(SCALE_NM) for k in s.knots]
    native = [basis_at(knots,x) for x in NORMAL]
    fields = {label:raster(a[0], native) for label,a in zip(('R67','R69'),arrays,strict=True)}
    checks = check_segments(result, fields, fixed.error[:N*N], native, arrays[1][0])
    assert t == decode(checks['minimal_step_origin']) == 0
    u,q,r = [weights[0]*a + weights[1]*b for a,b in zip(*arrays, strict=True)]
    references = check_reference(knots, u, q, r, fixed)
    np.testing.assert_allclose(references,result['reference_certificate']['maximum_reference_error_nm'],atol=1e-14,rtol=0)
    assert np.all(np.asarray(references) < EPS[1:])
    coeff = surface_coefficients(knots,u,q)
    curves = check_curvature(knots,coeff,fixed.caps)
    np.testing.assert_array_equal(curves,result['curvature_certificate']['continuous_curvature_upper_nm_inverse'])

    statuses = []
    recorded = [result[k] for k in ('R67_p95_nm','R69_tolerance_only_p95_nm','segment_p95_nm')]
    for name, (raw, polynomial), matches in zip(('R67','R69','segment'),
            [a[:2] for a in arrays] + [(u,q)], recorded, strict=True):
        read = np.array(fields[name],dtype=float) if name in fields else np.array(raster(raw,native),dtype=float)
        terms = np.array([[float(sum(w*polynomial[i,j] for i,w in b)) for j in range(3)] for b in native])
        direct_height = fixed.base + read + (terms@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()
        target = endpoints(direct_height.reshape(N,N))[0]
        score = np.sort(target.reshape(2,108),axis=1)[:,-7:-5] @ [.35,.65]
        np.testing.assert_allclose(score,p95(target),atol=TOL,rtol=0)
        np.testing.assert_allclose(score,matches,atol=TOL,rtol=0)
        statuses.append(score.tolist())
    np.testing.assert_allclose(target,archived_depths,atol=TOL,rtol=0)
    np.testing.assert_allclose(statuses[-1],archived_scores,atol=TOL,rtol=0)
    physical = [surface_coefficients(knots,*a[:2]) for a in arrays]
    movement = 2*(1-t)*max(abs(a/2-b) for a,b in zip(physical[0].ravel(),physical[1].ravel(),strict=True))
    assert float(movement) == result['p95_movement_upper_nm']
    bracket = [r70['second_fold_combined_outer_nm'][0],r70['R67_preserved_feasible_p95_nm'][1]]
    assert result['full_model_second_fold_minimum_bracket_nm'] == bracket
    assert result['certified_original_observations_and_curvature'] and not result['improved_feasible_upper_adopted']
    assert result['original_readouts'] == r70['original_readouts'] == {
        'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    toy = result['small_controls']
    t_star = decode(toy['complementary_midpoint_maximum_step'])
    assert (1-t_star)*3-t_star*6 == 0 and (1-t_star)*-6 < 0
    for entry in toy['single_anchor_maximum_steps'] + [toy['shared_saturation_maximum_step']]:
        assert decode(entry) == 0
    return {**checks,'result_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),
            'program_sha256':digest(core),'protocol_sha256':result['protocol_sha256'],'theory_sha256':result['theory_sha256'],
            'original_archive_sha256':raw_sha,'checkpoint_sha256':digest(checkpoint),'NPZ_sha256':digest(path),
            'prior_registered_R39_acquisitions':len(original),'prior_exposed_R55_replays':len(reused),
            'new_real_measurements':0,'checked_native_pixels':N*N,'reference_points_replayed':702,
            'reference_max_error_nm':references,'whole_field_curvature_limits_verified_nm_inverse':curves,
            'R67_R69_midpoint_p95_nm':statuses,'full_model_second_fold_minimum_bracket_nm':bracket}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
