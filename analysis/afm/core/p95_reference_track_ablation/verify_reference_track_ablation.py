"""Replay R86 in the original reference and raster coordinates without re-solving."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_drift_full_model_bound import RE, SCALE_NM
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import R84_SHA, stock
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_reference_track_ablation import exact_aperture_tile, old_subset
from p95_shared_raw_rank_patterns import N, model_digest, rat
from p95_support_cuts import atomic_json
from reference_lines import COARSE_PIXELS, COLS, FOOTPRINT, SMOOTH_RADIUS, TEST
from verify_adverse_depth_projection import dot, expanse, lower_bound, rank95, verify_rows
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_old_reference_joint_projection import RESULT_SHA as R85_SHA
from verify_reference_necessity import weighted_pixels


RESULT_SHA = '462f485ad509a9100c30bf1492016802609a026aeb8bf5b2751c14cece0e1894'


def anchored_cap(model):
    a, b, c = model.coords[696:699]
    mix = sum(k*x*y for k, (x, y, _) in zip((1, -2, 1), (a, b, c), strict=True))
    assert mix and all(a[i]+c[i] == 2*b[i] for i in (0, 1))
    edge = (model.x[-1]-model.x[0])*rat(SCALE_NM)
    err = edge**2*sum(map(rat, model.fixed.caps))/4
    cap = err+(4*err+8*RE)*max(abs(x)**2 for x in model.x)/abs(mix)
    assert float(cap) == model.geometric_caps['bounded_part_of_height_nm']
    assert 2*cap+4*RE == model.exact_caps[model.tilt_index]
    return cap


def check_apertures(shared, direction, record):
    model = shared.model
    cap = anchored_cap(model)
    offsets, shape = exact_aperture_tile()
    assert list(shape) == record['ideal_tile_shape'] and len(offsets) == record['ideal_nonzero_pixel_weights']
    moments = [sum(w for _, _, w in offsets),
               sum(a*w for a, _, w in offsets), sum(b*w for _, b, w in offsets)]
    assert moments == [0, 0, 0] and record['aperture_moment_orders_zero_exact'] == [0, 1, 1]
    assert cap == decode(record['affine_free_surface_difference_cap_exact_nm'])
    absolute = shared.weights
    errors, biases, allowance = [], [], []
    held = TEST[1]
    cells = [(y, x) for y in range(held.start, held.stop) for x in range(COLS.start, COLS.stop)]
    for i, (y, x) in enumerate(cells):
        row = int(COARSE_PIXELS[y-FOOTPRINT.margin])-SMOOTH_RADIUS
        col = int(COARSE_PIXELS[x-FOOTPRINT.margin])-SMOOTH_RADIUS
        p, q = absolute.indptr[i:i+2]
        diff = {int(shared.image_indices[j]): rat(c) for j, c in
                zip(absolute.indices[p:q], absolute.data[p:q], strict=True)}
        expected = Fraction(0)
        for a, b, w in offsets:
            k = (row+a)*N+col+b
            diff[k] = diff.get(k, 0)-w
            expected += w*model.analytic[k]
        total = sum(map(abs, diff.values()))
        center = abs(expected-rat(shared.truth[i]))
        errors.append(total)
        biases.append(center)
        allowance.append(center+cap*total)
    penalty = dot(list(map(abs, direction)), allowance)
    assert list(map(decode, record['aperture_margin_allowances_exact_nm'])) == allowance
    assert penalty == decode(record['weighted_support_allowance_exact_nm'])
    assert float(penalty) == record['weighted_support_allowance_nm']
    assert float(max(errors)) == record['max_original_weight_L1_difference']
    assert float(max(biases)) == record['max_analytic_depth_difference_nm']
    assert float(max(allowance)) == record['maximum_aperture_allowance_nm']
    return penalty


def reference_residue(model):
    coords = model.coords
    residual = [Fraction(0)]*len(coords)
    for track in range(5):
        ids = [i for i, (_, _, k) in enumerate(coords) if k == track]
        assert len(ids) == (232 if track < 3 else 3)
        axis = 1 if track < 3 else 0
        a, b = (coords[j] for j in (ids[0], ids[-1]))
        for i in ids:
            x, y, _ = coords[i]
            t = ((y if axis else x)-a[axis])/(b[axis]-a[axis])
            residual[i] = x-(a[0]+t*(b[0]-a[0]))
            assert y == a[1]+t*(b[1]-a[1])
    scale = max(map(abs, residual))
    assert scale == model.rho and scale > 0
    assert [r/scale for r in residual] == model.theta_signals
    assert not any(residual[696:])
    return residual


def check_rows(shared, package, tracks, residual, scanned):
    A, b, ids, references, peak, roundout = package
    model = shared.model
    active = [i for i, (_, _, k) in enumerate(model.coords) if k in (*tracks, 3, 4)]
    assert len(active) == 6+232*len(tracks)
    np.testing.assert_array_equal(references, active)
    maximal = max(abs(residual[i]) for i in active)
    assert peak == maximal/model.rho and peak == decode(scanned['original_peak_normalization_exact'])
    if tracks == (1,):
        assert peak == Fraction(25, 1104)
    if not tracks:
        assert peak == 0
    seen, at, max_adjustment = [], 0, Fraction(0)
    retained = set(active)
    for j, (old, moment, width) in enumerate(model.original_constraints()):
        if j < 702 and j not in retained:
            continue
        terms = dict(old)
        if j < 702:
            terms[model.tilt_index] = residual[j]/maximal if maximal else Fraction(0)
        terms = {int(shared.columns[k]): w for k, w in terms.items() if w}
        for sign in (1, -1):
            left, right = A.indptr[at:at+2]
            values = dict(zip(A.indices[left:right].tolist(), map(rat, A.data[left:right]), strict=True))
            assert values.keys() == terms.keys()
            err = sum(abs(values[k]-sign*q)*rat(shared.caps[k]) for k, q in terms.items())
            exact = width+sign*moment
            delta = rat(b[at])-exact
            assert delta >= err
            max_adjustment = max(max_adjustment, delta)
            at += 1
        seen.append(j)
    np.testing.assert_array_equal(ids, seen)
    assert at == len(b) and roundout == float(max_adjustment) == scanned['maximum_outward_row_adjustment_nm']
    assert len(seen) == len(active)+2764
    return min(slacks(rational_rows(A, b), tuple(map(rat, shared.base))))


def check_certificate(run, fast, pack, case, offset, objective, w, target, score, pad, upper):
    shared = fast.shared
    A, b, exact_rows, refs, _, _ = pack
    cols = np.unique(A.indices)
    assert model_digest(A, b, shared.caps) == case['raw_system_sha256']
    assert case['full_matrix_shape'] == list(A.shape)
    assert case['active_matrix_shape'] == [A.shape[0], len(cols)]
    cert = run/case['certificate']
    assert digest(cert) == case['certificate_sha256']
    c = objective.copy()
    constant = offset
    with np.load(cert, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['retained_original_reference_indices'], refs)
        np.testing.assert_array_equal(data['retained_original_constraint_ids'], exact_rows)
        np.testing.assert_array_equal(data['active_columns'], cols)
        np.testing.assert_array_equal(data['retained_raster_pixels'], shared.image_indices)
        index, multipliers = data['original_row_indices'], data['original_signed_multipliers']
        assert len(index) == len(multipliers) == case['signed_original_row_count']
        assert np.all(np.diff(index) > 0) and np.all((0 <= index) & (index < len(b)))
        assert np.all(np.isfinite(multipliers)) and np.all(multipliers < 0)
        assert bool(index.size) == case['dual_available']
        for k, v in zip(index, multipliers, strict=True):
            q = rat(v)
            constant += q*rat(b[k])
            p, r = A.indptr[k:k+2]
            for j, a in zip(A.indices[p:r], A.data[p:r], strict=True):
                c[j] -= q*rat(a)
        plain = constant+lower_bound(c, -shared.caps, shared.caps)
        fourth, full, statuses = verify_rows(fast, c, data)
    assert statuses == case['fast_row_statuses']
    assert plain <= plain+fourth <= plain+full <= upper
    assert [plain, plain+fourth, plain+full, upper] == [decode(case[k]) for k in
           ('box_support_exact_nm','R65_support_exact_nm','full_fast_support_exact_nm','archived_directional_upper_exact_nm')]
    pivot = dot(w, target)
    gap = max(Fraction(0), plain+full-pivot-pad)
    assert gap == decode(case['rounding_adjusted_full_distance_exact_nm'])
    assert float(gap) == case['rounding_adjusted_full_distance_nm']
    assert float(max(Fraction(0), plain-pivot-pad)) == case['rounding_adjusted_box_distance_nm']
    assert (gap >= -score) == case['excludes_fixed_sign_margin_ball']
    return {'tracks': case['kept_long_track_ids'], 'reference_readouts': len(refs), 'solver_status':case['solver_status'],
            'lp_wall_seconds':case['solver_seconds'], 'signed_original_rows':len(index), 'active_matrix_shape':list(case['active_matrix_shape']),
            'outward_rounding_certified':True, 'full_fast_directional_lower_nm':float(plain+full),
            'signed_gap_after_aperture_margin_nm':float(plain+full-pivot-pad),
            'strict_distance_lower_nm':float(gap), 'sign_margin_excluded':gap >= -score, 'row_replay_status_counts':statuses,
            'sha256':case['certificate_sha256']}


def verify(run, archive):
    d = checked_result(run, RESULT_SHA)
    code = Path(__file__).with_name('p95_reference_track_ablation.py')
    s = json.loads((run/'status.json').read_text())
    assert s['state'] == 'completed' and s['return_code'] == 0 and s['result_sha256'] == RESULT_SHA
    assert digest(archive) == d['raw_data_sha256'] and digest(code) == d['program_sha256']
    assert digest(run/'protocol.md') == digest(code.with_name('protocol.md')) == d['protocol_sha256']
    assert digest(code.with_name('theory.md')) == d['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == d['checkpoint_sha256'] and json.loads(checkpoint.read_text())['cases'] == d['cases']
    assert d['certification_status'] == 'completed' and d['elapsed_seconds'] <= d['overall_seconds'] == 120.
    assert d['per_LP_seconds'] == 5. and d['per_fast_row_seconds'] == .03125 and d['new_real_acquisitions'] == 0
    assert d['original_readouts'] == {'native':65536, 'reference':702, 'fixed_apertures':216, 'new_real_measurements':0}
    simple = d['controls']
    theta, phi = Fraction(4), Fraction(1, 4)
    assert simple['unscaled_tilt_box_false_rejection'] and theta > 1 and theta*phi == 1
    assert simple['retained_peak_control'] == float(phi) and simple['normalized_tilt_at_boundary'] == 1.
    assert simple['half_pixel_stencil_affine_moments'] == [0, 0] and simple['half_pixel_stencil_quadratic_moment'] == 4
    root = run.parent
    p85 = root/'round-85'
    old = checked_result(p85, R85_SHA)
    note = json.loads((p85/'archive_receipt.json').read_text())
    assert note['result_sha256'] == R85_SHA == d['parent_R85_result_sha256']
    assert note['verification_sha256'] == digest(p85/'verification.json') == d['parent_R85_verification_sha256']
    p84 = root/'round-84'
    shared, original, b0, target, seed, physical, _, _, _ = stock(p84, checked_result(p84, R84_SHA))
    anchor = old['cases']['direct']
    assert digest(p85/anchor['certificate']) == anchor['certificate_sha256'] == d['R85_direction_source_certificate_sha256']
    assert anchor['full_fast_distance_lower_nm'] == d['R85_archived_full_distance_nm']
    u = {j: decode(p) for j, *p in anchor['rank_free_support']['original_direction']}
    norm = sum(map(abs, u.values()))
    w = tuple(u.get(j, 0)/norm for j in range(len(target)))
    assert sum(map(abs, w)) == 1 and len(u) == 17
    fixed = {i: decode(p) for i, *p in d['fixed_normalized_direction']}
    assert [fixed.get(j, 0) for j in range(len(target))] == list(w)
    score = rank95([rat(a)+x for a, x in zip(shared.center, target, strict=True)])
    assert score == decode(d['original_target_P95_exact_nm']) < 0
    assert float(min(expanse(seed, target), expanse(physical, target))) == d['original_R75_or_analytic_distance_upper_nm']
    assert dot(w, target) == decode(d['fixed_direction_target_exact_nm'])
    assert old['first_fold_outer_nm'] == d['first_fold_outer_nm']
    offset, cost = weighted_pixels(shared, w)
    assert offset+dot(cost, tuple(map(rat, shared.base))) == dot(w, seed)
    upper = min(dot(w, physical), dot(w, seed))
    pad = check_apertures(shared, w, d['aperture_precision'])
    geometry = reference_residue(shared.model)
    fast = FastRows(shared)
    cuts = [s for n in range(4) for s in combinations(range(3), n)]
    results = []
    for case, tracks in zip(d['cases'], cuts, strict=True):
        assert case['kept_long_track_ids'] == list(tracks) and case['retained_reference_readouts'] == len(tracks)*232+6
        pack = old_subset(shared, tracks)
        assert check_rows(shared, pack, tracks, geometry, case) >= 0
        if len(tracks) == 3:
            A, b = pack[:2]
            assert case['raw_system_sha256'] == old['old_raw_matrix_sha256']
            assert (A != original).nnz == 0 and np.array_equal(b, b0)
        assert case['solver_status'] in (0, 1, 4)
        results.append(check_certificate(run, fast, pack, case, offset, cost, w, target, score, pad, upper))
    count = sum(c['sign_margin_excluded'] for c in results)
    assert count > 0 and d['minimum_successful_long_tracks'] == min(len(c['tracks']) for c in results if c['sign_margin_excluded'])
    return {'result_sha256':RESULT_SHA, 'source_archive_sha256':d['raw_data_sha256'], 'verifier_sha256':digest(Path(__file__)),
            'program_sha256':d['program_sha256'], 'protocol_sha256':d['protocol_sha256'], 'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'], 'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'], 'exact_fast_row_replays':N*len(results), 'verified_subsets':len(results),
            'direction_affine_kernel_allowance_nm':float(pad), 'positive_local_certificates':count,
            'minimum_certified_long_tracks':d['minimum_successful_long_tracks'], 'target_P95_nm':float(score),
            **verify_acquisition_units(root), 'methods':results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for part in ('run','archive','output'):
        p.add_argument(part, type=Path)
    args = p.parse_args()
    proof = verify(args.run, args.archive)
    atomic_json(args.output, proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
