"""Independently replay R84 supports in the original raster and reference coordinates."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import FixedReadings, N, R62_SHA, R75_SHA, ReadoutOuter, SharedRaster, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import R82_SHA, RESULT_SHA as R83_SHA, dot, expanse, lower_bound, rank95, verify_rows
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_shared_raw_rank_patterns import exact_depths_from_grid


RESULT_SHA = '05cf3a84ed1a4a89a5944b4c0c6764a762230a7059be6b9e465ba10154a8bbc4'


def weighted_pixels(shared, w):
    result = [Fraction(0)]*shared.raw_width
    start = Fraction(0)
    for j, blend in enumerate(w):
        if not blend:
            continue
        start += blend*(rat(shared.truth[j])-rat(shared.center[j]))
        p, q = shared.weights.indptr[j:j+2]
        for k, value in zip(shared.weights.indices[p:q], shared.weights.data[p:q], strict=True):
            scaled = rat(value)*blend
            native = int(shared.image_indices[k])
            start += scaled*shared.model.stress[native]
            result[k] -= scaled
            row, col = divmod(native, N)
            a = shared.model.x[col]
            for power in range(3):
                result[shared.count+3*row+power] -= scaled*a**power
    return start, result


def check_model(run, fast, A, b, item, objective, seed, physical, direction, target, score, extra):
    shared = fast.shared
    active = np.unique(A.indices)
    rest = np.setdiff1d(np.arange(shared.raw_width), active, assume_unique=True)
    assert item['solver_status'] == 0 and item['lp_dual_available']
    assert item['uses_added_reference_constraints'] == extra
    assert model_digest(A, b, shared.caps) == item['raw_constraint_system_sha256']
    reduced = A[:, active].tocsr()
    caps = shared.caps[active]
    assert model_digest(reduced, b, caps) == item['reduced_constraint_system_sha256']
    assert list(A.shape) == item['full_raw_matrix_shape']
    assert list(reduced.shape) == item['optimization_matrix_shape']
    const, cost = objective
    omitted = -sum(abs(cost[i])*rat(shared.caps[i]) for i in rest)
    assert omitted == decode(item['eliminated_box_support_exact_nm'])
    path = run/item['certificate']
    assert digest(path) == item['certificate_sha256']
    residual = list(cost)
    offset = const
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['optimization_original_columns'], active)
        np.testing.assert_array_equal(saved['retained_image_pixels'], shared.image_indices)
        ids, chosen = saved['dual_row_index'], saved['dual_multipliers']
        assert len(ids) and len(ids) == len(chosen)
        assert np.all(np.diff(ids) > 0) and np.all((ids >= 0) & (ids < len(b)))
        assert np.all(np.isfinite(chosen)) and np.all(chosen < 0.)
        for i, y in zip(ids, chosen, strict=True):
            weight = rat(y)
            offset += weight*rat(b[i])
            lo, hi = A.indptr[i:i+2]
            for k, val in zip(A.indices[lo:hi], A.data[lo:hi], strict=True):
                residual[k] -= weight*rat(val)
        p = saved['numerical_retained_solution']
        assert np.all(np.isfinite(p)) and np.all(np.abs(p) <= caps)
        # A status-zero HiGHS candidate can still violate the forward rows
        # after unscaling. Only the independent signed dual is certified.
        trial = slacks(rational_rows(reduced, b), tuple(map(rat, p)))
        numerical_excess = max(Fraction(0), -min(trial))
        numerical_violations = sum(t < 0 for t in trial)
        ref_numeric = float(const+omitted)+np.dot(p, [float(cost[i]) for i in active])
        assert abs(ref_numeric-item['numeric_box_directional_optimum_nm']) < 1.e-7
        box = offset+lower_bound(residual, -shared.caps, shared.caps)
        narrow = offset+omitted+lower_bound([residual[i] for i in active], -caps, caps)
        assert box == narrow == decode(item['original_box_directional_lower_exact_nm'])
        d4, all_fast, states = verify_rows(fast, residual, saved)
        assert states == item['row_solver_status_counts']
    fourth, final = box+d4, box+all_fast
    assert fourth == decode(item['R65_disjoint_directional_lower_exact_nm'])
    assert final == decode(item['full_fast_directional_lower_exact_nm'])
    upper = min(dot(direction, seed), dot(direction, physical))
    assert box <= fourth <= final <= upper == decode(item['physical_directional_upper_exact_nm'])
    j = dot(direction, target)
    gap = max(Fraction(0), final-j)
    assert decode(item['target_distance_from_box_exact_nm']) == max(Fraction(0), box-j)
    assert decode(item['target_distance_from_full_fast_exact_nm']) == gap
    assert item['covers_target_sign_margin'] == (gap >= -score)
    return {'box_directional_lower_nm': float(box), 'four_point_directional_lower_nm': float(fourth),
            'full_fast_directional_lower_nm': float(final), 'physical_directional_upper_nm': float(upper),
            'distance_lower_nm': float(gap), 'covers_sign_margin': gap >= -score,
            'optimizing_columns': len(active), 'raw_constraint_rows': len(b), 'optimization_seconds': item['lp_wall_seconds'],
            'numerical_candidate_maximum_raw_excess_nm': float(numerical_excess),
            'numerical_candidate_rows_exceeding_rhs': numerical_violations,
            'scored_fast_rows': states, 'certificate_sha256': item['certificate_sha256']}


def verify(run, archive):
    result = checked_result(run, RESULT_SHA)
    root = run.parent
    src = Path(__file__).with_name('p95_reference_necessity.py')
    receipt = json.loads((run/'status.json').read_text())
    assert receipt['state'] == 'completed' and receipt['return_code'] == 0 and receipt['result_sha256'] == RESULT_SHA
    assert digest(src) == result['program_sha256'] and digest(archive) == result['raw_data_sha256']
    assert digest(src.with_name('protocol.md')) == digest(run/'protocol.md') == result['protocol_sha256']
    assert digest(src.with_name('theory.md')) == result['theory_sha256']
    proof = run/'checkpoint.json'
    assert digest(proof) == result['checkpoint_sha256'] and json.loads(proof.read_text())['cases'] == result['cases']
    assert result['elapsed_seconds'] <= result['fixed_budget_seconds'] == 120.
    assert result['certification_status'] == 'completed' and result['new_real_acquisitions'] == 0
    assert result['per_support_lp_seconds'] == 16. and result['per_fast_row_seconds'] == .03125
    assert result['original_readouts'] == {'native': 65536, 'reference': 702, 'fixed_apertures': 216, 'new_real_measurements': 0}
    # Analytic optima of the toy from the admissible opposite-sign endpoint.
    a, b = Fraction(1, 5), Fraction(1, 10)
    assert result['controls'] == {'independent_box_lower_nm': float(-2*a), 'mean_reference_lower_nm': float(-2*a),
                                  'difference_reference_lower_nm': float(-b)}
    old = root/'round-83'
    old_receipt = json.loads((old/'archive_receipt.json').read_text())
    r83 = checked_result(old, R83_SHA)
    assert old_receipt['result_sha256'] == R83_SHA == result['parent_R83_result_sha256']
    assert old_receipt['verification_sha256'] == digest(old/'verification.json') == result['parent_R83_verification_sha256']
    assert r83['first_fold_outer_nm'] == result['first_fold_outer_nm']
    r75 = checked_result(root/'round-75', R75_SHA)
    r82 = checked_result(root/'round-82', R82_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62', R62_SHA)), r75['methods']))
    fast = FastRows(shared)
    seed = exact_depths_from_grid(shared, shared.base)
    witness_path = root/'round-75'/r75['postrepair_witness_file']
    assert digest(witness_path) == r75['postrepair_witness_sha256']
    summaries = {}
    with np.load(witness_path, allow_pickle=False) as saved:
        for mode, item in result['cases'].items():
            prior = r83['cases']['rotated_axes'][mode]
            parent = r82['cases']['original_axes'][mode]['fast_curvature']['rank']
            assert item['R83_donor_certificate_sha256'] == prior['certificate_sha256'] == digest(old/prior['certificate'])
            assert item['R82_original_target_certificate_sha256'] == parent['certificate_sha256']
            assert digest(root/'round-82'/parent['certificate']) == parent['certificate_sha256']
            weights = {j: decode(p) for j, *p in prior['global_depth_cut']['direction']}
            normalized = sum(map(abs, weights.values()))
            direction = [weights.get(i, Fraction(0))/normalized for i in range(108)]
            result_weights = {j: decode(p) for j, *p in item['unit_l1_centered_direction']}
            assert len(result_weights) == 13 and sum(map(abs, result_weights.values())) == 1
            assert direction == [result_weights.get(i, 0) for i in range(108)]
            outer = parent['certified_only_in_depth_relaxation']
            target = tuple(map(decode, outer['delta_depths_exact_nm']))
            q = rank95([rat(v)+d for v, d in zip(shared.center, target, strict=True)])
            assert q == decode(item['target_P95_exact_nm']) == decode(outer['p95_exact_nm']) < 0
            assert dot(direction, target) == decode(item['directional_target_exact_nm'])
            samples = saved[f'original_axes_any_allowed_new_error_{mode}_depths_nm'].reshape(2, 108)[1]
            physical = tuple(rat(v)-rat(c) for v, c in zip(samples, shared.center, strict=True))
            assert float(expanse(seed, target)) == item['known_analytic_distance_nm']
            assert float(expanse(physical, target)) == item['known_R75_physical_distance_nm']
            offset, coeff = weighted_pixels(shared, direction)
            assert offset+dot(coeff, map(rat, shared.base)) == dot(direction, seed)
            probe = shared.base.copy()
            probe[next(i for i, v in enumerate(coeff[:shared.count]) if v)] /= 2.
            assert offset+dot(coeff, map(rat, probe)) == dot(direction, exact_depths_from_grid(shared, probe))
            A, b, _ = shared.original_rows(r75['methods']['original_axes']['native_sites_yx'], mode == 'relative')
            common = len(shared.common_rights)
            assert (A[:common, shared.columns] != shared.common).nnz == 0 and A[:common].nnz == shared.common.nnz
            np.testing.assert_array_equal(b[:common], shared.common_rights)
            additional = len(b)-common
            assert additional == (6 if mode == 'mean' else 8)
            labels = {'old_702': (A[:common].tocsr(), b[:common]), 'original_five_and_drift': (A, b)}
            details = {}
            for case, (matrix, bound) in labels.items():
                details[case] = check_model(run, fast, matrix, bound, item['comparison'][case], (offset, coeff),
                                            seed, physical, direction, target, q, case != 'old_702')
            summaries[mode] = {'target_P95_nm': float(q), 'fixed_direction_support_size': len(result_weights),
                               'added_raw_rows': additional, 'models': details}
    assert set(summaries) == {'mean', 'relative'}
    return {'result_sha256': RESULT_SHA, 'program_sha256': result['program_sha256'],
            'verifier_sha256': digest(Path(__file__)), 'source_archive_sha256': result['raw_data_sha256'],
            'protocol_sha256': result['protocol_sha256'], 'theory_sha256': result['theory_sha256'],
            'checkpoint_sha256': result['checkpoint_sha256'], 'original_readouts': result['original_readouts'],
            'first_fold_outer_nm': result['first_fold_outer_nm'], 'certified_support_LPs': 4,
            'exact_fast_row_replays': 4*N,
            'old_only_exclusions': sum(m['models']['old_702']['covers_sign_margin'] for m in summaries.values()),
            **verify_acquisition_units(root), 'methods': summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'archive', 'output'):
        parser.add_argument(arg, type=Path)
    options = parser.parse_args()
    proof = verify(options.run, options.archive)
    atomic_json(options.output, proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
