"""Compare two numerical representations of one frozen AFM separation direction."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_ROW_SECONDS, box_support, curvature_replay
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import candidate_within_mask
from p95_reference_necessity import compose, dot, dual_residual
from p95_shared_raw_rank_patterns import N, model_digest, rat, time_limit
from p95_sparse_reference_support import transported_support
from p95_support_cuts import atomic_json
from p95_two_track_joint_projection import adjusted_support
from verify_coverage_lazy_projection import RESULT_SHA as R89_SHA
from verify_exact_segment import decode, encode_step
from verify_nested_coverage_support import RESULT_SHA as R90_SHA
from verify_sparse_reference_support import RESULT_SHA as R88_SHA


METHODS = ('original_units', 'power_of_two')
MAIN_SECONDS = 8.
MATRIX_FLOOR = 1.e-12


def power_ceiling(magnitude):
    mantissa, exponent = np.frexp(magnitude)
    result = np.ldexp(np.ones_like(magnitude), exponent-(mantissa == .5))
    return np.where(magnitude == 0., 1., result)


def setup(A, b, caps, cost, method):
    row_ids = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    if method == 'power_of_two':
        columns = power_ceiling(caps)
        values = A.data*columns[A.indices]
        max_row = np.abs(b).copy()
        np.maximum.at(max_row, row_ids, np.abs(values))
        rows = power_ceiling(max_row)
        scale = float(power_ceiling(np.max(np.abs(cost*columns))))
    else:
        assert method == 'original_units'
        columns, rows, scale = np.ones_like(caps), np.ones_like(b), 1.
        values = A.data
    matrix = csr_matrix((values/rows[row_ids], A.indices, A.indptr), shape=A.shape)
    right, radius, objective = b/rows, caps/columns, cost*columns/scale
    for got, expected in ((matrix.data*rows[row_ids]/columns[A.indices], A.data),
                          (right*rows, b), (radius*columns, caps),
                          (objective*scale/columns, cost)):
        np.testing.assert_array_equal(got, expected)
    return matrix, right, radius, objective, columns, rows, scale


def fit_support(matrix, right, radius, objective):
    assert np.all(np.abs(matrix.data[matrix.data!=0.]) > MATRIX_FLOOR)
    start = time.monotonic()
    result = linprog(objective, A_ub=matrix, b_ub=right, bounds=np.c_[-radius, radius],
                     method='highs-ds', options={'time_limit': MAIN_SECONDS,
                         'small_matrix_value': MATRIX_FLOOR,
                         'primal_feasibility_tolerance': 1.e-8, 'dual_feasibility_tolerance': 1.e-8})
    return result, time.monotonic()-start


def controls():
    A = csr_matrix([[1.]])
    b, caps, cost = np.array([-.5]), np.array([2.**20]), np.array([-1.])
    exact = {}
    for method in METHODS:
        matrix, right, radius, obj, _, rows, scale = setup(A, b, caps, cost, method)
        result, _ = fit_support(matrix, right, radius, obj)
        assert result.status == 0 and result.fun*scale == .5
        q = np.minimum(result.ineqlin.marginals, 0.)*scale/rows
        shift, residual = dual_residual(A, b, list(map(rat, cost)), q)
        bound = shift+box_support(residual, -caps, caps)
        assert bound == Fraction(1, 2)
        exact[method] = encode_step(bound)
    bad = np.array([-1.+2.**-20])
    shift, residual = dual_residual(A, b, list(map(rat, cost)), bad)
    penalty = -box_support(residual, -caps, caps)
    assert penalty == 1 and shift-penalty < 0
    return {'exact_minimum_nm': exact, 'perturbed_multiplier': float(bad[0]),
            'perturbed_box_penalty_nm': float(penalty), 'perturbed_directional_bound_nm': float(shift-penalty)}


def inputs(parent, old):
    p88 = parent.parent/'round-88'
    r88 = checked_result(p88, R88_SHA)
    r89 = checked_result(parent.parent/'round-89', R89_SHA)
    assert old['parent_R89_result_sha256'] == R89_SHA and r89['parent_R88_result_sha256'] == R88_SHA
    shared, full, right, target, seed, physical, score, allow, refs, ids, *_ = stock_coverage(p88, r88)
    assert score == decode(old['original_target_P95_exact_nm']) < 0
    assert model_digest(full, right, shared.caps) == old['parent_224_raw_system_sha256']
    layout = parent/old['design_file']
    assert digest(layout) == old['design_sha256']
    with np.load(layout, allow_pickle=False) as stored:
        np.testing.assert_array_equal(refs, stored['original_224_reference_indices'])
        np.testing.assert_array_equal(ids, stored['original_constraint_input_indices'])
        keep = stored['nested_equal_coverage'].copy()
    assert len(keep) == 112 and set(old['pinned_reference_indices']) <= set(keep.tolist())
    assert max(abs(shared.model.theta_signals[i]) for i in keep) == 1
    retained = (ids >= 702)|np.isin(ids, keep)
    source = next(case for case in old['cases'] if case['design'] == 'nested_equal_coverage')
    mask = np.repeat(retained, 2)
    A, b = full[mask].tocsr(), right[mask]
    A.sort_indices()
    assert model_digest(A, b, shared.caps) == source['original_row_mask_sha256']
    return shared, A, b, keep, ids[retained], target, seed, physical, score, allow, source


def box_penalties(shared, residual, columns, norm):
    count = shared.count
    poly = count+3*N
    assert shared.raw_width == poly+11
    used = np.zeros(count, dtype=bool)
    used[columns[columns < count]] = True
    groups = {'row_constrained_native': np.flatnonzero(used), 'omitted_native': np.flatnonzero(~used),
              'raw_line_polynomials': range(count, poly), 'reference_baselines': range(poly, poly+10),
              'reference_peak_residual': [poly+10]}
    parts = {name: sum(abs(residual[j])*rat(shared.caps[j]) for j in ids)/norm
             for name, ids in groups.items()}
    assert sum(parts.values()) == -box_support(residual, -shared.caps, shared.caps)/norm
    return {name: {'exact_nm': encode_step(value), 'nm': float(value)} for name, value in parts.items()}


def recover_old(parent, fast, A, b, stage, norm, cost, columns, target, allow, score):
    path = parent/stage['certificate']
    assert digest(path) == stage['certificate_sha256']
    q = np.zeros(len(b))
    with np.load(path, allow_pickle=False) as old:
        ids, values = old['signed_original_full_row_indices'], old['signed_row_weights']
        assert np.all(np.diff(ids)>0) and np.all(np.isfinite(values)) and np.all(values < 0.)
        raw = ids < len(b)
        q[ids[raw]] = values[raw]
        replay = transported_support(fast, A, b, q, old, stage, target, allow, score)
    for key, value in stage['moment_adjusted_support'].items():
        assert replay[key] == value
    _, residual = dual_residual(A, b, cost, q)
    return {'source_certificate_sha256': digest(path), 'numeric_relaxed_distance_nm': stage['numeric_relaxed_distance_nm'],
            'original_box_penalties': box_penalties(fast.shared, residual, columns, norm), **replay}


def comparison(method, fast, A, b, columns, direction, center, cost, target, seed, physical, score, allow, path):
    shared = fast.shared
    narrow = A[:, columns].tocsr()
    caps = shared.caps[columns]
    obj0 = np.array([float(cost[j]) for j in columns])
    omitted = np.setdiff1d(np.arange(shared.raw_width), columns, assume_unique=True)
    discarded = -sum(abs(cost[j])*rat(shared.caps[j]) for j in omitted)
    matrix, right, radius, obj, factors, row_factors, objective_factor = setup(narrow, b, caps, obj0, method)
    result, seconds = fit_support(matrix, right, radius, obj)
    alpha = getattr(getattr(result, 'ineqlin', None), 'marginals', None)
    available = alpha is not None and np.all(np.isfinite(alpha))
    alpha = np.minimum(alpha, 0.) if available else np.zeros(len(b))
    q = alpha*objective_factor/row_factors
    np.testing.assert_array_equal(q*row_factors/objective_factor, alpha)
    shift, residual = dual_residual(A, b, cost, q)
    narrow_box = box_support([residual[j] for j in columns], -caps, caps)
    box = center+shift+box_support(residual, -shared.caps, shared.caps)
    assert all(residual[j] == cost[j] for j in omitted)
    assert box == center+shift+discarded+narrow_box
    four, all_fast, row_records = curvature_replay(fast, residual)
    upper = min(dot(direction, seed), dot(direction, physical))
    assert box <= box+four <= box+all_fast <= upper
    goal, norm = dot(direction, target), sum(map(abs, direction))
    support = {'original_direction': [[j, *encode_step(v)] for j, v in enumerate(direction) if v],
               'norm_l1': encode_step(norm), 'target_linear_value_nm': encode_step(goal),
               'box_lower_exact_nm': encode_step(box), 'four_point_lower_exact_nm': encode_step(box+four),
               'all_fast_lower_exact_nm': encode_step(box+all_fast), 'physical_directional_upper_exact_nm': encode_step(upper)}
    box_gap = max(Fraction(0), (box-goal)/norm)
    fast_gap = max(Fraction(0), (box+all_fast-goal)/norm)
    confirmed = adjusted_support({'rank_free_support': support, 'box_distance_lower_exact_nm': encode_step(box_gap),
                                  'full_fast_distance_lower_exact_nm': encode_step(fast_gap)}, allow, -score)
    entries = dict(optimization_original_columns=columns, column_scales=factors, row_scales=row_factors,
                   objective_scale=np.array(objective_factor), signed_original_row_indices=np.flatnonzero(q),
                   signed_original_multipliers=q[q!=0.], scaled_multipliers=alpha[q!=0.], **row_records)
    candidate = None
    if result.x is not None and np.all(np.isfinite(result.x)):
        entries['numerical_scaled_solution'] = result.x
        full = shared.base.copy()
        full[columns] = result.x*factors
        for j in omitted:
            if cost[j]:
                full[j] = shared.caps[j] if cost[j] < 0 else -shared.caps[j]
        candidate = candidate_within_mask(fast, A, b, full, seed, target)
        assert decode(candidate['distance_exact_nm']) >= box_gap
    np.savez_compressed(path, **entries)
    numeric = None if result.fun is None else float((center+discarded+rat(result.fun)*rat(objective_factor)-goal)/norm)
    return {'method': method, 'solver_status': int(result.status), 'solver_message': result.message,
            'returned_signed_dual': bool(available), 'lp_wall_seconds': seconds,
            'scaled_matrix_sha256': model_digest(matrix, right, radius), 'matrix_shape': list(matrix.shape),
            'scaled_nonzero_coefficient_range': [float(np.min(np.abs(matrix.data[matrix.data!=0.]))),
                                                 float(np.max(np.abs(matrix.data)))],
            'original_box_penalties': box_penalties(shared, residual, columns, norm),
            'original_row_shift_exact_nm': encode_step(shift), 'omitted_box_term_exact_nm': encode_step(discarded),
            'numeric_signed_distance_nm': numeric, 'rank_free_support': support, 'moment_adjusted_support': confirmed,
            'finite_original_candidate': candidate, 'certificate': path.name, 'certificate_sha256': digest(path)}


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    parent, output = args.parent, args.output
    old = checked_result(parent, R90_SHA)
    proof = parent/'verification.json'
    verify = json.loads(proof.read_text())
    archive = json.loads((parent/'archive_receipt.json').read_text())
    assert archive['result_sha256'] == verify['result_sha256'] == R90_SHA
    assert archive['verification_sha256'] == digest(proof)
    assert verify['certified_designs'] == ['restricted_dual_support']
    assert old['per_layout_main_LP_seconds'] == 2*MAIN_SECONDS
    protocol = Path(__file__).with_name('protocol.md')
    (output/'protocol.md').write_bytes(protocol.read_bytes())
    header = {'parent_R90_result_sha256': R90_SHA, 'parent_R90_verification_sha256': digest(proof),
              'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(protocol),
              'theory_sha256': digest(protocol.with_name('theory.md')), 'raw_data_sha256': old['raw_data_sha256'],
              'original_readouts': old['original_readouts'], 'first_fold_outer_nm': old['first_fold_outer_nm'],
              'prior_registered_R39_acquisitions': verify['registered_R39_acquisitions'],
              'prior_R55_replay_ids': verify['prior_R55_replay_ids'], 'new_real_acquisitions': 0,
              'per_method_main_seconds': MAIN_SECONDS, 'maximum_main_seconds': 2*MAIN_SECONDS,
              'common_HiGHS_matrix_coefficient_floor': MATRIX_FLOOR,
              'per_fast_row_seconds': PER_ROW_SECONDS, 'total_budget_seconds': BUDGET_SECONDS,
              'controls': controls(), 'cases': []}
    ck = output/'checkpoint.json'
    atomic_json(ck, {**header, 'stage': 'controls'})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        shared, A, b, refs, original_ids, target, seed, physical, score, allow, source = inputs(parent, old)
        stage = source['stages'][0]
        assert stage['solver_status'] == 0 and len(source['stages']) == 4
        record = stage['rank_free_support']
        nonzero = {j: decode(parts) for j, *parts in record['original_direction']}
        direction = [nonzero.get(j, Fraction(0)) for j in range(len(target))]
        norm = sum(map(abs, direction))
        assert len(nonzero) == 15 and norm == decode(record['norm_l1']) > 0
        center, cost = compose(shared, direction)
        columns = np.unique(A.indices)
        fast = FastRows(shared)
        earlier = recover_old(parent, fast, A, b, stage, norm, cost, columns, target, allow, score)
        assert not earlier['excludes_sign_margin_ball']
        masks = output/'fixed-original-indices.npz'
        np.savez_compressed(masks, reference_indices=refs, original_constraint_ids=original_ids)
        header.update(original_target_P95_exact_nm=encode_step(score), sign_margin_nm=float(-score), reference_readouts=len(refs),
                      original_system_sha256=model_digest(A, b, shared.caps), original_system_shape=list(A.shape),
                      masks=masks.name, masks_sha256=digest(masks), original_direction=record['original_direction'],
                      archived_equal_coverage=earlier, archived_certified_layouts=verify['certified_designs'],
                      physical_distance_upper_nm=verify['physical_distance_upper_nm'])
        atomic_json(ck, {**header, 'stage': 'fixed_direction_replayed'})
        for method in METHODS:
            path = output/f'{method}-certificate.npz'
            row = comparison(method, fast, A, b, columns, direction, center, cost, target, seed, physical, score, allow, path)
            header['cases'].append(row)
            atomic_json(ck, {**header, 'stage': 'method_complete'})
            print(json.dumps({'method': method, 'status': row['solver_status'],
                              'exact_distance_lower_nm': row['moment_adjusted_support']['certified_full_fast_distance_lower_nm']}),
                  flush=True)
    except TimeoutError:
        state = 'budget_exhausted'
        header = json.loads(ck.read_text())
    else:
        state = 'completed'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    sources = [header['archived_equal_coverage']] if 'archived_equal_coverage' in header else []
    sources.extend(row['moment_adjusted_support'] for row in header['cases'])
    best = max((decode(s['certified_full_fast_distance_lower_exact_nm']) for s in sources), default=Fraction(0))
    atomic_json(output/'results.json', {**header, 'certification_status': state,
                'best_certified_distance_lower_exact_nm': encode_step(best), 'best_certified_distance_lower_nm': float(best),
                'coverage_excludes_frozen_open_ball': bool(sources and best>=-score),
                'elapsed_seconds': time.monotonic()-start, 'checkpoint_sha256': digest(ck)})


if __name__ == '__main__':
    main()
