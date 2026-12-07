"""Test the necessity of added references for two frozen directional exclusions."""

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
from p95_adverse_depth_projection import (BUDGET_SECONDS, PER_PROJECTION_SECONDS, PER_ROW_SECONDS,
    R82_SHA, box_support, curvature_replay, distance)
from p95_global_fast_row_rank_support import FastRows
from p95_pair_cut_full_rank import quantile, rational_rows, slacks
from p95_shared_raw_rank_patterns import (FixedReadings, R62_SHA, R75_SHA, ReadoutOuter,
    SharedRaster, model_digest, rat, time_limit)
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import RESULT_SHA as R83_SHA
from verify_exact_segment import decode, encode_step
from verify_shared_raw_rank_patterns import exact_depths_from_grid


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True) if x)


def controls():
    # The mean of two errors and their contrast leave different feasible sets.
    c = np.array([1., -1.])
    record = {}
    for name, A, b, optimum in (
        ('independent_box', csr_matrix((0, 2)), [], -.4),
        ('mean_reference', csr_matrix([[1., 1.], [-1., -1.]]), [.1, .1], -.4),
        ('difference_reference', csr_matrix([[1., -1.], [-1., 1.]]), [.1, .1], -.1),
    ):
        fit = linprog(c, A_ub=A, b_ub=b, bounds=[(-.2, .2)]*2, method='highs')
        assert fit.status == 0 and fit.fun == optimum
        signed = np.minimum(fit.ineqlin.marginals, 0.)
        v, r = dual_residual(A, b, list(map(rat, c)), signed)
        assert v+box_support(r, [-.2]*2, [.2]*2) == rat(optimum)
        record[name+'_lower_nm'] = float(optimum)
    return record


def compose(shared, weights):
    native = [Fraction(0)]*shared.raw_width
    zero = dot(weights, shared.constants)
    for k, w in enumerate(weights):
        if not w:
            continue
        a, b = shared.weights.indptr[k:k+2]
        for i, q in zip(shared.weights.indices[a:b], shared.weights.data[a:b], strict=True):
            native[i] -= w*rat(q)
        for j, coefficient in shared.polynomials[k]:
            native[shared.count+j] += w*coefficient
    return zero, native


def dual_residual(A, b, cost, signed):
    value = Fraction(0)
    residual = list(cost)
    for i in np.flatnonzero(signed):
        q = rat(signed[i])
        assert q < 0
        value += q*rat(b[i])
        lo, hi = A.indptr[i:i+2]
        for j, a in zip(A.indices[lo:hi], A.data[lo:hi], strict=True):
            residual[j] -= q*rat(a)
    return value, residual


def solve_support(fast, A, b, zero, native, physical, seed, w, at_target, target_p95, path):
    shared = fast.shared
    ids = np.unique(A.indices)
    unused = np.setdiff1d(np.arange(shared.raw_width), ids, assume_unique=True)
    removed = -sum(abs(native[j])*rat(shared.caps[j]) for j in unused)
    caps = shared.caps[ids]
    narrow = A[:, ids].tocsr()
    obj = np.array([float(native[j]) for j in ids])
    controls_feasible = min(slacks(rational_rows(A, b), tuple(map(rat, shared.base))))
    assert controls_feasible >= 0
    wall = time.monotonic()
    fit = linprog(obj, A_ub=narrow, b_ub=b, bounds=np.c_[-caps, caps], method='highs-ds',
                  options={'time_limit': PER_PROJECTION_SECONDS, 'primal_feasibility_tolerance': 1.e-8,
                           'dual_feasibility_tolerance': 1.e-8})
    seconds = time.monotonic()-wall
    marginal = getattr(getattr(fit, 'ineqlin', None), 'marginals', None)
    has_dual = marginal is not None and np.all(np.isfinite(marginal))
    q = np.minimum(marginal, 0.) if has_dual else np.zeros(A.shape[0])
    base, residual = dual_residual(A, b, native, q)
    box = zero+base+box_support(residual, -shared.caps, shared.caps)
    assert all(residual[j] == native[j] for j in unused)
    restricted_value = zero+base+removed+box_support([residual[j] for j in ids], -caps, caps)
    assert restricted_value == box
    delta4, delta_fast, rows = curvature_replay(fast, residual)
    disjoint, fast_bound = box+delta4, box+delta_fast
    physical_cap = min(dot(w, physical), dot(w, seed))
    # The earlier physical witness is archived through its stored depth values.
    assert box <= disjoint <= fast_bound <= dot(w, seed)
    assert float(fast_bound-physical_cap) <= 1.e-7
    lower, gap = fast_bound, max(Fraction(0), fast_bound-at_target)
    save = {'dual_row_index': np.flatnonzero(q), 'dual_multipliers': q[q != 0.],
            'optimization_original_columns': ids, 'retained_image_pixels': shared.image_indices, **rows}
    if fit.x is not None:
        save['numerical_retained_solution'] = fit.x
    temporary = path.with_name('.'+path.name)
    np.savez_compressed(temporary, **save)
    temporary.replace(path)
    return {'solver_status': int(fit.status), 'solver_message': fit.message, 'lp_wall_seconds': seconds,
            'lp_dual_available': bool(has_dual), 'uses_added_reference_constraints': False,
            'raw_constraint_system_sha256': model_digest(A, b, shared.caps),
            'reduced_constraint_system_sha256': model_digest(narrow, b, caps),
            'full_raw_matrix_shape': list(A.shape), 'optimization_matrix_shape': list(narrow.shape),
            'eliminated_box_support_exact_nm': encode_step(removed),
            'numeric_box_directional_optimum_nm': None if fit.fun is None else float(zero+removed)+float(fit.fun),
            'original_box_directional_lower_exact_nm': encode_step(box),
            'R65_disjoint_directional_lower_exact_nm': encode_step(disjoint),
            'full_fast_directional_lower_exact_nm': encode_step(lower),
            'physical_directional_upper_exact_nm': encode_step(physical_cap),
            'target_distance_from_box_exact_nm': encode_step(max(Fraction(0), box-at_target)),
            'target_distance_from_full_fast_exact_nm': encode_step(gap),
            'target_distance_from_full_fast_nm': float(gap),
            'covers_target_sign_margin': gap >= -target_p95,
            'row_solver_status_counts': {str(v): int(np.count_nonzero(rows['solver_row_statuses']==v))
                                         for v in np.unique(rows['solver_row_statuses'])},
            'certificate': path.name, 'certificate_sha256': digest(path)}


def frozen_direction(parent, r83, r82, mode, shared):
    donor = r83['cases']['rotated_axes'][mode]
    cut = donor['global_depth_cut']
    assert donor['excludes_entire_sign_margin_ball'] and digest(parent/donor['certificate']) == donor['certificate_sha256']
    by_index = {j: decode(parts) for j, *parts in cut['direction']}
    assert len(by_index) == 13
    norm = sum(map(abs, by_index.values()))
    weights = tuple(by_index.get(i, Fraction(0))/norm for i in range(len(shared.center)))
    assert sum(map(abs, weights)) == 1
    fixed = r82['cases']['original_axes'][mode]['fast_curvature']['rank']
    assert digest(parent.parent/'round-82'/fixed['certificate']) == fixed['certificate_sha256']
    target_record = fixed['certified_only_in_depth_relaxation']
    target = tuple(map(decode, target_record['delta_depths_exact_nm']))
    target_p95 = quantile([rat(c)+v for c, v in zip(shared.center, target, strict=True)])
    assert target_p95 == decode(target_record['p95_exact_nm']) < 0
    return donor, fixed, weights, target, target_p95


def run(parent, r83, output, info):
    root = parent.parent
    r82 = checked_result(root/'round-82', R82_SHA)
    r75 = checked_result(root/'round-75', R75_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62', R62_SHA)), r75['methods']))
    fast = FastRows(shared)
    seed = exact_depths_from_grid(shared, shared.base)
    witness_file = root/'round-75'/r75['postrepair_witness_file']
    assert digest(witness_file) == r75['postrepair_witness_sha256']
    cases = {}
    with np.load(witness_file, allow_pickle=False) as surface:
        for mode in ('mean', 'relative'):
            donor, fixed, w, target, p95 = frozen_direction(parent, r83, r82, mode, shared)
            sample = surface[f'original_axes_any_allowed_new_error_{mode}_depths_nm'].reshape(2, 108)[1]
            physical = tuple(rat(v)-rat(c) for v, c in zip(sample, shared.center, strict=True))
            zero, native = compose(shared, w)
            probe = shared.base.copy()
            first_nonzero_pixel = next(i for i, v in enumerate(native[:shared.count]) if v)
            probe[first_nonzero_pixel] /= 2.
            assert dot(w, seed) == zero+dot(native, map(rat, shared.base))
            assert dot(w, exact_depths_from_grid(shared, probe)) == zero+dot(native, map(rat, probe))
            cutoff = dot(w, target)
            A, b, _ = shared.original_rows(r75['methods']['original_axes']['native_sites_yx'], mode == 'relative')
            m = len(shared.common_rights)
            assert A.shape[0]-m == (8 if mode == 'relative' else 6)
            np.testing.assert_array_equal(b[:m], shared.common_rights)
            assert (A[:m, shared.columns] != shared.common).nnz == 0
            assert (A[:m].nnz == shared.common.nnz)
            record = {'R83_donor_certificate_sha256': donor['certificate_sha256'],
                      'R82_original_target_certificate_sha256': fixed['certificate_sha256'],
                      'unit_l1_centered_direction': [[i, *encode_step(v)] for i, v in enumerate(w) if v],
                      'directional_target_exact_nm': encode_step(cutoff), 'target_P95_exact_nm': encode_step(p95),
                      'known_analytic_distance_nm': float(distance(seed, target)),
                      'known_R75_physical_distance_nm': float(distance(physical, target)),
                      'comparison': {}}
            cases[mode] = record
            for condition, u, h in (('old_702', A[:m].tocsr(), b[:m]), ('original_five_and_drift', A, b)):
                certificate = output/f'{mode}-{condition}-support.npz'
                item = solve_support(fast, u, h, zero, native, physical, seed, w, cutoff, p95, certificate)
                item['uses_added_reference_constraints'] = condition != 'old_702'
                record['comparison'][condition] = item
                atomic_json(output/'checkpoint.json', {**info, 'stage': 'condition_completed', 'cases': cases})
                print(json.dumps({'mode': mode, 'condition': condition,
                                  'distance_nm': item['target_distance_from_full_fast_nm'],
                                  'covers_sign_margin': item['covers_target_sign_margin'],
                                  'status': item['solver_status']}), flush=True)
    return cases


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    d = checked_result(args.parent, R83_SHA)
    verification = args.parent/'verification.json'
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    proof = json.loads(verification.read_text())
    assert receipt['result_sha256'] == R83_SHA and receipt['verification_sha256'] == digest(verification)
    assert proof['nontrivial_projection_duals'] == proof['verified_distance_inequalities'] == 2
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    info = {'parent_R83_result_sha256': R83_SHA, 'parent_R83_verification_sha256': digest(verification),
            'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(protocol),
            'theory_sha256': digest(protocol.with_name('theory.md')), 'raw_data_sha256': d['raw_data_sha256'],
            'original_readouts': d['original_readouts'], 'first_fold_outer_nm': d['first_fold_outer_nm'],
            'new_real_acquisitions': 0, 'fixed_budget_seconds': BUDGET_SECONDS,
            'per_support_lp_seconds': PER_PROJECTION_SECONDS, 'per_fast_row_seconds': PER_ROW_SECONDS,
            'controls': controls()}
    checkpoint = args.output/'checkpoint.json'
    atomic_json(checkpoint, {**info, 'stage': 'controls', 'cases': {}})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        cases = run(args.parent, d, args.output, info)
        status = 'completed'
    except TimeoutError:
        cases = json.loads(checkpoint.read_text())['cases']
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(args.output/'results.json', {**info, 'cases': cases, 'certification_status': status,
                'elapsed_seconds': time.monotonic()-start, 'checkpoint_sha256': digest(checkpoint)})


if __name__ == '__main__':
    main()
