"""Project one frozen adverse profile onto the original shared readout box."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import (BUDGET_SECONDS, PER_PROJECTION_SECONDS, PER_ROW_SECONDS,
    R82_SHA, box_support, curvature_replay, distance)
from p95_global_fast_row_rank_support import FastRows, audit_stencil
from p95_pair_cut_full_rank import quantile, rational_rows, segment_solution, slacks
from p95_reference_necessity import compose, dot, dual_residual
from p95_shared_raw_rank_patterns import (FixedReadings, N, NE, R62_SHA, R75_SHA, ReadoutOuter,
    SharedRaster, ceil_float, model_digest, rat, time_limit)
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_local_reference_repair import exact_native_changes
from verify_reference_necessity import RESULT_SHA as R84_SHA
from verify_shared_raw_rank_patterns import exact_depths_from_grid


def groups_for(response, free):
    """Group only exact copies of the same oriented response column."""
    response = response.tocsc()
    response.sort_indices()
    group_of = np.full(response.shape[1], -1, dtype=int)
    sign_of = np.zeros(response.shape[1], dtype=np.int8)
    lookup = {}
    choices = []
    for i in free:
        a, b = response.indptr[i:i+2]
        indices = tuple(response.indices[a:b].tolist())
        weights = response.data[a:b]
        if not indices:
            continue
        assert np.all(weights != 0.)
        sign = 1 if weights[0] > 0. else -1
        key = (indices, tuple((sign*weights).tolist()))
        j = lookup.get(key)
        if j is None:
            j = len(choices)
            lookup[key] = j
            choices.append(key)
        group_of[i], sign_of[i] = j, sign
    count = np.bincount(group_of[group_of >= 0], minlength=len(choices))
    rows, cols, vals = [], [], []
    for j, (indices, values) in enumerate(choices):
        rows.extend(indices)
        cols.extend([j]*len(indices))
        vals.extend(values)
    block = csr_matrix((vals, (rows, cols)), shape=(response.shape[0], len(choices)))
    return block, group_of, sign_of, count


def controls():
    B = csr_matrix([[1., -1., 1., 0.], [2., -2., 2., 1.]])
    block, index, sign, count = groups_for(B, np.array([0, 1, 3]))
    assert index.tolist() == [0, 0, -1, 1] and sign.tolist() == [1, -1, 0, 1]
    assert count.tolist() == [2, 1]
    box = Fraction(1, 4)
    for raw in ([box, -box, 0, -box], [box, box, -box, box], [-box, box, box, 0]):
        u = [raw[0]-raw[1], raw[3]]
        x = np.array(list(map(float, raw)))
        np.testing.assert_array_equal(B@x, (block@np.array(u, dtype=float))+B[:, 2].toarray().ravel()*x[2])
        assert all(abs(v) <= n*box for v, n in zip(u, count.tolist(), strict=True))
    assert 2*box == Fraction(1, 2) and box-box == 0
    return {'raw_columns': 4, 'retained_original_column': 2, 'merged_free_signatures': len(count),
            'same_response_box_radius': .5, 'opposite_reading_cancels': True}


def projection(A, b, shared, target, seed, compressed):
    length = len(target)
    width = shared.raw_width
    raw_response = (-shared.link[:length, :width]).tocsr()
    # The readout linker has the original raster weights and the rounded
    # polynomial coefficients, so no depth-variable linking rows are needed.
    if compressed:
        retained = np.union1d(np.unique(A.indices), np.arange(shared.count, width))
        free = np.setdiff1d(np.arange(shared.count), retained, assume_unique=True)
    else:
        retained, free = np.arange(width), np.array([], dtype=int)
    assert not np.any(np.isin(A.indices, free))
    assert np.all(shared.caps[free] == float(NE))
    group, membership, signs, count = groups_for(raw_response, free)
    caps = np.r_[shared.caps[retained], [ceil_float(int(n)*NE) for n in count]]
    S = hstack((raw_response[:, retained], group), format='csr')
    one = csr_matrix(-np.ones((length, 1)))
    original = hstack((A[:, retained], csr_matrix((A.shape[0], len(count)+1))), format='csr')
    system = vstack((original, hstack((S, one)), hstack((-S, one))), format='csr')
    system.sort_indices()
    pad = [sum(abs(a-rat(float(a)))*rat(shared.caps[shared.count+j]) for j, a in row)
           for row in shared.polynomials]
    rhs = np.r_[b, [ceil_float(side*(t-k)+rad) for side in (1, -1)
                   for t, k, rad in zip(target, shared.constants, pad, strict=True)]]
    lo = np.r_[-caps, 0.]
    hi = np.r_[caps, ceil_float(distance(target, seed))]
    raw_seed = shared.base
    groups_seed = np.zeros(len(count))
    has_group = membership >= 0
    np.add.at(groups_seed, membership[has_group], raw_seed[has_group]*signs[has_group])
    anchor = np.r_[raw_seed[retained], np.clip(groups_seed, -caps[len(retained):], caps[len(retained):]), hi[-1]]
    assert np.all(anchor >= lo) and np.all(anchor <= hi) and np.max(system@anchor-rhs) < 1.e-7
    return system, rhs, lo, hi, retained, membership, signs, count


def candidate_within_mask(fast, A, b, full, seed, target):
    shared = fast.shared
    start = tuple(map(rat, shared.base))
    finish = np.clip(full, -shared.caps, shared.caps)
    raw = tuple(map(rat, finish))
    endpoint = exact_depths_from_grid(shared, finish)
    lines = rational_rows(A, b)
    start_slack, end_slack = slacks(lines, start), slacks(lines, raw)
    point, parameter = segment_solution(start, raw, start_slack, end_slack)
    guard = min(slacks(lines, point))
    assert guard >= 0
    delta = tuple(v+parameter*(u-v) for v, u in zip(seed, endpoint, strict=True))
    score = quantile([rat(v)+d for v, d in zip(shared.center, delta, strict=True)])
    gap = distance(delta, target)
    target_score = quantile([rat(v)+d for v, d in zip(shared.center, target, strict=True)])
    assert abs(score-target_score) <= gap
    changes = exact_native_changes(shared, point)
    grid = {int(i): shared.model.analytic[i]+x for i, x in zip(shared.image_indices, changes, strict=True)}
    check = audit_stencil(grid, 1, 3, 0, fast.cap2)
    return {'line_fraction': encode_step(parameter), 'minimum_raw_input_slack_nm': encode_step(guard),
            'distance_exact_nm': encode_step(gap), 'actual_P95_exact_nm': encode_step(score),
            'actual_P95_nm': float(score), 'in_sign_margin_ball': gap < -target_score,
            'fast_three_point_audit': check, 'continuous_surface_certified': False}


def solve(A, b, fast, target, seed, physical, score, grouped, path):
    shared = fast.shared
    P, h, lo, hi, retained, membership, signs, count = projection(A, b, shared, target, seed, grouped)
    started = time.monotonic()
    fit = linprog(np.r_[np.zeros(P.shape[1]-1), 1.], A_ub=P, b_ub=h, bounds=np.c_[lo, hi],
                  method='highs-ipm', options={'time_limit': PER_PROJECTION_SECONDS,
                      'primal_feasibility_tolerance': 1.e-8, 'dual_feasibility_tolerance': 1.e-8})
    seconds = time.monotonic()-started
    slopes = getattr(getattr(fit, 'ineqlin', None), 'marginals', None)
    available = slopes is not None and np.all(np.isfinite(slopes))
    q = np.minimum(slopes, 0.) if available else np.zeros(P.shape[0])
    k = len(target)
    direction = tuple(rat(v)-rat(u) for u, v in zip(q[-2*k:-k], q[-k:], strict=True))
    norm = sum(map(abs, direction))
    stored = {'retained_raw_columns': retained, 'raw_pixel_group_indices': membership, 'raw_pixel_group_signs': signs,
              'members_in_each_group': count, 'signed_row_indices': np.flatnonzero(q), 'signed_row_weights': q[q != 0.],
              'ring_input_pixel_indices': shared.image_indices}
    box_gap, fast_gap = Fraction(0), Fraction(0)
    support = None
    if norm:
        zero, coefficients = compose(shared, direction)
        value, residual = dual_residual(A, b, coefficients, q[:A.shape[0]])
        lower = zero+value+box_support(residual, -shared.caps, shared.caps)
        four, whole, records = curvature_replay(fast, residual)
        stored.update(records)
        target_value = dot(direction, target)
        top = min(dot(direction, physical), dot(direction, seed))
        assert lower <= lower+four <= lower+whole <= top
        box_gap = max(Fraction(0), (lower-target_value)/norm)
        fast_gap = max(Fraction(0), (lower+whole-target_value)/norm)
        support = {'original_direction': [[i, *encode_step(v)] for i, v in enumerate(direction) if v],
                   'norm_l1': encode_step(norm), 'target_linear_value_nm': encode_step(target_value),
                   'box_lower_nm': encode_step(lower), 'four_point_lower_nm': encode_step(lower+four),
                   'all_fast_lower_nm': encode_step(lower+whole), 'known_physical_upper_nm': encode_step(top)}
    if fit.x is not None:
        stored['numerical_projected_solution'] = fit.x
        full = shared.base.copy()
        full[retained] = fit.x[:len(retained)]
        mapped = membership >= 0
        if np.any(mapped):
            loc = membership[mapped]
            full[mapped] = signs[mapped]*fit.x[len(retained)+loc]/count[loc]
        candidate = candidate_within_mask(fast, A, b, full, seed, target)
        assert box_gap <= decode(candidate['distance_exact_nm'])
    else:
        candidate = None
    out = path.with_name('.'+path.name)
    np.savez_compressed(out, **stored)
    out.replace(path)
    physical_distance = min(distance(seed, target), distance(physical, target))
    assert fast_gap <= physical_distance
    return {'shape': list(P.shape), 'nonzeros': P.nnz, 'matrix_sha256': model_digest(P, h, np.c_[lo, hi]),
            'solver_status': int(fit.status), 'solver_message': fit.message, 'lp_wall_seconds': seconds,
            'returned_signed_dual': bool(available), 'numeric_distance_nm': None if fit.fun is None else float(fit.fun),
            'retained_raw_columns': len(retained), 'merged_original_columns': int(np.sum(membership >= 0)),
            'response_signatures': len(count), 'largest_group': int(max(count, default=0)),
            'rank_free_support': support, 'box_distance_lower_exact_nm': encode_step(box_gap),
            'full_fast_distance_lower_exact_nm': encode_step(fast_gap), 'full_fast_distance_lower_nm': float(fast_gap),
            'distance_upper_from_physical_surfaces_nm': float(physical_distance),
            'excludes_sign_margin_ball': fast_gap >= -score, 'finite_original_candidate': candidate,
            'certificate': path.name, 'certificate_sha256': digest(path)}


def stock(parent, d):
    root = parent.parent
    r82 = checked_result(root/'round-82', R82_SHA)
    r75 = checked_result(root/'round-75', R75_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62', R62_SHA)), r75['methods']))
    source = r82['cases']['original_axes']['relative']['fast_curvature']['rank']
    assert digest(root/'round-82'/source['certificate']) == source['certificate_sha256']
    a = source['certified_only_in_depth_relaxation']
    target = tuple(map(decode, a['delta_depths_exact_nm']))
    score = quantile([rat(c)+v for c, v in zip(shared.center, target, strict=True)])
    assert score == decode(a['p95_exact_nm']) < 0
    A, b, _ = shared.original_rows(r75['methods']['original_axes']['native_sites_yx'], False)
    m = len(shared.common_rights)
    A, b = A[:m].tocsr(), b[:m]
    model_sha = model_digest(A, b, shared.caps)
    controls = {}
    for name, item in d['cases'].items():
        old = item['comparison']['old_702']
        assert model_sha == old['raw_constraint_system_sha256']
        assert digest(parent/old['certificate']) == old['certificate_sha256']
        L = decode(old['full_fast_directional_lower_exact_nm'])
        ws = {i: decode(co) for i, *co in item['unit_l1_centered_direction']}
        assert sum(map(abs, ws.values())) == 1
        difference = L-sum(w*target[i] for i, w in ws.items())
        controls[name] = {'direction_signed_gap_exact_nm': encode_step(difference),
                          'distance_lower_nm': float(max(Fraction(0), difference)),
                          'R84_certificate_sha256': old['certificate_sha256']}
    curve = root/'round-75'/r75['postrepair_witness_file']
    assert digest(curve) == r75['postrepair_witness_sha256']
    with np.load(curve, allow_pickle=False) as data:
        samples = data['original_axes_any_allowed_new_error_relative_depths_nm'].reshape(2, 108)[1]
        physical = tuple(rat(v)-rat(c) for v, c in zip(samples, shared.center, strict=True))
    seed = exact_depths_from_grid(shared, shared.base)
    return shared, A, b, target, seed, physical, score, controls, source['certificate_sha256']


def run(parent, source, output, metadata):
    shared, A, b, target, seed, physical, score, baselines, target_sha = stock(parent, source)
    fast = FastRows(shared)
    cases = {}
    fields = {'target_P95_exact_nm': encode_step(score), 'R82_target_certificate_sha256': target_sha,
              'R84_frozen_baselines': baselines, 'old_raw_matrix_sha256': model_digest(A, b, shared.caps)}
    atomic_json(output/'checkpoint.json', {**metadata, **fields, 'stage': 'raw_matrix', 'cases': cases})
    for method, compressed in (('direct', False), ('grouped', True)):
        record = solve(A, b, fast, target, seed, physical, score, compressed, output/f'{method}-old-box.npz')
        cases[method] = record
        atomic_json(output/'checkpoint.json', {**metadata, **fields, 'stage': 'method_complete', 'cases': cases})
        print(json.dumps({'method': method, 'shape': record['shape'], 'status': record['solver_status'],
                          'certified_distance_nm': record['full_fast_distance_lower_nm'],
                          'excludes_sign_margin': record['excludes_sign_margin_ball']}), flush=True)
    return {**fields, 'cases': cases}


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    parent = checked_result(args.parent, R84_SHA)
    verify = args.parent/'verification.json'
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['result_sha256'] == R84_SHA and receipt['verification_sha256'] == digest(verify)
    qualified = json.loads(verify.read_text())
    assert qualified['certified_support_LPs'] == 4 and qualified['old_only_exclusions'] == 1
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    header = {'parent_R84_result_sha256': R84_SHA, 'parent_R84_verification_sha256': digest(verify),
              'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(protocol),
              'theory_sha256': digest(protocol.with_name('theory.md')), 'raw_data_sha256': parent['raw_data_sha256'],
              'original_readouts': parent['original_readouts'], 'first_fold_outer_nm': parent['first_fold_outer_nm'],
              'fixed_budget_seconds': BUDGET_SECONDS, 'per_direct_LP_seconds': PER_PROJECTION_SECONDS,
              'per_original_fast_row_seconds': PER_ROW_SECONDS, 'new_real_acquisitions': 0, 'controls': controls()}
    ck = args.output/'checkpoint.json'
    atomic_json(ck, {**header, 'stage': 'controls', 'cases': {}})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        result = run(args.parent, parent, args.output, header)
        status = 'completed'
    except TimeoutError:
        result = json.loads(ck.read_text())
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(args.output/'results.json', {**header, **result, 'certification_status': status,
                'elapsed_seconds': time.monotonic()-start, 'checkpoint_sha256': digest(ck)})


if __name__ == '__main__':
    main()
