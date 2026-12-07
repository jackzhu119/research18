"""Rebuild R85's grouped map, duals and raw candidates independently."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows, SECOND, audit_stencil
from p95_old_reference_joint_projection import R84_SHA, projection, stock
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import N, NE, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import check_link, dot, expanse, lower_bound, rank95, verify_rows
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_local_reference_repair import exact_native_changes
from verify_reference_necessity import weighted_pixels
from verify_shared_raw_rank_patterns import exact_depths_from_grid


RESULT_SHA = '4da8923c2ab22fa45e8657981dfd5bee1b4d3b4956f2ab6428c077e4585b6eaa'


def verify_columns(shared, A, b, target, fit, grouped):
    M, h, lo, hi, retained, ids, signs, counts = fit
    n = len(target)
    native = (-shared.link[:n, :shared.raw_width]).tocsr()
    response = M[len(b):len(b)+n, :-1]
    assert np.all(np.diff(retained) > 0)
    np.testing.assert_array_equal(h[:len(b)], b)
    assert (M[:len(b), :len(retained)] != A[:, retained]).nnz == 0
    assert M[:len(b), len(retained):].nnz == 0
    assert (response[:, :len(retained)] != native[:, retained]).nnz == 0
    assert (M[-n:, :-1] != -response).nnz == 0
    assert np.all(M[-2*n:, -1].toarray() == -1.)
    np.testing.assert_array_equal(lo[:-1], -hi[:-1])
    for j, poly in enumerate(shared.polynomials):
        pad = sum(abs(k-rat(float(k)))*rat(shared.caps[shared.count+i]) for i, k in poly)
        delta = target[j]-shared.constants[j]
        assert rat(h[len(b)+j]) >= delta+pad
        assert rat(h[len(b)+n+j]) >= -delta+pad
    if grouped:
        pixels = np.flatnonzero(ids >= 0)
        assert np.array_equal(pixels, np.setdiff1d(np.arange(shared.raw_width), retained))
        assert np.all(pixels < shared.count) and not np.any(np.isin(A.indices, pixels))
        assert np.all(shared.caps[pixels] == float(NE)) and np.all(np.abs(signs[pixels]) == 1)
        assert not np.any(signs[retained]) and not np.any(ids[retained] >= 0)
        group = response[:, len(retained):].tocsc()
        mapping = csr_matrix((signs[pixels], (ids[pixels], np.arange(len(pixels)))),
                             shape=(len(counts), len(pixels)))
        assert (native[:, pixels] != group@mapping).nnz == 0
        assert np.array_equal(counts, np.bincount(ids[pixels]))
        columns = set()
        for j, c in enumerate(counts.tolist()):
            first, last = group.indptr[j:j+2]
            weights = group.data[first:last].tolist()
            assert weights and weights[0] > 0.
            columns.add(tuple(zip(group.indices[first:last], weights, strict=True)))
            assert rat(hi[len(retained)+j]) >= c*NE
        assert len(columns) == len(counts)
    else:
        assert len(counts) == 0 and np.all(ids == -1) and not np.any(signs)
        np.testing.assert_array_equal(retained, np.arange(shared.raw_width))
    return int(np.count_nonzero(ids >= 0))


def verify_candidate(shared, fast, A, b, target, seed, vector, stored, retained, ids, signs, counts):
    x = shared.base.copy()
    x[retained] = vector[:len(retained)]
    for i in np.flatnonzero(ids >= 0):
        group = ids[i]
        x[i] = signs[i]*vector[len(retained)+group]/counts[group]
    x = np.clip(x, -shared.caps, shared.caps)
    z0, z1 = tuple(map(rat, shared.base)), tuple(map(rat, x))
    model = rational_rows(A, b)
    base, near = slacks(model, z0), slacks(model, z1)
    assert min(base) >= 0
    alpha = min((s/(s-t) for s, t in zip(base, near, strict=True) if t < 0), default=Fraction(1))
    assert alpha == decode(stored['line_fraction'])
    q = tuple((1-alpha)*a+alpha*b for a, b in zip(z0, z1, strict=True))
    margin = min(slacks(model, q))
    assert margin == decode(stored['minimum_raw_input_slack_nm']) >= 0
    assert all(abs(v) <= rat(cap) for v, cap in zip(q, shared.caps, strict=True))
    endpoint = exact_depths_from_grid(shared, x)
    delta = tuple((1-alpha)*a+alpha*b for a, b in zip(seed, endpoint, strict=True))
    actual = rank95([rat(z)+x for z, x in zip(shared.center, delta, strict=True)])
    p95 = rank95([rat(z)+x for z, x in zip(shared.center, target, strict=True)])
    gap = expanse(delta, target)
    assert abs(actual-p95) <= gap
    assert actual == decode(stored['actual_P95_exact_nm']) and float(actual) == stored['actual_P95_nm']
    assert gap == decode(stored['distance_exact_nm']) and (gap < -p95) == stored['in_sign_margin_ball']
    changes = exact_native_changes(shared, q)
    original = {int(i): shared.model.analytic[i]+v for i, v in zip(shared.image_indices, changes, strict=True)}
    audit = audit_stencil(original, 1, 3, 0, fast.cap2)
    if audit['at_first_pixel_yx'] is not None:
        audit['at_first_pixel_yx'] = list(audit['at_first_pixel_yx'])
    assert audit == stored['fast_three_point_audit']
    assert audit['known_stencils'] == sum(i%N <= N-3 and i+1 in original and i+2 in original for i in original)
    example = audit['at_first_pixel_yx']
    if example is not None:
        k = example[0]*N+example[1]
        value = dot(SECOND, [original[i] for i in range(k, k+3)])
        assert abs(value)-fast.cap2 == decode(audit['maximum_excess_exact_nm'])
    assert audit['violations'] > 0 and not stored['continuous_surface_certified']
    return {'distance_nm': float(gap), 'P95_nm': float(actual), 'retraction_fraction': float(alpha),
            'raw_fast_stencils': audit['known_stencils'], 'fast_three_point_excesses': audit['violations'],
            'largest_fast_three_point_excess_nm': audit['maximum_excess_nm']}


def verify_case(run, shared, fast, A, b, target, seed, physical, score, name, case):
    pack = projection(A, b, shared, target, seed, name == 'grouped')
    M, h, lo, hi, ids, group, signs, n = pack
    merged = verify_columns(shared, A, b, target, pack, name == 'grouped')
    assert len(n) == case['response_signatures'] and merged == case['merged_original_columns']
    assert len(ids) == case['retained_raw_columns'] and max(n, default=0) == case['largest_group']
    assert case['nonzeros'] == M.nnz and case['shape'] == list(M.shape)
    assert model_digest(M, h, np.c_[lo, hi]) == case['matrix_sha256']
    assert case['solver_status'] == 0 and case['returned_signed_dual']
    file = run/case['certificate']
    assert digest(file) == case['certificate_sha256']
    with np.load(file, allow_pickle=False) as forest:
        for key, value in (('retained_raw_columns', ids), ('raw_pixel_group_indices', group), ('raw_pixel_group_signs', signs),
                           ('members_in_each_group', n), ('ring_input_pixel_indices', shared.image_indices)):
            np.testing.assert_array_equal(forest[key], value)
        row = forest['signed_row_indices']
        weights = forest['signed_row_weights']
        assert len(row) == len(weights) and np.all(np.diff(row) > 0) and np.all((row >= 0) & (row < len(h)))
        assert np.all(np.isfinite(weights)) and np.all(weights < 0.)
        q = np.zeros(len(h))
        q[row] = weights
        size = len(target)
        direction = [rat(q[j+len(b)+size])-rat(q[j+len(b)]) for j in range(size)]
        norm = sum(map(abs, direction))
        proof = case['rank_free_support']
        published = {j: decode(v) for j, *v in proof['original_direction']}
        assert [published.get(i, 0) for i in range(size)] == direction
        assert norm == decode(proof['norm_l1']) > 0
        constant, cost = weighted_pixels(shared, direction)
        for i in np.flatnonzero(q[:len(b)]):
            u = rat(q[i])
            constant += u*rat(b[i])
            start, stop = A.indptr[i:i+2]
            for k, v in zip(A.indices[start:stop], A.data[start:stop], strict=True):
                cost[k] -= u*rat(v)
        base = constant+lower_bound(cost, -shared.caps, shared.caps)
        fourth, extra, counts = verify_rows(fast, cost, forest)
        ref, top = dot(direction, target), min(dot(direction, seed), dot(direction, physical))
        assert base <= base+fourth <= base+extra <= top
        assert [ref, base, base+fourth, base+extra, top] == [decode(proof[k]) for k in
               ('target_linear_value_nm', 'box_lower_nm', 'four_point_lower_nm', 'all_fast_lower_nm', 'known_physical_upper_nm')]
        edge = max(Fraction(0), (base+extra-ref)/norm)
        box = max(Fraction(0), (base-ref)/norm)
        assert edge == decode(case['full_fast_distance_lower_exact_nm']) and box == decode(case['box_distance_lower_exact_nm'])
        assert float(edge) == case['full_fast_distance_lower_nm']
        assert (edge >= -score) == case['excludes_sign_margin_ball']
        upper = min(expanse(physical, target), expanse(seed, target))
        assert edge <= upper and float(upper) == case['distance_upper_from_physical_surfaces_nm']
        trial = forest['numerical_projected_solution']
        assert float(trial[-1]) == case['numeric_distance_nm']
        candidate = verify_candidate(shared, fast, A, b, target, seed, trial, case['finite_original_candidate'], ids, group, signs, n)
    return {'old_box_distance_lower_nm': float(box), 'disjoint_four_point_distance_lower_nm': float((base+fourth-ref)/norm),
            'full_fast_distance_lower_nm': float(edge), 'physical_distance_upper_nm': float(upper),
            'covers_sign_margin': edge >= -score, 'lp_shape': case['shape'], 'lp_wall_seconds': case['lp_wall_seconds'],
            'raw_candidate': candidate, 'exact_certificate_sha256': case['certificate_sha256'], 'original_row_status_counts': counts}


def verify(run, archive):
    d = checked_result(run, RESULT_SHA)
    code = Path(__file__).with_name('p95_old_reference_joint_projection.py')
    s = json.loads((run/'status.json').read_text())
    assert s['state'] == 'completed' and s['return_code'] == 0 and s['result_sha256'] == RESULT_SHA
    assert digest(archive) == d['raw_data_sha256'] and digest(code) == d['program_sha256']
    assert digest(run/'protocol.md') == digest(code.with_name('protocol.md')) == d['protocol_sha256']
    assert digest(code.with_name('theory.md')) == d['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == d['checkpoint_sha256'] and json.loads(checkpoint.read_text())['cases'] == d['cases']
    assert d['certification_status'] == 'completed' and d['elapsed_seconds'] <= d['fixed_budget_seconds'] == 120.
    assert d['per_direct_LP_seconds'] == 16. and d['per_original_fast_row_seconds'] == .03125
    assert d['original_readouts'] == {'native': 65536, 'reference': 702, 'fixed_apertures': 216, 'new_real_measurements': 0}
    assert d['controls'] == {'raw_columns': 4, 'retained_original_column': 2, 'merged_free_signatures': 2,
                            'same_response_box_radius': .5, 'opposite_reading_cancels': True}
    control = Fraction(1, 4)
    assert abs(control-(-control)) == Fraction(1, 2) and control-control == 0
    p = run.parent/'round-84'
    old = checked_result(p, R84_SHA)
    note = json.loads((p/'archive_receipt.json').read_text())
    assert note['result_sha256'] == R84_SHA == d['parent_R84_result_sha256']
    assert note['verification_sha256'] == digest(p/'verification.json') == d['parent_R84_verification_sha256']
    model, A, b, target, seed, physical, score, controls, target_sha = stock(p, old)
    assert model_digest(A, b, model.caps) == d['old_raw_matrix_sha256']
    assert d['first_fold_outer_nm'] == old['first_fold_outer_nm'] and d['new_real_acquisitions'] == 0
    check_link(model)
    assert score == rank95([rat(c)+d for c, d in zip(model.center, target, strict=True)]) == decode(d['target_P95_exact_nm'])
    assert controls == d['R84_frozen_baselines'] and d['R82_target_certificate_sha256'] == target_sha
    fast = FastRows(model)
    replay = {name: verify_case(run, model, fast, A, b, target, seed, physical, score, name, case)
              for name, case in d['cases'].items()}
    assert set(replay) == {'direct', 'grouped'}
    return {'result_sha256': RESULT_SHA, 'source_archive_sha256': d['raw_data_sha256'],
            'verifier_sha256': digest(Path(__file__)), 'program_sha256': d['program_sha256'],
            'protocol_sha256': d['protocol_sha256'], 'theory_sha256': d['theory_sha256'],
            'checkpoint_sha256': d['checkpoint_sha256'], 'first_fold_outer_nm': d['first_fold_outer_nm'],
            'original_readouts': d['original_readouts'], 'target_P95_nm': float(score), 'signed_projection_duals': len(replay),
            'verified_sign_margin_exclusions': sum(a['covers_sign_margin'] for a in replay.values()),
            'exact_fast_row_replays': len(replay)*N, **verify_acquisition_units(run.parent), 'methods': replay}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'archive', 'output'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    v = verify(args.run, args.archive)
    atomic_json(args.output, v)
    print(json.dumps(v))


if __name__ == '__main__':
    main()
