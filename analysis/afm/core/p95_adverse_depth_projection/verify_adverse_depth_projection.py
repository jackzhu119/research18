"""Replay the R83 distance certificates against the original readout geometry."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import R82_SHA, projection_problem, setup
from p95_global_fast_row_rank_support import FastRows, SECOND, THIRD
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import CONNECTION_PAD, N, NE, model_digest, rat
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_local_reference_repair import exact_native_changes
from verify_shared_raw_rank_patterns import exact_depths_from_grid


RESULT_SHA = 'c07ec09e193eb2fb3fc141a02af955cfad417c58d3ea85c6ee7337d37026f009'


def dot(a, b):
    return sum(i*j for i, j in zip(a, b, strict=True))


def lower_bound(coeff, lo, hi):
    return sum(min(x*rat(l), x*rat(h)) for x, l, h in zip(coeff, lo, hi, strict=True) if x)


def rank95(values):
    ordered = sorted(values)
    assert len(ordered) == 108
    return (7*ordered[101]+13*ordered[102])/20


def expanse(a, b):
    return max(abs(u-v) for u, v in zip(a, b, strict=True))


def check_link(shared):
    count = shared.weights.shape[0]
    assert count == 108 and shared.link.shape == (216, shared.raw_width+110)
    for j, (poly, constant) in enumerate(zip(shared.polynomials, shared.constants, strict=True)):
        p, q = shared.weights.indptr[j:j+2]
        weights = dict(zip(shared.weights.indices[p:q].tolist(), map(rat, shared.weights.data[p:q]), strict=True))
        terms = {**weights, **{shared.count+k: -v for k, v in poly}, shared.raw_width+j: Fraction(1)}
        for i, sign in ((j, 1), (j+count, -1)):
            p, q = shared.link.indptr[i:i+2]
            actual = dict(zip(shared.link.indices[p:q].tolist(), map(rat, shared.link.data[p:q]), strict=True))
            assert actual.keys() == terms.keys()
            rounding = sum(abs(actual[k]-sign*v)*rat(shared.caps[k])
                           for k, v in terms.items() if k < shared.raw_width)
            assert actual[shared.raw_width+j] == sign
            assert rat(shared.link_rights[i]) >= sign*constant+CONNECTION_PAD+rounding


def grouped_lower(A, b, samples, signed, end=None):
    cost = [Fraction(0)]*(A.shape[1]-1)+[Fraction(1)]
    value = Fraction(0)
    for i, coefficient in zip(samples, signed, strict=True):
        if end is not None and i >= end:
            continue
        q = rat(coefficient)
        assert q < 0
        value += q*rat(b[i])
        start, stop = A.indptr[i:i+2]
        for k, a in zip(A.indices[start:stop], A.data[start:stop], strict=True):
            cost[k] -= q*rat(a)
    return value, cost


def verify_rows(fast, normal, saved):
    box_repair = Fraction(0)
    full_repair = Fraction(0)
    r65 = saved['R65_multipliers']
    multipliers = saved['row_multipliers']
    status = saved['solver_row_statuses']
    individual = saved['row_signed_bounds_nm']
    assert r65.shape == (N, N-3) and multipliers.shape == (N, fast.W.shape[0])
    assert np.all(np.isfinite(multipliers)) and np.all(multipliers <= 0)
    assert np.all(np.isfinite(r65)) and status.shape == (N,) and individual.shape == (N, 3)
    costs, caps = fast.rows_of_residual(normal)
    for row, (c, cap) in enumerate(zip(costs, caps, strict=True)):
        assert (status[row] == -1) == (not any(c))
        assert status[row] == 0 or np.all(multipliers[row] == 0)
        limits = [NE]*N+[cap]
        def radius(part):
            return -dot(list(map(abs, part)), limits)
        low = radius(c)
        four = list(c)
        adjustment = Fraction(0)
        chosen = np.flatnonzero(r65[row])
        assert np.all(np.diff(chosen) >= 4)
        for i in chosen:
            q = rat(r65[row, i])
            adjustment -= q*fast.center_third[row][i]+abs(q)*fast.cap3
            for dx, factor in enumerate(THIRD):
                four[i+dx] += q*factor
        b4 = adjustment+radius(four)
        aggregate = list(c)
        reward = Fraction(0)
        for i in np.flatnonzero(multipliers[row]):
            q = rat(multipliers[row, i])
            reward += q*fast.rhs[row][i]
            p, z = fast.W.indptr[i:i+2]
            for k, v in zip(fast.W.indices[p:z], fast.W.data[p:z], strict=True):
                aggregate[k] -= q*int(v)
        whole = reward+radius(aggregate)
        assert list(map(float, (low, b4, whole))) == individual[row].tolist()
        box_repair += max(low, b4)-low
        full_repair += max(low, b4, whole)-low
    return box_repair, full_repair, {str(i): int(np.sum(status == i)) for i in np.unique(status)}


def verify_candidate(shared, fast, model, raw, limits, target, vector, recorded):
    u = np.clip(vector[:shared.raw_width], -shared.caps, shared.caps)
    start_z = tuple(map(rat, shared.base))
    end_z = tuple(map(rat, u))
    start = exact_depths_from_grid(shared, shared.base)
    end = exact_depths_from_grid(shared, u)
    encoded = rational_rows(raw, limits)
    s0 = slacks(encoded, start_z)+slacks(model.exact_rows, start)
    s1 = slacks(encoded, end_z)+slacks(model.exact_rows, end)
    assert min(s0) >= 0
    step = min((a/(a-b) for a, b in zip(s0, s1, strict=True) if b < 0), default=Fraction(1))
    assert step == decode(recorded['shared_raw_line_fraction'])
    retained = tuple((1-step)*a+step*b for a, b in zip(start_z, end_z, strict=True))
    delta = tuple((1-step)*a+step*b for a, b in zip(start, end, strict=True))
    margin = min(slacks(encoded, retained)+slacks(model.exact_rows, delta))
    assert margin == decode(recorded['minimum_encoded_row_slack_exact_nm']) >= 0
    score = rank95([rat(v)+t for v, t in zip(shared.center, delta, strict=True)])
    assert score == decode(recorded['P95_exact_nm']) and float(score) == recorded['P95_nm']
    gap = expanse(target, delta)
    assert gap == decode(recorded['distance_exact_nm'])
    assert abs(score-rank95([rat(v)+t for v, t in zip(shared.center, target, strict=True)])) <= gap
    native = exact_native_changes(shared, retained)
    values = {i: shared.model.analytic[i]+v for i, v in zip(shared.image_indices.tolist(), native, strict=True)}
    peak, coordinate, signed, failures, checked = Fraction(0), None, None, 0, 0
    for i in values:
        if i % N > N-3 or i+1 not in values or i+2 not in values:
            continue
        a = dot(SECOND, [values[k] for k in range(i, i+3)])
        diff = abs(a)-fast.cap2
        checked += 1
        failures += diff > 0
        if diff > peak:
            peak, coordinate, signed = diff, list(divmod(i, N)), a
    audit = recorded['original_known_fast_second_difference_audit']
    assert checked == audit['known_stencils'] and failures == audit['violations']
    assert peak == decode(audit['maximum_excess_exact_nm'])
    assert coordinate == audit['at_first_pixel_yx'] and signed == decode(audit['signed_value_at_peak_exact_nm'])
    assert failures and not recorded['continuous_surface_certified']
    return {'P95_nm': float(score), 'distance_nm': float(gap), 'step': float(step),
            'checked_fast_stencils': checked, 'fast_violations': failures, 'maximum_excess_nm': float(peak)}


def verify_case(run, shared, fast, domain, raw, rhs, target, physical, case):
    A, b, lo, hi = projection_problem(shared, raw, rhs, domain, target)
    assert model_digest(A, b, np.c_[lo, hi]) == case['system_sha256']
    assert list(A.shape) == case['matrix_shape']
    n = domain.width
    m = A.shape[0]-2*n
    for k, t in enumerate(target):
        for j, direction in ((m+k, 1), (m+n+k, -1)):
            p, q = A.indptr[j:j+2]
            assert A.indices[p:q].tolist() == [shared.raw_width+k, A.shape[1]-1]
            assert A.data[p:q].tolist() == [direction, -1.]
            assert rat(b[j]) >= direction*t
    score = rank95([rat(v)+t for v, t in zip(shared.center, target, strict=True)])
    assert score == decode(case['target_P95_exact_nm']) < 0
    seed = exact_depths_from_grid(shared, shared.base)
    assert min(slacks(rational_rows(raw, rhs), tuple(map(rat, shared.base)))) >= 0
    assert min(slacks(domain.exact_rows, physical)+slacks(domain.exact_rows, seed)) >= 0
    d0, dp = expanse(target, seed), expanse(target, physical)
    assert d0 == decode(case['analytic_seed_distance_exact_nm'])
    assert dp == decode(case['R75_witness_distance_exact_nm'])
    assert case['physical_distance_upper_nm'] == float(min(d0, dp))
    cert = run/case['certificate']
    assert digest(cert) == case['certificate_sha256']
    with np.load(cert, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['original_pixel_indices'], shared.image_indices)
        raw_ids, slopes = saved['dual_row_index'], saved['dual_multiplier']
        assert np.all(np.diff(raw_ids) > 0) and np.all((0 <= raw_ids) & (raw_ids < A.shape[0]))
        assert len(raw_ids) == len(slopes) and np.all(np.isfinite(slopes))
        s, residual = grouped_lower(A, b, raw_ids, slopes)
        v0 = s+lower_bound(residual, lo, hi)
        add4, add_row, statuses = verify_rows(fast, residual, saved)
        v1, v2 = v0+add4, v0+add_row
        assert v0 == decode(case['rational_box_projection_lower_exact_nm'])
        assert v1 == decode(case['R65_disjoint_lower_exact_nm'])
        assert v2 == decode(case['all_fast_rows_lower_exact_nm'])
        assert v0 <= v1 <= v2 <= min(d0, dp)
        direct, without = grouped_lower(A, b, raw_ids, slopes, m)
        # Add the distance-row coefficients to the weighted-depth objective,
        # then remove s entirely. This independently reconstructs the cut.
        w = [Fraction(0)]*n
        for i, a in zip(raw_ids, slopes, strict=True):
            if i >= m:
                j, k = divmod(int(i)-m, n)
                w[k] += (2*j-1)*rat(a)
        without = without[:-1]
        for i, v in enumerate(w, start=shared.raw_width):
            without[i] += v
        assert without == residual[:-1]
        bound = direct+lower_bound(without, lo[:-1], hi[:-1])+add_row
        cut = case['global_depth_cut']
        normalized = Fraction(0)
        if any(w):
            assert w == [dict((j, decode(x)) for j, *x in cut['direction']).get(k, 0) for k in range(n)]
            assert bound == decode(cut['centered_lower_exact_nm'])
            assert bound <= min(dot(w, seed), dot(w, physical))
            norm = sum(map(abs, w))
            normalized = (bound-dot(w, target))/norm
            assert normalized == decode(cut['normalized_distance_lower_exact_nm'])
        else:
            assert cut is None and bound <= 0
        final = max(Fraction(0), v2, normalized)
        assert final == decode(case['distance_lower_exact_nm'])
        assert float(final) == case['distance_lower_nm']
        assert case['strictly_excludes_frozen_vector'] == (final > 0)
        assert case['excludes_entire_sign_margin_ball'] == (final >= -score)
        reached = case['exact_finite_candidate']
        if 'numeric_solution' in saved.files:
            assert case['solver_status'] == 0 and case['dual_returned'] and len(slopes) > 0
            candidate = verify_candidate(shared, fast, domain, raw, rhs, target, saved['numeric_solution'], reached)
        else:
            assert reached is None and not case['dual_returned'] and len(slopes) == 0
            assert case['solver_status'] in (1, 4)
            candidate = None
    return {'distance_lower_nm': float(final), 'box_lower_nm': float(v0), 'disjoint_lower_nm': float(v1),
            'full_row_lower_nm': float(v2), 'best_physical_distance_nm': float(min(d0, dp)),
            'target_P95_nm': float(score), 'exclusion_exceeds_sign_margin': final >= -score,
            'solver_status': case['solver_status'], 'lp_wall_seconds': case['projection_seconds'],
            'fast_row_status_counts': statuses, 'centered_cut_support_size': sum(x != 0 for x in w),
            'row_certificate_sha256': case['certificate_sha256'], 'candidate': candidate}


def verify(run, archive):
    d = checked_result(run, RESULT_SHA)
    program = Path(__file__).with_name('p95_adverse_depth_projection.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state'] == 'completed' and status['result_sha256'] == RESULT_SHA and status['return_code'] == 0
    assert digest(program) == d['program_sha256'] and digest(archive) == d['raw_data_sha256']
    assert digest(run/'protocol.md') == digest(program.with_name('protocol.md')) == d['protocol_sha256']
    assert digest(program.with_name('theory.md')) == d['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == d['checkpoint_sha256']
    assert json.loads(checkpoint.read_text())['cases'] == d['cases']
    assert d['certification_status'] == 'completed' and d['elapsed_seconds'] <= d['fixed_budget_seconds'] == 120.
    assert d['per_projection_seconds'] == 16. and d['per_fast_row_seconds'] == .03125
    assert d['new_real_acquisitions'] == 0
    assert d['original_readouts'] == {'native': 65536, 'reference': 702, 'fixed_apertures': 216, 'new_real_measurements': 0}
    assert d['controls'] == {'opposite_distance_nm': .2, 'coincident_distance_nm': 0.,
                            'rank_exchange_control_nm': .25, 'uniform_shift_attains_Lipschitz_constant': True}
    # The opposite target gives two incompatible scalar intervals until r >= 0.2.
    a, b = (Fraction(-1, 5), Fraction(1, 5))
    assert (b-a)/2 == Fraction(1, 5) and (a-a)/2 == 0
    prior = run.parent/'round-82'
    note = json.loads((prior/'archive_receipt.json').read_text())
    assert note['results_sha256'] == R82_SHA == d['parent_result_sha256']
    assert note['verification_sha256'] == digest(prior/'verification.json') == d['parent_verification_sha256']
    parent = checked_result(prior, R82_SHA)
    assert d['first_fold_outer_nm'] == parent['first_fold_outer_nm']
    cases = {}
    fast = None
    for shared, layout, mode, model, raw, rhs, target, physical, source in setup(prior, parent):
        if fast is None:
            check_link(shared)
            fast = FastRows(shared)
        item = d['cases'][layout][mode]
        assert item['parent_R82_rank_certificate_sha256'] == source['certificate_sha256']
        assert item['inherited_physical_minimum_bracket_nm'] == [source['replayed_full_model_lower_nm'],
                                                               source['known_physical_attained_upper_nm']]
        cases.setdefault(layout, {})[mode] = verify_case(run, shared, fast, model, raw, rhs, target, physical, item)
    assert sum(map(len, cases.values())) == 4
    flat = [case for modes in cases.values() for case in modes.values()]
    return {'result_sha256': RESULT_SHA, 'source_archive_sha256': d['raw_data_sha256'],
            'verifier_sha256': digest(Path(__file__)), 'program_sha256': d['program_sha256'],
            'checkpoint_sha256': d['checkpoint_sha256'], 'protocol_sha256': d['protocol_sha256'],
            'theory_sha256': d['theory_sha256'], 'first_fold_outer_nm': d['first_fold_outer_nm'],
            'checked_original_readouts': d['original_readouts'], 'four_physical_target_distances_checked': True,
            'nontrivial_projection_duals': sum(case['centered_cut_support_size'] > 0 for case in flat),
            'exact_fast_row_replays': 4*N, 'verified_distance_inequalities': sum(case['exclusion_exceeds_sign_margin'] for case in flat),
            **verify_acquisition_units(run.parent), 'methods': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('run', 'archive', 'output'):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    result = verify(args.run, args.archive)
    atomic_json(args.output, result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
