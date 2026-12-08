"""Replay the archived support and both R91 numerical representations exactly."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows, box_min, certified_row, disjoint_bound
from p95_shared_raw_rank_patterns import N, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot, expanse, lower_bound, rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_nested_coverage_support import RESULT_SHA as R90_SHA
from verify_reference_necessity import weighted_pixels
from verify_sparse_reference_support import RESULT_SHA as R88_SHA, replay_transport


RESULT_SHA = '181b9cd51165111c5b009701a6966b06ea0c8137d480176862598257fc6bd898'
RAW_SHA = '0059afb1bb9c61377918903fe5847ce3f4cccf4cfead521de56ad3235899ff88'


def frozen_system(run, previous):
    parent = run.parent
    p88 = parent/'round-88'
    shared, A, b, target, seed, physical, score, allow, refs, ids, *_ = stock_coverage(p88, checked_result(p88, R88_SHA))
    p90 = parent/'round-90'
    table = p90/previous['design_file']
    assert digest(table) == previous['design_sha256']
    with np.load(table, allow_pickle=False) as z:
        np.testing.assert_array_equal(refs, z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids, z['original_constraint_input_indices'])
        subset = z['nested_equal_coverage'].copy()
    assert len(subset) == 112 and set(previous['pinned_reference_indices']) <= set(subset.tolist())
    assert max(abs(shared.model.theta_signals[i]) for i in subset) == 1
    row_input = np.isin(ids, subset)|(ids >= 702)
    rows = np.repeat(row_input, 2)
    source = next(c for c in previous['cases'] if c['design'] == 'nested_equal_coverage')
    M, h = A[rows].tocsr(), b[rows]
    assert model_digest(M, h, shared.caps) == source['original_row_mask_sha256']
    return shared, M, h, subset, ids[row_input], target, seed, physical, score, allow, source


def residual_from_signed(A, b, cost, ids, multipliers):
    assert len(ids) == len(multipliers) and np.all(np.diff(ids) > 0)
    assert np.all((ids >= 0)&(ids < len(b))) and np.all(np.isfinite(multipliers)) and np.all(multipliers < 0)
    r = list(cost)
    shift = Fraction(0)
    for i, v in zip(ids, multipliers, strict=True):
        q = rat(v)
        shift += q*rat(b[i])
        start, stop = A.indptr[i:i+2]
        for j, w in zip(A.indices[start:stop], A.data[start:stop], strict=True):
            r[j] -= q*rat(w)
    return shift, r


def penalties(shared, residual, columns, norm, record):
    image = shared.count
    ref = image+3*N
    assert ref+11 == shared.raw_width
    original = set(columns.tolist())
    endpoints = {'row_constrained_native': [i for i in range(image) if i in original],
                 'omitted_native': [i for i in range(image) if i not in original],
                 'raw_line_polynomials': range(image, ref), 'reference_baselines': range(ref, ref+10),
                 'reference_peak_residual': [ref+10]}

    def weighted(j):
        return abs(residual[j])*rat(shared.caps[j])/norm

    sums = {k: sum(map(weighted, indices)) for k, indices in endpoints.items()}
    for key, value in sums.items():
        assert value == decode(record[key]['exact_nm']) and float(value) == record[key]['nm']
    by_order = [sum(weighted(j) for j in range(image+k, ref, 3)) for k in range(3)]
    assert sum(by_order) == sums['raw_line_polynomials']
    return {**{k: float(v) for k, v in sums.items()}, 'raw_line_by_order_nm': list(map(float, by_order))}


def power_ceiling(v):
    mantissa, exponent = math.frexp(v)
    return math.ldexp(1., exponent-int(mantissa == .5)) if v else 1.


def audit_round(run, case, coupled, A, b, active, w, intercept, cost, target, seed, physical, score, allow):
    shared = coupled.shared
    data_path = run/case['certificate']
    assert digest(data_path) == case['certificate_sha256']
    assert case['solver_status'] == 1 and 'Time limit reached' in case['solver_message']
    assert 8. <= case['lp_wall_seconds'] < 9. and case['returned_signed_dual'] is False
    assert case['finite_original_candidate'] is None and case['numeric_signed_distance_nm'] is None
    narrow = A[:, active].tocsr()
    caps = shared.caps[active]
    c = np.array([float(cost[j]) for j in active])
    label = case['method']
    p = narrow.indptr
    k = np.repeat(np.arange(narrow.shape[0]), np.diff(p))
    if label == 'original_units':
        S,T,C = np.ones_like(caps), np.ones_like(b), 1.
    else:
        assert label == 'power_of_two'
        S = np.array([power_ceiling(v) for v in caps])
        v = narrow.data*S[narrow.indices]
        T = np.array([power_ceiling(max(abs(b[i]), max(np.abs(v[p[i]:p[i+1]]), default=0.))) for i in range(len(b))])
        C = power_ceiling(max(np.abs(c*S)))
    scaled = narrow.data*S[narrow.indices]/T[k]
    B = csr_matrix((scaled, narrow.indices, p), shape=narrow.shape)
    e, radius, objective = b/T, caps/S, c*S/C
    np.testing.assert_array_equal(B.data*T[k]/S[B.indices], narrow.data)
    np.testing.assert_array_equal(e*T, b)
    np.testing.assert_array_equal(radius*S, caps)
    np.testing.assert_array_equal(objective*C/S, c)
    assert list(narrow.shape) == case['matrix_shape'] == [5752,2811]
    assert model_digest(B, e, radius) == case['scaled_matrix_sha256']
    assert [np.min(np.abs(scaled[scaled!=0.])),np.max(np.abs(scaled))] == case['scaled_nonzero_coefficient_range']
    assert min(np.abs(scaled[scaled!=0.])) > 1.e-12
    with np.load(data_path, allow_pickle=False) as stored:
        assert 'numerical_scaled_solution' not in stored.files
        for name, expected in (('optimization_original_columns',active), ('column_scales',S),
                               ('row_scales',T), ('objective_scale',C)):
            np.testing.assert_array_equal(stored[name], expected)
        q, ids = stored['signed_original_multipliers'], stored['signed_original_row_indices']
        assert q.size == ids.size == stored['scaled_multipliers'].size == 0
        shift, residual = residual_from_signed(A, b, cost, ids, q)
        assert shift == decode(case['original_row_shift_exact_nm']) == 0
        free = np.setdiff1d(np.arange(shared.raw_width), active, assume_unique=True)
        assert -sum(abs(cost[j])*rat(shared.caps[j]) for j in free) == decode(case['omitted_box_term_exact_nm'])
        norm = sum(map(abs,w))
        shares = penalties(shared, residual, active, norm, case['original_box_penalties'])
        weights, limits = coupled.rows_of_residual(residual)
        box = intercept+shift+lower_bound(residual,-shared.caps,shared.caps)
        x3 = x4 = Fraction(0)
        a3, a4, states = (stored[key] for key in ('R65_multipliers','row_multipliers','solver_row_statuses'))
        assert len(a3) == len(a4) == len(states) == N
        row_values = []
        for i,(c0, cap) in enumerate(zip(weights,limits,strict=True)):
            z0 = box_min(c0,cap)
            z3 = disjoint_bound(c0,cap,coupled.cap3,coupled.center_third[i],a3[i])
            z4 = certified_row(coupled.W,coupled.rhs[i],c0,cap,a4[i])
            row_values.append(list(map(float,(z0,z3,z4))))
            x3 += max(z0,z3)-z0
            x4 += max(z0,z3,z4)-z0
        np.testing.assert_array_equal(stored['row_signed_bounds_nm'],row_values)
    outer = case['rank_free_support']
    pivot = dot(w,target)
    cap = min(dot(w,seed),dot(w,physical))
    assert box <= box+x3 <= box+x4 <= cap
    assert [box,box+x3,box+x4,cap,pivot,norm] == [decode(outer[k]) for k in
        ('box_lower_exact_nm','four_point_lower_exact_nm','all_fast_lower_exact_nm','physical_directional_upper_exact_nm',
         'target_linear_value_nm','norm_l1')]
    err = dot(list(map(abs,w)),allow)/norm
    bound = max(Fraction(0),(box+x4-pivot)/norm-err)
    certificate = case['moment_adjusted_support']
    assert err == decode(certificate['aperture_allowance_exact_nm'])
    assert bound == decode(certificate['certified_full_fast_distance_lower_exact_nm']) == 0
    assert max(Fraction(0),(box-pivot)/norm-err) == decode(certificate['certified_box_distance_lower_exact_nm']) == 0
    assert certificate['excludes_sign_margin_ball'] is False and bound < -score
    return {'solver_status':case['solver_status'],'wall_seconds':case['lp_wall_seconds'],'available_primary_multiplier_count':len(ids),
            'finite_original_candidate':False,'matrix_sha256':case['scaled_matrix_sha256'],'curvature_rows':N,
            'rigorous_distance_lower_nm':float(bound),'no_primary_multiplier_box_penalties_nm':shares,
            'certificate_sha256':case['certificate_sha256']}


def verify(run, raw):
    d = checked_result(run,RESULT_SHA)
    core = Path(__file__).parent
    assert digest(raw) == d['raw_data_sha256'] == RAW_SHA
    assert digest(core/'p95_coverage_dual_condition.py') == d['program_sha256']
    assert digest(run/'protocol.md') == digest(core/'protocol.md') == d['protocol_sha256']
    assert digest(core/'theory.md') == d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck) == d['checkpoint_sha256'] and json.loads(ck.read_text())['cases'] == d['cases']
    assert d['certification_status'] == 'completed' and d['elapsed_seconds'] < d['total_budget_seconds'] == 120.
    assert d['per_method_main_seconds'] == 8. and d['maximum_main_seconds'] == 16. and d['per_fast_row_seconds'] == .03125
    assert d['common_HiGHS_matrix_coefficient_floor'] == 1.e-12
    toy = d['controls']
    assert all(decode(v)==Fraction(1,2) for v in toy['exact_minimum_nm'].values())
    bad = -1+Fraction(1,2**20)
    assert rat(toy['perturbed_multiplier']) == bad
    assert (1+bad)*2**20 == rat(toy['perturbed_box_penalty_nm']) == 1
    assert -bad/2-1 == rat(toy['perturbed_directional_bound_nm']) < 0
    p90 = run.parent/'round-90'
    d90 = checked_result(p90,R90_SHA)
    v90 = p90/'verification.json'
    a90 = json.loads((p90/'archive_receipt.json').read_text())
    assert a90['result_sha256'] == R90_SHA == d['parent_R90_result_sha256']
    assert a90['verification_sha256'] == digest(v90) == d['parent_R90_verification_sha256']
    verify90 = json.loads(v90.read_text())
    assert d['archived_certified_layouts'] == verify90['certified_designs'] == ['restricted_dual_support']
    shared,A,b,ref,idx,target,seed,physical,score,allow,case90 = frozen_system(run,d90)
    assert score == decode(d['original_target_P95_exact_nm']) == rank95([rat(u)+v for u,v in zip(shared.center,target,strict=True)])
    assert -float(score) == d['sign_margin_nm']
    assert list(A.shape) == d['original_system_shape'] and model_digest(A,b,shared.caps) == d['original_system_sha256']
    assert d['physical_distance_upper_nm'] == float(min(expanse(seed,target),expanse(physical,target))+max(allow))
    assert d['first_fold_outer_nm'] == d90['first_fold_outer_nm']
    masks = run/d['masks']
    assert digest(masks) == d['masks_sha256'] and len(ref) == d['reference_readouts'] == 112
    with np.load(masks,allow_pickle=False) as m:
        np.testing.assert_array_equal(ref,m['reference_indices'])
        np.testing.assert_array_equal(idx,m['original_constraint_ids'])
    step = case90['stages'][0]
    assert step['solver_status']==0 and len(case90['stages'])==4
    old_certificate = p90/step['certificate']
    old = d['archived_equal_coverage']
    assert digest(old_certificate) == old['source_certificate_sha256'] == step['certificate_sha256']
    assert step['numeric_relaxed_distance_nm'] == old['numeric_relaxed_distance_nm']
    assert d['original_direction'] == step['rank_free_support']['original_direction']
    sparse = {j: decode(v) for j,*v in d['original_direction']}
    assert len(sparse) == 15
    w = tuple(sparse.get(j,Fraction(0)) for j in range(len(target)))
    intercept, cost = weighted_pixels(shared,w)
    norm = sum(map(abs,w))
    columns = np.unique(A.indices)
    fast = FastRows(shared)
    q = np.zeros(len(b))
    with np.load(old_certificate,allow_pickle=False) as z:
        indices, values = z['signed_original_full_row_indices'],z['signed_row_weights']
        select = indices < len(b)
        q[indices[select]] = values[select]
        replay = replay_transport(fast,A,b,q,z,step,target,allow,score,old)
    nz = np.flatnonzero(q)
    _, residual = residual_from_signed(A,b,cost,nz,q[nz])
    penalty = penalties(shared,residual,columns,norm,old['original_box_penalties'])
    assert [c['method'] for c in d['cases']] == ['original_units','power_of_two']
    methods = {c['method']:audit_round(run,c,fast,A,b,columns,w,intercept,cost,target,seed,physical,score,allow) for c in d['cases']}
    best = decode(old['certified_full_fast_distance_lower_exact_nm'])
    assert best == decode(d['best_certified_distance_lower_exact_nm'])
    assert float(best) == replay['moment_adjusted_distance_lower_nm'] == d['best_certified_distance_lower_nm']
    assert best < -score and d['coverage_excludes_frozen_open_ball'] is False
    units = verify_acquisition_units(run.parent)
    assert units['registered_R39_acquisitions'] == d['prior_registered_R39_acquisitions'] == 18
    assert units['prior_R55_replay_ids'] == d['prior_R55_replay_ids'] and units['new_real_acquisitions']==d['new_real_acquisitions']==0
    assert d['original_readouts'] == {'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':d['program_sha256'],
            'source_archive_sha256':RAW_SHA,'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'target_P95_nm':float(score),'reference_readouts':len(ref),
            'fixed_direction_apertures':len(sparse),'verification_status':'completed','verified_primary_methods':len(methods),
            'exact_fast_row_supports':N*(1+len(methods)),'old_active_signed_observation_rows':len(nz),
            'original_readouts':d['original_readouts'],'first_fold_outer_nm':d['first_fold_outer_nm'],
            'strict_distance_lower_nm':float(best),'physical_distance_upper_nm':d['physical_distance_upper_nm'],
            'archived_numeric_distance_nm':old['numeric_relaxed_distance_nm'], 'archived_weighted_box_penalties_nm':penalty,
            'archived_adjusted_box_lower_nm':old['certified_box_distance_lower_nm'],'methods':methods,**units}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('run','raw','output'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    result=verify(args.run,args.raw)
    atomic_json(args.output,result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
