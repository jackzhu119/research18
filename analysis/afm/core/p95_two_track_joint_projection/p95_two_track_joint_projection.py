"""Test adaptive joint depth separation with each pair of old reference tracks."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_PROJECTION_SECONDS, PER_ROW_SECONDS, distance
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import R84_SHA, solve, stock
from p95_reference_track_ablation import R85_SHA, old_subset
from p95_shared_raw_rank_patterns import ceil_float, model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_track_ablation import RESULT_SHA as R86_SHA


PAIRS = ((0, 1), (0, 2), (1, 2))


def controls():
    """Shared scalar example where a frozen sum hides an exact separation."""
    distance_rows = [[1,0,-1],[0,1,-1],[-1,0,-1],[0,-1,-1]]
    distance_limit = [-.25,.25,.25,-.25]
    shared_rows = [[1,-1,0],[-1,1,0]]
    settings = {'bounds':[(-.25,.25),(-.25,.25),(0.,.5)], 'method':'highs'}
    joint = linprog([0,0,1],A_ub=distance_rows+shared_rows,b_ub=distance_limit+[0,0],**settings)
    loose = linprog([0,0,1],A_ub=distance_rows,b_ub=distance_limit,**settings)
    assert joint.status == loose.status == 0 and joint.fun == .25 and loose.fun == 0.
    assert np.dot([.5,.5],[-.25,.25]) == 0. and np.dot([.5,-.5],[-.25,.25]) == -.25
    return {'frozen_sum_signed_gap_nm':-.25, 'shared_adaptive_gap_nm':float(joint.fun),
            'free_channels_distance_nm':float(loose.fun)}


def adjusted_support(record, allowances, threshold):
    w = record['rank_free_support']
    fallback = Fraction(0)
    if w is None:
        penalty = fallback
        box = fast = fallback
        nonzero = 0
    else:
        direction = {i:decode(p) for i,*p in w['original_direction']}
        norm = sum(map(abs, direction.values()))
        assert norm == decode(w['norm_l1']) > 0
        penalty = sum(abs(a)*allowances[i] for i,a in direction.items())/norm
        box = max(fallback,decode(record['box_distance_lower_exact_nm'])-penalty)
        fast = max(fallback,decode(record['full_fast_distance_lower_exact_nm'])-penalty)
        nonzero = len(direction)
    assert box <= fast
    return {'aperture_allowance_exact_nm':encode_step(penalty), 'aperture_allowance_nm':float(penalty),
            'certified_box_distance_lower_exact_nm':encode_step(box), 'certified_box_distance_lower_nm':float(box),
            'certified_full_fast_distance_lower_exact_nm':encode_step(fast), 'certified_full_fast_distance_lower_nm':float(fast),
            'adaptive_direction_nonzeros':nonzero, 'excludes_sign_margin_ball':fast >= threshold}


def run(r86_dir, r86, output, header):
    root = r86_dir.parent
    parent84 = root/'round-84'
    r85_dir = root/'round-85'
    r85 = checked_result(r85_dir, R85_SHA)
    assert r86['parent_R85_result_sha256'] == R85_SHA
    archive = r85['cases']['grouped']
    assert digest(r85_dir/archive['certificate']) == archive['certificate_sha256']
    shared, full_A, full_b, target, seed, physical, q, _, target_sha = stock(parent84, checked_result(parent84, R84_SHA))
    assert target_sha == r85['R82_target_certificate_sha256']
    assert q == decode(r86['original_target_P95_exact_nm']) < 0
    threshold = -q
    allowances = tuple(map(decode, r86['aperture_precision']['aperture_margin_allowances_exact_nm']))
    assert len(allowances) == 108 and max(allowances) > 0
    assert model_digest(full_A, full_b, shared.caps) == r85['old_raw_matrix_sha256']
    stored = {tuple(c['kept_long_track_ids']): c for c in r86['cases']}
    assert all(pair in stored and not stored[pair]['excludes_fixed_sign_margin_ball'] for pair in PAIRS)
    exact_possible_upper = min(distance(seed,target),distance(physical,target))+max(allowances)
    old_proof = adjusted_support(archive, allowances, threshold)
    assert old_proof['excludes_sign_margin_ball']
    cases = []
    fields = {'target_R82_certificate_sha256':target_sha, 'original_target_P95_exact_nm':encode_step(q),
              'archive_R85_same_budget_certificate_sha256':archive['certificate_sha256'],
              'archive_R85_same_budget_full_reference':old_proof,
              'archived_compatible_surface_distance_upper_exact_nm':encode_step(exact_possible_upper),
              'archived_compatible_surface_distance_upper_nm':ceil_float(exact_possible_upper)}
    ck = output/'checkpoint.json'
    atomic_json(ck,{**header,**fields,'stage':'frozen_input_ready','cases':cases})
    fast = FastRows(shared)
    for pair in PAIRS:
        pin = stored[pair]
        A,b,ids,refs,peak,_ = old_subset(shared,pair)
        assert len(refs) == 470 and peak == decode(pin['original_peak_normalization_exact']) == 1
        assert model_digest(A,b,shared.caps) == pin['raw_system_sha256']
        leaf = ''.join(map(str,pair))
        ref_file = r86_dir/pin['certificate']
        assert digest(ref_file) == pin['certificate_sha256']
        with np.load(ref_file,allow_pickle=False) as old:
            np.testing.assert_array_equal(refs,old['retained_original_reference_indices'])
            np.testing.assert_array_equal(ids,old['retained_original_constraint_ids'])
        masks = output/f'pair-{leaf}-indices.npz'
        np.savez_compressed(masks,reference_input_indices=refs,original_constraint_input_indices=ids)
        result = solve(A,b,fast,target,seed,physical,q,True,output/f'pair-{leaf}-joint.npz')
        corrected = adjusted_support(result,allowances,threshold)
        assert decode(corrected['certified_full_fast_distance_lower_exact_nm']) <= exact_possible_upper
        old_cut = {'source_R86_case_sha256':pin['certificate_sha256'],
                   'fixed_direction_lower_nm':pin['rounding_adjusted_full_distance_nm'],
                   'fixed_direction_solver_status':pin['solver_status']}
        candidate = result['finite_original_candidate']
        finite_pass = candidate is not None and candidate['in_sign_margin_ball']
        cases.append({'kept_long_track_ids':list(pair),'reference_readouts':len(refs),
                      'raw_system_sha256':pin['raw_system_sha256'],'indices_file':masks.name,'indices_sha256':digest(masks),
                      'fixed_direction_baseline':old_cut,'joint_projection':result,'moment_adjusted_support':corrected,
                      'finite_candidate_reaches_frozen_open_ball':finite_pass})
        atomic_json(ck,{**header,**fields,'stage':'pair_complete','cases':cases})
        print(json.dumps({'tracks':list(pair),'lp_status':result['solver_status'],'matrix_shape':result['shape'],
                          'distance_lower_nm':corrected['certified_full_fast_distance_lower_nm'],
                          'excludes':corrected['excludes_sign_margin_ball'],'finite_candidate_in_ball':finite_pass}),flush=True)
    return {**fields,'cases':cases,'certified_pairs':[r['kept_long_track_ids'] for r in cases
            if r['moment_adjusted_support']['excludes_sign_margin_ball']]}


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    arg = parser.parse_args()
    old = checked_result(arg.parent,R86_SHA)
    check = arg.parent/'verification.json'
    note = json.loads((arg.parent/'archive_receipt.json').read_text())
    assert note['result_sha256'] == R86_SHA and note['verification_sha256'] == digest(check)
    proof = json.loads(check.read_text())
    assert proof['verified_subsets'] == 8 and proof['positive_local_certificates'] == 1
    protocol = Path(__file__).with_name('protocol.md')
    (arg.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_R86_result_sha256':R86_SHA,'parent_R86_verification_sha256':digest(check),
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
            'original_readouts':old['original_readouts'],'first_fold_outer_nm':old['first_fold_outer_nm'],
            'per_projection_seconds':PER_PROJECTION_SECONDS,'per_fast_row_seconds':PER_ROW_SECONDS,
            'total_budget_seconds':BUDGET_SECONDS,'new_real_acquisitions':0,'controls':controls()}
    checkpoint = arg.output/'checkpoint.json'
    atomic_json(checkpoint,{**base,'stage':'controls','cases':[]})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        r = run(arg.parent,old,arg.output,base)
        state = 'completed'
    except TimeoutError:
        r = json.loads(checkpoint.read_text())
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(arg.output/'results.json',{**base,**r,'certification_status':state,
                'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(checkpoint)})


if __name__ == '__main__':
    main()
