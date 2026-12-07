"""Replay R87's projection certificates and distinguish solver time limits."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import R84_SHA, projection, stock
from p95_reference_track_ablation import R85_SHA, old_subset
from p95_shared_raw_rank_patterns import N, ceil_float, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import expanse, rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_old_reference_joint_projection import verify_case, verify_columns
from verify_reference_track_ablation import RESULT_SHA as R86_SHA


RESULT_SHA = 'a88ae588b9bcc756ace832eb8a6b8fcc7fa0ba294dd5ad7cfa3ee1576ad6caaf'


def adjustments(joint, corrected, e, margin):
    support = joint['rank_free_support']
    if support is None:
        count, error = 0, Fraction(0)
    else:
        w = {j: decode(a) for j, *a in support['original_direction']}
        norm = sum(map(abs, w.values()))
        assert norm == decode(support['norm_l1']) > 0
        count = len(w)
        error = sum(e[j]*abs(v) for j, v in w.items())/norm
    box = max(Fraction(0), decode(joint['box_distance_lower_exact_nm'])-error)
    fast = max(Fraction(0), decode(joint['full_fast_distance_lower_exact_nm'])-error)
    assert box <= fast
    assert corrected['adaptive_direction_nonzeros'] == count
    for key, value in (('aperture_allowance', error), ('certified_box_distance_lower', box),
                       ('certified_full_fast_distance_lower', fast)):
        assert value == decode(corrected[key+'_exact_nm'])
        assert float(value) == corrected[key+'_nm']
    assert (fast >= margin) == corrected['excludes_sign_margin_ball']
    return float(fast)


def check_time_limit(run, shared, A, b, target, seed, case):
    assert case['solver_status'] == 1 and not case['returned_signed_dual']
    assert case['numeric_distance_nm'] is None
    assert case['rank_free_support'] is case['finite_original_candidate'] is None
    assert decode(case['box_distance_lower_exact_nm']) == decode(case['full_fast_distance_lower_exact_nm']) == 0
    assert not case['excludes_sign_margin_ball']
    fit = projection(A, b, shared, target, seed, True)
    matrix, rhs, lo, hi, ids, groups, signs, counts = fit
    assert verify_columns(shared, A, b, target, fit, True) == case['merged_original_columns']
    assert model_digest(matrix, rhs, np.c_[lo, hi]) == case['matrix_sha256']
    assert case['shape'] == list(matrix.shape) and matrix.nnz == case['nonzeros']
    assert len(ids) == case['retained_raw_columns'] and len(counts) == case['response_signatures']
    p = run/case['certificate']
    assert digest(p) == case['certificate_sha256']
    with np.load(p, allow_pickle=False) as blob:
        for k, v in (('retained_raw_columns',ids),('raw_pixel_group_indices',groups),('raw_pixel_group_signs',signs),
                     ('members_in_each_group',counts),('ring_input_pixel_indices',shared.image_indices)):
            np.testing.assert_array_equal(blob[k], v)
        assert not blob['signed_row_indices'].size and not blob['signed_row_weights'].size
        assert 'numerical_projected_solution' not in blob.files and 'row_multipliers' not in blob.files
    return {'lp_shape':list(matrix.shape), 'lp_wall_seconds':case['lp_wall_seconds'],
            'raw_candidate':None, 'exact_certificate_sha256':case['certificate_sha256']}


def verify(run, archive):
    d = checked_result(run, RESULT_SHA)
    program = Path(__file__).with_name('p95_two_track_joint_projection.py')
    s = json.loads((run/'status.json').read_text())
    assert s['state'] == 'completed' and s['return_code'] == 0 and s['result_sha256'] == RESULT_SHA
    assert digest(archive) == d['raw_data_sha256'] and digest(program) == d['program_sha256']
    assert digest(run/'protocol.md') == digest(program.with_name('protocol.md')) == d['protocol_sha256']
    assert digest(program.with_name('theory.md')) == d['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == d['checkpoint_sha256'] and json.loads(checkpoint.read_text())['cases'] == d['cases']
    assert d['certification_status'] == 'completed' and d['elapsed_seconds'] <= d['total_budget_seconds'] == 120.
    assert d['per_projection_seconds'] == 16. and d['per_fast_row_seconds'] == .03125
    assert d['new_real_acquisitions'] == 0
    assert d['original_readouts'] == {'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    q = Fraction(1,4)
    assert max(abs(0+q),abs(0-q)) == q and max(abs(-q+q),abs(q-q)) == 0
    assert d['controls'] == {'frozen_sum_signed_gap_nm':float(-q),'shared_adaptive_gap_nm':float(q),
                            'free_channels_distance_nm':0.}
    root = run.parent
    run86 = root/'round-86'
    d86 = checked_result(run86, R86_SHA)
    r86 = json.loads((run86/'archive_receipt.json').read_text())
    assert r86['result_sha256'] == R86_SHA == d['parent_R86_result_sha256']
    p86 = run86/'verification.json'
    assert r86['verification_sha256'] == digest(p86) == d['parent_R86_verification_sha256']
    assert json.loads(p86.read_text())['verified_subsets'] == 8
    assert d['first_fold_outer_nm'] == d86['first_fold_outer_nm']
    p84 = root/'round-84'
    shared, A0, b0, target, seed, physical, score, _, target_sha = stock(p84, checked_result(p84, R84_SHA))
    assert score == rank95([rat(c)+v for c,v in zip(shared.center,target,strict=True)])
    assert score == decode(d['original_target_P95_exact_nm']) == decode(d86['original_target_P95_exact_nm']) < 0
    assert target_sha == d['target_R82_certificate_sha256']
    allowances = list(map(decode, d86['aperture_precision']['aperture_margin_allowances_exact_nm']))
    assert len(allowances) == 108 and all(a >= 0 for a in allowances)
    top = min(expanse(seed,target),expanse(physical,target))+max(allowances)
    assert top == decode(d['archived_compatible_surface_distance_upper_exact_nm'])
    assert ceil_float(top) == d['archived_compatible_surface_distance_upper_nm']
    p85 = root/'round-85'
    old = checked_result(p85,R85_SHA)
    assert model_digest(A0,b0,shared.caps) == old['old_raw_matrix_sha256']
    prior = old['cases']['grouped']
    assert digest(p85/prior['certificate']) == prior['certificate_sha256'] == d['archive_R85_same_budget_certificate_sha256']
    assert old['per_direct_LP_seconds'] == d['per_projection_seconds']
    baseline = adjustments(prior,d['archive_R85_same_budget_full_reference'],allowances,-score)
    fast = FastRows(shared)
    summaries = []
    masks86 = {tuple(x['kept_long_track_ids']):x for x in d86['cases']}
    dual_count = 0
    for pair, t in zip(((0,1),(0,2),(1,2)),d['cases'],strict=True):
        assert t['kept_long_track_ids'] == list(pair) and t['reference_readouts'] == 470
        A,b,ids,refs,peak,_ = old_subset(shared,pair)
        a = masks86[pair]
        assert peak == decode(a['original_peak_normalization_exact']) == 1
        assert model_digest(A,b,shared.caps) == a['raw_system_sha256'] == t['raw_system_sha256']
        assert digest(run86/a['certificate']) == a['certificate_sha256']
        assert t['fixed_direction_baseline'] == {'source_R86_case_sha256':a['certificate_sha256'],
              'fixed_direction_lower_nm':a['rounding_adjusted_full_distance_nm'],'fixed_direction_solver_status':a['solver_status']}
        m = run/t['indices_file']
        assert digest(m) == t['indices_sha256']
        with np.load(m,allow_pickle=False) as current, np.load(run86/a['certificate'],allow_pickle=False) as old_mask:
            np.testing.assert_array_equal(refs,current['reference_input_indices'])
            np.testing.assert_array_equal(refs,old_mask['retained_original_reference_indices'])
            np.testing.assert_array_equal(ids,current['original_constraint_input_indices'])
            np.testing.assert_array_equal(ids,old_mask['retained_original_constraint_ids'])
        joint = t['joint_projection']
        if joint['solver_status'] == 0:
            shape_proof = verify_case(run,shared,fast,A,b,target,seed,physical,score,'grouped',joint)
            dual_count += 1
        else:
            shape_proof = check_time_limit(run,shared,A,b,target,seed,joint)
        gap = adjustments(joint,t['moment_adjusted_support'],allowances,-score)
        candidate = joint['finite_original_candidate']
        got = candidate is not None and candidate['in_sign_margin_ball']
        assert t['finite_candidate_reaches_frozen_open_ball'] == got
        counts = Counter()
        with np.load(run/joint['certificate'],allow_pickle=False) as blob:
            nz = blob['signed_row_indices']
            for i in set((nz[nz<2*len(refs)]//2).tolist()):
                counts[int(shared.model.coords[refs[i]][2])] += 1
        summaries.append({'tracks':list(pair),'solver_status':joint['solver_status'],
                          'moment_adjusted_distance_lower_nm':gap,
                          'rounded_reference_isolation':t['moment_adjusted_support']['excludes_sign_margin_ball'],
                          'exact_nonzero_dual_reference_counts_by_track':{str(i):n for i,n in sorted(counts.items())},
                          **shape_proof})
    assert d['certified_pairs'] == [v['tracks'] for v in summaries if v['rounded_reference_isolation']]
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':d['raw_data_sha256'],'verifier_sha256':digest(Path(__file__)),
            'program_sha256':d['program_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'verified_pairs':len(summaries),'strict_local_pair_certificates':len(d['certified_pairs']),
            'certified_pairs':d['certified_pairs'],'exact_fast_row_replays':N*dual_count,
            'R85_full_reference_rounded_lower_nm':baseline,'target_P95_nm':float(score),
            'physical_distance_upper_nm':float(top),**verify_acquisition_units(root),'methods':summaries}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    x = p.parse_args()
    v = verify(x.run,x.archive)
    atomic_json(x.output,v)
    print(json.dumps(v))


if __name__ == '__main__':
    main()
