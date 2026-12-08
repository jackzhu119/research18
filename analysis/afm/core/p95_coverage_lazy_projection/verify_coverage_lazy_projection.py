"""Replay R89's restricted distance solves on the full 108-aperture model."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import projection
from p95_shared_raw_rank_patterns import N, ceil_float, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot, expanse, lower_bound, rank95, verify_rows
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_old_reference_joint_projection import verify_candidate, verify_columns
from verify_reference_necessity import weighted_pixels
from verify_sparse_reference_support import RESULT_SHA as R88_SHA
from verify_two_track_joint_projection import adjustments


RESULT_SHA = 'd1405ae12d8681db487d9ea6daa3289483b21a6c0f89955289b31c320521a82b'


def check_stage(run, case, A, b, full, fast, target, seed, physical, margin, allowance, refs, active):
    shared = fast.shared
    M,h,lo,hi,retained,groups,signs,counts = full
    m,n = len(b),len(target)
    rows = np.r_[np.arange(m), m+active, m+n+active]
    reduced, bound = M[rows].tocsr(),h[rows]
    assert case['active_aperture_indices'] == active.tolist()
    assert case['stage_matrix_shape'] == list(reduced.shape)
    assert model_digest(reduced,bound,np.c_[lo,hi]) == case['stage_matrix_sha256']
    path = run/case['certificate']
    assert digest(path) == case['certificate_sha256']
    with np.load(path,allow_pickle=False) as v:
        for key,val in (('retained_raw_columns',retained),('raw_pixel_group_indices',groups),
                        ('raw_pixel_group_signs',signs),('members_in_each_group',counts),('used_projection_rows',rows)):
            np.testing.assert_array_equal(v[key],val)
        used, coeff = v['signed_original_full_row_indices'],v['signed_row_weights']
        assert len(used) == len(coeff) and np.all(np.diff(used)>0)
        assert np.all(np.isfinite(coeff)) and np.all(coeff<0) and np.all(np.isin(used,rows))
        supported = Counter()
        support = case['rank_free_support']
        if case['solver_status'] == 4:
            assert not used.size and not case['returned_signed_dual']
            assert support is case['numeric_relaxed_distance_nm'] is case['finite_original_candidate'] is None
            assert 'row_multipliers' not in v.files and 'numerical_projected_solution' not in v.files
            assert 'all_numerical_aperture_deviations_nm' not in v.files
            box = four = fast_bound = Fraction(0)
            order = candidate = None
            row_counts = {}
        else:
            assert case['solver_status'] == 0 and support and case['returned_signed_dual']
            q = np.zeros(len(h))
            q[used] = coeff
            w = tuple(rat(a)-rat(c) for a,c in zip(q[m+n:],q[m:m+n],strict=True))
            norm = sum(map(abs,w))
            assert norm == decode(support['norm_l1']) > 0
            weights = {j:decode(value) for j,*value in support['original_direction']}
            assert tuple(weights.get(j,0) for j in range(n)) == w
            assert set(weights) <= set(active.tolist())
            offset,g = weighted_pixels(shared,w)
            for i in np.flatnonzero(q[:m]):
                a = rat(q[i])
                offset += a*rat(b[i])
                begin,end = A.indptr[i:i+2]
                for k,x in zip(A.indices[begin:end],A.data[begin:end],strict=True):
                    g[k] -= a*rat(x)
            p0 = offset+lower_bound(g,-shared.caps,shared.caps)
            v3,v4,row_counts = verify_rows(fast,g,v)
            pivot = dot(w,target)
            upper = min(dot(w,seed),dot(w,physical))
            assert p0 <= p0+v3 <= p0+v4 <= upper
            assert [pivot,p0,p0+v3,p0+v4,upper] == [decode(support[k]) for k in
                ('target_linear_value_nm','box_lower_nm','four_point_lower_nm','all_fast_lower_nm','known_physical_upper_nm')]
            box,four,fast_bound = (max(Fraction(0),(k-pivot)/norm) for k in (p0,p0+v3,p0+v4))
            x = v['numerical_projected_solution']
            assert len(x) == M.shape[1] and float(x[-1]) == case['numeric_relaxed_distance_nm']
            candidate = verify_candidate(shared,fast,A,b,target,seed,x,case['finite_original_candidate'],retained,groups,signs,counts)
            order = abs(M[m:m+n,:-1]@x[:-1]+np.array(list(map(float,shared.constants)))-np.array(list(map(float,target))))
            np.testing.assert_array_equal(order,v['all_numerical_aperture_deviations_nm'])
            for i in np.unique(used[used<2*len(refs)]//2):
                supported[int(shared.model.coords[refs[i]][2])] += 1
    a = {'rank_free_support':support,'box_distance_lower_exact_nm':encode_step(box),
         'full_fast_distance_lower_exact_nm':encode_step(fast_bound)}
    corrected = case['moment_adjusted_support']
    best = adjustments(a,corrected,allowance,margin)
    return {'active_aperture_count':len(active),'lp_status':case['solver_status'],'lp_wall_seconds':case['lp_wall_seconds'],
            'nonzero_reference_count':sum(supported.values()),'nonzero_reference_by_track':{str(k):v for k,v in sorted(supported.items())},
            'box_lower_nm':corrected['certified_box_distance_lower_nm'],'unadjusted_four_point_lower_nm':float(four),
            'strict_distance_lower_nm':best,'excludes':corrected['excludes_sign_margin_ball'],'row_replay_status_counts':row_counts,
            'finite_candidate':candidate,'certificate_sha256':case['certificate_sha256']},order


def verify(run, source_archive):
    d = checked_result(run,RESULT_SHA)
    program = Path(__file__).with_name('p95_coverage_lazy_projection.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state']=='completed' and status['return_code']==0 and status['result_sha256']==RESULT_SHA
    assert digest(source_archive)==d['raw_data_sha256'] and digest(program)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(program.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(program.with_name('theory.md'))==d['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint)==d['checkpoint_sha256'] and json.loads(checkpoint.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert [d[k] for k in ('main_LP_budget_seconds','per_stage_LP_seconds','max_stages','add_per_stage','per_fast_row_seconds')] == [16.,4.,4,8,.03125]
    assert d['new_real_acquisitions']==0 and d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    a,b = Fraction(-1,4),Fraction(1,4)
    assert d['controls']=={'two_distance_row_pairs_bound_nm':0.,'full_distance_of_stage_one_candidate_nm':float(b-a),
                           'three_distance_row_pairs_bound_nm':float((b-a)/2)}
    parent=run.parent/'round-88'
    old=checked_result(parent,R88_SHA)
    receipt=json.loads((parent/'archive_receipt.json').read_text())
    assert receipt['result_sha256']==R88_SHA==d['parent_R88_result_sha256']
    assert receipt['verification_sha256']==digest(parent/'verification.json')==d['parent_R88_verification_sha256']
    shared,A,b,target,seed,physical,score,e,refs,ids,active,control,sibling=stock_coverage(parent,old)
    assert score == decode(d['original_target_P95_exact_nm']) == rank95([rat(c)+v for c,v in zip(shared.center,target,strict=True)])
    assert len(refs)==d['reference_readouts']==224 and d['first_fold_outer_nm']==old['first_fold_outer_nm']
    assert model_digest(A,b,shared.caps)==d['raw_system_sha256']
    f=run/d['frozen_reference_indices_file']
    assert digest(f)==d['frozen_reference_indices_sha256']
    with np.load(f,allow_pickle=False) as v:
        np.testing.assert_array_equal(v['reference_indices'],refs)
        np.testing.assert_array_equal(v['original_constraint_ids'],ids)
    upper=min(expanse(seed,target),expanse(physical,target))+max(e)
    assert ceil_float(upper)==d['physical_distance_upper_nm']
    assert control['best_distance_lower_exact_nm']==d['archived_coverage_same_budget_lower_exact_nm']
    assert sibling['best_distance_lower_exact_nm']==d['archived_other_224_lower_exact_nm']
    assert d['archived_coverage_same_budget_status']==control['joint_projection']['solver_status']==1
    assert d['initial_aperture_indices']==active.tolist()
    full=projection(A,b,shared,target,seed,True)
    M,h,lo,hi,*_=full
    assert model_digest(M,h,np.c_[lo,hi])==d['full_projection_reference_sha256']==control['joint_projection']['matrix_sha256']
    verify_columns(shared,A,b,target,full,True)
    fast=FastRows(shared)
    results=[]
    for i,c in enumerate(d['cases']):
        proof,resid=check_stage(run,c,A,b,full,fast,target,seed,physical,-score,e,refs,active)
        if proof['excludes'] or i==d['max_stages']-1:
            extra=[]
            assert i==len(d['cases'])-1
        else:
            missing=sorted(set(range(len(target)))-set(active.tolist()))
            if resid is not None:
                missing.sort(key=lambda j:(-resid[j],j))
            extra=missing[:d['add_per_stage']]
            assert i<len(d['cases'])-1
        assert extra==c['added_for_next_stage']
        active=np.array(sorted(set(active.tolist())|set(extra)))
        results.append(proof)
    best=max(decode(c['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']) for c in d['cases'])
    assert best==decode(d['best_coverage_distance_lower_exact_nm']) and float(best)==d['best_coverage_distance_lower_nm']
    assert best<=upper and (best>=-score)==d['coverage_sign_margin_excluded']
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':d['raw_data_sha256'],'verifier_sha256':digest(Path(__file__)),
            'program_sha256':d['program_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'verified_stages':len(results),
            'verified_full_fast_rows':N*sum(bool(r['row_replay_status_counts']) for r in results),
            'coverage_certified':d['coverage_sign_margin_excluded'],'best_coverage_distance_lower_nm':float(best),
            'archived_other_224_lower_nm':float(decode(d['archived_other_224_lower_exact_nm'])),
            'target_P95_nm':float(score),'physical_distance_upper_nm':float(upper),
            **verify_acquisition_units(run.parent),'methods':results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    v=verify(a.run,a.archive)
    atomic_json(a.output,v)
    print(json.dumps(v))


if __name__=='__main__':
    main()
