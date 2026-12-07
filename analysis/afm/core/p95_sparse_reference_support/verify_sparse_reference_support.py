"""Independently rebuild R88's reference selections and both classes of certificates."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows, box_min, certified_row, disjoint_bound
from p95_old_reference_joint_projection import R84_SHA, stock
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_reference_track_ablation import old_subset
from p95_shared_raw_rank_patterns import N, ceil_float, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot, expanse, lower_bound, rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_old_reference_joint_projection import verify_case
from verify_reference_necessity import weighted_pixels
from verify_reference_track_ablation import RESULT_SHA as R86_SHA
from verify_two_track_joint_projection import RESULT_SHA as R87_SHA, adjustments, check_time_limit


RESULT_SHA = 'de8a1edfa3abb3db16707bbe1f763ee884405788b25eb7f571805851bd9d2298'


def verify_designs(shared, refs, weights, report, mask):
    points = shared.model.coords
    tracks = [[int(i) for i in refs if points[i][2] == label] for label in (0, 1)]
    assert len(refs) == 470 and all(len(v) == 232 for v in tracks)
    endpoints = {v[j] for v in tracks for j in (0,-1)}
    profile = shared.model.theta_signals
    peak = min(int(i) for i in refs if abs(profile[i]) == 1)
    fixed = set(range(696,702))|endpoints|{peak}
    assert sorted(endpoints) == report['pinned_endpoints']
    assert peak == report['pinned_peak_reference_index'] and sorted(fixed) == report['pinned_reference_indices']
    active = set(refs[np.unique(np.flatnonzero(weights[:2*len(refs)])//2)].tolist())
    assert len(active) == report['source_nonzero_reference_count']
    certified = active|fixed
    alternative = set(range(696,702))
    counts = []
    for v in tracks:
        chosen = fixed.intersection(v)
        n = len(certified.intersection(v))
        counts.append(n)
        candidates = set(v)-chosen
        radii = {i: min(abs(points[i][1]-points[j][1]) for j in chosen) for i in candidates}
        while len(chosen) != n:
            k = min(radii,key=lambda i:(-radii[i],i))
            chosen.add(k)
            del radii[k]
            for j in radii:
                radii[j] = min(radii[j],abs(points[j][1]-points[k][1]))
        alternative.update(chosen)
    assert counts == report['per_track_reference_count']
    assert len(certified) == len(alternative) == report['reference_readouts']
    with np.load(mask,allow_pickle=False) as fields:
        np.testing.assert_array_equal(refs,fields['source_reference_indices'])
        np.testing.assert_array_equal(sorted(certified),fields['dual_support'])
        np.testing.assert_array_equal(sorted(alternative),fields['equal_count_coverage'])
    return {'dual_support':certified,'equal_count_coverage':alternative}


def replay_transport(fast, A, b, q, saved, old, target, allowances, score, record):
    model = old['rank_free_support']
    w = {i:decode(v) for i,*v in model['original_direction']}
    direction = [w.get(j,0) for j in range(len(target))]
    norm = sum(map(abs,direction))
    assert norm == decode(model['norm_l1']) > 0
    offset, r = weighted_pixels(fast.shared,direction)
    for i in np.flatnonzero(q):
        a = rat(q[i])
        assert a < 0
        offset += a*rat(b[i])
        p, t = A.indptr[i:i+2]
        for j, value in zip(A.indices[p:t],A.data[p:t],strict=True):
            r[j] -= a*rat(value)
    box = offset+lower_bound(r,-fast.shared.caps,fast.shared.caps)
    native, caps = fast.rows_of_residual(r)
    d3, d4 = Fraction(0),Fraction(0)
    for i,(c,limit) in enumerate(zip(native,caps,strict=True)):
        l0 = box_min(c,limit)
        l3 = disjoint_bound(c,limit,fast.cap3,fast.center_third[i],saved['R65_multipliers'][i])
        l4 = certified_row(fast.W,fast.rhs[i],c,limit,saved['row_multipliers'][i])
        d3 += max(l0,l3)-l0
        d4 += max(l0,l3,l4)-l0
    assert [box,box+d3,box+d4] == [decode(record[k+'_exact_nm']) for k in
                                    ('transferred_box_lower','transferred_R65_lower','transferred_R81_lower')]
    pivot = dot(direction,target)
    assert pivot == decode(model['target_linear_value_nm'])
    v = {'rank_free_support':model,'box_distance_lower_exact_nm':encode_step(max(0,(box-pivot)/norm)),
         'full_fast_distance_lower_exact_nm':encode_step(max(0,(box+d4-pivot)/norm))}
    adjustments(v,record,allowances,-score)
    return {'box_directional_nm':float(box),'four_point_directional_nm':float(box+d3),'fast_directional_nm':float(box+d4),
            'moment_adjusted_distance_lower_nm':record['certified_full_fast_distance_lower_nm']}


def verify(run, archive):
    d = checked_result(run,RESULT_SHA)
    program = Path(__file__).with_name('p95_sparse_reference_support.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state']=='completed' and status['return_code']==0 and status['result_sha256']==RESULT_SHA
    assert digest(archive)==d['raw_data_sha256'] and digest(program)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(program.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(program.with_name('theory.md'))==d['theory_sha256']
    checkpoint=run/'checkpoint.json'
    assert digest(checkpoint)==d['checkpoint_sha256'] and json.loads(checkpoint.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['per_projection_seconds']==16. and d['per_fast_row_seconds']==.03125 and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    # The active multiplier of -x <= 1/4 is -1. The box witness after
    # removing this row is -1, while removing only the inactive row leaves -1/4.
    assert d['controls']=={'original_and_zero_row_removed_lower_nm':-.25,'nonzero_row_removed_lower_nm':-1.}
    root=run.parent
    p87=root/'round-87'
    old=checked_result(p87,R87_SHA)
    receipt=json.loads((p87/'archive_receipt.json').read_text())
    v87=p87/'verification.json'
    assert receipt['result_sha256']==R87_SHA==d['parent_R87_result_sha256']
    assert receipt['verification_sha256']==digest(v87)==d['parent_R87_verification_sha256']
    assert json.loads(v87.read_text())['certified_pairs']==[[0,1]] and old['per_projection_seconds']==d['per_projection_seconds']
    d86=checked_result(root/'round-86',R86_SHA)
    assert old['parent_R86_result_sha256']==R86_SHA
    p84=root/'round-84'
    shared,_,_,target,seed,physical,score,_,target_sha=stock(p84,checked_result(p84,R84_SHA))
    assert score==rank95([rat(c)+v for c,v in zip(shared.center,target,strict=True)])==decode(d['original_target_P95_exact_nm'])
    assert target_sha==d['frozen_target_certificate_sha256'] and d['first_fold_outer_nm']==old['first_fold_outer_nm']
    allowed=list(map(decode,d86['aperture_precision']['aperture_margin_allowances_exact_nm']))
    assert len(allowed)==108 and min(allowed)>=0
    assert ceil_float(min(expanse(seed,target),expanse(physical,target))+max(allowed))==d['physical_upper_nm']
    source=old['cases'][0]
    assert source['kept_long_track_ids']==[0,1]
    joint=source['joint_projection']
    a=p87/joint['certificate']
    assert digest(a)==joint['certificate_sha256']==d['R87_stored_joint_proof_sha256']
    full,lim,ids,refs,peak,_=old_subset(shared,(0,1))
    assert peak==1 and model_digest(full,lim,shared.caps)==d['original_470_reference_matrix_sha256']==source['raw_system_sha256']
    design_file=run/d['design_file']
    assert digest(design_file)==d['design_sha256']
    fast=FastRows(shared)
    results={}
    new_exact=0
    with np.load(a,allow_pickle=False) as s:
        j,y=s['signed_row_indices'],s['signed_row_weights']
        assert np.all(np.diff(j)>0) and np.all(np.isfinite(y)) and np.all(y<0)
        take=j<len(lim)
        q=np.zeros(len(lim))
        q[j[take]]=y[take]
        by_method=verify_designs(shared,refs,q,d,design_file)
        for c in d['cases']:
            label=c['design']
            retained=by_method[label]
            assert len(retained)==c['reference_readouts']
            keep=np.repeat((ids>=702)|np.isin(ids,sorted(retained)),2)
            A,b=full[keep].tocsr(),lim[keep]
            assert model_digest(A,b,shared.caps)==c['raw_system_sha256']
            assert min(slacks(rational_rows(A,b),tuple(map(rat,shared.base))))>=0
            lost=int(np.count_nonzero(q[~keep]))
            assert lost==c['removed_nonzero_original_dual_rows']
            transported=c['transported_joint_certificate']
            replay=replay_transport(fast,A,b,q[keep],s,joint,target,allowed,score,transported)
            if label=='dual_support':
                assert lost==0
                proven=source['moment_adjusted_support']
                assert transported['certified_full_fast_distance_lower_exact_nm']==proven['certified_full_fast_distance_lower_exact_nm']
                assert transported['transferred_R81_lower_exact_nm']==joint['rank_free_support']['all_fast_lower_nm']
                assert proven['certified_full_fast_distance_lower_nm']==d['R87_470_baseline_distance_lower_nm']
            x=c['joint_projection']
            if x['solver_status']==0:
                shape=verify_case(run,shared,fast,A,b,target,seed,physical,score,'grouped',x)
                new_exact+=N
            else:
                shape=check_time_limit(run,shared,A,b,target,seed,x)
            corrections=c['reoptimized_moment_adjusted_certificate']
            reopt=adjustments(x,corrections,allowed,-score)
            best=max(decode(t['certified_full_fast_distance_lower_exact_nm']) for t in (transported,corrections))
            assert best==decode(c['best_distance_lower_exact_nm']) and float(best)==c['best_distance_lower_nm']
            assert (best>=-score)==c['open_sign_margin_excluded']
            results[label]={'reference_readouts':len(retained),'nonzero_rows_omitted':lost,'solver_status':x['solver_status'],
                            'certified_distance_lower_nm':float(best),'reoptimized_rounded_lower_nm':reopt,
                            'transported_support':replay,'excludes':best>=-score,**shape}
    assert set(results)=={'dual_support','equal_count_coverage'}
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':d['raw_data_sha256'],'verifier_sha256':digest(Path(__file__)),
            'program_sha256':d['program_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'verified_layouts':len(results),
            'exact_transported_fast_row_replays':len(results)*N,'exact_reoptimized_fast_row_replays':new_exact,
            'certified_layouts':[n for n,v in results.items() if v['excludes']],'reference_readouts':d['reference_readouts'],
            'target_P95_nm':float(score),'physical_distance_upper_nm':d['physical_upper_nm'],
            **verify_acquisition_units(root),'methods':results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    v=verify(a.run,a.archive)
    atomic_json(a.output,v)
    print(json.dumps(v))


if __name__=='__main__':
    main()
