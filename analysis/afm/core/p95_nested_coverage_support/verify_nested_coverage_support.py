"""Replay both nested reference masks, transported bounds, and every R90 stage."""

import argparse
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import projection
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import N, ceil_float, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import expanse, rank95
from verify_coverage_lazy_projection import RESULT_SHA as R89_SHA, check_stage
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_old_reference_joint_projection import verify_columns
from verify_sparse_reference_support import RESULT_SHA as R88_SHA, replay_transport


RESULT_SHA = '29c608356a45b8bac7ea0b6baa0d83e83d23ef5aebbcfba0a4d924ea4400576f'


def choose_masks(shared, refs, q, metadata, predecessor, maskfile, ids):
    points=shared.model.coords
    tracks=[[int(j) for j in refs if points[j][2]==k] for k in (0,1)]
    assert list(map(len,tracks))==[109,109]
    ends={x for a in tracks for x in (a[0],a[-1])}
    peak=min(int(j) for j in refs if abs(shared.model.theta_signals[j])==1)
    compulsory=set(range(696,702))|ends|{peak}
    assert sorted(ends)==metadata['pinned_original_track_endpoints']
    assert peak==metadata['pinned_original_peak_index']
    assert sorted(compulsory)==metadata['pinned_reference_indices']==predecessor['pinned_reference_indices']
    used=set(refs[np.unique(np.flatnonzero(q[:2*len(refs)])//2)].tolist())
    assert len(used)==metadata['source_active_reference_count']==106
    sparse=used|compulsory
    spread=set(range(696,702))
    counts=[]
    for a in tracks:
        size=len(sparse.intersection(a))
        counts.append(size)
        chosen=compulsory.intersection(a)
        pool=set(a)-chosen
        radii={j:min(abs(points[j][1]-points[k][1]) for k in chosen) for j in pool}
        while len(chosen)<size:
            j=min(radii,key=lambda k:(-radii[k],k))
            chosen.add(j)
            del radii[j]
            for k in radii:
                radii[k]=min(radii[k],abs(points[k][1]-points[j][1]))
        spread.update(chosen)
    assert counts==metadata['per_long_track_reference_count']==[55,51]
    assert len(sparse)==len(spread)==metadata['references_per_layout']==112
    layouts={'restricted_dual_support':np.array(sorted(sparse)),'nested_equal_coverage':np.array(sorted(spread))}
    with np.load(maskfile,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['original_224_reference_indices'],refs)
        np.testing.assert_array_equal(z['original_constraint_input_indices'],ids)
        for k,v in layouts.items():
            np.testing.assert_array_equal(z[k],v)
    return layouts


def verify_limit(run, case, full, b, active):
    M,h,lo,hi,kept,groups,signs,counts=full
    n=(len(h)-len(b))//2
    rows=np.r_[np.arange(len(b)),len(b)+active,len(b)+n+active]
    A=M[rows].tocsr()
    assert case['active_aperture_indices']==active.tolist()
    assert list(A.shape)==case['stage_matrix_shape']
    assert model_digest(A,h[rows],np.c_[lo,hi])==case['stage_matrix_sha256']
    cert=run/case['certificate']
    assert digest(cert)==case['certificate_sha256']
    with np.load(cert,allow_pickle=False) as z:
        for k,v in (('retained_raw_columns',kept),('raw_pixel_group_indices',groups),('raw_pixel_group_signs',signs),
                    ('members_in_each_group',counts),('used_projection_rows',rows)):
            np.testing.assert_array_equal(z[k],v)
        assert not z['signed_original_full_row_indices'].size and not z['signed_row_weights'].size
        assert 'numerical_projected_solution' not in z.files and 'row_multipliers' not in z.files
    assert case['solver_status']==1 and not case['returned_signed_dual']
    assert case['numeric_relaxed_distance_nm'] is case['finite_original_candidate'] is case['rank_free_support'] is None
    d=case['moment_adjusted_support']
    assert all(decode(d[k+'_exact_nm'])==0 and d[k+'_nm']==0 for k in
               ('aperture_allowance','certified_box_distance_lower','certified_full_fast_distance_lower'))
    assert not d['excludes_sign_margin_ball'] and d['adaptive_direction_nonzeros']==0
    return {'active_aperture_count':len(active),'lp_status':1,'lp_wall_seconds':case['lp_wall_seconds'],
            'strict_distance_lower_nm':0.,'excludes':False,'row_replay_status_counts':{},'finite_candidate':None,
            'certificate_sha256':case['certificate_sha256']},None


def verify(run, archive):
    d=checked_result(run,RESULT_SHA)
    code=Path(__file__).with_name('p95_nested_coverage_support.py')
    s=json.loads((run/'status.json').read_text())
    assert s['state']=='completed' and s['return_code']==0 and s['result_sha256']==RESULT_SHA
    assert digest(archive)==d['raw_data_sha256'] and digest(code)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(code.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(code.with_name('theory.md'))==d['theory_sha256']
    ch=run/'checkpoint.json'
    assert digest(ch)==d['checkpoint_sha256'] and json.loads(ch.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert [d[k] for k in ('per_layout_main_LP_seconds','per_stage_LP_seconds','max_stages','add_per_stage','per_fast_row_seconds')]==[16.,4.,4,8,.03125]
    assert d['new_real_acquisitions']==0 and d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['controls']=={'pinned_peak_response':1.,'only_half_response_old_theta_upper':2.,
                           'counterexample_old_theta_after_peak_loss':1.5}
    root=run.parent
    p89=root/'round-89'
    old=checked_result(p89,R89_SHA)
    note=json.loads((p89/'archive_receipt.json').read_text())
    assert note['result_sha256']==R89_SHA==d['parent_R89_result_sha256']
    assert note['verification_sha256']==digest(p89/'verification.json')==d['parent_R89_verification_sha256']
    assert json.loads((p89/'verification.json').read_text())['coverage_certified']
    p88=root/'round-88'
    previous=checked_result(p88,R88_SHA)
    assert old['parent_R88_result_sha256']==R88_SHA
    shared,A,b,target,seed,physical,score,e,refs,ids,_,coverage,_=stock_coverage(p88,previous)
    assert score==decode(d['original_target_P95_exact_nm'])==rank95([rat(c)+x for c,x in zip(shared.center,target,strict=True)])
    assert d['first_fold_outer_nm']==old['first_fold_outer_nm']
    assert model_digest(A,b,shared.caps)==d['parent_224_raw_system_sha256']==coverage['raw_system_sha256']
    upper=min(expanse(seed,target),expanse(physical,target))+max(e)
    assert ceil_float(upper)==d['archived_compatible_distance_upper_nm']
    source=old['cases'][-1]
    assert source['moment_adjusted_support']['excludes_sign_margin_ball']
    assert source['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']==d['same_budget_224_distance_lower_exact_nm']
    assert source['active_aperture_indices']==d['initial_active_aperture_indices'] and len(d['initial_active_aperture_indices'])==24
    past=p89/source['certificate']
    assert digest(past)==source['certificate_sha256']==d['source_R89_stage_certificate_sha256']
    masks=run/d['design_file']
    assert digest(masks)==d['design_sha256']
    fast=FastRows(shared)
    records={}
    exact_new=0
    with np.load(past,allow_pickle=False) as cached:
        j,w=cached['signed_original_full_row_indices'],cached['signed_row_weights']
        select=j<len(b)
        q=np.zeros(len(b))
        q[j[select]]=w[select]
        layouts=choose_masks(shared,refs,q,d,previous,masks,ids)
        for case in d['cases']:
            label=case['design']
            retained=layouts[label]
            assert len(retained)==case['reference_readouts'] and max(abs(shared.model.theta_signals[i]) for i in retained)==1
            mask=np.repeat((ids>=702)|np.isin(ids,retained),2)
            a,t=A[mask].tocsr(),b[mask]
            assert model_digest(a,t,shared.caps)==case['original_row_mask_sha256']
            assert min(slacks(rational_rows(a,t),tuple(map(rat,shared.base))))>=0
            lost=int(np.count_nonzero(q[~mask]))
            assert lost==case['omitted_source_nonzero_rows']
            transported=case['transported_certificate']
            replay=replay_transport(fast,a,t,q[mask],cached,source,target,e,score,transported)
            if label=='restricted_dual_support':
                assert lost==0 and transported['certified_full_fast_distance_lower_exact_nm']==d['same_budget_224_distance_lower_exact_nm']
                assert transported['transferred_R81_lower_exact_nm']==source['rank_free_support']['all_fast_lower_nm']
            full=projection(a,t,shared,target,seed,True)
            P,h,lo,hi,*_=full
            assert model_digest(P,h,np.c_[lo,hi])==case['full_distance_projection_sha256']
            verify_columns(shared,a,t,target,full,True)
            active=np.array(d['initial_active_aperture_indices'])
            stages=[]
            for i,stage in enumerate(case['stages']):
                if stage['solver_status']==1:
                    verified,residual=verify_limit(run,stage,full,t,active)
                else:
                    verified,residual=check_stage(run,stage,a,t,full,fast,target,seed,physical,-score,e,retained,active)
                    exact_new+=N*bool(verified['row_replay_status_counts'])
                if verified['excludes'] or i==d['max_stages']-1:
                    extra=[]
                    assert i==len(case['stages'])-1
                else:
                    order=sorted(set(range(len(target)))-set(active.tolist()))
                    if residual is not None:
                        order.sort(key=lambda k:(-residual[k],k))
                    extra=order[:d['add_per_stage']]
                    assert i<len(case['stages'])-1
                assert extra==stage['added_for_next_stage']
                active=np.array(sorted(set(active.tolist())|set(extra)))
                stages.append(verified)
            best=max([decode(transported['certified_full_fast_distance_lower_exact_nm'])]+
                     [decode(x['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']) for x in case['stages']])
            assert best<=upper and best==decode(case['best_distance_lower_exact_nm'])
            assert float(best)==case['best_distance_lower_nm'] and (best>=-score)==case['excludes_frozen_open_ball']
            records[label]={'reference_readouts':len(retained),'omitted_nonzero_rows':lost,'transported':replay,'stages':stages,
                            'strict_distance_lower_nm':float(best),'excludes':best>=-score}
    assert set(records)==set(layouts)
    return {'result_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':d['program_sha256'],
            'source_archive_sha256':d['raw_data_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'verified_designs':len(records),
            'verified_stages':sum(len(v['stages']) for v in records.values()),'exact_transported_fast_rows':N*len(records),
            'exact_new_fast_rows':exact_new,'reference_readouts':d['references_per_layout'],'target_P95_nm':float(score),
            'physical_distance_upper_nm':float(upper),'certified_designs':[k for k,v in records.items() if v['excludes']],
            **verify_acquisition_units(run.parent),'methods':records}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    result=verify(a.run,a.archive)
    atomic_json(a.output,result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
