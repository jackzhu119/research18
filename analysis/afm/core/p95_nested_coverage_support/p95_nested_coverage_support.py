"""Thin the certified coverage design inside its original 224-point pool."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_ROW_SECONDS, distance
from p95_coverage_lazy_projection import ADD_AT_MOST, MAX_STAGES, STAGE_SECONDS, stage, stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import projection
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import ceil_float, model_digest, rat, time_limit
from p95_sparse_reference_support import ANCHORS, TRACKS, coverage, transported_support
from p95_support_cuts import atomic_json
from verify_coverage_lazy_projection import RESULT_SHA as R89_SHA
from verify_exact_segment import decode, encode_step
from verify_sparse_reference_support import RESULT_SHA as R88_SHA


def controls():
    theta=Fraction(3,2)
    half=Fraction(1,2)
    assert theta*half<=1<theta
    return {'pinned_peak_response':1.,'only_half_response_old_theta_upper':2.,
            'counterexample_old_theta_after_peak_loss':float(theta)}


def designs(shared, refs, q, pinned):
    coords=shared.model.coords
    pool={k:[int(i) for i in refs if coords[i][2]==k] for k in TRACKS}
    assert [len(v) for v in pool.values()]==[109,109]
    ends={v[j] for v in pool.values() for j in (0,-1)}
    peak=min(int(i) for i in refs if abs(shared.model.theta_signals[i])==1)
    required=set(ANCHORS)|ends|{peak}
    assert required==set(pinned)
    active=set(refs[np.unique(np.flatnonzero(q[:2*len(refs)])//2)].tolist())
    assert len(active)==106
    exact=active|required
    other=set(ANCHORS)
    count=[]
    for indices in pool.values():
        n=len(exact.intersection(indices))
        count.append(n)
        other.update(coverage(indices,required.intersection(indices),n,coords))
    assert required<=other and len(exact)==len(other)==sum(count)+len(ANCHORS)<len(refs)
    return {'restricted_dual_support':np.array(sorted(exact)), 'nested_equal_coverage':np.array(sorted(other))}, {
        'pinned_reference_indices':sorted(required),'pinned_original_track_endpoints':sorted(ends),
        'pinned_original_peak_index':peak,'source_active_reference_count':len(active),
        'references_per_layout':len(exact),'per_long_track_reference_count':count}


def run(parent, old, output, header):
    root=parent.parent
    p88=root/'round-88'
    r88=checked_result(p88,R88_SHA)
    assert old['parent_R88_result_sha256']==R88_SHA
    shared,A,b,target,seed,physical,score,allow,refs,ids,_,control,_=stock_coverage(p88,r88)
    original_model=model_digest(A,b,shared.caps)
    assert original_model==old['raw_system_sha256']==control['raw_system_sha256']
    assert score==decode(old['original_target_P95_exact_nm'])<0
    upper=min(distance(seed,target),distance(physical,target))+max(allow)
    pick=old['cases'][-1]
    qualified=pick['moment_adjusted_support']
    assert qualified['excludes_sign_margin_ball'] and pick['solver_status']==0
    initial=np.array(pick['active_aperture_indices'])
    assert len(initial)==24 and np.all(np.diff(initial)>0)
    key=parent/pick['certificate']
    assert digest(key)==pick['certificate_sha256']
    fast=FastRows(shared)
    cases=[]
    fields={}
    checkpoint=output/'checkpoint.json'
    with np.load(key,allow_pickle=False) as old_rows:
        j,signed=old_rows['signed_original_full_row_indices'],old_rows['signed_row_weights']
        assert len(j)==len(signed) and np.all(np.diff(j)>0) and np.all(np.isfinite(signed)) and np.all(signed<0)
        k=j<len(b)
        q=np.zeros(len(b))
        q[j[k]]=signed[k]
        proposals,metadata=designs(shared,refs,q,r88['pinned_reference_indices'])
        design_path=output/'nested-designs.npz'
        np.savez_compressed(design_path,original_224_reference_indices=refs,original_constraint_input_indices=ids,**proposals)
        fields={'parent_224_raw_system_sha256':original_model,'source_R89_stage_certificate_sha256':digest(key),
                'same_budget_224_distance_lower_exact_nm':qualified['certified_full_fast_distance_lower_exact_nm'],
                'original_target_P95_exact_nm':encode_step(score),'archived_compatible_distance_upper_nm':ceil_float(upper),
                'initial_active_aperture_indices':initial.tolist(),'design_file':design_path.name,'design_sha256':digest(design_path),
                **metadata}
        atomic_json(checkpoint,{**header,**fields,'stage':'fixed_designs','cases':cases})
        for name, keep in proposals.items():
            mask=np.repeat((ids>=702)|np.isin(ids,keep),2)
            mat,lim=A[mask].tocsr(),b[mask]
            assert len(lim)==len(b)-2*(len(refs)-len(keep))
            assert min(slacks(rational_rows(mat,lim),tuple(map(rat,shared.base))))>=0
            assert max(abs(shared.model.theta_signals[j]) for j in keep)==1
            transported=transported_support(fast,mat,lim,q[mask],old_rows,pick,target,allow,score)
            dropped=int(np.count_nonzero(q[~mask]))
            if name=='restricted_dual_support':
                assert dropped==0
                assert transported['transferred_R81_lower_exact_nm']==pick['rank_free_support']['all_fast_lower_nm']
                assert transported['certified_full_fast_distance_lower_exact_nm']==qualified['certified_full_fast_distance_lower_exact_nm']
            full=projection(mat,lim,shared,target,seed,True)
            F,h,lo,hi,*_=full
            active=initial.copy()
            design={'design':name,'reference_readouts':len(keep),'original_row_mask_sha256':model_digest(mat,lim,shared.caps),
                    'full_distance_projection_sha256':model_digest(F,h,np.c_[lo,hi]),'omitted_source_nonzero_rows':dropped,
                    'transported_certificate':transported,'stages':[]}
            cases.append(design)
            atomic_json(checkpoint,{**header,**fields,'stage':'transport_complete','cases':cases})
            for i in range(MAX_STAGES):
                result,deviations=stage(mat,lim,full,fast,target,seed,physical,active,allow,score,
                                         output/f'{name}-stage-{i+1}.npz')
                good=result['moment_adjusted_support']['excludes_sign_margin_ball']
                if good or i==MAX_STAGES-1:
                    more=[]
                else:
                    pending=sorted(set(range(len(target)))-set(active.tolist()))
                    if deviations is not None:
                        pending.sort(key=lambda j:(-deviations[j],j))
                    more=pending[:ADD_AT_MOST]
                result['added_for_next_stage']=more
                design['stages'].append(result)
                atomic_json(checkpoint,{**header,**fields,'stage':'projection_stage_complete','cases':cases})
                if good:
                    break
                active=np.array(sorted(set(active.tolist())|set(more)))
            best=max([decode(transported['certified_full_fast_distance_lower_exact_nm'])]+
                     [decode(x['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']) for x in design['stages']])
            assert best<=upper
            design.update(best_distance_lower_exact_nm=encode_step(best),best_distance_lower_nm=float(best),
                          excludes_frozen_open_ball=best>=-score)
            atomic_json(checkpoint,{**header,**fields,'stage':'design_complete','cases':cases})
            print(json.dumps({'design':name,'refs':len(keep),'new_lp_statuses':[x['solver_status'] for x in design['stages']],
                              'certified_distance_lower_nm':float(best),'excludes':best>=-score}),flush=True)
    return {**fields,'cases':cases}


def main():
    start=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    old=checked_result(a.parent,R89_SHA)
    v=a.parent/'verification.json'
    receipt=json.loads((a.parent/'archive_receipt.json').read_text())
    assert receipt['result_sha256']==R89_SHA and receipt['verification_sha256']==digest(v)
    assert json.loads(v.read_text())['coverage_certified'] and old['main_LP_budget_seconds']==MAX_STAGES*STAGE_SECONDS
    protocol=Path(__file__).with_name('protocol.md')
    (a.output/'protocol.md').write_bytes(protocol.read_bytes())
    base={'parent_R89_result_sha256':R89_SHA,'parent_R89_verification_sha256':digest(v),
          'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
          'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
          'original_readouts':old['original_readouts'],'first_fold_outer_nm':old['first_fold_outer_nm'],
          'per_layout_main_LP_seconds':MAX_STAGES*STAGE_SECONDS,'per_stage_LP_seconds':STAGE_SECONDS,
          'max_stages':MAX_STAGES,'add_per_stage':ADD_AT_MOST,'per_fast_row_seconds':PER_ROW_SECONDS,
          'total_budget_seconds':BUDGET_SECONDS,'new_real_acquisitions':0,'controls':controls()}
    checkpoint=a.output/'checkpoint.json'
    atomic_json(checkpoint,{**base,'stage':'controls','cases':[]})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        result=run(a.parent,old,a.output,base)
        state='completed'
    except TimeoutError:
        result=json.loads(checkpoint.read_text())
        state='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(a.output/'results.json',{**base,**result,'certification_status':state,
                'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(checkpoint)})


if __name__=='__main__':
    main()
