"""Certify the fixed equal-coverage layout using a growing subset of distance rows."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_ROW_SECONDS, box_support, curvature_replay, distance
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import R84_SHA, candidate_within_mask, projection, stock
from p95_reference_necessity import compose, dot, dual_residual
from p95_reference_track_ablation import old_subset
from p95_shared_raw_rank_patterns import ceil_float, model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from p95_two_track_joint_projection import R86_SHA, adjusted_support
from verify_exact_segment import decode, encode_step
from verify_sparse_reference_support import RESULT_SHA as R88_SHA
from verify_two_track_joint_projection import RESULT_SHA as R87_SHA


MAX_STAGES = 4
STAGE_SECONDS = 4.
ADD_AT_MOST = 8


def controls():
    target=np.array([-.25,-.25,.25])
    def compare(idx):
        a=target[idx]
        rows=np.repeat([[1.,-1.],[-1.,-1.]],len(idx),axis=0)
        sol=linprog([0.,1.],A_ub=rows,b_ub=np.r_[a,-a],bounds=[(-.25,.25),(0.,.5)],method='highs')
        assert sol.status==0 and sol.x is not None
        return sol.x
    u,s=compare([0,1])
    v,t=compare([0,1,2])
    assert (u,s,v,t)==(-.25,0.,0.,.25)
    miss=max(abs(u-target))
    assert miss==.5
    return {'two_distance_row_pairs_bound_nm':float(s),'full_distance_of_stage_one_candidate_nm':float(miss),
            'three_distance_row_pairs_bound_nm':float(t)}


def stock_coverage(parent, r88):
    root=parent.parent
    source87=root/'round-87'
    old87=checked_result(source87,R87_SHA)
    assert r88['parent_R87_result_sha256']==R87_SHA
    r86=checked_result(root/'round-86',R86_SHA)
    p84=root/'round-84'
    shared,_,_,target,seed,physical,score,_,target_sha=stock(p84,checked_result(p84,R84_SHA))
    assert score==decode(r88['original_target_P95_exact_nm']) < 0
    assert target_sha==r88['frozen_target_certificate_sha256']
    allow=tuple(map(decode,r86['aperture_precision']['aperture_margin_allowances_exact_nm']))
    assert len(allow)==len(target)==108
    pool,b0,ids,refs,peak,_=old_subset(shared,(0,1))
    assert peak==1 and model_digest(pool,b0,shared.caps)==r88['original_470_reference_matrix_sha256']
    chosen=parent/r88['design_file']
    assert digest(chosen)==r88['design_sha256']
    with np.load(chosen,allow_pickle=False) as f:
        np.testing.assert_array_equal(refs,f['source_reference_indices'])
        uniform=f['equal_count_coverage'].copy()
    assert len(uniform)==r88['reference_readouts']==224
    assert set(r88['pinned_reference_indices']) <= set(uniform.tolist())
    select=np.repeat((ids>=702)|np.isin(ids,uniform),2)
    A,b=pool[select].tocsr(),b0[select]
    control=next(x for x in r88['cases'] if x['design']=='equal_count_coverage')
    assert model_digest(A,b,shared.caps)==control['raw_system_sha256']
    assert control['joint_projection']['solver_status']==1
    sibling=next(x for x in r88['cases'] if x['design']=='dual_support')
    assert sibling['open_sign_margin_excluded']
    match=next(x for x in old87['cases'] if x['kept_long_track_ids']==[0,1])
    proof=match['joint_projection']
    assert digest(source87/proof['certificate'])==proof['certificate_sha256']==r88['R87_stored_joint_proof_sha256']
    initial=np.array(sorted(j for j,*_ in proof['rank_free_support']['original_direction']))
    assert len(initial)==16
    return shared,A,b,target,seed,physical,score,allow,uniform,ids[select[::2]],initial,control,sibling


def stage(A,b,full,fast,target,seed,physical,apertures,allow,score,path):
    M,h,lo,hi,retained,group,sign,count=full
    m,n=len(b),len(target)
    read_rows=np.r_[np.arange(m),m+apertures,m+n+apertures]
    reduced=M[read_rows].tocsr()
    rhs=h[read_rows]
    start=time.monotonic()
    fit=linprog(np.r_[np.zeros(M.shape[1]-1),1.],A_ub=reduced,b_ub=rhs,bounds=np.c_[lo,hi],
                method='highs-ipm',options={'time_limit':STAGE_SECONDS,'primal_feasibility_tolerance':1.e-8,
                                           'dual_feasibility_tolerance':1.e-8})
    seconds=time.monotonic()-start
    y=getattr(getattr(fit,'ineqlin',None),'marginals',None)
    available=y is not None and np.all(np.isfinite(y))
    q=np.zeros(len(h))
    if available:
        q[read_rows]=np.minimum(y,0.)
    w=[rat(u)-rat(v) for u,v in zip(q[-n:],q[-2*n:-n],strict=True)]
    norm=sum(map(abs,w))
    document={'retained_raw_columns':retained,'raw_pixel_group_indices':group,'raw_pixel_group_signs':sign,
              'members_in_each_group':count,'used_projection_rows':read_rows,
              'signed_original_full_row_indices':np.flatnonzero(q),'signed_row_weights':q[q!=0.]}
    support=None
    box=whole=Fraction(0)
    if norm:
        start_value,cost=compose(fast.shared,w)
        value,remainder=dual_residual(A,b,cost,q[:m])
        L=start_value+value+box_support(remainder,-fast.shared.caps,fast.shared.caps)
        f3,f4,rows=curvature_replay(fast,remainder)
        document.update(rows)
        upper=min(dot(w,seed),dot(w,physical))
        assert L<=L+f3<=L+f4<=upper
        goal=dot(w,target)
        box=max(Fraction(0),(L-goal)/norm)
        whole=max(Fraction(0),(L+f4-goal)/norm)
        support={'original_direction':[[j,*encode_step(v)] for j,v in enumerate(w) if v],
                 'norm_l1':encode_step(norm),'target_linear_value_nm':encode_step(goal),
                 'box_lower_nm':encode_step(L),'four_point_lower_nm':encode_step(L+f3),
                 'all_fast_lower_nm':encode_step(L+f4),'known_physical_upper_nm':encode_step(upper)}
    verdict=adjusted_support({'rank_free_support':support,'box_distance_lower_exact_nm':encode_step(box),
                              'full_fast_distance_lower_exact_nm':encode_step(whole)},allow,-score)
    candidate=None
    order=None
    if fit.x is not None:
        document['numerical_projected_solution']=fit.x
        shared=fast.shared
        original=shared.base.copy()
        original[retained]=fit.x[:len(retained)]
        mapped=group>=0
        idx=group[mapped]
        original[mapped]=sign[mapped]*fit.x[len(retained)+idx]/count[idx]
        candidate=candidate_within_mask(fast,A,b,original,seed,target)
        assert box<=decode(candidate['distance_exact_nm'])
        residual=M[m:m+n,:-1]@fit.x[:-1]+np.array(list(map(float,shared.constants)))-np.array(list(map(float,target)))
        order=np.abs(residual)
        document['all_numerical_aperture_deviations_nm']=order
    np.savez_compressed(path,**document)
    return {'active_aperture_indices':apertures.tolist(),'stage_matrix_shape':list(reduced.shape),
            'stage_matrix_sha256':model_digest(reduced,rhs,np.c_[lo,hi]),'solver_status':int(fit.status),
            'solver_message':fit.message,'lp_wall_seconds':seconds,'returned_signed_dual':bool(available),
            'numeric_relaxed_distance_nm':None if fit.fun is None else float(fit.fun),'rank_free_support':support,
            'moment_adjusted_support':verdict,'finite_original_candidate':candidate,
            'certificate':path.name,'certificate_sha256':digest(path)},order


def run(parent, r88, output, base):
    shared,A,b,target,seed,physical,score,allow,refs,ids,active,control,sibling=stock_coverage(parent,r88)
    solid=projection(A,b,shared,target,seed,True)
    M,h,l,u,*_=solid
    base_model=model_digest(M,h,np.c_[l,u])
    assert base_model==control['joint_projection']['matrix_sha256']
    assert r88['per_projection_seconds']==MAX_STAGES*STAGE_SECONDS
    fast=FastRows(shared)
    inputs=output/'coverage-reference-rows.npz'
    np.savez_compressed(inputs,reference_indices=refs,original_constraint_ids=ids)
    compatible=min(distance(physical,target),distance(seed,target))+max(allow)
    fixed={'frozen_reference_indices_file':inputs.name,'frozen_reference_indices_sha256':digest(inputs),
           'reference_readouts':len(refs),'raw_system_sha256':control['raw_system_sha256'],
           'full_projection_reference_sha256':base_model,'original_target_P95_exact_nm':encode_step(score),
           'archived_coverage_same_budget_status':control['joint_projection']['solver_status'],
           'archived_coverage_same_budget_lower_exact_nm':control['best_distance_lower_exact_nm'],
           'archived_other_224_lower_exact_nm':sibling['best_distance_lower_exact_nm'],
           'physical_distance_upper_nm':ceil_float(compatible),
           'initial_aperture_indices':active.tolist()}
    cases=[]
    checkpoint=output/'checkpoint.json'
    atomic_json(checkpoint,{**base,**fixed,'stage':'frozen_rows','cases':cases})
    for i in range(MAX_STAGES):
        proof, deviations=stage(A,b,solid,fast,target,seed,physical,active,allow,score,output/f'projection-stage-{i+1}.npz')
        good=proof['moment_adjusted_support']['excludes_sign_margin_ball']
        if good or i==MAX_STAGES-1:
            extra=[]
        else:
            absent=sorted(set(range(len(target)))-set(active.tolist()))
            if deviations is not None:
                absent.sort(key=lambda j:(-deviations[j],j))
            extra=absent[:ADD_AT_MOST]
        proof['added_for_next_stage']=extra
        cases.append(proof)
        atomic_json(checkpoint,{**base,**fixed,'stage':'projection_complete','cases':cases})
        print(json.dumps({'stage':i+1,'active_apertures':len(active),'lp_status':proof['solver_status'],
                          'distance_lower_nm':proof['moment_adjusted_support']['certified_full_fast_distance_lower_nm'],
                          'excludes':good}),flush=True)
        if good:
            break
        active=np.array(sorted(set(active.tolist())|set(extra)))
    best=max(decode(c['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']) for c in cases)
    assert best<=compatible
    return {**fixed,'cases':cases,'best_coverage_distance_lower_exact_nm':encode_step(best),
            'best_coverage_distance_lower_nm':float(best),'coverage_sign_margin_excluded':best>=-score}


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    arg=p.parse_args()
    old=checked_result(arg.parent,R88_SHA)
    v=arg.parent/'verification.json'
    receipt=json.loads((arg.parent/'archive_receipt.json').read_text())
    assert receipt['result_sha256']==R88_SHA and receipt['verification_sha256']==digest(v)
    assert json.loads(v.read_text())['certified_layouts']==['dual_support']
    protocol=Path(__file__).with_name('protocol.md')
    (arg.output/'protocol.md').write_bytes(protocol.read_bytes())
    data={'parent_R88_result_sha256':R88_SHA,'parent_R88_verification_sha256':digest(v),
          'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
          'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
          'original_readouts':old['original_readouts'],'first_fold_outer_nm':old['first_fold_outer_nm'],
          'main_LP_budget_seconds':MAX_STAGES*STAGE_SECONDS,'per_stage_LP_seconds':STAGE_SECONDS,
          'max_stages':MAX_STAGES,'add_per_stage':ADD_AT_MOST,'per_fast_row_seconds':PER_ROW_SECONDS,
          'total_budget_seconds':BUDGET_SECONDS,'new_real_acquisitions':0,'controls':controls()}
    ck=arg.output/'checkpoint.json'
    atomic_json(ck,{**data,'stage':'controls','cases':[]})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-started)))
    try:
        result=run(arg.parent,old,arg.output,data)
        state='completed'
    except TimeoutError:
        result=json.loads(ck.read_text())
        state='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(arg.output/'results.json',{**data,**result,'certification_status':state,
                 'elapsed_seconds':time.monotonic()-started,'checkpoint_sha256':digest(ck)})


if __name__ == '__main__':
    main()
