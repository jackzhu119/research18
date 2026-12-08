"""Independently replay R92's exact signed repairs, including every fast-axis row."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows, THIRD, box_min, certified_row, disjoint_bound
from p95_shared_raw_rank_patterns import N, NE, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot, expanse, rank95
from verify_coverage_dual_condition import RAW_SHA, R90_SHA, RESULT_SHA as R91_SHA, frozen_system
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_necessity import weighted_pixels


RESULT_SHA = '7cdb14451ce561bf114d990ab3fe43d8f7248ceefc65a90d75048e748bfb01f7'
RADIUS = Fraction(1,2**20)
METHODS = ('independent_box_objective','fixed_curvature_objective')


def apply_dual(A,b,cost,index,q):
    assert len(index)==len(q) and np.all(np.diff(index)>0)
    assert all(v<=0 for v in q)
    r=list(cost)
    value=Fraction(0)
    for i,p in zip(index,q,strict=True):
        if not p:
            continue
        value += p*rat(b[i])
        s,t=A.indptr[i:i+2]
        for j,u in zip(A.indices[s:t],A.data[s:t],strict=True):
            r[j] -= p*rat(u)
    return r,value


def frozen_curves(fast,r0,archive):
    shared=fast.shared
    local,caps=fast.rows_of_residual(r0)
    image_map={int(i):j for j,i in enumerate(shared.image_indices)}
    drift=[Fraction(0)]*shared.raw_width
    shift=off_grid_box=gain=Fraction(0)
    choices=[]
    for i,(c,cap) in enumerate(zip(local,caps,strict=True)):
        three=archive['R65_multipliers'][i]
        row=archive['row_multipliers'][i]
        rhs=fast.rhs[i]
        bounds=[box_min(c,cap),disjoint_bound(c,cap,fast.cap3,fast.center_third[i],three),
                certified_row(fast.W,rhs,c,cap,row)]
        chosen=bounds.index(max(bounds))
        choices.append(chosen)
        response=defaultdict(Fraction)
        intercept=Fraction(0)
        if chosen==1:
            for j in np.flatnonzero(three):
                value=rat(three[j])
                bound=fast.cap3+(1 if value>0 else -1)*fast.center_third[i][j]
                intercept -= abs(value)*bound
                for k,w in enumerate(THIRD):
                    response[j+k] -= value*w
        elif chosen==2:
            for j in np.flatnonzero(row):
                multiplier=rat(row[j])
                assert multiplier<0
                intercept += multiplier*rhs[j]
                raw=fast.W.getrow(j)
                for k,v in zip(raw.indices,raw.data,strict=True):
                    response[k] += multiplier*int(v)
        assert bounds[chosen]==intercept+box_min([u-response[k] for k,u in enumerate(c)],cap)
        gain += bounds[chosen]-bounds[0]
        shift += intercept
        for k,m in response.items():
            if k==N:
                drift[shared.count+3*i+2]=m*fast.alpha
            elif i*N+k in image_map:
                drift[image_map[i*N+k]]=m
            else:
                off_grid_box -= NE*abs(m)
    return drift,shift,off_grid_box,gain,choices


def box_penalty(h,caps):
    return sum(abs(x)*cap for x,cap in zip(h,caps,strict=True) if x)


def epigraph(B,b,caps,r,q,staged,details):
    active=np.unique(B.indices)
    np.testing.assert_array_equal(staged['optimization_original_columns'],active)
    h=np.array([float(r[j]*caps[j]/RADIUS) for j in active])
    columns=(diags([float(caps[j]) for j in active])@B[:,active].T).tocsr()
    sc=[]
    for j,v in enumerate(h):
        x=max(1.,abs(v),max(np.abs(columns.getrow(j).data),default=0.))
        m,e=math.frexp(x)
        sc.append(math.ldexp(1.,e-(m==.5)))
    diag=np.tile(sc,2)
    np.testing.assert_array_equal(diag,staged['constraint_dyadic_scales'])
    I=eye(len(h),format='csr')
    P=(diags(1./diag)@vstack((hstack((-columns,-I)),hstack((columns,-I))))).tocsr()
    P.sort_indices()
    hi=np.array([float(min(Fraction(1),-v/RADIUS)) for v in q])
    box=np.c_[np.r_[-np.ones(len(b)),np.zeros(len(h))],np.r_[hi,np.full(len(h),np.inf)]]
    c=np.r_[-b,np.ones(len(h))]
    rhs=np.r_[-h,h]/diag
    assert P.shape==(4652,3568) and list(P.shape)==details['epigraph_shape']
    assert P.nnz==details['matrix_nonzeros']==31888
    assert model_digest(P,rhs,box)==details['epigraph_sha256']
    assert model_digest(P,c,box)==details['objective_sha256']


def repair(q,reported):
    assert len(q)==len(reported) and np.all(np.isfinite(reported))
    delta=tuple(max(-RADIUS,min(RADIUS,-v,rat(u)*RADIUS)) for v,u in zip(q,reported,strict=True))
    reconstructed=tuple(v+u for v,u in zip(q,delta,strict=True))
    assert all(v<=0 for v in reconstructed) and all(abs(u)<=RADIUS for u in delta)
    return delta,reconstructed


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).parent
    assert digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_coverage_multiplier_repair.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['total_budget_seconds']==120.
    assert d['per_method_seconds']==8. and d['common_matrix_floor']==1.e-12 and decode(d['exact_perturbation_halfwidth'])==RADIUS
    assert list(d['controls'])==list(METHODS)
    for values in d['controls'].values():
        e_unconstrained, e_constrained=Fraction(1),Fraction(1,8)
        assert -Fraction(3,4)-Fraction(1,4)==decode(values['corrected_main_multiplier_exact'])==-1
        assert -Fraction(1,4)-e_unconstrained==decode(values['independent_box_exact_nm'])
        assert -Fraction(1,4)-e_constrained==decode(values['fixed_curvature_exact_nm'])

    p91=run.parent/'round-91'
    d91=checked_result(p91,R91_SHA)
    receipt=json.loads((p91/'archive_receipt.json').read_text())
    v91=p91/'verification.json'
    assert receipt['result_sha256']==d['parent_R91_result_sha256']==R91_SHA
    assert receipt['verification_sha256']==d['parent_R91_verification_sha256']==digest(v91)
    assert not d91['coverage_excludes_frozen_open_ball']
    p90=run.parent/'round-90'
    d90=checked_result(p90,R90_SHA)
    shared,A,b,refs,ids,target,seed,physical,score,allow,source=frozen_system(p91,d90)
    assert model_digest(A,b,shared.caps)==d91['original_system_sha256']==d['original_system_sha256']
    assert len(refs)==d['reference_readouts']==112 and d['first_fold_outer_nm']==d91['first_fold_outer_nm']
    assert score==decode(d['original_target_P95_exact_nm'])==rank95([rat(v)+x for v,x in zip(shared.center,target,strict=True)])
    assert -float(score)==d['sign_margin_nm'] and score<0
    assert float(min(expanse(seed,target),expanse(physical,target))+max(allow))==d['physical_distance_upper_nm']
    stage=source['stages'][0]
    assert d['original_direction']==stage['rank_free_support']['original_direction']==d91['original_direction']
    weights={j:decode(v) for j,*v in d['original_direction']}
    assert len(weights)==15
    w=tuple(weights.get(k,Fraction(0)) for k in range(len(target)))
    norm=sum(map(abs,w))
    origin,g=weighted_pixels(shared,w)
    a=dot(list(map(abs,w)),allow)/norm
    p=dot(w,target)
    upper=min(dot(w,seed),dot(w,physical))
    caps=(NE,)*shared.count+tuple(map(rat,shared.caps[shared.count:]))
    archive_path=p90/stage['certificate']
    assert digest(archive_path)==d['source_R90_certificate_sha256']==stage['certificate_sha256']
    fast=FastRows(shared)
    with np.load(archive_path,allow_pickle=False) as archive:
        j,values=archive['signed_original_full_row_indices'],archive['signed_row_weights']
        keep=j<len(b)
        j,v=j[keep],values[keep]
        q=tuple(map(rat,v))
        assert len(q)==d['cuts_used_original_rows']==1242 and all(x<0 for x in q)
        r0,b0=apply_dual(A,b,g,j,q)
        F,h,off,gain,choices=frozen_curves(fast,r0,archive)
    assert {('box','R65','R81')[k]:v for k,v in Counter(choices).items()}==d['frozen_fast_row_choices']
    assert h==decode(d['frozen_fast_shift_exact_nm']) and off==decode(d['frozen_fast_unlisted_pixel_box_exact_nm'])
    file=run/d['fixed_indices']
    assert digest(file)==d['fixed_indices_sha256']
    with np.load(file,allow_pickle=False) as cache:
        for k,expected in (('active_original_inequality_rows',j),('original_signed_multipliers',v),('retained_reference_indices',refs),
                           ('original_constraint_input_ids',ids),('fast_row_choice',choices)):
            np.testing.assert_array_equal(cache[k],expected)
    B,rhs=A[j].tocsr(),b[j]
    assert model_digest(B,rhs,v)==d['raw_repaired_system_sha256'] and list(B.shape)==d['raw_repaired_system_shape']
    r2=[u-v for u,v in zip(r0,F,strict=True)]
    original=origin+b0-box_penalty(r0,caps)
    curved=origin+b0+h+off-box_penalty(r2,caps)
    assert original+gain==curved<=upper

    def distance(l):
        return max(Fraction(0),(l-p)/norm-a)

    previous=decode(d91['best_certified_distance_lower_exact_nm'])
    assert previous==decode(d['source_R91_bound_unchanged_exact_nm'])<=distance(curved)<-score
    assert distance(curved)==decode(d['zero_repair_distance_lower_exact_nm'])
    metrics={}
    lows=[]
    assert tuple(c['method'] for c in d['cases'])==METHODS
    for i,case in enumerate(d['cases']):
        assert case['solver_status']==0 and case['proposal_available'] and 0<case['main_LP_wall_seconds']<8.
        f=run/case['certificate']
        assert digest(f)==case['certificate_sha256']
        with np.load(f,allow_pickle=False) as cert:
            epigraph(B,rhs,caps,r0 if i==0 else r2,q,cert,case)
            delta,q2=repair(q,cert['solver_normalized_increments'])
        assert sum(bool(x) for x in delta)==case['nonzero_multiplier_repairs']
        assert float(max(map(abs,delta)))==case['maximum_multiplier_repair']
        rem,shift=apply_dual(A,b,g,j,q2)
        after=[u-v for u,v in zip(rem,F,strict=True)]
        box=origin+shift-box_penalty(rem,caps)
        both=origin+shift+h+off-box_penalty(after,caps)
        assert box<=upper and both<=upper
        assert box==decode(case['original_box_direction_lower_exact_nm']) and both==decode(case['fixed_curvature_direction_lower_exact_nm'])
        assert float(distance(box))==case['original_box_distance_lower_nm'] and float(distance(both))==case['fixed_curvature_distance_lower_nm']
        L=max(previous,distance(box),distance(both))
        assert L==decode(case['certified_distance_lower_exact_nm']) and float(L)==case['certified_distance_lower_nm']
        assert L>-score and case['excludes_frozen_open_ball']
        for residual,key in ((rem,'line_penalties_independent_by_order_nm'),(after,'line_penalties_with_curvature_by_order_nm')):
            u=shared.count
            natural=[float(sum(abs(residual[k])*caps[k] for k in range(u+j,u+3*N,3))/norm) for j in range(3)]
            assert natural==case[key]
        lows.append(L)
        metrics[case['method']]={'certified_distance_lower_nm':float(L),'certified_distance_lower_exact_nm':encode_step(L),
            'independent_box_distance_nm':float(distance(box)),'frozen_curvature_distance_nm':float(distance(both)),
            'wall_seconds':case['main_LP_wall_seconds'],'solver_status':case['solver_status'],
            'signed_repaired_observation_rows':sum(bool(x) for x in q2),'changed_multipliers':case['nonzero_multiplier_repairs'],
            'maximum_multiplier_repair':case['maximum_multiplier_repair'],'certificate_sha256':case['certificate_sha256']}
    assert max(lows)==decode(d['best_certified_distance_lower_exact_nm']) and d['coverage_excludes_frozen_open_ball']
    units=verify_acquisition_units(run.parent)
    assert d['registered_R39_acquisitions']==units['registered_R39_acquisitions']==18
    assert d['prior_R55_replay_ids']==units['prior_R55_replay_ids'] and d['new_real_acquisitions']==units['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'verification_status':'completed','verification_implementation_sha256':digest(Path(__file__)),
            'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,'protocol_sha256':d['protocol_sha256'],
            'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],'reference_readouts':len(refs),
            'fixed_direction_apertures':len(weights),'frozen_fast_row_choices':d['frozen_fast_row_choices'],
            'verified_methods':len(metrics),'fixed_fast_rows_per_replay':N,'exact_row_replays':N*(1+len(metrics)),
            'target_P95_nm':float(score),'aperture_rounding_allowance_nm':float(a),'physical_distance_upper_nm':d['physical_distance_upper_nm'],
            'best_distance_lower_nm':float(max(lows)),'new_certified_designs':['nested_equal_coverage'],
            'curvature_gain_over_box_optimized_nm':float(lows[1]-lows[0]),'methods':metrics,**units}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ('run','raw','output'):
        parser.add_argument(label,type=Path)
    a=parser.parse_args()
    out=verify(a.run,a.raw)
    atomic_json(a.output,out)
    print(json.dumps(out))


if __name__=='__main__':
    main()
