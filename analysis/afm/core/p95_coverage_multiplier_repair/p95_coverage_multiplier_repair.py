"""Repair a fixed 112-point support on the original signed observation rows."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import diags, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import FastRows, THIRD, box_min, certified_row, disjoint_bound
from p95_reference_necessity import compose, dot
from p95_shared_raw_rank_patterns import N, NE, model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from verify_coverage_dual_condition import RESULT_SHA as R91_SHA, R90_SHA, frozen_system, residual_from_signed
from verify_exact_segment import decode, encode_step


BUDGET = 120.
METHOD_SECONDS = 8.
ACC = Fraction(1, 2**20)
COEFFICIENT_FLOOR = 1.e-12
METHODS = ('independent_box_objective', 'fixed_curvature_objective')


def curvature_terms(fast, residual, old):
    """Lift the selected old row supports to the original pixel and polynomial columns."""
    shared = fast.shared
    coefficient = [Fraction(0)]*shared.raw_width
    pixel_to_column = {int(p): j for j,p in enumerate(shared.image_indices)}
    costs, quad_caps = fast.rows_of_residual(residual)
    choice = []
    shift = outside = improvement = Fraction(0)
    raw_disjoint, raw_fast = old['R65_multipliers'], old['row_multipliers']
    assert len(raw_disjoint) == len(raw_fast) == N
    for y, (c, cap) in enumerate(zip(costs, quad_caps, strict=True)):
        b = fast.rhs[y]
        v0 = box_min(c,cap)
        v3 = disjoint_bound(c,cap,fast.cap3,fast.center_third[y],raw_disjoint[y])
        v4 = certified_row(fast.W,b,c,cap,raw_fast[y])
        values = (v0,v3,v4)
        which = max(range(len(values)), key=values.__getitem__)
        choice.append(which)
        g = [Fraction(0)]*(N+1)
        bias = Fraction(0)
        if which == 1:
            for x in np.flatnonzero(raw_disjoint[y]):
                q = rat(raw_disjoint[y,x])
                bias -= q*fast.center_third[y][x]+abs(q)*fast.cap3
                for s,val in enumerate(THIRD):
                    g[x+s] -= q*val
        if which == 2:
            for i in np.flatnonzero(raw_fast[y]):
                q = rat(raw_fast[y,i])
                assert q < 0
                bias += q*b[i]
                start,stop = fast.W.indptr[i:i+2]
                for j,v in zip(fast.W.indices[start:stop],fast.W.data[start:stop],strict=True):
                    g[j] += q*int(v)
        assert bias+box_min([v-u for v,u in zip(c,g,strict=True)],cap) == values[which]
        improvement += values[which]-v0
        shift += bias
        for x,v in enumerate(g[:-1]):
            if not v:
                continue
            column = pixel_to_column.get(y*N+x)
            if column is None:
                outside -= NE*abs(v)
            else:
                coefficient[column] = v
        coefficient[shared.count+3*y+2] = fast.alpha*g[-1]
    return tuple(coefficient), shift, outside, improvement, np.array(choice,dtype=np.int8)


def box_lower(residual, caps):
    return -sum(abs(g)*v for g,v in zip(residual,caps,strict=True) if g)


def linearized(A,b,caps,wave,reference,radius):
    """Offer a signed increment to the archived multipliers in units of radius."""
    columns = np.unique(A.indices)
    G = A[:,columns].T.tocsr()
    weights = np.array([float(caps[j]) for j in columns])
    target = np.array([float(caps[j]*wave[j]/radius) for j in columns])
    R = G.multiply(weights[:,None]).tocsr()
    identity = eye(len(columns),format='csr')
    sparse = vstack([hstack([-R,-identity]),hstack([R,-identity])],format='csr')
    row_measure = np.maximum(1.,np.abs(target))
    np.maximum.at(row_measure,np.repeat(np.arange(R.shape[0]),np.diff(R.indptr)),np.abs(R.data))
    mantissa, exp = np.frexp(row_measure)
    scale = np.ldexp(np.ones_like(row_measure),exp-(mantissa==.5))
    scale = np.tile(scale,2)
    P = (diags(1./scale)@sparse).tocsr()
    P.sort_indices()
    d = np.r_[-target,target]/scale
    cost = np.r_[-b,np.ones(len(columns))]
    var_upper = np.array([min(1.,float(-q/radius)) for q in reference])
    bounds = np.c_[np.r_[-np.ones(len(b)),np.zeros(len(columns))], np.r_[var_upper,np.full(len(columns),np.inf)]]
    return P,d,cost,bounds,columns,scale


def solve(P,d,cost,bounds):
    assert np.min(np.abs(P.data[P.data!=0.])) > COEFFICIENT_FLOOR
    start = time.monotonic()
    fit = linprog(cost,A_ub=P,b_ub=d,bounds=bounds,method='highs-ipm',options={
        'time_limit':METHOD_SECONDS,'small_matrix_value':COEFFICIENT_FLOOR,
        'primal_feasibility_tolerance':1.e-8,'dual_feasibility_tolerance':1.e-8,'ipm_optimality_tolerance':1.e-8})
    return fit,time.monotonic()-start


def increments(fit,radius,reference):
    if fit.x is None or not np.all(np.isfinite(fit.x)):
        return None
    u = fit.x[:len(reference)]
    return [max(-radius,min(radius,-q,rat(v)*radius)) for q,v in zip(reference,u,strict=True)]


def corrected(residual,A,b,delta):
    tail = list(residual)
    shift = dot(delta,list(map(rat,b)))
    for i,u in enumerate(delta):
        if not u:
            continue
        start,stop = A.indptr[i:i+2]
        for k,a in zip(A.indices[start:stop],A.data[start:stop],strict=True):
            tail[k] -= u*rat(a)
    return tail,shift


def controls():
    from scipy.sparse import csr_matrix

    A = csr_matrix([[-1.,-1.]])
    b = np.array([.25])
    caps = (Fraction(1),Fraction(16))
    q = (Fraction(-3,4),)
    goal = (Fraction(0),Fraction(1))
    initial = [v-Fraction(3,4) for v in goal]
    records = {}
    for method in METHODS:
        curv = method == 'fixed_curvature_objective'
        part = [Fraction(1),Fraction(0)] if curv else [Fraction(0)]*2
        P,d,cost,bounds,_,_ = linearized(A,b,caps,[v+h for v,h in zip(initial,part,strict=True)],q,Fraction(1,4))
        fit,_ = solve(P,d,cost,bounds)
        assert fit.status == 0
        delta = increments(fit,Fraction(1,4),q)
        r,s = corrected(initial,A,b,delta)
        assert delta == [Fraction(-1,4)]
        raw = s+q[0]/4+box_lower(r,caps)
        fixed = s+q[0]/4-Fraction(1,8)+box_lower([r[0]+1,r[1]],caps)
        assert raw == Fraction(-5,4) and fixed == Fraction(-3,8)
        records[method] = {'corrected_main_multiplier_exact':encode_step(q[0]+delta[0]),
                           'independent_box_exact_nm':encode_step(raw),'fixed_curvature_exact_nm':encode_step(fixed)}
    return records


def penalties(shared,residual,caps,norm):
    block = shared.count
    pieces = [sum(abs(residual[j])*caps[j] for j in range(block+k,block+3*N,3))/norm for k in range(3)]
    return list(map(float,pieces))


def calculate(parent,d91,output,base):
    p90 = parent.parent/'round-90'
    d90 = checked_result(p90,R90_SHA)
    shared,A,b,refs,ids,target,seed,physical,score,allow,source = frozen_system(parent,d90)
    assert model_digest(A,b,shared.caps) == d91['original_system_sha256']
    assert len(refs) == d91['reference_readouts'] == 112 and score == decode(d91['original_target_P95_exact_nm'])
    stage = source['stages'][0]
    p = p90/stage['certificate']
    assert digest(p) == d91['archived_equal_coverage']['source_certificate_sha256'] == stage['certificate_sha256']
    original = d91['original_direction']
    assert original == stage['rank_free_support']['original_direction'] and len(original) == 15
    placements = {int(i):decode(v) for i,*v in original}
    w = tuple(placements.get(j,Fraction(0)) for j in range(len(target)))
    center, g = compose(shared,w)
    norm = sum(map(abs,w))
    margin = dot(list(map(abs,w)),allow)/norm
    pivot = dot(w,target)
    known_upper = min(dot(w,seed),dot(w,physical))
    caps = (NE,)*shared.count+tuple(map(rat,shared.caps[shared.count:]))
    with np.load(p,allow_pickle=False) as archive:
        j,v = archive['signed_original_full_row_indices'],archive['signed_row_weights']
        keep = j < len(b)
        j,v = j[keep],v[keep]
        assert len(j) == 1242 and np.all(v < 0.)
        raw_shift, r0 = residual_from_signed(A,b,g,j,v)
        F,h,extra,old_fast_gain,choice = curvature_terms(FastRows(shared),r0,archive)
        q = tuple(map(rat,v))
    Ass, rhs = A[j].tocsr(), b[j]
    Ass.sort_indices()
    rfast = [x-y for x,y in zip(r0,F,strict=True)]
    old_box = center+raw_shift+box_lower(r0,caps)
    old_fixed = center+raw_shift+h+extra+box_lower(rfast,caps)
    assert old_fixed == old_box+old_fast_gain <= known_upper
    prior = d91['archived_equal_coverage']
    assert 0 <= old_box-decode(prior['transferred_box_lower_exact_nm']) < Fraction(1,10**10)
    assert 0 <= old_fixed-decode(prior['transferred_R81_lower_exact_nm']) < Fraction(1,10**10)

    def certified(lower):
        return max(Fraction(0),(lower-pivot)/norm-margin)

    original_proof = decode(d91['best_certified_distance_lower_exact_nm'])
    assert original_proof <= certified(old_fixed) < -score
    snapshot = output/'fixed-multiplier-indices.npz'
    np.savez_compressed(snapshot,retained_reference_indices=refs,original_constraint_input_ids=ids,
                       active_original_inequality_rows=j,original_signed_multipliers=v,fast_row_choice=choice)
    base.update(original_system_sha256=d91['original_system_sha256'],source_R90_certificate_sha256=digest(p),
                source_R91_bound_unchanged_exact_nm=encode_step(original_proof),reference_readouts=len(refs),
                original_target_P95_exact_nm=encode_step(score),sign_margin_nm=float(-score), original_direction=original,
                exact_perturbation_halfwidth=encode_step(ACC),cuts_used_original_rows=len(j),
                frozen_fast_row_choices={('box','R65','R81')[k]:v for k,v in sorted(Counter(choice.tolist()).items())},
                frozen_fast_shift_exact_nm=encode_step(h),frozen_fast_unlisted_pixel_box_exact_nm=encode_step(extra),
                fixed_indices=snapshot.name,fixed_indices_sha256=digest(snapshot),
                raw_repaired_system_shape=list(Ass.shape),raw_repaired_system_sha256=model_digest(Ass,rhs,v),
                zero_repair_distance_lower_exact_nm=encode_step(certified(old_fixed)),
                zero_repair_distance_lower_nm=float(certified(old_fixed)),physical_distance_upper_nm=d91['physical_distance_upper_nm'])
    checkpoint = output/'checkpoint.json'
    atomic_json(checkpoint,{**base,'stage':'frozen_old_multiplier_replayed'})
    for method in METHODS:
        model = r0 if method == 'independent_box_objective' else rfast
        P,d,cost,bounds,active,scale = linearized(Ass,rhs,caps,model,q,ACC)
        fit,elapsed = solve(P,d,cost,bounds)
        delta = increments(fit,ACC,q)
        entry = {'optimization_original_columns':active,'constraint_dyadic_scales':scale}
        have = delta is not None
        if have:
            entry['solver_normalized_increments'] = fit.x[:len(q)]
        else:
            delta = [Fraction(0)]*len(q)
        assert all(abs(x)<=ACC and z+x<=0 for x,z in zip(delta,q,strict=True))
        remaining,change = corrected(r0,Ass,rhs,delta)
        adjusted = [x-y for x,y in zip(remaining,F,strict=True)]
        raw_lower = center+raw_shift+change+box_lower(remaining,caps)
        fixed_lower = center+raw_shift+change+h+extra+box_lower(adjusted,caps)
        assert raw_lower <= known_upper and fixed_lower <= known_upper
        raw_d, combined_d = certified(raw_lower),certified(fixed_lower)
        best = max(raw_d,combined_d,original_proof)
        path = output/f'{method}.npz'
        np.savez_compressed(path,**entry)
        row = {'method':method,'solver_status':int(fit.status),'solver_message':fit.message,'main_LP_wall_seconds':elapsed,
               'proposal_available':have,'epigraph_shape':list(P.shape),'epigraph_sha256':model_digest(P,d,bounds),
               'objective_sha256':model_digest(P,cost,bounds),'matrix_nonzeros':P.nnz,
               'numerical_centered_objective':None if fit.fun is None else float(fit.fun),
               'nonzero_multiplier_repairs':sum(bool(x) for x in delta),'maximum_multiplier_repair':float(max(map(abs,delta))),
               'original_box_direction_lower_exact_nm':encode_step(raw_lower),'fixed_curvature_direction_lower_exact_nm':encode_step(fixed_lower),
               'original_box_distance_lower_nm':float(raw_d),'fixed_curvature_distance_lower_nm':float(combined_d),
               'certified_distance_lower_exact_nm':encode_step(best),'certified_distance_lower_nm':float(best),
               'line_penalties_independent_by_order_nm':penalties(shared,remaining,caps,norm),
               'line_penalties_with_curvature_by_order_nm':penalties(shared,adjusted,caps,norm),
               'excludes_frozen_open_ball':best>=-score,'certificate':path.name,'certificate_sha256':digest(path)}
        base['cases'].append(row)
        atomic_json(checkpoint,{**base,'stage':'method_complete'})
        print(json.dumps({k:row[k] for k in ('method','solver_status','proposal_available','certified_distance_lower_nm','excludes_frozen_open_ball')}),flush=True)


def main():
    begin = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    old = checked_result(a.parent,R91_SHA)
    proof = a.parent/'verification.json'
    r91 = json.loads(proof.read_text())
    r = json.loads((a.parent/'archive_receipt.json').read_text())
    assert r['result_sha256']==r91['result_sha256']==R91_SHA and r['verification_sha256']==digest(proof)
    assert r91['old_active_signed_observation_rows']==1242 and not old['coverage_excludes_frozen_open_ball']
    protocol = Path(__file__).with_name('protocol.md')
    (a.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_R91_result_sha256':R91_SHA,'parent_R91_verification_sha256':digest(proof),
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
            'original_readouts':old['original_readouts'],'first_fold_outer_nm':old['first_fold_outer_nm'],
            'registered_R39_acquisitions':r91['registered_R39_acquisitions'],'prior_R55_replay_ids':r91['prior_R55_replay_ids'],
            'new_real_acquisitions':0,'controls':controls(),'per_method_seconds':METHOD_SECONDS,'total_budget_seconds':BUDGET,
            'common_matrix_floor':COEFFICIENT_FLOOR,'cases':[]}
    ck = a.output/'checkpoint.json'
    atomic_json(ck,{**base,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET-(time.monotonic()-begin)))
    try:
        calculate(a.parent,old,a.output,base)
        state = 'completed'
    except TimeoutError:
        base = json.loads(ck.read_text())
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    baseline = decode(old['best_certified_distance_lower_exact_nm'])
    best = max([baseline]+[decode(row['certified_distance_lower_exact_nm']) for row in base['cases']])
    assert float(best) <= old['physical_distance_upper_nm']
    atomic_json(a.output/'results.json',{**base,'certification_status':state,
                'best_certified_distance_lower_exact_nm':encode_step(best),'best_certified_distance_lower_nm':float(best),
                'coverage_excludes_frozen_open_ball':best>=-decode(old['original_target_P95_exact_nm']),
                'checkpoint_sha256':digest(ck),'elapsed_seconds':time.monotonic()-begin})


if __name__=='__main__':
    main()
