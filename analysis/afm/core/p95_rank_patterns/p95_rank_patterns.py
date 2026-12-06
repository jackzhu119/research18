"""Compare P95 rank-specific support directions with full-vector separation."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import (CUTOFF, RANK_PADDING, SIDE_SECONDS, SOLVER_MARGIN, order_rank,
                       pair_constraints, rank_values, shift_observations, solve_rank)
from offgrid_curvature import X, Y, analytical_height
from p95_support_cuts import (ENDPOINT_GOAL_NM, ORACLE_ROUNDS, ORACLE_TOL, OUTER_ROUNDS,
                             SupportPool, atomic_json, compact)
from quadratic_references import EPS, FAST, TRANSVERSE, Design
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, p95


PARENT_SHA = '8e3a228d14cd2a771432efd94ce1ff82473e77621a56b1af42292577e3d40d33'
BASE_SHA = '5648243aa679bda86bb722358c19ae015f824ebe8687bf57300548331f2433dc'


def fixed_pattern(center, groups, rank_weights, sign, pool, candidate=None):
    members = np.concatenate(groups)
    which = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    rights = -sign * center[members]
    start = time.monotonic()
    best = np.ones(1)
    upper = float(sum(w * np.max(sign * center[g]) for w,g in zip(rank_weights,groups,strict=True)))
    lower = None
    best_cut = None
    reason = 'column_budget'
    for iteration in range(1,ORACLE_ROUNDS+1):
        points = np.asarray(pool.points).T
        count = points.shape[1]
        operator = np.zeros((len(members), count+len(groups)))
        operator[:, :count] = sign * points[members]
        operator[np.arange(len(members)),count+which] = -1.
        lp = linprog(np.r_[np.zeros(count),rank_weights], A_ub=operator,b_ub=rights,
                     A_eq=np.r_[np.ones(count),np.zeros(len(groups))][None,:],b_eq=[1.],
                     bounds=[(0.,None)]*count + [(None,None)]*len(groups),method='highs',options={'time_limit':10.})
        if not lp.success:
            reason = 'rank_lp_unresolved'
            break
        mixture = np.maximum(lp.x[:count],0.)
        mixture /= mixture.sum()
        depths = center + points @ mixture
        value = float(sum(w*np.max(sign*depths[g]) for w,g in zip(rank_weights,groups,strict=True)))
        if value < upper + TOL:
            best,upper = mixture,value
        factors = np.maximum(-lp.ineqlin.marginals,0.)
        u = np.zeros_like(center)
        for j, group in enumerate(groups):
            dual_weights = factors[which==j]
            mass = dual_weights.sum()
            if mass <= TOL:
                raise ValueError('A positive-weight rank group lost its LP dual mass')
            np.add.at(u,group,sign*rank_weights[j]*dual_weights/mass)
        optimizer = pool.matrix.T @ u
        support = float(np.abs(optimizer).sum())
        certificate = float(u@center - support)
        assert certificate <= upper + SOLVER_MARGIN
        lower = certificate if lower is None else max(lower, certificate)
        if candidate is not None:
            offset, level = candidate
            violation = float(-support - u@offset)
            explains_cut = certificate > level+ORACLE_TOL and violation > ORACLE_TOL
            if explains_cut:
                best_cut = u,support,violation,certificate
                reason = 'excluded_rank_level'
                pool.add(u,np.sign(optimizer).astype(np.int8))
                break
            if upper <= level + ORACLE_TOL:
                reason = 'box_witness_matches_rank_level'
                break
        if upper - lower <= ORACLE_TOL:
            reason = 'rank_lp_gap_closed'
            break
        if not pool.add(u,np.sign(optimizer).astype(np.int8)):
            reason = 'no_new_box_column'
            break
    return best, {'rank_value_upper_nm':upper,'rank_support_lower_nm':lower,'iterations':iteration,
                  'seconds':time.monotonic()-start,'stop':reason}, best_cut


def small_control():
    matrix=np.c_[np.array([[1.,0.],[0.,1.],[-1.,-1.]]),.1*np.eye(3)]
    center=np.zeros(3); rank_weights=np.array([.35,.65]); candidate=-np.full(3,.2)
    side=pair_constraints(matrix)
    assert np.all(side[1]<=side[0]@candidate) and np.all(side[0]@candidate<=side[2])
    def solve(groups, sign, expected, proposed=None):
        pool=SupportPool(matrix,center,2)
        result, check, cut=fixed_pattern(center,groups,rank_weights,sign,pool,proposed)
        raw=pool.noise(result)
        assert np.max(abs(raw))<=1+TOL
        point=matrix@raw
        value=sum(w*np.max(sign*point[g]) for w,g in zip(rank_weights,groups,strict=True))
        np.testing.assert_allclose(value,check['rank_value_upper_nm'],atol=TOL,rtol=0)
        assert check['rank_support_lower_nm']<=expected+TOL and value>=expected-TOL
        return check,cut
    twice=(np.arange(3),np.arange(3))
    exact,_=solve(twice,1,-.1)
    assert abs(exact['rank_value_upper_nm']+.1)<ORACLE_TOL and abs(exact['rank_support_lower_nm']+.1)<ORACLE_TOL
    excluded,certificate=solve(twice,1,-.1,(candidate,-.2))
    assert certificate is not None and certificate[2]>0
    match,cut=solve((np.array([0,1]),np.array([0])),-1,-1.1,(np.full(3,.5),-.5))
    assert cut is None and match['rank_value_upper_nm']<=-.5+ORACLE_TOL
    return {'known_minimum_all_terms':-.1,'exact_rank_lp':exact,'rejected_level':excluded,
            'known_maximum_selected_terms':1.1,'candidate_with_inactive_infeasibility':match}


def run_endpoint(fold, sense, summary, depth, response, pool, readings, design, side, cuts):
    offset = int(sense=='max')
    sign = -1 if sense=='max' else 1
    outer=float(summary['shared_outer_interval_nm'][offset])
    kept=np.asarray(summary['retained_rank_candidates']); center=depth[kept]
    radii=np.abs(response).sum(axis=1)
    lo,hi=depth-radii,depth+radii
    ranks, qweights=order_rank(len(depth))
    limits=(lo[kept]-RANK_PADDING,hi[kept]+RANK_PADDING,
            rank_values(lo,ranks)-RANK_PADDING,rank_values(hi,ranks)+RANK_PADDING)
    best=np.zeros(len(pool.raw))
    for j, weight in summary['diagnostics'][sense]['nonzero_witness_weights']:
        best[j]=weight
    witness_value=float(np.quantile(depth + response@pool.noise(best),CUTOFF))
    assert abs(witness_value-summary['attained_inner_endpoints_nm'][offset])<TOL
    iterations=[]
    stop='outer_budget'
    for iteration in range(1,OUTER_ROUNDS+1):
        if abs(outer-witness_value)<=ENDPOINT_GOAL_NM:
            stop='endpoint_gap_reached'
            break
        block,lower,upper=side
        if cuts:
            block=np.vstack((block,*[c[0] for c in cuts]))
            support_values=np.array([c[1] for c in cuts])+RANK_PADDING
            lower,upper=np.r_[lower,-support_values],np.r_[upper,support_values]
        milp,solve=solve_rank(center,np.eye(len(center)),(-radii[kept]-RANK_PADDING,radii[kept]+RANK_PADDING),
                             limits,ranks,qweights,sense,(block,lower,upper))
        bound=solve['dual_signed_objective_nm']
        if bound is not None:
            outer=max(outer,bound-SOLVER_MARGIN) if sign==1 else min(outer,-bound+SOLVER_MARGIN)
        attempt={'iteration':iteration,'existing_cuts':len(cuts),'outer_nm':outer,'milp':solve,'witness_nm':witness_value}
        iterations.append(attempt)
        if milp.x is None:
            stop='no_outer_candidate'
            break
        n=len(kept)
        flags=milp.x[n+2:].reshape(2,n)>.5
        groups=tuple(np.flatnonzero(x if sign==-1 else ~x) for x in flags)
        required=ranks if sign==-1 else n-ranks+1
        assert all(len(group)>=count for group,count in zip(groups,required,strict=True))
        attempt['conditioned_sizes']=[len(g) for g in groups]
        mixture,result,cut=fixed_pattern(center,groups,qweights,sign,pool,(milp.x[:n],float(milp.fun)))
        attempt['rank_subproblem']=result
        value=float(np.quantile(depth+response@pool.noise(mixture),CUTOFF))
        if sign*value<sign*witness_value:
            best,witness_value=mixture,value
            attempt['witness_nm']=value
        assert sign*(outer-witness_value)<=TOL
        if cut is None:
            stop=result['stop']
            break
        cuts.append(cut)
        attempt['cut_index']=len(cuts)-1
        print(f'Fold {fold+1} {sense} step {iteration}: outer {outer:.9f}, feasible {witness_value:.9f}',flush=True)
    e=pool.noise(best)
    assert np.max(abs(e))<=1+TOL
    direct=endpoints(design.estimate(*shift_observations(readings,e)))[0]
    np.testing.assert_allclose(depth+response@e,direct[fold].ravel(),atol=TOL,rtol=0)
    np.testing.assert_allclose(witness_value,p95(direct)[fold],atol=TOL,rtol=0)
    return {'outer_nm':outer,'witness_nm':witness_value,'gap_nm':abs(outer-witness_value),
            'stop':stop,'iterations':iterations,'witness':pool.save_witness(best),
            'witness_sha256':hashlib.sha256(e.astype('<f8').tobytes()).hexdigest()}


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('parent_run','base_run','output'):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    parent=checked_result(args.parent_run,PARENT_SHA)
    baseline=checked_result(args.base_run,BASE_SHA)
    assert (args.parent_run/'archive_receipt.json').is_file() and parent['parent_result_sha256']==BASE_SHA
    assert baseline['error_box_nm']==EPS.tolist() and baseline['fixed_apertures']==216 and baseline['additional_heights']==702
    rows=np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST]); cols=np.arange(COLS.start,COLS.stop)
    active=np.flatnonzero(exact_row_support(rows).any(0))
    assert len(active)==232
    design=Design(TRANSVERSE,(int(active[0]),int(active[-1])),FAST,active)
    raw=design.scans(analytical_height(X,Y))
    weights=np.empty((len(rows)*len(cols),sum(v.size for v in raw)))
    for j,k,a in aperture_weights(rows,cols):
        weights[j*len(cols)+k]=np.concatenate([(w*eps).ravel() for w,eps in zip(design.weights(a),EPS,strict=True)])
    observed=shift_observations(raw,np.sign(weights[0])); depths=endpoints(design.estimate(*observed))[0]
    np.testing.assert_allclose(p95(depths),[r['observed_p95_nm'] for r in baseline['fold_results']],atol=TOL,rtol=0)
    protocol=Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    result={'parent_result_sha256':PARENT_SHA,'base_result_sha256':BASE_SHA,'program_sha256':digest(Path(__file__)),
            'protocol_sha256':digest(protocol),'inherited_source_archive_sha256':parent['inherited_source_archive_sha256'],
            'new_real_measurements':0,'additional_heights':702,'fixed_apertures':216,'error_box_nm':EPS.tolist(),
            'small_control':small_control(),'outer_iterations_per_end':OUTER_ROUNDS,'lp_expansions_per_outer':ORACLE_ROUNDS,
            'milp_seconds_per_solve':SIDE_SECONDS,'endpoint_goal_nm':ENDPOINT_GOAL_NM,'fold_results':[]}
    cert=[]
    for fold,(old,base) in enumerate(zip(parent['fold_results'],baseline['fold_results'],strict=True)):
        response=weights[108*fold:108*(fold+1)]; depth=depths[fold].ravel()
        keep=np.asarray(base['retained_rank_candidates']); pool=SupportPool(response[keep],depth[keep],7)
        side=pair_constraints(response[keep]); cuts=[]; ends={}
        for sense in ('min','max'):
            ends[sense]=run_endpoint(fold,sense,base,depth,response,pool,observed,design,side,cuts)
            atomic_json(args.output/'checkpoint.json',{'finished_folds':result['fold_results'],'current_fold':fold+1,'ends':ends})
        outer=[ends[key]['outer_nm'] for key in ('min','max')]
        inner=[ends[key]['witness_nm'] for key in ('min','max')]
        truth=base['truth_nm']
        assert outer[0]<=truth+TOL and outer[1]>=truth-TOL and outer[0]<=inner[0]+TOL and outer[1]>=inner[1]-TOL
        cert.append({'fold':fold+1,'retained_aperture_indices':keep.tolist(),
                     'supports':[{'direction':compact(c[0]),'value_nm':c[1],'candidate_exclusion_nm':c[2],
                                  'signed_rank_lower_nm':c[3]} for c in cuts],
                     'witnesses':{key:ends[key].pop('witness') for key in ('min','max')}})
        result['fold_results'].append({'fold':fold+1,'r59_outer_interval_nm':old['new_outer_interval_nm'],
            'r59_witness_endpoints_nm':old['attained_inner_endpoints_nm'],'r60_outer_interval_nm':outer,
            'r60_witness_endpoints_nm':inner,'truth_nm':truth,'ends':ends,'n_cuts_generated':len(cuts)})
    atomic_json(args.output/'certificates.json',cert)
    result['certificates_sha256']=digest(args.output/'certificates.json')
    result['elapsed_seconds']=time.monotonic()-started
    atomic_json(args.output/'results.json',result)


if __name__=='__main__':
    main()
