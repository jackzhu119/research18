"""Tighten the fixed R58 P95 bounds with exact support of the raw error box."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import (CUTOFF, EPS, RANK_PADDING, SIDE_SECONDS, SOLVER_MARGIN, order_rank,
                       pair_constraints, rank_values, shift_observations, solve_rank)
from offgrid_curvature import analytical_height, X, Y
from quadratic_references import Design, FAST, TRANSVERSE
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, p95


PARENT_SHA = '5648243aa679bda86bb722358c19ae015f824ebe8687bf57300548331f2433dc'
OUTER_ROUNDS = 6
ORACLE_ROUNDS = 24
ORACLE_TOL = 1e-7
ENDPOINT_GOAL_NM = .005


class SupportPool:
    def __init__(self, matrix, center, group_size):
        self.matrix = matrix
        n = len(center)
        top = np.argsort(-center, kind='stable')[:group_size]
        combined = np.zeros(n)
        combined[top] = 1.
        directions = np.vstack((np.eye(n), combined))
        initial = np.sign(np.vstack((matrix,matrix[top].sum(axis=0)))).astype(np.int8)
        self.raw = list(np.vstack((np.zeros((1,matrix.shape[1]),dtype=np.int8), initial, -initial)))
        self.direction = list(np.vstack((np.zeros(n), directions, -directions)))
        self.points = list((matrix @ np.asarray(self.raw).T).T)
        self.seen = {hashlib.sha256(row.tobytes()).digest() for row in self.raw}

    def add(self, direction, raw):
        added = False
        for sign in (1,-1):
            corner = sign * raw
            key = hashlib.sha256(corner.tobytes()).digest()
            if key not in self.seen:
                self.seen.add(key)
                self.raw.append(corner)
                self.direction.append(sign * direction)
                self.points.append(self.matrix @ corner)
                added = True
        return added

    def project_or_separate(self, target):
        count = len(target)
        for iteration in range(1, ORACLE_ROUNDS + 1):
            points = np.asarray(self.points).T
            vertices = points.shape[1]
            upper = np.column_stack((np.vstack((points,-points)), -np.ones(2*count)))
            solution = linprog(np.r_[np.zeros(vertices),1.], A_ub=upper, b_ub=np.r_[target,-target],
                               A_eq=np.r_[np.ones(vertices),0.][None,:], b_eq=[1.], bounds=(0.,None),
                               method='highs',options={'time_limit':10.})
            if not solution.success:
                mixture=np.zeros(vertices)
                mixture[0]=1.
                return mixture, {'state':'projection_unresolved','upper':float(np.max(abs(target))),
                                 'lower':0.,'iterations':iteration}, None
            mixture = np.maximum(solution.x[:-1],0.)
            mixture /= mixture.sum()
            distance = float(np.max(abs(points @ mixture - target)))
            summary = {'state':'projected_within_tolerance','upper':distance,'lower':0.,'iterations':iteration}
            if distance <= ORACLE_TOL:
                return mixture, summary, None
            dual = solution.ineqlin.marginals
            u = dual[:count] - dual[count:]
            norm = np.sum(abs(u))
            if norm <= TOL:
                summary['state']='no_dual_direction'
                return mixture, summary, None
            u /= norm
            in_raw_space = self.matrix.T @ u
            height = float(np.sum(abs(in_raw_space)))
            lower = float(max(0.,u @ target - height))
            assert lower <= distance + SOLVER_MARGIN
            summary['lower'] = lower
            grew = self.add(u,np.sign(in_raw_space).astype(np.int8))
            if lower > ORACLE_TOL:
                summary['state']='separated'
                return mixture, summary, (u,height)
            if not grew:
                summary['state']='no_new_corner'
                return mixture, summary, None
        summary['state']='column_budget'
        return mixture, summary, None

    def noise(self, weights):
        selected = np.flatnonzero(weights)
        return weights[selected] @ np.asarray([self.raw[i] for i in selected])

    def save_witness(self, weights):
        return [{'weight':float(weights[j]), 'support_direction':compact(self.direction[j])}
                for j in np.flatnonzero(weights)]


def compact(direction):
    return [[int(j),float(direction[j])] for j in np.flatnonzero(direction)]


def validate_oracle():
    matrix = np.c_[np.array([[1.,0.],[0.,1.],[-1.,-1.]]),.1*np.eye(3)]
    excluded = np.full(3,.5)
    pair, lo, hi = pair_constraints(matrix)
    assert np.all(lo <= pair @ excluded) and np.all(pair @ excluded <= hi)
    pool = SupportPool(matrix,np.zeros(3),2)
    _, outside, support = pool.project_or_separate(excluded)
    assert support is not None and outside['lower'] > ORACLE_TOL
    assert outside['lower'] <= .4 + TOL and outside['upper'] >= .4 - TOL
    u, bound = support
    assert u @ excluded > bound
    interior = matrix @ np.array([.2,-.15,.4,-.3,.1])
    mixture, check, cut = pool.project_or_separate(interior)
    assert cut is None and check['upper'] <= ORACLE_TOL
    assert np.max(abs(matrix @ pool.noise(mixture) - interior)) <= ORACLE_TOL
    return {'pairwise_admissible_point':excluded.tolist(),'known_box_distance':.4,'outside':outside,'inside':check,
            'computed_excluding_support':{'direction':compact(u),'value':bound}}


def update_end(index, sense, baseline, scores, matrix, pool, readings, layout, side, all_cuts):
    kept=np.asarray(baseline['retained_rank_candidates'])
    center=scores[kept]
    ranks, coefficients=order_rank(len(scores))
    radius=np.abs(matrix).sum(axis=1)
    lo,hi=scores-radius,scores+radius
    limits=(lo[kept]-RANK_PADDING,hi[kept]+RANK_PADDING,rank_values(lo,ranks)-RANK_PADDING,rank_values(hi,ranks)+RANK_PADDING)
    offset=0 if sense=='min' else 1
    outer=float(baseline['shared_outer_interval_nm'][offset])
    best=np.zeros(len(pool.raw))
    for j, amount in baseline['diagnostics'][sense]['nonzero_witness_weights']:
        best[j]=amount
    best_value=float(np.quantile(scores+matrix @ pool.noise(best),CUTOFF))
    assert abs(best_value-baseline['attained_inner_endpoints_nm'][offset]) < TOL
    improvements=[]
    stop='outer_budget'
    for iteration in range(1,OUTER_ROUNDS+1):
        if abs(outer-best_value) <= ENDPOINT_GOAL_NM:
            stop='endpoint_gap_reached'
            break
        left,minima,maxima=side
        if all_cuts:
            left=np.vstack((left,*[u for u,h in all_cuts]))
            h=np.array([h for _,h in all_cuts]) + RANK_PADDING
            minima,maxima=np.r_[minima,-h],np.r_[maxima,h]
        solve, details=solve_rank(center,np.eye(len(center)),(-radius[kept]-RANK_PADDING,radius[kept]+RANK_PADDING),
                                 limits,ranks,coefficients,sense,(left,minima,maxima))
        dual=details['dual_signed_objective_nm']
        if dual is not None:
            outer = max(outer,dual-SOLVER_MARGIN) if sense=='min' else min(outer,-dual+SOLVER_MARGIN)
        step={'iteration':iteration,'applied_support_cuts':len(all_cuts),'milp':details,
              'current_outer_nm':outer,'current_witness_nm':best_value}
        improvements.append(step)
        if solve.x is None:
            stop='no_outer_candidate'
            break
        mixture, summary, cut=pool.project_or_separate(solve.x[:len(center)])
        step['projection']=summary
        candidate=float(np.quantile(scores+matrix @ pool.noise(mixture),CUTOFF))
        if (sense=='min' and candidate<best_value) or (sense=='max' and candidate>best_value):
            best_value,best=candidate,mixture
            step['current_witness_nm']=best_value
        assert outer <= best_value + TOL if sense=='min' else outer >= best_value - TOL
        if cut is None:
            stop='candidate_near_box' if summary['upper']<=ORACLE_TOL else 'separation_unresolved'
            break
        u,h=cut
        all_cuts.append((u,h))
        step['cut_index']=len(all_cuts)-1
        print(f'Fold {index+1} {sense} iteration {iteration}: outer {outer:.9f}, witness {best_value:.9f}',flush=True)
    noise=pool.noise(best)
    direct,_=endpoints(layout.estimate(*shift_observations(readings,noise)))
    expected=scores+matrix @ noise
    np.testing.assert_allclose(expected,direct[index].ravel(),atol=TOL,rtol=0)
    np.testing.assert_allclose(best_value,np.quantile(direct[index],CUTOFF),atol=TOL,rtol=0)
    assert np.max(abs(noise)) <= 1 + TOL
    return {'outer_nm':outer,'inner_nm':best_value,'gap_nm':abs(outer-best_value),'stop':stop,
            'iterations':improvements,'witness':pool.save_witness(best),
            'witness_sha256':hashlib.sha256(noise.astype('<f8').tobytes()).hexdigest()}


def atomic_json(path, data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def main():
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prior=checked_result(args.parent_run,PARENT_SHA)
    assert (args.parent_run/'archive_receipt.json').is_file() and prior['fixed_apertures']==216
    assert prior['error_box_nm']==EPS.tolist() and prior['additional_heights']==702
    rows=np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST])
    cols=np.arange(COLS.start,COLS.stop)
    active=np.flatnonzero(exact_row_support(rows).any(0))
    assert len(active)==232
    layout=Design(TRANSVERSE,(int(active[0]),int(active[-1])),FAST,active)
    common=layout.scans(analytical_height(X,Y))
    weights=np.empty((len(rows)*len(cols),sum(values.size for values in common)))
    for r,c,aperture in aperture_weights(rows,cols):
        weights[r*len(cols)+c]=np.concatenate([(weight*scale).ravel() for weight,scale in zip(layout.weights(aperture),EPS,strict=True)])
    readings=shift_observations(common,np.sign(weights[0]))
    scores,_=endpoints(layout.estimate(*readings))
    np.testing.assert_allclose(p95(scores),[r['observed_p95_nm'] for r in prior['fold_results']],atol=TOL,rtol=0)
    protocol=Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    report={'parent_result_sha256':PARENT_SHA,'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'inherited_source_archive_sha256':prior['inherited_source_archive_sha256'],'fixed_apertures':216,
            'additional_heights':702,'error_box_nm':EPS.tolist(),'new_real_measurements':0,
            'oracle_control':validate_oracle(),'outer_iterations_per_end':OUTER_ROUNDS,'milp_seconds_per_solve':SIDE_SECONDS,
            'projection_iterations_per_milp':ORACLE_ROUNDS,'endpoint_goal_nm':ENDPOINT_GOAL_NM,'fold_results':[]}
    certificates=[]
    for index, old in enumerate(prior['fold_results']):
        center=scores[index].ravel()
        matrix=weights[108*index:108*(index+1)]
        kept=np.asarray(old['retained_rank_candidates'])
        pool=SupportPool(matrix[kept],center[kept],7)
        paired=pair_constraints(matrix[kept]); cuts=[]
        subs={}
        for sense in ('min','max'):
            subs[sense]=update_end(index,sense,old,center,matrix,pool,readings,layout,paired,cuts)
            atomic_json(args.output/'checkpoint.json',{'completed_folds':report['fold_results'],'current_fold':index+1,'endpoints':subs})
        outer=[subs[key]['outer_nm'] for key in ('min','max')]
        inner=[subs[key]['inner_nm'] for key in ('min','max')]
        truth=old['truth_nm']
        assert outer[0]<=truth+TOL and outer[1]>=truth-TOL and outer[0]<=inner[0]+TOL and outer[1]>=inner[1]-TOL
        old_lo,old_hi=old['shared_outer_interval_nm']
        for value in subs.values():
            value['witness_terms']=len(value['witness'])
        certificates.append({'fold':index+1,'retained_aperture_indices':kept.tolist(),
                             'supports':[{'direction':compact(u),'value_nm':h} for u,h in cuts],
                             'witnesses':{k:v.pop('witness') for k,v in subs.items()}})
        report['fold_results'].append({'fold':index+1,'old_outer_interval_nm':[old_lo,old_hi],
            'new_outer_interval_nm':outer,'attained_inner_endpoints_nm':inner,'truth_nm':truth,'ends':subs,
            'n_cuts':len(cuts),'certified_width_gain_beyond_r58_nm':(old_hi-old_lo)-(outer[1]-outer[0])})
    atomic_json(args.output/'certificates.json',certificates)
    report['certificates_sha256']=digest(args.output/'certificates.json')
    report['elapsed_seconds']=time.monotonic()-started
    atomic_json(args.output/'results.json',report)


if __name__=='__main__':
    main()
