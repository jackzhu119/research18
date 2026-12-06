"""Certify sharper R61 score supports with disjoint physical four-point constraints."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from archive_equivalence import checked_result, digest
from joint_p95 import CUTOFF, RANK_PADDING, SOLVER_MARGIN, order_rank, pair_constraints, rank_values, solve_rank
from p95_global_curvature import FixedReadings
from p95_robust_transfer import actual_readings, concatenate, raw_influence, transferred_directions
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_lines import TOL, p95
from verify_global import R61_SHA
from verify_line_circuits import RESULT_SHA as R64_SHA
from verify_witness import RESULT_SHA as R62_SHA


W = np.array([-1., 3., -3., 1.])
ROW_OUTWARD_NM = 1e-10


def four_point_candidates(a, observed_difference, halfwidth, epsilon):
    windows = sliding_window_view(a, 4, axis=1)
    extreme = epsilon * np.sign(windows)
    mismatch = extreme @ W - observed_difference
    orientation = np.sign(mismatch) * (abs(mismatch) > halfwidth)
    need = np.maximum(abs(mismatch) - halfwidth, 0.)
    slopes = abs(windows / W)
    sorted_indices = np.argsort(slopes, axis=2, kind='stable')
    shift = orientation[...,None]*W
    available = shift*extreme + abs(shift)*epsilon
    capacity = np.take_along_axis(available, sorted_indices, axis=2).cumsum(axis=2)
    assert np.all(need <= capacity[...,-1] + TOL)
    last = np.minimum(np.sum(capacity < need[...,None], axis=2), 3)
    selected_index = np.take_along_axis(sorted_indices, last[...,None], axis=2)[...,0]
    amount = np.take_along_axis(slopes, selected_index[...,None], axis=2)[...,0]
    signed = orientation * amount
    base = epsilon*abs(windows).sum(axis=2)
    cost = (epsilon*abs(windows-signed[...,None]*W).sum(axis=2)
            + halfwidth*abs(signed) + observed_difference*signed)
    return np.maximum(0.,base-cost), signed


def select_disjoint(gain):
    n_row, n_group = gain.shape
    width = n_group+3
    dp = np.zeros((n_row,width+1))
    take = np.zeros_like(dp,dtype=bool)
    for count in range(4,width+1):
        using = dp[:,count-4] + gain[:,count-4]
        skip = dp[:,count-1]
        take[:,count] = using > skip
        dp[:,count] = np.maximum(using,skip)
    selected = np.zeros_like(gain,dtype=bool)
    for row in range(n_row):
        count = width
        while count >= 4:
            if take[row,count]:
                selected[row,count-4] = True
                count -= 4
            else:
                count -= 1
    return selected, float(dp[:,-1].sum())


def replay_support(a, observed_difference, halfwidth, epsilon, q):
    residual = a.copy()
    for j,w in enumerate(W):
        residual[:,j:j+q.shape[1]] -= w*q
    budget = halfwidth*abs(q)
    signed = q*observed_difference
    value = epsilon*abs(residual).sum() + budget.sum() + signed.sum()
    # Re-evaluate the selected dual against all readouts and pad every sum outward.
    magnitude = epsilon * (abs(a).sum() + abs(W).sum()*abs(q).sum()) + budget.sum() + abs(signed).sum()
    rounding = 8*np.finfo(float).eps*(a.size+q.size+8)*magnitude + ROW_OUTWARD_NM
    return float(value), float(rounding)


def native_support(a, observed_difference, halfwidth, epsilon):
    gain, candidates = four_point_candidates(a,observed_difference,halfwidth,epsilon)
    selected,reduction = select_disjoint(gain)
    q = np.where(selected,candidates,0.)
    baseline = float(epsilon*abs(a).sum())
    raw,rounding = replay_support(a,observed_difference,halfwidth,epsilon,q)
    np.testing.assert_allclose(raw,baseline-reduction,atol=TOL,rtol=0)
    return min(baseline,raw+rounding), baseline, rounding, q


def controls():
    np.testing.assert_array_equal(np.stack([np.arange(4.)**c for c in range(3)])@W,np.zeros(3))
    # Independent piecewise integration of the absolute Peano kernel at its knots and zero.
    nodes = PITCH_NM*np.arange(4.)
    split = np.r_[nodes[:2],1.5*PITCH_NM,nodes[2:]]
    values = np.maximum(nodes[None,:]-split[:,None],0.)@W
    area = float(np.trapezoid(abs(values),split))
    np.testing.assert_allclose(area,1.5*PITCH_NM**2,atol=TOL,rtol=0)
    small_cap = .07
    a = W[None,:]
    got,old,_,q = native_support(a,np.zeros((1,1)),small_cap,EPS[0])
    np.testing.assert_allclose([got,old,q[0,0]],[small_cap,1.6,1.],rtol=0,atol=TOL)
    known_gain = np.array([[.2,.5,.4,.9,.6,.25,1.1]])
    order = np.arange(known_gain.shape[1])
    choices = [ix for count in range(len(order)+1) for ix in combinations(order,count)
               if all(b-a>=4 for a,b in zip(ix,ix[1:]))]
    _,answer = select_disjoint(known_gain)
    exact = max(known_gain[0,list(ix)].sum() for ix in choices)
    np.testing.assert_allclose(answer,exact,rtol=0,atol=TOL)
    return {'peano_absolute_area_nm2':area,'four_point_support_baseline_nm':old,
            'four_point_support_certified_nm':got,'short_row_checked_subsets':len(choices),
            'short_row_exact_support_reduction':answer}


def scan_influences(readings, observed):
    a = np.array([raw_influence(readings.geometry,w.toarray().reshape(N,N))
                  for w in readings.aperture[108:]])
    split = N*N
    gauges = [float(np.max(abs(readings.raster_drift.T@a[:,:split].T))),
              float(np.max(abs(readings.reference_drift.T@a[:,split:].T)))]
    assert min(gauges) >= 0. and max(gauges) < TOL
    expected = a@observed
    error = float(np.max(abs(expected-readings.center[108:])))
    assert error < TOL
    return a, {'polynomial_gauge_residual_by_kind':gauges,'linear_readout_identity_residual_nm':error}


def certify_directions(direction_table, a, dy, cap, reference_radius, output):
    records,indices,multipliers = [],[],[]
    pointers = [0]
    for j,direction in enumerate(direction_table):
        a_direction = direction@a
        two = []
        for sign in (1.,-1.):
            native = (sign*a_direction[:N*N]).reshape(N,N)
            support,baseline,rounding,q = native_support(native,dy,cap,EPS[0])
            other = float(abs(a_direction[N*N:])@reference_radius)
            nonzero = np.flatnonzero(q)
            indices.extend(nonzero)
            multipliers.extend(q.ravel()[nonzero])
            pointers.append(len(indices))
            two.append({'sense':int(sign),'readout_box_support_nm':baseline+other,
                        'certified_support_nm':support+other,'native_box_reduction_nm':baseline-support,
                        'outward_roundoff_nm':rounding,'disjoint_groups':len(nonzero)})
        records.append({'direction_index':j,'support':two})
        if (j+1)%30 == 0:
            print(f'Bounded {j+1} fixed aperture directions',flush=True)
    path=output/'curvature-duals.npz'
    np.savez_compressed(path,directions=direction_table,offsets=np.array(pointers,dtype=np.int64),
                        flat_index=np.array(indices,dtype=np.int32),
                        signed_multiplier=np.array(multipliers,dtype=np.float64))
    return records, {'file':path.name,'sha256':digest(path),'directions':len(direction_table),
                     'nonzero_dual_multipliers':len(indices)}


def propagate_scores(readings, a, ref_radius, directions, records, old_fold):
    all_supports = np.asarray([[s['certified_support_nm'] for s in r['support']] for r in records])
    box = np.asarray([[s['readout_box_support_nm'] for s in r['support']] for r in records])
    center = readings.center[108:]
    ranks, mixes = order_rank(108)
    old_independent = [float(np.quantile(center-box[:108,0],CUTOFF)),
                       float(np.quantile(center+box[:108,1],CUTOFF))]
    np.testing.assert_allclose(old_independent,old_fold['joint_box']['independent_interval_nm'],atol=TOL,rtol=0)
    lower = center-all_supports[:108,0]-ROW_OUTWARD_NM
    upper = center+all_supports[:108,1]+ROW_OUTWARD_NM
    independent = [float(np.quantile(lower,CUTOFF)),float(np.quantile(upper,CUTOFF))]
    kept = np.asarray(old_fold['candidate_rows'])
    old_radius = np.r_[np.full(N*N,EPS[0]),ref_radius]
    left,lo,hi = pair_constraints(a[kept]*old_radius)
    new_left = directions[:,kept]
    left = np.vstack([left,new_left])
    lo = np.r_[lo,-all_supports[108:,0]-RANK_PADDING]
    hi = np.r_[hi,all_supports[108:,1]+RANK_PADDING]
    limits = (lower[kept]-RANK_PADDING,upper[kept]+RANK_PADDING,
              rank_values(lower,ranks)-RANK_PADDING,rank_values(upper,ranks)+RANK_PADDING)
    signed = (-all_supports[kept,0]-RANK_PADDING,all_supports[kept,1]+RANK_PADDING)
    result = []
    tightened = independent.copy()
    for j,sense in enumerate(('min','max')):
        _,state=solve_rank(center[kept],np.eye(len(kept)),signed,limits,ranks,mixes,sense,(left,lo,hi))
        bound=state['dual_signed_objective_nm']
        if bound is not None:
            tightened[j]=(max(tightened[j],bound-SOLVER_MARGIN) if j==0 else
                          min(tightened[j],-bound+SOLVER_MARGIN))
        result.append(state)
    inherited = old_fold['covered_intersection_nm']
    intersection=[max(inherited[0],tightened[0]),min(inherited[1],tightened[1])]
    actual = float(p95(readings.truth.reshape(2,4,27))[1])
    assert intersection[0]-TOL<=actual<=intersection[1]+TOL
    return {'old_independent_nm':old_independent,'new_independent_nm':independent,
            'lower_array_nm':lower.tolist(),'upper_array_nm':upper.tolist(),'rank_solver':result,
            'old_effective_cover_nm':inherited,'new_outer_cover_nm':tightened,'covered_intersection_nm':intersection,
            'second_fold_positive_certified':intersection[0]>0.,
            'improvement_nm_by_endpoint':[intersection[0]-inherited[0],inherited[1]-intersection[1]]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    prior=checked_result(args.parent,R64_SHA)
    archive=json.loads((args.parent/'archive_receipt.json').read_text())
    assert archive['results_sha256']==R64_SHA and prior['new_real_measurements']==0
    r61=checked_result(args.parent.parent/'round-61',R61_SHA)
    r62=checked_result(args.parent.parent/'round-62',R62_SHA)
    assert r62['parent_result_sha256']==R61_SHA
    r60=args.parent.parent/'round-60'
    checked_result(r60,r61['parent_result_sha256'])
    path=r60/'certificates.json'
    assert digest(path)==r61['parent_certificates_sha256']
    old_directions=json.loads(path.read_text())[1]
    directions=transferred_directions(old_directions,108)
    assert directions.shape==(12,108)
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    experiments=controls()
    readings=FixedReadings(r62)
    clean,eta,_=actual_readings(readings.geometry)
    observed=concatenate(clean)+readings.error
    dy=sliding_window_view(observed[:N*N].reshape(N,N),4,axis=1)@W
    cap=1.5*readings.caps[0]*PITCH_NM**2 + ROW_OUTWARD_NM
    physical=dy-sliding_window_view(readings.error[:N*N].reshape(N,N),4,axis=1)@W
    assert np.max(abs(physical)) <= cap
    measurement_bound=readings.raw_caps[N*N:]+readings.transfer_caps
    a,identity=scan_influences(readings,observed)
    table=np.vstack([np.eye(108),directions])
    certificates,saved=certify_directions(table,a,dy,cap,measurement_bound,args.output)
    atomic_json(args.output/'checkpoint.json',{'certificate':saved,'support':certificates})
    outcome=propagate_scores(readings,a,measurement_bound,directions,certificates,r61['fold_results'][1])
    reduction=[g['native_box_reduction_nm'] for row in certificates for g in row['support']]
    atomic_json(args.output/'results.json',{
        'parent_result_sha256':R64_SHA,'joint_R61_result_sha256':R61_SHA,
        'inherited_source_archive_sha256':prior['inherited_source_archive_sha256'],
        'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
        'theory_sha256':digest(protocol.with_name('theory.md')),'certificate':saved,
        'support_checkpoint_sha256':digest(args.output/'checkpoint.json'),'controls':experiments,
        'observations':{'original_error_box_nm':EPS.tolist(),'switched_error_box':False,
                        'fixed_reference_reads':702,'fixed_apertures':216,'new_real_measurements':0},
        'horizontal_global_curvature_limit_nm_inverse':float(readings.caps[0]),
        'four_point_curvature_cap_nm':float(cap-ROW_OUTWARD_NM),
        'prespecified_outward_pad_nm':ROW_OUTWARD_NM,
        'analytic_max_four_point_difference_nm':float(np.max(abs(physical))),
        'native_aperture_identity':identity,'analytic_truth_p95_nm':p95(readings.truth.reshape(2,4,27)).tolist(),
        'first_fold_cover_inherited_nm':r61['fold_results'][0]['covered_intersection_nm'],
        'support_reduction_nm':{'max':float(max(reduction)),'median':float(np.median(reduction)),
                                'positive_direction_senses':sum(x>TOL for x in reduction)},
        'second_fold':outcome,'seconds':time.monotonic()-start,
    })
    print(json.dumps({'second_fold_cover_nm':outcome['covered_intersection_nm'],
                      'positive_second_fold':outcome['second_fold_positive_certified']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
