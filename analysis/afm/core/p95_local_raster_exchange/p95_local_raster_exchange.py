"""Search exact raster-feasible directions one overlapping spline block at a time."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_exact_raster_feasibility import Exchange, REPLAY_GUARD_NM, maximal_step, minimum_rank_segment
from p95_global_curvature import FixedReadings, INNER_SECONDS
from p95_spline_readout_box import PhysicalModel
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_lines import TOL
from verify_exact_raster import RESULT_SHA as R68_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA, R62_SHA


BLOCK_WIDTH=8
BLOCK_STRIDE=4
BLOCK_SECONDS=15.


def block_order(exchange, initial):
    n=exchange.model.spline.count
    assert n>=BLOCK_WIDTH
    stops=np.unique(np.r_[np.arange(0,n-BLOCK_WIDTH+1,BLOCK_STRIDE),n-BLOCK_WIDTH])
    q=exchange.scores(initial)[108:]
    which=np.array([g[np.argmax(q[g])] for g in exchange.groups])
    _,weights=order_rank(108)
    action=(weights@exchange.score_matrix[108+which].toarray())[:exchange.model.width]
    blocks=[]
    for iy in stops:
        for ix in stops:
            block=(n*np.arange(iy,iy+BLOCK_WIDTH)[:,None]+np.arange(ix,ix+BLOCK_WIDTH)[None,:]).ravel()
            blocks.append((-float(abs(action[block]).sum()),int(iy),int(ix),block))
    blocks.sort(key=lambda entry:entry[:3])
    return blocks,which.tolist()


def affected_samples(native,block):
    delta=native[:,block].tocsr()
    delta.eliminate_zeros()
    rows=np.flatnonzero(np.diff(delta.indptr)>0)
    return rows,delta[rows]


def make_block_problem(exchange, state, block):
    width=exchange.model.width
    columns=np.r_[block,np.arange(width,exchange.static.shape[1])]
    rest=np.r_[state,0.,0.]
    rest[columns]=0.
    rows,native=affected_samples(exchange.native,block)
    contribution=exchange.native[rows]@rest[:width]
    padding=csr_matrix((len(rows),len(columns)-len(block)))
    observed=hstack([native,padding],format='csr')
    A=vstack([exchange.static[:,columns],observed,-observed],format='csr')
    b=np.r_[exchange.static_rhs-exchange.static@rest,exchange.high[rows]-contribution,
            contribution-exchange.low[rows]]
    return columns,rows,A,b


def boundary_evidence(exchange,initial,state,details):
    original_u=initial[:exchange.model.width]
    final_u=state[:exchange.model.width]
    changed=np.flatnonzero(original_u!=final_u)
    if len(changed):
        affected,_=affected_samples(exchange.native,changed)
        u=exchange.native[affected]@final_u
        margin=float(np.min(np.minimum(u-exchange.low[affected],exchange.high[affected]-u)))
    else:
        affected=np.empty(0,dtype=int)
        margin=None
    rigorous=bool(details['p95_nm'][1] < -TOL and
                  (margin is None or margin>REPLAY_GUARD_NM) and
                  min(details['readout_margin_nm'][1:])>REPLAY_GUARD_NM and
                  np.all(np.asarray(details['curvature_bound_nm_inverse'])<exchange.model.readings.caps))
    return {'native_changed_coefficients':len(changed),'native_affected_pixels':len(affected),
            'native_unchanged_pixels_bound_by_R67':N*N-len(affected),
            'native_touched_minimum_margin_nm':margin,'certified_negative':rigorous}


def search(exchange,initial,output):
    queue,active=block_order(exchange,initial)
    best=initial.copy()
    result=exchange.physical(best)
    assert result is not None
    history=[]
    proof=boundary_evidence(exchange,initial,best,result)
    started=time.monotonic()
    for priority,(negative_weight,iy,ix,block) in enumerate(queue,start=1):
        if time.monotonic()-started>=INNER_SECONDS:
            break
        cols,rows,A,b=make_block_problem(exchange,best,block)
        remaining=INNER_SECONDS-(time.monotonic()-started)
        if remaining<=0.:
            break
        before_solve=time.monotonic()
        sol=linprog(exchange.objective[cols],A_ub=A,b_ub=b,
                    bounds=np.c_[exchange.box_lo[cols],exchange.box_hi[cols]],method='highs',
                    options={'time_limit':min(remaining,BLOCK_SECONDS),
                             'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        item={'priority':priority,'y_start':iy,'x_start':ix,'R67_sensitivity_weight':-negative_weight,
              'affected_pixel_count':len(rows),'lp_shape':list(A.shape),'lp_nonzeros':int(A.nnz),
              'status':int(sol.status),'solver_message':sol.message,'solve_seconds':time.monotonic()-before_solve,
              'block_group_optimum_nm':None if sol.fun is None else float(sol.fun),'accepted':False}
        history.append(item)
        if sol.x is not None:
            trial=best.copy()
            trial[cols[:-2]]=sol.x[:-2]
            ready=exchange.native@best[:exchange.model.width]
            proposed=exchange.native@trial[:exchange.model.width]
            possible=maximal_step(ready,proposed,exchange.low,exchange.high)
            step,predicted,n_events=minimum_rank_segment(exchange.scores(best)[108:],exchange.scores(trial)[108:],possible)
            blended=best+step*(trial-best)
            item.update({'maximum_raster_safe_step':possible,'segment_selected_step':step,'segment_events':n_events,
                         'segment_predicted_p95_nm':predicted,
                         'trial_native_max_excess_nm':float(max(np.max(proposed-exchange.high),np.max(exchange.low-proposed)))})
            verify=exchange.physical(blended)
            item['whole_observation_replay_passed']=verify is not None
            if verify is not None:
                np.testing.assert_allclose(verify['p95_nm'][1],predicted,atol=TOL,rtol=0)
                admitted=boundary_evidence(exchange,initial,blended,verify)
                if admitted['certified_negative'] or verify['p95_nm'][1] < result['p95_nm'][1]-TOL:
                    best,result,proof=blended,verify,admitted
                    item['accepted']=True
                    item['accepted_p95_nm']=result['p95_nm']
                    item['accepted_native_shift_nm']=result['native_shift_nm']
                    print(f"Block {priority} accepted, second-fold P95 {result['p95_nm'][1]:.9f} nm",flush=True)
        atomic_json(output/'checkpoint.json',{'history':history,'best':result,'boundary':proof})
        if proof['certified_negative']:
            break
    return best,result,proof,history,{'available_blocks':len(queue),'R67_epigraph_active_apertures':active,
                                     'total_search_seconds':time.monotonic()-started}


def controls():
    A=csr_matrix([[.8,.2,0.],[.1,.9,0.],[0.,0.,1.]])
    rows,few=affected_samples(A,np.array([0]))
    np.testing.assert_array_equal(rows,[0,1])
    offset=np.array([.1,-.03,0.])
    proposed=offset+np.array([.1,0.,0.])
    e=A@proposed
    d=A@offset
    expected=few@np.array([.1])
    np.testing.assert_allclose(e[rows]-d[rows],expected,atol=TOL,rtol=0)
    assert e[2]==d[2]
    t,y,k=minimum_rank_segment(np.array([0.,1.]),np.array([1.,0.]),1.)
    assert t==.5 and y==.5
    return {'toy_unchanged_readout_nm':float(e[2]),'toy_local_changes_nm':expected.tolist(),
            'toy_optimal_rank_crossing_step':t,'toy_crossing_p95_nm':y,'toy_checked_events':k}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    r68=checked_result(args.parent,R68_SHA)
    receipt=json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R68_SHA and r68['original_reads']['new_real_measurements']==0
    base=args.parent.parent
    r67=checked_result(base/'round-67',R67_SHA)
    assert r68['parent_result_sha256']==R67_SHA
    original_file=base/'round-67'/r67['coefficient_witness_file']
    archived_file=args.parent/r68['best_witness_file']
    assert digest(original_file)==r67['coefficient_witness_sha256'] and digest(archived_file)==r68['best_witness_sha256']
    model=PhysicalModel(FixedReadings(checked_result(base/'round-62',R62_SHA)))
    with np.load(original_file,allow_pickle=False) as old,np.load(archived_file,allow_pickle=False) as arc:
        for key in ('knots_nm','readout_coefficients_nm','row_polynomial_coefficients_nm','reference_baseline'):
            np.testing.assert_array_equal(old[key],arc[key])
        np.testing.assert_array_equal(arc['knots_nm'],model.spline.knots)
        u=arc['readout_coefficients_nm']
        assert np.all(u>=model.lo) and np.all(u<=model.hi)
        initial=np.r_[u,arc['row_polynomial_coefficients_nm'],arc['reference_baseline']]
    groups=[np.asarray(g) for g in r68['fixed_rank_groups']]
    exchange=Exchange(model,groups)
    replay=exchange.physical(initial)
    assert replay is not None
    np.testing.assert_allclose(replay['p95_nm'],r68['best']['p95_nm'],atol=TOL,rtol=0)
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    tests=controls()
    winner,details,certificate,history,summary=search(exchange,initial,args.output)
    if certificate['certified_negative']:
        assert details['native_shift_nm']+TOL>=r68['r66_required_shift_lower_nm']
    shape=args.output/'best-global-spline.npz'
    np.savez_compressed(shape,knots_nm=model.spline.knots,readout_coefficients_nm=winner[:model.width],
                        row_polynomial_coefficients_nm=winner[model.width:-10],reference_baseline=winner[-10:],
                        p95_nm=np.array(details['p95_nm']))
    checkpoint={'history':history,'best':details,'boundary':certificate}
    atomic_json(args.output/'checkpoint.json',checkpoint)
    atomic_json(args.output/'results.json',{
        **checkpoint,'parent_result_sha256':R68_SHA,'R67_result_sha256':R67_SHA,'initial_surface_sha256':digest(archived_file),
        'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
        'theory_sha256':digest(protocol.with_name('theory.md')),'checkpoint_sha256':digest(args.output/'checkpoint.json'),
        'inherited_source_archive_sha256':r68['inherited_source_archive_sha256'],'original_reads':r68['original_reads'],
        'original_error_box_nm':EPS.tolist(),'full_curvature_bounds_nm_inverse':model.readings.caps.tolist(),
        'fixed_rank_groups':r68['fixed_rank_groups'],'inherited_global_second_fold_outer_nm':r68['inherited_second_fold_outer_nm'],
        'R66_required_shift_lower_nm':r68['r66_required_shift_lower_nm'],'initial_verified_surface':replay,
        'block_width':BLOCK_WIDTH,'block_stride':BLOCK_STRIDE,'per_block_budget_seconds':BLOCK_SECONDS,
        'total_budget_seconds':INNER_SECONDS,'search_summary':summary,'controls':tests,
        'second_fold_improvement_nm':replay['p95_nm'][1]-details['p95_nm'][1],
        'best_witness_file':shape.name,'best_witness_sha256':digest(shape),'seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
