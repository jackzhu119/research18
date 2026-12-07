"""Certify a local repair of the R79 shared readouts without moving other pixels."""

import argparse
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_global_curvature import INNER_SECONDS
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import (FixedReadings, R62_SHA, R73_SHA, R75_SHA, R76_SHA, R78_SHA,
    ReadoutOuter, SharedRaster, WEIGHTS, model_digest, rat, read_model_inputs, time_limit)
from p95_support_cuts import atomic_json
from verify_exact_segment import encode_step
from verify_shared_raw_rank_patterns import RESULT_SHA as R79_SHA, case_inputs, exact_depths_from_grid, group_value


LP_SECONDS = 16.


def down(value):
    point = float(value)
    return nextafter(point,-inf) if rat(point)>value else point


def up(value):
    point = float(value)
    return nextafter(point,inf) if rat(point)<value else point


def sparse_rows(rows,n):
    column,values,offsets = [],[],[0]
    for terms,_ in rows:
        column.extend(j for j,_ in terms)
        values.extend(float(a) for _,a in terms)
        offsets.append(len(values))
    return csr_matrix((values,column,offsets),shape=(len(rows),n))


class LocalDepthChanges:
    def __init__(self,shared):
        model = shared.model
        retained = len(model.pixels)
        position = {j:i for i,j in enumerate(shared.columns[:retained])}
        W = shared.weights
        rows = []
        for j,polynomial in enumerate(shared.polynomials):
            lo,hi = W.indptr[j:j+2]
            native = [(position[k],-rat(w)) for k,w in zip(W.indices[lo:hi],W.data[lo:hi],strict=True) if k in position]
            terms = native+[(retained+k,w) for k,w in polynomial]
            rows.append((terms,Fraction(0)))
        self.rows = rows
        self.matrix = sparse_rows(rows,len(shared.columns))
        self.l1 = [sum(abs(v) for _,v in r) for r,_ in rows]

    def radius(self,negative_score,groups):
        L = sum(w*max(self.l1[j] for j in g) for w,g in zip(WEIGHTS,groups,strict=True))
        assert negative_score < 0 < L
        r = rat(down(-negative_score/(2*L)))
        assert 0<r*L<=-negative_score/2
        return r,L


def margin_system(raw,depth,B,raw_slack,depth_slack,radius):
    w = raw.shape[1]
    n = depth.shape[1]
    h = vstack((hstack((raw,csr_matrix((raw.shape[0],n))),format='csr'),
                hstack((csr_matrix((depth.shape[0],w)),depth),format='csr')),format='csr')
    A = hstack((h,np.ones((h.shape[0],1))),format='csr')
    b = np.array([float(v/radius) for v in raw_slack+depth_slack])
    E = hstack((-B,eye(n,format='csr'),csr_matrix((n,1))),format='csr')
    return A,b,E


def margin_lp(A,b,E,bounds,n):
    lo = np.r_[bounds[:,0],np.full(n+1,-inf)]
    hi = np.r_[bounds[:,1],np.full(n+1,inf)]
    c = np.r_[np.zeros(A.shape[1]-1),-1.]
    return linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=np.zeros(E.shape[0]),bounds=np.c_[lo,hi],
                   method='highs-ipm',options={'time_limit':LP_SECONDS,'primal_feasibility_tolerance':1e-9,
                                              'dual_feasibility_tolerance':1e-9})


def controls():
    a = csr_matrix([[1.]])
    empty = csr_matrix((0,1))
    scores = []
    for excess,expected in ((Fraction(1,8),.75),(Fraction(3,4),-.5)):
        A,b,E = margin_system(a,empty,csr_matrix([[1.]]),[-excess],[],Fraction(1,2))
        fit = margin_lp(A,b,E,np.array([[-1.,1.]]),1)
        assert fit.status==0 and fit.x[-1]==expected
        witness = excess+rat(fit.x[0])/2
        assert (witness<=0)==(expected>0)
        scores.append(float(witness))
    return {'repairable_row_excess_nm_after':scores[0],
            'unrepairable_row_excess_nm_after':scores[1]}


def bounds_for_local(x,cap,radius):
    r = np.array([[up(max(Fraction(-1),(-rat(h)-v)/radius)),
                   down(min(Fraction(1),(rat(h)-v)/radius))] for v,h in zip(x,cap,strict=True)])
    assert np.min(r[:,1])>=0 and np.max(r[:,0])<=0
    return r


def validate_repair(center,delta,raw0,cap,raw_rows,depth_rows,local,u,radius,L,groups,q0):
    cropped = tuple(map(rat,u))
    assert max(map(abs,cropped))<=1
    final = tuple(x+radius*v for x,v in zip(raw0,cropped,strict=True))
    in_box = all(abs(v)<=rat(h) for v,h in zip(final,cap,strict=True))
    h = [sum(a*cropped[i] for i,a in row) for row,_ in local.rows]
    d = tuple(a+radius*b for a,b in zip(delta,h,strict=True))
    q,p = group_value(center,d,groups)
    assert p<=q<=q0+L*radius<=q0/2<0
    raw_min = min(slacks(raw_rows,final))
    depth_min = min(slacks(depth_rows,d))
    feasible = in_box and min(raw_min,depth_min)>=0
    return {'original_box_feasible':in_box,'exact_finite_model_witness':feasible,
            'fixed_group_score_exact_nm':encode_step(q),'fixed_group_score_nm':float(q),
            'original_P95_exact_nm':encode_step(p),'original_P95_nm':float(p),
            'raw_inequality_minimum_slack_exact_nm':encode_step(raw_min),
            'raw_inequality_minimum_slack_nm':float(raw_min),
            'depth_minimum_slack_exact_nm':encode_step(depth_min),'depth_minimum_slack_nm':float(depth_min),
            'maximum_raw_correction_exact_nm':encode_step(radius*max(map(abs,cropped))),
            'exact_depth_deltas_nm':[encode_step(v) for v in d],
            'unchanged_omitted_pixels':True,'continuous_physical_surface_certified':False}


def run_case(shared,local,domain,groups,raw,rhs,previous,certificate,proof,destination):
    with np.load(proof,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['original_pixel_indices'],shared.image_indices)
        old = np.clip(z['numerical_linked_solution'][:shared.raw_width],-shared.caps,shared.caps)
    initial_delta = exact_depths_from_grid(shared,old)
    q0,p0 = group_value(domain.center,initial_delta,groups)
    assert float(q0)==certificate['unrepaired_raw_group_score_nm']<0
    assert float(p0)==certificate['unrepaired_raw_full_fold_P95_nm']<0
    radius,L = local.radius(q0,groups)
    m = raw[:,shared.columns].tocsr()
    origin = tuple(map(rat,old[shared.columns]))
    raw_rows = rational_rows(m,rhs)
    raw_slack = slacks(raw_rows,origin)
    depth_slack = slacks(domain.exact_rows,initial_delta)
    assert min(raw_slack)<0<=min(depth_slack)
    caps = shared.caps[shared.columns]
    bounds = bounds_for_local(origin,caps,radius)
    d = sparse_rows(domain.exact_rows,len(domain.center))
    A,b,E = margin_system(m,d,local.matrix,raw_slack,depth_slack,radius)
    t = time.monotonic()
    fit = margin_lp(A,b,E,bounds,len(domain.center))
    seconds = time.monotonic()-t
    arrays = {'mutable_column_indices':shared.columns,'original_pixel_indices':shared.image_indices}
    info = None
    if fit.x is not None:
        proposal = fit.x[:len(origin)]
        u = np.clip(proposal,bounds[:,0],bounds[:,1])
        arrays['normalized_repair'] = u
        arrays['normalized_solver_candidate'] = fit.x
        info = validate_repair(domain.center,initial_delta,origin,caps,raw_rows,domain.exact_rows,
                               local,u,radius,L,groups,q0)
    np.savez_compressed(destination,**arrays)
    return {'r79_certificate_sha256':digest(proof),'fixed_rank_groups':list(groups),
            'r79_LP_group_lower_nm':previous['rational_group_lower_numeric_nm'],
            'r79_analytic_seed_group_upper_nm':certificate['replayed_group_upper_nm'],
            'r79_analytic_seed_full_P95_nm':certificate['replayed_full_fold_P95_nm'],
            'inherited_physical_minimum_bracket_nm':previous['inherited_physical_minimum_bracket_nm'],
            'initial_group_score_exact_nm':encode_step(q0),'initial_group_score_nm':float(q0),
            'initial_raw_minimum_slack_nm':float(min(raw_slack)),
            'fixed_group_Lipschitz_exact':encode_step(L),'maximum_safe_radius_exact_nm':encode_step(radius),
            'maximum_safe_radius_nm':float(radius),'group_score_upper_over_radius_nm':up(q0+L*radius),
            'solver_seconds':seconds,'solver_status':int(fit.status),'solver_message':fit.message,
            'numeric_margin_scaled':None if fit.x is None else float(fit.x[-1]),
            'matrix_sha256':model_digest(A,b,bounds),'equality_matrix_sha256':model_digest(E,np.zeros(E.shape[0]),bounds),
            'candidate':info,'certificate':destination.name,'certificate_sha256':digest(destination)}


def run(parent,prior,verified,output,base):
    root = parent.parent
    r75 = checked_result(root/'round-75',R75_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    shared = SharedRaster(ReadoutOuter(fixed,r75['methods']))
    local = LocalDepthChanges(shared)
    center,_,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    assert len(shared.columns)==2894 and shared.count==26595
    np.testing.assert_array_equal(center,shared.center)
    results = {}
    context = {'unchanged_active_original_raster_pixels':shared.count-len(shared.model.pixels),
               'repair_variable_count':len(shared.columns)}
    atomic_json(output/'checkpoint.json',{**base,**context,'stage':'operators','cases':results})
    for layout,modes in prior['cases'].items():
        results[layout] = {}
        for mode,item in modes.items():
            metrics = verified['methods'][layout][mode]
            domain,groups,_,raw,rhs = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
            assert list(groups)==item['fixed_groups'] and metrics['first_limit_row_family']=='old_reference'
            proof = parent/item['certificate']
            assert digest(proof)==item['certificate_sha256']==metrics['certificate_sha256']
            name = output/f'{layout}-{mode}-local-repair.npz'
            report = run_case(shared,local,domain,groups,raw,rhs,item,metrics,proof,name)
            results[layout][mode] = report
            atomic_json(output/'checkpoint.json',{**base,**context,'stage':'case_completed','cases':results})
            candidate = report['candidate']
            print(json.dumps({'layout':layout,'calibration':mode,'solver_status':report['solver_status'],
                              'exact_finite_witness':None if candidate is None else candidate['exact_finite_model_witness'],
                              'actual_P95_nm':None if candidate is None else candidate['original_P95_nm']}),flush=True)
    return {**context,'cases':results}


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    prior = checked_result(args.parent,R79_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    verify = args.parent/'verification.json'
    assert receipt['results_sha256']==R79_SHA and receipt['verification_sha256']==digest(verify)
    verified = json.loads(verify.read_text())
    assert verified['results_sha256']==R79_SHA and verified['exact_replayed_candidates']==4
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R79_SHA,'parent_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'raw_data_sha256':prior['raw_data_sha256'],'original_readouts':prior['original_readouts'],
            'first_fold_outer_nm':prior['first_fold_outer_nm'],'new_real_acquisitions':0,
            'fixed_budget_seconds':INNER_SECONDS,'per_case_lp_seconds':LP_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls','cases':{}})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        result = run(args.parent,prior,verified,args.output,base)
        state = 'completed'
    except TimeoutError:
        result = {k:v for k,v in json.loads((args.output/'checkpoint.json').read_text()).items() if k not in base and k!='stage'}
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**result,'certification_status':state,
                'checkpoint_sha256':digest(args.output/'checkpoint.json'),'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
