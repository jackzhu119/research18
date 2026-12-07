"""Strengthen each fixed R79 rank dual with full-field fast-axis curvature."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_curvature_support import native_support
from p95_drift_full_model_bound import PHYSICAL_PAD, PITCH_NM, ceil_float
from p95_global_curvature import INNER_SECONDS
from p95_local_reference_repair import R62_SHA, R73_SHA, R75_SHA, R76_SHA, R78_SHA, R79_SHA
from p95_shared_raw_rank_patterns import (FixedReadings, N, NE, ReadoutOuter, SharedRaster, WEIGHTS, below,
    fixed_rank_problem, model_digest, rat, read_model_inputs, time_limit)
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_local_reference_repair import RESULT_SHA as R80_SHA, corrected_coordinates, exact_native_changes
from verify_shared_raw_rank_patterns import case_inputs


ROW_SECONDS = 16./N
SECOND = (1,-2,1)
THIRD = (-1,3,-3,1)


def lin_diff(values,factors):
    return [sum(w*x for w,x in zip(factors,values[i:i+len(factors)],strict=True))
            for i in range(len(values)-len(factors)+1)]


def operator(n):
    m,j = n-2,n-3
    d2 = diags(SECOND,range(3),shape=(m,n),format='csr',dtype=float)
    d3 = diags(THIRD,range(4),shape=(j,n),format='csr',dtype=float)
    A = hstack((d2,np.ones((m,1))),format='csr')
    B = hstack((d3,csr_matrix((j,1))),format='csr')
    return vstack((A,-A,B,-B),format='csr')


def difference_rights(observed,cap2,cap3):
    two,three = lin_diff(observed,SECOND),lin_diff(observed,THIRD)
    return [cap2+x for x in two]+[cap2-x for x in two]+[cap3+x for x in three]+[cap3-x for x in three]


def box_min(c,qcap):
    return -NE*sum(map(abs,c[:-1]))-qcap*abs(c[-1])


def certified_row(A,b,c,qcap,slopes):
    residual = list(c)
    objective = Fraction(0)
    for i in np.flatnonzero(slopes):
        q = rat(slopes[i])
        assert q<=0
        objective += q*b[i]
        p,r = A.indptr[i:i+2]
        for j,w in zip(A.indices[p:r],A.data[p:r],strict=True):
            residual[j] -= q*int(w)
    return objective+box_min(residual,qcap)


def select_signed_row(A,b,c,qcap):
    scale = max(map(abs,c))
    if scale==0:
        return np.zeros(A.shape[0]),-1
    terms = np.array([float(w/scale) for w in c])
    last = ceil_float(qcap)
    fit = linprog(terms,A_ub=A,b_ub=list(map(ceil_float,b)),
                  bounds=[(-float(NE),float(NE))]*(len(c)-1)+[(-last,last)],
                  method='highs-ds',options={'time_limit':ROW_SECONDS})
    raw = getattr(getattr(fit,'ineqlin',None),'marginals',None)
    slopes = np.zeros(A.shape[0])
    if fit.status==0 and raw is not None and np.all(np.isfinite(raw)):
        slopes = np.minimum(raw,0.)*float(scale)
    return slopes,int(fit.status)


def controls():
    A = operator(4)
    b = difference_rights([Fraction(0)]*4,Fraction(1,16),Fraction(3,32))
    qcap = Fraction(1,8)
    records = {}
    for title,weights,known in (('second_with_shared_quadratic',(1,-2,1,0,0),Fraction(-3,16)),
                                ('third_cancels_quadratic',(*THIRD,0),Fraction(-3,32))):
        c = list(map(Fraction,weights))
        q,status = select_signed_row(A,b,c,qcap)
        v = certified_row(A,b,c,qcap,q)
        assert status==0 and v==known
        records[title] = float(v)
    return records


def old_residual(A,b,lo,hi,indices,slopes):
    v = [Fraction(0)]*(A.shape[1]-2)+list(WEIGHTS)
    q0 = Fraction(0)
    assert len(indices)==len(slopes) and np.all(np.diff(indices)>0)
    assert np.all((indices>=0)&(indices<A.shape[0])) and np.all(slopes<0)
    for i,s in zip(indices,slopes,strict=True):
        t = rat(s)
        q0 += t*rat(b[i])
        p,q = A.indptr[i:i+2]
        for j,w in zip(A.indices[p:q],A.data[p:q],strict=True):
            v[j] -= t*rat(w)
    bound = q0+sum(w*rat(l if w>0 else u) for w,l,u in zip(v,lo,hi,strict=True) if w)
    return v,bound


class FastRows:
    def __init__(self,shared):
        self.shared = shared
        self.W = operator(N)
        self.alpha = 2*(shared.model.x[1]-shared.model.x[0])**2
        assert self.alpha==Fraction(8,N*N)
        raw = shared.model
        self.h0 = [v+w for v,w in zip(raw.analytic,raw.stress[:N*N],strict=True)]
        self.cap_x = rat(raw.fixed.caps[0])*rat(PITCH_NM)**2
        self.cap_y = rat(raw.fixed.caps[1])*rat(PITCH_NM)**2
        self.cap2 = self.cap_x+PHYSICAL_PAD
        self.cap3 = 3*self.cap_x/2+PHYSICAL_PAD
        self.rhs = [difference_rights(self.h0[i*N:(i+1)*N],self.cap2,self.cap3) for i in range(N)]
        self.center_third = [lin_diff(self.h0[i*N:(i+1)*N],THIRD) for i in range(N)]
        a2 = max(abs(v) for i in range(N) for v in lin_diff(raw.analytic[i*N:(i+1)*N],SECOND))
        a3 = max(abs(v) for i in range(N) for v in lin_diff(raw.analytic[i*N:(i+1)*N],THIRD))
        assert a2<self.cap2 and a3<self.cap3
        self.seed_max = list(map(float,(a2,a3)))

    def rows_of_residual(self,residual):
        native = [Fraction(0)]*(N*N)
        for i,v in zip(self.shared.image_indices,residual[:self.shared.count],strict=True):
            native[i] = v
        stop = self.shared.count+3*N
        quad = residual[self.shared.count+2:stop:3]
        root = self.shared.caps[self.shared.count+2:stop:3]
        return [native[i*N:(i+1)*N]+[q/self.alpha] for i,q in enumerate(quad)], [rat(x)*self.alpha for x in root]


def disjoint_bound(c,qcap,beta,center,signed):
    target = [-v for v in c[:-1]]
    scalar = Fraction(0)
    for i in np.flatnonzero(signed):
        q = rat(signed[i])
        scalar += center[i]*q+beta*abs(q)
        for j,w in enumerate(THIRD):
            target[i+j] -= w*q
    return -scalar-NE*sum(map(abs,target))-qcap*abs(c[-1])


def solve_rows(rows,residual):
    costs,caps = rows.rows_of_residual(residual)
    _,_,_,disjoint = native_support(np.array([[float(-v) for v in c[:-1]] for c in costs]),
                                     np.asarray(rows.center_third,dtype=float),float(rows.cap3),float(NE))
    slopes,statuses = [],[]
    base,baseline,joint,best = [Fraction(0) for _ in range(4)]
    row_bounds = []
    for i,(c,h) in enumerate(zip(costs,caps,strict=True)):
        u,status = select_signed_row(rows.W,rows.rhs[i],c,h)
        slopes.append(u)
        statuses.append(status)
        L = box_min(c,h)
        M = disjoint_bound(c,h,rows.cap3,rows.center_third[i],disjoint[i])
        K = certified_row(rows.W,rows.rhs[i],c,h,u)
        J = max(L,M,K)
        base += L
        baseline += max(L,M)
        joint += max(L,K)
        best += J
        row_bounds.append((float(L),float(M),float(K),float(J)))
    return (base,baseline,joint,best), {'four_point_signed_raw_weights':disjoint,'row_multipliers':np.asarray(slopes),
                                        'solver_row_statuses':np.asarray(statuses),'row_supports_nm':np.asarray(row_bounds)}


def audit_stencil(known,step,length,start_axis,beta):
    certified,checked = 0,0
    most = Fraction(0)
    extremum,where = Fraction(0),None
    signed = SECOND if length==3 else THIRD
    for j in known:
        if start_axis==0 and j%N+length>N:
            continue
        pixels = [j+k*step for k in range(length)]
        if not all(k in known for k in pixels):
            continue
        checked += 1
        value = sum(w*known[k] for w,k in zip(signed,pixels,strict=True))
        overflow = abs(value)-beta
        if overflow>0:
            certified += 1
            if overflow>most:
                most,extremum,where = overflow,value,divmod(j,N)
    return {'known_stencils':checked,'violations':certified,'maximum_excess_exact_nm':encode_step(most),
            'at_first_pixel_yx':where,'signed_value_at_peak_exact_nm':encode_step(extremum),
            'maximum_excess_nm':float(most)}


def witness_audit(rows,first,second,repair):
    shared = rows.shared
    with np.load(first,allow_pickle=False) as p,np.load(second,allow_pickle=False) as q:
        np.testing.assert_array_equal(p['original_pixel_indices'],shared.image_indices)
        np.testing.assert_array_equal(q['mutable_column_indices'],shared.columns)
        raw0 = np.clip(p['numerical_linked_solution'][:shared.raw_width],-shared.caps,shared.caps)
        z = corrected_coordinates(shared,raw0,q['normalized_repair'],decode(repair['maximum_safe_radius_exact_nm']))
    native = exact_native_changes(shared,z)
    known = {int(k):v+shared.model.analytic[k] for k,v in zip(shared.image_indices,native,strict=True)}
    return {'fast_second':audit_stencil(known,1,3,0,rows.cap2),'fast_third':audit_stencil(known,1,4,0,rows.cap3),
            'slow_second':audit_stencil(known,N,3,1,rows.cap_y+PHYSICAL_PAD)}


def run(parent,r80,output,base):
    root = parent.parent
    r79 = checked_result(root/'round-79',R79_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    r76 = checked_result(root/'round-76',R76_SHA)
    r75 = checked_result(root/'round-75',R75_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62',R62_SHA)),r75['methods']))
    rows = FastRows(shared)
    center,_,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    np.testing.assert_array_equal(center,shared.center)
    reports = {}
    fields = {'third_difference_width_exact_nm':encode_step(rows.cap3),'second_difference_width_exact_nm':encode_step(rows.cap2),
              'quadratic_finite_difference_scale_exact':encode_step(rows.alpha),'analytic_seed_max_fast_differences_nm':rows.seed_max,
              'original_grid_pixels':N*N,'fast_rows':N}
    atomic_json(output/'checkpoint.json',{**base,**fields,'cases':reports,'stage':'original_raster'})
    for layout,modes in r80['cases'].items():
        reports[layout] = {}
        for mode,case in modes.items():
            depth,groups,_,R,h = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
            source = r79['cases'][layout][mode]
            assert source['fixed_groups']==list(groups)==case['fixed_rank_groups']
            A,b,lo,hi = fixed_rank_problem(shared,R,h,depth,groups)
            assert model_digest(A,b,np.c_[lo,hi])==source['system_sha256']
            old_file = root/'round-79'/source['certificate']
            witnessed = parent/case['certificate']
            assert digest(old_file)==source['certificate_sha256']==case['r79_certificate_sha256']
            assert digest(witnessed)==case['certificate_sha256'] and case['candidate']['exact_finite_model_witness']
            with np.load(old_file,allow_pickle=False) as p:
                np.testing.assert_array_equal(p['original_pixel_indices'],shared.image_indices)
                residual,L = old_residual(A,b,lo,hi,p['dual_row_index'],p['dual_multiplier'])
            assert L==decode(source['rational_group_lower_nm'])
            (initial,disjoint,all_rows,combined),pack = solve_rows(rows,residual)
            q = L+combined-initial
            known = sum(w*max(rat(shared.truth[j]) for j in g) for w,g in zip(WEIGHTS,groups,strict=True))
            assert L<=q<=known
            checks = witness_audit(rows,old_file,witnessed,case)
            blob = output/f'{layout}-{mode}-fast-row-duals.npz'
            np.savez_compressed(blob,**pack)
            reports[layout][mode] = {'fixed_groups':list(groups),'r79_R80_source_sha256':[digest(old_file),digest(witnessed)],
                   'r79_lower_nm':below(L),'four_point_disjoint_lower_nm':below(L+disjoint-initial),
                   'joint_fast_row_lower_nm':below(L+all_rows-initial),'combined_fixed_group_lower_nm':below(q),
                   'combined_fixed_group_lower_exact_nm':encode_step(q),
                   'stronger_than_R79_nm':float(q-L),'strictly_positive_fixed_groups':q>0,
                   'R80_finite_P95_nm':case['candidate']['original_P95_nm'],'R80_known_stencil_audits':checks,
                   'row_solver_outcomes':{str(x):int(np.count_nonzero(pack['solver_row_statuses']==x))
                                          for x in np.unique(pack['solver_row_statuses'])},
                   'certificate':blob.name,'certificate_sha256':digest(blob),
                   'inherited_whole_model_bracket_nm':case['inherited_physical_minimum_bracket_nm']}
            atomic_json(output/'checkpoint.json',{**base,**fields,'cases':reports,'stage':'case_completed'})
            result = reports[layout][mode]
            print(json.dumps({'layout':layout,'calibration':mode,'bound_nm':result['combined_fixed_group_lower_nm'],
                              'certified_positive':result['strictly_positive_fixed_groups'],
                              'known_fast_second_violations':checks['fast_second']['violations']}),flush=True)
    return {**fields,'cases':reports}


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    r80 = checked_result(args.parent,R80_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    review = args.parent/'verification.json'
    assert receipt['results_sha256']==R80_SHA and receipt['verification_sha256']==digest(review)
    assert json.loads(review.read_text())['exact_finite_negative_witnesses']==4
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R80_SHA,'parent_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'raw_data_sha256':r80['raw_data_sha256'],'original_readouts':r80['original_readouts'],
            'first_fold_outer_nm':r80['first_fold_outer_nm'],'new_real_acquisitions':0,
            'per_row_lp_seconds':ROW_SECONDS,'fixed_budget_seconds':INNER_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'cases':{},'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        result = run(args.parent,r80,args.output,base)
        state = 'completed'
    except TimeoutError:
        result = {k:v for k,v in json.loads((args.output/'checkpoint.json').read_text()).items()
                  if k not in base and k!='stage'}
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**result,'certification_status':state,
                'checkpoint_sha256':digest(args.output/'checkpoint.json'),'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
