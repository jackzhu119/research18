"""Bound the fixed AFM P95 using two-rank subproblems with one pixel-error box."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_drift_full_model_bound import (NE, FixedReadings, ReadoutOuter, R62_SHA,
                                       R75_SHA, ceil_float, model_digest, rat)
from p95_exact_segment_repair import time_limit
from p95_global_curvature import DualReplay, INNER_SECONDS
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_drift_full_model_bound import RESULT_SHA as R76_SHA
from verify_exact_segment import encode_step


LO, HI = Fraction(7,20), Fraction(13,20)
PAIR_SECONDS = 1.


def pair_lower(d1,d2):
    lo,hi = sorted((rat(d1),rat(d2)))
    return nextafter(float(LO*lo+HI*hi),-inf)


def lower_vertices(underlying,radius):
    """Box corners active in the blend interval, projected onto two depths."""
    first,second = underlying
    delta = first-second
    direction = float(LO)*first+float(HI)*second
    signs = -np.sign(np.where(direction!=0,direction,delta))
    start = radius*(underlying@signs)
    turning = np.full(len(delta),inf)
    np.divide(-second,delta,out=turning,where=delta!=0)
    indices = np.flatnonzero((turning>float(LO)) & (turning<float(HI)))
    indices = indices[np.argsort(turning[indices],kind='stable')]
    changes = -2*radius*underlying[:,indices]*np.sign(delta[indices])
    return start[:,None]+np.c_[np.zeros(2),np.cumsum(changes,axis=1)]


def solve_pair(A,b,limits,c,centers,vertices):
    mixture = np.array([[float(LO),float(HI)],[float(HI),float(LO)]])
    nmix = vertices.shape[1]
    lifted = hstack((A,csr_matrix((A.shape[0],nmix+1))),format='csr')
    epigraph = csr_matrix(np.c_[mixture@c,mixture@vertices,-np.ones(2)])
    matrix = vstack((lifted,epigraph),format='csr')
    equality = csr_matrix((np.ones(nmix),np.arange(A.shape[1],A.shape[1]+nmix),[0,nmix]),shape=(1,matrix.shape[1]))
    objective = np.r_[np.zeros(matrix.shape[1]-1),1.]
    bounds = np.vstack((np.c_[-limits,limits],np.tile((0.,1.),(nmix,1)),[[-inf,inf]]))
    return linprog(objective,A_ub=matrix,b_ub=np.r_[b,-mixture@centers],A_eq=equality,b_eq=[1.],
                   bounds=bounds,method='highs-ipm',options={'time_limit':PAIR_SECONDS})


def blend_from_dual(q):
    a,b = (-min(rat(v),Fraction(0)) for v in q)
    return (LO*a+HI*b)/(a+b) if a+b else Fraction(1,2)


def controls():
    base = csr_matrix([[0.]])
    box = np.array([1.])
    c = np.zeros((2,1))
    centers = np.array([.5,.5])
    catalog = {'opposite_error_sign':(np.array([[1.],[-1.]]),.5),
               'same_error_sign':(np.array([[1.],[1.]]),-.5)}
    results = {}
    for label,(w,want) in catalog.items():
        v = lower_vertices(w,1.)
        fit = solve_pair(base,box,box,c,centers,v)
        assert fit.status==0 and abs(fit.fun-want)<TOL
        for alpha in (LO,Fraction(1,2),HI):
            a = np.array([float(alpha),float(1-alpha)])
            assert abs((a@v).min()+np.abs(a@w).sum())<TOL
        results[label] = {'pair_minimum_nm':float(fit.fun),'separate_marginal_lower_nm':-.5,
                          'lower_hull_vertices':v.shape[1]}
    assert blend_from_dual([-1.,-1.])==Fraction(1,2)
    return results


class ApertureForms:
    def __init__(self,model,indices):
        self.model = model
        self.columns = {j:i for i,j in enumerate(indices)}
        self.coefficients,self.offsets,pixel_weights = [],[],[]
        projected = set()
        for i in indices:
            row = model.fixed.aperture[108+i]
            samples = dict(zip(map(int,row.indices),map(rat,row.data),strict=True))
            omitted = {p:w for p,w in samples.items() if p not in model.pixel_index}
            center,co = model.height(samples,project_pixel_errors=True)
            center += NE*sum(map(abs,omitted.values()))+rat(model.fixed.truth[108+i])
            self.coefficients.append(dict(co))
            self.offsets.append(center)
            pixel_weights.append(omitted)
            projected.update(omitted)
        self.pixels = sorted(projected)
        self.divisor = max(w.denominator for ws in pixel_weights for w in ws.values())
        pindex = {p:j for j,p in enumerate(self.pixels)}
        self.integers = np.zeros((len(indices),len(self.pixels)),dtype=object)
        self.weights = np.zeros((len(indices),len(self.pixels)))
        for i,omitted in enumerate(pixel_weights):
            for p,w in omitted.items():
                assert self.divisor % w.denominator==0
                j = pindex[p]
                self.integers[i,j] = w.numerator*(self.divisor//w.denominator)
                self.weights[i,j] = float(w)
        self.absolute_mass = np.abs(self.integers).sum(axis=1)
        self.matrix = np.zeros((len(indices),model.width))
        for i,coef in enumerate(self.coefficients):
            for j,v in coef.items():
                self.matrix[i,j] = float(v)

    def pair_data(self,i,j):
        pair = [self.columns[i],self.columns[j]]
        pair_weights = self.weights[pair]
        active = np.any(pair_weights!=0,axis=0)
        return pair,self.matrix[pair],np.array([float(self.offsets[k]) for k in pair]),lower_vertices(pair_weights[:,active],float(NE))

    def objective(self,pair,alpha):
        i,j = pair
        beta = 1-alpha
        a,b = self.coefficients[i],self.coefficients[j]
        va,vb = alpha.numerator,alpha.denominator-alpha.numerator
        co = np.zeros(self.model.width)
        conversion_error = Fraction(0)
        used = a.keys() | b.keys()
        zeros = Fraction(0)
        for k in used:
            exact = alpha*a.get(k,zeros)+beta*b.get(k,zeros)
            co[k] = float(exact)
            conversion_error += abs(rat(co[k])-exact)*rat(self.model.bounds[k])
        norm = int(np.abs(va*self.integers[i]+vb*self.integers[j]).sum())
        combined = NE*Fraction(norm,alpha.denominator*self.divisor)
        separate = NE*Fraction(int(va*self.absolute_mass[i]+vb*self.absolute_mass[j]),alpha.denominator*self.divisor)
        assert 0<=combined<=separate
        offset = alpha*self.offsets[i]+beta*self.offsets[j]-combined
        return co,-ceil_float(-offset+conversion_error),combined,separate


def solve_case(layout,calibration,old_model,prior,forms,pair_specs,check,output):
    A,rhs = old_model
    replay = DualReplay(A,rhs,forms.model.bounds)
    inherited = {r['index']:r['individual_lower_nm'] for r in prior['rows']}
    records,arrays = [],{}
    best,weakest,weakest_key = inf,None,None
    for i,j,data in pair_specs:
        pair,c,center,vertices = data
        fit = solve_pair(A,rhs,forms.model.bounds,c,center,vertices)
        q = getattr(getattr(fit,'ineqlin',None),'marginals',None)
        base = pair_lower(inherited[i],inherited[j])
        name = f'pair_{i}_{j}'
        row = {'pair':[i,j],'solver_status':int(fit.status),'solver_message':fit.message,
               'omitted_box_lower_vertices':vertices.shape[1],'marginal_baseline_nm':base,
               'pair_lower_nm':base}
        if q is not None and np.all(np.isfinite(q)):
            alpha = blend_from_dual(q[-2:])
            co,d,combined,separate = forms.objective(pair,alpha)
            low,terms = replay.lower(co,q[:-2])
            certified = nextafter(d+low,-inf)
            ordinary_truth = pair_lower(forms.model.fixed.truth[108+i],forms.model.fixed.truth[108+j])
            assert certified<=ordinary_truth+TOL
            row.update({'blend_on_first':encode_step(alpha),'dual_key':name,
                        'paired_dual_lower_nm':certified,'pair_lower_nm':max(base,certified),
                        'omitted_shared_radius_nm':float(combined),'omitted_separate_radius_nm':float(separate),
                        'omitted_box_cancellation_nm':float(separate-combined),**terms})
            idx = np.flatnonzero(q[:-2])
            arrays[name+'_dual_index'] = idx
            arrays[name+'_dual_multiplier'] = q[idx]
        if fit.x is not None:
            z = fit.x[:A.shape[1]]
            mu = fit.x[A.shape[1]:-1]
            levels = center+c@z+vertices@mu
            t = pair_lower(*levels)
            violation = max(float(np.max(A@z-rhs)),float(np.max(abs(z)-forms.model.bounds)),
                            float(-mu.min()),abs(float(mu.sum())-1))
            row.update({'relaxed_primal_pair_nm':t,'relaxed_primal_max_violation':violation})
            if t<best and violation<=1e-7:
                best,weakest,weakest_key = t,(z.copy(),mu.copy(),levels),name
        records.append(row)
    checks = [r for r in records if 'paired_dual_lower_nm' in r]
    if weakest is not None:
        arrays[weakest_key+'_primal_retained'], arrays[weakest_key+'_primal_hull_weights'], arrays[weakest_key+'_primal_pair_depths'] = weakest
    p = output/f'{layout}-{calibration}-pair-duals.npz'
    np.savez_compressed(p,retained_native_pixels=np.asarray(forms.model.pixels),**arrays)
    bound = min(r['pair_lower_nm'] for r in records)
    old_rank = prior['certified_p95_lower_nm']
    exact_floor = max(bound,old_rank)
    assert exact_floor<=prior['known_attainable_upper_nm']+TOL
    case = {'pairs':records,'duals_replayed':len(checks),'solver_optimal_count':sum(v['solver_status']==0 for v in records),
            'marginal_lower_nm':prior['p95_seven_apertures_lower_nm'],'paired_seven_lower_nm':bound,
            'prior_ranking_lower_nm':old_rank,'certified_p95_lower_nm':exact_floor,
            'known_attainable_upper_nm':prior['known_attainable_upper_nm'],'strict_positive':exact_floor>0,
            'weakest_pair':min(records,key=lambda r:r['pair_lower_nm'])['pair'],
            'numeric_reduced_primal_pair_key':weakest_key,
            'numeric_reduced_primal_pair_nm':None if weakest is None else best,
            'analytic_relaxed_max_violation':check,'npz':p.name,'npz_sha256':digest(p)}
    print(json.dumps({'layout':layout,'calibration':calibration,
                      **{k:v for k,v in case.items() if k not in ('pairs',)}}),flush=True)
    return case


def run(parent,old,output,base):
    root = parent.parent
    older = checked_result(root/'round-75',R75_SHA)
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    model = ReadoutOuter(fixed,older['methods'])
    matrix,rhs,_ = model.encode(model.original_constraints())
    assert model_digest(matrix,rhs,model.bounds)==old['common_system_sha256']
    indices = old['selected_second_fold_indices']
    assert indices==[92,91,65,64,38,37,11]
    forms = ApertureForms(model,indices)
    pair_specs = [(i,j,forms.pair_data(i,j)) for i,j in combinations(indices,2)]
    assert len(pair_specs)==21
    data_hashes = {'common_system_sha256':old['common_system_sha256'],
                   'number_of_distinct_omitted_pixels_in_pair_endpoints':len(forms.pixels),
                   'active_original_raster_pixels':len(model.pixels),'fixed_apertures':indices}
    cases = {}
    atomic_json(output/'checkpoint.json',{**base,**data_hashes,'cases':cases,'stage':'pair_operators'})
    for layout,methods in old['methods'].items():
        cases[layout] = {}
        for calibration,prior in methods.items():
            B,d,_ = model.encode(model.added_constraints(older['methods'][layout]['native_sites_yx'],calibration=='relative'))
            A = vstack((matrix,B),format='csr')
            b = np.r_[rhs,d]
            assert model_digest(A,b,model.bounds)==prior['system_sha256']
            check = float(np.max(A@model.gauge_test-b))
            assert check<TOL
            cases[layout][calibration] = solve_case(layout,calibration,(A,b),prior,forms,pair_specs,check,output)
            atomic_json(output/'checkpoint.json',{**base,**data_hashes,'cases':cases,'stage':'case_completed'})
    return {**data_hashes,'cases':cases,'first_fold_outer_nm':old['first_fold_outer_nm']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    old = checked_result(args.parent,R76_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R76_SHA and receipt['verification_sha256']==digest(args.parent/'verification.json')
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R76_SHA,'parent_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
            'original_readouts':old['original_readouts'],'new_real_acquisitions':0,
            'fixed_budget_seconds':INNER_SECONDS,'pair_budget_seconds':PAIR_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(0.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        result = run(args.parent,old,args.output,base)
        result['certification_status'] = 'completed'
    except TimeoutError:
        kept = json.loads((args.output/'checkpoint.json').read_text())
        result = {'certification_status':'budget_exhausted',
                  'cases':kept.get('cases',{}),'first_fold_outer_nm':old['first_fold_outer_nm']}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**result,'checkpoint_sha256':digest(args.output/'checkpoint.json'),
                'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
