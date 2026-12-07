"""Intersect the R73 full-fold ranking model with the archived R76–R77 bounds."""

import argparse
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import RANK_PADDING, SOLVER_MARGIN, pair_constraints
from p95_cross_reference_design import SAFE_PAD
from p95_drift_full_model_bound import ceil_float, model_digest, rat
from p95_exact_segment_repair import time_limit
from p95_global_curvature import INNER_SECONDS
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_lines import TOL
from verify_cross_reference import RESULT_SHA as R73_SHA, build_readouts
from verify_drift_full_model_bound import RESULT_SHA as R76_SHA
from verify_exact_segment import decode, encode_step
from verify_relative_drift import RESULT_SHA as R75_SHA
from verify_shared_pixel_rank_pairs import RESULT_SHA as R77_SHA


RANK_SECONDS = 11.
LP_SECONDS = 1.
INTERIOR_SECONDS = 1.
Q = Fraction(19,20)


def below(v):
    return nextafter(float(v),-inf)


def rank_spec(count):
    index, fraction = divmod((count-1)*Q,1)
    assert 0<fraction<1
    return (index,index+1),(1-fraction,fraction)


def quantile(values):
    locations,weights = rank_spec(len(values))
    proper = sorted(values)
    return sum(w*proper[j] for j,w in zip(locations,weights,strict=True))


def quantiles_of_bounds(center,limits,locations,outward):
    levels = sorted(rat(a)+rat(b) for a,b in zip(center,limits,strict=True))
    return np.array([outward(levels[j]) for j in locations])


def rational_rows(matrix,rhs):
    packed = []
    for i,v in enumerate(rhs):
        a,b = matrix.indptr[i:i+2]
        packed.append(([(int(k),rat(w)) for k,w in zip(matrix.indices[a:b],matrix.data[a:b],strict=True)],rat(v)))
    return packed


def slacks(rows,x):
    return [rhs-sum(a*x[j] for j,a in terms) for terms,rhs in rows]


def segment_solution(anchor,candidate,at_anchor,at_candidate):
    assert min(at_anchor)>=0
    t = min((a/(a-c) for a,c in zip(at_anchor,at_candidate,strict=True) if c<0),default=Fraction(1))
    assert 0<=t<=1
    answer = tuple(a+t*(c-a) for a,c in zip(anchor,candidate,strict=True))
    return answer,t


class DepthModel:
    def __init__(self,center,matrix,rhs,lo,hi,new_rows=()):
        self.center,self.lo,self.hi = center,np.asarray(lo),np.asarray(hi)
        self.width = len(center)
        compact,new_rhs = [],[]
        ref_magnitude = np.maximum(abs(self.lo),abs(self.hi))
        for terms,limit in new_rows:
            values = [(j,float(a)) for j,a in terms]
            error = sum(abs(a-rat(v))*rat(ref_magnitude[j]) for (j,a),(_,v) in zip(terms,values,strict=True))
            compact.append(values)
            new_rhs.append(ceil_float(limit+error))
        ids = np.array([j for terms in compact for j,_ in terms],dtype=int)
        ptr = np.r_[0,np.cumsum([len(terms) for terms in compact],dtype=int)]
        more = csr_matrix((np.array([a for terms in compact for _,a in terms]),ids,ptr),shape=(len(compact),self.width))
        self.side = vstack((matrix,more),format='csr')
        self.right = np.r_[rhs,new_rhs]
        signs = eye(self.width,format='csr')
        self.exact_rows = rational_rows(vstack((matrix,signs,-signs),format='csr'),np.r_[rhs,self.hi,-self.lo])+list(new_rows)
        self.model_hash = model_digest(self.side,self.right,np.c_[self.lo,self.hi])

    def rank_problem(self):
        n = self.width
        locations,weights = rank_spec(n)
        lq = quantiles_of_bounds(self.center,self.lo,locations,below)
        uq = quantiles_of_bounds(self.center,self.hi,locations,ceil_float)
        lo = np.r_[self.lo,lq,np.zeros(2*n)]
        hi = np.r_[self.hi,uq,np.ones(2*n)]
        cost = np.zeros(3*n+2)
        cost[n:n+2] = list(map(float,weights))
        integrality = np.r_[np.zeros(n+2,dtype=int),np.ones(2*n,dtype=int)]
        identity = eye(n,format='csr')
        restrictions = [hstack((self.side,csr_matrix((self.side.shape[0],2+2*n))),format='csr')]
        rights = [self.right]
        for k,index in enumerate(locations):
            spans = [max(0,ceil_float(rat(a)+rat(b)-rat(lq[k]))) for a,b in zip(self.center,self.hi,strict=True)]
            indicator = csr_matrix((-np.asarray(spans),(np.arange(n),k*n+np.arange(n))),shape=(n,2*n))
            q_columns = csr_matrix((-np.ones(n),(np.arange(n),np.full(n,k))),shape=(n,2))
            restrictions.append(hstack((identity,q_columns,indicator),format='csr'))
            rights.append(-self.center)
            count = csr_matrix((np.ones(n), (np.zeros(n,dtype=int),n+2+k*n+np.arange(n))),shape=(1,3*n+2))
            restrictions.append(count)
            rights.append(np.array([n-index-1.]))
        order = csr_matrix(([1.,-1.],([0,0],[n,n+1])),shape=(1,3*n+2))
        nesting = hstack((csr_matrix((n,n+2)),-identity,identity),format='csr')
        restrictions.extend((order,nesting))
        rights.extend((np.zeros(1),np.zeros(n)))
        return vstack(restrictions,format='csr'),np.concatenate(rights),lo,hi,cost,integrality,weights

    def interior(self):
        identity = eye(self.width,format='csr')
        a = vstack((self.side,identity,-identity),format='csr')
        b = np.r_[self.right,self.hi,-self.lo]
        matrix = hstack((a,np.ones((a.shape[0],1))),format='csr')
        result = linprog(np.r_[np.zeros(self.width),-1.],A_ub=matrix,b_ub=b,
                         bounds=[(None,None)]*self.width+[(0,None)],method='highs',
                         options={'time_limit':INTERIOR_SECONDS})
        if result.x is not None:
            anchor = tuple(map(rat,result.x[:-1]))
            support = slacks(self.exact_rows,anchor)
            if min(support)>=0:
                return anchor,support
        return None

    def exact_candidate(self,seed,candidate):
        at_seed = slacks(self.exact_rows,seed)
        assert min(at_seed)>=0
        at_candidate = slacks(self.exact_rows,candidate)
        if min(at_candidate)>=0:
            point,step = candidate,Fraction(1)
        else:
            interior = self.interior()
            if interior is not None and min(interior[1])>min(at_seed):
                seed,at_seed = interior
            point,step = segment_solution(seed,candidate,at_seed,at_candidate)
        at_point = slacks(self.exact_rows,point)
        assert min(at_point)>=0
        depth = tuple(rat(c)+v for c,v in zip(self.center,point,strict=True))
        return point,step,quantile(depth),min(at_point)


def verified_lp_bound(A,b,lower,upper,weights,n,multipliers):
    cost = [Fraction(0)]*len(lower)
    cost[n:n+2] = weights
    total = Fraction(0)
    for i in np.flatnonzero(multipliers):
        q = rat(multipliers[i])
        assert q<=0
        total += rat(b[i])*q
        lo,hi = A.indptr[i:i+2]
        for k,w in zip(A.indices[lo:hi],A.data[lo:hi],strict=True):
            cost[k] -= q*rat(w)
    return total+sum(v*rat(a if v>=0 else b) for v,a,b in zip(cost,lower,upper,strict=True))


def controls():
    seed = (Fraction(0),Fraction(0),Fraction(0))
    center = np.array([0.,0.,-2.])
    storage = {}
    for tag,rows,want in (('base',(),-1.),('nonredundant',((((0,-1),(1,-1)),0),),0.),
                          ('implied',((((0,-1),(1,-1)),2),),-1.)):
        domain = DepthModel(center,csr_matrix((0,3)),np.array([]),[-1.,-1.,0.],[1.,1.,0.],rows)
        A,b,lb,ub,c,binary,weights = domain.rank_problem()
        answer = milp(c,integrality=binary,bounds=Bounds(lb,ub),constraints=LinearConstraint(A,-inf,b),
                      options={'time_limit':RANK_SECONDS})
        assert answer.status==0 and abs(answer.fun-want)<TOL
        point,_,exact,feasible = domain.exact_candidate(seed,tuple(map(rat,answer.x[:3])))
        assert exact==rat(want) and feasible>=0 and len(point)==3
        storage[tag] = float(exact)
    repaired,step = segment_solution((Fraction(0),),(Fraction(2),),[Fraction(1)],[Fraction(-1)])
    assert step==Fraction(1,2) and repaired==(Fraction(1),)
    return {**storage,'exact_control_boundary_step':encode_step(step)}


def read_model_inputs(root,r73):
    r61,fixed,influence,identity,observed,ref_cap,directions = build_readouts(root/'round-65')
    assert r73['prior_linear_readout_identity']==identity
    radii = np.r_[np.full(N*N,EPS[0]),ref_cap]
    A,lo,hi = pair_constraints(influence*radii)
    path = root/'round-73'/r73['conditional_support_file']
    assert digest(path)==r73['conditional_support_sha256']
    supports = {}
    with np.load(path,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ordered_direction_weights'],np.vstack([np.eye(108),directions]))
        for name in r73['methods']:
            h = archive[f'{name}_supports_nm'][:,:,1]
            signed = vstack((csr_matrix(A),csr_matrix(-A),csr_matrix(directions),csr_matrix(-directions)),format='csr')
            rhs = np.r_[hi,-lo,h[108:,1]+RANK_PADDING,h[108:,0]+RANK_PADDING]
            supports[name] = (signed,rhs,-h[:108,0]-SAFE_PAD,h[:108,1]+SAFE_PAD)
    return fixed.center[108:],fixed.truth[108:],supports


def pair_cuts(archive,center):
    rows = []
    for record in archive['pairs']:
        i,j = record['pair']
        a = decode(record['blend_on_first'])
        b = 1-a
        assert Fraction(7,20)<=a<=Fraction(13,20)
        rows.append((((i,-a),(j,-b)),a*rat(center[i])+b*rat(center[j])-rat(record['paired_dual_lower_nm'])))
    return rows


def solve(domain,seed,inherited,attained,output):
    A,b,lo,hi,c,binary,weights = domain.rank_problem()
    n = domain.width
    t = time.monotonic()
    mip = milp(c,integrality=binary,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,-inf,b),
               options={'time_limit':RANK_SECONDS,'mip_rel_gap':1e-8})
    rank_time = time.monotonic()-t
    lp = linprog(c,A_ub=A,b_ub=b,bounds=np.c_[lo,hi],method='highs',options={'time_limit':LP_SECONDS})
    raw = getattr(getattr(lp,'ineqlin',None),'marginals',None)
    dual = np.minimum(raw,0.) if raw is not None and np.all(np.isfinite(raw)) else None
    arrays = {}
    acceptable = None
    if dual is not None:
        acceptable = verified_lp_bound(A,b,lo,hi,weights,n,dual)
        idx = np.flatnonzero(dual)
        arrays.update(lp_dual_index=idx,lp_dual_multiplier=dual[idx])
    numerical_bound = getattr(mip,'mip_dual_bound',None)
    if numerical_bound is not None and not np.isfinite(numerical_bound):
        numerical_bound = None
    p = None
    witness = None
    if mip.x is not None:
        arrays['numerical_rank_solution'] = mip.x
        p,step,score,margin = domain.exact_candidate(seed,tuple(map(rat,mip.x[:n])))
        witness = {'delta_depths_exact_nm':[encode_step(v) for v in p],'p95_exact_nm':encode_step(score),
                   'p95_nm':float(score),'repair_step':encode_step(step),'minimum_exact_row_slack':encode_step(margin),
                   'strictly_negative_in_depth_relaxation':score<0,'physical_surface_witness':False}
    safe = inherited if acceptable is None else max(inherited,below(acceptable))
    assert safe<=attained+TOL
    if witness is not None:
        # The inherited safety bound should hold for physical points, not every relaxed vector.
        assert acceptable is None or acceptable<=decode(witness['p95_exact_nm'])
    np.savez_compressed(output,**arrays)
    result = {'system_sha256':domain.model_hash,'rank_system_sha256':model_digest(A,b,np.c_[lo,hi]),
              'solver_status':int(mip.status),'solver_message':mip.message,'rank_seconds':rank_time,
              'numeric_mip_objective_nm':None if mip.fun is None else float(mip.fun),
              'numeric_mip_lower_nm':None if numerical_bound is None else float(numerical_bound),
              'numeric_mip_lower_with_original_margin_nm':None if numerical_bound is None else float(numerical_bound-SOLVER_MARGIN),
              'continuous_lp_status':int(lp.status),'exact_lp_lower_nm':None if acceptable is None else encode_step(acceptable),
              'replayed_full_model_lower_nm':safe,'known_physical_attained_upper_nm':attained,'strict_positive_certified':safe>0,
              'certified_only_in_depth_relaxation':witness,'certificate':output.name,'certificate_sha256':digest(output)}
    return result,p


def run(parent,previous,output,base):
    root = parent.parent
    r73 = checked_result(root/'round-73',R73_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r75 = checked_result(root/'round-75',R75_SHA)
    center,true,supports = read_model_inputs(root,r73)
    seed = tuple(rat(d)-rat(c) for d,c in zip(true,center,strict=True))
    path = root/'round-75'/r75['postrepair_witness_file']
    assert digest(path)==r75['postrepair_witness_sha256']
    cases = {}
    atomic_json(output/'checkpoint.json',{**base,'stage':'rank_inputs','cases':cases})
    with np.load(path,allow_pickle=False) as curves:
        for layout,conditions in previous['cases'].items():
            matrix,rhs,l0,hi = supports[layout]
            assert r73['methods'][layout]['retained_rank_indices']==list(range(108))
            cases[layout] = {}
            for calibration,paired in conditions.items():
                prior = r76['methods'][layout][calibration]
                l = l0.copy()
                for aperture in prior['rows']:
                    i = aperture['index']
                    l[i] = max(l[i],below(rat(aperture['individual_lower_nm'])-rat(center[i])))
                cuts = pair_cuts(paired,center)
                assert len(cuts)==21
                weak = paired['known_attainable_upper_nm']
                inherited = paired['certified_p95_lower_nm']
                d = curves[f'{layout}_any_allowed_new_error_{calibration}_depths_nm'].reshape(2,108)[1]
                assert abs(float(quantile(list(map(rat,d))))-weak)<TOL
                physical_depth = tuple(rat(v)-rat(c) for v,c in zip(d,center,strict=True))
                cases[layout][calibration] = {}
                x0 = None
                for label,selection in (('marginals',()),('paired',cuts)):
                    domain = DepthModel(center,matrix,rhs,l,hi,selection)
                    assert min(slacks(domain.exact_rows,physical_depth))>=0
                    file = output/f'{layout}-{calibration}-{label}-rank.npz'
                    status,witness = solve(domain,seed,inherited,weak,file)
                    cases[layout][calibration][label] = status
                    if label=='marginals':
                        x0 = witness
                    elif x0 is not None:
                        excluded = slacks(cuts,x0)
                        status['marginal_witness_pair_constraints_violated'] = sum(v<0 for v in excluded)
                        status['maximum_marginal_witness_pair_violation_nm'] = float(max(Fraction(0),-min(excluded)))
                    print(json.dumps({'layout':layout,'calibration':calibration,'condition':label,
                          'numeric_solver_status':status['solver_status'],'numeric_objective_nm':status['numeric_mip_objective_nm'],
                          'physical_lower_nm':status['replayed_full_model_lower_nm'],
                          'exact_relaxed_p95_nm':None if witness is None else status['certified_only_in_depth_relaxation']['p95_nm']}),flush=True)
                    atomic_json(output/'checkpoint.json',{**base,'stage':'model_completed','cases':cases})
    return cases


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    previous = checked_result(args.parent,R77_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R77_SHA and receipt['verification_sha256']==digest(args.parent/'verification.json')
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_R77_result_sha256':R77_SHA,'parent_R77_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'raw_data_sha256':previous['raw_data_sha256'],'original_readouts':previous['original_readouts'],
            'first_fold_outer_nm':previous['first_fold_outer_nm'],'new_real_acquisitions':0,'full_second_fold_size':108,
            'fixed_budget_seconds':INNER_SECONDS,'mip_seconds_per_model':RANK_SECONDS,'lp_seconds_per_model':LP_SECONDS,
            'interior_seconds_per_model':INTERIOR_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked','cases':{}})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        cases = run(args.parent,previous,args.output,base)
        state = 'completed'
    except TimeoutError:
        cases = json.loads((args.output/'checkpoint.json').read_text())['cases']
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,'cases':cases,'certification_status':state,
                'checkpoint_sha256':digest(args.output/'checkpoint.json'),'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
