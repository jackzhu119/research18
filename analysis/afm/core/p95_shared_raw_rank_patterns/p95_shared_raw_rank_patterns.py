"""Lift four frozen adverse rank groups into a single raw-readout model."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from p95_drift_full_model_bound import FixedReadings, N, NE, R62_SHA, ReadoutOuter, ceil_float, model_digest, rat
from p95_exact_segment_repair import time_limit
from p95_global_curvature import INNER_SECONDS
from p95_pair_cut_full_rank import (DepthModel, R73_SHA, R75_SHA, R76_SHA, below, pair_cuts, quantile,
                                   rational_rows, read_model_inputs, segment_solution, slacks, verified_lp_bound)
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_exact_segment import decode, encode_step
from verify_pair_cut_full_rank import RESULT_SHA as R78_SHA


LP_SECONDS = 16.
CONNECTION_PAD = Fraction(1,10**6)
WEIGHTS = (Fraction(7,20),Fraction(13,20))
NATIVE_SIZE = N*N
N_DEPTHS = 108


def dyadics(values):
    ratios = [float(v).as_integer_ratio() for v in values]
    d = max(v for _,v in ratios)
    numerator = np.array([n*(d//v) for n,v in ratios],dtype=object)
    return numerator,d


def frozen_groups(center,witness):
    delta = tuple(map(decode,witness['delta_depths_exact_nm']))
    depth = tuple(rat(c)+v for c,v in zip(center,delta,strict=True))
    order = sorted(range(len(depth)),key=lambda j:(depth[j],j))
    q = quantile(depth)
    assert len(order)==N_DEPTHS and q==decode(witness['p95_exact_nm'])<0
    return (order[:102],order[:103]),q


def group_score(depth,groups):
    return sum(w*max(depth[j] for j in group) for w,group in zip(WEIGHTS,groups,strict=True))


def controls():
    directions = np.array([[1.,0.],[0.,1.],[-1.,-1.]])
    def lowest(group,shift):
        signs = directions[list(group)]
        result = linprog([0.,0.,1.],A_ub=np.c_[signs,-np.ones(len(signs))],b_ub=np.full(len(signs),-shift),
                         bounds=[(-1.,1.),(-1.,1.),(None,None)],method='highs')
        assert result.status==0
        return float(result.fun)
    pairs = [lowest(group,0.) for group in ((0,1),(0,2),(1,2))]
    both = lowest((0,1,2),0.)
    negative = lowest((0,1,2),-.25)
    assert pairs==[-1.,-.5,-.5] and both==0. and negative==-.25
    return {'pairwise_minima_nm':pairs,'common_three_minimum_nm':both,
            'known_negative_common_minimum_nm':negative}


class SharedRaster:
    def __init__(self,old):
        self.model = old
        readings = self.model.fixed
        W = readings.aperture[108:].tocsr()
        self.image_indices = np.union1d(W.indices,old.pixels)
        self.count = len(self.image_indices)
        self.raw_width = self.count + old.width-len(old.pixels)
        self.columns = np.r_[np.searchsorted(self.image_indices,old.pixels),np.arange(self.count,self.raw_width)]
        self.weights = csr_matrix((W.data,np.searchsorted(self.image_indices,W.indices),W.indptr),
                                  shape=(N_DEPTHS,self.count))
        self.center = readings.center[108:]
        self.truth = readings.truth[108:]
        self.caps = np.r_[np.full(self.count,float(NE)),old.bounds[len(old.pixels):]]
        self.base = np.r_[readings.error[self.image_indices],np.zeros(self.raw_width-self.count)]
        stresses = np.sign(readings.error[:NATIVE_SIZE]).astype(int)
        assert np.all(readings.error[:NATIVE_SIZE] == stresses*float(NE))
        x_num = [2*j-(N-1) for j in range(N)]
        assert old.x==[Fraction(v,N) for v in x_num]
        # Accumulate exact moment coefficients using a common denominator per aperture.
        self.polynomials,self.constants,self.exact_weights = [],[],[]
        for j in range(N_DEPTHS):
            a,b = W.indptr[j:j+2]
            numbers,denominator = dyadics(W.data[a:b])
            indices = W.indices[a:b].tolist()
            by_row = defaultdict(lambda:[0,0,0])
            offset = 0
            for k,pixel in zip(numbers,indices,strict=True):
                y,x = divmod(pixel,N)
                row = by_row[y]
                x0 = x_num[x]
                row[0] += k
                row[1] += k*x0
                row[2] += k*x0*x0
                offset += k*int(stresses[pixel])
            polynomial = [(3*y+k,-Fraction(value,denominator*N**k)) for y,values in sorted(by_row.items())
                          for k,value in enumerate(values) if value]
            self.polynomials.append(polynomial)
            self.constants.append(rat(self.truth[j])-rat(self.center[j])+NE*Fraction(offset,denominator))
            self.exact_weights.append((self.weights.indices[a:b],numbers,denominator))
        self.link,self.link_rights,self.max_link_pad = self.connection()
        self.common,self.common_rights,_ = old.encode(old.original_constraints())

    def connection(self):
        vals,inds,ptr = [],[],[0]
        right_a,right_b,padding = [],[],[]
        for row,q0 in zip(self.polynomials,self.constants,strict=True):
            dense = [(j,-float(a)) for j,a in row]
            error = sum(abs(rat(v)+a)*rat(self.caps[self.count+j]) for (j,a),(_,v) in zip(row,dense,strict=True))
            vals.extend(v for _,v in dense)
            inds.extend(j for j,_ in dense)
            ptr.append(len(vals))
            extra = CONNECTION_PAD + error
            right_a.append(ceil_float(q0+extra))
            right_b.append(ceil_float(-q0+extra))
            padding.append(float(extra))
        width = self.raw_width-self.count
        p = csr_matrix((vals,inds,ptr),shape=(N_DEPTHS,width))
        h = hstack((self.weights,p,eye(N_DEPTHS,format='csr'),csr_matrix((N_DEPTHS,2))),format='csr')
        return vstack((h,-h),format='csr'),np.r_[right_a,right_b],max(padding)

    def original_rows(self,layout,relative):
        extra,q,_ = self.model.encode(self.model.added_constraints(layout,relative))
        matrix = vstack((self.common,extra),format='csr')
        rhs = np.r_[self.common_rights,q]
        full = csr_matrix((matrix.data,self.columns[matrix.indices],matrix.indptr),
                          shape=(len(rhs),self.raw_width))
        return full,rhs,model_digest(matrix,rhs,self.model.bounds)

    def exact_delta(self,raw):
        e,d = dyadics(raw[:self.count])
        p = list(map(rat,raw[self.count:self.count+3*N]))
        return tuple(k - Fraction(int(np.dot(e[i],w)),d*divisor)+sum(a*p[j] for j,a in v)
                     for k,(i,w,divisor),v in zip(self.constants,self.exact_weights,self.polynomials,strict=True))


def fixed_rank_problem(readout,original,original_rhs,depths,groups):
    n = readout.raw_width
    raw = hstack((original,csr_matrix((original.shape[0],N_DEPTHS+2))),format='csr')
    physical = hstack((csr_matrix((depths.side.shape[0],n)),depths.side,
                       csr_matrix((depths.side.shape[0],2))),format='csr')
    indicator,upper,lower = [],[],[]
    for k,members in enumerate(groups):
        j = np.arange(len(members))
        keep = csr_matrix((np.ones(len(j)),(j,np.asarray(members))),shape=(len(j),N_DEPTHS))
        t = csr_matrix((-np.ones(len(j)),(j,np.full(len(j),k))),shape=(len(j),2))
        C = [rat(depths.center[i]) for i in members]
        lower.append(below(max(c+rat(depths.lo[i]) for c,i in zip(C,members,strict=True))))
        upper.append(ceil_float(max(c+rat(depths.hi[i]) for c,i in zip(C,members,strict=True))))
        indicator.append((hstack((csr_matrix((len(j),n)),keep,t),format='csr'),-depths.center[members]))
    A = vstack((raw,physical,readout.link,*[a for a,_ in indicator]),format='csr')
    b = np.r_[original_rhs,depths.right,readout.link_rights,*[h for _,h in indicator]]
    lo = np.r_[-readout.caps,depths.lo,lower]
    hi = np.r_[readout.caps,depths.hi,upper]
    return A,b,lo,hi


def verify_and_repair(readout,model,A,b,candidate,groups):
    original = rational_rows(A,b)
    raw0 = tuple(map(rat,readout.base))
    d0 = readout.exact_delta(readout.base)
    assert d0==tuple(rat(a)-rat(c) for a,c in zip(readout.truth,readout.center,strict=True))
    start = slacks(original,raw0)+slacks(model.exact_rows,d0)
    assert min(start)>=0
    clipped = np.clip(candidate,-readout.caps,readout.caps)
    raw1 = tuple(map(rat,clipped))
    d1 = readout.exact_delta(clipped)
    end = slacks(original,raw1)+slacks(model.exact_rows,d1)
    _,step = segment_solution(d0,d1,start,end)
    delta = tuple(a+step*(b-a) for a,b in zip(d0,d1,strict=True))
    depth = tuple(rat(c)+a for c,a in zip(model.center,delta,strict=True))
    guard = min(a+step*(b-a) for a,b in zip(start,end,strict=True))
    assert guard>=0
    q = group_score(depth,groups)
    actual = quantile(depth)
    assert actual<=q
    return {'exact_line_parameter':encode_step(step),
            'exact_second_fold_delta_nm':[encode_step(v) for v in delta],
            'group_score_exact_nm':encode_step(q),'group_score_nm':float(q),'p95_exact_nm':encode_step(actual),
            'p95_nm':float(actual),'minimum_exact_slack_nm':float(guard),
            'fixed_rank_negative_attained':q<0,'full_fold_negative_attained_in_finite_model':actual<0,
            'unrepaired_max_row_excess_nm':float(max(0,-min(end))),
            'physical_curvature_witness':False}


def solve_case(shared,depths,original,rhs,groups,baseline,destination):
    A,b,lo,hi = fixed_rank_problem(shared,original,rhs,depths,groups)
    known = tuple(map(rat,shared.truth))
    z = np.r_[shared.base,shared.truth-shared.center,[max(shared.truth[g]) for g in groups]]
    assert np.all(z>=lo) and np.all(z<=hi) and np.max(A@z-b)<TOL
    merged = model_digest(A,b,np.c_[lo,hi])
    c = np.r_[np.zeros(A.shape[1]-2),list(map(float,WEIGHTS))]
    start = time.monotonic()
    lp = linprog(c,A_ub=A,b_ub=b,bounds=np.c_[lo,hi],method='highs-ipm',
                 options={'time_limit':LP_SECONDS,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    seconds = time.monotonic()-start
    q = getattr(getattr(lp,'ineqlin',None),'marginals',None)
    proof = {'original_pixel_indices':shared.image_indices}
    bound = None
    if q is not None and np.all(np.isfinite(q)):
        multipliers = np.minimum(q,0.)
        use = np.flatnonzero(multipliers)
        proof.update(dual_row_index=use,dual_multiplier=multipliers[use])
    if lp.x is not None:
        proof['numerical_linked_solution'] = lp.x
    np.savez_compressed(destination,**proof)
    if 'dual_row_index' in proof:
        bound = verified_lp_bound(A,b,lo,hi,WEIGHTS,A.shape[1]-2,multipliers)
        assert bound <= group_score(known,groups)
    candidate = None if lp.x is None else verify_and_repair(shared,depths,original,rhs,lp.x[:shared.raw_width],groups)
    if bound is not None and candidate is not None:
        assert bound<=decode(candidate['group_score_exact_nm'])
    return {'fixed_groups':[list(v) for v in groups],'r78_exact_baseline_nm':encode_step(baseline),
            'matrix_shape':list(A.shape),'matrix_nonzeros':A.nnz,'system_sha256':merged,
            'solver_status':int(lp.status),'solver_message':lp.message,'solver_seconds':seconds,
            'numeric_objective_nm':None if lp.fun is None else float(lp.fun),
            'rational_group_lower_nm':None if bound is None else encode_step(bound),
            'rational_group_lower_numeric_nm':None if bound is None else below(bound),
            'strict_positive_fixed_groups':bound is not None and bound>0,
            'finite_model_candidate':candidate,'certificate':destination.name,'certificate_sha256':digest(destination)}


def run(parent,result,output,base):
    root = parent.parent
    r75 = checked_result(root/'round-75',R75_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r77 = checked_result(root/'round-77',result['parent_R77_result_sha256'])
    r73 = checked_result(root/'round-73',R73_SHA)
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    shared = SharedRaster(ReadoutOuter(fixed,r75['methods']))
    center,truth,supports = read_model_inputs(root,r73)
    np.testing.assert_array_equal(shared.center,center)
    np.testing.assert_array_equal(shared.truth,truth)
    settings = {'original_raster_pixels_in_model':shared.count,
                'unused_original_raster_pixels':NATIVE_SIZE-shared.count,'complete_aperture_readout_matrix_nonzeros':shared.weights.nnz,
                'exact_readout_link_max_halfwidth_nm':shared.max_link_pad}
    records = {}
    atomic_json(output/'checkpoint.json',{**base,**settings,'stage':'common_matrix','cases':records})
    for layout,modes in result['cases'].items():
        records[layout] = {}
        matrix,b,l0,hi = supports[layout]
        for mode,inputs in modes.items():
            item = inputs['paired']
            cuts = pair_cuts(r77['cases'][layout][mode],center)
            lo = l0.copy()
            original = r76['methods'][layout][mode]
            for aperture in original['rows']:
                i = aperture['index']
                lo[i] = max(lo[i],below(rat(aperture['individual_lower_nm'])-rat(center[i])))
            depth = DepthModel(center,matrix,b,lo,hi,cuts)
            assert depth.model_hash==item['system_sha256']
            groups,score = frozen_groups(center,item['certified_only_in_depth_relaxation'])
            R,h,hash_ = shared.original_rows(r75['methods'][layout]['native_sites_yx'],mode=='relative')
            assert hash_==original['system_sha256']
            name = output/f'{layout}-{mode}-shared-raster.npz'
            checked = solve_case(shared,depth,R,h,groups,score,name)
            checked['inherited_physical_minimum_bracket_nm'] = [item['replayed_full_model_lower_nm'],
                                                              item['known_physical_attained_upper_nm']]
            records[layout][mode] = checked
            atomic_json(output/'checkpoint.json',{**base,**settings,'stage':'case_completed','cases':records})
            print(json.dumps({'layout':layout,'calibration':mode,'status':checked['solver_status'],
                              'rational_group_lower_nm':checked['rational_group_lower_numeric_nm'],
                              'replayed_group_score_nm':None if checked['finite_model_candidate'] is None
                                 else checked['finite_model_candidate']['group_score_nm']}),flush=True)
    return {**settings,'cases':records}


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    result = checked_result(args.parent,R78_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R78_SHA and receipt['verification_sha256']==digest(args.parent/'verification.json')
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R78_SHA,'parent_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'original_readouts':result['original_readouts'],'raw_data_sha256':result['raw_data_sha256'],
            'first_fold_outer_nm':result['first_fold_outer_nm'],'new_real_acquisitions':0,
            'fixed_budget_seconds':INNER_SECONDS,'lp_budget_seconds':LP_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked','cases':{}})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        out = run(args.parent,result,args.output,base)
        state = 'completed'
    except TimeoutError:
        out = {k:v for k,v in json.loads((args.output/'checkpoint.json').read_text()).items() if k not in base and k!='stage'}
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**out,'certification_status':state,
                'checkpoint_sha256':digest(args.output/'checkpoint.json'),'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
