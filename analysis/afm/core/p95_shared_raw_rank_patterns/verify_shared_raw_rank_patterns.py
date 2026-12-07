"""Rational replay of R79, including its numerical candidate's limiting row."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_shared_raw_rank_patterns import (DepthModel, FixedReadings, N, NATIVE_SIZE, R62_SHA,
    R73_SHA, R75_SHA, R76_SHA, R78_SHA, ReadoutOuter, SharedRaster, WEIGHTS, below,
    fixed_rank_problem, frozen_groups, model_digest, pair_cuts, rat, read_model_inputs)
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_pair_cut_full_rank import objective


RESULT_SHA = '5bf4fbed6df53e3108469a502a860a7d1e14a62326e40f9795a08140154ba861'


def exact_depths_from_grid(readout,raw):
    """Rebuild heights first, then take the 108 unmodified ring readouts."""
    measured = readout.model.fixed.error[readout.image_indices]
    rr = np.r_[measured,raw[:readout.count+3*N]]
    parts = [float(v).as_integer_ratio() for v in rr]
    base = max(v for _,v in parts)
    integers = [n*(base//d) for n,d in parts]
    s = integers[:readout.count]
    e = integers[readout.count:2*readout.count]
    p = integers[2*readout.count:]
    nn = N*N
    h = []
    for i,pixel in enumerate(readout.image_indices.tolist()):
        y,x = divmod(pixel,N)
        a,b,c = p[3*y:3*y+3]
        x = 2*x-(N-1)
        h.append((s[i]-e[i]-a)*nn-x*N*b-x*x*c)
    heights = np.array(h,dtype=object)
    W = readout.weights
    recovered = []
    for j in range(108):
        a,b = W.indptr[j:j+2]
        values = [float(v).as_integer_ratio() for v in W.data[a:b]]
        divisor = max(d for _,d in values)
        numerators = np.array([n*(divisor//d) for n,d in values],dtype=object)
        product = int(np.dot(numerators,heights[W.indices[a:b]]))
        recovered.append(rat(readout.truth[j])-rat(readout.center[j])+Fraction(product,base*nn*divisor))
    return tuple(recovered)


def lower_support(A,b,lo,hi,indices,multipliers):
    assert len(indices)==len(multipliers)==len(set(indices))
    assert np.all(np.diff(indices)>0) and np.all((indices>=0)&(indices<A.shape[0]))
    assert np.all(np.isfinite(multipliers)) and np.all(multipliers<0)
    c = [Fraction(0)]*(A.shape[1]-2)+list(WEIGHTS)
    rhs = Fraction(0)
    for row,value in zip(indices,multipliers,strict=True):
        q = rat(value)
        rhs += q*rat(b[row])
        m,n = A.indptr[row:row+2]
        for j,w in zip(A.indices[m:n],A.data[m:n],strict=True):
            c[j] -= q*rat(w)
    return rhs+sum(t*rat(l if t>=0 else h) for t,l,h in zip(c,lo,hi,strict=True) if t)


def case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode):
    a,c,l0,h = frame[layout]
    lo = l0.copy()
    prior = r76['methods'][layout][mode]
    for item in prior['rows']:
        i = item['index']
        lo[i] = max(lo[i],below(rat(item['individual_lower_nm'])-rat(center[i])))
    depth = DepthModel(center,a,c,lo,h,pair_cuts(r77['cases'][layout][mode],center))
    assert depth.model_hash==r78['cases'][layout][mode]['paired']['system_sha256']
    groups,base = frozen_groups(center,r78['cases'][layout][mode]['paired']['certified_only_in_depth_relaxation'])
    raw,b,h = shared.original_rows(r75['methods'][layout]['native_sites_yx'],mode=='relative')
    assert h==prior['system_sha256']
    return depth,groups,base,raw,b


def group_value(center,delta,groups):
    full = tuple(rat(c)+v for c,v in zip(center,delta,strict=True))
    h,k = (max(full[i] for i in g) for g in groups)
    return (7*h+13*k)/20,objective(full)


def verify_candidate(shared,depth,groups,raw,b,numeric,stored):
    A = rational_rows(raw,b)
    anchor = tuple(map(rat,shared.base))
    d0 = exact_depths_from_grid(shared,shared.base)
    clipped = np.clip(numeric[:shared.raw_width],-shared.caps,shared.caps)
    zr = tuple(map(rat,clipped))
    d1 = exact_depths_from_grid(shared,clipped)
    hi0 = slacks(A,anchor)+slacks(depth.exact_rows,d0)
    hi1 = slacks(A,zr)+slacks(depth.exact_rows,d1)
    assert min(hi0)>=0
    t = decode(stored['exact_line_parameter'])
    k = min((i for i,b in enumerate(hi1) if b<0),key=lambda i:hi0[i]/(hi0[i]-hi1[i]))
    assert 0<=t==hi0[k]/(hi0[k]-hi1[k])<1
    d = tuple(a+t*(b-a) for a,b in zip(d0,d1,strict=True))
    z = tuple(a+t*(b-a) for a,b in zip(anchor,zr,strict=True))
    assert all(abs(v)<=rat(c) for v,c in zip(z,shared.caps,strict=True))
    end_slack = min(slacks(A,z)+slacks(depth.exact_rows,d))
    assert end_slack>=0 and float(end_slack)==stored['minimum_exact_slack_nm']
    q,full = group_value(depth.center,d,groups)
    assert list(map(encode_step,d))==stored['exact_second_fold_delta_nm']
    assert q==decode(stored['group_score_exact_nm']) and full==decode(stored['p95_exact_nm'])
    assert float(q)==stored['group_score_nm'] and float(full)==stored['p95_nm'] and 0<full<=q
    assert not stored['fixed_rank_negative_attained'] and not stored['full_fold_negative_attained_in_finite_model']
    assert not stored['physical_curvature_witness']
    assert float(-min(hi1))==stored['unrepaired_max_row_excess_nm']
    if k<2*702:
        limiting = 'old_reference'
    elif k<shared.common.shape[0]:
        limiting = 'original_curvature'
    elif k<raw.shape[0]-2*(raw.shape[0]>shared.common.shape[0]+6):
        limiting = 'five_point'
    elif k<raw.shape[0]:
        limiting = 'relative_drift'
    else:
        limiting = 'R78_depth'
    q1,p1 = group_value(depth.center,d1,groups)
    return {'replayed_group_upper_nm':float(q),'replayed_full_fold_P95_nm':float(full),
            'exact_segment_parameter':float(t),'first_limit_row_index':k,'first_limit_row_family':limiting,
            'analytic_seed_slack_at_limit_nm':float(hi0[k]),'archived_candidate_excess_at_limit_nm':float(-hi1[k]),
            'unrepaired_raw_group_score_nm':float(q1),'unrepaired_raw_full_fold_P95_nm':float(p1),
            'violated_native_rows':sum(w<0 for w in hi1[:raw.shape[0]]),
            'violated_R78_depth_rows':sum(w<0 for w in hi1[raw.shape[0]:])}


def verify(run,source):
    d = checked_result(run,RESULT_SHA)
    root = run.parent
    program = Path(__file__).with_name('p95_shared_raw_rank_patterns.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state']=='completed' and status['return_code']==0 and status['result_sha256']==RESULT_SHA
    assert digest(program)==d['program_sha256'] and digest(source)==d['raw_data_sha256']
    assert digest(program.with_name('protocol.md'))==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(program.with_name('theory.md'))==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['fixed_budget_seconds']==120.
    assert d['lp_budget_seconds']==16. and d['new_real_acquisitions']==0
    assert d['controls']=={'pairwise_minima_nm':[-1.,-.5,-.5],'common_three_minimum_nm':0.,'known_negative_common_minimum_nm':-.25}
    # The three unshifted scores sum to zero for every pair of error values.
    # The two-score minima occur at (-1,-1), (-.5,1), and (1,-.5).
    for (a,b),i,v in zip(((-1,-1),(-.5,1),(1,-.5)),((0,1),(0,2),(1,2)),d['controls']['pairwise_minima_nm'],strict=True):
        w = (a,b,-a-b)
        assert max(w[k] for k in i)==v
    r78 = checked_result(root/'round-78',R78_SHA)
    prior = json.loads((root/'round-78'/'archive_receipt.json').read_text())
    assert prior['results_sha256']==d['parent_result_sha256']==R78_SHA
    assert digest(root/'round-78'/'verification.json')==prior['verification_sha256']==d['parent_verification_sha256']
    assert d['original_readouts']==r78['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    r75 = checked_result(root/'round-75',R75_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    shared = SharedRaster(ReadoutOuter(fixed,r75['methods']))
    center,truth,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    np.testing.assert_array_equal(center,shared.center)
    np.testing.assert_array_equal(truth,shared.truth)
    assert shared.count==d['original_raster_pixels_in_model']==26595
    assert shared.weights.nnz==d['complete_aperture_readout_matrix_nonzeros']==950832
    assert shared.max_link_pad==d['exact_readout_link_max_halfwidth_nm']
    assert NATIVE_SIZE-shared.count==d['unused_original_raster_pixels']
    checked = {}
    for layout,modes in d['cases'].items():
        checked[layout] = {}
        for mode,item in modes.items():
            depth,groups,old,raw,b0 = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
            assert item['fixed_groups']==list(groups) and item['r78_exact_baseline_nm']==encode_step(old)
            assert item['solver_status']==0
            A,b,lo,hi = fixed_rank_problem(shared,raw,b0,depth,groups)
            assert list(A.shape)==item['matrix_shape'] and A.nnz==item['matrix_nonzeros']
            assert model_digest(A,b,np.c_[lo,hi])==item['system_sha256']
            p = run/item['certificate']
            assert digest(p)==item['certificate_sha256']
            with np.load(p,allow_pickle=False) as pack:
                np.testing.assert_array_equal(pack['original_pixel_indices'],shared.image_indices)
                lower = lower_support(A,b,lo,hi,pack['dual_row_index'],pack['dual_multiplier'])
                x = pack['numerical_linked_solution']
            assert lower==decode(item['rational_group_lower_nm'])<0
            assert below(lower)==item['rational_group_lower_numeric_nm'] and not item['strict_positive_fixed_groups']
            assert abs(float(np.asarray(list(map(float,WEIGHTS)))@x[-2:])-item['numeric_objective_nm'])<TOL
            metrics = verify_candidate(shared,depth,groups,raw,b0,x,item['finite_model_candidate'])
            assert metrics['replayed_group_upper_nm']>=float(lower)
            checked[layout][mode] = {'group_lower_nm':float(lower),'lower_gain_over_R78_witness_nm':float(lower-old),
                                    'certificate_sha256':item['certificate_sha256'],**metrics}
    assert sum(len(m) for m in checked.values())==4 and d['first_fold_outer_nm']==r78['first_fold_outer_nm']
    return {'results_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'verifier_sha256':digest(Path(__file__)),
            'source_archive_sha256':d['raw_data_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'original_readouts':d['original_readouts'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'exact_linked_duals':4,'exact_replayed_candidates':4,
            **verify_acquisition_units(root),'methods':checked}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ('run','archive','output'):
        p.add_argument(item,type=Path)
    args = p.parse_args()
    v = verify(args.run,args.archive)
    atomic_json(args.output,v)
    print(json.dumps(v['methods']))


if __name__=='__main__':
    main()
