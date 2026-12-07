"""Verify R81's fast-axis certificates and exact R80 stencil exclusions."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_fast_row_rank_support import (FastRows, FixedReadings, N, NE, PHYSICAL_PAD,
    R62_SHA, R73_SHA, R75_SHA, R76_SHA, R78_SHA, R79_SHA, R80_SHA, ReadoutOuter, SharedRaster, WEIGHTS,
    below, case_inputs, corrected_coordinates, exact_native_changes, fixed_rank_problem,
    model_digest, old_residual, rat, read_model_inputs)
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_shared_raw_rank_patterns import lower_support


RESULT_SHA = 'e87e83e731be709295b225b80b4d9bf10ba93ae5b1a739096367bc77b2b1264d'


def verify_row(c,cap,origin,b2,b3,quad,multipliers):
    count = len(origin)
    a,b = count-2,count-3
    second,third = (1,-2,1),(-1,3,-3,1)
    residual = list(c)
    rhs = Fraction(0)
    sections = [(0,a,1,second,b2),(a,a, -1,second,b2),
                (2*a,b,1,third,b3),(2*a+b,b,-1,third,b3)]
    for offset,n,s,weights,ceiling in sections:
        for j in np.flatnonzero(multipliers[offset:offset+n]).tolist():
            q = rat(multipliers[offset+j])*s
            v = sum(w*origin[j+i] for i,w in enumerate(weights))
            rhs += q*v-abs(q)*ceiling
            for i,w in enumerate(weights):
                residual[j+i] -= q*w
            if weights==second:
                residual[-1] -= q*quad
    return rhs-cap*abs(residual[-1])-NE*sum(map(abs,residual[:-1]))


def verify_disjoint(cost,qcap,origin,beta,used):
    v = list(cost[:-1])
    total = Fraction(0)
    nz = np.flatnonzero(used).tolist()
    assert all(b-a>=4 for a,b in zip(nz,nz[1:]))
    for i in nz:
        q = rat(used[i])
        x = origin[i:i+4]
        total -= q*((x[3]-x[0])+3*(x[1]-x[2]))+beta*abs(q)
        for j,w in enumerate((-1,3,-3,1)):
            v[i+j] += q*w
    return total-NE*sum(map(abs,v))-abs(cost[-1])*qcap


def check_row_certificates(rows,residual,saved):
    shared = rows.shared
    error = [Fraction(0)]*(N*N)
    for i,v in zip(shared.image_indices.tolist(),residual[:shared.count],strict=True):
        error[i]=v
    r2 = 2*(shared.model.x[1]-shared.model.x[0])**2
    assert r2==rows.alpha==Fraction(1,8192)
    data = saved['row_multipliers']
    status = saved['solver_row_statuses']
    q4 = saved['four_point_signed_raw_weights']
    np.testing.assert_equal(data.shape,(N,4*N-10))
    assert status.shape==(N,) and q4.shape==(N,N-3)
    assert np.all(np.isfinite(data)) and np.all(np.isfinite(q4)) and np.all(data<=0)
    totals = [Fraction(0)]*4
    for i in range(N):
        p2 = shared.count+3*i+2
        c = error[i*N:(i+1)*N]+[residual[p2]]
        qcap = rat(shared.caps[p2])
        origin = rows.h0[i*N:(i+1)*N]
        box = -NE*sum(map(abs,c[:-1]))-qcap*abs(c[-1])
        baseline = verify_disjoint(c,qcap,origin,rows.cap3,q4[i])
        if status[i]!=0:
            assert not np.any(data[i])
        if status[i]==-1:
            assert not any(c)
        full = verify_row(c,qcap,origin,rows.cap2,rows.cap3,r2,data[i])
        joint = max(box,baseline,full)
        np.testing.assert_array_equal(saved['row_supports_nm'][i],list(map(float,(box,baseline,full,joint))))
        for j,value in enumerate((box,max(box,baseline),max(box,full),joint)):
            totals[j] += value
    return totals,{str(n):int((status==n).sum()) for n in np.unique(status)}


def coordinates_for_witness(shared,old_proof,new_proof,c):
    with np.load(old_proof,allow_pickle=False) as prior,np.load(new_proof,allow_pickle=False) as current:
        np.testing.assert_array_equal(prior['original_pixel_indices'],shared.image_indices)
        np.testing.assert_array_equal(current['mutable_column_indices'],shared.columns)
        y = np.clip(prior['numerical_linked_solution'][:shared.raw_width],-shared.caps,shared.caps)
        return corrected_coordinates(shared,y,current['normalized_repair'],decode(c['maximum_safe_radius_exact_nm']))


def extrema(v,mask,beta):
    known = int(mask.sum())
    excess = [(abs(value)-beta,i,value) for i,value in np.ndenumerate(v) if mask[i] and abs(value)>beta]
    if excess:
        worst,i,signed = max(excess,key=lambda z:z[0])
    else:
        worst,i,signed = Fraction(0),None,Fraction(0)
    return {'known_stencils':known,'violations':len(excess),'maximum_excess_exact_nm':encode_step(worst),
            'at_first_pixel_yx':None if i is None else list(i),'signed_value_at_peak_exact_nm':encode_step(signed),
            'maximum_excess_nm':float(worst)}


def audit_known_samples(rows,old,new,c):
    shared = rows.shared
    z = coordinates_for_witness(shared,old,new,c)
    x = np.zeros((N,N),dtype=object)
    mask = np.zeros((N,N),dtype=bool)
    mask.flat[shared.image_indices] = True
    x.flat[shared.image_indices] = [h+shared.model.analytic[i] for i,h in zip(shared.image_indices,exact_native_changes(shared,z),strict=True)]
    a = x[:,2:]-2*x[:,1:-1]+x[:,:-2]
    m = mask[:,2:] & mask[:,1:-1] & mask[:,:-2]
    b = a[:,1:]-a[:,:-1]
    s = m[:,1:]&m[:,:-1]
    y = x[2:]-2*x[1:-1]+x[:-2]
    ymask = mask[2:] & mask[1:-1] & mask[:-2]
    return {'fast_second':extrema(a,m,rows.cap2),'fast_third':extrema(b,s,rows.cap3),
            'slow_second':extrema(y,ymask,rows.cap_y+PHYSICAL_PAD)}


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    root = run.parent
    code = Path(__file__).with_name('p95_global_fast_row_rank_support.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state']=='completed' and status['return_code']==0 and status['result_sha256']==RESULT_SHA
    assert digest(archive)==d['raw_data_sha256'] and digest(code)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(code.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(code.with_name('theory.md'))==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['fixed_budget_seconds']==120.
    assert d['per_row_lp_seconds']==.0625 and d['new_real_acquisitions']==0
    # With zero observed differences, the minimum of e0-2e1+e2 is
    # -1/16-1/8, attained at (-3/32,3/32,3/32,-3/32) with q2=1/8.
    # The four-point minimum -3/32 is attained with e3=-3/32, q2=1/32.
    assert d['controls']=={'second_with_shared_quadratic':-3/16,'third_cancels_quadratic':-3/32}
    r80 = checked_result(root/'round-80',R80_SHA)
    old_proof = root/'round-80'/'verification.json'
    receipt = json.loads((root/'round-80'/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==d['parent_result_sha256']==R80_SHA
    assert digest(old_proof)==receipt['verification_sha256']==d['parent_verification_sha256']
    assert d['original_readouts']==r80['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    r79 = checked_result(root/'round-79',R79_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    r76 = checked_result(root/'round-76',R76_SHA)
    r75 = checked_result(root/'round-75',R75_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62',R62_SHA)),r75['methods']))
    rows = FastRows(shared)
    assert encode_step(rows.cap2)==d['second_difference_width_exact_nm']
    assert encode_step(rows.cap3)==d['third_difference_width_exact_nm']
    assert encode_step(rows.alpha)==d['quadratic_finite_difference_scale_exact']
    assert rows.seed_max==d['analytic_seed_max_fast_differences_nm']
    assert d['original_grid_pixels']==N*N and d['fast_rows']==N
    center,_,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    np.testing.assert_array_equal(center,shared.center)
    methods = {}
    for layout,modes in d['cases'].items():
        methods[layout] = {}
        for mode,c in modes.items():
            depth,groups,_,M,h = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
            src = r79['cases'][layout][mode]
            before = r80['cases'][layout][mode]
            assert c['fixed_groups']==list(groups)==src['fixed_groups']==before['fixed_rank_groups']
            A,b,l,u = fixed_rank_problem(shared,M,h,depth,groups)
            assert model_digest(A,b,np.c_[l,u])==src['system_sha256']
            f79,f80 = root/'round-79'/src['certificate'],root/'round-80'/before['certificate']
            assert [digest(f79),digest(f80)]==c['r79_R80_source_sha256']==[src['certificate_sha256'],before['certificate_sha256']]
            assert c['R80_finite_P95_nm']==before['candidate']['original_P95_nm']<0
            with np.load(f79,allow_pickle=False) as saved:
                i,q = saved['dual_row_index'],saved['dual_multiplier']
                r,L = old_residual(A,b,l,u,i,q)
                assert L==lower_support(A,b,l,u,i,q)==decode(src['rational_group_lower_nm'])
            proof = run/c['certificate']
            assert digest(proof)==c['certificate_sha256']
            with np.load(proof,allow_pickle=False) as saved:
                (raw,disjoint,joint,strongest),outcomes = check_row_certificates(rows,r,saved)
            assert outcomes==c['row_solver_outcomes']
            value = L+strongest-raw
            assert L<value==decode(c['combined_fixed_group_lower_exact_nm'])
            assert below(L)==c['r79_lower_nm'] and float(value-L)==c['stronger_than_R79_nm']
            assert below(L+disjoint-raw)==c['four_point_disjoint_lower_nm']<0
            assert below(L+joint-raw)==c['joint_fast_row_lower_nm']==c['combined_fixed_group_lower_nm']>0
            assert c['strictly_positive_fixed_groups']
            assert value<=sum(w*max(rat(shared.truth[j]) for j in g) for w,g in zip(WEIGHTS,groups,strict=True))
            audit = audit_known_samples(rows,f79,f80,before)
            assert audit==c['R80_known_stencil_audits'] and min(x['violations'] for x in audit.values())>0
            assert c['inherited_whole_model_bracket_nm']==before['inherited_physical_minimum_bracket_nm']
            methods[layout][mode] = {'certificate_sha256':c['certificate_sha256'],'exact_positive_fixed_group_lower_nm':float(value),
                  'exact_significant_gain_nm':float(value-L),'R65_four_point_lower_nm':c['four_point_disjoint_lower_nm'],
                  'row_LP_outcomes':outcomes,'fully_known_stencils':audit}
    assert d['first_fold_outer_nm']==r80['first_fold_outer_nm']
    return {'results_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':d['program_sha256'],
            'source_archive_sha256':d['raw_data_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'first_fold_outer_nm':d['first_fold_outer_nm'],'original_readouts':d['original_readouts'],
            'positive_distinct_condition_rank_cases':sum(map(len,methods.values())),'exact_physical_row_replays':4*N,
            **verify_acquisition_units(root),'methods':methods}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ('run','archive','output'):
        p.add_argument(a,type=Path)
    args = p.parse_args()
    result = verify(args.run,args.archive)
    atomic_json(args.output,result)
    print(json.dumps({'positive_rank_cases':result['positive_distinct_condition_rank_cases'],
                      'row_replays':result['exact_physical_row_replays'],'methods':result['methods']}))


if __name__=='__main__':
    main()
