"""Rational replay of order-independent cuts and archived negative outer witnesses."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_pair_cut_full_rank import below, slacks
from p95_rank_free_curvature_cut import (DepthModel, FixedReadings, R62_SHA, R73_SHA, R75_SHA,
    R76_SHA, R78_SHA, R79_SHA, R81_SHA, ReadoutOuter, SharedRaster, WEIGHTS, case_inputs,
    fixed_rank_problem, model_digest, pair_cuts, rat, read_model_inputs)
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_pair_cut_full_rank import dual_value, full_depth, objective, replay_witness


RESULT_SHA = '472a0d7404d6e7f47198d0f4a9b5eb4eaf9f7669d7253218c05cb5182062245b'


def raw_rank_weights(A,b,raw,center,groups,indices,multipliers):
    values = dict(zip(map(int,indices),(-rat(v) for v in multipliers),strict=True))
    assert np.all(np.diff(indices)>0) and np.all((indices>=0)&(indices<A.shape[0])) and min(values.values())>0
    r = A.shape[0]-sum(map(len,groups))
    offset = r
    maps = []
    for s,g in enumerate(groups):
        w = [Fraction(0)]*108
        for j in g:
            p,q = A.indptr[r:r+2]
            assert A.indices[p:q].tolist()==[raw+j,A.shape[1]-2+s]
            assert A.data[p:q].tolist()==[1.,-1.] and rat(b[r])==-rat(center[j])
            w[j] = values.get(r,Fraction(0))
            r += 1
        maps.append(w)
    assert r==A.shape[0]
    old_rhs = sum(v*rat(b[i]) for i,v in values.items() if i>=offset)
    assert old_rhs==-sum(sum(mu[j]*rat(center[j]) for j in range(108)) for mu in maps)
    return maps


def min_interval(left,right,x):
    a,b = rat(left),rat(right)
    return (a+b)*x/2-(b-a)*abs(x)/2


def check_cut(record,L,rows,lo,hi,domain,sha):
    layers,masses = [],[]
    removed = Fraction(0)
    for i,(target,source) in enumerate(zip(WEIGHTS,rows,strict=True)):
        m = sum(source)
        assert m>0
        masses.append(m)
        removed += min_interval(lo[-2+i],hi[-2+i],target-m)
        layers.append([target*w/m for w in source])
    coefficients = list(map(sum,zip(*layers,strict=True)))
    raw = list(map(sum,zip(*rows,strict=True)))
    assert sum(coefficients)==1 and all(sum(layer)==w for layer,w in zip(layers,WEIGHTS,strict=True))
    change = sum((a-b)*rat(c)+min_interval(l,u,a-b) for a,b,c,l,u in
                 zip(coefficients,raw,domain.center,domain.lo,domain.hi,strict=True))
    q = L-removed+change
    c = sum(a*rat(v) for a,v in zip(coefficients,domain.center,strict=True))
    assert list(map(decode,record['original_rank_group_masses_exact']))==masses
    assert removed==decode(record['rank_RHS_box_support_removed_exact_nm'])
    assert change==decode(record['normalization_box_change_exact_nm'])
    assert q==decode(record['unconditional_depth_lower_exact_nm']) and float(q)==record['unconditional_depth_lower_nm']
    assert c-q==decode(record['centered_upper_bound_exact_nm'])
    assert [[i,*encode_step(v)] for i,v in enumerate(coefficients) if v]==record['normalized_depth_weights_exact']
    assert record['source_R79_dual_sha256']==sha
    return (tuple((i,-v) for i,v in enumerate(coefficients) if v),c-q),q,layers


def witness_ranks(saved,center,adjusted,groups,layers,p95):
    h = full_depth(adjusted,center)
    pairs = sorted((s,j) for j,s in enumerate(h))
    remaining = [[j for _,j in pairs[:102]],[j for _,j in pairs[:103]]]
    lost = [sum(w[i] for i in range(108) if i not in set(g)) for w,g in zip(layers,remaining,strict=True)]
    rank_hi = [[j for _,j in pairs[102:]],[j for _,j in pairs[103:]]]
    swaps = [len(set(a)-set(b)) for a,b in zip(groups,remaining,strict=True)]
    assert rank_hi==saved['largest_indices_excluded_by_rank']
    assert swaps==saved['swapped_low_side_indices']
    assert lost==list(map(decode,saved['cut_weight_outside_new_groups_exact']))
    old_fixed = sum(w*max(h[j] for j in g) for w,g in zip(WEIGHTS,groups,strict=True))
    assert p95<0 and p95<=old_fixed
    assert float(p95)==saved['original_P95_nm'] and float(old_fixed)==saved['R79_fixed_group_value_nm']
    return {'P95_nm':float(p95),'original_rank_group_value_nm':float(old_fixed),
            'excluded_largest_indices':rank_hi,'changed_low_side_indices':swaps,
            'cut_mass_above_current_ranks':list(map(float,lost))}


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    root = run.parent
    program = Path(__file__).with_name('p95_rank_free_curvature_cut.py')
    status = json.loads((run/'status.json').read_text())
    assert status['state']=='completed' and status['result_sha256']==RESULT_SHA and status['return_code']==0
    assert digest(archive)==d['raw_data_sha256'] and digest(program)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(program.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(program.with_name('theory.md'))==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['fixed_budget_seconds']==120.
    assert [d[k] for k in ('mip_seconds_per_model','lp_seconds_per_model','interior_seconds_per_model')]==[11.,1.,1.]
    assert d['new_real_acquisitions']==0 and d['full_second_fold_size']==108
    ctrl = d['controls']
    assert decode(ctrl['rank_mass_remainder'])==decode(ctrl['normalization_support_cost'])==-2*Fraction(1,100)
    assert decode(ctrl['corrected_depth_support'])==Fraction(1,8)-Fraction(1,50)
    assert .1==ctrl['positive_fixed_group_toy'] and -.11==ctrl['negative_original_toy_P95']
    r81 = checked_result(root/'round-81',R81_SHA)
    ctx = json.loads((root/'round-81'/'archive_receipt.json').read_text())
    assert ctx['results_sha256']==d['parent_result_sha256']==R81_SHA
    assert digest(root/'round-81'/'verification.json')==d['parent_verification_sha256']==ctx['verification_sha256']
    assert d['original_readouts']==r81['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    r79 = checked_result(root/'round-79',R79_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    r76 = checked_result(root/'round-76',R76_SHA)
    r75 = checked_result(root/'round-75',R75_SHA)
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62',R62_SHA)),r75['methods']))
    center,truth,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    np.testing.assert_array_equal(center,shared.center)
    seed = tuple(rat(a)-rat(b) for a,b in zip(truth,center,strict=True))
    source = root/'round-75'/r75['postrepair_witness_file']
    assert digest(source)==r75['postrepair_witness_sha256']
    table = {}
    n_duals,n_negative,n_limits = 0,0,0
    with np.load(source,allow_pickle=False) as shapes:
        for layout,modes in d['cases'].items():
            table[layout] = {}
            P,b,_,_ = frame[layout]
            for mode,models in modes.items():
                table[layout][mode] = {}
                dom,groups,old_value,original,right = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
                parent = r81['cases'][layout][mode]
                old = r79['cases'][layout][mode]
                A,h,lo,hi = fixed_rank_problem(shared,original,right,dom,groups)
                assert model_digest(A,h,np.c_[lo,hi])==old['system_sha256']
                proof = root/'round-79'/old['certificate']
                assert digest(proof)==old['certificate_sha256']==parent['r79_R80_source_sha256'][0]
                assert digest(root/'round-81'/parent['certificate'])==parent['certificate_sha256']
                with np.load(proof,allow_pickle=False) as saved:
                    ranks = raw_rank_weights(A,h,shared.raw_width,center,groups,saved['dual_row_index'],saved['dual_multiplier'])
                assert list(groups)==parent['fixed_groups']
                paired = r78['cases'][layout][mode]['paired']
                prior_witness = tuple(map(decode,paired['certified_only_in_depth_relaxation']['delta_depths_exact_nm']))
                assert objective(full_depth(prior_witness,center))==old_value<0
                attainable = shapes[f'{layout}_any_allowed_new_error_{mode}_depths_nm'].reshape(2,108)[1]
                physical = tuple(rat(x)-rat(c) for x,c in zip(attainable,center,strict=True))
                old_floor,old_ceiling = parent['inherited_whole_model_bracket_nm']
                pre = pair_cuts(r77['cases'][layout][mode],center)
                candidate_bounds = {}
                for name,item in models.items():
                    L = decode(old['rational_group_lower_nm'] if name=='box' else parent['combined_fixed_group_lower_exact_nm'])
                    cut,q,layers = check_cut(item['cut'],L,ranks,lo,hi,dom,digest(proof))
                    candidate_bounds[name] = q
                    k = item['cut']
                    assert k['R78_original_feasible_P95_nm']==float(old_value)
                    assert float(slacks([cut],prior_witness)[0])==k['original_R78_cut_slack_nm']<0
                    assert float(slacks([cut],physical)[0])==k['R75_cut_slack_nm']>0
                    if name=='fast_curvature':
                        assert q>0
                    model = DepthModel(center,P,b,dom.lo,dom.hi,pre+[cut])
                    assert min(slacks(model.exact_rows,seed))>=0 and min(slacks(model.exact_rows,physical))>=0
                    rank = item['rank']
                    assert model.model_hash==rank['system_sha256'] and rank['known_physical_attained_upper_nm']==old_ceiling
                    a,c,l,u,z,_,_ = model.rank_problem()
                    assert model_digest(a,c,np.c_[l,u])==rank['rank_system_sha256']
                    witness = run/rank['certificate']
                    assert digest(witness)==rank['certificate_sha256']
                    with np.load(witness,allow_pickle=False) as saved:
                        v = dual_value(a,c,l,u,saved['lp_dual_index'],saved['lp_dual_multiplier'])
                        raw = saved['numerical_rank_solution']
                        y,p,step = replay_witness(model,center,raw,rank['certified_only_in_depth_relaxation'])
                    assert rank['solver_status'] in (0,1) and rank['continuous_lp_status']==0
                    assert abs(float(z@raw)-rank['numeric_mip_objective_nm'])<TOL and v==decode(rank['exact_lp_lower_nm'])<=p
                    assert max(old_floor,below(v))==rank['replayed_full_model_lower_nm']==old_floor
                    assert not rank['strict_positive_certified'] and p<0
                    shape = witness_ranks(rank['order_of_ranks'],center,y,groups,layers,p)
                    assert shape['original_rank_group_value_nm']>0 and sum(shape['cut_mass_above_current_ranks'])>0
                    n_duals += 1
                    n_negative += 1
                    n_limits += rank['solver_status']==1
                    table[layout][mode][name] = {'cut_support':len(cut[0]),'valid_affine_depth_lower_nm':float(q),
                        'prior_R78_vector_slack_nm':k['original_R78_cut_slack_nm'],'true_physical_bracket_nm':[old_floor,old_ceiling],
                        'solver_status':rank['solver_status'],'numeric_mip_lower_nm':rank['numeric_mip_lower_nm'],
                        'exact_continuous_lower_nm':float(v),'exact_negative_outer_witness':shape,
                        'repair_fraction':float(step),'certificate_sha256':rank['certificate_sha256']}
                assert candidate_bounds['fast_curvature']-candidate_bounds['box']==(
                    decode(parent['combined_fixed_group_lower_exact_nm'])-decode(old['rational_group_lower_nm']))
    assert n_duals==n_negative==8 and n_limits==2 and d['first_fold_outer_nm']==r81['first_fold_outer_nm']
    return {'results_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'verifier_sha256':digest(Path(__file__)),
            'source_archive_sha256':d['raw_data_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'original_readouts':d['original_readouts'],'first_fold_outer_nm':d['first_fold_outer_nm'],
            'exact_rank_duals':n_duals,'exact_negative_outer_witnesses':n_negative,'original_rank_solver_time_limits':n_limits,
            **verify_acquisition_units(root),'methods':table}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ('run','archive','output'):
        p.add_argument(a,type=Path)
    args = p.parse_args()
    v = verify(args.run,args.archive)
    atomic_json(args.output,v)
    print(json.dumps({'exact_duals':v['exact_rank_duals'],'exact_negative_outer_witnesses':v['exact_negative_outer_witnesses'],
                      'time_limits':v['original_rank_solver_time_limits'],'methods':v['methods']}))


if __name__=='__main__':
    main()
