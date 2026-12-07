"""Verify R78's archived depth witnesses and continuous duals without reoptimizing."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_pair_cut_full_rank import (DepthModel, R73_SHA, R75_SHA, R76_SHA, R77_SHA, below,
                                   model_digest, pair_cuts, rat, read_model_inputs, slacks)
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode


RESULT_SHA = '9ace02ec1b981f5fe0a52ce9512be24ecb93c5ff890d9aee35e0946c4fcdbbe2'


def objective(depth):
    assert len(depth)==108
    t7,t6 = sorted(depth)[-7:-5]
    return (7*t7+13*t6)/20


def full_depth(delta,center):
    return tuple(v+rat(c) for v,c in zip(delta,center,strict=True))


def dual_value(A,b,lo,hi,indices,multipliers):
    assert A.shape[1]==len(lo)==len(hi)==326
    assert len(indices)==len(multipliers)==len(set(indices))
    assert np.all(np.diff(indices)>0) and np.all((indices>=0)&(indices<A.shape[0]))
    assert np.all(multipliers<=0) and np.all(np.isfinite(multipliers))
    halfwidth = [(rat(u)-rat(l))/2 for l,u in zip(lo,hi,strict=True)]
    midpoint = [(rat(u)+rat(l))/2 for l,u in zip(lo,hi,strict=True)]
    cost = [Fraction(0)]*A.shape[1]
    cost[108:110] = [Fraction(7,20),Fraction(13,20)]
    constant = Fraction(0)
    for j,v in zip(indices,multipliers,strict=True):
        q = rat(v)
        a,k = A.indptr[j:j+2]
        constant += q*rat(b[j])
        for index,term in zip(A.indices[a:k],A.data[a:k],strict=True):
            cost[index] -= q*rat(term)
    return constant+sum(v*m-abs(v)*w for v,m,w in zip(cost,midpoint,halfwidth,strict=True))


def replay_witness(domain,center,raw,saved):
    original = tuple(map(rat,raw[:108]))
    final = tuple(map(decode,saved['delta_depths_exact_nm']))
    assert len(final)==108 and not saved['physical_surface_witness']
    repaired = slacks(domain.exact_rows,final)
    step = decode(saved['repair_step'])
    if step == 1:
        assert final==original
    else:
        anchor = tuple((w-step*x)/(1-step) for x,w in zip(original,final,strict=True))
        slack0 = slacks(domain.exact_rows,anchor)
        slack1 = slacks(domain.exact_rows,original)
        assert min(slack0)>=0 and min(slack1)<0
        assert step==min(a/(a-b) for a,b in zip(slack0,slack1,strict=True) if b<0)
        assert 0<=step<1
    p95 = objective(full_depth(final,center))
    assert p95==decode(saved['p95_exact_nm'])<0
    assert 0<=min(repaired)==decode(saved['minimum_exact_row_slack'])
    assert float(p95)==saved['p95_nm'] and saved['strictly_negative_in_depth_relaxation']
    return final,p95,step


def verify(run,archive):
    result = checked_result(run,RESULT_SHA)
    root = run.parent
    program = Path(__file__).with_name('p95_pair_cut_full_rank.py')
    state = json.loads((run/'status.json').read_text())
    assert state['state']=='completed' and state['result_sha256']==RESULT_SHA and state['return_code']==0
    assert digest(archive)==result['raw_data_sha256'] and digest(program)==result['program_sha256']
    assert digest(run/'protocol.md')==digest(program.with_name('protocol.md'))==result['protocol_sha256']
    assert digest(program.with_name('theory.md'))==result['theory_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint)==result['checkpoint_sha256']
    C = json.loads(checkpoint.read_text())
    assert C['stage']=='model_completed' and C['cases']==result['cases']
    assert result['certification_status']=='completed' and result['elapsed_seconds']<result['fixed_budget_seconds']==120.
    assert [result[k] for k in ('mip_seconds_per_model','lp_seconds_per_model','interior_seconds_per_model')]==[11.,1.,1.]
    control = result['controls']
    assert control=={'base':-1.,'nonredundant':0.,'implied':-1.,'exact_control_boundary_step':['1','2']}
    # In the three-depth control, -2 is fixed. The free pair reaches the
    # unconstrained minimum at (-1,-1), and reaches zero with x+y>=0 at (0,0).
    assert min((min(x,y)+9*max(x,y))/10 for x,y in ((-1,-1),(-1,1),(1,1)))==control['base']
    assert min((min(x,y)+9*max(x,y))/10 for x,y in ((-1,1),(0,0),(1,-1),(1,1)))==control['nonredundant']
    r77 = checked_result(root/'round-77',R77_SHA)
    receipt = json.loads((root/'round-77'/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==result['parent_R77_result_sha256']==R77_SHA
    assert digest(root/'round-77'/'verification.json')==receipt['verification_sha256']==result['parent_R77_verification_sha256']
    assert result['original_readouts']==r77['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert result['full_second_fold_size']==108 and result['new_real_acquisitions']==0
    r75 = checked_result(root/'round-75',R75_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r73 = checked_result(root/'round-73',R73_SHA)
    center,truth,models = read_model_inputs(root,r73)
    true_delta = tuple(rat(d)-rat(c) for d,c in zip(truth,center,strict=True))
    old_physical = root/'round-75'/r75['postrepair_witness_file']
    assert digest(old_physical)==r75['postrepair_witness_sha256']
    results = {}
    lp_count = 0
    with np.load(old_physical,allow_pickle=False) as curves:
        for layout,modes in result['cases'].items():
            assert r73['methods'][layout]['retained_rank_indices']==list(range(108))
            results[layout] = {}
            rows,b,lo0,hi = models[layout]
            for mode,cases in modes.items():
                results[layout][mode] = {}
                prior = r76['methods'][layout][mode]
                proof = r77['cases'][layout][mode]
                lower = lo0.copy()
                for item in prior['rows']:
                    i = item['index']
                    lower[i] = max(lower[i],below(rat(item['individual_lower_nm'])-rat(center[i])))
                cuts = pair_cuts(proof,center)
                assert len(cuts)==21
                known_depth = curves[f'{layout}_any_allowed_new_error_{mode}_depths_nm'].reshape(2,108)[1]
                known_delta = tuple(rat(d)-rat(c) for d,c in zip(known_depth,center,strict=True))
                known_p95 = objective(tuple(map(rat,known_depth)))
                x0 = None
                for key,addition in (('marginals',()),('paired',cuts)):
                    recorded = cases[key]
                    domain = DepthModel(center,rows,b,lower,hi,addition)
                    assert domain.model_hash==recorded['system_sha256']
                    A,c,lb,ub,cost,binary,wt = domain.rank_problem()
                    assert wt==(Fraction(7,20),Fraction(13,20)) and sum(binary)==216
                    assert model_digest(A,c,np.c_[lb,ub])==recorded['rank_system_sha256']
                    active = min(slacks(domain.exact_rows,true_delta))
                    covered = min(slacks(domain.exact_rows,known_delta))
                    assert min(active,covered)>=0
                    assert abs(float(known_p95)-recorded['known_physical_attained_upper_nm'])<TOL
                    blob = run/recorded['certificate']
                    assert digest(blob)==recorded['certificate_sha256']
                    with np.load(blob,allow_pickle=False) as content:
                        v = dual_value(A,c,lb,ub,content['lp_dual_index'],content['lp_dual_multiplier'])
                        raw = content['numerical_rank_solution']
                        w,p95,step = replay_witness(domain,center,raw,recorded['certified_only_in_depth_relaxation'])
                    assert recorded['solver_status'] in (0,1) and recorded['continuous_lp_status']==0
                    assert v==decode(recorded['exact_lp_lower_nm'])<=p95
                    numeric = float(cost@raw)
                    assert abs(numeric-recorded['numeric_mip_objective_nm'])<TOL
                    assert abs(float(p95)-numeric)<TOL
                    prior_low = proof['certified_p95_lower_nm']
                    assert max(prior_low,below(v))==recorded['replayed_full_model_lower_nm']==prior_low
                    assert not recorded['strict_positive_certified']
                    cuts_out = 0
                    if key=='marginals':
                        x0 = w
                    else:
                        rejected = slacks(cuts,x0)
                        cuts_out = sum(s<0 for s in rejected)
                        assert cuts_out==recorded['marginal_witness_pair_constraints_violated']
                        assert float(-min(rejected))==recorded['maximum_marginal_witness_pair_violation_nm']
                    lp_count += 1
                    results[layout][mode][key] = {
                        'cut_exclusions_of_marginal_witness':cuts_out,'negative_exact_depth_relaxation_p95_nm':float(p95),
                        'exact_continuous_rank_lower_nm':float(v),'separation_above_prior_lower_nm':float(p95-rat(prior_low)),
                        'solver_status':recorded['solver_status'],'numeric_mip_lower_nm':recorded['numeric_mip_lower_nm'],
                        'rank_seconds':recorded['rank_seconds'],'repair_fraction':float(step),
                        'minimum_R75_witness_slack_nm':float(covered),
                        'certified_physical_minimum_bracket_nm':[prior_low,recorded['known_physical_attained_upper_nm']],
                    }
    assert lp_count==8 and result['first_fold_outer_nm']==r77['first_fold_outer_nm']
    return {'results_sha256':RESULT_SHA,'program_sha256':result['program_sha256'],'verifier_sha256':digest(Path(__file__)),
            'protocol_sha256':result['protocol_sha256'],'theory_sha256':result['theory_sha256'],
            'checkpoint_sha256':result['checkpoint_sha256'],'source_archive_sha256':result['raw_data_sha256'],
            'original_readouts':result['original_readouts'],'first_fold_outer_nm':result['first_fold_outer_nm'],
            'exact_rank_LP_duals_checked':lp_count,'exact_negative_depth_witnesses_checked':lp_count,
            **verify_acquisition_units(root),'methods':results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    result = verify(args.run,args.archive)
    atomic_json(args.output,result)
    print(json.dumps({'checked':result['exact_rank_LP_duals_checked'],'methods':result['methods']}))


if __name__=='__main__':
    main()
