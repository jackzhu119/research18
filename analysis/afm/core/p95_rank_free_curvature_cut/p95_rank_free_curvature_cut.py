"""Use fixed-rank support certificates as order-independent depth restrictions."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_curvature import INNER_SECONDS
from p95_global_fast_row_rank_support import (FixedReadings, R62_SHA, R73_SHA, R75_SHA, R76_SHA, R78_SHA, R79_SHA,
    ReadoutOuter, SharedRaster, WEIGHTS, case_inputs, fixed_rank_problem, model_digest, old_residual, rat,
    read_model_inputs, time_limit)
from p95_pair_cut_full_rank import (DepthModel, INTERIOR_SECONDS, LP_SECONDS, RANK_SECONDS, pair_cuts, quantile,
    slacks, solve)
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_exact_segment import decode, encode_step
from verify_global_fast_row_rank_support import RESULT_SHA as R81_SHA


def residual_of_rank_rows(A,b,center,raw_width,groups,indices,multipliers):
    assert len(indices)==len(multipliers) and np.all(np.diff(indices)>0)
    assert np.all((indices>=0)&(indices<A.shape[0])) and np.all(multipliers<0)
    signed = dict(zip(map(int,indices),map(rat,multipliers),strict=True))
    i = A.shape[0]-sum(map(len,groups))
    rows = []
    for k,group in enumerate(groups):
        values = {}
        for j in group:
            a,z = A.indptr[i:i+2]
            seen = dict(zip(A.indices[a:z].tolist(),A.data[a:z].tolist(),strict=True))
            assert seen=={raw_width+j:1.,A.shape[1]-2+k:-1.} and b[i]==-center[j]
            v = -signed.get(i,Fraction(0))
            if v:
                values[j] = v
            i += 1
        rows.append(values)
    assert i==A.shape[0]
    return rows


def normalize(weights,target,rank_lower,rank_upper,depth_lower,depth_upper,bound):
    n = len(depth_lower)
    raw = [Fraction(0)]*n
    norm = raw.copy()
    masses = [sum(g.values()) for g in weights]
    remainder = Fraction(0)
    layers = []
    for g,v,m,lo,hi in zip(weights,target,masses,rank_lower,rank_upper,strict=True):
        assert m>0 and all(t>0 for t in g.values())
        q = v-m
        remainder += q*(lo if q>=0 else hi)
        layer = {j:v*a/m for j,a in g.items()}
        for j,a in g.items():
            raw[j] += a
            norm[j] += layer[j]
        layers.append(layer)
    assert sum(norm)==sum(target)==1
    adjustment = sum((a-b)*(l if a>=b else u) for a,b,l,u in zip(norm,raw,depth_lower,depth_upper,strict=True))
    return norm,layers,masses,remainder,adjustment,bound-remainder+adjustment


def weighted(row,values):
    return sum(v*values[i] for i,v in row.items())


def controls():
    g = [{0:Fraction(34,100)},{1:Fraction(66,100)}]
    l = [Fraction(-1)]*2
    h = [Fraction(1)]*2
    q,layers,masses,rest,loss,c = normalize(g,WEIGHTS,l,h,l,h,Fraction(21,200))
    assert q==list(WEIGHTS) and rest==loss==-Fraction(1,50) and c==Fraction(21,200)
    assert masses==[Fraction(17,50),Fraction(33,50)]
    alternative = [Fraction(1,10),Fraction(-2),Fraction(-2)]
    assert quantile(alternative)==-Fraction(11,100)
    assert max(alternative[:2])==max(alternative)==Fraction(1,10)
    return {'rank_mass_remainder':encode_step(rest),'normalization_support_cost':encode_step(loss),
            'corrected_depth_support':encode_step(c), 'positive_fixed_group_toy':.1,'negative_original_toy_P95':-.11}


def ranking_diagnostic(delta,center,layers,original_groups):
    heights = [rat(c)+d for c,d in zip(center,delta,strict=True)]
    order = sorted(range(len(heights)),key=lambda k:(heights[k],k))
    sets = [order[:102],order[:103]]
    missed = []
    overlap = []
    for ids,active,g in zip(sets,original_groups,layers,strict=True):
        avail = set(ids)
        overlap.append(len(set(active)-avail))
        missed.append(sum(v for k,v in g.items() if k not in avail))
    fixed = [max(heights[i] for i in j) for j in original_groups]
    P = quantile(heights)
    F = sum(w*t for w,t in zip(WEIGHTS,fixed,strict=True))
    assert P<=F
    return {'largest_indices_excluded_by_rank':[order[102:],order[103:]],
            'swapped_low_side_indices':overlap,'cut_weight_outside_new_groups_exact':list(map(encode_step,missed)),
            'original_P95_nm':float(P),'R79_fixed_group_value_nm':float(F)}


def case_cuts(root,shared,domain,groups,raw,rhs,r79,r81):
    A,b,lo,hi = fixed_rank_problem(shared,raw,rhs,domain,groups)
    assert model_digest(A,b,np.c_[lo,hi])==r79['system_sha256']
    source = root/'round-79'/r79['certificate']
    assert digest(source)==r79['certificate_sha256']==r81['r79_R80_source_sha256'][0]
    with np.load(source,allow_pickle=False) as arc:
        q = arc['dual_row_index']
        lm = arc['dual_multiplier']
        residual,L = old_residual(A,b,lo,hi,q,lm)
        groups_mu = residual_of_rank_rows(A,b,domain.center,shared.raw_width,groups,q,lm)
    assert L==decode(r79['rational_group_lower_nm'])
    r = [w-sum(g.values()) for w,g in zip(WEIGHTS,groups_mu,strict=True)]
    assert r==residual[-2:]
    absolute_lower = [rat(c)+rat(l) for c,l in zip(domain.center,domain.lo,strict=True)]
    absolute_upper = [rat(c)+rat(h) for c,h in zip(domain.center,domain.hi,strict=True)]
    results = {}
    fast = decode(r81['combined_fixed_group_lower_exact_nm'])
    assert fast>0>L
    for label,v in (('box',L),('fast_curvature',fast)):
        weight,layers,masses,rest,loss,k = normalize(groups_mu,WEIGHTS,list(map(rat,lo[-2:])),list(map(rat,hi[-2:])),
                                                   absolute_lower,absolute_upper,v)
        coeff = {j:w for j,w in enumerate(weight) if w}
        center = weighted(coeff,list(map(rat,domain.center)))
        cut = (tuple((i,-w) for i,w in coeff.items()),center-k)
        if label=='fast_curvature':
            assert k>0 and all(g.keys()<=set(s) for g,s in zip(layers,groups,strict=True))
        record = {'normalized_depth_weights_exact':[[j,*encode_step(w)] for j,w in coeff.items()],
                  'original_rank_group_masses_exact':list(map(encode_step,masses)),
                  'rank_RHS_box_support_removed_exact_nm':encode_step(rest),'normalization_box_change_exact_nm':encode_step(loss),
                  'unconditional_depth_lower_exact_nm':encode_step(k),'unconditional_depth_lower_nm':float(k),
                  'centered_upper_bound_exact_nm':encode_step(cut[1]),'source_R79_dual_sha256':digest(source)}
        results[label] = cut,layers,record
    assert results['fast_curvature'][0][0]==results['box'][0][0]
    assert results['box'][0][1]-results['fast_curvature'][0][1]==fast-L
    return results


def run(parent,r81,output,base):
    root = parent.parent
    r79 = checked_result(root/'round-79',R79_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    r76 = checked_result(root/'round-76',R76_SHA)
    r75 = checked_result(root/'round-75',R75_SHA)
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    shared = SharedRaster(ReadoutOuter(fixed,r75['methods']))
    center,truth,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    np.testing.assert_array_equal(center,shared.center)
    seed = tuple(rat(v)-rat(c) for v,c in zip(truth,center,strict=True))
    f = root/'round-75'/r75['postrepair_witness_file']
    assert digest(f)==r75['postrepair_witness_sha256']
    results = {}
    atomic_json(output/'checkpoint.json',{**base,'stage':'shape','cases':results})
    with np.load(f,allow_pickle=False) as native:
        for layout,modes in r81['cases'].items():
            results[layout] = {}
            P,b,_,_ = frame[layout]
            for mode,item in modes.items():
                dom,groups,old_value,raw,rhs = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
                old = r79['cases'][layout][mode]
                assert list(groups)==item['fixed_groups']==old['fixed_groups']
                expected = parent/item['certificate']
                assert digest(expected)==item['certificate_sha256'] and item['strictly_positive_fixed_groups']
                cut_rows = case_cuts(root,shared,dom,groups,raw,rhs,old,item)
                previous = r78['cases'][layout][mode]['paired']['certified_only_in_depth_relaxation']
                outer_position = tuple(map(decode,previous['delta_depths_exact_nm']))
                assert quantile([rat(c)+v for c,v in zip(center,outer_position,strict=True)])==old_value<0
                registered = native[f'{layout}_any_allowed_new_error_{mode}_depths_nm'].reshape(2,len(center))[1]
                whole_min,attained = item['inherited_whole_model_bracket_nm']
                assert abs(float(quantile(list(map(rat,registered))))-attained)<TOL
                actual = tuple(rat(v)-rat(c) for v,c in zip(registered,center,strict=True))
                results[layout][mode] = {}
                for name,(cut,layer,record) in cut_rows.items():
                    pre = pair_cuts(r77['cases'][layout][mode],center)
                    trial = DepthModel(center,P,b,dom.lo,dom.hi,pre+[cut])
                    assert min(slacks(trial.exact_rows,actual))>=0
                    assert min(slacks(trial.exact_rows,seed))>=0
                    record['R75_cut_slack_nm'] = float(slacks([cut],actual)[0])
                    record['original_R78_cut_slack_nm'] = float(slacks([cut],outer_position)[0])
                    record['R78_original_feasible_P95_nm'] = float(old_value)
                    target = output/f'{layout}-{mode}-{name}-rank.npz'
                    result,witness = solve(trial,seed,whole_min,attained,target)
                    result['order_of_ranks'] = None if witness is None else ranking_diagnostic(witness,center,layer,groups)
                    results[layout][mode][name] = {'cut':record,'rank':result}
                    atomic_json(output/'checkpoint.json',{**base,'stage':'case_completed','cases':results})
                    print(json.dumps({'layout':layout,'calibration':mode,'method':name,
                                      'solver_status':result['solver_status'],
                                      'physical_lower_nm':result['replayed_full_model_lower_nm'],
                                      'exact_outer_witness_nm':None if witness is None else result['order_of_ranks']['original_P95_nm']}),flush=True)
    return {'cases':results}


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    result = checked_result(args.parent,R81_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    review = args.parent/'verification.json'
    assert receipt['results_sha256']==R81_SHA and receipt['verification_sha256']==digest(review)
    assert json.loads(review.read_text())['exact_physical_row_replays']==1024
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R81_SHA,'parent_verification_sha256':receipt['verification_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'raw_data_sha256':result['raw_data_sha256'],'original_readouts':result['original_readouts'],
            'first_fold_outer_nm':result['first_fold_outer_nm'],'new_real_acquisitions':0,
            'full_second_fold_size':108,'fixed_budget_seconds':INNER_SECONDS,'mip_seconds_per_model':RANK_SECONDS,
            'lp_seconds_per_model':LP_SECONDS,'interior_seconds_per_model':INTERIOR_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls','cases':{}})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,INNER_SECONDS-(time.monotonic()-start)))
    try:
        out = run(args.parent,result,args.output,base)
        state = 'completed'
    except TimeoutError:
        out = {'cases':json.loads((args.output/'checkpoint.json').read_text())['cases']}
        state = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**out,'certification_status':state,
                'checkpoint_sha256':digest(args.output/'checkpoint.json'),'elapsed_seconds':time.monotonic()-start})


if __name__=='__main__':
    main()
