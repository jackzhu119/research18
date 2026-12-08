"""Certify a global calibration-budget bound using disjoint omission witnesses."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time
from typing import NamedTuple

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import ONE, QUOTAS, TOTAL_BUDGET, ZERO, dot, lp_rows, read_sources, support
from p95_shared_raw_rank_patterns import model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


class Pair(NamedTuple):
    gain: Fraction
    first: Fraction
    second: Fraction
    path: str
    limiting_row: int | None


def response(terms,u):
    return sum((q*u[i] for i,q in terms),ZERO)


def green(t,x):
    return min(t,x)*(1-max(t,x))


def paired(slack,x,y,first,second):
    rate_sum, rate_a, rate_b = None,None,None
    for i,(d,a,b) in enumerate(zip(slack,x,y,strict=True)):
        both = a+b
        if both > 0:
            candidate = (d/both,i)
            rate_sum = candidate if rate_sum is None else min(rate_sum,candidate)
        if b > 0:
            candidate = ((d-a)/b,i)
            rate_b = candidate if rate_b is None else min(rate_b,candidate)
        if a > 0:
            candidate = ((d-b)/a,i)
            rate_a = candidate if rate_a is None else min(rate_a,candidate)
    choices = [Pair(first,ONE,ZERO,'first_only',None),Pair(second,ZERO,ONE,'second_only',None)]
    if rate_sum is not None:
        s,i = rate_sum
        choices.append(Pair(s*(first+second),s,s,'equal',i))
    if rate_b is not None:
        s,i = rate_b
        choices.append(Pair(first+s*second,ONE,s,'hold_first',i))
    if rate_a is not None:
        s,i = rate_a
        choices.append(Pair(s*first+second,s,ONE,'hold_second',i))
    assert all(z.first >= 0 and z.second >= 0 for z in choices)
    return max(choices,key=lambda z:z.gain)


def matching(left,right,pairs,gate):
    adjacency = {i:[j for j in right if pairs[tuple(sorted((i,j)))].gain >= gate] for i in left}
    mate = {}

    def augment(i,seen):
        for j in adjacency[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in mate or augment(mate[j],seen):
                mate[j] = i
                return True
        return False

    for i in left:
        augment(i,set())
    return sorted(tuple(sorted((i,j))) for j,i in mate.items())


def packing(indices,delta,pairs,gate):
    fixed = {(i,) for i in indices if delta[i] >= gate}
    used = {i for i, in fixed}
    half = len(indices)//2
    partitions = [('alternating',indices[::2],indices[1::2]),('halves',indices[:half],indices[half:])]
    attempts = []
    for name,a,b in partitions:
        joins = matching([i for i in a if i not in used],[i for i in b if i not in used],pairs,gate)
        attempts.append((name,sorted(fixed)+joins))
    return max(attempts,key=lambda z:len(z[1]))


def threshold(indices,delta,pairs,quota):
    baseline = sorted(delta.values(),reverse=True)[quota]
    levels = sorted({baseline}|{v.gain for v in pairs.values() if v.gain >= baseline}|{v for v in delta.values() if v >= baseline})
    lo,hi = 0,len(levels)
    while lo+1 < hi:
        middle = (lo+hi)//2
        if len(packing(indices,delta,pairs,levels[middle])[1]) > quota:
            lo = middle
        else:
            hi = middle
    level = levels[lo]
    name,groups = packing(indices,delta,pairs,level)
    assert len(groups) > quota and len({i for g in groups for i in g}) == sum(map(len,groups))
    assert all((delta[g[0]] if len(g) == 1 else pairs[g].gain) >= level for g in groups)
    upper = levels[hi] if hi < len(levels) else None
    return baseline,level,name,groups,upper


def score_track(t,indices,a,u,quota,archived=None):
    n = len(t)
    assert t[0] == u[0] == u[-1] == 0 and t[-1] == 1
    assert len(indices) == len(set(indices)) == len(a) == len(u) == n
    assert 0 <= quota < n-2
    rows = [('point',j,sg,((j,Fraction(sg)),),4*x*(1-x)) for j,x in enumerate(t) for sg in (1,-1)]
    rows.extend(lp_rows(t,range(1,n-1)))
    shared = [row for row in rows if row[0] != 'chord']
    slack = [b-response(terms,u) for _,_,_,terms,b in shared]
    assert all(response(terms,u) <= b for _,_,_,terms,b in rows)
    interior = indices[1:-1]
    vectors = {}
    changes = {}
    gain = {}
    step = {}
    for j,i in enumerate(interior,1):
        direction = [green(x,t[j]) for x in t]
        sign = dot(a,direction)
        direction = [(-v if sign > 0 else v) for v in direction]
        v = [response(terms,direction) for _,_,_,terms,_ in shared]
        s = min((d/q for d,q in zip(slack,v,strict=True) if q > 0),default=ZERO) if sign else ZERO
        step[i] = s
        vectors[i] = [s*x for x in direction]
        changes[i] = [s*y for y in v]
        gain[i] = s*abs(sign)
        if archived is not None:
            release = archived[str(i)]
            assert sign == decode(release['kernel_value_exact']) and s == decode(release['release_step_exact'])
            assert gain[i] == decode(release['loss_increment_exact']) and indices[j-1:j+2] == release['adjacent_reference_indices']
    pairs = {tuple(sorted((i,j))):paired(slack,changes[min(i,j)],changes[max(i,j)],gain[min(i,j)],gain[max(i,j)])
             for i,j in combinations(interior,2)}
    assert all(edge.gain >= max(gain[i],gain[j]) for (i,j),edge in pairs.items())
    old,level,name,groups,next_level = threshold(interior,gain,pairs,quota)
    witnesses = []
    for group in groups:
        i = group[0]
        if len(group) == 1:
            witness = [x+y for x,y in zip(u,vectors[i],strict=True)]
            total = gain[i]
        else:
            z = pairs[group]
            j = group[1]
            witness = [x+z.first*v+z.second*w for x,v,w in zip(u,vectors[i],vectors[j],strict=True)]
            total = z.gain
            if z.limiting_row is not None:
                assert z.first*changes[i][z.limiting_row]+z.second*changes[j][z.limiting_row] == slack[z.limiting_row]
        assert witness[0] == witness[-1] == 0 and -dot(a,witness)+dot(a,u) == total >= level
        assert all(response(terms,witness) <= cap for family,j,_,terms,cap in rows
                   if family != 'chord' or indices[j] not in group)
        witnesses.append({'omitted_original_centers':list(group),'gain_exact':encode_step(total),
                          'error_values_exact':list(map(encode_step,witness))})
    return {'original_reference_indices':indices,'quota':quota,
            'baseline_gain_exact':encode_step(old),'packing_gain_exact':encode_step(level),
            'next_tested_gain_without_packing_exact':None if next_level is None else encode_step(next_level),
            'partition':name,'retained_original_geometry':len(interior),'selected_packing':witnesses,
            'single_release_steps_exact':{str(i):encode_step(step[i]) for i in interior},
            'single_release_gains_exact':{str(i):encode_step(gain[i]) for i in interior},
            'pairs':[{'original_centers':[i,j],'convex_gain_exact':encode_step(max(gain[i],gain[j])),
                      'joint_gain_exact':encode_step(v.gain),'steps_exact':list(map(encode_step,(v.first,v.second))),
                      'path':v.path,'limiting_raw_box_or_edge_index':v.limiting_row} for (i,j),v in pairs.items()],
            'base_loss_exact':encode_step(-dot(a,u)),'shared_signed_rows':len(shared)}


def controls():
    shared = paired([ONE],[ONE],[ONE],ONE,ONE)
    cancel = paired([ONE]*4,[ONE,-ONE,ONE,ZERO],[-ONE,ONE,ZERO,ONE],ONE,ONE)
    assert shared.gain == 1 and cancel.gain == 2
    nodes = [1,2,3,4]
    units = {i:ONE for i in nodes}
    def example(edges):
        return {ij:Pair(Fraction(2 if ij in edges else 1),ONE,ZERO,'toy',None) for ij in combinations(nodes,2)}
    x = threshold(nodes,units,example({(1,2),(3,4)}),1)
    y = threshold(nodes,units,example({(1,2),(1,3)}),1)
    assert x[1] == 2 and len(x[3]) == 2 and y[1] == 1
    t = [ZERO,Fraction(1,6),Fraction(1,3),Fraction(2,3),Fraction(5,6),ONE]
    a = [ZERO,ONE,-ONE,ONE,-ONE,ZERO]
    jumps = []
    for j in range(1,len(t)-1):
        k = sum(w*green(x,t[j]) for w,x in zip(a,t,strict=True))
        jumps.append(4*(t[j+1]-t[j-1])*(1 if k > 0 else -1 if k < 0 else 0))
    u = [-sum(q*green(x,y0) for q,y0 in zip(jumps,t[1:-1],strict=True)) for x in t]
    trial = score_track(t,list(range(len(t))),a,u,1)
    no_chord_upper = sum(4*x*(1-x)*abs(w) for w,x in zip(a,t,strict=True))
    hands = [support(t,a,(j,),u,no_chord_upper)[:2] for j in range(1,len(t)-1)]
    low,high = map(min,zip(*hands,strict=True))
    certified = decode(trial['base_loss_exact'])+decode(trial['packing_gain_exact'])
    assert high-low <= Fraction(1,10**9) and certified <= high
    return {'overlapping_box_gain_exact':encode_step(shared.gain),'opposed_box_gain_exact':encode_step(cancel.gain),
            'disjoint_groups_gain_exact':encode_step(x[1]),'shared_index_gain_exact':encode_step(y[1]),
            'exhaustive_toy_subsets':len(hands),'toy_parameters_exact':list(map(encode_step,t)),
            'toy_minimum_loss_interval_exact':list(map(encode_step,(low,high))),
            'toy_packing_loss_lower_exact':encode_step(certified)}


def report(state,layout):
    attained = decode(layout['radius_intervals_exact_nm']['global'][0])
    previous = decode(layout['radius_intervals_exact_nm']['global'][1])
    upper = []
    for data in state['certificates'].values():
        prior = decode(data['prior_global_upper_exact_nm'])
        norm = decode(data['norm_exact'])
        spare = decode(data['margin_exact_nm'])
        extra = decode(data['drift_loss_exact'])
        cost = sum(decode(track['support_lower_exact']) for track in data['tracks'].values())
        u = spare / (extra+cost/norm)
        assert 0 < u <= prior
        data['global_upper_exact_nm'] = encode_step(u)
        data['global_upper_nm'] = float(u)
        upper.append(u)
    refined = max(upper)
    assert attained <= refined <= previous
    state['prior_global_radius_interval_nm'] = list(map(float,(attained,previous)))
    state['new_global_radius_interval_nm'] = list(map(float,(attained,refined)))
    state['new_global_radius_interval_exact_nm'] = list(map(encode_step,(attained,refined)))
    state['strict_reduction_in_global_upper_bound'] = refined < previous


def run(parent,out,state,previous):
    root = parent.parent
    layout = next(c for c in previous['cases'] if c['design'] == 'restricted_dual_support')
    proof = parent/layout['joint_chord_proof']
    assert digest(proof) == layout['joint_chord_proof_sha256']
    old = read_json(proof)
    p88 = root/'round-88'
    stock,A,b,_,_,_,score,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert score == decode(previous['target_P95_exact_nm']) < 0
    assert model_digest(A,b,stock.caps) == old['R90_original_224_row_sha256'] == r90['parent_224_raw_system_sha256']
    profiles,ends = exact_profiles(stock.model.coords)
    earlier = [audited_parent(root/f'round-{n}',h)
               for n,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omission),seals = read_sources(earlier,root,layout['design'])
    refs = old['original_reference_indices']
    assert seals == old['source_proof_sha256_93_95_96_97'] and len(refs) == 112
    assert all(p['original_reference_indices'] == refs for p in (raw,slope,chord,omission)) and set((*ends,*ANCHORS,PEAK)) <= set(refs)
    state['source_R99_proof_sha256'] = digest(proof)
    state['original_reference_indices'] = refs
    state['source_proof_sha256_93_95_96_97'] = seals
    state['unchanged_equal_coverage_radius_interval_nm'] = next(c for c in previous['cases'] if c['design']=='nested_equal_coverage')['radius_intervals_nm']['global']
    for name,origin in raw['certificates'].items():
        d = chord['certificates'][name]
        assert origin['source_certificate_sha256'] == d['source_certificate_sha256'] == old['certificates'][name]['source_certificate_sha256']
        L = decode(origin['nominal_distance_lower_exact_nm'])
        norm = decode(origin['direction_l1_exact'])
        extra = decode(d['theta_expansion_loss_exact'])+decode(d['outward_rounding_loss_exact'])
        prior = old['certificates'][name]
        cost = {tag:{'support_lower_exact':row['global_support_interval_exact'][0]} for tag,row in prior['tracks'].items()}
        state['certificates'][name] = {'norm_exact':encode_step(norm),'margin_exact_nm':encode_step(L+score),
                                       'drift_loss_exact':encode_step(extra),'prior_global_upper_exact_nm':prior['radius_intervals_exact_nm']['global'][1],
                                       'tracks':cost}
    report(state,layout)
    atomic_json(out/'checkpoint.json',{**state,'stage':'geometry_checked'})
    for name,origin in raw['certificates'].items():
        d = chord['certificates'][name]
        o = omission['certificates'][name]['single_omissions']
        u = {i:decode(y) for i,*y in d['adverse_reference_error_per_nm']}
        assert refs == list(u) == [row['index'] for row in origin['reference_rows']]
        items = {k:[] for k in TRACKS}
        for row in origin['reference_rows']:
            i = row['index']
            k,t,f = profiles[i]
            assert k == row['track'] and f == decode(row['profile'])
            a,b = (decode(row[v]) for v in ('q_plus','q_minus'))
            assert a <= 0 and b <= 0
            if k in items:
                items[k].append((t,i,a-b,u[i]))
            else:
                assert i in ANCHORS and u[i] == 0
        for k in TRACKS:
            tag = str(k)
            t,idx,w,values = map(list,zip(*sorted(items[k]),strict=True))
            assert len(idx) == (55,51)[k]
            z = score_track(t,idx,w,values,QUOTAS[k],o)
            full = decode(z['base_loss_exact'])
            p0,p1 = (full+decode(z[q]) for q in ('baseline_gain_exact','packing_gain_exact'))
            assert full == decode(d['tracks'][tag]['chord_loss_exact']) and p0 <= p1
            prior = old['certificates'][name]['tracks'][tag]
            lo,hi = map(decode,prior['global_support_interval_exact'])
            assert lo == p0 and p1 <= hi
            artifact = out/f'{name}-track-{tag}-pair-proof.json'
            atomic_json(artifact,{'certificate_sha256':origin['source_certificate_sha256'],'track':tag,**z})
            state['certificates'][name]['tracks'][tag] = {'support_lower_exact':encode_step(p1),'pair_proof':artifact.name,
                'pair_proof_sha256':digest(artifact),'pair_count':len(z['pairs']),'groups':len(z['selected_packing']),
                'paired_groups':sum(len(v['omitted_original_centers']) == 2 for v in z['selected_packing']),
                'old_support_lower':float(p0),'new_support_lower':float(p1)}
            report(state,layout)
            atomic_json(out/'checkpoint.json',{**state,'stage':'track_complete'})
    print(json.dumps({'interval_nm':state['new_global_radius_interval_nm'],
                      'strict_reduction':state['strict_reduction_in_global_upper_bound']}),flush=True)


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    parent,out = args.parent,args.output
    old = audited_parent(parent,R99_SHA)
    assert old['raw_data_sha256'] == RAW_SHA and old['new_real_acquisitions'] == 0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keys = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in keys}
    state.update(parent_R99_result_sha256=R99_SHA,parent_R99_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,main_LP_reoptimizations=0,certificates={})
    ck = out/'checkpoint.json'
    atomic_json(ck,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        state['controls'] = controls()
        atomic_json(ck,{**state,'stage':'controls'})
        run(parent,out,state,old)
        status = 'completed'
    except TimeoutError:
        state = read_json(ck)
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(out/'results.json',{**state,'certification_status':status,
                                    'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(ck)})


if __name__ == '__main__':
    main()
