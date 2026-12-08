"""Bound a fixed AFM calibration budget by covering archived omission witnesses."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import QUOTAS, TOTAL_BUDGET, ZERO
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


def vertices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def graph(ids,singles,pairs,q):
    """An edge of the complement allows both endpoints to remain uncalibrated."""
    keep = {i:p for p,i in enumerate(ids) if singles[i]<q}
    available = sum(1<<p for p in keep.values())
    adjacency = [0]*len(ids)
    for (i,j),gain in pairs.items():
        if gain<q and i in keep and j in keep:
            a,b = keep[i],keep[j]
            adjacency[a] |= 1<<b
            adjacency[b] |= 1<<a
    return available,adjacency


def color_classes(adjacency,mask):
    groups = []
    while mask:
        group = 0
        options = mask
        while options:
            bit = options & -options
            i = bit.bit_length()-1
            group |= bit
            options &= ~(adjacency[i]|bit)
        groups.append(group)
        mask ^= group
    return groups


def clique_decision(adjacency,available,need):
    nodes = []
    rejected = {}
    visits = 0

    def reject(mask,size,reason,**evidence):
        i = len(nodes)
        nodes.append({'mask':mask,'need':size,'reason':reason,**evidence})
        rejected[mask,size] = i
        return None,i

    def search(mask,size):
        nonlocal visits
        visits += 1
        if size == 0:
            return 0,None
        if mask.bit_count()<size:
            return reject(mask,size,'cardinality')
        if size == 1:
            return mask & -mask,None
        if (mask,size) in rejected:
            return None,rejected[mask,size]
        classes = color_classes(adjacency,mask)
        if len(classes)<size:
            return reject(mask,size,'coloring',classes=classes)
        v = min(vertices(mask),key=lambda i:((adjacency[i]&mask).bit_count(),i))
        include,left = search(mask&adjacency[v],size-1)
        if include is not None:
            return include|(1<<v),None
        exclude,right = search(mask^(1<<v),size)
        if exclude is not None:
            return exclude,None
        return reject(mask,size,'branch',vertex=v,include=left,exclude=right)

    found,root = search(available,need)
    return {'omitted_mask':found,'proof_root':root,'proof_nodes':nodes if found is None else [],'nodes_visited':visits}


def replay(adjacency,available,need,decision):
    if decision['omitted_mask'] is not None:
        mask = decision['omitted_mask']
        assert mask.bit_count()==need and mask&available==mask
        assert all((mask^(1<<i))&adjacency[i]==mask^(1<<i) for i in vertices(mask))
        assert decision['proof_root'] is None and not decision['proof_nodes']
        return
    board = decision['proof_nodes']
    assert board and decision['proof_root']==len(board)-1
    assert (board[-1]['mask'],board[-1]['need'])==(available,need)
    for j,row in enumerate(board):
        mask,size = row['mask'],row['need']
        assert mask&available==mask and size>0
        reason = row['reason']
        if reason=='cardinality':
            assert mask.bit_count()<size
        elif reason=='coloring':
            groups = row['classes']
            assert len(groups)<size
            seen = 0
            for g in groups:
                assert g and not seen&g and g&mask==g and all(not adjacency[i]&g for i in vertices(g))
                seen |= g
            assert seen==mask
        else:
            assert reason=='branch'
            i = row['vertex']
            assert mask&(1<<i)
            for tag,expected in (('include',(mask&adjacency[i],size-1)),('exclude',(mask^(1<<i),size))):
                k = row[tag]
                assert 0<=k<j and (board[k]['mask'],board[k]['need'])==expected


def check_cover(ids,singles,pairs,q,mask,quota):
    omitted = {ids[j] for j in vertices(mask)}
    selected = set(ids)-omitted
    assert len(selected)==quota and all(singles[i]<q for i in omitted)
    assert all(v<q or i in selected or j in selected for (i,j),v in pairs.items())
    return {'omitted_original_centers':sorted(omitted),'selected_original_centers':sorted(selected)}


def maximize_gate(ids,singles,pairs,quota,baseline):
    levels = sorted({*singles.values(),*pairs.values()})
    lo,hi = bisect_left(levels,baseline),len(levels)
    assert lo<hi and levels[lo]==baseline
    need = len(ids)-quota
    trace = []

    def check(i):
        level = levels[i]
        available,adjacency = graph(ids,singles,pairs,level)
        trial = clique_decision(adjacency,available,need)
        replay(adjacency,available,need,trial)
        possible = trial['omitted_mask'] is not None
        trace.append({'level_rank':i,'level_exact':encode_step(level),'forced_singletons':len(ids)-available.bit_count(),
                      'nodes_visited':trial['nodes_visited'],'cover_exists':possible})
        if possible:
            trial['cover'] = check_cover(ids,singles,pairs,level,trial['omitted_mask'],quota)
        return {'level_rank':i,'level_exact':encode_step(level),'available_mask':available,'adjacency_masks':adjacency,**trial}

    excluded = check(lo)
    assert excluded['omitted_mask'] is None
    next_cover = None
    while lo+1<hi:
        middle = (lo+hi)//2
        decision = check(middle)
        if decision['omitted_mask'] is not None:
            hi,next_cover = middle,decision
        else:
            lo,excluded = middle,decision
    assert next_cover is None or next_cover['level_rank']==lo+1
    return levels[lo],{'original_centers_in_track_order':ids,'quota':quota,'required_omitted_count':need,
                       'baseline_level_exact':encode_step(baseline),'number_of_witness_levels':len(levels),
                       'excluded':excluded,'next_cover':next_cover,'search_trace':trace}


def controls():
    triangle = [0,1,2]
    first,certificate = maximize_gate(triangle,{i:ZERO for i in triangle},
                                    {(0,1):Fraction(3),(0,2):Fraction(2),(1,2):Fraction(2)},1,ZERO)
    assert first==2 and decode(certificate['next_cover']['level_exact'])==3
    assert certificate['next_cover']['cover']['selected_original_centers'] in ([0],[1])
    square = [0,1,2,3]
    s = {i:ZERO for i in square}
    arcs = {ij:Fraction(2 if ij in ((0,1),(1,2),(2,3),(0,3)) else 0) for ij in combinations(square,2)}
    a,complement = graph(square,s,arcs,Fraction(2))
    test = clique_decision(complement,a,2)
    replay(complement,a,2,test)
    cover = check_cover(square,s,arcs,Fraction(2),test['omitted_mask'],2)
    assert cover['selected_original_centers'] in ([0,2],[1,3])
    cases = 0
    for n in range(1,5):
        edges = list(combinations(range(n),2))
        for key in range(1<<len(edges)):
            neighbor = [0]*n
            for j,(x,y) in enumerate(edges):
                if key&(1<<j):
                    neighbor[x] |= 1<<y
                    neighbor[y] |= 1<<x
            mask = (1<<n)-1
            for need in range(n+1):
                wanted = any(all(neighbor[i]&(1<<j) for i,j in combinations(sub,2))
                             for sub in combinations(range(n),need))
                out = clique_decision(neighbor,mask,need)
                replay(neighbor,mask,need,out)
                assert (out['omitted_mask'] is not None)==wanted
                cases += 1
    ring = [0,1,2,3,4]
    adj = [(1<<((i-1)%5))|(1<<((i+1)%5)) for i in ring]
    five = clique_decision(adj,31,3)
    replay(adj,31,3,five)
    assert five['omitted_mask'] is None and any(v['reason']=='branch' for v in five['proof_nodes'])
    return {'triangle_excluded_level_exact':encode_step(first),'triangle_next_cover':certificate['next_cover']['cover'],
            'four_cycle_cover':cover,'exhaustive_small_graph_decisions':cases,'five_cycle_tree_nodes':len(five['proof_nodes'])}


def update_radius(state,prior):
    lo,old = map(decode,prior['new_global_radius_interval_exact_nm'])
    new = []
    for rays in state['certificates'].values():
        loss = sum(decode(q['support_lower_exact']) for q in rays['tracks'].values())
        beta = decode(rays['margin_exact_nm'])/(decode(rays['drift_loss_exact'])+loss/decode(rays['norm_exact']))
        assert 0<beta<=decode(rays['R100_upper_exact_nm'])
        rays['global_upper_exact_nm'] = encode_step(beta)
        rays['global_upper_nm'] = float(beta)
        new.append(beta)
    hi = max(new)
    assert lo<=hi<=old
    state['prior_global_interval_nm'] = list(map(float,(lo,old)))
    state['new_global_interval_exact_nm'] = list(map(encode_step,(lo,hi)))
    state['new_global_interval_nm'] = list(map(float,(lo,hi)))
    state['strict_global_upper_reduction'] = hi<old
    state['upper_reduction_exact_nm'] = encode_step(old-hi)


def run(parent,out,state,prior):
    check = read_json(parent/'verification.json')
    assert check['pair_scores_replayed']==5108 and check['verification_status']=='completed'
    q99 = parent.parent/'round-99'
    p99 = audited_parent(q99,R99_SHA)
    case = next(x for x in p99['cases'] if x['design']=='restricted_dual_support')
    path = q99/case['joint_chord_proof']
    assert digest(path)==case['joint_chord_proof_sha256']==prior['source_R99_proof_sha256']
    old = read_json(path)
    ids = prior['original_reference_indices']
    assert ids==old['original_reference_indices'] and len(ids)==112
    state['original_reference_indices'] = ids
    state['unchanged_equal_coverage_radius_interval_nm'] = prior['unchanged_equal_coverage_radius_interval_nm']
    for name,certificate in prior['certificates'].items():
        data = {x:certificate[x] for x in ('norm_exact','drift_loss_exact','margin_exact_nm')}
        data['R100_upper_exact_nm'] = certificate['global_upper_exact_nm']
        data['tracks'] = {k:{'support_lower_exact':v['support_lower_exact']} for k,v in certificate['tracks'].items()}
        state['certificates'][name] = data
    update_radius(state,prior)
    atomic_json(out/'checkpoint.json',{**state,'stage':'sources_checked'})
    for name,certificate in prior['certificates'].items():
        for key,row in certificate['tracks'].items():
            file = parent/row['pair_proof']
            assert digest(file)==row['pair_proof_sha256']
            atlas = read_json(file)
            assert atlas['certificate_sha256']==old['certificates'][name]['source_certificate_sha256']
            track = atlas['original_reference_indices']
            previous99 = old['certificates'][name]['tracks'][key]
            assert track==previous99['reference_indices'] and len(track)==(55,51)[int(key)]
            eligible = track[1:-1]
            singles = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
            pairs = {}
            for p in atlas['pairs']:
                i,j = p['original_centers']
                value = decode(p['joint_gain_exact'])
                assert i<j and (i,j) not in pairs and value>=max(singles[i],singles[j])
                pairs[i,j] = value
            quota = QUOTAS[int(key)]
            assert set(singles)==set(eligible) and len(pairs)==row['pair_count']
            assert len(pairs)==len(eligible)*(len(eligible)-1)//2 and row['groups']>quota==atlas['quota']
            level = decode(atlas['packing_gain_exact'])
            best,proof = maximize_gate(eligible,singles,pairs,quota,level)
            full = decode(atlas['base_loss_exact'])
            assert full+level==decode(row['support_lower_exact']) and best>=level
            assert full+best<=decode(previous99['global_support_interval_exact'][1])
            file_new = out/f'{name}-track-{key}-cover-proof.json'
            atomic_json(file_new,{'R100_atlas_sha256':digest(file),'certificate_sha256':atlas['certificate_sha256'],
                                  'track':key,'pairs_reused':len(pairs),**proof})
            state['certificates'][name]['tracks'][key] = {'support_lower_exact':encode_step(full+best),
                'R100_support_lower':float(full+level),'cover_support_lower':float(full+best),'strict_track_gain':best>level,
                'pair_witnesses':len(pairs),'cover_proof':file_new.name,'cover_proof_sha256':digest(file_new),
                'proof_DAG_nodes':len(proof['excluded']['proof_nodes']),'decision_calls':len(proof['search_trace']),
                'has_adjacent_cover':proof['next_cover'] is not None}
            update_radius(state,prior)
            atomic_json(out/'checkpoint.json',{**state,'stage':'track_complete'})
    assert sum(q['pair_witnesses'] for cert in state['certificates'].values() for q in cert['tracks'].values())==5108
    print(json.dumps({'R100_interval_nm':state['prior_global_interval_nm'],'cover_interval_nm':state['new_global_interval_nm'],
                      'strict_global_upper_reduction':state['strict_global_upper_reduction']}),flush=True)


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    parent,out = args.parent,args.output
    old = audited_parent(parent,R100_SHA)
    assert old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keys = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in keys}
    state.update(parent_R100_result_sha256=R100_SHA,parent_R100_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,main_LP_reoptimizations=0,new_error_witnesses=0,certificates={})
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
