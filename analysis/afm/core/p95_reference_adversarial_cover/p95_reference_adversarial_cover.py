"""Separate full reference-error witnesses at a fixed certificate-radius midpoint."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import LP_SECONDS, ONE, QUOTAS, TOTAL_BUDGET, ZERO, dot, lp_rows, read_sources, support
from p95_reference_omission_vertex_cover import check_cover, clique_decision, graph, replay, vertices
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
from verify_reference_omission_vertex_cover import RESULT_SHA as R101_SHA
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


MAX_SUPPORT_CALLS = 12


def cover_master(adjacency,available,need,cuts):
    """Branch on uncovered sets and use R101's exact pair graph in every branch."""
    table = []
    rejected = {}
    queries = 0

    def reject(mask,evidence):
        j = len(table)
        table.append({'available_mask':mask,**evidence})
        rejected[mask] = j
        return None,j

    def search(available):
        nonlocal queries
        if available in rejected:
            return None,rejected[available]
        queries += 1
        q = clique_decision(adjacency,available,need)
        candidate = q['omitted_mask']
        if candidate is None:
            return reject(available,{'reason':'pair_graph','proof':q})
        unhit = [(m.bit_count(),j,m) for j,m in enumerate(cuts) if candidate&m==m]
        if not unhit:
            return candidate,None
        _,j,m = min(unhit)
        branches = []
        for i in vertices(m):
            child,record = search(available^(1<<i))
            if child is not None:
                return child,None
            branches.append([i,record])
        return reject(available,{'reason':'omission_set','cut_number':j,'children':branches})

    witness,root = search(available)
    return {'omitted_mask':witness,'proof_root':root,'proof_nodes':table if witness is None else [],'graph_queries':queries}


def check_master(adjacency,available,need,cuts,result):
    assert all(0<m<(1<<len(adjacency)) for m in cuts)
    mask = result['omitted_mask']
    if mask is not None:
        assert not result['proof_nodes'] and result['proof_root'] is None
        assert all(mask&m!=m for m in cuts)
        replay(adjacency,available,need,{'omitted_mask':mask,'proof_root':None,'proof_nodes':[]})
        return
    nodes = result['proof_nodes']
    root = result['proof_root']
    assert nodes and root==len(nodes)-1 and nodes[root]['available_mask']==available
    for p,row in enumerate(nodes):
        left = row['available_mask']
        assert left&available==left
        if row['reason']=='pair_graph':
            assert row['proof']['omitted_mask'] is None
            replay(adjacency,left,need,row['proof'])
        else:
            assert row['reason']=='omission_set'
            j = row['cut_number']
            assert 0<=j<len(cuts)
            m = cuts[j]
            assert m&left==m and [v for v,_ in row['children']]==list(vertices(m))
            for v,k in row['children']:
                assert 0<=k<p and nodes[k]['available_mask']==left^(1<<v)


def separation(t,ids,w,base,chosen,target,primal):
    initial = -dot(w,base)
    loss = -dot(w,primal)
    assert initial<target<=loss
    scale = (target-initial)/(loss-initial)
    y = [a+scale*(b-a) for a,b in zip(base,primal,strict=True)]
    assert ZERO<scale<=ONE and y[0]==y[-1]==0 and -dot(w,y)==target
    assert all(abs(a)<=4*x*(1-x) for a,x in zip(y,t,strict=True))
    violations = set()
    for kind,j,_,terms,cap in lp_rows(t,range(1,len(t)-1)):
        value = sum(q*y[i] for i,q in terms)
        if value>cap:
            assert kind=='chord' and j not in chosen
            violations.add(ids[j])
    assert violations
    return {'scale_exact':encode_step(scale),'error_values_exact':list(map(encode_step,y)),
            'violated_original_centers':sorted(violations),'support_exact':encode_step(target)}


def controls():
    a = [15^(1<<i) for i in range(4)]
    a0 = [7,11,13]
    a1 = [*a0,14]
    first = cover_master(a,15,3,a0)
    second = cover_master(a,15,3,a1)
    check_master(a,15,3,a0,first)
    check_master(a,15,3,a1,second)
    assert first['omitted_mask']==14 and second['omitted_mask'] is None
    scenarios = 0
    ids = list(range(5))
    for forced in (set(),{0},{0,2}):
        e = {i:Fraction(i in forced) for i in ids}
        p = {ij:Fraction(ij in ((0,2),(1,3),(3,4))) for ij in combinations(ids,2)}
        available,z = graph(ids,e,p,ONE)
        for extras in ([],[7],[7,14],[7,14,28]):
            for k in range(6):
                possible = any(set(X)<=set(vertices(available))
                               and all(z[i]&(1<<j) for i,j in combinations(X,2))
                               and all(sum(1<<i for i in X)&m!=m for m in extras)
                               for X in combinations(ids,5-k))
                q = cover_master(z,available,5-k,extras)
                check_master(z,available,5-k,extras,q)
                assert (q['omitted_mask'] is not None)==possible
                scenarios += 1
    t = [ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w = [ZERO,ONE,-ONE,ZERO]
    base = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    target = Fraction(5,8)
    cuts = []
    toy = []
    for j in (1,2):
        low,high,fit = support(t,w,(j,),base,ONE)
        assert low<=Fraction(3,4)<=high and low>target
        y = list(map(decode,fit['adverse_errors_exact']))
        q = separation(t,[0,1,2,3],w,base,{j},target,y)
        assert q['violated_original_centers']==[3-j] and decode(q['support_exact'])==target
        cuts.append(1<<(2-j))
        toy.append(q)
    both = cover_master([2,1],3,1,cuts)
    check_master([2,1],3,1,cuts,both)
    assert both['omitted_mask'] is None
    assert support(t,w,(1,2),base,ONE)[1]<target
    return {'exhaustive_master_decisions':scenarios,'three_shared_omitted_mask':first['omitted_mask'],
            'four_triple_cuts_blocked':second['omitted_mask'] is None,'small_chain_target_exact':encode_step(target),
            'small_chain_cuts':toy}


def bracket(state):
    lo,hi = map(decode,state['R101_interval_exact_nm'])
    M,N,d = (decode(state[x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact'))
    lower_cost = sum(decode(v['support_lower_exact']) for v in state['tracks'].values())
    upper_cost = sum(decode(v['support_upper_exact']) for v in state['tracks'].values())
    selected_lower = M/(d+upper_cost/N)
    cert_cap = M/(d+lower_cost/N)
    direct = max(decode(x) for x in state['other_certificate_upper_exact_nm'].values())
    assert 0<selected_lower<=cert_cap<=hi
    lo = max(lo,selected_lower)
    hi = max(direct,cert_cap)
    assert lo<=hi
    state['new_global_interval_exact_nm'] = list(map(encode_step,(lo,hi)))
    state['new_global_interval_nm'] = list(map(float,(lo,hi)))
    state['limiting_certificate_interval_exact_nm'] = list(map(encode_step,(selected_lower,cert_cap)))
    q = decode(state['midpoint_radius_exact_nm'])
    state['midpoint_attainable'] = lo>=q
    state['midpoint_upper_certified'] = hi<=q


def save_track(out,state,k,data,stage):
    iteration = len(data['iterations'])
    path = out/f'track-{k}-iteration-{iteration:02d}-{stage}-proof.json'
    atomic_json(path,data)
    row = state['tracks'][k]
    row.update(proof=path.name,proof_sha256=digest(path),support_calls=len(data['iterations']),
               new_cuts=len(data['cut_masks']),status=stage)
    bracket(state)
    atomic_json(out/'checkpoint.json',{**state,'stage':'track_progress'})


def separate_track(out,state,k,t,track,w,base,zero_upper,atlas,source,provenance):
    ids = track[1:-1]
    quota = QUOTAS[int(k)]
    need = len(ids)-quota
    target = decode(state['tracks'][k]['target_support_exact'])
    gain = target+dot(w,base)
    assert gain>decode(source['excluded']['level_exact'])
    single = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
    pair = {tuple(p['original_centers']):decode(p['joint_gain_exact']) for p in atlas['pairs']}
    assert set(single)==set(ids) and set(pair)==set(combinations(sorted(ids),2))
    assert source['original_centers_in_track_order']==ids and source['quota']==quota
    free,adj = graph(ids,single,pair,gain)
    position = {j:i for i,j in enumerate(ids)}
    seed = set(source['next_cover']['cover']['omitted_original_centers'])
    candidate = sum(1<<position[i] for i in seed)
    first = {'omitted_mask':candidate,'proof_root':None,'proof_nodes':[]}
    check_master(adj,free,need,[],first)
    seed_cover = check_cover(ids,single,pair,gain,candidate,quota)
    data = {'track':k,'input_sha256':provenance,'reference_indices':track,'quota':quota,
            'available_mask':free,'adjacency_masks':adj,'target_gain_exact':encode_step(gain),
            'R101_seed_cover':seed_cover,'iterations':[],'cut_masks':[]}
    row = state['tracks'][k]
    cuts = data['cut_masks']
    for _ in range(MAX_SUPPORT_CALLS):
        assert all(candidate&m!=m for m in cuts)
        cover = check_cover(ids,single,pair,gain,candidate,quota)
        keep = {1+position[i] for i in cover['selected_original_centers']}
        lo,hi,fit = support(t,w,keep,base,zero_upper)
        current_hi = min(hi,decode(row['support_upper_exact']))
        assert decode(row['support_lower_exact'])<=current_hi
        row['support_upper_exact'] = encode_step(current_hi)
        record = {'cover':cover,'omitted_mask':candidate,'support_proof':fit}
        data['iterations'].append(record)
        if hi<=target:
            save_track(out,state,k,data,'attained')
            return
        if lo<target:
            save_track(out,state,k,data,'oracle_interval_straddles_target')
            return
        q = separation(t,track,w,base,keep,target,list(map(decode,fit['adverse_errors_exact'])))
        mask = sum(1<<position[i] for i in q['violated_original_centers'])
        assert mask&candidate==mask and mask not in cuts
        record['new_cut'] = q
        cuts.append(mask)
        save_track(out,state,k,data,'witness_added')
        master = cover_master(adj,free,need,cuts)
        check_master(adj,free,need,cuts,master)
        record['master'] = master
        candidate = master['omitted_mask']
        if candidate is None:
            assert target<=current_hi
            row['support_lower_exact'] = encode_step(target)
            save_track(out,state,k,data,'excluded')
            return
        save_track(out,state,k,data,'cover_found')
    save_track(out,state,k,data,'query_budget_exhausted')


def run(parent,out,state,old):
    root = parent.parent
    verification = read_json(parent/'verification.json')
    assert verification['verification_status']=='completed' and verification['adjacent_covers_checked']==4
    p99,p100 = root/'round-99',root/'round-100'
    r99,r100 = audited_parent(p99,R99_SHA),audited_parent(p100,R100_SHA)
    label = 'restricted_dual_support'
    r99case = next(z for z in r99['cases'] if z['design']==label)
    f99 = p99/r99case['joint_chord_proof']
    assert digest(f99)==r99case['joint_chord_proof_sha256']==r100['source_R99_proof_sha256']
    p88 = root/'round-88'
    stock,A,b,_,_,_,score,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert score==decode(old['target_P95_exact_nm'])<0
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    profile,ends = exact_profiles(stock.model.coords)
    previous = [audited_parent(root/f'round-{n}',h) for n,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omission),seals = read_sources(previous,root,label)
    refs = old['original_reference_indices']
    assert seals==r100['source_proof_sha256_93_95_96_97'] and len(refs)==112
    assert set((*ends,*ANCHORS,PEAK))<=set(refs) and all(z['original_reference_indices']==refs for z in (raw,slope,chord,omission))
    name = 'R89_transported'
    source = old['certificates'][name]
    prior99 = read_json(f99)['certificates'][name]
    start,finish = map(decode,old['new_global_interval_exact_nm'])
    midpoint = (start+finish)/2
    M,N,d = (decode(source[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact'))
    assert finish==decode(source['global_upper_exact_nm']) and start<midpoint<finish
    others = {k:v['global_upper_exact_nm'] for k,v in old['certificates'].items() if k!=name}
    assert others and all(decode(x)<midpoint for x in others.values())
    assert raw['certificates'][name]['source_certificate_sha256']==prior99['source_certificate_sha256']
    edges = {k:decode(v['support_lower_exact']) for k,v in source['tracks'].items()}
    upper = {k:decode(v['global_support_interval_exact'][1]) for k,v in prior99['tracks'].items()}
    T = N*(M/midpoint-d)
    mixing = (T-sum(edges.values()))/(sum(upper.values())-sum(edges.values()))
    assert ZERO<mixing<ONE
    targets = {k:a+mixing*(upper[k]-a) for k,a in edges.items()}
    assert sum(targets.values())==T and all(edges[k]<targets[k]<upper[k] for k in targets)
    state.update(original_reference_indices=refs,limiting_certificate=name,
                 other_certificate_upper_exact_nm=others,
                 source_proof_sha256_93_95_96_97=seals,R99_proof_sha256=digest(f99),
                 margin_exact_nm=encode_step(M),norm_exact=encode_step(N),drift_loss_exact=encode_step(d),
                 R101_interval_exact_nm=old['new_global_interval_exact_nm'],midpoint_radius_exact_nm=encode_step(midpoint),
                 midpoint_radius_nm=float(midpoint),target_mix_exact=encode_step(mixing),
                 unchanged_equal_coverage_radius_interval_nm=old['unchanged_equal_coverage_radius_interval_nm'])
    state['tracks'] = {k:{'support_lower_exact':encode_step(edges[k]),'support_upper_exact':encode_step(upper[k]),
                         'target_support_exact':encode_step(targets[k]),'status':'unqueried'} for k in edges}
    bracket(state)
    atomic_json(out/'checkpoint.json',{**state,'stage':'sources_checked'})
    H = chord['certificates'][name]
    U = {i:decode(x) for i,*x in H['adverse_reference_error_per_nm']}
    items = {k:[] for k in TRACKS}
    assert refs==list(U)==[r['index'] for r in raw['certificates'][name]['reference_rows']]
    for r in raw['certificates'][name]['reference_rows']:
        i = r['index']
        k,t,b = profile[i]
        a,c = decode(r['q_plus']),decode(r['q_minus'])
        assert k==r['track'] and b==decode(r['profile']) and a<=0 and c<=0
        if k in items:
            items[k].append((t,i,a-c,U[i]))
        else:
            assert i in ANCHORS and U[i]==0
    for k,r in items.items():
        tag = str(k)
        t0,indices,w,h0 = map(list,zip(*sorted(r),strict=True))
        a = p100/r100['certificates'][name]['tracks'][tag]['pair_proof']
        b0 = parent/source['tracks'][tag]['cover_proof']
        assert digest(a)==r100['certificates'][name]['tracks'][tag]['pair_proof_sha256']
        assert digest(b0)==source['tracks'][tag]['cover_proof_sha256']
        atlas,q = read_json(a),read_json(b0)
        assert q['R100_atlas_sha256']==digest(a) and atlas['original_reference_indices']==indices
        assert -dot(w,h0)==decode(H['tracks'][tag]['chord_loss_exact'])==decode(atlas['base_loss_exact'])
        bound = decode(slope['certificates'][name]['tracks'][tag]['optimal_loss_exact'])
        separate_track(out,state,tag,t0,indices,w,h0,bound,atlas,q,{'R100_atlas':digest(a),'R101_cover':digest(b0)})
    print(json.dumps({'midpoint_nm':state['midpoint_radius_nm'],'interval_nm':state['new_global_interval_nm'],
                      'tracks':{k:v['status'] for k,v in state['tracks'].items()}}),flush=True)


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    parent,out = a.parent,a.output
    old = audited_parent(parent,R101_SHA)
    assert old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keys = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in keys}
    state.update(parent_R101_result_sha256=R101_SHA,parent_R101_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,small_support_time_limit_seconds=LP_SECONDS,
                 max_support_calls_per_track=MAX_SUPPORT_CALLS,main_LP_reoptimizations=0,tracks={})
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


if __name__=='__main__':
    main()
