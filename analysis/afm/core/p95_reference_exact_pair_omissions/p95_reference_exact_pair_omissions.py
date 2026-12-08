"""Test exact two-chord omissions at the frozen AFM reference-loss threshold."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_adversarial_cover import check_master, cover_master, separation
from p95_reference_half_chord_budget import LP_SECONDS, QUOTAS, TOTAL_BUDGET, ZERO, dot, support
from p95_reference_omission_vertex_cover import check_cover, clique_decision, graph, replay, vertices
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_cut_compression import bounds, reconstruct, RESULT_SHA as R103_SHA
from verify_reference_pair_omission_bound import green, RESULT_SHA as R100_SHA


MAX_QUERIES = 324


def bits(positions):
    return sum(1<<i for i in positions)


def pair_masks(mask):
    return (bits(p) for p in combinations(vertices(mask),2))


def fold_small_sets(available,adjacency,cuts):
    free = available
    edges = list(adjacency)
    high = []
    for E in cuts:
        assert E>0
        if E.bit_count()==1:
            free &= ~E
        elif E.bit_count()==2:
            i,j = vertices(E)
            edges[i] &= ~(1<<j)
            edges[j] &= ~(1<<i)
        else:
            high.append(E)
    return free,[v&free if free&(1<<i) else 0 for i,v in enumerate(edges)],high


def close_covers(available,adjacency,need,cuts):
    free,edges,high = fold_small_sets(available,adjacency,cuts)
    master = cover_master(edges,free,need,high)
    check_master(edges,free,need,high,master)
    result = {'available_mask':free,'adjacency_masks':edges,'higher_cut_masks':high,'master':master}
    if master['omitted_mask'] is None:
        small = clique_decision(edges,free,need)
        replay(edges,free,need,small)
        result['pair_only_decision'] = small
    else:
        O = master['omitted_mask']
        assert O.bit_count()==need and all(O&E!=E for E in cuts)
    return result


def add_safe(safe,mask,evidence):
    for p in pair_masks(mask):
        if p not in safe or decode(evidence['upper_exact'])<decode(safe[p]['upper_exact']):
            safe[p] = evidence


def controls():
    t = [Fraction(i,5) for i in range(6)]
    a = list(map(Fraction,(0,0,1,-1,0,0)))
    v = [sum(w*green(s,x) for w,x in zip(a,t,strict=True)) for s in t]
    jump = [(Fraction(8,5) if k>0 else Fraction(-8,5)) if k else ZERO for k in v]
    base = [-sum(c*green(x,s) for c,s in zip(jump,t,strict=True)) for x in t]
    assert -dot(a,base)==Fraction(48,125)
    q = Fraction(7,10)
    good = support(t,a,(1,4),base,Fraction(4,5))
    bad = support(t,a,(2,3),base,Fraction(4,5))
    assert q<good[0]<=Fraction(4,5)<=good[1] and bad[0]<=Fraction(16,25)<=bad[1]<q
    y = separation(t,list(range(6)),a,base,{1,4},q,list(map(decode,good[2]['adverse_errors_exact'])))
    assert y['violated_original_centers']==[2,3]
    for j in (1,4):
        held = set(range(1,5))-{j}
        assert support(t,a,held,base,Fraction(4,5))[1]<q
    c0 = close_covers(15,[2,1,0,0],2,[])
    c1 = close_covers(15,[2,1,0,0],2,[3])
    assert c0['master']['omitted_mask']==3 and c1['master']['omitted_mask'] is None
    assert c1['pair_only_decision']['omitted_mask'] is None
    return {'threshold_exact':encode_step(q),'full_chord_support_exact':encode_step(-dot(a,base)),
            'positive_pair_support_interval_exact':list(map(encode_step,good[:2])),
            'negative_pair_support_interval_exact':list(map(encode_step,bad[:2])),
            'positive_pair_separation':y,'negative_pair_subsets_checked':2,'small_graph_pair_only_exclusion':True}


def inputs(parent,previous,state):
    root = parent.parent
    verify = read_json(parent/'verification.json')
    assert verify['verification_status']=='completed' and verify['query_slots_replayed']==24
    times,track,weights,base,zero = reconstruct(previous,root)
    ids = track[1:-1]
    assert len(ids)==49 and QUOTAS[1]==24
    key = {p:j for j,p in enumerate(ids)}
    gate = decode(previous['target_track1_support_exact'])
    baseline_loss = -dot(weights,base)
    loss_goal = gate-baseline_loss
    p102,p100 = root/'round-102',root/'round-100'
    old = audited_parent(p102,R102_SHA)
    r100 = audited_parent(p100,R100_SHA)
    assert old['tracks']['0']['status']=='excluded' and old['tracks']['1']['status']=='query_budget_exhausted'
    assert previous['R102_track0_support_interval_exact'][0]==old['tracks']['0']['target_support_exact']
    src = p102/old['tracks']['1']['proof']
    assert digest(src)==old['tracks']['1']['proof_sha256']==previous['R102_track1_proof_sha256']
    data = read_json(src)
    assert list(previous['initial_cut_masks'])==data['cut_masks'] and len(data['cut_masks'])==12
    h = r100['certificates']['R89_transported']['tracks']['1']
    f100 = p100/h['pair_proof']
    assert digest(f100)==h['pair_proof_sha256']==previous['R100_atlas_sha256']
    atlas = read_json(f100)
    assert track==data['reference_indices']==atlas['original_reference_indices']
    assert baseline_loss==decode(atlas['base_loss_exact']) and loss_goal==decode(data['target_gain_exact'])>0
    unaries = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
    pairs = {tuple(x['original_centers']):decode(x['joint_gain_exact']) for x in atlas['pairs']}
    assert set(unaries)==set(ids) and set(pairs)==set(combinations(sorted(ids),2))
    available,adjacency = graph(ids,unaries,pairs,loss_goal)
    assert available==data['available_mask'] and adjacency==data['adjacency_masks']
    scores = {bits(key[i] for i in p):s for p,s in pairs.items()}
    bank = [{'mask':m,'round':102,'artifact':src.name,'artifact_sha256':digest(src),'query':j}
            for j,m in enumerate(data['cut_masks'],1)]
    seen = set(data['cut_masks'])
    negatives = []
    cache = {tuple(a['cover']['selected_original_centers']):a['support_proof'] for a in data['iterations']}
    for v in previous['methods'].values():
        for query in v['queries']:
            artifact = parent/query['support']
            assert digest(artifact)==query['support_sha256']==verify['proof_files_sha256'][artifact.name]
            r = read_json(artifact)
            fit = r['support_proof']
            retained = tuple(r['retained_original_centers'])
            assert not set(retained)-set(ids)
            if retained not in cache:
                cache[retained] = fit
            else:
                assert cache[retained]==fit
            a,b = map(decode,fit['max_loss_interval_exact'])
            assert a<=b
            ref = {'round':103,'artifact':artifact.name,'artifact_sha256':digest(artifact)}
            if 'new_cut' in r:
                E = bits(key[j] for j in r['new_cut']['violated_original_centers'])
                assert gate==decode(r['new_cut']['support_exact']) and a>=gate and E==r['new_cut_mask']
                if E not in seen:
                    bank.append({'mask':E,**ref})
                    seen.add(E)
            if b<gate and r['kind']=='compression':
                E = bits(key[i] for i in ids if i not in retained)
                assert E==r['probe_omission_mask']
                negatives.append({'omission_mask':E,'upper_exact':encode_step(b),**ref})
    assert len(bank)==12+verify['distinct_new_omission_sets'] and len(negatives)==3
    lower = max(decode(x['track1_support_interval_exact'][0]) for x in previous['methods'].values())
    upper = min(decode(x['track1_support_interval_exact'][1]) for x in previous['methods'].values())
    assert lower<gate<upper
    state.update(reference_indices=track,original_internal_centers=ids,retained_calibration_quota=QUOTAS[1],
                 parent_R102_result_sha256=R102_SHA,R100_atlas_sha256=digest(f100),R102_track1_proof_sha256=digest(src),
                 R103_merged_witnesses=bank,R103_negative_queries=negatives,original_graph_available_mask=available,
                 original_graph_adjacency_masks=adjacency,baseline_loss_exact=encode_step(baseline_loss),
                 target_support_exact=encode_step(gate),midpoint_radius_exact_nm=previous['midpoint_radius_exact_nm'],
                 midpoint_radius_nm=previous['midpoint_radius_nm'],R103_global_interval_exact_nm=previous['new_global_interval_exact_nm'],
                 R103_track1_support_interval_exact=list(map(encode_step,(lower,upper))),
                 track1_support_interval_exact=list(map(encode_step,(lower,upper))))
    return times,ids,weights,base,zero,unaries,pairs,scores,cache


def snapshot(out,state,previous,phase):
    l,u = map(decode,state['track1_support_interval_exact'])
    lo,hi = bounds(previous,(l,u))
    a,b = map(decode,state['R103_global_interval_exact_nm'])
    assert a<=lo<=hi<=b and l<=u
    q = decode(state['midpoint_radius_exact_nm'])
    state['global_interval_exact_nm'] = list(map(encode_step,(lo,hi)))
    state['global_interval_nm'] = list(map(float,(lo,hi)))
    state['midpoint_upper_certified'] = hi<=q
    state['midpoint_attainable_certified'] = lo>=q
    state['analysis_status'] = phase
    atomic_json(out/'checkpoint.json',{**state,'stage':'pair_closure'})


def current_cover(out,state,previous,available,adjacency,need,cuts,tag):
    c = close_covers(available,adjacency,need,cuts)
    c['active_cut_masks'] = list(cuts)
    path = out/f'cover-{tag}.json'
    atomic_json(path,c)
    state['cover_proofs'].append({'file':path.name,'sha256':digest(path),'omitted_mask':c['master']['omitted_mask']})
    omitted = c['master']['omitted_mask']
    if omitted is None:
        _,u = state['track1_support_interval_exact']
        assert decode(state['target_support_exact'])<=decode(u)
        state['track1_support_interval_exact'] = [state['target_support_exact'],u]
        state['pair_only_exclusion'] = c['pair_only_decision']['omitted_mask'] is None
        snapshot(out,state,previous,'excluded')
    else:
        snapshot(out,state,previous,'cover_found')
    return omitted


def run(parent,out,state,previous):
    times,ids,w,base,zero,unaries,pairs,scores,cache = inputs(parent,previous,state)
    track = state['reference_indices']
    t = decode(state['target_support_exact'])
    baseline = decode(state['baseline_loss_exact'])
    gain = t-baseline
    quota = QUOTAS[1]
    need = len(ids)-quota
    assert need==25
    positions = {i:j for j,i in enumerate(ids)}
    outer = set(ids)
    available = state['original_graph_available_mask']
    adjacency = state['original_graph_adjacency_masks']
    cuts = [w0['mask'] for w0 in state['R103_merged_witnesses']]
    safe = {}
    for ref in state['R103_negative_queries']:
        add_safe(safe,ref['omission_mask'],ref)
    state['initial_certified_negative_pairs'] = len(safe)
    state['cover_proofs'] = []
    snapshot(out,state,previous,'inputs_verified')
    O = current_cover(out,state,previous,available,adjacency,need,cuts,'initial')
    if O is None:
        return
    straddles = set()
    for j in range(1,MAX_QUERIES+1):
        cover = check_cover(ids,unaries,pairs,gain,O,quota)
        assert all(O&E!=E for E in cuts)
        candidates = list(pair_masks(O))
        assert len(candidates)==300
        unknown = [p for p in candidates if p not in safe and p not in straddles]
        if unknown:
            higher = [E for E in cuts if E.bit_count()>=3]
            omission = min(unknown,key=lambda p:(-sum(p&E==p for E in higher),-scores[p],tuple(sorted(ids[i] for i in vertices(p)))))
            assert baseline+scores[omission]<t
            kind = 'pair'
        elif all(p in safe for p in candidates):
            omission = O
            kind = 'full_cover'
            whole = {'cover':cover,'omitted_mask':O,'pairs':[{'mask':p,**safe[p]} for p in candidates]}
            seal = out/'pair-safe-cover.json'
            atomic_json(seal,whole)
            state['pair_safe_cover'] = {'file':seal.name,'sha256':digest(seal),'all_pairs':len(candidates)}
            snapshot(out,state,previous,'pair_safe_cover')
        else:
            snapshot(out,state,previous,'remaining_pair_intervals_straddle')
            return
        keep = tuple(sorted(outer-{ids[i] for i in vertices(omission)}))
        held = {positions[i]+1 for i in keep}
        assert len(keep)==(47 if kind=='pair' else quota)
        cached = keep in cache
        if cached:
            fit = cache[keep]
            lo,hi = map(decode,fit['max_loss_interval_exact'])
        else:
            lo,hi,fit = support(times,w,held,base,zero)
            cache[keep] = fit
        r = {'kind':kind,'query_number':j,'candidate_omitted_mask':O,'queried_omission_mask':omission,'cover':cover,
             'retained_original_centers':list(keep),'cached_relation':cached,'support_proof':fit}
        if kind=='pair':
            r['R100_three_ray_loss_lower_exact'] = encode_step(baseline+scores[omission])
        else:
            l0,u0 = map(decode,state['track1_support_interval_exact'])
            u1 = min(u0,hi)
            assert l0<=u1
            state['track1_support_interval_exact'] = list(map(encode_step,(l0,u1)))
        new_cut = None
        if kind=='full_cover' and hi<=t:
            verdict = 'track_gate_attained'
        elif lo>=t:
            obs = separation(times,track,w,base,held,t,list(map(decode,fit['adverse_errors_exact'])))
            new_cut = bits(positions[i] for i in obs['violated_original_centers'])
            assert new_cut&omission==new_cut and new_cut not in cuts
            r.update(new_cut=obs,new_cut_mask=new_cut)
            if kind=='full_cover':
                assert new_cut.bit_count()>=3
            verdict = 'higher_order_required_for_cover' if kind=='full_cover' else 'pair_incompatible'
        elif hi<t and kind=='pair':
            verdict = 'pair_certified_below_target'
        else:
            verdict = 'support_interval_straddles_target'
        r['verdict'] = verdict
        file = out/f'query-{j:03d}-proof.json'
        atomic_json(file,r)
        card = {'file':file.name,'sha256':digest(file),'kind':kind,'verdict':verdict,'cached':cached,
                'queried_omission_mask':omission}
        state['queries'].append(card)
        if verdict=='pair_certified_below_target':
            add_safe(safe,omission,{'upper_exact':encode_step(hi),'omission_mask':omission,'round':104,
                                  'artifact':file.name,'artifact_sha256':card['sha256']})
        elif verdict=='support_interval_straddles_target' and kind=='pair':
            straddles.add(omission)
        state['certified_negative_pairs'] = len(safe)
        snapshot(out,state,previous,verdict)
        if new_cut is not None:
            cuts.append(new_cut)
            O = current_cover(out,state,previous,available,adjacency,need,cuts,f'{j:03d}')
            if O is None:
                return
        if kind=='full_cover':
            snapshot(out,state,previous,verdict)
            return
    snapshot(out,state,previous,'query_budget_exhausted')


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    parent,out = a.parent,a.output
    old = audited_parent(parent,R103_SHA)
    assert old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    inherit = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
               'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in inherit}
    state.update(parent_R103_result_sha256=R103_SHA,parent_R103_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,small_support_time_limit_seconds=LP_SECONDS,max_queries=MAX_QUERIES,
                 main_LP_reoptimizations=0,queries=[])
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
    print(json.dumps({'status':status,'analysis_status':state.get('analysis_status'),'queries':len(state['queries']),
                      'global_interval_nm':state.get('global_interval_nm')}),flush=True)
    atomic_json(out/'results.json',{**state,'certification_status':status,
                                    'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
