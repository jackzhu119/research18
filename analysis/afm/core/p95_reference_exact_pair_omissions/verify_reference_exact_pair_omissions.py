"""Independently replay the exact pair supports and R104 cover certificates."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_reference_exact_pair_omissions import close_covers
from p95_reference_half_chord_budget import QUOTAS, ZERO, support
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import check_separation, cover_result, mask_of, RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_cut_compression import bounds, reconstruct, RESULT_SHA as R103_SHA
from verify_reference_half_chord_budget import verify_track
from verify_reference_omission_vertex_cover import check_dag, slots, unpack
from verify_reference_pair_omission_bound import green, RESULT_SHA as R100_SHA


RESULT_SHA = '6b349a740b744fd0df082764351a40999218704d4585feb6685e42f7e4577609'


def fold(free,neighbors,cuts):
    mandatory = {i for E in cuts if len(E)==1 for i in E}
    free = free-mandatory
    deleted = {frozenset(E) for E in cuts if len(E)==2}
    adj = [{j for j in (S&free) if frozenset((i,j)) not in deleted} if i in free else set() for i,S in enumerate(neighbors)]
    return free,adj,[E for E in cuts if len(E)>=3]


def cover_check(run,row,nodes,free,neighbors,cuts,digests):
    path = run/row['file']
    assert row['sha256']==digest(path) and path.name not in digests
    digests[path.name] = row['sha256']
    a = read_json(path)
    choices,edges,high = fold(free,neighbors,cuts)
    assert a['available_mask']==mask_of(choices) and a['adjacency_masks']==list(map(mask_of,edges))
    assert a['higher_cut_masks']==list(map(mask_of,high)) and a['active_cut_masks']==list(map(mask_of,cuts))
    assert a['master']['omitted_mask']==row['omitted_mask']
    O,nb,nl = cover_result(a['master'],nodes,choices,edges,25,high)
    pair_nodes = None
    if O is not None:
        assert not any(E<=O for E in cuts) and 'pair_only_decision' not in a
    else:
        b = a['pair_only_decision']
        assert b['omitted_mask'] is None
        pair_nodes = check_dag(b['proof_nodes'],b['proof_root'],choices,25,edges)
    return O,nb,nl,pair_nodes


def controls(d):
    t = [Fraction(n,5) for n in range(6)]
    w = list(map(Fraction,(0,0,1,-1,0,0)))
    d2 = [Fraction(8,5)*z for z in (0,1,1,-1,-1,0)]
    base = [-sum(j*green(x,a) for j,a in zip(d2,t,strict=True)) for x in t]
    q = decode(d['threshold_exact'])
    assert q==Fraction(7,10) and -sum(a*b for a,b in zip(w,base,strict=True))==decode(d['full_chord_support_exact'])==Fraction(48,125)
    for keep,truth,label in (((1,4),Fraction(4,5),'positive'),((2,3),Fraction(16,25),'negative')):
        lo,hi,certificate = support(t,w,keep,base,Fraction(4,5))
        assert [lo,hi]==list(map(decode,d[label+'_pair_support_interval_exact'])) and lo<=truth<=hi
        if label=='positive':
            assert lo>q
            primal = list(map(decode,certificate['adverse_errors_exact']))
            assert check_separation(t,list(range(6)),w,base,set(keep),q,primal,d['positive_pair_separation'])=={2,3}
        else:
            assert hi<q
    for i in (1,4):
        assert support(t,w,set(range(1,5))-{i},base,Fraction(4,5))[1]<q
    g = close_covers(15,[2,1,0,0],2,[])
    h = close_covers(15,[2,1,0,0],2,[3])
    assert g['master']['omitted_mask']==3 and h['master']['omitted_mask'] is None
    assert check_dag(h['pair_only_decision']['proof_nodes'],h['pair_only_decision']['proof_root'],set(range(4)),2,[set()]*4)
    assert d['small_graph_pair_only_exclusion'] and d['negative_pair_subsets_checked']==2


def merge_old(parent,old,t102,data,nodes,threshold):
    place = {i:j for j,i in enumerate(nodes)}
    verified = read_json(parent/'verification.json')
    assert verified['verification_status']=='completed' and verified['query_slots_replayed']==24
    source102 = digest(t102)
    merged = [{'mask':m,'round':102,'artifact':t102.name,'artifact_sha256':source102,'query':j}
              for j,m in enumerate(data['cut_masks'],1)]
    seen = set(data['cut_masks'])
    denied = []
    cache = {tuple(p['cover']['selected_original_centers']):p['support_proof'] for p in data['iterations']}
    for p in old['methods'].values():
        for row in p['queries']:
            path = parent/row['support']
            assert digest(path)==row['support_sha256']==verified['proof_files_sha256'][path.name]
            q = read_json(path)
            ref = {'round':103,'artifact':path.name,'artifact_sha256':row['support_sha256']}
            chosen = tuple(q['retained_original_centers'])
            if chosen in cache:
                assert cache[chosen]==q['support_proof']
            cache[chosen] = q['support_proof']
            lo,hi = map(decode,q['support_proof']['max_loss_interval_exact'])
            if 'new_cut' in q:
                E = mask_of(place[i] for i in q['new_cut']['violated_original_centers'])
                assert E==q['new_cut_mask'] and decode(q['new_cut']['support_exact'])==threshold<=lo
                if E not in seen:
                    merged.append({'mask':E,**ref})
                    seen.add(E)
            if hi<threshold and q['kind']=='compression':
                E = mask_of(place[i] for i in set(nodes)-set(chosen))
                assert E==q['probe_omission_mask']
                denied.append({'omission_mask':E,'upper_exact':encode_step(hi),**ref})
    assert len(merged)==12+verified['distinct_new_omission_sets']==30 and len(denied)==3
    return merged,denied,cache


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core,root = Path(__file__).parent,run.parent
    p103,p102,p100 = [root/f'round-{k}' for k in (103,102,100)]
    old,x102,r100 = [audited_parent(p,h) for p,h in ((p103,R103_SHA),(p102,R102_SHA),(p100,R100_SHA))]
    assert d['raw_data_sha256']==old['raw_data_sha256']==digest(archive)==RAW_SHA
    assert d['parent_R103_result_sha256']==R103_SHA and d['parent_R103_verification_sha256']==digest(p103/'verification.json')
    assert d['parent_R102_result_sha256']==R102_SHA
    assert digest(core/'p95_reference_exact_pair_omissions.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    assert digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={**{k:v for k,v in d.items() if k not in ('certification_status','elapsed_seconds','checkpoint_sha256')},'stage':'pair_closure'}
    status = read_json(run/'status.json')
    assert status['pid']==9643 and status['return_code']==0 and Path(status['program'])==core/'p95_reference_exact_pair_omissions.py'
    assert read_json(run/'job.json')['args']==[str(p103)]
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert d['max_queries']==324 and d['small_support_time_limit_seconds']==4 and d['main_LP_reoptimizations']==0
    controls(d['controls'])
    assert d['target_P95_exact_nm']==old['target_P95_exact_nm'] and d['first_fold_outer_nm']==old['first_fold_outer_nm']
    assert d['midpoint_radius_exact_nm']==old['midpoint_radius_exact_nm'] and d['midpoint_radius_nm']==old['midpoint_radius_nm']
    assert d['R103_global_interval_exact_nm']==old['new_global_interval_exact_nm']
    assert x102['tracks']['0']['status']=='excluded' and old['R102_track0_support_interval_exact'][0]==x102['tracks']['0']['target_support_exact']
    t,ids,w,base,zero = reconstruct(old,root)
    nodes = ids[1:-1]
    n,k = len(nodes),QUOTAS[1]
    assert len(ids)==51 and n==49 and k==24
    assert d['reference_indices']==ids and d['original_internal_centers']==nodes and d['retained_calibration_quota']==k
    loc = {i:j for j,i in enumerate(nodes)}
    full = -sum(a*b for a,b in zip(w,base,strict=True))
    goal = decode(d['target_support_exact'])
    assert full==decode(d['baseline_loss_exact']) and goal==decode(old['target_track1_support_exact'])>full
    target = goal-full
    witness = r100['certificates']['R89_transported']['tracks']['1']
    f100 = p100/witness['pair_proof']
    assert digest(f100)==witness['pair_proof_sha256']==d['R100_atlas_sha256']==old['R100_atlas_sha256']
    a100 = read_json(f100)
    assert ids==a100['original_reference_indices'] and full==decode(a100['base_loss_exact'])
    f102 = p102/x102['tracks']['1']['proof']
    assert digest(f102)==x102['tracks']['1']['proof_sha256']==d['R102_track1_proof_sha256']==old['R102_track1_proof_sha256']
    x = read_json(f102)
    assert ids==x['reference_indices'] and target==decode(x['target_gain_exact'])
    unary = {int(i):decode(v) for i,v in a100['single_release_gains_exact'].items()}
    pairs = {tuple(z['original_centers']):decode(z['joint_gain_exact']) for z in a100['pairs']}
    free,edges = slots(nodes,target,unary,pairs)
    assert mask_of(free)==x['available_mask']==d['original_graph_available_mask']
    assert list(map(mask_of,edges))==x['adjacency_masks']==d['original_graph_adjacency_masks']
    merged,negative,cache = merge_old(p103,old,f102,x,nodes,goal)
    assert merged==d['R103_merged_witnesses'] and negative==d['R103_negative_queries']
    cuts = [unpack(z['mask'],n) for z in merged]
    safe = {tuple(v) for z in negative for v in combinations(sorted(unpack(z['omission_mask'],n)),2)}
    assert len(safe)==d['initial_certified_negative_pairs']==4
    digests = {}
    files = iter(d['cover_proofs'])
    first = next(files)
    assert first['file']=='cover-initial.json'
    O,nb,nl,pair_nodes = cover_check(run,first,nodes,free,edges,cuts,digests)
    assert O is not None and pair_nodes is None
    nmaster,nleaf,signed,new_negative = nb,nl,0,0
    positive_sizes = {1:0,2:0}
    widths = []
    ray_improvement = []
    learned = []
    for i,card in enumerate(d['queries'],1):
        assert O is not None and card['kind']=='pair' and not card['cached']
        path = run/card['file']
        assert path.name==f'query-{i:03d}-proof.json' and card['sha256']==digest(path)
        digests[path.name] = card['sha256']
        row = read_json(path)
        assert row['query_number']==i and row['kind']=='pair' and not row['cached_relation']
        assert unpack(row['candidate_omitted_mask'],n)==O and len(O)==25 and not any(E<=O for E in cuts)
        held = set(nodes)-{nodes[p] for p in O}
        assert row['cover']=={'selected_original_centers':sorted(held),'omitted_original_centers':sorted(set(nodes)-held)}
        def order(pair):
            a = tuple(sorted(nodes[j] for j in pair))
            return (-sum(set(pair)<=E for E in cuts if len(E)>=3),-pairs[a],a)
        options = [p for p in combinations(sorted(O),2) if p not in safe]
        point = min(options,key=order)
        assert list(sorted(unpack(card['queried_omission_mask'],n)))==list(point)
        assert row['queried_omission_mask']==card['queried_omission_mask']
        kept = set(nodes)-{nodes[j] for j in point}
        assert len(kept)==47 and sorted(kept)==row['retained_original_centers'] and tuple(sorted(kept)) not in cache
        ray = full+pairs[tuple(sorted(set(nodes)-kept))]
        assert ray==decode(row['R100_three_ray_loss_lower_exact'])<goal
        cert = row['support_proof']
        cache[tuple(sorted(kept))] = cert
        lo,hi,ns,_ = verify_track(t,ids,w,kept,base,zero,{**cert,'reference_indices':ids,'chosen_chord_centers':sorted(kept)})
        assert ray<=hi
        signed += ns
        widths.append(hi-lo)
        verdict = row['verdict']
        assert verdict==card['verdict']
        if verdict=='pair_certified_below_target':
            assert hi<goal and 'new_cut' not in row
            safe.add(point)
            new_negative += 1
        else:
            assert verdict=='pair_incompatible' and lo>=goal
            E = check_separation(t,ids,w,base,kept,goal,list(map(decode,cert['adverse_errors_exact'])),row['new_cut'])
            idx = {loc[j] for j in E}
            assert idx<=set(point) and idx not in cuts and row['new_cut_mask']==mask_of(idx)
            cuts.append(idx)
            learned.append(sorted(E))
            ray_improvement.append(lo-ray)
            positive_sizes[len(idx)] += 1
            next_cover = next(files)
            assert next_cover['file']==f'cover-{i:03d}.json'
            O,p,q,pair_nodes = cover_check(run,next_cover,nodes,free,edges,cuts,digests)
            nmaster += p
            nleaf += q
    assert next(files,None) is None
    assert set(digests)=={z.name for p in ('query-*-proof.json','cover-*.json') for z in run.glob(p)}
    assert new_negative==25 and len(safe)==d['certified_negative_pairs']==29
    assert len(d['queries'])==57<=d['max_queries'] and len(learned)==32 and positive_sizes=={1:2,2:30}
    assert O is None and d['analysis_status']=='excluded' and d['pair_only_exclusion'] and pair_nodes is not None
    assert len(d['cover_proofs'])==33 and 'pair_safe_cover' not in d
    prior_lo = max(decode(z['track1_support_interval_exact'][0]) for z in old['methods'].values())
    prior_hi = min(decode(z['track1_support_interval_exact'][1]) for z in old['methods'].values())
    assert list(map(encode_step,(prior_lo,prior_hi)))==d['R103_track1_support_interval_exact'] and prior_lo<goal<prior_hi
    assert list(map(encode_step,(goal,prior_hi)))==d['track1_support_interval_exact']
    ends = bounds(old,(goal,prior_hi))
    mid = decode(d['midpoint_radius_exact_nm'])
    assert ends[0]<ends[1]==mid and ends[0]==decode(old['new_global_interval_exact_nm'][0])
    assert list(map(encode_step,ends))==d['global_interval_exact_nm'] and list(map(float,ends))==d['global_interval_nm']
    assert d['midpoint_upper_certified'] and not d['midpoint_attainable_certified']
    units = verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'proof_files_sha256':digests,'proof_files_replayed':len(digests),
            'pair_support_proofs':len(d['queries']),'negative_pair_proofs':new_negative,'new_singleton_conflicts':positive_sizes[1],
            'new_pair_conflicts':positive_sizes[2],'all_new_conflict_sets':learned,'cover_top_level_nodes':nmaster,
            'cover_leaf_graph_nodes':nleaf,'pair_only_DAG_nodes':pair_nodes,'signed_support_LP_rows':signed,
            'certified_negative_pairs':len(safe),'support_width_max':float(max(widths)),
            'strict_ray_improvement_range':[float(min(ray_improvement)),float(max(ray_improvement))],
            'track1_support_interval':list(map(float,(goal,prior_hi))),'midpoint_nm':float(mid),'global_interval_nm':list(map(float,ends)),
            'global_upper_reduction_nm':float(decode(old['new_global_interval_exact_nm'][1])-mid),
            'original_readouts':d['original_readouts'],'target_P95_nm':float(decode(d['target_P95_exact_nm'])),**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    result = verify(a.run.resolve(),a.archive)
    atomic_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('proof_files_sha256','all_new_conflict_sets')}))


if __name__=='__main__':
    main()
