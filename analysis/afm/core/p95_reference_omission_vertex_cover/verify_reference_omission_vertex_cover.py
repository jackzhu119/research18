"""Replay R101's exact cover and non-cover certificates on the frozen atlas."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import QUOTAS, ZERO, read_sources
from p95_reference_omission_vertex_cover import clique_decision
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


RESULT_SHA = '71962bc72f5b9daddf8d2d5990e2d3e9647587b4c7772ac2fc7f7e6f7cf18934'


def unpack(mask,n):
    assert 0<=mask<1<<n
    return {i for i in range(n) if mask>>i&1}


def check_dag(rows,root,free,need,neighbors):
    """Check integer deductions in row order without rerunning the real search."""
    n = len(neighbors)
    assert rows and root==len(rows)-1
    state = []
    for j,row in enumerate(rows):
        now = unpack(row['mask'],n)
        size = row['need']
        assert now<=free and isinstance(size,int) and size>0
        kind = row['reason']
        if kind=='cardinality':
            assert len(now)<size
        elif kind=='coloring':
            classes = [unpack(c,n) for c in row['classes']]
            assert len(classes)<size and all(classes)
            assert set().union(*classes)==now and sum(map(len,classes))==len(now)
            assert all(not neighbors[i].intersection(group) for group in classes for i in group)
        else:
            assert kind=='branch'
            v = row['vertex']
            l,r = row['include'],row['exclude']
            assert v in now and 0<=l<j and 0<=r<j
            assert state[l]==(now&neighbors[v],size-1) and state[r]==(now-{v},size)
        state.append((now,size))
    assert state[root]==(free,need)
    return len(state)


def slots(nodes,q,single,pair):
    free = {j for j,i in enumerate(nodes) if single[i]<q}
    neighbors = [set() for _ in nodes]
    for l,r in combinations(sorted(free),2):
        if pair[tuple(sorted((nodes[l],nodes[r])))]<q:
            neighbors[l].add(r)
            neighbors[r].add(l)
    return free,neighbors


def check_decision(row,nodes,level,q,single,pair,quota,expect_cover):
    assert row['level_rank']==level and decode(row['level_exact'])==q
    free,neighbors = slots(nodes,q,single,pair)
    n = len(nodes)
    assert unpack(row['available_mask'],n)==free
    assert [unpack(a,n) for a in row['adjacency_masks']]==neighbors
    if expect_cover:
        omitted = unpack(row['omitted_mask'],n)
        assert len(omitted)==n-quota and omitted<=free
        assert all((omitted-{i})<=neighbors[i] for i in omitted)
        disjoint = {nodes[i] for i in omitted}
        kept = set(nodes)-disjoint
        assert len(kept)==quota and all(single[i]<q for i in disjoint)
        assert all(v<q or kept.intersection(ij) for ij,v in pair.items())
        assert row['cover']=={'omitted_original_centers':sorted(disjoint),'selected_original_centers':sorted(kept)}
        assert not row['proof_nodes'] and row['proof_root'] is None
        return 0
    assert row['omitted_mask'] is None
    return check_dag(row['proof_nodes'],row['proof_root'],free,n-quota,neighbors)


def check_track(atlas,prior,result,proof,track):
    ids = atlas['original_reference_indices'][1:-1]
    k = QUOTAS[track]
    assert k==proof['quota']==atlas['quota'] and proof['original_centers_in_track_order']==ids
    assert proof['required_omitted_count']==len(ids)-k and len(ids)==(53,49)[track]
    unary = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
    edges = {tuple(row['original_centers']):decode(row['joint_gain_exact']) for row in atlas['pairs']}
    assert set(unary)==set(ids) and set(edges)==set(combinations(sorted(ids),2))
    assert len(edges)==len(atlas['pairs'])==prior['pair_count']==proof['pairs_reused']==result['pair_witnesses']
    levels = sorted(set(unary.values())|set(edges.values()))
    assert len(levels)==proof['number_of_witness_levels']
    q0 = decode(atlas['packing_gain_exact'])
    assert q0==decode(proof['baseline_level_exact'])
    left = levels.index(q0)
    right = len(levels)
    selected = proof['excluded']['level_rank']
    assert left<=selected<right
    q = levels[selected]
    n_nodes = check_decision(proof['excluded'],ids,selected,q,unary,edges,k,False)
    if proof['next_cover'] is not None:
        assert selected+1<len(levels)
        check_decision(proof['next_cover'],ids,selected+1,levels[selected+1],unary,edges,k,True)
    else:
        assert selected+1==len(levels)
    trace = iter(proof['search_trace'])
    for i in range(len(proof['search_trace'])):
        j = left if i==0 else (left+right)//2
        if i>0:
            assert left+1<right
        item = next(trace)
        assert item['level_rank']==j and decode(item['level_exact'])==levels[j]
        assert item['forced_singletons']==sum(v>=levels[j] for v in unary.values())
        assert item['cover_exists']==(j>selected) and item['nodes_visited']>=1
        if j>selected:
            right = j
        else:
            left = j
    assert left==selected and right==selected+1
    assert result['has_adjacent_cover']==(proof['next_cover'] is not None)
    assert n_nodes==result['proof_DAG_nodes'] and len(proof['search_trace'])==result['decision_calls']
    full = decode(atlas['base_loss_exact'])
    assert full+q0==decode(prior['support_lower_exact'])
    assert q>=q0 and result['strict_track_gain']==(q>q0)
    assert full+q==decode(result['support_lower_exact'])
    assert float(full+q0)==result['R100_support_lower'] and float(full+q)==result['cover_support_lower']
    return full+q,{'edges_checked':len(edges),'dag_nodes':n_nodes,'thresholds':len(proof['search_trace']),
                   'strict_track_gain':q>q0,'adjacent_cover_count':0 if proof['next_cover'] is None else k}


def toys(c):
    tri_edges = {(0,1):Fraction(3),(0,2):Fraction(2),(1,2):Fraction(2)}
    tri = [{*x} for x in combinations(range(3),1)]
    assert decode(c['triangle_excluded_level_exact'])==2 and all(not all(S.intersection(ij) for ij in tri_edges) for S in tri)
    cover = set(c['triangle_next_cover']['selected_original_centers'])
    assert len(cover)==1 and cover.intersection((0,1)) and set(c['triangle_next_cover']['omitted_original_centers'])==set(range(3))-cover
    C = set(c['four_cycle_cover']['selected_original_centers'])
    assert len(C)==2 and all(C.intersection((i,(i+1)%4)) for i in range(4))
    assert set(c['four_cycle_cover']['omitted_original_centers'])==set(range(4))-C
    ncases = 0
    for n in range(1,5):
        edges = list(combinations(range(n),2))
        for raw in range(1<<len(edges)):
            ns = [set() for _ in range(n)]
            for j,(a,b) in enumerate(edges):
                if raw>>j&1:
                    ns[a].add(b)
                    ns[b].add(a)
            masks = [sum(1<<i for i in v) for v in ns]
            for need in range(n+1):
                valid = {frozenset(s) for s in combinations(range(n),need) if all(b in ns[a] for a,b in combinations(s,2))}
                out = clique_decision(masks,(1<<n)-1,need)
                if valid:
                    assert frozenset(unpack(out['omitted_mask'],n)) in valid
                else:
                    assert out['omitted_mask'] is None
                    check_dag(out['proof_nodes'],out['proof_root'],set(range(n)),need,ns)
                ncases += 1
    ns = [{(i-1)%5,(i+1)%5} for i in range(5)]
    out = clique_decision([sum(1<<j for j in x) for x in ns],31,3)
    assert out['omitted_mask'] is None and any(x['reason']=='branch' for x in out['proof_nodes'])
    assert check_dag(out['proof_nodes'],out['proof_root'],set(range(5)),3,ns)==c['five_cycle_tree_nodes']
    assert ncases==c['exhaustive_small_graph_decisions']==360
    return ncases


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core = Path(__file__).parent
    root = run.parent
    p100,p99 = root/'round-100',root/'round-99'
    prior = audited_parent(p100,R100_SHA)
    r99 = audited_parent(p99,R99_SHA)
    assert r99['raw_data_sha256']==prior['raw_data_sha256']==d['raw_data_sha256']==digest(archive)==RAW_SHA
    assert d['parent_R100_result_sha256']==R100_SHA and d['parent_R100_verification_sha256']==digest(p100/'verification.json')
    status = read_json(run/'status.json')
    assert status['return_code']==0 and status['pid']==8126 and Path(status['program'])==core/'p95_reference_omission_vertex_cover.py'
    assert read_json(run/'job.json')['args']==[str(p100)]
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256']
    assert read_json(ck)=={**{k:v for k,v in d.items() if k not in ('elapsed_seconds','certification_status','checkpoint_sha256')},'stage':'track_complete'}
    assert digest(core/'p95_reference_omission_vertex_cover.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert d['new_error_witnesses']==d['main_LP_reoptimizations']==0
    toy_count = toys(d['controls'])

    name = 'restricted_dual_support'
    case = next(z for z in r99['cases'] if z['design']==name)
    p99proof = p99/case['joint_chord_proof']
    assert digest(p99proof)==case['joint_chord_proof_sha256']==prior['source_R99_proof_sha256']
    old99 = read_json(p99proof)
    p88 = root/'round-88'
    stock,A,b,target,_,_,score,_,pool,ids,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert rank95([rat(x)+z for x,z in zip(stock.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert float(-score)==d['sign_margin_nm']==prior['sign_margin_nm'] and d['first_fold_outer_nm']==prior['first_fold_outer_nm']
    assert model_digest(A,b,stock.caps)==old99['R90_original_224_row_sha256']==r90['parent_224_raw_system_sha256']
    prof,ends = exact_profiles(stock.model.coords)
    table = root/'round-90'/r90['design_file']
    assert digest(table)==r90['design_sha256']
    with np.load(table,allow_pickle=False) as f:
        np.testing.assert_array_equal(pool,f['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,f['original_constraint_input_indices'])
        refs = f[name].tolist()
    assert refs==prior['original_reference_indices']==d['original_reference_indices']==old99['original_reference_indices'] and len(refs)==112
    assert set((*ends,*ANCHORS,PEAK))<=set(refs)
    earlier = [audited_parent(root/f'round-{n}',h) for n,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omissions),seals = read_sources(earlier,root,name)
    assert seals==prior['source_proof_sha256_93_95_96_97']==old99['source_proof_sha256_93_95_96_97']
    assert all(q['original_reference_indices']==refs for q in (raw,slope,chord,omissions))
    keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
    B = A[keep].tocsr()
    assert model_digest(B,b[keep],stock.caps)==next(v for v in r90['cases'] if v['design']==name)['original_row_mask_sha256']
    theta = B.getcol(B.shape[1]-1).toarray().ravel()
    assert not np.any(theta[2*len(refs):]) and abs(stock.model.theta_signals[PEAK])==1
    stats = {}
    radii = []
    caps = {}
    assert set(d['certificates'])==set(prior['certificates'])==set(raw['certificates'])
    for name,cert in d['certificates'].items():
        old = prior['certificates'][name]
        a,f = raw['certificates'][name],chord['certificates'][name]
        L,norm = (decode(a[x]) for x in ('nominal_distance_lower_exact_nm','direction_l1_exact'))
        assert L+score==decode(cert['margin_exact_nm'])==decode(old['margin_exact_nm'])>0
        assert norm==decode(cert['norm_exact'])==decode(old['norm_exact'])>0
        records = {k:[] for k in TRACKS}
        u = {i:decode(z) for i,*z in f['adverse_reference_error_per_nm']}
        assert refs==list(u)==[row['index'] for row in a['reference_rows']]
        dr = rnd = ZERO
        for j,row in enumerate(a['reference_rows']):
            i = row['index']
            k,t,cap = prof[i]
            p,m = decode(row['q_plus']),decode(row['q_minus'])
            y = rat(theta[2*j])
            ex = stock.model.theta_signals[i]
            assert y==-rat(theta[2*j+1])==rat(float(ex))
            assert k==row['track'] and p<=0 and m<=0 and cap==decode(row['profile'])
            assert abs(ex-y)==decode(row['raw_float_theta_delta'])
            dr += (p-m)*y
            rnd -= (p+m)*abs(ex-y)
            if k in records:
                records[k].append((t,i,p-m,u[i]))
            else:
                assert i in ANCHORS and u[i]==0
        part = prof[PEAK][2]/norm
        extra = part*(abs(dr)+rnd)
        assert -dr==decode(a['theta_residual_exact'])
        assert [part*abs(dr),part*rnd]==[decode(f[x]) for x in ('theta_expansion_loss_exact','outward_rounding_loss_exact')]
        assert extra==decode(old['drift_loss_exact'])==decode(cert['drift_loss_exact'])
        tot = ZERO
        stats[name] = {}
        for k,entries in records.items():
            track = str(k)
            ra,rb = old['tracks'][track],cert['tracks'][track]
            pair = p100/ra['pair_proof']
            cover = run/rb['cover_proof']
            assert digest(pair)==ra['pair_proof_sha256'] and digest(cover)==rb['cover_proof_sha256']
            pa,cp = read_json(pair),read_json(cover)
            assert cp['R100_atlas_sha256']==digest(pair)
            assert track==cp['track']==pa['track'] and a['source_certificate_sha256']==cp['certificate_sha256']==pa['certificate_sha256']
            assert sorted(entries) and [i for _,i,_,_ in sorted(entries)]==pa['original_reference_indices']
            full = -sum(w*z for _,_,w,z in entries)
            assert full==decode(pa['base_loss_exact'])==decode(f['tracks'][track]['chord_loss_exact'])
            S,stats[name][track] = check_track(pa,ra,rb,cp,k)
            assert S<=decode(old99['certificates'][name]['tracks'][track]['global_support_interval_exact'][1])
            tot += S
        radius = (L+score)/(extra+tot/norm)
        assert radius==decode(cert['global_upper_exact_nm']) and float(radius)==cert['global_upper_nm']
        old_cap = decode(old['global_upper_exact_nm'])
        assert radius<=old_cap==decode(cert['R100_upper_exact_nm'])
        radii.append(radius)
        caps[name] = {'R100_upper_nm':float(old_cap),'R101_upper_nm':float(radius)}
    low,old_hi = map(decode,prior['new_global_radius_interval_exact_nm'])
    hi = max(radii)
    assert low<=hi<=old_hi and d['strict_global_upper_reduction']==(hi<old_hi)
    assert [low,hi]==list(map(decode,d['new_global_interval_exact_nm']))
    assert list(map(float,(low,hi)))==d['new_global_interval_nm']
    assert list(map(float,(low,old_hi)))==d['prior_global_interval_nm'] and decode(d['upper_reduction_exact_nm'])==old_hi-hi
    assert d['unchanged_equal_coverage_radius_interval_nm']==prior['unchanged_equal_coverage_radius_interval_nm']
    count = verify_acquisition_units(root)
    assert d['registered_R39_acquisitions']==count['registered_R39_acquisitions']==18
    assert d['prior_R55_replay_ids']==count['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    totals = [s for certificate in stats.values() for s in certificate.values()]
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'pair_scores_checked':sum(k['edges_checked'] for k in totals),'dag_nodes_replayed':sum(k['dag_nodes'] for k in totals),
            'thresholds_checked':sum(k['thresholds'] for k in totals),'strict_track_gains':sum(k['strict_track_gain'] for k in totals),
            'adjacent_covers_checked':sum(k['adjacent_cover_count']>0 for k in totals),'small_graph_decisions':toy_count,
            'tracks':stats,'certificate_caps':caps,'global_interval_nm':list(map(float,(low,hi))),
            'upper_reduction_nm':float(old_hi-hi),'target_P95_nm':float(score),'original_readouts':d['original_readouts'],**count}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    result = verify(args.run.resolve(),args.archive)
    atomic_json(args.output,result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
