"""Independently replay R113's original-coordinate masks and all solved layouts."""

import argparse
import base64
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import (NAMES, RESULT_SHA as R112_SHA, R107_SHA,
    R108_SHA, R109_SHA, R110_SHA, R111_SHA, archived_inputs)
from verify_reference_pooled_design_witness import provenance, signed_rows
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = '1b5396e15d62b9486c219d8210b1bf7398e888f6371fd2876ede72f30e2ba83d'
METHODS = ('augmentation_only', 'deletion_aware')
ZERO = Fraction(0)


def exact(values):
    return list(map(encode_step, values))


def witnesses(root, result):
    past = {n: audited_parent(root/f'round-{n}', h) for n, h in ((107, R107_SHA), (108, R108_SHA),
        (109, R109_SHA), (110, R110_SHA), (111, R111_SHA), (112, R112_SHA))}
    old = past[112]
    v112 = root/'round-112'/'verification.json'
    v = read_json(v112)
    assert result['R112_result_sha256'] == R112_SHA and result['R112_verification_sha256'] == digest(v112)
    fields = ('target_P95_exact_nm', 'original_reference_indices', 'original_readouts',
              'inherited_pooled_interval_exact_nm', 'registered_R39_acquisitions', 'prior_R55_replay_ids')
    assert all(result[k] == old[k] for k in fields)
    assert result['query_exact_nm'] == old['midpoint_radius_exact_nm']
    assert old['first_fold_outer_nm'] == result['physical_first_fold_nm']
    cert, tracks = provenance(root, past[108], past[107])
    clips, seeds, seen, rows, positions = archived_inputs(root, old, past[111], past[108], past[109], past[110], tracks)
    pool = []
    for t, items in enumerate(clips):
        line = {}
        for (key, j), point in items.items():
            name = f'R108-R110/{t}/{j}' if key.startswith('R108-R110:') else f'round-111/{key}'
            line[name] = point
        pool.append(line)
    seal = {**old['original_ancestor_support_artifacts'],
            **{f'round-111/{p}': h for p, h in old['R111_support_artifacts'].items()}}
    for entry in old['queries']:
        f = v112.parent/entry['file']
        key = f'round-112/{f.name}'
        assert digest(f) == v['proof_files_sha256'][f.name] == entry['sha256']
        seal[key] = entry['sha256']
        a = read_json(f)
        n, t = a['certificate'], a['track']
        line = tracks[n][t]
        assert a['original_readout_indices'] == line['ids'] and a['support']['solver_status'] == 0
        (kept, _, _), point, x, y = support_read(line, a['chosen_original_centers'], a['support'])
        assert kept not in seen[n][t]
        seen[n][t].add(kept)
        pool[t][key] = point
        rows += x
        positions += y
    assert list(map(len, pool)) == result['original_vectors_by_track'] == [99, 16]
    assert len(seal) == 111 and seal == result['archive_artifacts_sha256']
    assert rows == result['original_rows_replayed'] == 17648 and positions == result['original_positions_replayed'] == 6261

    costs = {}
    for entry in past[108]['candidate_solves']:
        f = root/'round-108'/entry['file']
        assert digest(f) == seal[f'round-108/{f.name}']
        a = read_json(f)
        if a['method'] == 'pooled_allocation':
            name = a['certificate']
            costs[name] = {}
            for t, q in enumerate(a['candidate']['tracks']):
                line, kept = tracks[name][t], seeds[name][t]
                lambdas = list(map(decode, q['support']['dual_inequality_multipliers_exact']))
                rows = [(b, j) for _, b, j in signed_rows(line['t']) if j is None or j+1 in kept]
                for lam, (b, j) in zip(lambdas, rows, strict=True):
                    assert lam >= 0
                    if j is not None:
                        i = line['ids'][j+1]
                        costs[name][i] = costs[name].get(i, ZERO) + lam*b
            assert len(costs[name]) == 51
    return past, cert, tracks, seeds, seen, pool, costs


def raw_scores(line, vectors, t):
    out = {}
    for key, u in [*vectors.items(), (f'full-calibration-anchor/{t}', line['base'])]:
        assert all(abs(z) <= 4*x*(1-x) for x, z in zip(line['t'], u, strict=True))
        violated = set()
        for row, cap, j in signed_rows(line['t']):
            q = sum(w*u[i] for i, w in row.items())
            if q > cap:
                assert j is not None and line['ids'][j+1] not in violated
                violated.add(line['ids'][j+1])
        keyset = frozenset(violated)
        loss = abs(sum(a*b for a, b in zip(line['w'], u, strict=True)))
        if keyset not in out or loss > out[keyset][0]:
            out[keyset] = (loss, key)
    return out


def cut_rows(seed, T, tables, profiles, order):
    def retain(stream):
        store = {}
        for V, (a, w), (b, q) in stream:
            if a+b > T and len(V & seed) <= 3 and (V not in store or a+b > store[V][0]):
                store[V] = (a+b, w, q)
        return store

    pairs = retain((V | W, a, b) for (V, a), (W, b) in product(*[x.items() for x in tables]))
    quotas = {}
    for k, (l, r) in profiles.items():
        p, q = (l, f'R107-floor/0/{k}'), (r, f'R107-floor/1/{51-k}')
        quotas[k] = retain([(frozenset(), p, q), *[(V, a, q) for V, a in tables[0].items()],
                            *[(W, p, b) for W, b in tables[1].items()]])

    def packed(rows):
        return [{'violated_centers': sorted(V), 'sources': [a,b], 'loss_exact': encode_step(l)}
            for V, (l,a,b) in sorted(rows.items(), key=lambda x: sum(order[j] for j in x[0]))]

    return pairs, quotas, packed


def controls(saved):
    S = {0, 1, 2}
    affected = [{2,3}, {4}]
    observed = []
    for a in (3,4,5):
        superdesign = S | {a}
        observed.append([sum(any(not (V & K) for V in affected) for K in ds) for ds in (
            [superdesign]*3, [superdesign-{i} for i in sorted(S)])])
    assert observed == saved['exclusions_per_add'] == [[3,3],[0,1],[3,3]]
    assert saved['total_exclusions'] == [sum(e[i] for e in observed) for i in (0,1)] == [6,7]
    assert saved['drop_count_masks'] == [2,5] and saved['count_cut_masks_for_add_4'] == [5,5]
    assert decode(saved['threshold_exact']) == Fraction(1,2) and saved['equality_cut_generated'] is False


def check_screen(run, record, lines, seed_local, pool, costs, threshold, results_tests, files):
    t0, t1 = [set(l['ids'][1:-1]) for l in lines]
    centers = t0 | t1
    seed = {z['ids'][i] for z, W in zip(lines, seed_local, strict=True) for i in W}
    other = centers-seed
    assert record['seed_original_centers'] == sorted(seed) and record['unselected_original_centers'] == sorted(other)
    assert len(centers) == 102 and len(seed) == len(other) == 51
    assert decode(record['strict_loss_threshold_exact']) == threshold > 0
    f = run/record['file']
    assert digest(f) == record['sha256'] and f.name == record['certificate']+'-screening-proof.json'
    files[f.name] = record['sha256']
    data = read_json(f)
    assert all(data[k] == v for k, v in record.items() if k not in ('file','sha256'))
    order = {j: 1 << i for i,j in enumerate(sorted(centers))}
    tables = [raw_scores(l, v, t) for t, (l, v) in enumerate(zip(lines,pool,strict=True))]
    count0 = len(seed & t0)
    floor = {k: (lines[0]['floor'][k],lines[1]['floor'][51-k]) for k in range(count0-3,count0+4)}
    pairs, quota, serial = cut_rows(seed, threshold, tables, floor, order)
    assert data['pair_cuts'] == serial(pairs)
    assert data['allocation_cuts'] == {str(k):serial(z) for k,z in quota.items()}
    assert data['source_masks'] == [serial({V:(l,p,'') for V,(l,p) in tab.items()}) for tab in tables]
    assert data['cut_count'] == len(pairs)+sum(map(len,quota.values()))

    def price(q):
        return sum(costs[i] for i in q)

    drop = sorted(combinations(sorted(seed),3), key=lambda q:(price(q),q))
    drop_sets = list(map(frozenset,drop))
    width = (len(drop)+7)//8
    assert data['drop_mask_bytes'] == width
    drop_digest = sha256(json.dumps(drop,separators=(',',':')).encode()).hexdigest()
    assert data['order_of_drop_triples_sha256'] == drop_digest
    full = (1 << len(drop))-1
    per_track_count = [sum(1 << i for i,D in enumerate(drop_sets) if len(D & t0)==j) for j in range(4)]
    needed = {frozenset(V & seed) for V in pairs}
    needed.update(frozenset(V & seed) for q in quota.values() for V in q)
    masks = {W: sum(1 << i for i,D in enumerate(drop_sets) if W <= D) if W else full for W in needed}
    pair_test = [(V-seed, masks[V & seed], not (V & seed)) for V in pairs]
    quota_test = {k: [(V-seed,masks[V & seed],not (V & seed)) for V in q] for k,q in quota.items()}

    def accumulate(cache, A):
        p = q = 0
        for V, marked, baseline in cache:
            if V.isdisjoint(A):
                q |= marked
                if baseline:
                    p |= marked
                    if p == full:
                        break
        return p,q

    hashes = [sha256(),sha256()]
    counts, complete = [0,0],[0,0]
    ranked = [[],[]]
    frontier = []
    candidates = {tuple(q['added']):tuple(q['deleted']) for q in results_tests
                  if q['certificate']==record['certificate'] and q['method']==METHODS[1] and q['classification']=='excluded'}
    drop_index = {D:i for i,D in enumerate(drop)}
    for A, row in zip(combinations(sorted(other),3), data['counts_by_add_triple'], strict=True):
        add = set(A)
        u, v = accumulate(pair_test,add)
        a0 = len(add & t0)
        denied = [0,0]
        chosen = [None,None]
        aug = None
        for d0, class_mask in enumerate(per_track_count):
            k = count0+a0-d0
            b,c = accumulate(quota_test[k],add)
            for arm,p in enumerate((u|b,v|c)):
                q = p & class_mask
                denied[arm] |= q
                F = class_mask & ~q
                if F:
                    if aug is None:
                        aug = [max(l for V,(l,_) in w.items() if V.isdisjoint(seed | add)) for w in tables]
                    i = (F & -F).bit_length()-1
                    L = sum(max(x,y) for x,y in zip(aug,floor[k],strict=True))
                    value = (L,price(drop[i]),A,drop[i])
                    if chosen[arm] is None or value<chosen[arm]:
                        chosen[arm] = value
        assert row == [list(A),*[v.bit_count() for v in denied]] and denied[0] & ~denied[1] == 0
        for arm,p in enumerate(denied):
            hashes[arm].update(p.to_bytes(width,'little'))
            counts[arm] += p.bit_count()
            complete[arm] += p == full
            if chosen[arm] is not None:
                ranked[arm].append(chosen[arm])
        F = full & ~denied[1]
        if A in candidates:
            b = 1 << drop_index[candidates[A]]
            assert F & b
            F ^= b
        if F:
            frontier.append({'added':list(A),'count':F.bit_count(),
                'open_drops_base64_le':base64.b64encode(F.to_bytes(width,'little')).decode()})
    assert data['add_triples'] == data['drop_triples'] == comb(51,3)
    total = comb(51,3)**2
    assert data['design_count'] == total
    assert counts[1]-counts[0] == data['additional_exclusions_from_deleted_rows'] > 0
    expected = {m:{'excluded':counts[i],'unresolved_before_actual_tests':total-counts[i],
                   'fully_excluded_adds':complete[i],'excluded_masks_sha256':hashes[i].hexdigest()} for i,m in enumerate(METHODS)}
    assert data['comparison'] == expected
    plan = {m:[{'added':list(A),'deleted':list(D),'ranking_loss_exact':encode_step(a),'delete_dual_cost_exact':encode_step(b)}
                for a,b,A,D in sorted(c)[:2]] for m,c in zip(METHODS,ranked,strict=True)}
    assert plan == data['candidate_plan']
    return {'seed_original_centers':sorted(seed),'drop_dual_costs_exact':{str(i):encode_step(costs[i]) for i in sorted(seed)},
            'drop_order_sha256':drop_digest,'drop_mask_bytes':width,'strict_loss_threshold_exact':encode_step(threshold),
            'open_after_recorded_actual_tests':sum(q['count'] for q in frontier),'open_by_add':frontier,
            'screening_counts':expected}


def check_tests(run, d, cert, tracks, seen, thresholds, files):
    f = run/d['query_plan']['file']
    assert f.name=='actual-layout-plan.json' and digest(f)==d['query_plan']['sha256']
    files[f.name]=digest(f)
    frozen=read_json(f)
    assert frozen=={s['certificate']:s['candidate_plan'] for s in d['screens']}
    cursor=iter(d['tests'])
    charged=Counter()
    records, slots, signed, positions={},[],0,0
    maximum={}
    for screen in d['screens']:
        n=screen['certificate']
        for arm in METHODS:
            for p in frozen[n][arm]:
                K=(set(screen['seed_original_centers'])-set(p['deleted']))|set(p['added'])
                assert len(K)==51 and len(p['added'])==len(p['deleted'])==3
                test=next(cursor)
                assert test['certificate']==n and test['method']==arm and all(test[q]==x for q,x in p.items())
                l,u=ZERO,ZERO
                for t, (line,s) in enumerate(zip(tracks[n],test['tracks'],strict=True)):
                    ids=line['ids']
                    C=K.intersection(ids[1:-1])
                    local=frozenset(i for i,j in enumerate(ids) if j in C)
                    assert s['track']==t and s['centers']==sorted(C) and local not in seen[n][t]
                    key=(n,t,local)
                    f=run/s['file']
                    assert digest(f)==s['sha256'] and s['status']==0
                    charged[arm]+=1
                    if key not in records:
                        a=read_json(f)
                        assert f.name==f'support-{len(records)+1:02d}.json'
                        assert (a['certificate'],a['track'],a['reference_indices'],a['centers'])==(n,t,ids,sorted(C))
                        assert a['support']['solver_status']==0 and 0<a['elapsed_seconds']<=d['wall_seconds']
                        (W,b,c),_,r,m=support_read(line,C,a['support'])
                        assert (W,r,m)==(local,a['original_signed_rows_replayed'],a['original_positions_replayed'])
                        records[key]=(max(b,line['floor'][len(W)]),c,f.name)
                        files[f.name]=s['sha256']
                        signed+=r
                        positions+=m
                    b,c,path=records[key]
                    assert f.name==path and s['support_exact']==exact((b,c))
                    l+=b
                    u+=c
                    slots.append({'certificate':n,'method':arm,**p,**s})
                assert test['support_exact']==exact((l,u)) and u>=l>thresholds[n]
                assert sum(len(a['centers']) for a in test['tracks'])==51 and test['classification']=='excluded'
                c=cert[n]
                interval=[c['margin']/(c['extra']+v/c['norm']) for v in (u,l)]
                assert test['tolerance_interval_exact_nm']==exact(interval)
                maximum[n,arm]=max(interval[-1],maximum.get((n,arm),ZERO))
    assert next(cursor,None) is None and slots==d['support_slots']
    assert dict(charged)==d['charged_slots']==dict.fromkeys(METHODS,8)
    assert len(records)==d['distinct_LPs']==8 and len(slots)==16
    return signed,positions,{n:{m:float(maximum[n,m]) for m in METHODS} for n in NAMES}


def verify(run, raw):
    d=checked_result(run,RESULT_SHA)
    h,s=[read_json(run/k) for k in ('job.json','status.json')]
    core=Path(__file__).resolve().parent
    assert (s['pid'],s['identity'],s['return_code'])==(13388,'9719923',0)
    assert s['program']==h['program']==str(core/'p95_reference_three_exchange_witness_cuts.py')
    assert h['args']==[str(run.parent/'round-112')]
    assert digest(Path(h['program']))==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    assert digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k not in ('wall_seconds','analysis_status','checkpoint_sha256')}
    assert d['stage']==d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert all(d[k]==v for k,v in {'reserve_seconds':16,'per_LP_seconds':4,'selected_total_chords':51,
        'exchange_count_per_design':3,'max_track_slots_per_arm':8,'stopped_for_time_budget':False}.items())
    assert not any(d[k] for k in ('new_real_acquisitions','new_simulated_acquisitions','new_independent_calibrations','raw_rasters_rescored'))
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    controls(d['controls'])
    past,cert,tracks,seeds,seen,pool,costs=witnesses(run.parent,d)
    query=decode(d['query_exact_nm'])
    threshold={n:c['norm']*(c['margin']/query-c['extra']) for n,c in cert.items()}
    proof={}
    signed,positions,radii=check_tests(run,d,cert,tracks,seen,threshold,proof)
    assert [a['certificate'] for a in d['screens']]==list(NAMES)
    frontier={n:check_screen(run,s,tracks[n],seeds[n],pool,costs[n],threshold[n],d['tests'],proof)
              for n,s in zip(NAMES,d['screens'],strict=True)}
    final={n:{'outcome':'unresolved','unresolved_after_deletion_aware_actual_tests':f['open_after_recorded_actual_tests']}
           for n,f in frontier.items()}
    assert final==d['decisions'] and d['pooled_interval_exact_nm']==d['inherited_pooled_interval_exact_nm']
    assert list(map(float,map(decode,d['pooled_interval_exact_nm'])))==d['pooled_interval_nm']
    assert read_json(run/'run.log')=={'status':'completed','decisions':final,'distinct_LPs':8}
    assert set(proof)=={p.name for p in run.glob('*proof.json')}|{p.name for p in run.glob('support-*.json')}|{'actual-layout-plan.json'}
    g=run/'verified-three-exchange-frontier.json'
    atomic_json(g,{'R113_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],
        'selected_total_chords':51,'exchange_count_per_design':3,'certificates':frontier})
    proof[g.name]=digest(g)
    acquisition=verify_acquisition_units(run.parent)
    assert acquisition['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquisition['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'verification_status':'completed','result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,
        'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proof,
        'proof_artifacts':len(proof),'input_support_records':sum(d['original_vectors_by_track']),
        'input_signed_rows_replayed':d['original_rows_replayed'],'input_positions_replayed':d['original_positions_replayed'],
        'new_support_LPs_replayed':8,'new_support_signed_rows_replayed':signed,'new_support_positions_replayed':positions,
        'designs_replayed_by_seed':comb(51,3)**2,'add_sets_replayed_by_seed':comb(51,3),'recorded_slots':d['charged_slots'],
        'counts':{n:f['screening_counts'] for n,f in frontier.items()},'unresolved':final,
        'maximum_tested_radius_upper_nm':radii,'pooled_interval_nm':d['pooled_interval_nm'],
        'open_add_counts':{n:len(f['open_by_add']) for n,f in frontier.items()},
        **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
        **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    v=verify(a.run.resolve(),a.raw)
    atomic_json(a.output,v)
    print(json.dumps({k:x for k,x in v.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
