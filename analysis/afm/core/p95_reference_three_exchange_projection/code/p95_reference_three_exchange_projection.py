"""Solve shared augmentation projections on the verified R113 frontier."""

import argparse
import base64
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_three_exchange_witness_cuts import (MODES, NAMES, RAW_ARCHIVE, bitset,
    compile_masks, drop_index, evaluate, indices, make_cuts, read_library, scores, tolerance)
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import RESULT_SHA as R112_SHA
from verify_reference_three_exchange_witness_cuts import RESULT_SHA as R113_SHA
from verify_reference_two_exchange_superdesign import profile, support_read


MAX_PROJECTIONS, TOTAL_SECONDS, RESERVE = 256, 120., 24.
ZERO = Fraction(0)


def exact(values):
    return list(map(encode_step, values))


def controls():
    F = Fraction
    line = {'t':[ZERO,F(3,8),F(5,8),F(1)], 'w':[ZERO,F(1),F(-1),ZERO]}
    u = [[ZERO,-F(15,64),F(15,64),ZERO], [ZERO,F(3,16),F(15,16),ZERO],
         [ZERO,-F(15,16),-F(3,16),ZERO]]
    observed = [profile(line,x) for x in u]
    assert observed == [(frozenset(),F(15,32)),(frozenset({2}),F(3,4)),(frozenset({1}),F(3,4))]
    cut = F(5,8)
    assert observed[0][1] < cut < min(a for _,a in observed[1:])
    assert F(3,4)==F(2,5)*F(15,16)+F(3,8) and F(15,32)==F(3,4)/F(8,5)
    return {'target_exact':encode_step(cut),'augmented_support_exact':encode_step(observed[0][1]),
            'actual_support_exact':exact(q for _,q in observed[1:]),'shared_augmented_projections':1,
            'excluded_actual_designs':[0,2], 'equality_is_attained': F(3,4)<=F(3,4)}


def original_evidence(parent, result):
    receipt = read_json(parent/'archive_receipt.json')
    v = read_json(parent/'verification.json')
    frontier_path = parent/'verified-three-exchange-frontier.json'
    frontier_sha = digest(frontier_path)
    assert frontier_sha == v['proof_files_sha256'][frontier_path.name] == receipt['frontier_sha256']
    assert result['analysis_status']=='completed' and v['verification_status']=='completed'
    frontier = read_json(frontier_path)
    assert frontier['R113_result_sha256']==R113_SHA and frontier['query_exact_nm']==result['query_exact_nm']
    assert frontier['selected_total_chords']==51 and frontier['exchange_count_per_design']==3
    older = parent.parent/'round-112'
    old = audited_parent(older, R112_SHA)
    cert, tracks, seeds, vectors, registry, costs, files, nrows, npos = read_library(older, old)
    new = sorted(p for p in v['proof_files_sha256'] if p.startswith('support-'))
    assert len(new)==v['new_support_LPs_replayed']==8
    for name in new:
        f = parent/name
        assert digest(f)==v['proof_files_sha256'][name]
        s = read_json(f)
        n,t = s['certificate'],s['track']
        line=tracks[n][t]
        assert s['reference_indices']==line['ids'] and s['support']['solver_status']==0
        item,point,r,k=support_read(line,s['centers'],s['support'])
        source=f'{parent.name}/{name}'
        registry[n][t].append(item)
        vectors[t][source]=point
        files[source]=digest(f)
        nrows+=r
        npos+=k
    assert sum(map(len,vectors))==123 and (nrows,npos)==(18888,6685)
    assert result['original_readouts']==old['original_readouts'] and len(result['original_reference_indices'])==112
    return cert,tracks,seeds,vectors,registry,costs,files,frontier,frontier_sha


def geometry(n, lines, seeds, costs, history):
    t0,t1=[set(z['ids'][1:-1]) for z in lines]
    bits={j:1<<i for i,j in enumerate(sorted(t0|t1))}
    chosen=set(history['seed_original_centers'])
    assert len(bits)==102 and len(chosen)==51
    assert chosen=={z['ids'][i] for z,P in zip(lines,seeds,strict=True) for i in P}
    assert costs=={int(j):decode(v) for j,v in history['drop_dual_costs_exact'].items()}
    D=sorted(combinations(sorted(chosen),3),key=lambda W:(sum(costs[i] for i in W),W))
    assert sha256(json.dumps(D,separators=(',',':')).encode()).hexdigest()==history['drop_order_sha256']
    present=bitset(chosen,bits)
    p0=bitset(t0,bits)
    membership,counts,width=drop_index(D,{j:bits[j] for j in chosen},p0)
    assert width==history['drop_mask_bytes'] and len(D)==20825
    full=(1<<len(D))-1
    cohorts=[]
    for row in history['open_by_add']:
        A=tuple(row['added'])
        assert A==tuple(sorted(set(A))) and len(A)==3 and set(A)<=set(bits)-chosen
        packed=base64.b64decode(row['open_drops_base64_le'],validate=True)
        F=int.from_bytes(packed,'little')
        assert len(packed)==width and not F & ~full and F.bit_count()==row['count']>0
        aug=chosen|set(A)
        K=tuple((n,t,frozenset(i for i,j in enumerate(z['ids']) if j in aug)) for t,z in enumerate(lines))
        assert sum(len(key[2]) for key in K)==54
        a=bitset(A,bits)
        cohorts.append({'adds':A,'indexed_adds':a,'count0':(a&p0).bit_count(),'frontier':F,'keys':K})
    assert [c['adds'] for c in cohorts]==sorted({c['adds'] for c in cohorts})
    assert sum(c['frontier'].bit_count() for c in cohorts)==history['open_after_recorded_actual_tests']
    return {'bits':bits,'seed':present,'seed_count0':len(chosen&t0),'drop_counts':counts,
            'membership':membership,'full':full,'width':width,'cohorts':cohorts}


def projection_bounds(key, tracks, evidence, table, bits):
    n,t,K=key
    line=tracks[n][t]
    active=bitset((line['ids'][i] for i in K),bits)
    inherited=evidence[n][t]
    lo=max([a for V,(a,_) in table.items() if not V & active]+[a for P,a,_ in inherited if K<=P])
    hi=min([line['zero'],*[b for P,_,b in inherited if P<=K]])
    assert ZERO<lo<=hi
    return lo,hi


def screen(n, g, tracks, cert, evidence, vectors, T, output, label):
    lines=tracks[n]
    bits=g['bits']
    ids={v:i for i,v in bits.items()}
    tables=scores(lines,vectors,bits)
    seed=g['seed']
    c0=g['seed_count0']
    m,full=g['membership'],g['full']
    pair,quota=make_cuts(lines,tables,seed,c0,T)
    always=compile_masks(pair,seed,m,full)
    special={k:compile_masks(Q,seed,m,full) for k,Q in quota.items()}
    bounds={key:projection_bounds(key,tracks,evidence,tables[key[1]],bits)
            for key in {k for q in g['cohorts'] for k in q['keys']}}
    counts=[0,0]
    remaining_groups=[0,0]
    aug_status=Counter()
    rows=[]
    by_baseline={}
    for q in g['cohorts']:
        A,a,F=q['adds'],q['indexed_adds'],q['frontier']
        ref=q['keys']
        lo,hi=map(sum,zip(*(bounds[k] for k in ref),strict=True))
        status='attained_54_only' if hi<=T else 'excluded_by_54' if lo>T else 'unresolved_54'
        aug_status[status]+=1
        baseline,aware=evaluate(always,a)
        masks=[0,0]
        for d0,D in enumerate(g['drop_counts']):
            k=c0+q['count0']-d0
            p,r=evaluate(special[k],a)
            masks[0]|=F & D & (baseline|p)
            masks[1]|=F & D & (aware|r)
        allowed=[F & ~b for b in masks]
        assert not masks[0] & ~masks[1]
        assert lo<=T or not any(allowed)
        by_baseline[A]=allowed[0]
        for i in range(2):
            counts[i]+=masks[i].bit_count()
            remaining_groups[i]+=bool(allowed[i])
        rows.append({'added':list(A),'original_open':F.bit_count(),'augmented_support_exact':exact((lo,hi)),
            'augmented_tolerance_exact_nm':exact(tolerance(cert[n],x) for x in (hi,lo)),
            'augmented_status':status,'remaining':dict(zip(MODES,[i.bit_count() for i in allowed],strict=True)),
            'open_drop_masks_base64_le':dict(zip(MODES,[base64.b64encode(i.to_bytes(g['width'],'little')).decode()
                                                      for i in allowed],strict=True))})

    def encode_cuts(M):
        return [{'violated_centers':[ids[i] for i in indices(V)],'loss_exact':encode_step(l),'sources':[p,q]}
                for V,(l,p,q) in sorted(M.items())]

    start=sum(q['frontier'].bit_count() for q in g['cohorts'])
    summary={'certificate':n,'original_unresolved':start,'original_cohorts':len(g['cohorts']),
             'augmented_projections':len(bounds),'augmented_group_status':dict(aug_status),
             'comparison':{m:{'newly_excluded':e,'remaining':start-e,'groups_remaining':k}
                           for m,e,k in zip(MODES,counts,remaining_groups,strict=True)}}
    f=output/f'{n}-{label}-projection-proof.json'
    atomic_json(f,{**summary,'cohorts':rows,'pair_cuts':encode_cuts(pair),
        'allocation_cuts':{str(k):encode_cuts(Q) for k,Q in quota.items()},
        'source_masks':[encode_cuts({V:(l,w,'') for V,(l,w) in row.items()}) for row in tables],
        'projection_support_intervals':[{'track':t,'centers':sorted(lines[t]['ids'][i] for i in K),
            'support_exact':exact(bounds[n,t,K])} for _,t,K in sorted(bounds,key=lambda z:(z[1],sorted(z[2])))]})
    return {**summary,'file':f.name,'sha256':digest(f)},by_baseline


def projection_plan(geom, tracks, inherited, active):
    cardinality, groups = Counter(),Counter()
    for n,g in geom.items():
        for q in g['cohorts']:
            F=active[n][q['adds']]
            if F:
                for key in q['keys']:
                    cardinality[key]+=F.bit_count()
                    groups[key]+=1

    def centers(key):
        n,t,K=key
        return sorted(tracks[n][t]['ids'][i] for i in K)

    keys=sorted(cardinality,key=lambda k:(-cardinality[k],-groups[k],k[0],k[1],centers(k)))
    return [(key,{'ordinal':i,'certificate':key[0],'track':key[1],'centers':centers(key),
             'covered_remaining_designs':cardinality[key],'covered_add_groups':groups[key],
             'cached':any(K==key[2] for K,_,_ in inherited[key[0]][key[1]])}) for i,key in enumerate(keys,1)]


def main():
    started=time.monotonic()
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    parent,output=args.parent.resolve(),args.output.resolve()
    recent=audited_parent(parent,R113_SHA)
    here=Path(__file__).resolve().parent
    (output/'protocol.md').write_bytes((here/'protocol.md').read_bytes())
    original=recent['pooled_interval_exact_nm']
    state={'R113_result_sha256':R113_SHA,'R113_verification_sha256':digest(parent/'verification.json'),
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(here/'protocol.md'),
           'theory_sha256':digest(here/'theory.md'),'query_exact_nm':recent['query_exact_nm'],
           'target_P95_exact_nm':recent['target_P95_exact_nm'],'original_readouts':recent['original_readouts'],
           'original_reference_indices':recent['original_reference_indices'],'selected_total_chords':51,
           'augmented_chords':54,'exchange_count_per_design':3,'per_seed_original_designs':433680625,
           'per_LP_seconds':LP_SECONDS,'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,
           'max_distinct_new_projection_LPs':MAX_PROJECTIONS,'controls':controls(),
           'inherited_pooled_interval_exact_nm':original,'pooled_interval_nm':[float(decode(x)) for x in original],
           'registered_R39_acquisitions':recent['registered_R39_acquisitions'],'prior_R55_replay_ids':recent['prior_R55_replay_ids'],
           'new_real_acquisitions':0,'new_independent_calibrations':0,'new_simulated_acquisitions':0,'raw_rasters_rescored':0}
    cp=output/'checkpoint.json'

    def save(stage, **extra):
        state.update(extra, stage=stage)
        atomic_json(cp,state)

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        cert,tracks,seeds,vectors,library,costs,files,frontier,h=original_evidence(parent,recent)
        q=decode(state['query_exact_nm'])
        threshold={n:c['norm']*(c['margin']/q-c['extra']) for n,c in cert.items()}
        assert all(t>0 for t in threshold.values())
        geom={n:geometry(n,tracks[n],seeds[n],costs[n],frontier['certificates'][n]) for n in NAMES}
        assert [len(g['cohorts']) for g in geom.values()]==[64,120]
        assert [sum(x['frontier'].bit_count() for x in g['cohorts']) for g in geom.values()]==[1041490,1796829]
        save('frontier_checked',raw_data_sha256=RAW_SHA,original_frontier_sha256=h,
             original_support_records_by_track=list(map(len,vectors)),original_support_artifact_sha256=files)
        initial={}
        active={}
        for n,g in geom.items():
            initial[n],active[n]=screen(n,g,tracks,cert,library,vectors,threshold[n],output,'archive-only')
        plan=projection_plan(geom,tracks,library,active)
        f=output/'projection-query-plan.json'
        atomic_json(f,{'archive_only_comparison':initial,'queries':[z for _,z in plan]})
        save('planned',archive_only_comparison=initial,query_plan={'file':f.name,'sha256':digest(f),'count':len(plan)})
        solves=[]
        reused=[]
        stopped=None
        for key,row in plan:
            n,t,K=key
            line=tracks[n][t]
            if row['cached']:
                reused.append(row['ordinal'])
                continue
            if len(solves)>=MAX_PROJECTIONS:
                stopped='projection_slot_cap'
                break
            if time.monotonic()-started+LP_SECONDS+RESERVE>TOTAL_SECONDS:
                stopped='matched_time_limit'
                break
            start=time.monotonic()
            _,_,raw=support(line['t'],line['w'],K,line['base'],line['zero'])
            seconds=time.monotonic()-start
            item,point,r,m=support_read(line,row['centers'],raw)
            assert item[0]==K
            p=output/f'projection-{row["ordinal"]:03d}.json'
            atomic_json(p,{**row,'original_reference_indices':line['ids'],'support':raw,'elapsed_seconds':seconds,
                'signed_rows_replayed':r,'positions_replayed':m})
            seal=digest(p)
            library[n][t].append(item)
            vectors[t][p.name]=point
            solves.append({**row,'file':p.name,'sha256':seal,'solver_status':raw['solver_status'],
                           'bounds_exact':exact(item[1:])})
            save('projection_supports',new_supports=solves,archive_reuse_ordinals=reused)
        final={}
        decisions={}
        for n,g in geom.items():
            final[n],_=screen(n,g,tracks,cert,library,vectors,threshold[n],output,'matched-projections')
            end=final[n]['comparison'][MODES[1]]['remaining']
            for m in MODES:
                assert final[n]['comparison'][m]['remaining']<=initial[n]['comparison'][m]['remaining']
            decisions[n]={'outcome':'at_least_four_if_reachable' if end==0 else 'unresolved',
                          'remaining':end}
        save('completed',new_supports=solves,archive_reuse_ordinals=reused,stop_reason=stopped,
             new_distinct_LPs=len(solves),comparison=final,decisions=decisions)
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=state['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':state['stage'],'wall_seconds':time.monotonic()-started,'checkpoint_sha256':digest(cp)}
    atomic_json(output/'results.json',result)
    print(json.dumps({'status':result['analysis_status'],'decisions':result.get('decisions'),
                      'new_distinct_LPs':result.get('new_distinct_LPs')}))


if __name__=='__main__':
    main()
