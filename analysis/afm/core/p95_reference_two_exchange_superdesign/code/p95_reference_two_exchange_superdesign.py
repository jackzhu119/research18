"""Bound two-exchange AFM layouts through their add-two calibration supersets."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_pooled_design_witness import R107_SHA, load_tracks, radius_for
from p95_reference_single_exchange import collect_primals, original_chord_rows
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA
from verify_reference_query_cartesian_closure import RESULT_SHA as R110_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA


R110_VERIFICATION_SHA = 'ffc8a5732c5ce3634646bc34ab3ebb365caff37b67e79d8b2dd59e8617a5062a'
MODES = ('nested_support_propagation','feasible_witness_propagation')
ZERO,ONE = Fraction(0),Fraction(1)
SLOTS, TOTAL_LIMIT, RESERVE = 12,120.,16.
CERTIFICATES = ('R89_transported','R90_reoptimized')


def packed(v):
    return list(map(encode_step,v))


def decision(lower,upper,cap):
    assert 0<lower<=upper and cap>0
    if lower>cap:
        return 'excluded'
    return 'attained' if upper<=cap else 'unresolved'


def support_enclosure(line,K,proofs,witnesses):
    lower,upper=line['floor'][len(K)],line['zero']
    for Z,l,u in proofs:
        if K<=Z:
            lower=max(lower,l)
        if Z<=K:
            upper=min(upper,u)
    lower=max([lower,*(a for invalid,a in witnesses if not K.intersection(invalid))])
    assert 0<lower<=upper
    return lower,upper


def controls():
    t=[Fraction(i,4) for i in range(5)]
    u=[4*v*(1-v) for v in t]
    x=dict(t=t,w=[ZERO,ZERO,-ONE,ZERO,ZERO],zero=ONE,floor=[Fraction(1,4)]*4)
    a,b,proof=support(t,x['w'],(1,),u,ONE)
    assert a==b==ONE and proof['solver_status']==0
    example=[(frozenset({1}),a,b)]
    sibling=frozenset({3})
    witness=collect_primals(x,original_chord_rows(x),[list(map(decode,proof['adverse_errors_exact']))])
    plain=support_enclosure(x,sibling,example,[])
    reuse=support_enclosure(x,sibling,example,witness)
    assert plain==(Fraction(1,4),ONE) and reuse==(ONE,ONE)
    assert support_enclosure(x,frozenset(),example,[])==(ONE,ONE)
    assert support_enclosure(x,frozenset({1,3}),example,[])==(Fraction(1,4),ONE)
    assert decision(ONE,ONE,ONE)=='attained' and decision(ONE,ONE,Fraction(3,4))=='excluded'
    assert comb(51,2)==1275
    return {'nested_base_exact':packed(plain),'nonnested_witness_exact':packed(reuse),
            'subset_lower_exact':encode_step(ONE),'superset_upper_exact':encode_step(ONE),
            'at_exact_limit':'attained','add_pairs':comb(51,2),'two_exchange_designs_per_seed':comb(51,2)**2}


def load_archives(parent,old,r107,r108,r109,state):
    lines=load_tracks(parent.parent/'round-107',r107,state)
    assert state['original_reference_indices']==old['original_reference_indices']
    assert len(state['original_reference_indices'])==112
    registry={n:{t:[] for t in (0,1)} for n in CERTIFICATES}
    points={t:[] for t in (0,1)}
    known={n:{t:set() for t in (0,1)} for n in CERTIFICATES}
    seeds={}
    seals={}
    index={t:{i:j for j,i in enumerate(lines[CERTIFICATES[0]][t]['ids'])} for t in (0,1)}
    assert all(lines[n][t]['ids']==list(index[t]) for n in CERTIFICATES for t in (0,1))

    def add(n,t,sites,proof):
        K=frozenset(index[t][i] for i in sites)
        assert len(K)==len(sites) and all(0<j<len(index[t])-1 for j in K)
        lo,hi=map(decode,proof['max_loss_interval_exact'])
        assert proof['solver_status']==0 and 0<lo<=hi
        registry[n][t].append((K,lo,hi))
        known[n][t].add(K)
        points[t].append(tuple(map(decode,proof['adverse_errors_exact'])))
        return K

    def artifact(folder,ver,ref):
        p=folder/ref['file']
        d=digest(p)
        assert d==ref['sha256']==ver['proof_files_sha256'][p.name]
        seals[f'{folder.name}/{p.name}']=d
        return read_json(p)

    p108=parent.parent/'round-108'
    v108=read_json(p108/'verification.json')
    assert digest(p108/'verification.json')==read_json(p108/'archive_receipt.json')['verification_sha256']
    for rec in r108['candidate_solves']:
        x=artifact(p108,v108,rec)
        n=x['certificate']
        case=x['candidate']
        K=[]
        for t,record in enumerate(case['tracks']):
            assert record['original_reference_indices']==lines[n][t]['ids']
            K.append(add(n,t,record['chosen_original_centers'],record['support']))
        if x['method']=='pooled_allocation':
            assert decode(case['radius_interval_exact_nm'][1])<decode(old['midpoint_radius_exact_nm'])
            seeds[n]=tuple(K)
    assert {n:list(map(len,K)) for n,K in seeds.items()}=={CERTIFICATES[0]:[20,31],CERTIFICATES[1]:[22,29]}
    p109=parent.parent/'round-109'
    v109=read_json(p109/'verification.json')
    assert digest(p109/'verification.json')==read_json(p109/'archive_receipt.json')['verification_sha256']
    for rec in r109['queries']:
        if rec['new_LP']:
            x=artifact(p109,v109,rec)
            n,t=x['certificate'],x['track']
            assert x['original_reference_indices']==lines[n][t]['ids']
            add(n,t,x['centers'],x['proof'])
    v110=read_json(parent/'verification.json')
    assert digest(parent/'verification.json')==R110_VERIFICATION_SHA
    assert (v110['cases_excluded'],v110['one_exchange_designs_excluded'])==(84,5202)
    for rec in old['queries']:
        if rec['new_LP']:
            x=artifact(parent,v110,rec)
            t=x['key'][0]
            n=CERTIFICATES[1]
            assert x['original_reference_indices']==lines[n][t]['ids']
            add(n,t,x['retained_centers'],x['support'])
    assert len(seals)==66 and sum(len(w) for w in points.values())==70
    shapes={n:{t:original_chord_rows(lines[n][t]) for t in (0,1)} for n in CERTIFICATES}
    fixed={n:{t:collect_primals(lines[n][t],shapes[n][t],points[t]) for t in (0,1)} for n in CERTIFICATES}
    state['archived_support_artifacts_sha256']=seals
    state['archived_support_count']=sum(len(w) for w in points.values())
    state['archived_basis_by_certificate']={n:[[lines[n][t]['ids'][j] for j in sorted(K)] for t,K in enumerate(Y)]
                                           for n,Y in seeds.items()}
    return lines,registry,known,seeds,shapes,fixed


def candidate_geometry(lines,seed):
    holes=[(t,i) for t,z in enumerate(lines) for i in range(1,len(z['t'])-1) if i not in seed[t]]
    assert len(holes)==sum(map(len,seed))==51
    geometry={}
    cases=[]
    for p in combinations(holes,2):
        keys=tuple((t,tuple(sorted(i for a,i in p if a==t))) for t in (0,1))
        for t,D in keys:
            geometry[t,D]=seed[t]|frozenset(D)
        sites=[[t,lines[t]['ids'][j]] for t,j in p]
        cases.append((len(cases)+1,sites,keys))
    assert len(cases)==comb(51,2)
    return geometry,cases


def bound_table(lines,G,seed_records,old_witness,new_records,new_witness):
    rounds={}
    for k,K in G.items():
        t,_=k
        rounds[k]=support_enclosure(lines[t],K,[*seed_records[t],*new_records[t]],
                                    [*old_witness[t],*new_witness[t]])
    return rounds


def scores(cases,table,certificate,cap):
    R=[]
    for i,sites,keys in cases:
        lo,hi=(sum(table[a][d] for a in keys) for d in (0,1))
        R.append({'id':i,'added_original_centers':sites,'keys':keys,'support_exact':packed((lo,hi)),
                  'classification':decision(lo,hi,cap)})
    n=Counter(x['classification'] for x in R)
    l=min(decode(x['support_exact'][0]) for x in R)
    h=min(decode(x['support_exact'][1]) for x in R)
    v=(radius_for(h,certificate),radius_for(l,certificate))
    return {'counts':{x:n[x] for x in ('excluded','attained','unresolved')},
            'minimum_augmented_support_interval_exact':packed((l,h)),
            'best_augmented_radius_interval_exact_nm':packed(v),'best_augmented_radius_interval_nm':list(map(float,v)),
            'corresponding_two_exchange_designs_excluded':n['excluded']*comb(51,2),'designs':R}


def query_plan(lines,G,summary,table,seen):
    pending=Counter(key for item in summary['designs'] if item['classification']=='unresolved' for key in item['keys'])
    unqueried=[key for key in pending if G[key] not in seen[key[0]] and table[key][0]<table[key][1]]
    chosen=sorted(unqueried,key=lambda k:(-pending[k],table[k][0]-table[k][1],k[0],
                                         tuple(lines[k[0]]['ids'][j] for j in k[1])))[:SLOTS]
    printable=[]
    for t,A in chosen:
        kept=sorted(G[t,A])
        printable.append({'track':t,'added_original_centers':[lines[t]['ids'][j] for j in A],
                          'retained_original_centers':[lines[t]['ids'][j] for j in kept],
                          'pending_degree':pending[t,A],'initial_support_exact':packed(table[t,A])})
    return chosen,printable


def run(parent,out,started,state,old,r108,r109,r107,r105):
    lines,original,already,seeds,shape,prior_w=load_archives(parent,old,r107,r108,r109,state)
    cert=r105['certificates']
    query=decode(old['midpoint_radius_exact_nm'])
    empty={t:[] for t in (0,1)}
    all_geom={}
    plan_choices={}
    export_plan={}
    limit={}
    for n in CERTIFICATES:
        m,p,d=(decode(cert[n][x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact'))
        limit[n]=p*(m/query-d)
        G,C=candidate_geometry(lines[n],seeds[n])
        table=bound_table(lines[n],G,original[n],prior_w[n],empty,empty)
        start=scores(C,table,cert[n],limit[n])
        old_path=out/f'{n}-archive-only.json'
        atomic_json(old_path,{'certificate':n,'support_threshold_exact':encode_step(limit[n]),**start})
        plan_choices[n],listed=query_plan(lines[n],G,start,table,already[n])
        export_plan[n]={'start_file':old_path.name,'start_sha256':digest(old_path),'initial_counts':start['counts'],
                        'planned_queries':listed}
        all_geom[n]=(G,C)
    plan=out/'query-plan.json'
    atomic_json(plan,{'certificates':export_plan,'slots_per_certificate_and_method':SLOTS,'methods':MODES,
                      'query_exact_nm':old['midpoint_radius_exact_nm'],'slot_reuse_for_methods':True})
    state['query_plan']={'file':plan.name,'sha256':digest(plan),'distinct_planned':sum(map(len,plan_choices.values()))}
    state['archive_only']=export_plan
    cp=out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'plan_frozen'})
    new_records={n:{t:[] for t in (0,1)} for n in CERTIFICATES}
    new_points={t:[] for t in (0,1)}
    for slot in range(SLOTS):
        names=[n for n in CERTIFICATES if len(plan_choices[n])>slot]
        if not names or TOTAL_LIMIT-(time.monotonic()-started)<RESERVE+LP_SECONDS*len(names):
            break
        for n in names:
            key=plan_choices[n][slot]
            t,A=key
            K=all_geom[n][0][key]
            z=lines[n][t]
            a,b,proof=support(z['t'],z['w'],tuple(sorted(K)),z['base'],z['zero'])
            new_records[n][t].append((K,a,b))
            new_points[t].append(tuple(map(decode,proof['adverse_errors_exact'])))
            path=out/f'{n}-support-{slot+1:02d}.json'
            atomic_json(path,{'certificate':n,'slot':slot+1,'track':t,
                              'added_original_centers':[z['ids'][i] for i in A],
                              'retained_original_centers':[z['ids'][i] for i in sorted(K)],
                              'original_reference_indices':z['ids'],'support':proof})
            state['queries'].append({'certificate':n,'slot':slot+1,'track':t,'file':path.name,'sha256':digest(path),
                                     'solver_status':proof['solver_status'],'charged_methods':list(MODES)})
        atomic_json(cp,{**state,'stage':'shared_queries'})
    compare={}
    for n in CERTIFICATES:
        recent={t:collect_primals(lines[n][t],shape[n][t],new_points[t]) for t in (0,1)}
        G,C=all_geom[n]
        stats={}
        for method,extra in zip(MODES,(empty,recent),strict=True):
            table=bound_table(lines[n],G,original[n],prior_w[n],new_records[n],extra)
            z=scores(C,table,cert[n],limit[n])
            fn=out/f'{n}-{method}.json'
            atomic_json(fn,{'certificate':n,'method':method,'support_threshold_exact':encode_step(limit[n]),**z})
            stats[method]={k:v for k,v in z.items() if k!='designs'}
            stats[method]['file'],stats[method]['sha256']=fn.name,digest(fn)
        a,b=(stats[m]['counts'] for m in MODES)
        assert a['excluded']<=b['excluded'] and a['attained']==b['attained']
        compare[n]=stats
    state['comparison']=compare
    state['original_query_proved_to_require_more_than_two_exchanges']={
        m:all(q[m]['counts']['excluded']==1275 for q in compare.values()) for m in MODES}
    state['augmented_constraint_count']=53
    state['two_exchange_designs_per_seed']=comb(51,2)**2
    state['inherited_pooled_interval_exact_nm']=old['pooled_interval_exact_nm']
    state['inherited_pooled_interval_nm']=old['pooled_interval_nm']
    state['actual_distinct_support_solves']=len(state['queries'])
    atomic_json(cp,{**state,'stage':'completed'})


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    start=time.monotonic()
    parent,out=a.parent,a.output
    old=audited_parent(parent,R110_SHA)
    r108,r109,r107,r105=[audited_parent(parent.parent/f'round-{i}',h)
                        for i,h in ((108,R108_SHA),(109,R109_SHA),(107,R107_SHA),(105,R105_SHA))]
    assert old['one_exchange_excluded'] and old['raw_data_sha256']==r109['raw_data_sha256']==RAW_SHA
    assert old['pooled_interval_exact_nm']==r109['pooled_interval_exact_nm'] and old['new_real_acquisitions']==0
    core=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keep=('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
          'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions','original_reference_indices')
    state={k:old[k] for k in keep}
    state.update(R110_result_sha256=R110_SHA,R110_verification_sha256=R110_VERIFICATION_SHA,program_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),selected_total_chords=51,
                 total_seconds=TOTAL_LIMIT,per_LP_seconds=LP_SECONDS,reserve_seconds=RESERVE,queries=[],
                 new_independent_calibrations=0,raw_rasters_rescored=0)
    checkpoint=out/'checkpoint.json'
    atomic_json(checkpoint,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_LIMIT-(time.monotonic()-start)))
    try:
        state['controls']=controls()
        run(parent,out,start,state,old,r108,r109,r107,r105)
        outcome=('completed' if len(state['queries'])==state['query_plan']['distinct_planned'] else 'partial_matched_slots')
    except TimeoutError:
        state=read_json(checkpoint)
        outcome='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    x={**state,'analysis_status':outcome,'checkpoint_sha256':digest(checkpoint),'wall_seconds':time.monotonic()-start}
    atomic_json(out/'results.json',x)
    counts={n:{m:d['counts'] for m,d in q.items()} for n,q in state.get('comparison',{}).items()}
    print(json.dumps({'analysis_status':outcome,'queries':len(state['queries']),'counts':counts,
                      'required_more_than_two_exchanges':state.get('original_query_proved_to_require_more_than_two_exchanges')}),flush=True)


if __name__=='__main__':
    main()
