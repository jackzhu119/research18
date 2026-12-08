"""Replay every R111 add-two enclosure and preserve the exact open frontier."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_half_chord_budget import verify_track
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA, provenance
from verify_reference_query_cartesian_closure import RESULT_SHA as R110_SHA
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA


RESULT_SHA = '32116cd58b42f6c2e06ecb2fab2a9282718df09ea54427bc45bf0c2a32f68bc5'
MODES = ('nested_support_propagation','feasible_witness_propagation')
NAMES = ('R89_transported','R90_reoptimized')
ZERO,ONE=Fraction(0),Fraction(1)


def encode(values):
    return list(map(encode_step,values))


def label(lo,hi,limit):
    assert 0<lo<=hi and limit>0
    if hi<=limit:
        return 'attained'
    return 'excluded' if lo>limit else 'unresolved'


def profile(line,point):
    x,w=line['t'],line['w']
    h=[b-a for a,b in zip(x[:-1],x[1:],strict=True)]
    assert point[0]==point[-1]==0 and all(abs(y)<=4*v*(1-v) for y,v in zip(point,x,strict=True))
    assert all(abs(b-a)<=4*v for a,b,v in zip(point[:-1],point[1:],h,strict=True))
    bad=set()
    for i,(left,right) in enumerate(zip(h[:-1],h[1:],strict=True),1):
        d=point[i]-(right*point[i-1]+left*point[i+1])/(left+right)
        if abs(d)>4*left*right:
            bad.add(i)
    return frozenset(bad),abs(sum(a*b for a,b in zip(point,w,strict=True)))


def check_small(d):
    x=[Fraction(i,4) for i in range(5)]
    y=[4*t*(1-t) for t in x]
    invalid,h=profile({'t':x,'w':[ZERO,ZERO,-ONE,ZERO,ZERO]},y)
    assert not invalid and h==1
    source={1}
    dest={3}
    assert source-dest and dest-source and not dest.intersection(invalid)
    assert d['nested_base_exact']==encode((Fraction(1,4),ONE))
    assert d['nonnested_witness_exact']==encode((ONE,ONE))
    assert d['subset_lower_exact']==d['superset_upper_exact']==encode_step(ONE)
    assert d['at_exact_limit']==label(ONE,ONE,ONE)=='attained'
    assert d['add_pairs']==comb(51,2)==1275 and d['two_exchange_designs_per_seed']==1625625


def support_read(line,K,proof):
    ids=line['ids']
    K=frozenset(K)
    assert K<=set(ids[1:-1])
    a,b,rows,positions=verify_track(line['t'],ids,line['w'],K,line['base'],line['zero'],
        {**proof,'reference_indices':ids,'chosen_chord_centers':sorted(K)})
    local=frozenset(i for i,j in enumerate(ids) if j in K)
    point=tuple(map(decode,proof['adverse_errors_exact']))
    bad,v=profile(line,point)
    assert not local.intersection(bad) and v==a
    return (local,a,b),point,rows,positions


def read_ancestors(root,r108,r109,r110,tracks):
    registry={n:[[],[]] for n in NAMES}
    points=[[],[]]
    summaries={}
    seeds={}
    rows=0
    coordinates=0
    def add(record,n,t,K,p):
        nonlocal rows,coordinates
        z=tracks[n][t]
        assert record['original_reference_indices']==z['ids']
        item,u,a,b=support_read(z,K,p)
        registry[n][t].append(item)
        points[t].append(u)
        rows+=a
        coordinates+=b
        return item[0]
    for past,source,queue in ((108,r108,r108['candidate_solves']),
                              (109,r109,[r for r in r109['queries'] if r['new_LP']]),
                              (110,r110,[r for r in r110['queries'] if r['new_LP']])):
        directory=root/f'round-{past}'
        docs=read_json(directory/'verification.json')
        receipt=read_json(directory/'archive_receipt.json')
        assert digest(directory/'verification.json')==receipt['verification_sha256']
        assert docs['result_sha256']==receipt['result_sha256']==digest(directory/'results.json')
        for r in queue:
            p=directory/r['file']
            h=digest(p)
            assert h==r['sha256']==docs['proof_files_sha256'][p.name]
            summaries[f'{directory.name}/{p.name}']=h
            a=read_json(p)
            if past==108:
                n=a['certificate']
                mold=a['candidate']
                Q=tuple(add(item,n,t,item['chosen_original_centers'],item['support'])
                        for t,item in enumerate(mold['tracks']))
                if a['method']=='pooled_allocation':
                    assert decode(mold['radius_interval_exact_nm'][1])<decode(source['midpoint_radius_exact_nm'])
                    seeds[n]=Q
            elif past==109:
                add(a,a['certificate'],a['track'],a['centers'],a['proof'])
            else:
                add(a,NAMES[1],a['key'][0],a['retained_centers'],a['support'])
    assert len(summaries)==66 and sum(map(len,points))==70
    assert {n:tuple(map(len,K)) for n,K in seeds.items()}=={NAMES[0]:(20,31),NAMES[1]:(22,29)}
    assert all(tracks[NAMES[0]][k]['ids']==tracks[NAMES[1]][k]['ids'] and tracks[NAMES[0]][k]['t']==tracks[NAMES[1]][k]['t'] for k in (0,1))
    return registry,points,seeds,summaries,rows,coordinates


def enumerate_additions(seed,tracks):
    indexed=[(t,j) for t,z in enumerate(tracks) for j in range(1,len(z['ids'])-1) if j not in seed[t]]
    assert len(indexed)==sum(map(len,seed))==51
    forms=[]
    union={}
    for i,new in enumerate(combinations(indexed,2),1):
        indices=[tuple(j for other,j in new if t==other) for t in (0,1)]
        for t,D in enumerate(indices):
            union[t,D]=seed[t].union(D)
        labels=[[t,tracks[t]['ids'][j]] for t,j in new]
        forms.append((i,labels,tuple(enumerate(indices))))
    assert len(forms)==1275
    return union,forms


def certify(track,layouts,old,fresh,old_points,new_points):
    values={}
    for j,line in enumerate(track):
        witnesses=[profile(line,p) for p in [*old_points[j],*new_points[j]]]
        sources=[*old[j],*fresh[j]]
        for (t,D),K in layouts.items():
            if t!=j:
                continue
            # Supersets contribute achieved losses and subsets contribute upper bounds.
            L=max([line['floor'][len(K)],*[a for Q,a,_ in sources if not K-Q],
                   *[r for mask,r in witnesses if mask.isdisjoint(K)]])
            U=min([line['zero'],*[b for Q,_,b in sources if not Q-K]])
            assert ZERO<L<=U
            values[t,D]=(L,U)
    return values


def report(pairs,values,cert,limit):
    count=Counter()
    objects=[]
    lo,hi=[],[]
    for i,original,keys in pairs:
        a,b=(sum(values[q][j] for q in keys) for j in (0,1))
        mark=label(a,b,limit)
        count[mark]+=1
        objects.append({'id':i,'added_original_centers':original,'keys':[[t,list(D)] for t,D in keys],
                        'support_exact':encode((a,b)),'classification':mark})
        lo.append(a)
        hi.append(b)
    H=(min(lo),min(hi))
    values_nm=tuple(cert['margin']/(cert['extra']+v/cert['norm']) for v in reversed(H))
    return {'counts':{q:count[q] for q in ('excluded','attained','unresolved')},
            'minimum_augmented_support_interval_exact':encode(H),
            'best_augmented_radius_interval_exact_nm':encode(values_nm),
            'best_augmented_radius_interval_nm':list(map(float,values_nm)),
            'corresponding_two_exchange_designs_excluded':count['excluded']*comb(51,2),'designs':objects}


def frozen_queries(layouts,baseline,names,old,track):
    queue=Counter((j,tuple(K)) for x in baseline['designs'] if x['classification']=='unresolved' for j,K in x['keys'])
    existing=[{A for A,*_ in source} for source in old]
    willing=[(j,D) for j,D in queue if layouts[j,D] not in existing[j] and names[j,D][0]<names[j,D][1]]
    order=sorted(willing,key=lambda k:(-queue[k],-(names[k][1]-names[k][0]),k[0],
                                        tuple(track[k[0]]['ids'][j] for j in k[1])))[:12]
    views=[{'track':j,'added_original_centers':[track[j]['ids'][i] for i in K],
            'retained_original_centers':[track[j]['ids'][i] for i in sorted(layouts[j,K])],
            'pending_degree':queue[j,K],'initial_support_exact':encode(names[j,K])}
           for j,K in order]
    return order,views


def verify(run,archive,frontier):
    d=checked_result(run,RESULT_SHA)
    root=run.parent
    r108,r109,r110,r107=[audited_parent(root/f'round-{i}',h)
                        for i,h in ((108,R108_SHA),(109,R109_SHA),(110,R110_SHA),(107,R107_SHA))]
    core=Path(__file__).resolve().parent
    s,j=[read_json(run/f) for f in ('status.json','job.json')]
    assert (s['pid'],s['identity'],s['return_code'])==(12660,'8977819',0)
    assert s['program']==j['program']==str(core/'p95_reference_two_exchange_superdesign.py') and j['args']==[str(root/'round-110')]
    assert digest(Path(s['program']))==d['program_sha256'] and digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(run/'protocol.md')==digest(core/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    assert d['R110_result_sha256']==R110_SHA and d['R110_verification_sha256']==digest(root/'round-110'/'verification.json')
    cp=run/'checkpoint.json'
    assert digest(cp)==d['checkpoint_sha256'] and read_json(cp)=={**{k:v for k,v in d.items()
        if k not in ('analysis_status','wall_seconds','checkpoint_sha256')},'stage':'completed'}
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['selected_total_chords'],d['augmented_constraint_count'],d['per_LP_seconds'],d['reserve_seconds'])==(51,53,4,16)
    assert d['actual_distinct_support_solves']==len(d['queries'])==24
    assert d['two_exchange_designs_per_seed']==1625625
    for key in ('original_readouts','first_fold_outer_nm','target_P95_exact_nm','midpoint_radius_exact_nm','original_reference_indices'):
        assert d[key]==r110[key]
    assert len(set(d['original_reference_indices']))==112
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    assert r110['one_exchange_excluded'] and d['inherited_pooled_interval_exact_nm']==r110['pooled_interval_exact_nm']
    assert d['inherited_pooled_interval_nm']==r110['pooled_interval_nm']
    check_small(d['controls'])
    c,track=provenance(root,r108,r107)
    archived,past,seeds,historical,history_rows,history_pos=read_ancestors(root,r108,r109,r110,track)
    assert d['archived_support_artifacts_sha256']==historical and d['archived_support_count']==70
    origins={n:[[track[n][t]['ids'][i] for i in sorted(K)] for t,K in enumerate(P)] for n,P in seeds.items()}
    assert d['archived_basis_by_certificate']==origins
    gate=decode(r110['midpoint_radius_exact_nm'])
    thresholds={n:c[n]['norm']*(c[n]['margin']/gate-c[n]['extra']) for n in NAMES}
    proofs={}
    layouts,pairs,orders,info={},{},{},{}
    initial_by_cert={}
    for n in NAMES:
        layouts[n],pairs[n]=enumerate_additions(seeds[n],track[n])
        assert len(layouts[n])==dict(zip(NAMES,(734,708),strict=True))[n]
        empty=[[],[]]
        support=certify(track[n],layouts[n],archived[n],empty,past,empty)
        base=report(pairs[n],support,c[n],thresholds[n])
        initial_by_cert[n]=base['counts']
        orders[n],view=frozen_queries(layouts[n],base,support,archived[n],track[n])
        a=d['archive_only'][n]
        f=run/a['start_file']
        assert f.name==f'{n}-archive-only.json' and digest(f)==a['start_sha256']
        assert read_json(f)=={'certificate':n,'support_threshold_exact':encode_step(thresholds[n]),**base}
        proofs[f.name]=a['start_sha256']
        info[n]={'start_file':f.name,'start_sha256':a['start_sha256'],'initial_counts':base['counts'],'planned_queries':view}
        assert len(orders[n])==12 and a==info[n]
    p=run/d['query_plan']['file']
    assert p.name=='query-plan.json' and digest(p)==d['query_plan']['sha256'] and d['query_plan']['distinct_planned']==24
    assert read_json(p)=={'certificates':info,'slots_per_certificate_and_method':12,'methods':list(MODES),
                         'query_exact_nm':d['midpoint_radius_exact_nm'],'slot_reuse_for_methods':True}
    proofs[p.name]=digest(p)
    recent={n:[[],[]] for n in NAMES}
    now=[[],[]]
    rows,positions=0,0
    for row,(slot,n) in zip(d['queries'],[(i,n) for i in range(1,13) for n in NAMES],strict=True):
        t,D=orders[n][slot-1]
        z=track[n][t]
        holds=[z['ids'][j] for j in sorted(layouts[n][t,D])]
        f=run/row['file']
        assert f.name==f'{n}-support-{slot:02d}.json' and digest(f)==row['sha256']
        assert [row[k] for k in ('slot','certificate','track','solver_status','charged_methods')]==[slot,n,t,0,list(MODES)]
        Q=read_json(f)
        assert [Q[k] for k in ('slot','certificate','track','added_original_centers','retained_original_centers','original_reference_indices')]==[
            slot,n,t,[z['ids'][j] for j in D],holds,z['ids']]
        a,u,k,m=support_read(z,holds,Q['support'])
        assert a[0]==layouts[n][t,D] and a[0] not in {X for X,*_ in archived[n][t]}
        recent[n][t].append(a)
        now[t].append(u)
        rows+=k
        positions+=m
        proofs[f.name]=row['sha256']
    pending_by_cert={}
    primary={}
    granular_gains={}
    for n in NAMES:
        evaluations=[]
        for method,new in zip(MODES,([[],[]],now),strict=True):
            V=certify(track[n],layouts[n],archived[n],recent[n],past,new)
            outcome=report(pairs[n],V,c[n],thresholds[n])
            saved=d['comparison'][n][method]
            f=run/saved['file']
            assert f.name==f'{n}-{method}.json' and digest(f)==saved['sha256']
            assert read_json(f)=={'certificate':n,'method':method,'support_threshold_exact':encode_step(thresholds[n]),**outcome}
            assert saved=={**{k:v for k,v in outcome.items() if k!='designs'},'file':f.name,'sha256':digest(f)}
            proofs[f.name]=digest(f)
            evaluations.append(outcome)
        low,high=evaluations
        assert low['counts']==high['counts']==({'excluded':1269,'attained':0,'unresolved':6}
                                              if n==NAMES[0] else {'excluded':1246,'attained':0,'unresolved':29})
        granular_gains[n]=sum(decode(b['support_exact'][0])>decode(a['support_exact'][0])
                              for a,b in zip(low['designs'],high['designs'],strict=True))
        primary[n]={'initial':initial_by_cert[n],'final':high['counts'],
                    'best_augmented_radius_interval_nm':high['best_augmented_radius_interval_nm'],
                    'excluded_two_exchange_designs':high['corresponding_two_exchange_designs_excluded']}
        open_items=[]
        for k,K,forms in pairs[n]:
            b=high['designs'][k-1]
            if b['classification']=='unresolved':
                assert len(K)==2 and K[0][0]==K[1][0]
                t=K[0][0]
                open_items.append({'id':k,'added_original_centers':K,'modified_track':t,
                    'track_support_intervals_exact':[encode(V[s,D]) for s,D in forms],
                    'chosen_original_centers':[[track[n][s]['ids'][j] for j in sorted(layouts[n][s,D])] for s,D in forms],
                    'combined_support_interval_exact':b['support_exact']})
        assert len(open_items)==high['counts']['unresolved']
        excluded=min(decode(b['support_exact'][0]) for b in high['designs'] if b['classification']=='excluded')
        pending_by_cert[n]={'threshold_support_exact':encode_step(thresholds[n]),
            'counts':high['counts'],'excluded_support_lower_exact':encode_step(excluded),'unresolved':open_items}
    verdict={m:False for m in MODES}
    assert d['original_query_proved_to_require_more_than_two_exchanges']==verdict
    summary={n:{m:primary[n]['final'] for m in MODES} for n in NAMES}
    assert read_json(run/'run.log')=={'analysis_status':'completed','queries':24,'counts':summary,
                                     'required_more_than_two_exchanges':verdict}
    expected={'query-plan.json'}|{p.name for p in run.glob('R*-support-*.json')}|{
             f'{n}-{m}.json' for n in NAMES for m in ('archive-only',*MODES)}
    assert set(proofs)==expected and len(proofs)==31
    atomic_json(frontier,{'original_R111_result_sha256':RESULT_SHA,'query_exact_nm':d['midpoint_radius_exact_nm'],
        'pooled_interval_exact_nm':r110['pooled_interval_exact_nm'],'seed_designs':origins,'certificates':pending_by_cert})
    proofs[frontier.name]=digest(frontier)
    u=verify_acquisition_units(root)
    assert u['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18 and u['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_artifacts':len(proofs),
            'archive_LPs_replayed':70,'archive_original_rows':history_rows,'archive_original_positions':history_pos,
            'actual_support_LPs_replayed':24,'support_rows_replayed':rows,'support_positions_replayed':positions,
            'matched_slots_replayed':48,'exact_original_add_pairs_replayed':2550,'comparison':primary,
            'raw_directions_strengthened':granular_gains,'unresolved_total':35,
            'two_exchange_designs_excluded_total':sum(x['excluded_two_exchange_designs'] for x in primary.values()),
            'inherited_pooled_interval_nm':d['inherited_pooled_interval_nm'],**u}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=verify(a.run.resolve(),a.archive,a.output.with_name('verified-pending-additions.json'))
    atomic_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
