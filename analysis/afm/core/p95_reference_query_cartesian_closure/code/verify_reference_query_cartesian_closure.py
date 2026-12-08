"""Independently replay the R110 Cartesian coverage and rational supports."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_half_chord_budget import verify_track
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA, provenance
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA


RESULT_SHA = '0817e94e542024d4c8f1fc4b291cb944c8cd32a9e20ccbcb0e385b396b80f9b8'
MODES = ('maximum_unresolved_degree','complete_smaller_side')
TARGET = 'R90_reoptimized'


def exact(x):
    return list(map(encode_step,x))


def classify(a,b,t):
    assert 0<a<=b and t>0
    if b<=t:
        return 'attained'
    return 'excluded' if t<a else 'unresolved'


def small_control(d):
    # Over this complete 2-by-3 family, enumerating every independent
    # contribution agrees with taking the sum of the two marginal minima.
    a=(Fraction(1,3),Fraction(3,4))
    b=(Fraction(1,10),Fraction(1,5),Fraction(1,4))
    q=min(x+y for x in a for y in b)
    assert q==min(a)+min(b)==Fraction(13,30)==decode(d['complete_product_minimum_exact'])
    assert d['minimum_cover_count']==2
    heads=((0,5),(0,8))
    tails=((1,12),(1,14),(1,19))
    pairs={tuple(map(tuple,p)) for p in d['disjoint_edges']}
    assert len(pairs)==2 and pairs<=set(product(heads,tails)) and len({i for p in pairs for i in p})==4
    t=Fraction(1,2)
    assert d['boundary_classifications']==[
        classify(t,t,t),classify(Fraction(3,4),Fraction(3,4),t),classify(t,Fraction(3,4),t)
    ]==['attained','excluded','unresolved']


def geometry(r110,r109,r108,root,tracks,cert):
    p=root/'round-109'
    v=read_json(p/'verification.json')
    assert digest(p/'verification.json')==r110['R109_verification_sha256']
    assert v['result_sha256']==r110['R109_result_sha256']==R109_SHA
    f=p/'combined-query-replay.json'
    h=digest(f)
    assert v['proof_files_sha256'][f.name]==h
    doc=read_json(f)
    assert doc['parent_results_sha256']==R109_SHA and doc['query_exact_nm']==r110['midpoint_radius_exact_nm']
    S=doc['united_primal_and_dual_closure']
    R=[S[k] for k in ('R89_transported',TARGET)]
    assert [a['all_neighbor_count'] for a in R]==[2601,2601]
    assert [a['within_query_unresolved'] for a in R]==[0,84]
    assert [a['united_attaining'] for a in R]==[0,0]
    assert r109['analyses']['R89_transported']['all_exchanges']['strictly_excluded_at_query']==2601
    assert r109['analyses'][TARGET]['all_exchanges']['strictly_excluded_at_query']==2517
    prior_upper=max(decode(a['excluded_upper_exact_nm']) for a in R)
    query=decode(doc['query_exact_nm'])
    assert prior_upper==decode(r110['unchanged_local_upper_exact_nm'])<query
    seed=next(d for d in r108['candidate_solves'] if d['certificate']==TARGET and d['method']=='pooled_allocation')
    z=root/'round-108'/seed['file']
    assert digest(z)==seed['sha256']
    example=read_json(z)['candidate']
    assert example['allocated_chords']==[22,29]
    initial=[set(x['chosen_original_centers']) for x in example['tracks']]
    endpoints={}
    design=[]
    for item in S[TARGET]['unresolved']:
        (drop_track,removed),(add_track,added)=item['edits']
        assert drop_track==1 and add_track==0 and removed in initial[1] and added not in initial[0]
        close=((0,added),(1,removed))
        K=(initial[0]|{added},initial[1]-{removed})
        for i,(point,saved) in enumerate(zip(close,item['support_by_track'],strict=True)):
            b=tuple(map(decode,saved['support_interval_exact']))
            k=saved['centers']
            assert set(k)==K[i] and len(k)==(23,28)[i] and not saved['already_replayed']
            assert set(k)<=set(tracks[i]['ids'][1:-1])
            assert 0<tracks[i]['floor'][len(k)]<=b[0]<=b[1]<=tracks[i]['zero']
            if point in endpoints:
                assert endpoints[point]==(k,b)
            endpoints[point]=(k,b)
        radii=[cert['margin']/(cert['extra']+v/cert['norm'])
               for v in (sum(endpoints[q][1][1] for q in close),sum(endpoints[q][1][0] for q in close))]
        assert radii==list(map(decode,item['radius_interval_exact_nm'])) and radii[0]<query<=radii[1]
        design.append((item['id'],close))
    left=sorted(q for q in endpoints if q[0]==0)
    right=sorted(q for q in endpoints if q[0]==1)
    assert left==[(0,i) for i in (648,657,687)] and len(right)==28
    edges={ends for _,ends in design}
    assert len(design)==len(edges)==84 and edges==set(product(left,right))
    proof=r110['original_84_case_proof']
    assert proof['file']==f.name and proof['sha256']==h and proof['seed_sha256']==seed['sha256']
    assert proof['replayed_cases']==[a for a,_ in design]
    assert proof['left']==list(map(list,left)) and proof['right']==list(map(list,right))
    cover=proof['min_cover']
    assert cover['cover']==list(map(list,left)) and cover['minimum_touches']==len(left)
    matching={tuple(map(tuple,a)) for a in cover['disjoint_edges']}
    assert len(matching)==3 and matching<=edges and len({i for a in matching for i in a})==6
    return endpoints,design,left,right,prior_upper


def report(V,design,left,right,cert,limit,other,charged):
    sums=[]
    for j,(a,b) in design:
        L,U=(V[a][i]+V[b][i] for i in (0,1))
        sums.append((L,U))
    empirical=(min(a for a,_ in sums),min(b for _,b in sums))
    parts=[tuple(min(V[q][i] for q in region) for i in (0,1)) for region in (left,right)]
    assert empirical==tuple(sum(v[i] for v in parts) for i in (0,1))
    marks=[classify(lo,hi,limit) for lo,hi in sums]
    R=tuple(cert['margin']/(cert['extra']+q/cert['norm']) for q in reversed(empirical))
    counts=Counter(marks)
    return {'queried_keys':[list(a) for a in sorted(charged)],
            'left_support_minima_exact':exact(parts[0]),'right_support_minima_exact':exact(parts[1]),
            'family_loss_interval_exact':exact(empirical),'neighbor_radius_interval_exact_nm':exact(R),
            'local_5202_query_upper_exact_nm':encode_step(max(R[1],other)),
            'counts':{c:counts[c] for c in ('attained','excluded','unresolved')},
            'classification':classify(*empirical,limit),
            'designs':[{'id':j,'keys':[list(k) for k in keys],'loss_interval_exact':exact(s),'classification':m}
                       for (j,keys),s,m in zip(design,sums,marks,strict=True)]}


def verify_round(run,archive):
    d=checked_result(run,RESULT_SHA)
    p109,p108,p107=[run.parent/f'round-{i}' for i in (109,108,107)]
    r109,r108,r107=audited_parent(p109,R109_SHA),audited_parent(p108,R108_SHA),audited_parent(p107,R107_SHA)
    h=Path(__file__).resolve().parent
    status,job=[read_json(run/x) for x in ('status.json','job.json')]
    assert (status['pid'],status['identity'],status['return_code'])==(12364,'8628884',0)
    assert job['program']==status['program']==str(h/'p95_reference_query_cartesian_closure.py') and job['args']==[str(p109)]
    assert d['program_sha256']==digest(Path(job['program'])) and d['raw_data_sha256']==digest(archive)==RAW_SHA
    assert d['protocol_sha256']==digest(run/'protocol.md')==digest(h/'protocol.md') and d['theory_sha256']==digest(h/'theory.md')
    cp=run/'checkpoint.json'
    extras=('analysis_status','checkpoint_sha256','wall_seconds')
    assert digest(cp)==d['checkpoint_sha256'] and read_json(cp)=={**{k:v for k,v in d.items() if k not in extras},'stage':'completed'}
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_LP_seconds'],d['reserve_seconds'],d['selected_total_chords'])==(4,16,51)
    for key in ('original_readouts','first_fold_outer_nm','target_P95_exact_nm','midpoint_radius_exact_nm','original_reference_indices'):
        assert d[key]==r109[key]
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert len(set(d['original_reference_indices']))==112
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    small_control(d['controls'])
    certs,T=provenance(run.parent,r108,r107)
    C=certs[TARGET]
    track=T[TARGET]
    assert d['certificate']==TARGET and d['baseline_original_query_exact_nm']==d['midpoint_radius_exact_nm']
    query=decode(d['midpoint_radius_exact_nm'])
    tolerance=C['norm']*(C['margin']/query-C['extra'])
    assert tolerance==decode(d['threshold_support_exact'])>0
    assert d['initial_fixed_upper_exact_nm']==r108['endpoints']['fixed_interval_exact_nm'][1]
    endpoints,design,left,right,other=geometry(d,r109,r108,run.parent,track,C)
    plan=run/d['query_plan']['file']
    assert plan.name=='query-plan.json' and digest(plan)==d['query_plan']['sha256']
    assert read_json(plan)=={'original_84_case_proof':d['original_84_case_proof'],
                            'support_threshold_exact':d['threshold_support_exact'],'slots_per_arm':3,'methods':list(MODES)}
    proofs={plan.name:d['query_plan']['sha256']}
    values={m:{x:p for x,(_,p) in endpoints.items()} for m in MODES}
    used={m:set() for m in MODES}
    support={}
    rows,pos=0,0
    ni=0
    evolution={m:[84] for m in MODES}
    for i in range(1,4):
        for node,mode in enumerate(MODES):
            pending=[keys for _,keys in design if classify(*(sum(values[mode][x][j] for x in keys) for j in (0,1)),tolerance)=='unresolved']
            degree=Counter(p for e in pending for p in e if p not in used[mode])
            assert pending
            expect=(min(degree,key=lambda p:(-degree[p],p)) if node==0
                    else min(p for p in left if p not in used[mode]))
            q=d['queries'][ni]
            ni+=1
            assert [q['slot'],q['method'],q['key'],q['pending_before']]==[i,mode,list(expect),len(pending)]
            fn=run/q['file']
            assert fn.name==f'track-{expect[0]}-center-{expect[1]}.json' and digest(fn)==q['sha256']
            if expect in support:
                assert not q['new_LP'] and q['sha256']==support[expect][2]
                a,b,_=support[expect]
            else:
                assert q['new_LP'] and expect[0]==0
                y=read_json(fn)
                saved,old_bounds=endpoints[expect]
                line=track[expect[0]]
                assert y['key']==list(expect) and y['retained_centers']==saved and y['original_reference_indices']==line['ids']
                proof={**y['support'],'reference_indices':line['ids'],'chosen_chord_centers':sorted(saved)}
                a,b,nrows,npoints=verify_track(line['t'],line['ids'],line['w'],set(saved),line['base'],line['zero'],proof)
                assert len(saved)==23 and old_bounds[0]<=b and a<=old_bounds[1]
                support[expect]=(a,b,q['sha256'])
                proofs[fn.name]=q['sha256']
                rows+=nrows
                pos+=npoints
            assert q['solver_status']==0
            previous=values[mode][expect]
            values[mode][expect]=max(a,previous[0]),min(b,previous[1])
            used[mode].add(expect)
            out=report(values[mode],design,left,right,C,tolerance,other,used[mode])
            assert q['pending_after']==out['counts']['unresolved']
            evolution[mode].append(q['pending_after'])
    assert ni==len(d['queries'])==6 and len(support)==d['distinct_support_solves']==3
    assert set(proofs)-{plan.name}=={p.name for p in run.glob('track-*-center-*.json')}
    assert all(s==[84,56,28,0] for s in evolution.values())
    results={mode:report(values[mode],design,left,right,C,tolerance,other,used[mode]) for mode in MODES}
    assert results==d['comparison'] and results[MODES[0]]==results[MODES[1]]
    y=results[MODES[0]]
    L,U=map(decode,y['family_loss_interval_exact'])
    local=decode(y['local_5202_query_upper_exact_nm'])
    assert L>tolerance and y['counts']=={'attained':0,'excluded':84,'unresolved':0}
    assert local==other<query and d['one_exchange_excluded']
    lower,upper=map(decode,r109['pooled_interval_exact_nm'])
    assert decode(y['neighbor_radius_interval_exact_nm'][0])<lower<decode(d['initial_fixed_upper_exact_nm'])<query<upper
    assert d['pooled_interval_exact_nm']==exact((lower,upper)) and d['pooled_interval_nm']==list(map(float,(lower,upper)))
    assert not any(d[k] for k in ('original_query_attainable','strict_query_counterexample','strict_fixed_upper_separation'))
    assert read_json(run/'run.log')=={'analysis_status':'completed','charged_slots':6,
                                     'counts':{m:y['counts'] for m in MODES},'one_exchange_excluded':True,
                                     'pooled_interval_nm':d['pooled_interval_nm']}
    units=verify_acquisition_units(run.parent)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_files_replayed':len(proofs),
            'charged_slots':ni,'distinct_support_LPs':len(support),'signed_original_rows_replayed':rows,'original_positions_replayed':pos,
            'family_sizes':[len(left),len(right)],'cases_excluded':84,'one_exchange_designs_excluded':5202,
            'pending_evolution':evolution,'strict_loss_margin':float(L-tolerance),'family_loss_interval':[float(L),float(U)],
            'family_radius_interval_nm':list(map(lambda q:float(decode(q)),y['neighbor_radius_interval_exact_nm'])),
            'local_upper_nm':float(local),'query_local_margin_nm':float(query-local),'pooled_interval_nm':d['pooled_interval_nm'],**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    d=verify_round(a.run.resolve(),a.archive)
    atomic_json(a.output,d)
    print(json.dumps({k:v for k,v in d.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
