"""Certify whether the remaining one-exchange Cartesian family meets the frozen AFM query."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_pooled_design_witness import R107_SHA, load_tracks, radius_for
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA


R109_VERIFICATION_SHA = '0750b50d7a5faf45d2205f67f359befec5743ef340ab053b7414b1f588285caf'
MODES = ('maximum_unresolved_degree','complete_smaller_side')
TARGET_CERTIFICATE = 'R90_reoptimized'
SLOTS = 3
TOTAL_LIMIT,RESERVE = 120.,16.


def packed(items):
    return list(map(encode_step,items))


def make_cover(edges,left,right):
    assert len(left)<=len(right) and set(edges)==set(product(left,right))
    matched=list(zip(left,right[:len(left)],strict=True))
    assert len(set(matched))==len(left) and all(pair in edges for pair in matched)
    assert all(pair[0] in left for pair in edges)
    return dict(cover=left,disjoint_edges=matched,minimum_touches=len(left))


def status(lo,hi,limit):
    assert 0<lo<=hi and limit>0
    if lo>limit:
        return 'excluded'
    if hi<=limit:
        return 'attained'
    return 'unresolved'


def controls():
    left,right=[(0,i) for i in (5,8)],[(1,i) for i in (12,14,19)]
    E=list(product(left,right))
    cover=make_cover(E,left,right)
    A={left[0]:Fraction(1,3),left[1]:Fraction(3,4)}
    B={right[0]:Fraction(1,10),right[1]:Fraction(1,5),right[2]:Fraction(1,4)}
    total=min(A[a]+B[b] for a,b in E)
    assert total==min(A.values())+min(B.values())==Fraction(13,30)
    marks=[status(Fraction(l),Fraction(h),Fraction(1,2))
           for l,h in ((Fraction(1,2),Fraction(1,2)),(Fraction(3,4),Fraction(3,4)),(Fraction(1,2),Fraction(3,4)))]
    assert marks==['attained','excluded','unresolved']
    return {'minimum_cover_count':cover['minimum_touches'],'disjoint_edges':cover['disjoint_edges'],
            'complete_product_minimum_exact':encode_step(total),'boundary_classifications':marks}


def frozen_inputs(parent,old,r107):
    stamp=read_json(parent/'verification.json')
    assert digest(parent/'verification.json')==R109_VERIFICATION_SHA and stamp['result_sha256']==R109_SHA
    src=parent/'combined-query-replay.json'
    assert digest(src)==stamp['proof_files_sha256'][src.name]
    source=read_json(src)
    assert source['parent_results_sha256']==R109_SHA and source['query_exact_nm']==old['midpoint_radius_exact_nm']
    bounds=source['united_primal_and_dual_closure']
    assert bounds['R89_transported']['within_query_unresolved']==0 and bounds['R89_transported']['united_attaining']==0
    R=bounds[TARGET_CERTIFICATE]
    assert R['united_attaining']==0 and R['within_query_unresolved']==len(R['unresolved'])==84
    p108=parent.parent/'round-108'
    r108=audited_parent(p108,R108_SHA)
    ticket=next(x for x in r108['candidate_solves'] if x['certificate']==TARGET_CERTIFICATE and x['method']=='pooled_allocation')
    seed_file=p108/ticket['file']
    assert digest(seed_file)==ticket['sha256']
    config=read_json(seed_file)['candidate']
    assert config['allocated_chords']==[22,29]
    frozen={}
    tracks=load_tracks(parent.parent/'round-107',r107,frozen)[TARGET_CERTIFICATE]
    assert frozen['original_reference_indices']==old['original_reference_indices'] and len(frozen['original_reference_indices'])==112
    fixed=decode(r108['endpoints']['fixed_interval_exact_nm'][1])
    initial_lo,upper=map(decode,old['pooled_interval_exact_nm'])
    mid=decode(old['midpoint_radius_exact_nm'])
    current_excluded=max(decode(x['excluded_upper_exact_nm']) for x in bounds.values())
    assert initial_lo<fixed<current_excluded<mid<upper
    known={tuple(a['chosen_original_centers']) for a in config['tracks']}
    assert len(known)==2
    sets=[set(a['chosen_original_centers']) for a in config['tracks']]
    cases=[]
    nodes={}
    for rec in R['unresolved']:
        drop,add=rec['edits']
        assert (drop[0],add[0])==(1,0)
        assert drop[1] in sets[1] and add[1] not in sets[0]
        lookup=((0,add[1]),(1,drop[1]))
        originals=(sets[0]|{add[1]},sets[1]-{drop[1]})
        for t,key in enumerate(lookup):
            x=rec['support_by_track'][t]
            assert set(x['centers'])==originals[t] and len(x['centers'])==(23,28)[t] and not x['already_replayed']
            lo,hi=map(decode,x['support_interval_exact'])
            assert tracks[t]['floor'][len(x['centers'])]<=lo<=hi<=tracks[t]['zero']
            record={'centers':x['centers'],'bounds':(lo,hi)}
            assert key not in nodes or record==nodes[key]
            nodes[key]=record
        cases.append((rec['id'],*lookup))
    assert len(set(cases))==84
    left=sorted(x for x in nodes if x[0]==0)
    right=sorted(x for x in nodes if x[0]==1)
    assert left==[(0,648),(0,657),(0,687)] and len(right)==28
    E=[(a,b) for _,a,b in cases]
    proof=make_cover(E,left,right)
    info={'file':src.name,'sha256':digest(src),'seed_sha256':ticket['sha256'],
          'replayed_cases':[i for i,_,_ in cases],
          'min_cover':proof,'left':left,'right':right}
    return dict(tracks=tracks,nodes=nodes,cases=cases,info=info,fixed=fixed,initial_lower=initial_lo,inherited_upper=upper,
                query=mid,unchanged_local_upper=current_excluded)


def comparison(data,computed,cert,limit):
    r={}
    C=data['cases']
    slots=data['nodes']
    for k,item in slots.items():
        x,y=item['bounds']
        lo,hi=computed.get(k,(x,y))
        v=max(x,lo),min(y,hi)
        assert 0<v[0]<=v[1]
        r[k]=v
    left,right=[data['info'][s] for s in ('left','right')]
    two_minima=tuple(tuple(min(r[k][j] for k in side) for j in (0,1)) for side in (left,right))
    best=sum(z[0] for z in two_minima),sum(z[1] for z in two_minima)
    linear=[]
    for j,a,b in C:
        lo,hi=(r[a][k]+r[b][k] for k in (0,1))
        linear.append({'id':j,'keys':(a,b),'loss_interval_exact':packed((lo,hi)),'classification':status(lo,hi,limit)})
    assert best==tuple(min(decode(a['loss_interval_exact'][i]) for a in linear) for i in (0,1))
    count=Counter(a['classification'] for a in linear)
    best_lower=radius_for(best[1],cert)
    upper=radius_for(best[0],cert)
    assert best_lower<=upper
    assert all(status(*tuple(map(decode,a['loss_interval_exact'])),limit)==a['classification'] for a in linear)
    decision=status(*best,limit)
    return {'queried_keys':sorted(computed),'left_support_minima_exact':packed(two_minima[0]),
            'right_support_minima_exact':packed(two_minima[1]),'family_loss_interval_exact':packed(best),
            'neighbor_radius_interval_exact_nm':packed((best_lower,upper)),
            'local_5202_query_upper_exact_nm':encode_step(max(upper,data['unchanged_local_upper'])),
            'counts':{k:count[k] for k in ('attained','excluded','unresolved')},'classification':decision,'designs':linear}


def choose(mode,data,summary,computed):
    if summary['classification']!='unresolved':
        return None
    if mode==MODES[1]:
        return next((k for k in data['info']['min_cover']['cover'] if k not in computed),None)
    rank=Counter(k for row in summary['designs'] if row['classification']=='unresolved' for k in row['keys'] if k not in computed)
    return min(rank,key=lambda k:(-rank[k],*k)) if rank else None


def run(parent,out,started,state,old,r107,r105):
    data=frozen_inputs(parent,old,r107)
    cert=r105['certificates'][TARGET_CERTIFICATE]
    m,n,d=[decode(cert[f]) for f in ('margin_exact_nm','norm_exact','drift_loss_exact')]
    limit=n*(m/data['query']-d)
    assert limit>0
    state['certificate']=TARGET_CERTIFICATE
    state['original_84_case_proof']=data['info']
    state['threshold_support_exact']=encode_step(limit)
    state['baseline_original_query_exact_nm']=encode_step(data['query'])
    state['initial_fixed_upper_exact_nm']=encode_step(data['fixed'])
    state['unchanged_local_upper_exact_nm']=encode_step(data['unchanged_local_upper'])
    plan=out/'query-plan.json'
    atomic_json(plan,{'original_84_case_proof':data['info'],'support_threshold_exact':encode_step(limit),
                      'slots_per_arm':SLOTS,'methods':MODES})
    state['query_plan']={'file':plan.name,'sha256':digest(plan)}
    cp=out/'checkpoint.json'
    results={m:{} for m in MODES}
    summaries={m:comparison(data,results[m],cert,limit) for m in MODES}
    assert all(o['counts']=={'attained':0,'excluded':0,'unresolved':84} for o in summaries.values())
    state['comparison']=summaries
    shared={}
    atomic_json(cp,{**state,'stage':'plan_frozen'})
    for i in range(1,SLOTS+1):
        chosen={m:choose(m,data,summaries[m],results[m]) for m in MODES}
        fresh={x for x in chosen.values() if x is not None and x not in shared}
        if not any(x is not None for x in chosen.values()):
            break
        if TOTAL_LIMIT-(time.monotonic()-started)<RESERVE+len(fresh)*LP_SECONDS:
            break
        for policy,k in chosen.items():
            if k is None:
                continue
            fresh=k not in shared
            if fresh:
                line=data['tracks'][k[0]]
                originals=data['nodes'][k]['centers']
                K=tuple(j for j,x in enumerate(line['ids']) if x in originals)
                assert len(K)==len(set(originals))
                a,b,proof=support(line['t'],line['w'],K,line['base'],line['zero'])
                F=out/f'track-{k[0]}-center-{k[1]}.json'
                atomic_json(F,{'key':k,'original_reference_indices':line['ids'],'retained_centers':originals,'support':proof})
                meta={'file':F.name,'sha256':digest(F),'solver_status':proof['solver_status']}
                shared[k]=((a,b),meta)
            v,meta=shared[k]
            results[policy][k]=v
            prior_left=summaries[policy]['counts']['unresolved']
            summaries[policy]=comparison(data,results[policy],cert,limit)
            after=summaries[policy]['counts']['unresolved']
            assert after<=prior_left
            state['queries'].append({'slot':i,'method':policy,'key':k,'new_LP':fresh,'pending_before':prior_left,
                                    'pending_after':after,**meta})
        state['comparison']=summaries
        atomic_json(cp,{**state,'stage':'matched_queries'})
    actual=max([data['initial_lower'],*(decode(z['neighbor_radius_interval_exact_nm'][0]) for z in summaries.values())])
    assert actual<=data['inherited_upper']
    state['pooled_interval_exact_nm']=packed((actual,data['inherited_upper']))
    state['pooled_interval_nm']=list(map(float,(actual,data['inherited_upper'])))
    state['original_query_attainable']=actual>=data['query']
    state['strict_query_counterexample']=actual>data['query']
    state['strict_fixed_upper_separation']=actual>data['fixed']
    state['one_exchange_excluded']=any(z['classification']=='excluded' for z in summaries.values())
    state['distinct_support_solves']=len(shared)
    atomic_json(cp,{**state,'stage':'completed'})


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    started=time.monotonic()
    parent,out=a.parent,a.output
    old=audited_parent(parent,R109_SHA)
    r107=audited_parent(parent.parent/'round-107',R107_SHA)
    r105=audited_parent(parent.parent/'round-105',R105_SHA)
    assert old['raw_data_sha256']==r107['raw_data_sha256']==r105['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keep=('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
          'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions','original_reference_indices')
    state={k:old[k] for k in keep}
    state.update(R109_result_sha256=R109_SHA,R109_verification_sha256=R109_VERIFICATION_SHA,program_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),selected_total_chords=51,
                 total_seconds=TOTAL_LIMIT,per_LP_seconds=LP_SECONDS,reserve_seconds=RESERVE,queries=[],
                 new_independent_calibrations=0,raw_rasters_rescored=0)
    cp=out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_LIMIT-(time.monotonic()-started)))
    try:
        state['controls']=controls()
        run(parent,out,started,state,old,r107,r105)
        outcome='completed'
    except TimeoutError:
        state=read_json(cp)
        outcome='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':outcome,'checkpoint_sha256':digest(cp),'wall_seconds':time.monotonic()-started}
    atomic_json(out/'results.json',result)
    p={m:z['counts'] for m,z in state.get('comparison',{}).items()}
    print(json.dumps({'analysis_status':outcome,'charged_slots':len(state['queries']),'counts':p,
                      'one_exchange_excluded':state.get('one_exchange_excluded'),'pooled_interval_nm':state.get('pooled_interval_nm')}),flush=True)


if __name__=='__main__':
    main()
