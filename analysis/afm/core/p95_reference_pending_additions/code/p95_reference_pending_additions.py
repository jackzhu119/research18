"""Resolve the archived 35 add-two supersets with exact line-segment witnesses."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA, provenance
from verify_reference_query_cartesian_closure import RESULT_SHA as R110_SHA
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA
from verify_reference_two_exchange_superdesign import RESULT_SHA as R111_SHA, read_ancestors


R111_VERIFICATION_SHA = '579aa6c3d752a0dfadfd1d9324ca66ead32b481d44c144dd3216d4404445c99b'
MODES = ('feasible_witness_replay','line_segment_repair')
NAMES = ('R89_transported','R90_reoptimized')
ZERO,ONE=Fraction(0),Fraction(1)
TOTAL_LIMIT,RESERVE=120.,16.


def packed(x):
    return list(map(encode_step,x))


def negative_dot(a,b):
    return -sum(x*y for x,y in zip(a,b,strict=True))


def responses(line,y):
    t=line['t']
    h=[b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert len(y)==len(t) and y[0]==y[-1]==0
    assert all(abs(x)<=4*v*(1-v) for x,v in zip(y,t,strict=True))
    assert all(abs(b-a)<=4*v for a,b,v in zip(y[:-1],y[1:],h,strict=True))
    return {j:(y[j]-(r*y[j-1]+l*y[j+1])/(l+r),4*l*r)
            for j,(l,r) in enumerate(zip(h[:-1],h[1:],strict=True),1)}


def prepared_point(line,witness):
    file,y=witness
    rows=responses(line,y)
    outside={j:(abs(x),limit,1 if x>0 else -1) for j,(x,limit) in rows.items() if abs(x)>limit}
    objective=negative_dot(line['w'],y)
    anchors=(('zero',[ZERO]*len(y)),('all_constraints',line['base']))
    clips=[]
    for name,u in anchors:
        at=responses(line,u)
        assert all(abs(v)<=b for v,b in at.values())
        z=negative_dot(line['w'],u)
        for sign in (1,-1):
            bounds={}
            for j,(v,b,s) in outside.items():
                a=sign*s*at[j][0]
                bound=(b-a)/(v-a)
                assert ZERO<=bound<ONE
                bounds[j]=bound
            clips.append((name,sign,z,sign*objective,bounds))
    return {'source':file,'objective':objective,'violating_centers':set(outside),'clips':clips}


def tighten(saved,K,w,repaired):
    lower,upper=saved['support']
    invalid=w['violating_centers'].intersection(K)
    if not invalid:
        value=abs(w['objective'])
        record={'anchor':None,'sign':1 if w['objective']>=0 else -1,'alpha_exact':encode_step(ONE)}
    elif repaired:
        trials=[]
        for a,s,L,H,B in w['clips']:
            v=min(B[j] for j in invalid)
            score=(1-v)*L+v*H
            trials.append((score,v,a,s))
        value,alpha,anchor,sign=max(trials)
        record={'anchor':anchor,'sign':sign,'alpha_exact':encode_step(alpha)}
    else:
        return
    if value>lower:
        assert value<=upper
        saved['support']=(value,upper)
        saved['lower_witness']={**record,'source':w['source'],'support_exact':encode_step(value)}


def classify(lo,hi,limit):
    assert ZERO<lo<=hi and limit>0
    if lo>limit:
        return 'excluded'
    return 'attained' if hi<=limit else 'unresolved'


def controls():
    t=[ZERO,Fraction(3,8),Fraction(5,8),ONE]
    original=dict(t=t,w=[ZERO,ONE,-ONE,ZERO],
                  base=[ZERO,-Fraction(15,64),Fraction(15,64),ZERO])
    point=[ZERO,-Fraction(1,2),Fraction(1,2),ZERO]
    w=prepared_point(original,('known-toy-point',point))
    a={'support':(Fraction(1,4),ONE),'lower_witness':None}
    tighten(a,{1,2},w,False)
    assert a['support'][0]==Fraction(1,4) and a['lower_witness'] is None
    v=next(x for x in w['clips'] if x[0]=='zero' and x[1]==1)
    alpha=min(v[4].values())
    assert alpha==Fraction(15,32)
    feasible=[alpha*x for x in point]
    assert all(abs(x)==lim for x,lim in responses(original,feasible).values())
    tighten(a,{1,2},w,True)
    assert a['support'][0]==negative_dot(original['w'],feasible)==Fraction(15,32)
    small=[classify(Fraction(15,32),Fraction(15,32),b) for b in (Fraction(15,32),Fraction(7,16))]
    assert small==['attained','excluded']
    return {'zero_anchor_step_exact':encode_step(alpha),'restored_support_exact':encode_step(a['support'][0]),
            'unrepaired_lower_exact':encode_step(Fraction(1,4)),'boundary_cases':small}


def inputs(parent,r111,old108,old109,old110,old107,state):
    v=read_json(parent/'verification.json')
    assert digest(parent/'verification.json')==R111_VERIFICATION_SHA
    assert v['result_sha256']==R111_SHA and v['unresolved_total']==35 and v['two_exchange_designs_excluded_total']==3206625
    f=parent/'verified-pending-additions.json'
    assert digest(f)==v['proof_files_sha256'][f.name]
    report=read_json(f)
    assert report['original_R111_result_sha256']==R111_SHA
    assert report['pooled_interval_exact_nm']==r111['inherited_pooled_interval_exact_nm']
    assert report['query_exact_nm']==r111['midpoint_radius_exact_nm']
    c,tracks=provenance(parent.parent,old108,old107)
    records,points,seeds,sha,_,_=read_ancestors(parent.parent,old108,old109,old110,tracks)
    assert sha==r111['archived_support_artifacts_sha256'] and len(sha)==66
    known={n:[{K for K,*_ in own} for own in records[n]] for n in NAMES}
    previous=[[((f'R108-R110:{t}',i),u) for i,u in enumerate(y)] for t,y in enumerate(points)]
    hashes={}
    for k in r111['queries']:
        file=parent/k['file']
        assert digest(file)==k['sha256']==v['proof_files_sha256'][file.name]
        p=read_json(file)
        n,t=p['certificate'],p['track']
        z=tracks[n][t]
        assert z['ids']==p['original_reference_indices'] and k['solver_status']==p['support']['solver_status']==0
        kept=set(p['retained_original_centers'])
        local=frozenset(j for j,i in enumerate(z['ids']) if i in kept)
        assert len(local)==len(kept)
        known[n][t].add(local)
        vector=tuple(map(decode,p['support']['adverse_errors_exact']))
        previous[t].append(((file.name,0),vector))
        hashes[file.name]=k['sha256']
    assert sum(map(len,previous))==94 and len(hashes)==24
    scale={n:c[n]['norm']*(c[n]['margin']/decode(report['query_exact_nm'])-c[n]['extra']) for n in NAMES}
    cases=[]
    old={}
    for n,count in zip(NAMES,(6,29),strict=True):
        r=report['certificates'][n]
        assert len(r['unresolved'])==r['counts']['unresolved']==count
        assert r['counts']['attained']==0 and r['counts']['excluded']==1275-count
        assert decode(r['threshold_support_exact'])==scale[n]
        old[n]=r['counts']['excluded'],decode(r['excluded_support_lower_exact'])
        assert old[n][1]>scale[n]
        S=[{tracks[n][t]['ids'][j] for j in K} for t,K in enumerate(seeds[n])]
        assert [set(z) for z in report['seed_designs'][n]]==S
        for raw in r['unresolved']:
            T=raw['modified_track']
            additions=raw['added_original_centers']
            assert len(additions)==2 and all(t==T and j not in S[t] for t,j in additions)
            W=raw['chosen_original_centers']
            assert set(W[1-T])==S[1-T] and set(W[T])==S[T]|{j for _,j in additions}
            assert len(W[0])+len(W[1])==53 and all(len(set(x))==len(x) for x in W)
            z=tracks[n][T]
            K=frozenset(j for j,i in enumerate(z['ids']) if i in W[T])
            assert len(K)==len(W[T]) and K not in known[n][T]
            P=[tuple(map(decode,x)) for x in raw['track_support_intervals_exact']]
            tot=tuple(sum(a) for a in zip(*P,strict=True))
            assert packed(tot)==raw['combined_support_interval_exact'] and classify(*tot,scale[n])=='unresolved'
            cases.append({'key':(n,raw['id']),'track':T,'K':K,'chosen':W[T],'adds':additions,
                          'changed_support':P[T],'other_support':P[1-T],
                          'initial_radius_upper':c[n]['margin']/(c[n]['extra']+tot[0]/c[n]['norm'])})
    cases.sort(key=lambda r:(-r['initial_radius_upper'],*r['key']))
    assert len(cases)==len({r['key'] for r in cases})==35
    assert len({(r['key'][0],r['track'],r['K']) for r in cases})==35
    state['original_frontier']={'file':f.name,'sha256':digest(f),'unresolved':len(cases)}
    state['archived_LPs']=94
    state['R111_support_artifacts']=hashes
    state['original_ancestor_support_artifacts']=sha
    return c,tracks,previous,scale,cases,old


def measure(case,table,scale):
    n,i=case['key']
    state=table[n,i]
    L,U=(a+b for a,b in zip(state['support'],case['other_support'],strict=True))
    return L,U,classify(L,U,scale[n])


def summaries(cases,states,scale,old,c):
    summary={}
    for method,state in states.items():
        by_certificate={}
        for n in NAMES:
            decisions=[]
            for r in cases:
                if r['key'][0]!=n:
                    continue
                L,U,k=measure(r,state,scale)
                bound=state[r['key']]
                decisions.append({'id':r['key'][1],'modified_support_exact':packed(bound['support']),
                                  'support_interval_exact':packed((L,U)),'classification':k,
                                  'lower_witness':bound['lower_witness'],'source_LP':bound['source_LP']})
            K=Counter(r['classification'] for r in decisions)
            best_lower=min([old[n][1],*(decode(z['support_interval_exact'][0]) for z in decisions)])
            hi=c[n]['margin']/(c[n]['extra']+best_lower/c[n]['norm'])
            by_certificate[n]={'counts':{'excluded':old[n][0]+K['excluded'],'attained':K['attained'],'unresolved':K['unresolved']},
                       'all_augmented_layouts_radius_upper_exact_nm':encode_step(hi),
                       'confirmed_two_exchange_designs_excluded':(old[n][0]+K['excluded'])*1275,'frontier':decisions}
        summary[method]=by_certificate
    return summary


def run(parent,out,started,state,old108,old109,old110,old107,r111):
    c,tracks,past,scale,cases,old=inputs(parent,r111,old108,old109,old110,old107,state)
    plan=out/'query-plan.json'
    atomic_json(plan,{'frontier':state['original_frontier'],'query_exact_nm':r111['midpoint_radius_exact_nm'],
                      'max_slots_per_arm':35,'methods':list(MODES),
                      'cases':[{'certificate':r['key'][0],'id':r['key'][1],'track':r['track'],'added_original_centers':r['adds'],
                                'radius_upper_exact_nm':encode_step(r['initial_radius_upper'])} for r in cases]})
    state['query_plan']={'file':plan.name,'sha256':digest(plan)}
    sets={m:{r['key']:{'support':r['changed_support'],'lower_witness':None,'source_LP':None} for r in cases} for m in MODES}
    memories={n:[[prepared_point(tracks[n][t],p) for p in past[t]] for t in (0,1)] for n in NAMES}
    for r in cases:
        n,_=r['key']
        for m in MODES:
            s=sets[m][r['key']]
            for w in memories[n][r['track']]:
                tighten(s,r['K'],w,m==MODES[1])
    state['initial_arms']=summaries(cases,sets,scale,old,c)
    state['stopped_for_time_budget']=False
    cp=out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'plan_frozen_and_archive_replayed'})
    for at,r in enumerate(cases,1):
        active=[m for m in MODES if measure(r,sets[m],scale)[2]=='unresolved']
        if not active:
            continue
        if TOTAL_LIMIT-(time.monotonic()-started)<RESERVE+LP_SECONDS:
            state['stopped_for_time_budget']=True
            break
        n,i=r['key']
        t=r['track']
        z=tracks[n][t]
        a,b,record=support(z['t'],z['w'],tuple(sorted(r['K'])),z['base'],z['zero'])
        proof=out/f'support-{n}-{i:04d}.json'
        atomic_json(proof,{'certificate':n,'original_design_id':i,'track':t,'chosen_original_centers':r['chosen'],
                          'added_original_centers':r['adds'],'original_readout_indices':z['ids'],'support':record})
        y=tuple(map(decode,record['adverse_errors_exact']))
        vector=(proof.name,y)
        p={s:prepared_point(tracks[s][t],vector) for s in NAMES}
        for m in active:
            own=sets[m][r['key']]
            L,U=own['support']
            own['support']=max(L,a),min(U,b)
            assert own['support'][0]<=own['support'][1]
            if a>L:
                own['lower_witness']={'anchor':None,'sign':1,'alpha_exact':encode_step(ONE),
                                      'source':proof.name,'support_exact':encode_step(a)}
            own['source_LP']=proof.name
            for source in cases:
                if source['track']==t:
                    tighten(sets[m][source['key']],source['K'],p[source['key'][0]],m==MODES[1])
        state['queries'].append({'plan_index':at,'certificate':n,'original_design_id':i,'track':t,'charged_methods':active,
                                 'file':proof.name,'sha256':digest(proof),'solver_status':record['solver_status']})
        atomic_json(cp,{**state,'stage':'shared_support_solved'})
    state['comparison']=summaries(cases,sets,scale,old,c)
    state['safe_required_exchanges_at_least_three']={
        m:all(rep['counts']['excluded']==1275 for rep in state['comparison'][m].values()) for m in MODES}
    state['distinct_support_solves']=len(state['queries'])
    state['charged_support_slots']={m:sum(m in q['charged_methods'] for q in state['queries']) for m in MODES}
    state['inherited_pooled_interval_exact_nm']=r111['inherited_pooled_interval_exact_nm']
    state['inherited_pooled_interval_nm']=r111['inherited_pooled_interval_nm']
    atomic_json(cp,{**state,'stage':'completed'})


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    started=time.monotonic()
    parent,out=a.parent,a.output
    d=audited_parent(parent,R111_SHA)
    old108,old109,old110,old107=[audited_parent(parent.parent/f'round-{j}',h)
                                 for j,h in ((108,R108_SHA),(109,R109_SHA),(110,R110_SHA),(107,R107_SHA))]
    assert d['raw_data_sha256']==old110['raw_data_sha256']==RAW_SHA and d['new_real_acquisitions']==0 and old110['one_exchange_excluded']
    core=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keep=('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
          'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions','original_reference_indices')
    state={k:d[k] for k in keep}
    state.update(R111_result_sha256=R111_SHA,R111_verification_sha256=R111_VERIFICATION_SHA,program_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),selected_total_chords=51,
                 augmented_constraint_count=53,total_seconds=TOTAL_LIMIT,per_LP_seconds=LP_SECONDS,reserve_seconds=RESERVE,
                 queries=[],new_independent_calibrations=0,raw_rasters_rescored=0)
    cp=out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_LIMIT-(time.monotonic()-started)))
    try:
        state['controls']=controls()
        run(parent,out,started,state,old108,old109,old110,old107,d)
        outcome='matched_time_limit' if state['stopped_for_time_budget'] else 'completed'
    except TimeoutError:
        state=read_json(cp)
        outcome='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':outcome,'checkpoint_sha256':digest(cp),'wall_seconds':time.monotonic()-started}
    atomic_json(out/'results.json',result)
    print(json.dumps({'analysis_status':outcome,'query_count':len(state['queries']),
                      'three_exchange_necessity':state.get('safe_required_exchanges_at_least_three'),
                      'counts':{m:{n:a['counts'] for n,a in q.items()} for m,q in state.get('comparison',{}).items()}}),flush=True)


if __name__=='__main__':
    main()
