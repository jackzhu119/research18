"""Certify one-center exchange neighborhoods under the archived AFM model."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, dot, lp_rows, support
from p95_reference_pooled_design_witness import R107_SHA, load_tracks, radius_for
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA


R108_VERIFICATION_SHA = '1e0475c1cf2534d755c18aeed30443cc0a09b59f58643d917bdee6a5e9ca457d'
MODES = ('within_track_exchange','all_exchanges')
ZERO,ONE = Fraction(0),Fraction(1)
SLOTS_PER_MODE = 16
TOTAL_LIMIT,RESERVE = 120.,12.


def serialize(numbers):
    return list(map(encode_step,numbers))


def append_multiplier(residual,caps,terms,limit):
    """Minimize the change in a valid dual upper bound for one added sign."""
    knots = [ZERO]
    for j,a in terms:
        positive = residual[j]/a
        if positive>0:
            knots.append(positive)
    previous = sum(caps[j]*abs(residual[j]) for j,_ in terms)
    return min((limit*k+sum(caps[j]*abs(residual[j]-k*a) for j,a in terms)-previous,k) for k in knots)


def original_chord_rows(line):
    raw = lp_rows(line['t'],range(1,len(line['t'])-1))
    out = {j:[] for j in range(1,len(line['t'])-1)}
    for kind,j,sign,terms,cap in raw:
        if kind=='chord':
            out[j].append((sign,terms,cap))
    assert all(len(a)==2 and a[0][0]==1 and a[1][0]==-1 for a in out.values())
    return out


def collect_primals(line,rows,points):
    n=len(line['t'])
    vals=[]
    for u in points:
        assert len(u)==n and u[0]==u[-1]==0
        assert all(abs(x)<=4*t*(1-t) for t,x in zip(line['t'],u,strict=True))
        assert all(abs(b-a)<=4*(y-x) for a,b,x,y in zip(u[:-1],u[1:],line['t'][:-1],line['t'][1:],strict=True))
        bad=frozenset(j for j,sides in rows.items()
                      if any(sum(a*u[i] for i,a in terms)>cap for _,terms,cap in sides))
        val=abs(dot(line['w'],u))
        vals.append((bad,val))
    return vals


def track_transports(line,kept,base_certificate,point_library):
    """Return exact replays for all distinct single-track edits of this seed."""
    t=line['t']
    n=len(t)
    f=[4*x*(1-x) for x in t]
    chord=original_chord_rows(line)
    missing=sorted(set(chord)-set(kept))
    input_R=[-x for x in line['w']]
    input_C=ZERO
    released={j:[] for j in kept}
    rows=lp_rows(t,kept)
    assert len(rows)==len(base_certificate['dual_inequality_multipliers_exact'])
    for alpha,(kind,j,_,a,b) in zip(map(decode,base_certificate['dual_inequality_multipliers_exact']),rows,strict=True):
        assert alpha>=0
        for i,q in a:
            input_R[i]-=alpha*q
        input_C+=alpha*b
        if kind=='chord':
            released[j].append((alpha,a,b))
    D=input_C+sum(c*abs(x) for c,x in zip(f,input_R,strict=True))
    assert D==decode(base_certificate['dual_support_upper_exact'])
    known_upper=min(D,line['zero'])
    assert known_upper==decode(base_certificate['max_loss_interval_exact'][1])
    pts=collect_primals(line,chord,point_library)
    records={}
    K=frozenset(kept)
    for d in [None,*kept]:
        C,R=input_C,list(input_R)
        if d is not None:
            for alpha,a,b in released[d]:
                C-=alpha*b
                for i,k in a:
                    R[i]+=alpha*k
        removed_value=C+sum(c*abs(x) for c,x in zip(f,R,strict=True))
        remaining=K if d is None else K-{d}
        for added in [None,*missing]:
            design=remaining if added is None else remaining|{added}
            upper=removed_value
            sign=0
            mu=ZERO
            if added is not None:
                choices=[(*append_multiplier(R,f,terms,cap),s) for s,terms,cap in chord[added]]
                shift,mu,sign=min(choices)
                assert shift<=0
                upper+=shift
            lower=max([line['floor'][len(design)],*(v for invalid,v in pts if not invalid&design)])
            upper=min(upper,line['zero'])
            assert ZERO<lower<=upper
            records[d,added]={'selection':tuple(sorted(design)),'bounds':(lower,upper),
                              'sign':sign,'added_multiplier':mu}
    assert records[None,None]['bounds'][1]==known_upper
    return records


def all_exchanges(kept,counts):
    dropped=[(t,j) for t,K in enumerate(kept) for j in K]
    added=[(t,j) for t,n in enumerate(counts) for j in range(1,n+1) if j not in kept[t]]
    return list(product(dropped,added))


def controls():
    r=[Fraction(1)]
    weights=[ONE]
    bound=Fraction(1,4)
    plus=append_multiplier(r,weights,((0,ONE),),bound)
    minus=append_multiplier([-r[0]],weights,((0,-ONE),),bound)
    assert plus==minus==(-Fraction(3,4),ONE)
    assert append_multiplier(r,weights,((0,-ONE),),bound)==(ZERO,ZERO)
    t=[ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w=[ZERO,ONE,-ONE,ZERO]
    full=[ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    a=ONE+append_multiplier([ZERO]*4,[4*x*(1-x) for x in t],
                             original_chord_rows({'t':t})[1][0][1],Fraction(3,8))[0]
    lo,hi,proof=support(t,w,(1,),full,ONE)
    assert lo<=Fraction(3,4)<=hi<=a==ONE and hi-lo<Fraction(1,10**9)
    floors=[ONE,Fraction(3,4),Fraction(15,32)]
    toy={'t':t,'w':w,'floor':floors,'zero':ONE}
    transport=track_transports(toy,(1,),proof,[full,list(map(decode,proof['adverse_errors_exact']))])
    for r in transport.values():
        x,y=r['bounds']
        assert x<=floors[len(r['selection'])]<=y
    e=all_exchanges([(1,),(1,)],(2,2))
    assert len(e)==4 and sum(drop[0]==add[0] for drop,add in e)==2
    return {'one_row_both_signs_exact':serialize((plus[0]+1,minus[0]+1)),
            'one_row_multiplier_exact':encode_step(plus[1]),
            'wide_transported_upper_exact':encode_step(a),'queried_small_support_exact':serialize((lo,hi)),
            'enumerated_total':len(e),'enumerated_within_track':2,'toy_transported_bounds':[
                {'removed':d,'added':j,'support_interval_exact':serialize(r['bounds'])} for (d,j),r in transport.items()]}


def get_baselines(parent,old,r107,state):
    chain=load_tracks(parent.parent/'round-107',r107,state)
    verified=read_json(parent/'verification.json')
    supports={t:[] for t in (0,1)}
    anchors={}
    ledger={}
    for note in old['candidate_solves']:
        p=parent/note['file']
        assert digest(p)==note['sha256']==verified['proof_files_sha256'][p.name]
        d=read_json(p)
        assert d['certificate']==note['certificate'] and d['method']==note['method']
        c=d['candidate']
        for t,q in enumerate(c['tracks']):
            supports[t].append(list(map(decode,q['support']['adverse_errors_exact'])))
        ledger[p.name]=note['sha256']
        if d['method']=='pooled_allocation':
            anchors[d['certificate']]=c
    state['R108_support_sources_sha256']=ledger
    assert list(anchors)==['R89_transported','R90_reoptimized'] and [len(x) for x in supports.values()]==[4,4]
    assert anchors['R89_transported']['allocated_chords']==[20,31] and anchors['R90_reoptimized']['allocated_chords']==[22,29]
    return chain,anchors,supports


def build_neighbors(lines,anchor,points):
    seed = [tuple(q) for q in anchor['kept_local']]
    assert sum(map(len,seed))==51
    records=[]
    for i,x in enumerate(lines):
        src=anchor['tracks'][i]
        assert src['original_reference_indices']==x['ids']
        assert src['chosen_original_centers']==[x['ids'][j] for j in seed[i]]
        records.append(track_transports(x,seed[i],src['support'],points[i]))
    inherited = [r[None,None]['bounds'] for r in records]
    cap_lo,cap_hi=map(sum,zip(*inherited,strict=True))
    l0,h0=map(decode,anchor['combined_support_exact'])
    assert l0<=cap_lo<=cap_hi==h0
    choices=[]
    for drop,add in all_exchanges(seed,(53,49)):
        t,r = drop
        u,j = add
        row=[records[i][r if i==t else None,j if i==u else None] for i in (0,1)]
        local = tuple(x['selection'] for x in row)
        lower,upper=map(sum,zip(*(x['bounds'] for x in row),strict=True))
        external=(lines[t]['ids'][r],lines[u]['ids'][j])
        choices.append({'id':len(choices)+1,'removed':(t,external[0]),'added':(u,external[1]),'external':external,
                        'same_track':t==u,'selection':local,'geometry':row,'bounds':(lower,upper)})
    assert len(choices)==2601
    return choices, tuple(seed), (cap_lo,cap_hi)


def available_track_keys(choice,seed):
    return [(k,K) for k,K in enumerate(choice['selection']) if K!=seed[k]]


def choose_slots(rows,seed,lower_seed):
    remaining=[r for r in rows if r['bounds'][0]<lower_seed]
    by_hi=sorted(remaining,key=lambda r:(r['bounds'][1],*r['external']))
    by_lo=sorted(remaining,key=lambda r:(r['bounds'][0],*r['external']))
    picked=[]
    proposed_ids=[]
    fed=set()
    while len(picked)<SLOTS_PER_MODE:
        path=[by_hi,by_lo][len(proposed_ids)%2]
        for r in path:
            new = [p for p in available_track_keys(r,seed) if p not in fed]
            if new and len(picked)+len(new)<=SLOTS_PER_MODE:
                proposed_ids.append(r['id'])
                picked.extend(new)
                fed.update(new)
                break
        else:
            break
    return picked,proposed_ids


def serialized_case(row):
    return {'id':row['id'],'removed':row['removed'],'added':row['added'],'combined_support_exact':serialize(row['bounds']),
            'tracks':[{'support_exact':serialize(p['bounds']),'added_sign':p['sign'],
                       'added_multiplier_exact':encode_step(p['added_multiplier'])} for p in row['geometry']]}


def evaluate(rows,initial,certificate,mid,fixed_up,proofs):
    # Every locally queried track can refine all designs using that unchanged set.
    records=[]
    for r in rows:
        a,b=ZERO,ZERO
        for k,z in enumerate(r['geometry']):
            lo,hi=z['bounds']
            other=proofs.get((k,z['selection']))
            if other is not None:
                x,y,_=other
                lo=max(lo,x)
                hi=min(hi,y)
            assert ZERO<lo<=hi
            a+=lo
            b+=hi
        lower,upper=radius_for(b,certificate),radius_for(a,certificate)
        assert lower<=upper
        records.append((lower,upper,r['id'],r['removed'],r['added']))
    best=max(records,key=lambda q:(q[0],-q[2]))
    largest=max(records,key=lambda q:(q[1],-q[2]))
    attained=max(best[0],radius_for(initial[1],certificate))
    return {'neighbor_count':len(records),'solved_track_sets':len(proofs),
            'best_neighbor':{'id':best[2],'removed':best[3],'added':best[4],
                             'interval_nm_exact':serialize(best[:2]),'interval_nm':list(map(float,best[:2]))},
            'certified_local_upper_exact_nm':encode_step(largest[1]),
            'attainable_with_seed_exact_nm':encode_step(attained),'attainable_with_seed_nm':float(attained),
            'query_unresolved_neighbors':sum(lo<mid<=hi for lo,hi,*_ in records),
            'strictly_excluded_at_query':sum(hi<mid for _,hi,*_ in records),
            'attaining_neighbors':sum(lo>=mid for lo,*_ in records),'neighbors_strictly_above_fixed_bound':sum(lo>fixed_up for lo,*_ in records)}


def run(parent,out,started,old,r107,r105,state):
    lines,anchors,points=get_baselines(parent,old,r107,state)
    mid=decode(old['midpoint_radius_exact_nm'])
    fix=decode(old['endpoints']['fixed_interval_exact_nm'][1])
    global_lo,global_hi=map(decode,old['endpoints']['pooled_interval_exact_nm'])
    cohorts={}
    receipts={}
    analyses={}
    edges={}
    for name,chain in lines.items():
        choices,seed,origin=build_neighbors(chain,anchors[name],points)
        intra=[r for r in choices if r['same_track']]
        assert len(intra)=={'R89_transported':1218,'R90_reoptimized':1262}[name]
        fn=out/f'{name}-analytic-neighbors.json'
        atomic_json(fn,{'certificate':name,'start_support_exact':serialize(origin),
                        'start_selected_original_centers':[x['chosen_original_centers'] for x in anchors[name]['tracks']],
                        'neighbors':[serialized_case(r) for r in choices]})
        edges[name]={'file':fn.name,'sha256':digest(fn),'neighbors':len(choices)}
        for mode,pop in zip(MODES,(intra,choices),strict=True):
            slots,edits=choose_slots(pop,seed,origin[0])
            cohorts[name,mode]={'slots':slots,'choices':edits,'origin':origin,'pop':pop}
            receipts[name,mode]={}
    plan=out/'query-plan.json'
    schedule=[]
    for (name,mode),q in cohorts.items():
        original=[{'track':k,'centers':[lines[name][k]['ids'][j] for j in K]} for k,K in q['slots']]
        schedule.append({'certificate':name,'method':mode,'proposing_exchange_ids':q['choices'],'slots':original})
    atomic_json(plan,{'slot_cap':SLOTS_PER_MODE,'cohorts':schedule,'positive_query_exact_nm':old['midpoint_radius_exact_nm'],
                      'R108_analytic_neighbors':edges})
    state['query_plan']={'file':plan.name,'sha256':digest(plan),'planned_slots':sum(len(v['slots']) for v in cohorts.values())}
    state['analytic_proofs']=edges
    checkpoint=out/'checkpoint.json'
    atomic_json(checkpoint,{**state,'stage':'plan_frozen'})
    shared={}
    next_proof=0
    for slot in range(SLOTS_PER_MODE):
        active=[(key,q['slots'][slot]) for key,q in cohorts.items() if len(q['slots'])>slot]
        needed={ (key[0],*slotkey) for key,slotkey in active }-set(shared)
        if TOTAL_LIMIT-(time.monotonic()-started)<RESERVE+LP_SECONDS*len(needed):
            break
        for group,slotkey in active:
            name,mode=group
            k,K=slotkey
            key=(name,k,K)
            prior=shared.get(key)
            if prior is None:
                item=lines[name][k]
                lo,hi,P=support(item['t'],item['w'],K,item['base'],item['zero'])
                next_proof+=1
                path=out/f'support-{next_proof:02d}.json'
                atomic_json(path,{'certificate':name,'track':k,'centers':[item['ids'][j] for j in K],
                                  'original_reference_indices':item['ids'],'proof':P})
                entry={'file':path.name,'sha256':digest(path),'solver_status':P['solver_status']}
                shared[key]=(lo,hi,entry)
            entry=shared[key][2]
            receipts[group][slotkey]=shared[key]
            state['queries'].append({'position':slot+1,'certificate':name,'method':mode,'track':k,
                                     'new_LP':prior is None,**entry})
        atomic_json(checkpoint,{**state,'stage':'matched_slots'})
    for (name,mode),q in cohorts.items():
        analyses.setdefault(name,{})[mode]=evaluate(q['pop'],q['origin'],r105['certificates'][name],mid,fix,receipts[name,mode])
    best_mode={m:max(decode(c[m]['attainable_with_seed_exact_nm']) for c in analyses.values()) for m in MODES}
    actual=max([global_lo,*best_mode.values()])
    assert actual<=global_hi
    state['analyses']=analyses
    state['pooled_interval_exact_nm']=serialize((actual,global_hi))
    state['pooled_interval_nm']=list(map(float,(actual,global_hi)))
    state['by_method_attainable_exact_nm']={m:encode_step(v) for m,v in best_mode.items()}
    state['strict_global_lower_improvement']=actual>global_lo
    state['strict_fixed_allocation_separation']=actual>fix
    state['query_attainable']=actual>=mid
    state['strict_original_query_counterexample']=actual>mid
    state['all_neighbors_excluded_from_query']=all(decode(c[MODES[1]]['certified_local_upper_exact_nm'])<mid for c in analyses.values())
    state['distinct_support_solves']=next_proof
    atomic_json(checkpoint,{**state,'stage':'completed'})


def main():
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    started=time.monotonic()
    parent,out=a.parent,a.output
    old=audited_parent(parent,R108_SHA)
    r107=audited_parent(parent.parent/'round-107',R107_SHA)
    r105=audited_parent(parent.parent/'round-105',R105_SHA)
    assert digest(parent/'verification.json')==R108_VERIFICATION_SHA
    assert old['raw_data_sha256']==r107['raw_data_sha256']==r105['raw_data_sha256']==RAW_SHA
    assert old['new_real_acquisitions']==0
    core=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    shared=('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state={k:old[k] for k in shared}
    state.update(R108_result_sha256=R108_SHA,R108_verification_sha256=R108_VERIFICATION_SHA,
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 selected_total_chords=51,per_certificate_method_slots=SLOTS_PER_MODE,per_support_LP_seconds=LP_SECONDS,
                 total_seconds=TOTAL_LIMIT,reserved_seconds=RESERVE,queries=[],new_independent_calibrations=0,raw_rasters_rescored=0)
    ck=out/'checkpoint.json'
    atomic_json(ck,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_LIMIT-(time.monotonic()-started)))
    try:
        state['controls']=controls()
        run(parent,out,started,old,r107,r105,state)
        status='completed' if len(state['queries'])==state['query_plan']['planned_slots'] else 'matched_slot_limit'
    except TimeoutError:
        state=read_json(ck)
        status='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':status,'checkpoint_sha256':digest(ck),'wall_seconds':time.monotonic()-started}
    atomic_json(out/'results.json',result)
    print(json.dumps({'analysis_status':status,'comparative_slots':len(state['queries']),
                      'pooled_interval_nm':state.get('pooled_interval_nm'),
                      'query_attainable':state.get('query_attainable')}),flush=True)


if __name__=='__main__':
    main()
