"""Compare quota and placement support in the same 51-chord necessary model."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_global_witness_search import certify_pick
from p95_reference_half_chord_budget import LP_SECONDS, lp_rows
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE
from p95_reference_witness_separation import master, prior_evidence, search, sparse, target_relaxation
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_disjoint_track_support import RESULT_SHA as R117_SHA
from verify_reference_global_witness_search import RESULT_SHA as R115_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_two_exchange_superdesign import support_read
from verify_reference_witness_separation import RESULT_SHA as R116_SHA


METHODS=('block_count_minima','original_block_masks')
MIP_SECONDS,ROOT_SECONDS,TOTAL_SECONDS,RESERVE=12.,4.,120.,16.
ZERO,ONE=Fraction(0),Fraction(1)


def exact(values):
    return list(map(encode_step,values))


def read_inputs(parent,recent):
    root=parent.parent
    p116=root/'round-116'
    p115=root/'round-115'
    original=audited_parent(p116,R116_SHA)
    e,negative,_=prior_evidence(p115,audited_parent(p115,R115_SHA))
    assert original['query_exact_nm']==recent['query_exact_nm']
    assert original['original_reference_indices']==recent['original_reference_indices']
    q=decode(recent['query_exact_nm'])
    v=read_json(p116/'verification.json')
    register=p116/'verified-actual-layouts.json'
    sha=digest(register)
    assert sha==v['proof_files_sha256'][register.name]==read_json(p116/'archive_receipt.json')['actual_layouts_sha256']
    earlier=read_json(register)
    assert earlier['R116_result_sha256']==R116_SHA and earlier['query_exact_nm']==recent['query_exact_nm']
    historical=[]
    for row in earlier['strictly_excluded_at_query']:
        n=row['certificate']
        cert=e['certificates'][n]
        threshold=cert['norm']*(cert['margin']/q-cert['extra'])
        assert decode(row['actual_support_interval_exact'][0])>threshold
        negative[n].append(sorted(i for V in row['chosen_original_centers'] for i in V))
        bounds=[]
        for t,name in enumerate(row['support_files']):
            path=p116/name
            h=digest(path)
            assert h==v['proof_files_sha256'][name]
            s=read_json(path)
            line=e['tracks'][n][t]
            assert s['certificate']==n and s['track']==t and s['original_reference_indices']==line['ids']
            assert s['centers']==row['chosen_original_centers'][t]
            item,u,r,m=support_read(line,s['centers'],s['support'])
            assert r==s['signed_rows_replayed'] and m==s['positions_replayed']
            origin=f'{p116.name}/{name}'
            e['witness_files_sha256'][origin]=h
            e['vectors'][t][origin]=u
            e['registry'][n][t].append(item)
            bounds.append(item)
        historical.append((n,bounds,row))
    assert len(historical)==6 and list(map(len,negative.values()))==[5,5]
    assert list(map(len,e['vectors']))==[264,55] and len(e['witness_files_sha256'])==315

    sealed=read_json(parent/'verification.json')
    record=parent/'verified-block-support-manifest.json'
    manifest=digest(record)
    receipt=read_json(parent/'archive_receipt.json')
    assert manifest==sealed['proof_files_sha256'][record.name]==receipt['layout_evidence_sha256']
    s=read_json(record)
    assert s['R117_result_sha256']==R117_SHA and s['query_exact_nm']==recent['query_exact_nm']
    assert s['selected_total_chords']==51 and len(s['tilings'])==8
    selected={n:[[],[]] for n in NAMES}
    files={}
    count=0
    for a in s['tilings']:
        path=parent/a['file']
        h=digest(path)
        assert h==a['sha256']==sealed['proof_files_sha256'][path.name]
        files[path.name]=h
        w=read_json(path)
        n,t,first=w['certificate'],w['track'],w['first_block_size']
        line=e['tracks'][n][t]
        assert w['original_indices']==line['ids'] and w['direction_weights_exact']==exact(line['w'])
        assert w['normalized_positions_exact']==exact(line['t'])
        groups=[]
        for b in w['groups']:
            C=tuple(b['local_centers'])
            assert b['original_centers']==[line['ids'][i] for i in C]
            assert len(C)<=5 and tuple(b['mutable_locations'])==C[1:-1]
            minimum=list(map(decode,b['minimum_gain_by_count_exact']))
            options={tuple(z['selected_local_centers']):decode(z['gain_exact']) for z in b['subsets']}
            assert set(options)=={K for k in range(len(C)+1) for K in combinations(C,k)}
            assert minimum==[min(options[S] for S in combinations(C,k)) for k in range(len(C)+1)]
            groups.append({'centers':C,'original':tuple(b['original_centers']),'minima':minimum,'gain':options})
            count+=len(options)
        assert [i for g in groups for i in g['centers']]==list(range(1,len(line['ids'])-1))
        anchor=decode(w['anchor_support_exact'])
        assert anchor==-sum(x*y for x,y in zip(line['w'],map(decode,w['calibrated_anchor_exact']),strict=True))
        selected[n][t].append({'first':first,'anchor':anchor,'groups':groups})
    assert all([p['first'] for p in m]==[5,2] for group in selected.values() for m in group)
    assert count==sealed['replayed_local_subsets']==2508
    assert recent['strict_improvements_over_matched_baseline_target_quotas']==0
    return e,negative,selected,historical,{'R116_layout_register_sha256':sha,
        'R117_layout_manifest_sha256':manifest,'original_local_proofs_sha256':files}


def pattern_extension(common,data,patterns,mode):
    raw,U,c,_,position,z,h,scale,flags=data
    R=list(raw)
    upper=list(U)
    obj=list(c)
    kind=list(flags)
    expanded=[]

    def row(name,coefficients,b):
        R.append((name,{i:a for i,a in coefficients.items() if a},b))

    def equal(name,coefficients,b):
        row(name,coefficients,b)
        row(name,{i:-v for i,v in coefficients.items()},-b)

    for t,tilings in enumerate(patterns):
        for p in tilings:
            label=f'placement/{t}/{p["first"]}'
            lower={h[t]:-ONE}
            for i,block in enumerate(p['groups']):
                start=len(upper)
                keys=list(block['gain'])
                cols=range(start,start+len(keys))
                upper.extend([ONE]*len(keys))
                obj.extend([ZERO]*len(keys))
                kind.extend([0]*len(keys))
                equal(f'{label}/one_pattern/{i}',dict.fromkeys(cols,ONE),ONE)
                for j,q in zip(block['centers'],block['original'],strict=True):
                    here={k:ONE for k,K in zip(cols,keys,strict=True) if j in K}
                    equal(f'{label}/original_center/{q}',{position[q]:-ONE,**here},ZERO)
                for k,K in zip(cols,keys,strict=True):
                    v=block['gain'][K] if mode==METHODS[1] else block['minima'][len(K)]
                    assert block['gain'][K]>=v>=0
                    lower[k]=v/scale
                expanded.append({'track':t,'first_block_size':p['first'],'group':i,'original_centers':list(block['original']),
                                 'patterns':[list(K) for K in keys],'columns':list(cols)})
            row(f'{label}/support_floor',lower,-p['anchor']/scale)
    A=sparse(R,len(upper))
    packed={'common_model_sha256':common['model_sha256'],'common_row_count':len(raw),'original_columns':len(U),
            'center_order':common['center_order'],'allocations':common['allocations'],'allocation_columns':list(z),
            'support_columns':list(h),'normalizer_exact':encode_step(scale),'objective_exact':exact(obj),
            'variable_caps_exact':exact(upper),'integrality':kind,'pattern_index':expanded,
            'rows':[{'row':label,'coefficients_exact':[[j,encode_step(v)] for j,v in sorted(a.items())],
                     'upper_exact':encode_step(b)} for label,a,b in R]}
    sha=sha256(json.dumps(packed,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    packed.update(model_sha256=sha,matrix_shape=list(A.shape),matrix_nonzeros=int(A.nnz),
                  pattern_columns=len(upper)-len(U),pattern_count=len(expanded))
    return packed,(R,upper,obj,A,position,z,h,scale,kind)


def layout_floor(lines,patterns,kept,mode):
    output=[]
    for line,tilings,K in zip(lines,patterns,kept,strict=True):
        candidates=[line['floor'][len(K)]]
        for q in tilings:
            v=q['anchor']
            for block in q['groups']:
                J=tuple(i for i in block['centers'] if i in K)
                v+=block['gain'][J] if mode==METHODS[1] else block['minima'][len(J)]
            candidates.append(v)
        output.append(max(candidates))
    return output


def controls():
    t=[Fraction(i,10) for i in range(11)]
    C=(1,2,3)
    values={}
    for m in range(len(C)+1):
        for K in combinations(C,m):
            limits=[Fraction(2,5)]
            for _,_,_,A,b in lp_rows(t,K):
                limits.extend(b/a for i,a in A if i==2 and a>0)
            values[K]=min(limits)
    minimum=[min(v for K,v in values.items() if len(K)==m) for m in range(4)]
    assert values[1,]==values[3,]==Fraction(2,25) and values[2,]==minimum[1]==Fraction(1,25)
    meta={'model_sha256':'analytic_control','center_order':list(C),'allocations':[]}
    raw=([],[ONE]*5,[ZERO,ZERO,ZERO,ONE,ONE],sparse([],5),{j:j-1 for j in C},[],(3,4),ONE,[1,1,1,0,0])
    cover=[[{'first':3,'anchor':ZERO,'groups':[{'centers':C,'original':C,'gain':values,'minima':minimum}]}],[]]
    checks=[]
    for method in METHODS:
        report,m=pattern_extension(meta,raw,cover,method)
        for i,(S,v) in enumerate(values.items()):
            w=v if method==METHODS[1] else minimum[len(S)]
            x=[Fraction(j in S) for j in C]+[w,ZERO]+[Fraction(k==i) for k in range(len(values))]
            assert all(sum(a*x[j] for j,a in B.items())<=b for _,B,b in m[0])
        checks.append(report['model_sha256'])
    assert checks[0]!=checks[1]
    return {'side_singleton_exact':encode_step(values[1,]),'center_singleton_exact':encode_step(values[2,]),
            'count_one_minimum_exact':encode_step(minimum[1]),'full_patterns_checked_per_method':8,
            'control_model_sha256':dict(zip(METHODS,checks,strict=True))}


def replay_layout(n,K,upper,patterns,e):
    a,b=[layout_floor(e['tracks'][n],patterns[n],K,m) for m in METHODS]
    assert all(x<=y<=z for x,y,z in zip(a,b,upper,strict=True))
    return {m:exact(q) for m,q in zip(METHODS,(a,b),strict=True)}


def main():
    started=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,out=a.parent.resolve(),a.output.resolve()
    recent=audited_parent(parent,R117_SHA)
    home=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((home/'protocol.md').read_bytes())
    q=decode(recent['query_exact_nm'])
    prior=list(map(decode,recent['comparisons']['disjoint_sum']['pooled_interval_exact_nm']))
    cp=out/'checkpoint.json'
    state={'R117_result_sha256':R117_SHA,'R117_verification_sha256':digest(parent/'verification.json'),
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(home/'protocol.md'),'theory_sha256':digest(home/'theory.md'),
           'query_exact_nm':recent['query_exact_nm'],'target_P95_exact_nm':recent['target_P95_exact_nm'],
           'original_readouts':recent['original_readouts'],'original_reference_indices':recent['original_reference_indices'],
           'selected_total_chords':51,'original_allocation_count':50,'minimum_exchange_distance':4,
           'per_MIP_seconds':MIP_SECONDS,'per_LP_seconds':LP_SECONDS,'per_elastic_LP_seconds':ROOT_SECONDS,
           'controls':controls(),'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,
           'inherited_pooled_interval_exact_nm':exact(prior),'registered_R39_acquisitions':recent['registered_R39_acquisitions'],
           'prior_R55_replay_ids':recent['prior_R55_replay_ids'],'new_real_acquisitions':0,'new_simulated_acquisitions':0,
           'new_independent_calibrations':0,'raw_rasters_rescored':0}

    def save(stage,**extra):
        state.update(extra,stage=stage)
        atomic_json(cp,state)

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        e,neg,blocks,historical,hashes=read_inputs(parent,recent)
        cap={n:c['norm']*(c['margin']/q-c['extra']) for n,c in e['certificates'].items()}
        assert all(x>0 for x in cap.values())
        past=[]
        for n,R,src in historical:
            K=[x[0] for x in R]
            actual=[x[-1] for x in R]
            values=replay_layout(n,K,actual,blocks,e)
            past.append({'certificate':n,'R116_method':src['method'],'chosen_original_centers':src['chosen_original_centers'],
                         'true_upper_by_track_exact':exact(actual),'lower_by_method_exact':values})
        save('historical_layouts_replayed',raw_data_sha256=RAW_SHA,**hashes,R114_closure_sha256=e['R114_closure_sha256'],
             R107_verification_sha256=e['R107_verification_sha256'],original_error_witnesses_by_track=list(map(len,e['vectors'])),
             original_witness_artifact_sha256=e['witness_files_sha256'],known_rejected_designs=neg,
             historical_layout_replay=past,strict_loss_thresholds_exact={n:encode_step(v) for n,v in cap.items()})
        jobs=[]
        plan=[]
        for n in NAMES:
            common,data=master(e['tracks'][n],e['seeds'][n],e['allocations'][n],e['vectors'],neg[n],cap[n])
            for m in METHODS:
                model,lp=pattern_extension(common,data,blocks[n],m)
                f=out/f'{n}-{m}-model.json'
                atomic_json(f,{'certificate':n,'method':m,**model})
                plan.append({'certificate':n,'method':m,'file':f.name,'sha256':digest(f),'model_sha256':model['model_sha256'],
                    'matrix_shape':model['matrix_shape'],'pattern_columns':model['pattern_columns']})
                jobs.append((n,m,lp))
        f=out/'query-plan.json'
        atomic_json(f,plan)
        save('plan_frozen',query_plan={'file':f.name,'sha256':digest(f)},models=plan)
        results=[]
        fresh={}
        roots={}
        mip={}
        for (n,m,data),source in zip(jobs,plan,strict=True):
            if time.monotonic()-started+MIP_SECONDS+2*LP_SECONDS+ROOT_SECONDS+RESERVE>TOTAL_SECONDS:
                break
            key=(n,source['model_sha256'])
            if key not in roots:
                roots[key]=target_relaxation(data,cap[n],ROOT_SECONDS)
            if key not in mip:
                mip[key]=search(data,e['tracks'][n],e['allocations'][n],MIP_SECONDS)
            pick,diagnostic=mip[key]
            if pick is not None:
                pick=certify_pick(n,pick,e,cap[n],out,fresh,f'{n}-{m}')
                upper=[decode(t['support_interval_exact'][-1]) for t in pick['tracks']]
                W=list(map(frozenset,pick['kept_local']))
                pick['location_replay_lower_by_track_exact']=replay_layout(n,W,upper,blocks,e)
            f=out/f'{n}-{m}-trial.json'
            atomic_json(f,{'model':source,'MIP_diagnostic':diagnostic,'elastic_proof':roots[key],'actual_candidate':pick})
            results.append({'certificate':n,'method':m,'file':f.name,'sha256':digest(f),'MIP_status':diagnostic['status'],
                'root_strictly_excludes':roots[key]['root_strictly_excludes_query'],
                'candidate_radius_interval_exact_nm':None if pick is None else pick['radius_interval_exact_nm'],
                'candidate_classification':None if pick is None else pick['classification_at_query']})
            save('per_trial',trials=results,distinct_actual_support_LPs=len(fresh),unique_elastic_LPs=len(roots),unique_MIP_calls=len(mip))
        outcomes={n:{'strict_exclusion':any(a['certificate']==n and a['root_strictly_excludes'] for a in results),
                     'attainment':any(a['certificate']==n and a['candidate_classification']=='attained' for a in results)} for n in NAMES}
        assert all(not (w['strict_exclusion'] and w['attainment']) for w in outcomes.values())
        strict=all(w['strict_exclusion'] for w in outcomes.values())
        best={m:max([decode(a['candidate_radius_interval_exact_nm'][0]) for a in results
                     if a['method']==m and a['candidate_radius_interval_exact_nm'] is not None],default=None) for m in METHODS}
        lo=max([prior[0],*[z for z in best.values() if z is not None]])
        hi=min(q,prior[1]) if strict else prior[1]
        assert lo<=hi and not (strict and lo>=q)
        better=all(z is not None for z in best.values()) and best[METHODS[1]]>best[METHODS[0]]
        improved_history=sum(s['lower_by_method_exact'][METHODS[0]]!=s['lower_by_method_exact'][METHODS[1]] for s in past)
        save('completed' if len(results)==len(plan) else 'matched_time_limit',trials=results,
             distinct_actual_support_LPs=len(fresh),unique_elastic_LPs=len(roots),unique_MIP_calls=len(mip),
             best_new_actual_endpoint_by_method_exact_nm={m:None if v is None else encode_step(v) for m,v in best.items()},
             strict_historical_layout_loss_increases=improved_history,new_actual_comparison_gain=better,
             decisions=outcomes,certified_pooled_target_attainment=lo>=q,certified_pooled_strict_target_exclusion=strict,
             pooled_interval_exact_nm=exact((lo,hi)),pooled_interval_nm=list(map(float,(lo,hi))))
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=state['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':state['stage'],'wall_seconds':time.monotonic()-started,'checkpoint_sha256':digest(cp)}
    atomic_json(out/'results.json',result)
    print(json.dumps({'status':result['analysis_status'],'decision':result.get('decisions'),
                      'trial_count':len(result.get('trials',[])),'pooled_interval_nm':result.get('pooled_interval_nm')}))


if __name__=='__main__':
    main()
