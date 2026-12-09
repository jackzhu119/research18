"""Separate actual 51-chord candidates with exact finite witness inequalities."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import chain, product
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack

from archive_equivalence import digest
from p95_reference_global_witness_search import certify_pick, read_sources
from p95_reference_half_chord_budget import LP_SECONDS
from p95_reference_joint_chord_selection import finite_field
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, indices, scores
from p95_shared_raw_rank_patterns import rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_global_witness_search import RESULT_SHA as R115_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_three_exchange_projection import RESULT_SHA as R114_SHA
from verify_reference_two_exchange_superdesign import support_read


MODES=('frozen_witnesses','separated_witnesses')
MIP_SECONDS, ROOT_SECONDS, TOTAL_SECONDS, RESERVE=5.,4.,120.,16.
ZERO,ONE=Fraction(0),Fraction(1)


def exact(values):
    return list(map(encode_step,values))


def prior_evidence(parent, recent):
    p=parent.parent/'round-114'
    e=read_sources(p,audited_parent(p,R114_SHA))
    assert len(e['witness_files_sha256'])==295
    v=read_json(parent/'verification.json')
    receipt=read_json(parent/'archive_receipt.json')
    f=parent/'verified-actual-layouts.json'
    register_sha=digest(f)
    assert register_sha==v['proof_files_sha256'][f.name]==receipt['actual_layouts_sha256']
    saved=read_json(f)
    assert saved['query_exact_nm']==recent['query_exact_nm'] and saved['R115_result_sha256']==R115_SHA
    rejected={n:[] for n in NAMES}
    rows,positions=0,0
    for r in saved['strictly_excluded_at_query']:
        n=r['certificate']
        assert decode(r['loss_threshold_gap_exact'])>0
        rejected[n].append(sorted(j for K in r['chosen_original_centers'] for j in K))
        for t,filename in enumerate(r['support_files']):
            p=parent/filename
            h=digest(p)
            assert h==v['proof_files_sha256'][filename]
            a=read_json(p)
            line=e['tracks'][n][t]
            assert a['centers']==r['chosen_original_centers'][t] and a['original_reference_indices']==line['ids']
            assert a['certificate']==n and a['track']==t and a['support']['solver_status']==0
            item,u,m,k=support_read(line,a['centers'],a['support'])
            assert (m,k)==(a['signed_rows_replayed'],a['positions_replayed'])
            rows+=m
            positions+=k
            label=f'{parent.name}/{filename}'
            e['vectors'][t][label]=u
            e['registry'][n][t].append(item)
            e['witness_files_sha256'][label]=h
    assert (rows,positions)==(1240,424) and list(map(len,e['vectors']))==[258,49]
    assert len(e['witness_files_sha256'])==303 and [len(q) for q in rejected.values()]==[2,2]
    return e,rejected,register_sha


def minimal_sets(candidates, fixed=()):
    kept={}
    for V in sorted(candidates,key=lambda x:(x.bit_count(),x)):
        if not any(W&V==W for W in chain(fixed,kept)):
            kept[V]=candidates[V]
    return kept


def mandatory_sets(table, lines, quota, threshold):
    pairs={}
    for (V,(a,p)),(W,(b,q)) in product(table[0].items(),table[1].items()):
        if a+b>threshold and (V|W not in pairs or a+b>pairs[V|W][0]):
            pairs[V|W]=(a+b,p,q)
    pairs=minimal_sets(pairs)
    conditional=[]
    for pair in quota:
        lower=[z['floor'][k] for z,k in zip(lines,pair,strict=True)]
        new={}
        floor=[f'R107-floor/{t}/{k}' for t,k in enumerate(pair)]
        if sum(lower)>threshold:
            new[0]=(sum(lower),*floor)
        for t,record in enumerate(table):
            for V,(loss,source) in record.items():
                value=loss+lower[1-t]
                if value>threshold and (V not in new or value>new[V][0]):
                    new[V]=(value,source,floor[1]) if t==0 else (value,floor[0],source)
        conditional.append(minimal_sets(new,pairs))
    return pairs,conditional


def master(lines, seed, quota, points, rejected, threshold, budget=51, max_seed=47):
    centers=[j for z in lines for j in z['ids'][1:-1]]
    assert len(centers)==len(set(centers))
    col={i:j for j,i in enumerate(centers)}
    bits={j:1<<k for j,k in col.items()}
    decode_bit={1<<k:k for k in col.values()}
    z=tuple(range(len(centers),len(centers)+len(quota)))
    h=(z[-1]+1,z[-1]+2)
    width=h[-1]+1
    scale=sum(r['zero'] for r in lines)
    limits=[ONE]*(width-2)+[r['zero']/scale for r in lines]
    objective=[ZERO]*(width-2)+[ONE,ONE]
    rows=[]

    def append(label,A,b):
        rows.append((label,{j:Fraction(a) for j,a in A.items() if a},Fraction(b)))

    def equality(label,A,b):
        append(label,A,b)
        append(label,{j:-a for j,a in A.items()},-b)

    equality('one_allocation',dict.fromkeys(z,ONE),ONE)
    for t,line in enumerate(lines):
        X={col[i]:Fraction(1,budget) for i in line['ids'][1:-1]}
        C={j:Fraction(-a[t],budget) for j,a in zip(z,quota,strict=True)}
        equality(f'original_track_count/{t}',{**X,**C},ZERO)
        floor={j:line['floor'][a[t]]/scale for j,a in zip(z,quota,strict=True)}
        append(f'known_track_support_floor/{t}',{**floor,h[t]:-ONE},ZERO)
    append('known_seed_neighborhood',{
        col[line['ids'][i]]:Fraction(1,budget) for line,K in zip(lines,seed,strict=True) for i in K
    },Fraction(max_seed,budget))
    for i,X in enumerate(rejected):
        assert len(set(X))==budget and set(X)<=set(col)
        append(f'known_rejected_layout/{i}',{col[j]:Fraction(1,budget) for j in X},Fraction(budget-1,budget))

    table=scores(lines,points,bits)
    for t,values in enumerate(table):
        floors=min(lines[t]['floor'][a[t]] for a in quota)
        for V,(s,source) in sorted(values.items()):
            if s>floors:
                append(f'witness_support/{t}/{source}',{h[t]:-ONE,**{decode_bit[i]:-s/scale for i in indices(V)}},-s/scale)
    pair,conditional=mandatory_sets(table,lines,quota,threshold)
    for V,(_,a,b) in pair.items():
        append(f'witness_pair/{a}/{b}',{decode_bit[i]:-ONE for i in indices(V)},-ONE)
    for q,record in enumerate(conditional):
        for V,(_,a,b) in record.items():
            append(f'witness_given_allocation/{q}/{a}/{b}',{z[q]:ONE,**{decode_bit[i]:-ONE for i in indices(V)}},ZERO)
    kind=[1]*(width-2)+[0,0]
    A=sparse(rows,width)
    report={'center_order':centers,'allocations':[list(a) for a in quota],'allocation_columns':list(z),
            'support_columns':list(h),'normalizer_exact':encode_step(scale),'objective_exact':exact(objective),
            'variable_caps_exact':exact(limits),'integrality':kind,
            'rows':[{'row':name,'coefficients_exact':[[j,encode_step(a)] for j,a in sorted(R.items())],
                     'upper_exact':encode_step(b)} for name,R,b in rows]}
    sha=sha256(json.dumps(report,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    report.update({'model_sha256':sha,'matrix_shape':list(A.shape),'matrix_nonzeros':int(A.nnz),
                   'paired_clause_count':len(pair),'allocated_clause_counts':list(map(len,conditional)),
                   'witness_records_by_track':list(map(len,points))})
    return report,(rows,limits,objective,A,col,z,h,scale,kind)


def sparse(rows,width):
    values,indices_,ptr=[],[],[0]
    for _,row,_ in rows:
        for i,a in sorted(row.items()):
            indices_.append(i)
            values.append(float(a))
        ptr.append(len(values))
    return csr_matrix((values,indices_,ptr),shape=(len(rows),width))


def target_relaxation(model,T,seconds):
    rows,u,_,_,_,_,h,scale,_=model
    q={j:ONE for j in h}
    all_rows=[*rows,('original_query',q,T/scale)]
    cap=[*u,ONE]
    # The zero selection and unit slack are always feasible in this elastic form.
    assert all(b>=-ONE for _,_,b in all_rows)
    m=len(u)
    M=hstack((sparse(all_rows,m),csr_matrix(-np.ones((len(all_rows),1)))),format='csr')
    start=time.monotonic()
    f=linprog([0.]*m+[1.],A_ub=M,b_ub=[float(b) for _,_,b in all_rows],
              bounds=[(0.,float(x)) for x in cap],method='highs',options={'time_limit':seconds})
    elapsed=time.monotonic()-start
    multipliers=getattr(getattr(f,'ineqlin',None),'marginals',None)
    y=[]
    lower=ZERO
    if multipliers is not None and len(multipliers)==len(all_rows) and np.all(np.isfinite(multipliers)):
        y=[min(ZERO,rat(float(a))) for a in multipliers]
        residual=[ZERO]*m+[ONE]
        constant=ZERO
        for v,(_,R,b) in zip(y,all_rows,strict=True):
            if not v:
                continue
            constant+=v*b
            for j,a in R.items():
                residual[j]-=a*v
            residual[-1]+=v
        lower=max(ZERO,constant+sum(min(ZERO,b*r) for b,r in zip(cap,residual,strict=True)))
    u0=[ZERO]*m
    if f.x is not None and len(f.x)==m+1 and np.all(np.isfinite(f.x)):
        u0=[max(ZERO,min(b,rat(float(v)))) for v,b in zip(f.x[:-1],u,strict=True)]

    def slack(K):
        return max(ZERO,*(sum(a*K[j] for j,a in R.items())-b for _,R,b in all_rows))

    upper=slack(u0)
    if upper>ONE:
        u0=[ZERO]*m
        upper=slack(u0)
    assert ZERO<=lower<=upper<=ONE
    return {'status':int(f.status),'message':str(f.message),'time_limit':seconds,'elapsed_seconds':elapsed,
            'shape':list(M.shape),'normalizer_exact':encode_step(scale),'added_query_rhs_exact':encode_step(T/scale),
            'signed_elastic_multipliers_exact':exact(y),'elastic_primal_exact':exact([*u0,upper]),
            'elastic_objective_interval_exact':exact((lower,upper)),'root_strictly_excludes_query':lower>0}


def search(model, lines, quota, seconds):
    rows,limits,objective,A,by_original,z,h,scale,integers=model
    start=time.monotonic()
    f=milp(np.array(objective,dtype=float),integrality=integers,bounds=Bounds(np.zeros(len(limits)),np.array(limits,dtype=float)),
           constraints=LinearConstraint(A,-np.inf,np.array([b for _,_,b in rows],dtype=float)),
           options={'time_limit':seconds,'mip_rel_gap':1.e-6})
    elapsed=time.monotonic()-start
    diag={'status':int(f.status),'message':str(f.message),'elapsed_seconds':elapsed,'time_limit':seconds,
          'normalized_incumbent':finite_field(f,'fun'),'normalized_mip_dual_bound':finite_field(f,'mip_dual_bound'),
          'mip_gap':finite_field(f,'mip_gap'),'mip_node_count':finite_field(f,'mip_node_count')}
    if f.x is None or not np.all(np.isfinite(f.x)):
        return None,diag
    values=[int(round(x)) for x in f.x[:h[0]]]
    if any(x not in (0,1) or abs(a-x)>1.e-6 for a,x in zip(f.x[:h[0]],values,strict=True)):
        return None,diag
    if any(sum(a*values[i] for i,a in row.items())>b for _,row,b in rows if all(i<h[0] for i in row)):
        return None,diag
    selected=[j for j,a in enumerate(z) if values[a]==1]
    K=[tuple(i for i,j in enumerate(l['ids'][1:-1],1) if values[by_original[j]]) for l in lines]
    assert len(selected)==1 and tuple(map(len,K))==quota[selected[0]]
    return {'allocated_chords':list(quota[selected[0]]),'kept_local':K,'selected_selector':selected[0]},diag


def controls():
    F=Fraction
    t=[ZERO,F(3,8),F(5,8),ONE]
    w=[ZERO,ONE,-ONE,ZERO]
    base=[ZERO,-F(15,64),F(15,64),ZERO]
    points={'all':base,'zero':[ZERO,-F(1,2),F(1,2),ZERO],
            'left':[ZERO,F(3,16),F(15,16),ZERO],'right':[ZERO,-F(15,16),-F(3,16),ZERO]}
    lines=[{'t':t,'w':[s*a for a in w],'ids':[4*k+i for i in range(4)],'base':base,
            'floor':[s*q for q in (ONE,F(3,4),F(15,32))],'zero':s} for k,s in enumerate((ONE,2*ONE))]
    quota=[(0,2),(1,1),(2,0)]
    anchor=F(31,16)
    thresholds=(F(7,4),anchor)
    report={}
    for j,T in enumerate(thresholds):
        meta,model=master(lines,((),()),quota,(points,points),[],T,budget=2,max_seed=2)
        r=target_relaxation(model,T,2.)
        assert r['status']==0 and r['root_strictly_excludes_query']==(j==0)
        if j==1:
            witness=[ZERO,ZERO,ONE,ONE,ONE,ZERO,ZERO,F(1,3),F(5,16)]
            assert witness[-1]+witness[-2]==T/model[-2]
            assert all(sum(a*witness[i] for i,a in R.items())<=b for _,R,b in model[0])
            r['equality_point_exact']=exact(witness)
        report[str(j)]={'target_exact':encode_step(T),'model':meta,'elastic_proof':r}
    return {'known_discrete_minimum_support':encode_step(anchor),'cases':report}


def main():
    started=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,output=a.parent.resolve(),a.output.resolve()
    recent=audited_parent(parent,R115_SHA)
    home=Path(__file__).resolve().parent
    (output/'protocol.md').write_bytes((home/'protocol.md').read_bytes())
    query=decode(recent['query_exact_nm'])
    original=list(map(decode,recent['pooled_interval_exact_nm']))
    cp=output/'checkpoint.json'
    state={'R115_result_sha256':R115_SHA,'R115_verification_sha256':digest(parent/'verification.json'),
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(home/'protocol.md'),'theory_sha256':digest(home/'theory.md'),
           'query_exact_nm':recent['query_exact_nm'],'target_P95_exact_nm':recent['target_P95_exact_nm'],
           'original_readouts':recent['original_readouts'],'original_reference_indices':recent['original_reference_indices'],
           'original_allocation_count':50,'selected_total_chords':51,'minimum_exchange_distance':4,
           'per_MIP_seconds':MIP_SECONDS,'per_LP_seconds':LP_SECONDS,'per_elastic_LP_seconds':ROOT_SECONDS,
           'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,'inherited_pooled_interval_exact_nm':exact(original),
           'registered_R39_acquisitions':recent['registered_R39_acquisitions'],'prior_R55_replay_ids':recent['prior_R55_replay_ids'],
           'new_real_acquisitions':0,'new_simulated_acquisitions':0,'new_independent_calibrations':0,'raw_rasters_rescored':0}

    def save(stage,**extra):
        state.update(extra,stage=stage)
        atomic_json(cp,state)

    def available(cost):
        return time.monotonic()-started+cost+RESERVE<=TOTAL_SECONDS

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        e,negative,register_sha=prior_evidence(parent,recent)
        T={n:c['norm']*(c['margin']/query-c['extra']) for n,c in e['certificates'].items()}
        assert all(v>0 for v in T.values())
        proof=output/'controls.json'
        atomic_json(proof,controls())
        save('archive_replayed',raw_data_sha256=RAW_SHA,R115_layout_register_sha256=register_sha,
             original_witness_artifact_sha256=e['witness_files_sha256'],original_witness_records_by_track=list(map(len,e['vectors'])),
             controls={'file':proof.name,'sha256':digest(proof)},R114_closure_sha256=e['R114_closure_sha256'],
             R107_verification_sha256=e['R107_verification_sha256'],strict_loss_thresholds_exact={n:encode_step(v) for n,v in T.items()})
        frozen=e['vectors']
        adaptive=[dict(x) for x in frozen]
        actual={}
        cache={}
        roots={}
        trials=[]
        skips=[]

        def run_trial(n,mode,slot,meta,data,root):
            file=output/f'master-{slot}.json'
            atomic_json(file,{**meta,'slot':slot,'certificate':n,'method':mode})
            seal=(n,meta['model_sha256'])
            if root and seal not in roots:
                roots[seal]=target_relaxation(data,T[n],ROOT_SECONDS)
            if seal not in cache:
                cache[seal]=(search(data,e['tracks'][n],e['allocations'][n],MIP_SECONDS),slot)
            (pick,diag),location=cache[seal]
            picked=certify_pick(n,pick,e,T[n],output,actual,slot) if pick is not None else None
            path=output/f'trial-{slot}.json'
            record={'slot':slot,'certificate':n,'method':mode,'master':{'file':file.name,'sha256':digest(file)},
                    'MIP_reused_from_slot':None if slot==location else location,'MIP_diagnostic':diag,
                    'elastic_proof':roots[seal] if root else None,'actual_candidate':picked}
            atomic_json(path,record)
            trials.append({'slot':slot,'certificate':n,'method':mode,'file':path.name,'sha256':digest(path),
                           'status':diag['status'],'classification':picked['classification_at_query'] if picked else None,
                           'actual_tolerance_exact_nm':picked['radius_interval_exact_nm'] if picked else None,
                           'strictly_excludes_query':roots[seal]['root_strictly_excludes_query'] if root else False})
            save('candidate_search',trials=trials,skips=skips,unique_MIP_calls=len(cache),unique_root_LPs=len(roots),
                 distinct_new_actual_support_LPs=len(actual))
            return picked

        additions=[]
        for n in NAMES:
            slot=f'{n}-shared'
            if not available(MIP_SECONDS+2*LP_SECONDS):
                skips.append(slot)
                continue
            meta,data=master(e['tracks'][n],e['seeds'][n],e['allocations'][n],frozen,negative[n],T[n])
            pick=run_trial(n,'shared_first_slot',slot,meta,data,False)
            if pick is not None:
                if pick['classification_at_query']=='excluded':
                    negative[n].append(sorted(j for t in pick['tracks'] for j in t['centers']))
                for proof in pick['tracks']:
                    if 'file' in proof:
                        path=output/proof['file']
                        source=read_json(path)
                        assert digest(path)==proof['sha256']
                        t=proof['track']
                        adaptive[t][path.name]=tuple(map(decode,source['support']['adverse_errors_exact']))
                        additions.append({'track':t,'file':path.name,'sha256':proof['sha256']})
        save('shared_slot_evidence',new_separating_supports=additions,
             additional_strict_layout_exclusions={n:len(v)-2 for n,v in negative.items()})

        second=[]
        for n in NAMES:
            for mode,library in zip(MODES,(frozen,adaptive),strict=True):
                meta,data=master(e['tracks'][n],e['seeds'][n],e['allocations'][n],library,negative[n],T[n])
                second.append((n,mode,meta,data))
        path=output/'second-stage-plan.json'
        atomic_json(path,[{'certificate':n,'method':m,'model_sha256':s['model_sha256'],'shape':s['matrix_shape'],
                          'paired_clause_count':s['paired_clause_count'],'allocated_clause_counts':s['allocated_clause_counts']}
                          for n,m,s,_ in second])
        save('second_stage_frozen',second_stage_plan={'file':path.name,'sha256':digest(path)},
             final_target_layout_exclusions=negative)
        for n,mode,meta,data in second:
            slot=f'{n}-{mode}'
            if not available(MIP_SECONDS+2*LP_SECONDS+ROOT_SECONDS):
                skips.append(slot)
                continue
            run_trial(n,mode,slot,meta,data,True)

        best={m:max([original[0],*[decode(q['actual_tolerance_exact_nm'][0]) for q in trials
                            if q['method'] in (m,'shared_first_slot') and q['actual_tolerance_exact_nm'] is not None]]) for m in MODES}
        second_best={m:max([decode(q['actual_tolerance_exact_nm'][0]) for q in trials if q['method']==m
                            and q['actual_tolerance_exact_nm'] is not None],default=None) for m in MODES}
        out={n:{'strict_target_exclusion':any(q['certificate']==n and q['strictly_excludes_query'] for q in trials),
                'certified_target_attainment':any(q['certificate']==n and q['classification']=='attained' for q in trials)} for n in NAMES}
        assert all(not (x['strict_target_exclusion'] and x['certified_target_attainment']) for x in out.values())
        excluded=all(v['strict_target_exclusion'] for v in out.values())
        upper=min(original[-1],query) if excluded else original[-1]
        lower=max(best.values())
        assert lower<=upper and not (excluded and lower>=query)
        save('matched_time_limit' if skips else 'completed',trials=trials,skips=skips,unique_MIP_calls=len(cache),
             unique_root_LPs=len(roots),distinct_new_actual_support_LPs=len(actual),certificate_decisions=out,
             best_reachable_by_method_exact_nm={m:encode_step(v) for m,v in best.items()},
             second_stage_best_actual_exact_nm={m:None if v is None else encode_step(v) for m,v in second_best.items()},
             adaptive_improves_second_stage=all(v is not None for v in second_best.values()) and second_best[MODES[1]]>second_best[MODES[0]],
             certified_attained_original_query=lower>=query,certified_strictly_excluded_original_query=excluded,
             pooled_interval_exact_nm=exact((lower,upper)),pooled_interval_nm=list(map(float,(lower,upper))))
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=state['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':state['stage'],'wall_seconds':time.monotonic()-started,'checkpoint_sha256':digest(cp)}
    atomic_json(output/'results.json',result)
    print(json.dumps({'status':result['analysis_status'],'trial_count':len(result.get('trials',[])),
        'certificate_decisions':result.get('certificate_decisions'),'pooled_interval_nm':result.get('pooled_interval_nm')}))


if __name__=='__main__':
    main()
