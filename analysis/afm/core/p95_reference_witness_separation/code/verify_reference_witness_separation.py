"""Rebuild R116's exact rows and replay its original supports and elastic bounds."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_reference_global_witness_search import read_sources
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_global_witness_search import RESULT_SHA as R115_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_three_exchange_projection import RESULT_SHA as R114_SHA
from verify_reference_three_exchange_witness_cuts import raw_scores
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA='e773a4b74fa1a546e887fac7931ddce1202ee89a90c266eddaf066a8c7adea21'
MODES=('frozen_witnesses','separated_witnesses')
ZERO,ONE=F(0),F(1)


def exact(seq):
    return list(map(encode_step,seq))


def sources(run,d):
    root=run.parent
    q=root/'round-115'
    r=audited_parent(q,R115_SHA)
    assert d['R115_result_sha256']==R115_SHA and digest(q/'verification.json')==d['R115_verification_sha256']
    v=read_json(q/'verification.json')
    f=q/'verified-actual-layouts.json'
    assert digest(f)==v['proof_files_sha256'][f.name]==d['R115_layout_register_sha256']
    register=read_json(f)
    assert register['R115_result_sha256']==R115_SHA and register['query_exact_nm']==d['query_exact_nm']
    for k in ('query_exact_nm','target_P95_exact_nm','original_readouts','original_reference_indices',
              'registered_R39_acquisitions','prior_R55_replay_ids'):
        assert d[k]==r[k]
    assert d['inherited_pooled_interval_exact_nm']==r['pooled_interval_exact_nm']
    p=root/'round-114'
    e=read_sources(p,audited_parent(p,R114_SHA))
    assert all(e[k]==d[k] for k in ('R114_closure_sha256','R107_verification_sha256'))
    negative={n:[] for n in NAMES}
    counts=[0,0]
    for case in register['strictly_excluded_at_query']:
        n=case['certificate']
        assert decode(case['loss_threshold_gap_exact'])>0
        chosen=case['chosen_original_centers']
        negative[n].append(sorted(chosen[0]+chosen[1]))
        for t,name in enumerate(case['support_files']):
            f=q/name
            h=digest(f)
            assert h==v['proof_files_sha256'][name]
            line=e['tracks'][n][t]
            b=read_json(f)
            assert b['certificate']==n and b['track']==t and b['centers']==chosen[t]
            assert line['ids']==b['original_reference_indices'] and b['support']['solver_status']==0
            item,u,rows,pos=support_read(line,b['centers'],b['support'])
            assert (rows,pos)==(b['signed_rows_replayed'],b['positions_replayed'])
            origin=f'{q.name}/{name}'
            e['registry'][n][t].append(item)
            e['vectors'][t][origin]=u
            e['witness_files_sha256'][origin]=h
            counts[0]+=rows
            counts[1]+=pos
    assert counts==[1240,424] and list(map(len,negative.values()))==[2,2]
    assert e['witness_files_sha256']==d['original_witness_artifact_sha256'] and len(e['witness_files_sha256'])==303
    assert list(map(len,e['vectors']))==d['original_witness_records_by_track']==[258,49]
    return e,negative


def assembling(lines,seed,slots,points,negative,T,budget=51,cap=47):
    sites=[j for line in lines for j in line['ids'][1:-1]]
    cols={j:i for i,j in enumerate(sites)}
    bit={j:1<<i for j,i in cols.items()}
    order=lambda W:sum(bit[j] for j in W)
    z=list(range(len(sites),len(sites)+len(slots)))
    h=[z[-1]+1,z[-1]+2]
    scale=sum(line['zero'] for line in lines)
    dim=h[-1]+1
    out=[]

    def row(name,coef,rhs):
        out.append((name,{i:F(a) for i,a in coef.items() if a},F(rhs)))

    def equality(name,coef,b):
        row(name,coef,b)
        row(name,{i:-a for i,a in coef.items()},-b)

    equality('one_allocation',dict.fromkeys(z,1),1)
    for t,line in enumerate(lines):
        equality(f'original_track_count/{t}',{**dict.fromkeys((cols[i] for i in line['ids'][1:-1]),F(1,budget)),
                    **{i:F(-k[t],budget) for i,k in zip(z,slots,strict=True)}},0)
        row(f'known_track_support_floor/{t}',{h[t]:-1,**{i:line['floor'][k[t]]/scale for i,k in zip(z,slots,strict=True)}},0)
    row('known_seed_neighborhood',{cols[l['ids'][i]]:F(1,budget) for l,K in zip(lines,seed,strict=True) for i in K},F(cap,budget))
    for j,U in enumerate(negative):
        assert len(set(U))==budget
        row(f'known_rejected_layout/{j}',dict.fromkeys((cols[i] for i in U),F(1,budget)),F(budget-1,budget))
    table=[raw_scores(l,points[t],t) for t,l in enumerate(lines)]
    for t,values in enumerate(table):
        lo=min(lines[t]['floor'][a[t]] for a in slots)
        for W,(s,k) in sorted(values.items(),key=lambda p:order(p[0])):
            if s>lo:
                row(f'witness_support/{t}/{k}',{h[t]:-1,**dict.fromkeys((cols[i] for i in W),-s/scale)},-s/scale)

    def best(stream):
        found={}
        for W,s,a,b in stream:
            if s>T and (W not in found or s>found[W][0]):
                found[W]=(s,a,b)
        return found

    def smallest(found,always):
        result={}
        for V in sorted(found,key=lambda W:(len(W),order(W))):
            if not any(W<=V for W in always) and not any(W<=V for W in result):
                result[V]=found[V]
        return result

    pair=smallest(best((V|W,a+b,p,q) for (V,(a,p)),(W,(b,q)) in product(*[x.items() for x in table])),())
    for W,(_,a,b) in pair.items():
        row(f'witness_pair/{a}/{b}',dict.fromkeys((cols[i] for i in W),-1),-1)
    conditional=[]
    for j,k in enumerate(slots):
        a,b=(lines[t]['floor'][l] for t,l in enumerate(k))
        p,q=f'R107-floor/0/{k[0]}',f'R107-floor/1/{k[1]}'
        C=smallest(best([(frozenset(),a+b,p,q),*[(V,s+b,w,q) for V,(s,w) in table[0].items()],
                        *[(V,a+s,p,w) for V,(s,w) in table[1].items()]]),pair)
        conditional.append(len(C))
        for W,(_,x,y) in C.items():
            row(f'witness_given_allocation/{j}/{x}/{y}',{z[j]:1,**dict.fromkeys((cols[i] for i in W),-1)},0)
    U=[ONE]*(dim-2)+[line['zero']/scale for line in lines]
    v=[ZERO]*(dim-2)+[ONE,ONE]
    input_rows={'center_order':sites,'allocations':[list(a) for a in slots],'allocation_columns':z,
                'support_columns':h,'normalizer_exact':encode_step(scale),'objective_exact':exact(v),
                'variable_caps_exact':exact(U),'integrality':[1]*(dim-2)+[0,0],
                'rows':[{'row':name,'coefficients_exact':[[i,encode_step(a)] for i,a in sorted(R.items())],
                         'upper_exact':encode_step(b)} for name,R,b in out]}
    seal=sha256(json.dumps(input_rows,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    input_rows.update(model_sha256=seal,matrix_shape=[len(out),dim],matrix_nonzeros=sum(len(R) for _,R,_ in out),
                      paired_clause_count=len(pair),allocated_clause_counts=conditional,
                      witness_records_by_track=list(map(len,points)))
    return input_rows,out,U,scale


def elastic(meta,rows,U,scale,T,proof,seconds):
    h=meta['support_columns']
    r=T/scale
    assert decode(proof['added_query_rhs_exact'])==r and decode(proof['normalizer_exact'])==scale
    R=[*rows,('original_query',dict.fromkeys(h,ONE),r)]
    assert proof['status']==0 and 0<proof['elapsed_seconds'] and proof['time_limit']==seconds
    assert proof['shape']==[len(R),len(U)+1]
    weights=list(map(decode,proof['signed_elastic_multipliers_exact']))
    assert len(weights)==len(R) and all(y<=0 for y in weights)
    const=ZERO
    adj=[ZERO]*len(U)
    for y,(_,row,b) in zip(weights,R,strict=True):
        if y:
            const+=y*b
            for j,a in row.items():
                adj[j]+=y*a
    lb=max(ZERO,const+sum(min(ZERO,-a*b) for a,b in zip(adj,U,strict=True))+min(ZERO,ONE+sum(weights)))
    x=list(map(decode,proof['elastic_primal_exact']))
    assert all(0<=v<=u for v,u in zip(x,[*U,ONE],strict=True))
    ub=max([ZERO,*[sum(a*x[i] for i,a in row.items())-b for _,row,b in R]])
    assert lb<=ub==x[-1] and proof['elastic_objective_interval_exact']==exact((lb,ub))
    assert proof['root_strictly_excludes_query']==(lb>0)
    return lb,ub


def controls(d):
    t=[ZERO,F(3,8),F(5,8),ONE]
    w=[ZERO,ONE,-ONE,ZERO]
    base=[ZERO,-F(15,64),F(15,64),ZERO]
    points={'all':base,'zero':[ZERO,-F(1,2),F(1,2),ZERO],
            'left':[ZERO,F(3,16),F(15,16),ZERO],'right':[ZERO,-F(15,16),-F(3,16),ZERO]}
    losses=[ONE,F(3,4),F(15,32)]
    assert 4*(t[2]-t[1])==losses[0] and F(2,5)*F(15,16)+F(3,8)==losses[1] and F(3,4)/F(8,5)==losses[2]
    lines=[{'t':t,'w':[s*a for a in w],'ids':[4*k+i for i in range(4)],'base':base,
            'floor':[s*a for a in losses],'zero':s} for k,s in enumerate((ONE,2*ONE))]
    A=[(0,2),(1,1),(2,0)]
    assert decode(d['known_discrete_minimum_support'])==min(losses[i]+2*losses[j] for i,j in A)==F(31,16)
    for j,T in enumerate((F(7,4),F(31,16))):
        q=d['cases'][str(j)]
        meta,rows,U,scale=assembling(lines,[(),()],A,[points,points],[],T,2,2)
        assert meta==q['model'] and q['target_exact']==encode_step(T)
        proof=q['elastic_proof']
        l,_=elastic(meta,rows,U,scale,T,proof,2.)
        assert (l>0)==(j==0)
        if j==1:
            x=list(map(decode,proof['equality_point_exact']))
            assert all(0<=a<=b for a,b in zip(x,U,strict=True))
            assert sum(x[i] for i in meta['support_columns'])==T/scale
            assert all(sum(a*x[i] for i,a in R.items())<=b for _,R,b in rows)


def candidate(run,n,slot,a,e,T,meta,rows,proofs,cache):
    installed=list(map(frozenset,a['kept_local']))
    lines=e['tracks'][n]
    matched=sum(len(K&S) for K,S in zip(installed,e['seeds'][n],strict=True))
    A=e['allocations'][n]
    assert tuple(map(len,installed))==tuple(a['allocated_chords'])==A[a['selected_selector']]
    assert sum(map(len,installed))==51 and matched<=47
    assert matched==a['retained_seed_centers'] and 51-matched==a['actual_exchange_distance']
    centers={line['ids'][i] for line,K in zip(lines,installed,strict=True) for i in K}
    z=meta['allocation_columns'][a['selected_selector']]
    x=[int(j in centers) for j in meta['center_order']]+[int(i==z) for i in meta['allocation_columns']]
    assert all(sum(x[i]*v for i,v in R.items())<=b for _,R,b in rows if all(i<len(x) for i in R))
    lo,hi=ZERO,ZERO
    selected=[]
    for t,(K,line,ref) in enumerate(zip(installed,lines,a['tracks'],strict=True)):
        assert all(0<i<len(line['ids'])-1 for i in K)
        original=sorted(line['ids'][i] for i in K)
        assert original==ref['centers'] and ref['track']==t
        filename=ref['file']
        p=run/filename
        seal=digest(p)
        assert seal==ref['sha256'] and filename==f'actual-support-{slot}-{t}.json' and ref['solver_status']==0
        d=read_json(p)
        assert (d['certificate'],d['track'],d['centers'],d['original_reference_indices'])==(n,t,original,line['ids'])
        assert d['support']['solver_status']==0 and 0<d['elapsed_seconds']
        (W,L,U),vector,raw,pos=support_read(line,original,d['support'])
        assert W==K and all(Q!=K for Q,_,_ in e['registry'][n][t])
        assert (raw,pos)==(d['signed_rows_replayed'],d['positions_replayed'])
        key=(n,t,K)
        assert key not in cache
        cache[key]={'point':vector,'rows':raw,'positions':pos,'file':filename,'sha256':seal}
        L=max(L,line['floor'][len(K)])
        assert ref['support_interval_exact']==exact((L,U))
        lo+=L
        hi+=U
        proofs[filename]=seal
        selected.append((key,cache[key]))
    c=e['certificates'][n]
    tol=[c['margin']/(c['extra']+v/c['norm']) for v in (hi,lo)]
    assert lo>T and a['classification_at_query']=='excluded' and a['valid_at_fixed_budget']
    assert a['support_interval_exact']==exact((lo,hi)) and a['radius_interval_exact_nm']==exact(tol)
    return sorted(centers),selected,tol,(lo,hi)


def review_trials(run,d,e,negative,T,proofs):
    static=e['vectors']
    adaptive=[dict(u) for u in static]
    additional=[]
    cache={}
    roots=[]
    recovered=[]
    stage_plan=[]
    schedule=[(n,'shared_first_slot',f'{n}-shared') for n in NAMES]
    schedule += [(n,m,f'{n}-{m}') for n in NAMES for m in MODES]
    for (n,mode,slot),r in zip(schedule,d['trials'],strict=True):
        lib=adaptive if mode==MODES[1] else static
        meta,rows,U,scale=assembling(e['tracks'][n],e['seeds'][n],e['allocations'][n],lib,negative[n],T[n])
        f=run/r['file']
        h=digest(f)
        assert f.name==f'trial-{slot}.json' and h==r['sha256']
        proofs[f.name]=h
        v=read_json(f)
        assert (v['certificate'],v['method'],v['slot'])==(n,mode,slot)==(r['certificate'],r['method'],r['slot'])
        m=run/v['master']['file']
        assert m.name==f'master-{slot}.json' and digest(m)==v['master']['sha256']
        proofs[m.name]=digest(m)
        assert read_json(m)=={**meta,'slot':slot,'certificate':n,'method':mode}
        M=v['MIP_diagnostic']
        assert M['status']==r['status']==0 and M['time_limit']==5 and 0<M['elapsed_seconds']<=d['wall_seconds']
        assert M['normalized_mip_dual_bound']==M['normalized_incumbent']>0 and M['mip_gap']==0
        assert v['MIP_reused_from_slot'] is None
        G=v['elastic_proof']
        if mode=='shared_first_slot':
            assert G is None and r['strictly_excludes_query'] is False
        else:
            l,u=elastic(meta,rows,U,scale,T[n],G,4.)
            assert l==0 and r['strictly_excludes_query'] is False
            roots.append({'certificate':n,'method':mode,'interval_exact':exact((l,u)),'row_count':len(rows)+1})
            stage_plan.append({'certificate':n,'method':mode,'model_sha256':meta['model_sha256'],
                'shape':meta['matrix_shape'],'paired_clause_count':meta['paired_clause_count'],
                'allocated_clause_counts':meta['allocated_clause_counts']})
        actual=v['actual_candidate']
        chosen,witnesses,tol,loss=candidate(run,n,slot,actual,e,T[n],meta,rows,proofs,cache)
        assert r['classification']=='excluded' and r['actual_tolerance_exact_nm']==exact(tol)
        if mode=='shared_first_slot':
            assert chosen not in negative[n]
            negative[n].append(chosen)
            for (_,t,_),a in witnesses:
                adaptive[t][a['file']]=a['point']
                additional.append({'track':t,'file':a['file'],'sha256':a['sha256']})
        reported=F(str(M['normalized_incumbent']))*scale
        ratio=float(loss[0]/reported)
        recovered.append({'certificate':n,'method':mode,'allocation':actual['allocated_chords'],
            'actual_exchange_distance':actual['actual_exchange_distance'],'actual_radius_exact_nm':exact(tol),
            'actual_support_interval_exact':exact(loss),'actual_loss_over_numeric_master_incumbent':ratio,
            'chosen_original_centers':[v['centers'] for v in actual['tracks']],
            'support_files':[v['file'] for v in actual['tracks']]})
    out=run/d['second_stage_plan']['file']
    assert digest(out)==d['second_stage_plan']['sha256'] and read_json(out)==stage_plan
    proofs[out.name]=digest(out)
    assert len(additional)==4 and d['new_separating_supports']==additional
    assert d['final_target_layout_exclusions']==negative and d['additional_strict_layout_exclusions']=={n:1 for n in NAMES}
    assert len(roots)==d['unique_root_LPs']==4 and len(cache)==d['distinct_new_actual_support_LPs']==12
    assert len(recovered)==d['unique_MIP_calls']==6 and not d['skips']
    return recovered,roots,sum(v['rows'] for v in cache.values()),sum(v['positions'] for v in cache.values()),stage_plan


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    s,j=[read_json(run/f) for f in ('status.json','job.json')]
    core=Path(__file__).resolve().parent
    assert (s['pid'],s['identity'],s['return_code'])==(15291,'10806496',0)
    p=Path(s['program'])
    assert p==core/'p95_reference_witness_separation.py' and j['program']==str(p) and j['args']==[str(run.parent/'round-115')]
    assert digest(p)==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_MIP_seconds'],d['per_LP_seconds'],d['per_elastic_LP_seconds'],d['reserve_seconds'])==(5,4,4,16)
    assert (d['selected_total_chords'],d['original_allocation_count'],d['minimum_exchange_distance'])==(51,50,4)
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    f=run/d['controls']['file']
    assert digest(f)==d['controls']['sha256']
    proofs={f.name:digest(f)}
    controls(read_json(f))
    e,negative=sources(run,d)
    q=decode(d['query_exact_nm'])
    T={n:c['norm']*(c['margin']/q-c['extra']) for n,c in e['certificates'].items()}
    assert all(v>0 for v in T.values()) and d['strict_loss_thresholds_exact']=={n:encode_step(v) for n,v in T.items()}
    checked,root,rows,positions,plan=review_trials(run,d,e,negative,T,proofs)
    inherited=list(map(decode,d['inherited_pooled_interval_exact_nm']))
    best={m:max(decode(a['actual_radius_exact_nm'][0]) for a in checked if a['method']==m) for m in MODES}
    assert all(decode(a['actual_radius_exact_nm'][-1])<inherited[0] for a in checked)
    assert d['second_stage_best_actual_exact_nm']=={m:encode_step(v) for m,v in best.items()}
    assert d['best_reachable_by_method_exact_nm']=={m:encode_step(inherited[0]) for m in MODES}
    assert d['adaptive_improves_second_stage']==(best[MODES[1]]>best[MODES[0]])==False
    decisions={n:{'strict_target_exclusion':False,'certified_target_attainment':False} for n in NAMES}
    assert d['certificate_decisions']==decisions and not d['certified_attained_original_query'] and not d['certified_strictly_excluded_original_query']
    assert d['pooled_interval_exact_nm']==exact(inherited) and d['pooled_interval_nm']==list(map(float,inherited))
    assert read_json(run/'run.log')=={'status':'completed','trial_count':6,'certificate_decisions':decisions,
                                     'pooled_interval_nm':d['pooled_interval_nm']}
    assert set(proofs)=={p.name for p in run.glob('master-*.json')}|{p.name for p in run.glob('trial-*.json')}|{p.name for p in run.glob('actual-support-*.json')}|{'controls.json','second-stage-plan.json'}
    f=run/'verified-actual-layouts.json'
    atomic_json(f,{'R116_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],
                   'selected_total_chords':51,'strictly_excluded_at_query':checked,'verified_elastic_roots':root})
    proofs[f.name]=digest(f)
    acquisition=verify_acquisition_units(run.parent)
    assert acquisition['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquisition['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'verification_status':'completed','result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_artifacts':len(proofs),
            'replayed_original_witness_count':307,'replayed_separating_supports':4,'checked_masters':6,
            'checked_elastic_roots':[{**q,'interval':[float(decode(v)) for v in q['interval_exact']]} for q in root],
            'replayed_actual_LPs':12,'replayed_actual_signed_rows':rows,'replayed_actual_original_positions':positions,
            'candidate_summary':[{'certificate':a['certificate'],'method':a['method'],'allocation':a['allocation'],
                 'interval_nm':list(map(float,map(decode,a['actual_radius_exact_nm']))),
                 'actual_loss_over_numeric_master_incumbent':a['actual_loss_over_numeric_master_incumbent']} for a in checked],
            'pooled_interval_nm':d['pooled_interval_nm'], 'decisions':decisions,
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        a.add_argument(k,type=Path)
    p=a.parse_args()
    result=verify(p.run.resolve(),p.raw)
    atomic_json(p.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('proof_files_sha256','checked_elastic_roots')}
        | {'elastic_intervals':[v['interval'] for v in result['checked_elastic_roots']]}))


if __name__=='__main__':
    main()
