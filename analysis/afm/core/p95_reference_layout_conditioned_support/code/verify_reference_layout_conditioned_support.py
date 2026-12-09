"""Reconstruct R118's block models and certifiable conclusions from archived rows."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_disjoint_track_support import RESULT_SHA as R117_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_pooled_design_witness import signed_rows
from verify_reference_two_exchange_superdesign import support_read
from verify_reference_witness_separation import (RESULT_SHA as R116_SHA, assembling,
                                                 candidate, elastic, sources)


RESULT_SHA='83473f574892f00ed107020c84807d99afe255f16601b8040a7b5ddacc0d15e1'
METHODS=('block_count_minima','original_block_masks')
ZERO,ONE=F(0),F(1)


def exact(values):
    return list(map(encode_step,values))


def source_evidence(run,d):
    r117=run.parent/'round-117'
    r116=run.parent/'round-116'
    previous=audited_parent(r117,R117_SHA)
    r=audited_parent(r116,R116_SHA)
    assert digest(r117/'verification.json')==d['R117_verification_sha256']
    assert d['R117_result_sha256']==R117_SHA
    assert d['inherited_pooled_interval_exact_nm']==previous['comparisons']['disjoint_sum']['pooled_interval_exact_nm']
    for k in ('query_exact_nm','target_P95_exact_nm','original_readouts','original_reference_indices',
              'registered_R39_acquisitions','prior_R55_replay_ids'):
        assert d[k]==previous[k]==r[k]
    e,neg=sources(r116,r)
    hist=r116/'verified-actual-layouts.json'
    proof=read_json(r116/'verification.json')['proof_files_sha256']
    assert digest(hist)==proof[hist.name]==d['R116_layout_register_sha256']
    past=read_json(hist)
    assert past['R116_result_sha256']==R116_SHA and past['query_exact_nm']==d['query_exact_nm']
    history=[]
    for case in past['strictly_excluded_at_query']:
        n=case['certificate']
        C=case['chosen_original_centers']
        assert sum(map(len,C))==51
        neg[n].append(sorted(C[0]+C[1]))
        items=[]
        for t,name in enumerate(case['support_files']):
            p=r116/name
            assert digest(p)==proof[name]
            f=read_json(p)
            line=e['tracks'][n][t]
            assert (f['certificate'],f['track'],f['centers'],f['original_reference_indices'])==(n,t,C[t],line['ids'])
            bounds,u,k,m=support_read(line,C[t],f['support'])
            assert f['support']['solver_status']==0 and (k,m)==(f['signed_rows_replayed'],f['positions_replayed'])
            e['registry'][n][t].append(bounds)
            key=f'round-116/{name}'
            e['vectors'][t][key]=u
            e['witness_files_sha256'][key]=proof[name]
            items.append(bounds)
        c=e['certificates'][n]
        thresh=c['norm']*(c['margin']/decode(d['query_exact_nm'])-c['extra'])
        assert sum(max(a,e['tracks'][n][t]['floor'][len(K)]) for t,(K,a,_) in enumerate(items))>thresh
        history.append((n,case,items))
    assert len(history)==6 and list(map(len,neg.values()))==[5,5] and neg==d['known_rejected_designs']
    assert list(map(len,e['vectors']))==d['original_error_witnesses_by_track']==[264,55]
    assert e['witness_files_sha256']==d['original_witness_artifact_sha256'] and len(e['witness_files_sha256'])==315
    assert all(e[k]==d[k] for k in ('R114_closure_sha256','R107_verification_sha256'))
    tiled=r117/'verified-block-support-manifest.json'
    seals=read_json(r117/'verification.json')['proof_files_sha256']
    assert digest(tiled)==seals[tiled.name]==d['R117_layout_manifest_sha256']
    pack=read_json(tiled)
    assert pack['R117_result_sha256']==R117_SHA and pack['query_exact_nm']==d['query_exact_nm']
    cover={n:[[],[]] for n in NAMES}
    seen={}
    local_count=0
    for item in pack['tilings']:
        p=r117/item['file']
        h=digest(p)
        assert h==item['sha256']==seals[p.name]
        seen[p.name]=h
        t,n,f=item['track'],item['certificate'],item['first_block_size']
        b=read_json(p)
        assert (t,n,f)==(b['track'],b['certificate'],b['first_block_size'])
        model=e['tracks'][n][t]
        assert b['original_indices']==model['ids'] and b['normalized_positions_exact']==exact(model['t'])
        u=[x*F(16383,16384) for x in model['base']]
        assert b['calibrated_anchor_exact']==exact(u) and b['direction_weights_exact']==exact(model['w'])
        anchor=-sum(a*x for a,x in zip(model['w'],u,strict=True))
        assert b['anchor_support_exact']==encode_step(anchor)
        blocks=[]
        for g in b['groups']:
            C=tuple(g['local_centers'])
            J=[model['ids'][i] for i in C]
            assert g['original_centers']==J and 1<=len(J)<=5
            expected=[S for k in range(len(C)+1) for S in combinations(C,k)]
            scores={}
            for S,x in zip(expected,g['subsets'],strict=True):
                assert x['selected_local_centers']==list(S)
                gain=-sum(model['w'][j]*decode(v) for j,v in zip(g['mutable_locations'],x['feasible_delta_exact'],strict=True))
                assert gain==decode(x['gain_exact'])>=0
                scores[S]=gain
                local_count+=1
            minimum=[min(scores[S] for S in combinations(C,k)) for k in range(len(C)+1)]
            assert exact(minimum)==g['minimum_gain_by_count_exact']
            blocks.append((C,J,scores,minimum))
        assert [i for C,_,_,_ in blocks for i in C]==list(range(1,len(model['ids'])-1))
        cover[n][t].append((f,anchor,blocks))
    assert seen==d['original_local_proofs_sha256'] and len(seen)==8 and local_count==2508
    assert all([x[0] for x in buckets]==[5,2] for per_name in cover.values() for buckets in per_name)
    return e,neg,cover,history


def extend(meta,old,U,scale,cover,method):
    centers={x:i for i,x in enumerate(meta['center_order'])}
    rows=list(old)
    pattern=[]
    j=len(U)
    for t,partitions in enumerate(cover):
        for first,anchor,blocks in partitions:
            prefix=f'placement/{t}/{first}'
            support={meta['support_columns'][t]:-ONE}
            for ordinal,(indices,locations,score,floor) in enumerate(blocks):
                domain=list(score)
                keys=list(range(j,j+len(domain)))
                j+=len(domain)
                w=dict.fromkeys(keys,ONE)
                rows.extend([(f'{prefix}/one_pattern/{ordinal}',w,ONE),
                             (f'{prefix}/one_pattern/{ordinal}',dict.fromkeys(keys,-ONE),-ONE)])
                for site,original in zip(indices,locations,strict=True):
                    tag=f'{prefix}/original_center/{original}'
                    hit=[k for k,S in zip(keys,domain,strict=True) if site in S]
                    rows.extend([(tag,{centers[original]:-ONE,**dict.fromkeys(hit,ONE)},ZERO),
                                 (tag,{centers[original]:ONE,**dict.fromkeys(hit,-ONE)},ZERO)])
                for k,C in zip(keys,domain,strict=True):
                    gain=floor[len(C)] if method==METHODS[0] else score[C]
                    if gain:
                        support[k]=gain/scale
                pattern.append({'track':t,'first_block_size':first,'group':ordinal,'original_centers':list(locations),
                                'patterns':[list(C) for C in domain],'columns':keys})
            rows.append((f'{prefix}/support_floor',support,-anchor/scale))
    a=j-len(U)
    caps=U+[ONE]*a
    pack={'common_model_sha256':meta['model_sha256'],'common_row_count':len(old),'original_columns':len(U),
          'center_order':meta['center_order'],'allocations':meta['allocations'],'allocation_columns':meta['allocation_columns'],
          'support_columns':meta['support_columns'],'normalizer_exact':encode_step(scale),
          'objective_exact':meta['objective_exact']+exact([ZERO]*a),'variable_caps_exact':exact(caps),
          'integrality':meta['integrality']+[0]*a,'pattern_index':pattern,
          'rows':[{'row':k,'coefficients_exact':[[i,encode_step(v)] for i,v in sorted(B.items())],
                   'upper_exact':encode_step(s)} for k,B,s in rows]}
    h=sha256(json.dumps(pack,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    pack.update(model_sha256=h,matrix_shape=[len(rows),j],matrix_nonzeros=sum(len(B) for _,B,_ in rows),
                pattern_columns=a,pattern_count=len(pattern))
    return pack,rows,caps


def controls(d):
    t=[F(j,10) for j in range(11)]
    span=(1,2,3)
    values={}
    for k in range(4):
        for C in combinations(span,k):
            cap=[4*t[2]*(1-t[2])]
            cap.extend(b/A[2] for A,b,j in signed_rows(t) if A.get(2,ZERO)>0 and (j is None or j+1 in C))
            values[C]=min(cap)
    floor=[min(v for C,v in values.items() if len(C)==i) for i in range(4)]
    assert d['side_singleton_exact']==encode_step(values[(1,)])==encode_step(F(2,25))
    assert d['center_singleton_exact']==d['count_one_minimum_exact']==encode_step(floor[1])==encode_step(F(1,25))
    assert values[(2,)]==floor[1]
    mock={'model_sha256':'analytic_control','center_order':[1,2,3],'allocations':[],'allocation_columns':[], 'support_columns':[3,4],
          'objective_exact':exact([ZERO,ZERO,ZERO,ONE,ONE]),'integrality':[1,1,1,0,0]}
    cover=[[(3,ZERO,[(span,span,values,floor)])],[]]
    for m in METHODS:
        scaled,rows,caps=extend(mock,[],[ONE]*5,ONE,cover,m)
        assert scaled['model_sha256']==d['control_model_sha256'][m]
        for k,(C,h) in enumerate(values.items()):
            w=h if m==METHODS[1] else floor[len(C)]
            v=[F(j in C) for j in span]+[w,ZERO]+[F(a==k) for a in range(8)]
            assert all(0<=x<=y for x,y in zip(v,caps,strict=True))
            assert all(sum(v[j]*a for j,a in B.items())<=b for _,B,b in rows)
    assert len(values)==d['full_patterns_checked_per_method']==8


def layout_check(lines,cover,K,U):
    witnesses={m:[] for m in METHODS}
    for t,(line,kept) in enumerate(zip(lines,K,strict=True)):
        vals={m:[line['floor'][len(kept)]] for m in METHODS}
        for _,anchor,tiles in cover[t]:
            trace=[(C,values,f) for C,_,values,f in tiles]
            b=[tuple(i for i in C if i in kept) for C,_,_ in trace]
            vals[METHODS[0]].append(anchor+sum(f[len(k)] for k,(_,_,f) in zip(b,trace,strict=True)))
            vals[METHODS[1]].append(anchor+sum(v[k] for k,(_,v,_) in zip(b,trace,strict=True)))
        x,y=[max(vals[m]) for m in METHODS]
        assert ZERO<x<=y<=U[t]
        for m,w in zip(METHODS,(x,y),strict=True):
            witnesses[m].append(encode_step(w))
    return witnesses


def run_trials(run,d,e,negative,tables,T,files):
    records=[]
    certificates=[]
    cache={}
    measured=[]
    plan=[]
    trials=iter(d['trials'])
    for n in NAMES:
        line=e['tracks'][n]
        base,raw,caps,scale=assembling(line,e['seeds'][n],e['allocations'][n],e['vectors'],negative[n],T[n])
        variants=[]
        for m in METHODS:
            meta,rows,U=extend(base,raw,caps,scale,tables[n],m)
            model=run/f'{n}-{m}-model.json'
            assert read_json(model)=={'certificate':n,'method':m,**meta}
            seal=digest(model)
            files[model.name]=seal
            assert meta['matrix_shape']==([5235,1377] if n==NAMES[0] else [5113,1374])
            assert meta['pattern_columns']==1254
            variants.append((meta,rows))
            desc={'certificate':n,'method':m,'file':model.name,'sha256':seal,'model_sha256':meta['model_sha256'],
                  'matrix_shape':meta['matrix_shape'],'pattern_columns':meta['pattern_columns']}
            plan.append(desc)
            x=next(trials)
            p=run/x['file']
            assert digest(p)==x['sha256'] and p.name==f'{n}-{m}-trial.json'
            files[p.name]=x['sha256']
            trial=read_json(p)
            assert trial['model']==desc and (x['certificate'],x['method'])==(n,m)
            diagnostic=trial['MIP_diagnostic']
            assert x['MIP_status']==diagnostic['status']==0 and diagnostic['time_limit']==12 and diagnostic['mip_gap']==0
            assert 0<diagnostic['elapsed_seconds']<=d['wall_seconds'] and diagnostic['normalized_incumbent']==diagnostic['normalized_mip_dual_bound']>0
            l,u=elastic(meta,rows,U,scale,T[n],trial['elastic_proof'],4.)
            assert l==0 and not x['root_strictly_excludes']
            certificates.append({'certificate':n,'method':m,'interval_exact':exact((l,u))})
            a=trial['actual_candidate']
            C,reg,radius,loss=candidate(run,n,f'{n}-{m}',a,e,T[n],meta,rows,files,cache)
            checks=layout_check(line,tables[n],list(map(frozenset,a['kept_local'])),
                                [decode(p['support_interval_exact'][-1]) for p in a['tracks']])
            assert a['location_replay_lower_by_track_exact']==checks
            assert x['candidate_radius_interval_exact_nm']==exact(radius) and x['candidate_classification']=='excluded'
            records.append((m,radius))
            measured.append({'certificate':n,'method':m,'allocation':a['allocated_chords'],
                'actual_exchange_distance':a['actual_exchange_distance'],'actual_radius_exact_nm':exact(radius),
                'actual_support_interval_exact':exact(loss),'chosen_original_centers':[p['centers'] for p in a['tracks']],
                'support_files':[p['file'] for p in a['tracks']],'replayed_location_floors':checks})
        a,b=variants
        assert all(a[0][k]==b[0][k] for k in ('pattern_index','integrality','objective_exact','variable_caps_exact','common_model_sha256'))
        changes=0
        for (p,A,u),(q,B,v) in zip(a[1],b[1],strict=True):
            assert p==q and u==v
            if A!=B:
                assert p.startswith('placement/') and p.endswith('/support_floor')
                assert all(a<=B.get(j,0) for j,a in A.items())
                changes+=1
        assert changes==4
    assert next(trials,None) is None and d['unique_elastic_LPs']==d['unique_MIP_calls']==len(records)==4
    assert len(cache)==d['distinct_actual_support_LPs']==8
    p=run/d['query_plan']['file']
    assert digest(p)==d['query_plan']['sha256'] and read_json(p)==d['models']==plan
    files[p.name]=digest(p)
    return records,certificates,measured,cache


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    s,j=[read_json(run/f) for f in ('status.json','job.json')]
    core=Path(__file__).resolve().parent
    assert (s['pid'],s['identity'],s['return_code'])==(15899,'11516450',0)
    p=Path(s['program'])
    assert p==core/'p95_reference_layout_conditioned_support.py' and j['program']==str(p)
    assert j['args']==[str(run.parent/'round-117')]
    assert digest(p)==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_MIP_seconds'],d['per_LP_seconds'],d['per_elastic_LP_seconds'],d['reserve_seconds'])==(12,4,4,16)
    assert (d['selected_total_chords'],d['original_allocation_count'],d['minimum_exchange_distance'])==(51,50,4)
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    controls(d['controls'])
    e,negative,cover,history=source_evidence(run,d)
    hdiff=[]
    for (n,case,J),p in zip(history,d['historical_layout_replay'],strict=True):
        U=[x[-1] for x in J]
        lower=layout_check(e['tracks'][n],cover[n],[x[0] for x in J],U)
        assert p=={'certificate':n,'R116_method':case['method'],'chosen_original_centers':case['chosen_original_centers'],
                   'true_upper_by_track_exact':exact(U),'lower_by_method_exact':lower}
        hdiff.append(sum(decode(y)-decode(x) for x,y in zip(*(lower[m] for m in METHODS),strict=True)))
    assert sum(a>0 for a in hdiff)==d['strict_historical_layout_loss_increases']==4
    q=decode(d['query_exact_nm'])
    T={n:c['norm']*(c['margin']/q-c['extra']) for n,c in e['certificates'].items()}
    assert all(x>0 for x in T.values()) and d['strict_loss_thresholds_exact']=={n:encode_step(v) for n,v in T.items()}
    files={}
    values,roots,layouts,cache=run_trials(run,d,e,negative,cover,T,files)
    best={m:max(r[0] for w,r in values if w==m) for m in METHODS}
    assert d['best_new_actual_endpoint_by_method_exact_nm']=={m:encode_step(v) for m,v in best.items()}
    assert d['new_actual_comparison_gain']==(best[METHODS[1]]>best[METHODS[0]])==True
    assert d['pooled_interval_exact_nm']==d['inherited_pooled_interval_exact_nm']
    L,U=map(decode,d['pooled_interval_exact_nm'])
    assert max(best.values())<L<q<U
    assert d['pooled_interval_nm']==list(map(float,(L,U)))
    decisions={n:{'strict_exclusion':False,'attainment':False} for n in NAMES}
    assert d['decisions']==decisions and not d['certified_pooled_target_attainment'] and not d['certified_pooled_strict_target_exclusion']
    assert read_json(run/'run.log')=={'status':'completed','decision':decisions,'trial_count':4,'pooled_interval_nm':d['pooled_interval_nm']}
    assert set(files)=={p.name for p in run.glob('*-model.json')}|{p.name for p in run.glob('*-trial.json')}|{p.name for p in run.glob('actual-support-*.json')}|{'query-plan.json'}
    practical=run/'verified-actual-layouts.json'
    atomic_json(practical,{'R118_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],'selected_total_chords':51,
                           'strictly_excluded_at_query':layouts,'verified_elastic_roots':roots})
    files[practical.name]=digest(practical)
    acquisition=verify_acquisition_units(run.parent)
    assert acquisition['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquisition['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'verification_status':'completed','result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':files,'proof_artifacts':len(files),
            'replayed_archived_error_witnesses':319,'replayed_local_subsets':2508,
            'replayed_models':4,'replayed_actual_support_LPs':8,'replayed_elastic_LPs':4,
            'replayed_actual_signed_rows':sum(x['rows'] for x in cache.values()),
            'replayed_actual_original_positions':sum(x['positions'] for x in cache.values()),
            'strict_historical_layout_loss_increases':sum(a>0 for a in hdiff),
            'maximum_historical_layout_support_gain':float(max(hdiff)),
            'candidate_intervals_nm':[{'certificate':q['certificate'],'method':q['method'],'allocation':q['allocation'],
                'actual_radius_nm':list(map(float,map(decode,q['actual_radius_exact_nm'])))} for q in layouts],
            'elastic_intervals':[list(map(float,map(decode,q['interval_exact']))) for q in roots],
            'best_new_actual_by_method_nm':{m:float(w) for m,w in best.items()},'pooled_interval_nm':d['pooled_interval_nm'],
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    v=verify(a.run.resolve(),a.raw)
    atomic_json(a.output,v)
    print(json.dumps({k:x for k,x in v.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
