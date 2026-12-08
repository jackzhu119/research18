"""Replay R109's archived single edits in original coordinates without solving again."""

import argparse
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
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA, provenance, signed_rows
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA


RESULT_SHA = '51770d5f63f003e93e42aff75404e26fe6ec388b2215fb9ef79c12c324354876'
MODES = ('within_track_exchange','all_exchanges')
ZERO,ONE = Fraction(0),Fraction(1)


def packed(x):
    return list(map(encode_step,x))


def dual_value(y,f,a):
    d=list(a)
    D=ZERO
    for function,b,alpha in y:
        D+=alpha*b
        for j,q in function.items():
            d[j]-=q*alpha
    return D+sum(abs(x)*cap for x,cap in zip(d,f,strict=True)),d,D


def inspect_library(line,messages,baseline):
    t,w=line['t'],line['w']
    caps=[4*x*(1-x) for x in t]
    raw=signed_rows(t)
    N=len(t)-2
    chord={i+1:tuple((r,b) for r,b,k in raw if k==i) for i in range(N)}
    retained=tuple(baseline['K'])
    input_proof=baseline['support']
    lam=list(map(decode,input_proof['dual_inequality_multipliers_exact']))
    chosen=[x for x in raw if x[2] is None or x[2]+1 in retained]
    terms=[(r,b,k,alpha) for (r,b,k),alpha in zip(chosen,lam,strict=True)]
    assert all(a>=0 for a in lam)
    direction=[-v for v in w]
    lib=[]
    for u in messages:
        assert u[0]==u[-1]==0 and all(abs(v)<=f for f,v in zip(caps,u,strict=True))
        assert all(sum(a*u[i] for i,a in r.items())<=b for r,b,k in raw if k is None)
        invalid={j for j,sides in chord.items() if any(sum(a*u[i] for i,a in r.items())>b for r,b in sides)}
        score=abs(sum(a*b for a,b in zip(u,w,strict=True)))
        lib.append((invalid,score))
    results={}
    for removed in (None,*retained):
        T=[(r,b,alpha) for r,b,k,alpha in terms if k is None or k+1!=removed]
        cap,resid,cost=dual_value(T,caps,direction)
        activated=set(retained)-{removed}
        for added in (None,*(j for j in chord if j not in retained)):
            upper,mu,sign=cap,ZERO,0
            if added is not None:
                candidates=[]
                for (A,b),s in zip(chord[added],(1,-1),strict=True):
                    cut=set([ZERO]+[resid[j]/g for j,g in A.items() if g*resid[j]>0])
                    same = cost + sum(abs(resid[j])*f for j,f in enumerate(caps) if j not in A)
                    for a in cut:
                        upper=same+a*b+sum(abs(resid[j]-a*x)*caps[j] for j,x in A.items())
                        candidates.append((upper,a,s))
                upper,mu,sign=min(candidates)
            selection=tuple(sorted(activated if added is None else activated|{added}))
            lower=max([line['floor'][len(selection)],*(v for X,v in lib if not set(selection).intersection(X))])
            upper=min(upper,line['zero'])
            assert ZERO<lower<=upper
            results[removed,added] = (selection,lower,upper,mu,sign)
    assert results[None,None][2]==decode(input_proof['max_loss_interval_exact'][1])
    return results,[sorted(v) for v,_ in lib]


def check_toys(saved):
    assert list(map(decode,saved['one_row_both_signs_exact']))==[Fraction(1,4)]*2
    assert decode(saved['one_row_multiplier_exact'])==1
    assert decode(saved['wide_transported_upper_exact'])==1
    assert list(map(decode,saved['queried_small_support_exact']))==[Fraction(3,4)]*2
    q={(r['removed'],r['added']):list(map(decode,r['support_interval_exact'])) for r in saved['toy_transported_bounds']}
    assert q=={(None,None):[Fraction(3,4)]*2,(1,None):[ONE]*2,
               (None,2):[Fraction(15,32),Fraction(3,4)],(1,2):[Fraction(3,4)]*2}
    all_pairs=list(product([(0,1),(1,1)],[(0,2),(1,2)]))
    assert saved['enumerated_total']==len(all_pairs)==4
    assert saved['enumerated_within_track']==sum(a[0]==b[0] for a,b in all_pairs)==2


def load_archive(run,d,archived,chain):
    p=run.parent/'round-108'
    verified=read_json(p/'verification.json')
    assert digest(p/'verification.json')==d['R108_verification_sha256'] and verified['result_sha256']==R108_SHA
    seeds={}
    values=[[],[]]
    seals={}
    for item in archived['candidate_solves']:
        f=p/item['file']
        h=digest(f)
        assert h==item['sha256']==verified['proof_files_sha256'][f.name]
        evidence=read_json(f)
        name=evidence['certificate']
        c=evidence['candidate']
        for t,(z,K,m) in enumerate(zip(chain[name],c['kept_local'],c['tracks'],strict=True)):
            ids=z['ids']
            chosen=[ids[k] for k in K]
            assert m['original_reference_indices']==ids and sorted(chosen)==sorted(m['chosen_original_centers'])
            verify_track(z['t'],ids,z['w'],set(chosen),z['base'],z['zero'],
                         {**m['support'],'reference_indices':ids,'chosen_chord_centers':sorted(chosen)})
            values[t].append(list(map(decode,m['support']['adverse_errors_exact'])))
        if evidence['method']=='pooled_allocation':
            K=c['kept_local']
            assert list(map(len,K))==c['allocated_chords']
            assert c['allocated_chords']=={'R89_transported':[20,31],'R90_reoptimized':[22,29]}[name]
            seeds[name]=[{'K':K[t],'support':a['support'],'original_centers':a['chosen_original_centers']} for t,a in enumerate(c['tracks'])]
        seals[f.name]=h
    assert seals==d['R108_support_sources_sha256'] and list(seeds)==list(chain)
    return seeds,values


def inspect_neighbors(run,meta,chain,seed,points):
    p=run/meta['file']
    assert meta['neighbors']==2601 and meta['sha256']==digest(p)
    document=read_json(p)
    reads=[]
    failures=[]
    kept=[s['K'] for s in seed]
    for t,z in enumerate(chain):
        info,labels=inspect_library(z,points[t],seed[t])
        reads.append(info)
        failures.append(labels)
    start=[a[None,None] for a in reads]
    reference=tuple(sum(x[i] for x in start) for i in (1,2))
    assert packed(reference)==document['start_support_exact']
    assert document['start_selected_original_centers']==[s['original_centers'] for s in seed]
    removed=[(t,k) for t,a in enumerate(kept) for k in a]
    added=[(t,k) for t,z in enumerate(chain) for k in range(1,len(z['t'])-1) if k not in kept[t]]
    derived=[]
    for j,(((a,r),(b,u)),item) in enumerate(zip(product(removed,added),document['neighbors'],strict=True),1):
        sides=[[a,chain[a]['ids'][r]],[b,chain[b]['ids'][u]]]
        H=[reads[k][(r if k==a else None,u if k==b else None)] for k in (0,1)]
        lo,hi=(sum(x[i] for x in H) for i in (1,2))
        assert [item['id'],item['removed'],item['added']]==[j,*sides]
        assert item['combined_support_exact']==packed((lo,hi))
        for (_,s,t,m,sg),q in zip(H,item['tracks'],strict=True):
            assert q=={'support_exact':packed((s,t)),'added_sign':sg,'added_multiplier_exact':encode_step(m)}
        derived.append({'id':j,'edits':sides,'tracks':[(T,x,y) for T,x,y,_,_ in H],'lo':lo,'hi':hi})
    assert len(derived)==2601
    return reference,derived,failures


def expected_slots(rows,seed,known,chain):
    available=[r for r in rows if r['lo']<known]
    opt=[sorted(available,key=lambda x:(x[q],x['edits'][0][1],x['edits'][1][1])) for q in ('hi','lo')]
    selected=[]
    ids=[]
    used=set()
    while len(selected)<16:
        eligible=[]
        for r in opt[len(ids)%2]:
            keys=[(j,K) for j,(K,_,_) in enumerate(r['tracks']) if K!=tuple(seed[j]['K']) and (j,K) not in used]
            if 0<len(keys)<=16-len(selected):
                eligible.append((r['id'],keys))
                break
        if not eligible:
            break
        k,keys=eligible[0]
        ids.append(k)
        selected.extend(keys)
        used.update(keys)
    summary=[{'track':k,'centers':[chain[k]['ids'][i] for i in K]} for k,K in selected]
    return selected,ids,summary


def replay_supports(run,d,frozen,track,proofs):
    solved={}
    modes={k:{} for k in frozen}
    n=0
    counts={'slots':0,'signed_rows_replayed':0,'original_primal_positions':0,'optimal':0,'reused':0}
    for j in range(16):
        for (name,mode),qs in frozen.items():
            if j>=len(qs):
                continue
            tag,K=qs[j]
            rec=d['queries'][n]
            n+=1
            assert [rec[k] for k in ('position','certificate','method','track')]==[j+1,name,mode,tag]
            z=track[name][tag]
            ids=z['ids']
            chosen=[ids[i] for i in K]
            key=(name,tag,K)
            if key not in solved:
                p=run/rec['file']
                assert p.name==f'support-{1+len(solved):02d}.json' and rec['new_LP'] and digest(p)==rec['sha256']
                u=read_json(p)
                assert [u[f] for f in ('certificate','track','centers','original_reference_indices')]==[name,tag,chosen,ids]
                S={**u['proof'],'reference_indices':ids,'chosen_chord_centers':sorted(chosen)}
                a,b,nrows,npos=verify_track(z['t'],ids,z['w'],set(chosen),z['base'],z['zero'],S)
                assert rec['solver_status']==S['solver_status']==0
                counts['signed_rows_replayed']+=nrows
                counts['original_primal_positions']+=npos
                counts['optimal']+=1
                proofs[p.name]=rec['sha256']
                solved[key]=(a,b,rec['file'],rec['sha256'])
            else:
                assert not rec['new_LP'] and tuple(rec[f] for f in ('file','sha256'))==solved[key][2:]
                assert rec['solver_status']==0
                counts['reused']+=1
            modes[name,mode][tag,K]=solved[key][:2]
            counts['slots']+=1
    assert n==len(d['queries'])==64 and len(solved)==d['distinct_support_solves']==59
    assert {row[2] for row in solved.values()}=={p.name for p in run.glob('support-*.json')}
    return modes,counts


def updated_designs(cert,pop,checked):
    def tolerance(v):
        return cert['margin']/(cert['extra']+v/cert['norm'])
    result=[]
    for r in pop:
        terms=[]
        for tag,(K,lo,hi) in enumerate(r['tracks']):
            a,b=checked.get((tag,K),(lo,hi))
            L,U=max(lo,a),min(hi,b)
            assert ZERO<L<=U
            terms.append((K,L,U,(tag,K) in checked))
        a,b=(tolerance(sum(s[k] for s in terms)) for k in (2,1))
        assert a<=b
        result.append((a,b,r['id'],r['edits'],terms))
    return result


def endpoints(name,mode,d,cert,ref,fixed,mid,checks,entries):
    a,b,j,edits,_=max(entries,key=lambda e:(e[0],-e[2]))
    cap=max(e[1] for e in entries)
    v=max(a,cert['margin']/(cert['extra']+ref[1]/cert['norm']))
    saved=d['analyses'][name][mode]
    assert saved=={'neighbor_count':len(entries),'solved_track_sets':len(checks),
                   'best_neighbor':{'id':j,'removed':edits[0],'added':edits[1],'interval_nm_exact':packed((a,b)),
                                    'interval_nm':[float(a),float(b)]},
                   'certified_local_upper_exact_nm':encode_step(cap),'attainable_with_seed_exact_nm':encode_step(v),
                   'attainable_with_seed_nm':float(v),
                   'query_unresolved_neighbors':sum(a<mid<=b for a,b,*_ in entries),
                   'strictly_excluded_at_query':sum(b<mid for _,b,*_ in entries),
                   'attaining_neighbors':sum(a>=mid for a,*_ in entries),
                   'neighbors_strictly_above_fixed_bound':sum(a>fixed for a,*_ in entries)}
    return v


def verify(run,archive,closing_path):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).resolve().parent
    root=run.parent
    p108,p107=[root/f'round-{j}' for j in (108,107)]
    r108,r107=audited_parent(p108,R108_SHA),audited_parent(p107,R107_SHA)
    state,job=[read_json(run/p) for p in ('status.json','job.json')]
    assert [state[k] for k in ('pid','identity','return_code')]==[11912,'8275809',0]
    assert job['program']==state['program']==str(core/'p95_reference_single_exchange.py') and job['args']==[str(p108)]
    assert d['raw_data_sha256']==digest(archive)==RAW_SHA and d['program_sha256']==digest(Path(job['program']))
    assert d['protocol_sha256']==digest(run/'protocol.md')==digest(core/'protocol.md') and d['theory_sha256']==digest(core/'theory.md')
    assert d['R108_result_sha256']==R108_SHA
    for field in ('original_readouts','first_fold_outer_nm','target_P95_exact_nm','midpoint_radius_exact_nm'):
        assert d[field]==r108[field]
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_certificate_method_slots'],d['per_support_LP_seconds'],d['selected_total_chords'],d['reserved_seconds'])==(16,4,51,12)
    checkpoint=run/'checkpoint.json'
    kept=('analysis_status','wall_seconds','checkpoint_sha256')
    assert digest(checkpoint)==d['checkpoint_sha256'] and read_json(checkpoint)=={**{k:v for k,v in d.items() if k not in kept},'stage':'completed'}
    check_toys(d['controls'])
    mid=decode(d['midpoint_radius_exact_nm'])
    fixed=decode(r108['endpoints']['fixed_interval_exact_nm'][1])
    old_lo,old_hi=map(decode,r108['endpoints']['pooled_interval_exact_nm'])
    cert,chain=provenance(root,r108,r107)
    assert d['original_reference_indices']==r108['original_reference_indices']
    assert d['source_proof_sha256_93_95_96_97']==r108['source_proof_sha256_93_95_96_97']
    seed,points=load_archive(run,d,r108,chain)
    geometry,starting,masks,proofs={},{},{},{}
    audit_plan=[]
    slot_map={}
    for name,z in chain.items():
        meta=d['analytic_proofs'][name]
        base,all_rows,issues=inspect_neighbors(run,meta,z,seed[name],points)
        proofs[meta['file']]=meta['sha256']
        masks[name]=issues
        geometry[name]=all_rows
        starting[name]=base
        own=[r for r in all_rows if r['edits'][0][0]==r['edits'][1][0]]
        assert len(own)=={'R89_transported':1218,'R90_reoptimized':1262}[name]
        for method,neighborhood in zip(MODES,(own,all_rows),strict=True):
            slots,jobs,view=expected_slots(neighborhood,seed[name],base[0],z)
            assert len(slots)==16
            audit_plan.append({'certificate':name,'method':method,'proposing_exchange_ids':jobs,'slots':view})
            slot_map[name,method]=slots
    p=run/d['query_plan']['file']
    assert p.name=='query-plan.json' and digest(p)==d['query_plan']['sha256'] and d['query_plan']['planned_slots']==64
    assert read_json(p)=={'slot_cap':16,'cohorts':audit_plan,'positive_query_exact_nm':d['midpoint_radius_exact_nm'],
                         'R108_analytic_neighbors':d['analytic_proofs']}
    proofs[p.name]=digest(p)
    S,counts=replay_supports(run,d,slot_map,chain,proofs)
    results={m:[] for m in MODES}
    closing={}
    for name,rows in geometry.items():
        united={**S[name,MODES[0]],**S[name,MODES[1]]}
        full=updated_designs(cert[name],rows,united)
        cap=max(y for _,y,*_ in full)
        candidates=[]
        excluded_upper=[]
        attained=0
        for a,b,j,e,z in full:
            if a<mid<=b:
                candidates.append({'id':j,'edits':e,'radius_interval_exact_nm':packed((a,b)),
                                   'support_by_track':[{'centers':[chain[name][t]['ids'][i] for i in K],
                                                        'support_interval_exact':packed((lo,hi)),
                                                        'already_replayed':called or K==tuple(seed[name][t]['K'])}
                                                       for t,(K,lo,hi,called) in enumerate(z)]})
            elif b<mid:
                excluded_upper.append(b)
            else:
                assert a>=mid
                attained+=1
        closing[name]={'all_neighbor_count':len(full),'upper_exact_nm':encode_step(cap),
                       'excluded_upper_exact_nm':encode_step(max(excluded_upper)),
                       'united_attaining':attained,'united_best_lower_exact_nm':encode_step(max(a for a,*_ in full)),
                       'within_query_unresolved':len(candidates),'unresolved':candidates}
        own=[r for r in rows if r['edits'][0][0]==r['edits'][1][0]]
        for m,neighborhood in zip(MODES,(own,rows),strict=True):
            fit=updated_designs(cert[name],neighborhood,S[name,m])
            results[m].append(endpoints(name,m,d,cert[name],starting[name],fixed,mid,S[name,m],fit))
    by_mode={n:max(L) for n,L in results.items()}
    new=max([old_lo,*by_mode.values()])
    assert old_lo<new<fixed<mid<old_hi
    assert d['by_method_attainable_exact_nm']=={m:encode_step(v) for m,v in by_mode.items()}
    assert d['pooled_interval_exact_nm']==packed((new,old_hi)) and d['pooled_interval_nm']==list(map(float,(new,old_hi)))
    assert d['strict_global_lower_improvement'] and not any(d[k] for k in ('strict_fixed_allocation_separation','query_attainable',
                                                                            'strict_original_query_counterexample','all_neighbors_excluded_from_query'))
    assert read_json(run/'run.log')=={'analysis_status':'completed','comparative_slots':64,
                                    'pooled_interval_nm':d['pooled_interval_nm'],'query_attainable':False}
    units=verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    atomic_json(closing_path,{'parent_results_sha256':RESULT_SHA,'query_exact_nm':d['midpoint_radius_exact_nm'],
                              'united_primal_and_dual_closure':closing})
    proofs[closing_path.name]=digest(closing_path)
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_files_replayed':len(proofs),
            'original_neighbor_rows_replayed':5202,'charged_slots_replayed':counts,
            'original_primal_violation_counts':{n:[[len(y) for y in track] for track in a] for n,a in masks.items()},
            'comparison':d['analyses'],'pooled_interval_nm':d['pooled_interval_nm'],
            'lower_gain_nm':float(new-old_lo),'gap_to_fixed_nm':float(fixed-new),'gap_to_query_nm':float(mid-new),
            'united_pending':{n:p['within_query_unresolved'] for n,p in closing.items()},**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    o=p.parse_args()
    result=verify(o.run.resolve(),o.archive,o.output.with_name('combined-query-replay.json'))
    atomic_json(o.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
