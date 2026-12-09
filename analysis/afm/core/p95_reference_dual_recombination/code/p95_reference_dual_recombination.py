"""Pair and trim verified AFM track certificates under the original 51-chord budget."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import signal
import sys
import time
from typing import NamedTuple

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, lp_rows, support
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_layout_conditioned_support import RESULT_SHA as R118_SHA
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_two_exchange_superdesign import support_read


METHODS=('zero_multiplier_only','remove_positive_pairs')
BUDGET,MAX_PAID_DELETIONS=51,3
TOTAL_SECONDS,RESERVE=120.,20.
ZERO,ONE=Fraction(0),Fraction(1)


class Option(NamedTuple):
    source: str
    depth: int
    selected: tuple
    original: tuple
    gamma: Fraction
    upper: Fraction


def exact(values):
    return list(map(encode_step,values))


def source_entries(path,d):
    serial=int(path.parent.name.rsplit('-',1)[1])
    if serial==108:
        return [(d['certificate'],t,q['chosen_original_centers'],q['original_reference_indices'],q['support'])
                for t,q in enumerate(d['candidate']['tracks'])]
    if serial==109:
        return [(d['certificate'],d['track'],d['centers'],d['original_reference_indices'],d['proof'])]
    if serial==110:
        return [(NAMES[1],d['key'][0],d['retained_centers'],d['original_reference_indices'],d['support'])]
    if serial==111:
        return [(d['certificate'],d['track'],d['retained_original_centers'],d['original_reference_indices'],d['support'])]
    if serial==112:
        return [(d['certificate'],d['track'],d['chosen_original_centers'],d['original_readout_indices'],d['support'])]
    idx='reference_indices' if serial==113 else 'original_reference_indices'
    return [(d['certificate'],d['track'],d['centers'],d[idx],d['support'])]


def read_archive(parent,d):
    root=parent.parent
    p107,p108=[root/f'round-{n}' for n in (107,108)]
    r107,r108=[audited_parent(p,h) for p,h in ((p107,R107_SHA),(p108,R108_SHA))]
    cert,lines=provenance(root,r108,r107)
    assert d['query_exact_nm']==r107['midpoint_radius_exact_nm']==r108['midpoint_radius_exact_nm']
    assert all(d[k]==r107[k]==r108[k] for k in ('target_P95_exact_nm','original_reference_indices'))
    assert all(lines[NAMES[0]][t][k]==lines[NAMES[1]][t][k] for t in (0,1) for k in ('ids','t'))
    verified=read_json(parent/'verification.json')
    register=parent/'verified-actual-layouts.json'
    seal=digest(register)
    assert seal==verified['proof_files_sha256'][register.name]==read_json(parent/'archive_receipt.json')['actual_layouts_sha256']
    q=read_json(register)
    assert q['R118_result_sha256']==R118_SHA and q['query_exact_nm']==d['query_exact_nm']
    hashes=dict(d['original_witness_artifact_sha256'])
    assert len(hashes)==315
    for r in q['strictly_excluded_at_query']:
        for f in r['support_files']:
            hashes[f'{parent.name}/{f}']=verified['proof_files_sha256'][f]
    assert len(hashes)==323
    bank=[[],[]]
    cache={n:[{},{}] for n in NAMES}
    counts=Counter()
    rows,positions=0,0
    for name,h in sorted(hashes.items()):
        p=root/name
        assert digest(p)==h
        for n,t,K,coordinates,proof in source_entries(p,read_json(p)):
            model=lines[n][t]
            assert coordinates==model['ids']
            (chosen,lo,hi),_,a,b=support_read(model,K,proof)
            source=f'{name}#{t}'
            cache[n][t].setdefault(chosen,[]).append((source,lo,hi))
            bank[t].append((source,n,chosen,proof))
            counts[p.parent.name]+=1
            rows+=a
            positions+=b
    assert sum(map(len,bank))==327
    return cert,lines,bank,cache,hashes,seal,dict(counts),(rows,positions)


def aggregate_rows(line,chosen,multipliers):
    rows=lp_rows(line['t'],chosen)
    assert len(rows)==len(multipliers)
    D=[ZERO]*len(line['t'])
    total=ZERO
    site={}
    for weight,(kind,j,_,R,b) in zip(multipliers,rows,strict=True):
        assert weight>=0
        if not weight:
            continue
        cost=weight*b
        total+=cost
        for i,a in R:
            D[i]+=weight*a
        if kind=='chord':
            penalty,v=site.get(j,(ZERO,{}))
            for i,a in R:
                v[i]=v.get(i,ZERO)+weight*a
            site[j]=(penalty+cost,v)
    return total,D,site


def ray_minimum(cost,column,goal,caps):
    slope=cost
    changes={}
    for v,d,f in zip(goal,column,caps,strict=True):
        if not f or not d:
            continue
        if v:
            slope+=-f*d if v>0 else f*d
            if v*d>0:
                u=v/d
                changes[u]=changes.get(u,ZERO)+2*f*abs(d)
        else:
            slope+=f*abs(d)
    gamma=ZERO
    if slope<0:
        for gamma,change in sorted(changes.items()):
            slope+=change
            if slope>=0:
                break
    assert gamma>=0 and slope>=0
    residual=[v-gamma*d for v,d in zip(goal,column,strict=True)]
    upper=gamma*cost+sum(f*abs(e) for f,e in zip(caps,residual,strict=True))
    return gamma,upper,residual


def strip_path(source,target,chosen,aggregate):
    cost,D,active0=aggregate
    active=dict(active0)
    D=list(D)
    caps=[4*t*(1-t) for t in target['t']]
    v=[-w for w in target['w']]
    path=[]
    drop=None
    marginal=None
    for depth in range(MAX_PAID_DELETIONS+1):
        gamma,U,R=ray_minimum(cost,D,v,caps)
        centers=tuple(sorted(active)) if gamma else ()
        option=Option(source,depth,centers,tuple(sorted(chosen)),gamma,U)
        path.append((option,drop,marginal))
        if depth==MAX_PAID_DELETIONS or not active:
            break
        def penalty(j):
            c,d=active[j]
            return -gamma*c+sum(caps[i]*(abs(R[i]+gamma*w)-abs(R[i])) for i,w in d.items())
        marginal,_,drop=min((penalty(j),target['ids'][j],j) for j in active)
        c,s=active.pop(drop)
        for i,z in s.items():
            D[i]-=z
        cost-=c
        assert cost>=0
    return path


def choose_frontier(variants,line):
    winners={}
    for option in variants:
        k=len(option.selected)
        value=(option.upper,tuple(line['ids'][j] for j in option.selected),option.source,option.depth)
        if k not in winners or value<winners[k][0]:
            winners[k]=value,option
    return {k:r[1] for k,r in sorted(winners.items())}


def best_pair(choices,budget):
    feasible=((a,b) for a,b in product(*(x.values() for x in choices))
              if len(a.selected)+len(b.selected)<=budget)
    return min(feasible,key=lambda q:(sum(y.upper for y in q),-sum(len(y.selected) for y in q),
                                     tuple((y.selected,y.source,y.depth) for y in q)))


def packaged(option,line):
    return {'source':option.source,'positive_deletions':option.depth,'required_original_centers':[line['ids'][j] for j in option.selected],
            'source_original_centers':[line['ids'][j] for j in option.original],
            'ray_scale_exact':encode_step(option.gamma),'support_upper_exact':encode_step(option.upper)}


def controls():
    v=[ZERO,ONE,-ONE,ZERO]
    t=[ZERO,Fraction(3,8),Fraction(5,8),ONE]
    line={'t':t,'w':v,'ids':[0,1,2,3]}
    K=(1,2)
    weights=[Fraction(5,8) if (kind,j,sign) in (('chord',1,1),('chord',2,-1)) else ZERO
             for kind,j,sign,_,_ in lp_rows(t,K)]
    z=aggregate_rows(line,K,weights)
    shot=strip_path('analytic',line,K,z)
    assert shot[0][0].upper==Fraction(15,32) and shot[0][0].gamma==ONE
    assert shot[1][0].upper==Fraction(3,4) and shot[1][0].gamma==Fraction(8,5)
    assert shot[1][1]==1 and shot[-1][0].selected==()
    alternate=strip_path('analytic',{**line,'w':[2*x for x in v]},K,z)
    assert alternate[0][0].upper==Fraction(15,16) and alternate[0][0].gamma==2
    base=Option('analytic-empty',0,(),(),ZERO,ONE)
    double=base._replace(upper=2*base.upper)
    pair=best_pair(({0:base,1:shot[1][0],2:shot[0][0]},{0:double,1:alternate[1][0],2:alternate[0][0]}),2)
    assert sum(a.upper for a in pair)==Fraction(31,16) and list(map(lambda a:len(a.selected),pair))==[0,2]
    return {'full_support_upper_exact':encode_step(shot[0][0].upper),'one_deleted_support_upper_exact':encode_step(shot[1][0].upper),
            'one_deleted_scale_exact':encode_step(shot[1][0].gamma),'double_direction_upper_exact':encode_step(alternate[0][0].upper),
            'two_track_two_chord_bound_exact':encode_step(sum(a.upper for a in pair))}


def complete_layout(pair,lines,budget):
    K=[set(a.selected) for a in pair]
    seats=[]
    for t,(a,line) in enumerate(zip(pair,lines,strict=True)):
        old=set(a.original)
        seats.extend((j not in old,line['ids'][j],t,j) for j in range(1,len(line['ids'])-1) if j not in K[t])
    missing=budget-sum(map(len,K))
    for _,_,t,j in sorted(seats)[:missing]:
        K[t].add(j)
    assert sum(map(len,K))==budget
    return [frozenset(C) for C in K]


def check_design(n,m,rows,pair,K,cache,fresh,output,certificate):
    records=[]
    for t,(model,choice,P) in enumerate(zip(rows,K,pair,strict=True)):
        centers=sorted(model['ids'][i] for i in choice)
        assert set(P.selected)<=choice
        key=(n,t,choice)
        historic=cache[n][t].get(choice,[])
        if historic:
            a=max(v for _,v,_ in historic)
            b=min(v for _,_,v in historic)
            trace={'reused_archive':[src for src,_,_ in historic]}
        else:
            if key not in fresh:
                start=time.monotonic()
                _,_,proof=support(model['t'],model['w'],choice,model['base'],model['zero'])
                seconds=time.monotonic()-start
                item,_,nrows,npos=support_read(model,centers,proof)
                assert item[0]==choice
                f=output/f'actual-support-{n}-{m}-{t}.json'
                atomic_json(f,{'certificate':n,'track':t,'original_reference_indices':model['ids'],'centers':centers,
                              'support':proof,'elapsed_seconds':seconds,'signed_rows_replayed':nrows,'positions_replayed':npos})
                fresh[key]=item[1],item[2],{'file':f.name,'sha256':digest(f),'solver_status':proof['solver_status']}
            a,b,trace=fresh[key]
        lower=max(a,model['floor'][len(choice)])
        upper=min(b,P.upper)
        assert 0<lower<=upper
        records.append({'track':t,'centers':centers,'support_interval_exact':exact((lower,upper)),**trace})
    assert sum(len(r['centers']) for r in records)==BUDGET
    lo,hi=map(sum,zip(*(tuple(map(decode,r['support_interval_exact'])) for r in records),strict=True))
    return {'certificate':n,'method':m,'allocation':list(map(len,K)),'support_interval_exact':exact((lo,hi)),
            'radius_interval_exact_nm':exact(tolerance(certificate,Z) for Z in (hi,lo)),'tracks':records}


def main():
    started=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,out=a.parent.resolve(),a.output.resolve()
    recent=audited_parent(parent,R118_SHA)
    here=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((here/'protocol.md').read_bytes())
    q=decode(recent['query_exact_nm'])
    prior=list(map(decode,recent['pooled_interval_exact_nm']))
    cp=out/'checkpoint.json'
    data={'R118_result_sha256':R118_SHA,'R118_verification_sha256':digest(parent/'verification.json'),
          'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(here/'protocol.md'),'theory_sha256':digest(here/'theory.md'),
          'query_exact_nm':recent['query_exact_nm'],'target_P95_exact_nm':recent['target_P95_exact_nm'],
          'original_readouts':recent['original_readouts'],'original_reference_indices':recent['original_reference_indices'],
          'selected_total_chords':BUDGET,'original_allocation_count':50,'max_paid_deletions':MAX_PAID_DELETIONS,
          'per_LP_seconds':LP_SECONDS,'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,
          'controls':controls(),'inherited_pooled_interval_exact_nm':exact(prior),
          'registered_R39_acquisitions':recent['registered_R39_acquisitions'],'prior_R55_replay_ids':recent['prior_R55_replay_ids'],
          'new_real_acquisitions':0,'new_simulated_acquisitions':0,'new_independent_calibrations':0,'raw_rasters_rescored':0}

    def save(stage,**extra):
        data.update(extra,stage=stage)
        atomic_json(cp,data)

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        cert,lines,bank,cache,hashes,seal,counts,totals=read_archive(parent,recent)
        save('source_replayed',raw_data_sha256=RAW_SHA,R118_actual_layouts_sha256=seal,source_file_hashes=hashes,
             original_records_by_run=counts,replayed_original_records_by_track=list(map(len,bank)),
             replayed_source_rows=totals[0],replayed_source_positions=totals[1])
        duals=[[],[]]
        unavailable=[]
        for t,entries in enumerate(bank):
            for source,origin,K,p in entries:
                if p['dual_inequality_multipliers_exact'] is None:
                    unavailable.append(source)
                    continue
                v=list(map(decode,p['dual_inequality_multipliers_exact']))
                agg=aggregate_rows(lines[origin][t],K,v)
                duals[t].append((source,origin,K,agg))
        models=[]
        designs=[]
        for n in NAMES:
            table={m:[] for m in METHODS}
            for t,line in enumerate(lines[n]):
                empty=Option('verified_empty_track',0,(),(),ZERO,line['zero'])
                all_records=[[empty],[empty]]
                traces=[]
                for source,origin,K,G in duals[t]:
                    path=strip_path(source,line,K,G)
                    all_records[0].append(path[0][0])
                    all_records[1].extend(x[0] for x in path)
                    traces.append({'source':source,'source_direction':origin,'zero_multiplier_centers':len(K)-len(G[-1]),
                          'path':[{**packaged(p,line),'paid_original_center':None if j is None else line['ids'][j],
                                   'penalty_at_previous_scale_exact':None if v is None else encode_step(v)} for p,j,v in path]})
                f=out/f'{n}-track-{t}-proof.json'
                atomic_json(f,{'certificate':n,'track':t,'original_reference_indices':line['ids'],'paths':traces})
                models.append({'certificate':n,'track':t,'file':f.name,'sha256':digest(f),'paths':len(traces)})
                for m,options in zip(METHODS,all_records,strict=True):
                    table[m].append(choose_frontier(options,line))
                save('dual_paths',transport_proofs=models,missing_original_multipliers=unavailable)
            for m in METHODS:
                pair=best_pair(table[m],BUDGET)
                K=complete_layout(pair,lines[n],BUDGET)
                bound=tolerance(cert[n],sum(o.upper for o in pair))
                designs.append((n,m,pair,K,{'certificate':n,'method':m,'transport_lower_exact_nm':encode_step(bound),
                    'option_by_selected_count':[[packaged(o,line) for o in tab.values()] for line,tab in zip(lines[n],table[m],strict=True)],
                    'chosen_pair':[packaged(o,l) for o,l in zip(pair,lines[n],strict=True)],
                    'actual_filled_original_centers':[sorted(l['ids'][j] for j in C) for l,C in zip(lines[n],K,strict=True)]}))
        plan=out/'pairing-plan.json'
        atomic_json(plan,[w for *_,w in designs])
        save('plan_frozen',transport_proofs=models,plan={'file':plan.name,'sha256':digest(plan)},
             available_dual_records_by_track=list(map(len,duals)),missing_original_multipliers=unavailable)
        actual=[]
        new={}
        for n,m,pair,K,record in designs:
            if time.monotonic()-started+2*LP_SECONDS+RESERVE>TOTAL_SECONDS:
                break
            item=check_design(n,m,lines[n],pair,K,cache,new,out,cert[n])
            assert decode(item['radius_interval_exact_nm'][0])>=decode(record['transport_lower_exact_nm'])
            f=out/f'{n}-{m}-actual-layout-proof.json'
            atomic_json(f,item)
            actual.append({'certificate':n,'method':m,'file':f.name,'sha256':digest(f),
                           'actual_radius_interval_exact_nm':item['radius_interval_exact_nm'],
                           'certified_query_attainment':decode(item['radius_interval_exact_nm'][0])>=q})
            save('layout_probe',actual_layouts=actual,distinct_new_actual_support_LPs=len(new))
        library={(n,m):decode(item['transport_lower_exact_nm']) for n,m,_,_,item in designs}
        assert all(library[n,METHODS[1]]>=library[n,METHODS[0]] for n in NAMES)
        best=max([prior[0],*[decode(x['actual_radius_interval_exact_nm'][0]) for x in actual]])
        assert best<=prior[1]
        save('completed' if len(actual)==len(designs) else 'matched_time_limit',actual_layouts=actual,
             distinct_new_actual_support_LPs=len(new),replayed_proposed_layouts=len(actual),
             strict_transport_gains={n:library[n,METHODS[1]]>library[n,METHODS[0]] for n in NAMES},
             best_transport_lower_exact_nm={n:{m:encode_step(library[n,m]) for m in METHODS} for n in NAMES},
             certified_pooled_target_attainment=best>=q,pooled_interval_exact_nm=exact((best,prior[1])),
             pooled_interval_nm=list(map(float,(best,prior[1]))))
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=data['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**data,'analysis_status':data['stage'],'wall_seconds':time.monotonic()-started,'checkpoint_sha256':digest(cp)}
    atomic_json(out/'results.json',result)
    print(json.dumps({'status':result['analysis_status'],'transport_gains':result.get('strict_transport_gains'),
                      'attained':result.get('certified_pooled_target_attainment'),'pooled_interval_nm':result.get('pooled_interval_nm')}))


if __name__=='__main__':
    main()
