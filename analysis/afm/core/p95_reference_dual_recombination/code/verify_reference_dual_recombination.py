"""Replay R119's exact multiplier pruning, pairing and original 51-row supports."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_layout_conditioned_support import RESULT_SHA as R118_SHA
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance, signed_rows
from verify_reference_three_exchange_projection import RESULT_SHA as R114_SHA
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA='a6bc458cb4028107e21848daa6577b831982a1527eaf28c2d38da9b065688bc7'
METHODS=('zero_multiplier_only','remove_positive_pairs')
ZERO,ONE=F(0),F(1)


def exact(values):
    return list(map(encode_step,values))


def original_rows(line,K,weights):
    rows=[(R,b,None if j is None else j+1) for R,b,j in signed_rows(line['t']) if j is None or j+1 in K]
    assert all(w>=0 for w in weights)
    return [(b*w,[(i,v*w) for i,v in R.items()],j) for (R,b,j),w in zip(rows,weights,strict=True) if w]


def rescaled_upper(line,rows):
    y=[-a for a in line['w']]
    caps=[4*t*(1-t) for t in line['t']]
    a=sum(b for b,_,_ in rows)
    D=[ZERO]*len(y)
    for _,entries,_ in rows:
        for i,w in entries:
            D[i]+=w
    knots=sorted((v/w,c*abs(w)) for v,w,c in zip(y,D,caps,strict=True) if w and c)
    cut=(sum(s for t,s in knots)-a)/2
    cdf=sum(s for t,s in knots if t<=0)
    g=ZERO
    if cdf<cut:
        for t,s in knots:
            if t>0:
                cdf+=s
                if cdf>=cut:
                    g=t
                    break
    assert cdf>=cut
    residual=[w-g*a for w,a in zip(y,D,strict=True)]
    val=g*a+sum(f*abs(r) for f,r in zip(caps,residual,strict=True))
    return g,val,residual,caps


def track_record(tag,doc):
    fields={109:('centers','original_reference_indices','proof'),
            111:('retained_original_centers','original_reference_indices','support'),
            112:('chosen_original_centers','original_readout_indices','support'),
            113:('centers','reference_indices','support')}
    if tag==108:
        return [(doc['certificate'],i,d['chosen_original_centers'],d['original_reference_indices'],d['support'])
                for i,d in enumerate(doc['candidate']['tracks'])]
    if tag==110:
        return [(NAMES[-1],doc['key'][0],doc['retained_centers'],doc['original_reference_indices'],doc['support'])]
    return [(doc['certificate'],doc['track'],*(doc[k] for k in fields.get(tag,('centers','original_reference_indices','support'))))]


def history(run,d):
    parent=run.parent/'round-118'
    recent=audited_parent(parent,R118_SHA)
    assert d['R118_result_sha256']==R118_SHA and d['R118_verification_sha256']==digest(parent/'verification.json')
    for name in ('query_exact_nm','target_P95_exact_nm','original_readouts','original_reference_indices',
                 'registered_R39_acquisitions','prior_R55_replay_ids'):
        assert d[name]==recent[name]
    assert d['inherited_pooled_interval_exact_nm']==recent['pooled_interval_exact_nm']
    root=run.parent
    rr={j:audited_parent(root/f'round-{j}',h) for j,h in ((107,R107_SHA),(108,R108_SHA),(114,R114_SHA))}
    cert,lines=provenance(root,rr[108],rr[107])
    for a,b in zip(*(lines[n] for n in NAMES),strict=True):
        assert a['ids']==b['ids'] and a['t']==b['t'] and signed_rows(a['t'])==signed_rows(b['t'])
    table=read_json(parent/'verification.json')['proof_files_sha256']
    registry=parent/'verified-actual-layouts.json'
    assert digest(registry)==d['R118_actual_layouts_sha256']==table[registry.name]
    prior=read_json(registry)
    assert prior['R118_result_sha256']==R118_SHA and prior['query_exact_nm']==d['query_exact_nm']
    bank={**recent['original_witness_artifact_sha256'],**{f'round-118/{f}':table[f]
            for trial in prior['strictly_excluded_at_query'] for f in trial['support_files']}}
    assert len(bank)==323 and bank==d['source_file_hashes']
    records=[[],[]]
    seen={n:[{},{}] for n in NAMES}
    counts=Counter()
    rows,points=0,0
    for fn,sha in sorted(bank.items()):
        f=root/fn
        assert digest(f)==sha
        tag=int(f.parent.name[6:])
        for n,t,C,ids,p in track_record(tag,read_json(f)):
            line=lines[n][t]
            assert ids==line['ids']
            (K,lo,hi),_,r,m=support_read(line,C,p)
            name=f'{fn}#{t}'
            dual=list(map(decode,p['dual_inequality_multipliers_exact']))
            G=original_rows(line,K,dual)
            records[t].append((name,n,K,G))
            seen[n][t].setdefault(K,[]).append((name,lo,hi))
            counts[f.parent.name]+=1
            rows+=r
            points+=m
    assert dict(counts)==d['original_records_by_run']
    assert list(map(len,records))==d['replayed_original_records_by_track']==d['available_dual_records_by_track']==[268,59]
    assert (rows,points)==(d['replayed_source_rows'],d['replayed_source_positions'])==(50954,17749)
    assert not d['missing_original_multipliers']
    cap=max(decode(v['upper_exact_nm']) for v in rr[107]['comparison']['fixed_count_signed_envelope']['bounds'] if v['allocation']==[27,24])
    path=root/'round-114'/'verified-three-exchange-closure.json'
    assert digest(path)==read_json(path.parent/'verification.json')['proof_files_sha256'][path.name]
    C=read_json(path)
    assert C['R114_result_sha256']==R114_SHA and C['query_exact_nm']==d['query_exact_nm']
    seeds={n:set(x['seed_original_centers']) for n,x in C['certificates'].items()}
    assert all(len(x)==51 for x in seeds.values())
    return cert,lines,records,seen,cap,seeds


def verify_path(target,K,raw,record,source,origin):
    remain=list(raw)
    first={j for _,_,j in remain if j is not None}
    assert record['source']==source and record['source_direction']==origin
    assert record['zero_multiplier_centers']==len(K)-len(first)
    assert len(record['path'])==min(len(first),3)+1
    j,delta=None,None
    recovered=[]
    for step,x in enumerate(record['path']):
        gamma,U,r,caps=rescaled_upper(target,remain)
        active={i for _,_,i in remain if i is not None}
        placed=sorted(active) if gamma else []
        expected={'source':source,'positive_deletions':step,'required_original_centers':[target['ids'][i] for i in placed],
                  'source_original_centers':[target['ids'][i] for i in sorted(K)],'ray_scale_exact':encode_step(gamma),
                  'support_upper_exact':encode_step(U)}
        assert x=={**expected,'paid_original_center':None if j is None else target['ids'][j],
                   'penalty_at_previous_scale_exact':None if delta is None else encode_step(delta)}
        recovered.append((expected,tuple(placed),U))
        if active and step+1<len(record['path']):
            bank={}
            for b,C,h in remain:
                if h is not None:
                    v,a=bank.setdefault(h,(ZERO,{}))
                    for i,w in C:
                        a[i]=a.get(i,ZERO)+w
                    bank[h]=(v+b,a)
            scores=[]
            for p,(c,A) in bank.items():
                ratio=sum(caps[i]*(abs(r[i]+gamma*a)-abs(r[i])) for i,a in A.items())-gamma*c
                scores.append((ratio,target['ids'][p],p))
            delta,_,j=min(scores)
            # Recalculate the winning change from the original rows at the old scale.
            keep=[(b,A,i) for b,A,i in remain if i!=j]
            v=[-a for a in target['w']]
            for _,A,i in keep:
                for k,z in A:
                    v[k]-=gamma*z
            upper=gamma*sum(b for b,_,_ in keep)+sum(f*abs(w) for f,w in zip(caps,v,strict=True))
            assert upper-U==delta
            remain=keep
    return recovered


def controls(saved):
    t=[ZERO,F(3,8),F(5,8),ONE]
    line={'t':t,'w':[ZERO,ONE,-ONE,ZERO],'ids':[0,1,2,3]}
    K={1,2}
    x=signed_rows(t)
    values=[F(5,8) if j is not None and (j,i%2) in ((0,0),(1,1)) else ZERO for i,(_,_,j) in enumerate(x)]
    row=original_rows(line,K,values)
    a,b,_,_=rescaled_upper(line,row)
    g,d,_,_=rescaled_upper(line,[r for r in row if r[-1]!=1])
    c,v,_,_=rescaled_upper({**line,'w':[2*a for a in line['w']]},row)
    assert (a,b,g,d,c,v)==(ONE,F(15,32),F(8,5),F(3,4),F(2),F(15,16))
    assert saved=={'full_support_upper_exact':encode_step(b),'one_deleted_support_upper_exact':encode_step(d),
        'one_deleted_scale_exact':encode_step(g),'double_direction_upper_exact':encode_step(v),
        'two_track_two_chord_bound_exact':encode_step(min(1+v,3*d,2+b))}
    assert decode(saved['two_track_two_chord_bound_exact'])==F(31,16)


def compare_plans(run,d,lines,cert,bank,files):
    entries=iter(d['transport_proofs'])
    plan=[]
    total=0
    for n in NAMES:
        model=lines[n]
        table={m:[] for m in METHODS}
        for t,line in enumerate(model):
            r=next(entries)
            assert (r['certificate'],r['track'])==(n,t)
            p=run/r['file']
            assert p.name==f'{n}-track-{t}-proof.json' and digest(p)==r['sha256']
            files[p.name]=r['sha256']
            source=read_json(p)
            assert source['certificate']==n and source['track']==t and source['original_reference_indices']==line['ids']
            assert len(source['paths'])==r['paths']==len(bank[t])
            empty={'source':'verified_empty_track','positive_deletions':0,'required_original_centers':[],
                   'source_original_centers':[],'ray_scale_exact':encode_step(ZERO),'support_upper_exact':encode_step(line['zero'])}
            raw=[[(empty,(),line['zero'])],[(empty,(),line['zero'])]]
            for (name,origin,K,G),p in zip(bank[t],source['paths'],strict=True):
                rows=verify_path(line,K,G,p,name,origin)
                total+=len(rows)
                raw[0].append(rows[0])
                raw[1].extend(rows)
            for method,O in zip(METHODS,raw,strict=True):
                count={}
                for x,K,u in O:
                    score=(u,tuple(x['required_original_centers']),x['source'],x['positive_deletions'])
                    count.setdefault(len(K),[]).append((score,x,K,u))
                table[method].append([min(count[h],key=lambda x:x[0])[1:] for h in sorted(count)])
        for method in METHODS:
            def key(q):
                return (sum(u for _,K,u in q),-sum(len(K) for _,K,_ in q),
                        tuple((K,a['source'],a['positive_deletions']) for a,K,_ in q))
            chosen=min((p for p in product(*table[method]) if sum(len(K) for _,K,_ in p)<=51),key=key)
            counts=[set(Q) for _,Q,_ in chosen]
            legal=[]
            for t,((a,J,U),line) in enumerate(zip(chosen,model,strict=True)):
                old=set(a['source_original_centers'])
                for i,ref in enumerate(line['ids'][1:-1],1):
                    if i not in counts[t]:
                        legal.append((ref not in old,ref,t,i))
            for k,r,t,i in sorted(legal)[:51-sum(map(len,counts))]:
                counts[t].add(i)
            c=cert[n]
            ray=c['margin']/(c['extra']+sum(x[-1] for x in chosen)/c['norm'])
            plan.append({'certificate':n,'method':method,'transport_lower_exact_nm':encode_step(ray),
                         'option_by_selected_count':[[spec for spec,_,_ in s] for s in table[method]],
                         'chosen_pair':[a for a,k,u in chosen],
                         'actual_filled_original_centers':[sorted(line['ids'][i] for i in K) for line,K in zip(model,counts,strict=True)]})
    assert next(entries,None) is None
    p=run/d['plan']['file']
    assert p.name=='pairing-plan.json' and digest(p)==d['plan']['sha256'] and read_json(p)==plan
    files[p.name]=digest(p)
    return plan,total


def actual_layouts(run,d,plan,lines,cert,seen,seeds,files):
    q=decode(d['query_exact_nm'])
    rows,positions=0,0
    fresh={}
    actual=[]
    for p,r in zip(plan,d['actual_layouts'],strict=True):
        n,m=p['certificate'],p['method']
        f=run/r['file']
        assert f.name==f'{n}-{m}-actual-layout-proof.json' and digest(f)==r['sha256']
        files[f.name]=r['sha256']
        doc=read_json(f)
        assert (doc['certificate'],doc['method'])==(r['certificate'],r['method'])==(n,m)
        total=[ZERO,ZERO]
        used=[]
        for t,(kept,P,line,b) in enumerate(zip(p['actual_filled_original_centers'],p['chosen_pair'],lines[n],doc['tracks'],strict=True)):
            assert b['track']==t and b['centers']==kept and set(P['required_original_centers'])<=set(kept)
            K=frozenset(i for i,j in enumerate(line['ids']) if j in kept)
            assert all(0<i<len(line['ids'])-1 for i in K)
            old=seen[n][t].get(K,[])
            key=n,t,K
            if old:
                assert b['reused_archive']==[src for src,_,_ in old]
                lo=max(x for _,x,_ in old)
                hi=min(y for _,_,y in old)
                used.append({'archived':b['reused_archive']})
            else:
                s=run/b['file']
                assert digest(s)==b['sha256'] and b['solver_status']==0
                if key not in fresh:
                    assert s.name==f'actual-support-{n}-{m}-{t}.json'
                    g=read_json(s)
                    assert (g['certificate'],g['track'],g['centers'],g['original_reference_indices'])==(n,t,kept,line['ids'])
                    assert g['support']['solver_status']==0 and 0<g['elapsed_seconds']<=d['wall_seconds']
                    (W,lo,hi),_,i,j=support_read(line,kept,g['support'])
                    assert (W,i,j)==(K,g['signed_rows_replayed'],g['positions_replayed'])
                    fresh[key]=(s.name,lo,hi)
                    files[s.name]=b['sha256']
                    rows+=i
                    positions+=j
                z,lo,hi=fresh[key]
                assert z==s.name
                used.append({'file':s.name,'sha256':b['sha256']})
            lo=max(lo,line['floor'][len(K)])
            hi=min(hi,decode(P['support_upper_exact']))
            assert ZERO<lo<=hi and b['support_interval_exact']==exact((lo,hi))
            total[0]+=lo
            total[1]+=hi
        Q=p['actual_filled_original_centers']
        assert doc['allocation']==list(map(len,Q))==[19,32] and sum(map(len,Q))==51
        assert doc['support_interval_exact']==exact(total)
        c=cert[n]
        radius=[c['margin']/(c['extra']+v/c['norm']) for v in total[::-1]]
        assert radius[0]>=decode(p['transport_lower_exact_nm']) and q<radius[0]
        assert exact(radius)==doc['radius_interval_exact_nm']==r['actual_radius_interval_exact_nm'] and r['certified_query_attainment']
        dist=51-len(seeds[n].intersection(Q[0]+Q[1]))
        assert dist>=4
        actual.append({'certificate':n,'method':m,'allocation':doc['allocation'],
            'chosen_original_centers':Q,'exchange_distance_from_R108_start':dist,'actual_radius_exact_nm':exact(radius),
            'support_interval_exact':exact(total),'track_support_refs':used})
    assert len(fresh)==d['distinct_new_actual_support_LPs']==5
    return actual,rows,positions


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    s,j=[read_json(run/z) for z in ('status.json','job.json')]
    core=Path(__file__).resolve().parent
    assert (s['pid'],s['identity'],s['return_code'])==(16858,'11857562',0)
    p=Path(s['program'])
    assert p==core/'p95_reference_dual_recombination.py' and j['program']==str(p) and j['args']==[str(run.parent/'round-118')]
    assert digest(p)==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_LP_seconds'],d['reserve_seconds'],d['selected_total_chords'],d['original_allocation_count'],d['max_paid_deletions'])==(4,20,51,50,3)
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    controls(d['controls'])
    cert,lines,bank,old,fixed,seeds=history(run,d)
    files={}
    plan,count=compare_plans(run,d,lines,cert,bank,files)
    result,rows,positions=actual_layouts(run,d,plan,lines,cert,old,seeds,files)
    exact_gains={}
    for n in NAMES:
        options=[p for p in plan if p['certificate']==n]
        a,b=map(lambda p:decode(p['transport_lower_exact_nm']),options)
        assert b>a and d['strict_transport_gains'][n]
        assert d['best_transport_lower_exact_nm'][n]==dict(zip(METHODS,exact((a,b)),strict=True))
        exact_gains[n]=float(b-a)
    q=decode(d['query_exact_nm'])
    L,U=map(decode,d['inherited_pooled_interval_exact_nm'])
    best=max(decode(a['actual_radius_exact_nm'][0]) for a in result)
    assert best>max(q,L,fixed) and best<U
    assert len(result)==d['replayed_proposed_layouts']==4
    assert d['certified_pooled_target_attainment'] and d['pooled_interval_exact_nm']==exact((best,U))
    assert d['pooled_interval_nm']==list(map(float,(best,U)))
    assert read_json(run/'run.log')=={'status':'completed','transport_gains':d['strict_transport_gains'],
                                    'attained':True,'pooled_interval_nm':d['pooled_interval_nm']}
    assert set(files)=={p.name for p in run.glob('*-proof.json')}|{p.name for p in run.glob('actual-support-*.json')}|{'pairing-plan.json'}
    p=run/'verified-actual-layouts.json'
    atomic_json(p,{'R119_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],'selected_total_chords':51,
        'attaining_layouts':result,'prior_fixed_27_24_upper_exact_nm':encode_step(fixed),'pooled_interval_exact_nm':d['pooled_interval_exact_nm']})
    files[p.name]=digest(p)
    acquisition=verify_acquisition_units(run.parent)
    assert acquisition['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquisition['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'verification_status':'completed','result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':files,'proof_artifacts':len(files),
            'replayed_original_records':327,'replayed_source_rows':d['replayed_source_rows'],'replayed_source_positions':d['replayed_source_positions'],
            'replayed_signed_dual_path_steps':count,'replayed_new_actual_support_LPs':5,'replayed_new_actual_rows':rows,
            'replayed_new_actual_positions':positions,'strict_transport_gains_nm':exact_gains,
            'verified_attaining_layouts':[{'certificate':e['certificate'],'method':e['method'],'allocation':e['allocation'],
                'exchange_distance_from_R108_start':e['exchange_distance_from_R108_start'],
                'radius_nm':list(map(float,map(decode,e['actual_radius_exact_nm'])))} for e in result],
            'actual_margin_from_query_nm':float(best-q),'actual_margin_from_fixed_27_24_upper_nm':float(best-fixed),
            'pooled_interval_nm':d['pooled_interval_nm'],
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    z=verify(a.run.resolve(),a.raw)
    atomic_json(a.output,z)
    print(json.dumps({k:v for k,v in z.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
