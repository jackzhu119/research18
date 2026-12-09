"""Verify the R117 local rational points, disjointness, and all quota bounds."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance, signed_rows
from verify_reference_witness_separation import RESULT_SHA as R116_SHA


RESULT_SHA='462d350ac569e87aaa28161eeea8b9188b8b9a3e51cb166fa1b263c78fe53876'
METHODS=('best_single_block','disjoint_sum')
FIRSTS=(5,2)
ANCHOR_SCALE=F(16383,16384)
ZERO,ONE=F(0),F(1)


def exact(values):
    return list(map(encode_step,values))


def sum_row(a,x):
    return sum((v*x[j] for j,v in a.items()),ZERO)


def check_controls(d):
    t=[F(i,10) for i in range(11)]
    x=list(map(decode,d['joint_compatible_vertices']))
    assert len(x)==11 and {i:y for i,y in enumerate(x) if y}=={2:F(2,25),7:F(2,25)}
    rows=signed_rows(t)
    assert all(abs(a)<=4*v*(1-v) for a,v in zip(x,t,strict=True))
    assert {j+1 for row,b,j in rows if j is not None and sum_row(row,x)>b}=={2,7}
    assert all(sum_row(row,x)<=b for row,b,j in rows if j is None or j+1 not in (2,7))
    measured=list(x)
    measured[2]=F(1,25)
    assert all(sum_row(row,measured)<=b for row,b,j in rows if j is None or j+1!=7)
    assert decode(d['one_pulse_exact'])==x[2] and decode(d['selected_pulse_exact'])==measured[2]
    assert decode(d['joint_pulse_exact'])==x[2]+x[7]==F(4,25)
    ref=[ONE,F(3,4),F(15,32)]
    b=[(ref[i],2*ref[j]) for i,j in product(range(3),repeat=2) if i+j==2]
    assert decode(d['budget_two_single_block_exact'])==min(map(max,b))==ONE
    assert decode(d['budget_two_disjoint_sum_exact'])==min(map(sum,b))==F(31,16)


def local_groups(size,first):
    return [tuple(range(a,b)) for a,b in zip([1,*range(first+1,size+1,5)],
                                               [*range(first+1,size+1,5),size+1],strict=True)]


def recalculate_quota(tables,method):
    old=[(ZERO,())]
    reduction=sum if method=='disjoint_sum' else max
    for k,table in enumerate(tables):
        new=[]
        for budget in range(len(old)+len(table)-1):
            candidates=[(reduction((v,e)),(*allocation,i)) for i,e in enumerate(table)
                        if 0<=budget-i<len(old) for v,allocation in (old[budget-i],)]
            new.append(min(candidates))
        old=new
    return old


def local_witness(variables, rows, lo, hi, weights, record):
    actual=list(map(decode,record['feasible_delta_exact']))
    assert len(actual)==len(variables)
    assert all(a<=v<=b for a,v,b in zip(lo,actual,hi,strict=True))
    assert all(sum_row(row,actual)<=rhs for _,row,rhs in rows)
    value=-sum((a*b for a,b in zip(weights,actual,strict=True)),ZERO)
    assert value==decode(record['gain_exact'])>=0
    origin=record['witness_origin']
    if not variables or not any(weights):
        assert origin==('fixed_guards' if not variables else 'zero_direction')
        assert record['solver_status'] is None and record['trial_delta_exact'] is None
        assert record['contraction_exact'] is None and not any(actual)
    else:
        assert record['solver_status']==0 and origin=='rational_primal'
        guess=list(map(decode,record['trial_delta_exact']))
        assert len(guess)==len(variables)
        trial=[(sum_row(row,guess),b) for _,row,b in rows]
        trial.extend((e,b) for e,b in zip(guess,hi,strict=True))
        trial.extend((-e,-b) for e,b in zip(guess,lo,strict=True))
        alpha=min([ONE,*[b/u for u,b in trial if u>b]])
        assert ZERO<alpha<=ONE and decode(record['contraction_exact'])==alpha
        assert actual==[alpha*x for x in guess]
    return value


def check_tiling(run, entry, line, expected, proofs):
    n,t,first=expected
    assert (entry['certificate'],entry['track'],entry['first_block_size'])==expected
    p=run/entry['file']
    assert p.name==f'{n}-track-{t}-first-{first}.json' and digest(p)==entry['sha256']
    proofs[p.name]=entry['sha256']
    d=read_json(p)
    assert all(d[k]==v for k,v in entry.items() if k not in ('file','sha256'))
    assert d['original_indices']==line['ids'] and d['normalized_positions_exact']==exact(line['t'])
    assert d['direction_weights_exact']==exact(line['w'])
    a=[ANCHOR_SCALE*v for v in line['base']]
    holes=[4*x*(1-x) for x in line['t']]
    assert a[0]==a[-1]==0 and all(abs(v)<=b for v,b in zip(a,holes,strict=True))
    assert d['calibrated_anchor_exact']==exact(a) and d['point_caps_exact']==exact(holes)
    anchor=-sum_row(dict(enumerate(line['w'])),a)
    assert anchor>0 and d['anchor_support_exact']==encode_step(anchor)
    signed=signed_rows(line['t'])
    old_slack=[b-sum_row(x,a) for x,b,_ in signed]
    assert all(v>0 for v in old_slack) and len(signed)==d['all_chord_signed_rows']
    groups=local_groups(len(a)-2,first)
    assert [i for C in groups for i in C]==list(range(1,len(a)-1))
    # Check each original row's incidence across partitions, including omitted-chord rows.
    membership={j:i for i,C in enumerate(groups) for j in C[1:-1]}
    incidence=Counter()
    for j,(row,_,gate) in enumerate(signed):
        attached={membership[i] for i in row if i in membership}
        assert len(attached)<=1
        if attached:
            if gate is not None:
                assert gate+1 in groups[next(iter(attached))]
            incidence[j]=next(iter(attached))
    tables=[]
    granularity=0
    max_local_variation=ZERO
    origins=Counter()
    solved=Counter()
    subcount=0
    for i,(C,B) in enumerate(zip(groups,d['groups'],strict=True)):
        J=C[1:-1]
        assert B['local_centers']==list(C) and B['mutable_locations']==list(J)
        assert B['original_centers']==[line['ids'][j] for j in C]
        lo=[-holes[j]-a[j] for j in J]
        hi=[holes[j]-a[j] for j in J]
        assert B['shift_caps_exact']==[exact(lo),exact(hi)]
        slot={j:k for k,j in enumerate(J)}
        reduced=[]
        R=[]
        for j,(raw,b,gate) in enumerate(signed):
            if incidence.get(j)!=i:
                continue
            row={slot[t]:v for t,v in raw.items() if t in slot}
            c=j//2 if gate is None else gate+1
            kind='adjacent' if gate is None else 'chord'
            R.append((gate,row,old_slack[j]))
            reduced.append({'original_signed_row':j,'type':kind,'center':c,'sign':1 if j%2==0 else -1,
                'local_coefficients_exact':[[k,encode_step(v)] for k,v in sorted(row.items())],
                'anchor_slack_exact':encode_step(old_slack[j]),'normalizing_cap_exact':encode_step(b)})
        assert reduced==B['signed_rows']
        weights=[line['w'][j] for j in J]
        cursor=iter(B['subsets'])
        count_lower=[]
        for k in range(len(C)+1):
            values=[]
            for K in combinations(C,k):
                s=next(cursor)
                assert s['selected_local_centers']==list(K)
                M=[r for r in R if r[0] is None or r[0]+1 in K]
                values.append(local_witness(J,M,lo,hi,weights,s))
                subcount+=1
                origins[s['witness_origin']]+=1
                if s['solver_status'] is not None:
                    solved[str(s['solver_status'])]+=1
            m=min(values)
            count_lower.append(m)
            granularity+=sum(v>m for v in values)
            max_local_variation=max(max_local_variation,max(values)-m)
        assert next(cursor,None) is None and B['minimum_gain_by_count_exact']==exact(count_lower)
        tables.append(count_lower)
    assert dict(origins)==d['witness_origins'] and dict(solved)==d['solvers']
    assert subcount==d['local_subset_count']==sum(2**len(C) for C in groups)
    floors={}
    for method in METHODS:
        s=recalculate_quota(tables,method)
        assert d['complete_quota_dp'][method]==[{'support_floor_exact':encode_step(anchor+w),
                   'one_minimizing_block_quota':list(q)} for w,q in s]
        floors[method]=[anchor+w for w,_ in s]
        assert len(floors[method])==len(a)-1 and all(anchor<=w<=line['zero'] for w in floors[method])
    return floors,{'partition_subsets':subcount,'signed_row_count':len(signed),'changed_rows':len(incidence),
        'above_same_count_minimum':granularity,'maximum_within_count_spread':max_local_variation,
        'sum_over_single_count':sum(b>c for c,b in zip(*(floors[m] for m in METHODS),strict=True)),
        'maximum_sum_over_single':max(b-c for c,b in zip(*(floors[m] for m in METHODS),strict=True))}


def propagation(run,d,cert,lines,old_alloc,partition,files):
    old={(r['certificate'],tuple(r['allocation'])):decode(r['upper_exact_nm']) for r in old_alloc}
    assert len(old)==100
    q=decode(d['query_exact_nm'])
    baseline=list(map(decode,d['inherited_pooled_interval_exact_nm']))
    upper=baseline[1]
    summaries={}
    evidence={}
    for method in METHODS:
        p=[]
        for n in NAMES:
            for i in range(2,52):
                plan=(i,51-i)
                h=[max([line['floor'][k],*[partition[n,t,f][method][k] for f in FIRSTS]])
                   for t,(line,k) in enumerate(zip(lines[n],plan,strict=True))]
                c=cert[n]
                v=c['margin']/(c['extra']+sum(h)/c['norm'])
                cap=old[n,plan]
                w=min(cap,v)
                p.append({'certificate':n,'allocation':list(plan),'loss_floor_by_track_exact':exact(h),
                         'track_certificate_upper_exact_nm':encode_step(v),'inherited_upper_exact_nm':encode_step(cap),
                         'certified_upper_exact_nm':encode_step(w),'target_excluded':w<q,'strictly_improved':w<cap,
                         'strictly_improved_target_quota':w<cap and cap>=q})
        known=[decode(r['certified_upper_exact_nm']) for r in p]
        u=min(upper,max(known))
        target={n:sum(r['certificate']==n and q<=x for r,x in zip(p,known,strict=True)) for n in NAMES}
        fixed=max(x for r,x in zip(p,known,strict=True) if r['allocation']==[27,24])
        uppers=exact((baseline[0],u))
        s={'target_compatible_quotas':target,'pooled_interval_exact_nm':uppers,
           'pooled_interval_nm':list(map(float,(baseline[0],u))), 'fixed_27_24_upper_exact_nm':encode_step(fixed),
           'new_strict_target_quota_improvements':sum(r['strictly_improved_target_quota'] for r in p),
           'all_target_allocations_excluded':not any(target.values())}
        assert target==dict(zip(NAMES,(19,16),strict=True)) and not any(r['strictly_improved'] for r in p)
        assert uppers==d['inherited_pooled_interval_exact_nm']
        evidence[method]={'allocations':p,**s}
        summaries[method]=s
    f=run/d['quota_bounds']['file']
    assert digest(f)==d['quota_bounds']['sha256'] and read_json(f)==evidence
    files[f.name]=digest(f)
    assert d['comparisons']==summaries and d['strict_improvements_over_matched_baseline_target_quotas']==0
    return summaries


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    s,j=[read_json(run/f) for f in ('status.json','job.json')]
    here=Path(__file__).resolve().parent
    assert (s['pid'],s['identity'],s['return_code'])==(15581,'11170461',0)
    assert s['program']==j['program']==str(here/'p95_reference_disjoint_track_support.py')
    assert j['args']==[str(run.parent/'round-116')]
    assert digest(Path(s['program']))==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(here/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(here/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:x for k,x in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert d['solver_status_counts']=={'0':2448} and d['budget_fallback_subsets']==0
    assert (d['per_LP_seconds'],d['reserve_seconds'],d['selected_total_chords'],d['per_certificate_original_quotas'])==(.25,20,51,50)
    assert d['first_block_sizes']==list(FIRSTS) and d['block_width']==5 and decode(d['anchor_scale_exact'])==ANCHOR_SCALE
    assert not any(d[k] for k in ('new_real_acquisitions','new_simulated_acquisitions','new_independent_calibrations','raw_rasters_rescored'))
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    check_controls(d['controls'])
    p=run.parent/'round-116'
    old=audited_parent(p,R116_SHA)
    assert d['R116_result_sha256']==R116_SHA and digest(p/'verification.json')==d['R116_verification_sha256']
    fields=('query_exact_nm','target_P95_exact_nm','original_readouts','original_reference_indices',
            'registered_R39_acquisitions','prior_R55_replay_ids')
    assert all(d[k]==old[k] for k in fields) and d['inherited_pooled_interval_exact_nm']==old['pooled_interval_exact_nm']
    r107,r108=[audited_parent(run.parent/f'round-{n}',sha) for n,sha in ((107,R107_SHA),(108,R108_SHA))]
    assert (d['R107_result_sha256'],d['R108_result_sha256'])==(R107_SHA,R108_SHA)
    assert digest(run.parent/'round-107'/'verification.json')==d['R107_verification_sha256']
    assert d['query_exact_nm']==r107['midpoint_radius_exact_nm']==r108['midpoint_radius_exact_nm']
    assert all(d[k]==r107[k]==r108[k] for k in ('target_P95_exact_nm','original_reference_indices'))
    cert,tracks=provenance(run.parent,r108,r107)
    spec={n:[[{'first_block_size':f,'centers':[[line['ids'][i] for i in C] for C in local_groups(len(line['t'])-2,f)]}
              for f in FIRSTS] for line in tracks[n]] for n in NAMES}
    plan=run/d['block_plan']['file']
    assert digest(plan)==d['block_plan']['sha256']
    assert read_json(plan)=={'certificates':list(NAMES),'methods':list(METHODS),'first_block_sizes':list(FIRSTS),
                            'per_LP_seconds':.25,'raw_track_groups':spec}
    files={plan.name:digest(plan)}
    partition={}
    varying=[]
    for (n,t,f),entry in zip(product(NAMES,(0,1),FIRSTS),d['tilings'],strict=True):
        partition[n,t,f],a=check_tiling(run,entry,tracks[n][t],(n,t,f),files)
        varying.append({**entry,**a})
    assert sum(e['partition_subsets'] for e in varying)==d['processed_original_subsets']==2508
    summary=propagation(run,d,cert,tracks,r107['comparison']['fixed_count_signed_envelope']['bounds'],partition,files)
    assert read_json(run/'run.log')=={'status':'completed','matched_baseline_improvements':0,'comparisons':summary}
    assert set(files)=={p.name for p in run.glob('*-track-*-first-*.json')}|{plan.name,'quota-bound-proof.json'}
    manifest=run/'verified-block-support-manifest.json'
    atomic_json(manifest,{'R117_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],'selected_total_chords':51,
        'tilings':[{**{k:v for k,v in s.items() if not isinstance(v,F)},
                    **{k:encode_step(v) for k,v in s.items() if isinstance(v,F)}} for s in varying],
        'quotas':d['quota_bounds']})
    files[manifest.name]=digest(manifest)
    acquisition=verify_acquisition_units(run.parent)
    assert acquisition['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquisition['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'verification_status':'completed','source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':files,'proof_artifacts':len(files),
            'replayed_local_subsets':2508,'replayed_optimal_local_LPs':2448,'replayed_original_quota_rows_per_method':100,
            'replayed_original_signed_row_occurrences':sum(s['signed_row_count'] for s in varying),
            'subsets_above_same_count_minimum':sum(s['above_same_count_minimum'] for s in varying),
            'maximum_local_within_count_support_spread':float(max(s['maximum_within_count_spread'] for s in varying)),
            'raw_track_quota_rows_with_disjoint_gain':sum(s['sum_over_single_count'] for s in varying),
            'maximum_raw_track_disjoint_gain':float(max(s['maximum_sum_over_single'] for s in varying)),
            'new_strict_target_quota_improvements':0,'target_compatible_quotas':summary[METHODS[1]]['target_compatible_quotas'],
            'pooled_interval_nm':summary[METHODS[1]]['pooled_interval_nm'],
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        a.add_argument(k,type=Path)
    p=a.parse_args()
    v=verify(p.run.resolve(),p.raw)
    atomic_json(p.output,v)
    print(json.dumps({k:s for k,s in v.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
