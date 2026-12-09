"""Reconstruct R114's projection plan and both exact exclusion partitions."""

import argparse
import base64
from collections import Counter
from fractions import Fraction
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
from verify_reference_pending_additions import NAMES, RESULT_SHA as R112_SHA
from verify_reference_pooled_design_witness import signed_rows
from verify_reference_three_exchange_witness_cuts import RESULT_SHA as R113_SHA, cut_rows, raw_scores
from verify_reference_two_exchange_superdesign import support_read
from p95_reference_three_exchange_witness_cuts import read_library


RESULT_SHA = '1c6f2b3b748eaa63ded10166c13e7fd0fb452b7bcb5a277c6ce2457aff67a55a'
METHODS=('augmentation_only','deletion_aware')
ZERO=Fraction(0)


def exact(values):
    return list(map(encode_step,values))


def controls(d):
    F=Fraction
    t=[ZERO,F(3,8),F(5,8),F(1)]
    errors=[[ZERO,-F(15,64),F(15,64),ZERO],[ZERO,F(3,16),F(15,16),ZERO],
            [ZERO,-F(15,16),-F(3,16),ZERO]]
    s=[]
    for u in errors:
        assert all(abs(a)<=4*x*(1-x) for a,x in zip(u,t,strict=True))
        V=set()
        for row,cap,j in signed_rows(t):
            if sum(a*u[i] for i,a in row.items())>cap:
                assert j is not None
                V.add(j+1)
        s.append((V,u[2]-u[1]))
    assert s==[(set(),F(15,32)),({2},F(3,4)),({1},F(3,4))]
    # With the left chord, the right point and its affine weight bound the difference;
    # reflecting the line proves the same right-chord value. The sum of both chords is sharper.
    assert F(2,5)*F(15,16)+F(3,8)==F(3,4) and F(3,4)/F(8,5)==F(15,32)
    assert d['target_exact']==encode_step(F(5,8)) and d['augmented_support_exact']==encode_step(s[0][1])
    assert d['actual_support_exact']==exact(l for _,l in s[1:])
    assert d['shared_augmented_projections']==1 and d['excluded_actual_designs']==[0,2] and d['equality_is_attained']


def history(run, d):
    p=run.parent/'round-113'
    old=audited_parent(p,R113_SHA)
    verifier=read_json(p/'verification.json')
    assert d['R113_result_sha256']==R113_SHA and digest(p/'verification.json')==d['R113_verification_sha256']
    f=p/'verified-three-exchange-frontier.json'
    assert digest(f)==d['original_frontier_sha256']==verifier['proof_files_sha256'][f.name]
    original=read_json(f)
    assert original['R113_result_sha256']==R113_SHA and original['query_exact_nm']==d['query_exact_nm']
    assert original['selected_total_chords']==51 and original['exchange_count_per_design']==3
    assert d['inherited_pooled_interval_exact_nm']==old['pooled_interval_exact_nm']
    assert all(d[k]==old[k] for k in ('original_readouts','original_reference_indices','query_exact_nm',
        'target_P95_exact_nm','registered_R39_acquisitions','prior_R55_replay_ids','pooled_interval_nm'))
    r=run.parent/'round-112'
    cert,tracks,seeds,points,registry,costs,archive,rows,positions=read_library(r,audited_parent(r,R112_SHA))
    supports={q['file'] for x in old['tests'] for q in x['tracks']}
    assert len(supports)==8
    for name in sorted(supports):
        f=p/name
        assert digest(f)==verifier['proof_files_sha256'][name]
        s=read_json(f)
        n,t=s['certificate'],s['track']
        assert s['reference_indices']==tracks[n][t]['ids']
        (K,l,h),u,m,k=support_read(tracks[n][t],s['centers'],s['support'])
        assert m==s['original_signed_rows_replayed'] and k==s['original_positions_replayed']
        assert s['support']['solver_status']==0
        registry[n][t].append((K,l,h))
        points[t][f'round-113/{name}']=u
        archive[f'round-113/{name}']=digest(f)
        rows+=m
        positions+=k
    assert archive==d['original_support_artifact_sha256'] and (rows,positions)==(18888,6685)
    assert list(map(len,points))==d['original_support_records_by_track']==[103,20]
    return cert,tracks,seeds,points,registry,costs,original['certificates']


def formats(n, lines, seeds, costs, raw):
    track0,track1=[frozenset(l['ids'][1:-1]) for l in lines]
    native=track0|track1
    S=frozenset(raw['seed_original_centers'])
    assert S=={l['ids'][i] for l,K in zip(lines,seeds,strict=True) for i in K}
    assert S<=native and len(native)==102 and len(S)==51
    assert {int(i):decode(w) for i,w in raw['drop_dual_costs_exact'].items()}==costs
    drop=sorted(combinations(sorted(S),3),key=lambda D:(sum(costs[i] for i in D),D))
    assert len(drop)==20825 and sha256(json.dumps(drop,separators=(',',':')).encode()).hexdigest()==raw['drop_order_sha256']
    width=raw['drop_mask_bytes']
    assert width==(len(drop)+7)//8
    partition=[sum(1<<i for i,D in enumerate(drop) if len(track0.intersection(D))==k) for k in range(4)]
    assert sum(partition)==(1<<len(drop))-1
    cohort=[]
    for q in raw['open_by_add']:
        A=frozenset(q['added'])
        assert len(A)==3 and A<=native-S and sorted(A)==q['added']
        b=base64.b64decode(q['open_drops_base64_le'],validate=True)
        available=int.from_bytes(b,'little')
        assert len(b)==width and not available & ~sum(partition) and available.bit_count()==q['count']
        B=S|A
        K=tuple((n,t,frozenset(i for i,j in enumerate(z['ids']) if j in B)) for t,z in enumerate(lines))
        assert sum(len(key[2]) for key in K)==54
        cohort.append((A,available,K))
    assert sum(F.bit_count() for _,F,_ in cohort)==raw['open_after_recorded_actual_tests']
    return S,native,track0,drop,partition,width,cohort


def check_screen(run,n,g,lines,cert,threshold,registry,points,summary,proof):
    S,native,track0,drop,partition,width,cohort=g
    k0=len(S&track0)
    floors={k:(lines[0]['floor'][k],lines[1]['floor'][51-k]) for k in range(k0-3,k0+4)}
    scores=[raw_scores(z,points[t],t) for t,z in enumerate(lines)]
    rank={i:1<<k for k,i in enumerate(sorted(native))}
    common,allocation,pack=cut_rows(S,threshold,scores,floors,rank)
    f=run/summary['file']
    h=digest(f)
    assert h==summary['sha256']
    proof[f.name]=h
    data=read_json(f)
    assert all(data[k]==v for k,v in summary.items() if k not in ('file','sha256'))
    assert data['pair_cuts']==pack(common)
    assert data['allocation_cuts']=={str(k):pack(v) for k,v in allocation.items()}
    assert data['source_masks']==[pack({V:(l,s,'') for V,(l,s) in Q.items()}) for Q in scores]
    needed={V&S for V in common}
    needed.update(V&S for v in allocation.values() for V in v)
    full=sum(partition)
    exact_drops={X:sum(1<<k for k,D in enumerate(drop) if X.issubset(D)) if X else full for X in needed}

    def prepare(groups):
        return [(V-S, V.isdisjoint(S), exact_drops[V&S]) for V in groups]

    universal=prepare(common)
    qu={k:prepare(v) for k,v in allocation.items()}
    parsed={}
    keys={k for _,_,pair in cohort for k in pair}
    audit=[(t,K) for _,t,K in sorted(keys,key=lambda x:(x[1],sorted(x[2])))]
    for (t,K), p in zip(audit,data['projection_support_intervals'],strict=True):
        sites=frozenset(lines[t]['ids'][i] for i in K)
        L=max([v for V,(v,_) in scores[t].items() if not V & sites]
              +[a for C,a,_ in registry[t] if K<=C])
        U=min([lines[t]['zero'],*[b for C,_,b in registry[t] if C<=K]])
        assert p=={'track':t,'centers':sorted(sites),'support_exact':exact((L,U))} and ZERO<L<=U
        parsed[n,t,K]=(L,U)

    def mask_for(groups,A,initial):
        keep,remove=initial
        for V,can,mask in groups:
            if V.isdisjoint(A):
                if can:
                    keep|=mask
                remove|=mask
        return keep,remove

    totals=[0,0]
    groups_open=[0,0]
    labels=Counter()
    upper=[]
    out={}
    for (A,F,K),record in zip(cohort,data['cohorts'],strict=True):
        assert record['added']==sorted(A) and record['original_open']==F.bit_count()
        L,U=map(sum,zip(*(parsed[k] for k in K),strict=True))
        assert record['augmented_support_exact']==exact((L,U))
        r=[cert['margin']/(cert['extra']+l/cert['norm']) for l in (U,L)]
        assert record['augmented_tolerance_exact_nm']==exact(r)
        label='attained_54_only' if U<=threshold else 'excluded_by_54' if L>threshold else 'unresolved_54'
        assert record['augmented_status']==label
        labels[label]+=1
        upper.append(r[-1])
        possible=[0,0]
        base=mask_for(universal,A,(0,0))
        for dc,C in enumerate(partition):
            k=k0+len(A&track0)-dc
            for arm,exclude in enumerate(mask_for(qu[k],A,base)):
                possible[arm]|=(F&C)&~exclude
        assert possible[1]&~possible[0]==0 and (label!='excluded_by_54' or not any(possible))
        out[A]=possible[0]
        for arm,method in enumerate(METHODS):
            B=possible[arm]
            s=base64.b64decode(record['open_drop_masks_base64_le'][method],validate=True)
            assert len(s)==width and int.from_bytes(s,'little')==B
            assert B.bit_count()==record['remaining'][method]
            totals[arm]+=B.bit_count()
            groups_open[arm]+=bool(B)
    start=sum(F.bit_count() for _,F,_ in cohort)
    assert (summary['original_unresolved'], summary['original_cohorts'], summary['augmented_projections'])==(start,len(cohort),len(keys))
    assert dict(labels)==summary['augmented_group_status']
    assert summary['comparison']=={m:{'newly_excluded':start-x,'remaining':x,'groups_remaining':y}
                                   for m,x,y in zip(METHODS,totals,groups_open,strict=True)}
    return out,max(upper),totals


def verify_plan(run,d,geom,seed_open,tracks,registry,proof):
    weighted,cover=Counter(),Counter()
    for n,g in geom.items():
        for A,_,keys in g[-1]:
            F=seed_open[n][A]
            if F:
                for k in keys:
                    weighted[k]+=F.bit_count()
                    cover[k]+=1

    def coords(key):
        n,t,K=key
        return sorted(tracks[n][t]['ids'][i] for i in K)

    keys=sorted(weighted,key=lambda k:(-weighted[k],-cover[k],k[0],k[1],coords(k)))
    query=[{'ordinal':i,'certificate':n,'track':t,'centers':coords((n,t,K)),
            'covered_remaining_designs':weighted[n,t,K],'covered_add_groups':cover[n,t,K],
            'cached':any(J==K for J,_,_ in registry[n][t])} for i,(n,t,K) in enumerate(keys,1)]
    f=run/d['query_plan']['file']
    assert f.name=='projection-query-plan.json' and digest(f)==d['query_plan']['sha256']
    assert len(query)==d['query_plan']['count']==179
    assert read_json(f)=={'archive_only_comparison':d['archive_only_comparison'],'queries':query}
    proof[f.name]=digest(f)
    return list(zip(keys,query,strict=True))


def verify(run, raw):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).resolve().parent
    j,s=[read_json(run/p) for p in ('job.json','status.json')]
    assert (s['pid'],s['identity'],s['return_code'])==(13627,'10053186',0)
    p=Path(s['program'])
    assert p==core/'p95_reference_three_exchange_projection.py' and j['program']==str(p)
    assert j['args']==[str(run.parent/'round-113')]
    assert digest(p)==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:w for k,w in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['selected_total_chords'],d['augmented_chords'],d['exchange_count_per_design'],d['per_seed_original_designs'])==(51,54,3,433680625)
    assert (d['max_distinct_new_projection_LPs'],d['per_LP_seconds'],d['reserve_seconds'],d['stop_reason'])==(256,4,24,None)
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    controls(d['controls'])
    c,tracks,seeds,points,registry,costs,orig=history(run,d)
    q=decode(d['query_exact_nm'])
    T={n:x['norm']*(x['margin']/q-x['extra']) for n,x in c.items()}
    proof={}
    geom={n:formats(n,tracks[n],seeds[n],costs[n],orig[n]) for n in NAMES}
    seed_open={}
    for n,g in geom.items():
        assert decode(orig[n]['strict_loss_threshold_exact'])==T[n]>0
        seed_open[n],_,_=check_screen(run,n,g,tracks[n],c[n],T[n],registry[n],points,d['archive_only_comparison'][n],proof)
    plan=verify_plan(run,d,geom,seed_open,tracks,registry,proof)
    query=iter(d['new_supports'])
    rows,positions,solves=0,0,0
    reuse=[]
    for (n,t,K),record in plan:
        if record['cached']:
            reuse.append(record['ordinal'])
            continue
        r=next(query)
        assert all(r[k]==v for k,v in record.items())
        p=run/r['file']
        assert p.name==f'projection-{r["ordinal"]:03d}.json' and digest(p)==r['sha256']
        proof[p.name]=r['sha256']
        a=read_json(p)
        assert all(a[k]==v for k,v in record.items()) and 0<a['elapsed_seconds']<=d['wall_seconds']
        line=tracks[n][t]
        assert a['original_reference_indices']==line['ids'] and a['support']['solver_status']==r['solver_status']==0
        item,u,m,k=support_read(line,a['centers'],a['support'])
        assert item[0]==K and r['bounds_exact']==exact(item[1:])
        assert (m,k)==(a['signed_rows_replayed'],a['positions_replayed'])
        rows+=m
        positions+=k
        registry[n][t].append(item)
        points[t][p.name]=u
        solves+=1
    assert next(query,None) is None and solves==d['new_distinct_LPs']==176
    assert reuse==d['archive_reuse_ordinals']==[1,2,3]
    upper={}
    closure={}
    for n,g in geom.items():
        _,u,counts=check_screen(run,n,g,tracks[n],c[n],T[n],registry[n],points,d['comparison'][n],proof)
        assert counts==[0,0] and u<q
        assert d['comparison'][n]['augmented_group_status']=={'excluded_by_54':len(g[-1])}
        upper[n]=u
        closure[n]={'seed_original_centers':sorted(g[0]),'original_count':433680625,
                    'excluded_three_exchange_designs':433680625,
                    'R113_open_cohorts_replayed':len(g[-1]),'R113_open_designs_replayed':sum(F.bit_count() for _,F,_ in g[-1]),
                    'remaining':0,'maximum_R113_frontier_augmentation_tolerance_upper_exact_nm':encode_step(u),
                    'certified_minimum_exchanges_if_reachable':4}
        assert d['decisions'][n]=={'outcome':'at_least_four_if_reachable','remaining':0}
    assert read_json(run/'run.log')=={'status':'completed','decisions':d['decisions'],'new_distinct_LPs':176}
    assert set(proof)=={f.name for f in run.glob('*projection-proof.json')}|{f.name for f in run.glob('projection-[0-9]*.json')}|{'projection-query-plan.json'}
    k=run/'verified-three-exchange-closure.json'
    atomic_json(k,{'R114_result_sha256':RESULT_SHA,'R113_frontier_sha256':d['original_frontier_sha256'],
                  'query_exact_nm':d['query_exact_nm'],'selected_total_chords':51,'certificates':closure})
    proof[k.name]=digest(k)
    observed=verify_acquisition_units(run.parent)
    assert observed['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert observed['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'verification_status':'completed','source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proof,
            'proof_artifacts':len(proof),'verified_parent_support_records':123,'verified_new_support_LPs':solves,
            'verified_new_original_signed_rows':rows,'verified_new_positions':positions,'verified_reused_projection_keys':len(reuse),
            'maximum_R113_frontier_augmentation_tolerance_upper_nm':{n:float(u) for n,u in upper.items()},
            'query_margin_from_frontier_maximum_nm':float(q-max(upper.values())),
            'verified_archived_only_counts':{n:w['comparison'] for n,w in d['archive_only_comparison'].items()},
            'verified_final_counts':{n:w['comparison'] for n,w in d['comparison'].items()},
            'inherited_pooled_interval_nm':d['pooled_interval_nm'],
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **observed}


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
