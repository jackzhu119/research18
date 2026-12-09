"""Replay the R115 domain, witness rows, matrix seals, and actual supports."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_reference_three_exchange_projection import original_evidence
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import NAMES, R107_SHA
from verify_reference_pooled_design_witness import signed_rows
from verify_reference_three_exchange_projection import RESULT_SHA as R114_SHA
from verify_reference_three_exchange_witness_cuts import RESULT_SHA as R113_SHA, raw_scores
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA='cf07be47288f0def1664c3c801bb732669c217b19f2b1175e7d10846e29b1173'
METHODS=('shared_support_dual','shared_support_dual_with_witnesses')
ZERO,ONE=Fraction(0),Fraction(1)


def exact(values):
    return list(map(encode_step,values))


def controls(d):
    F=Fraction
    t=[ZERO,F(3,8),F(5,8),ONE]
    scores=[((),[0,-F(1,2),F(1,2),0],ONE),({1},[0,F(3,16),F(15,16),0],F(3,4)),
            ({2},[0,-F(15,16),-F(3,16),0],F(3,4)),({1,2},[0,-F(15,64),F(15,64),0],F(15,32))]
    for K,u,h in scores:
        assert all(abs(e)<=4*x*(1-x) for e,x in zip(u,t,strict=True))
        assert all(sum(a*u[i] for i,a in row.items())<=b for row,b,j in signed_rows(t)
                   if j is None or j+1 in K)
        assert u[2]-u[1]==h
    assert 4*(t[2]-t[1])==ONE and F(2,5)*F(15,16)+F(3,8)==F(3,4) and F(3,4)/F(8,5)==F(15,32)
    assert d['selected_support_exact']==exact(x[2] for x in scores)
    assert d['test_threshold_exact']==encode_step(F(5,8)) and d['threshold_compatible']==[False,False,False,True]
    assert d['equality_at_full_support'] is True


def sources(run,d):
    root=run.parent
    p=root/'round-114'
    prev=audited_parent(p,R114_SHA)
    assert d['R114_result_sha256']==R114_SHA and digest(p/'verification.json')==d['R114_verification_sha256']
    v=read_json(p/'verification.json')
    closure=p/'verified-three-exchange-closure.json'
    assert digest(closure)==d['R114_closure_sha256']==v['proof_files_sha256'][closure.name]
    proof=read_json(closure)
    assert proof['R114_result_sha256']==R114_SHA and proof['selected_total_chords']==51 and proof['query_exact_nm']==d['query_exact_nm']
    fields=('query_exact_nm','original_readouts','original_reference_indices','target_P95_exact_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','inherited_pooled_interval_exact_nm')
    assert all(d[k]==prev[k] for k in fields)
    p113=root/'round-113'
    cert,lines,seeds,points,registry,_,sha,_,_=original_evidence(p113,audited_parent(p113,R113_SHA))
    rows,positions=0,0
    for r in prev['new_supports']:
        f=p/r['file']
        h=digest(f)
        assert h==r['sha256']==v['proof_files_sha256'][f.name]
        t=read_json(f)
        n,i=t['certificate'],t['track']
        assert lines[n][i]['ids']==t['original_reference_indices'] and t['support']['solver_status']==0
        x,u,a,b=support_read(lines[n][i],t['centers'],t['support'])
        assert (a,b)==(t['signed_rows_replayed'],t['positions_replayed']) and exact(x[1:])==r['bounds_exact']
        registry[n][i].append(x)
        points[i][f'round-114/{f.name}']=u
        sha[f'round-114/{f.name}']=h
        rows+=a
        positions+=b
    assert (rows,positions)==(27726,9580) and list(map(len,points))==d['original_witness_records_by_track']==[254,45]
    assert sha==d['original_witness_artifact_sha256'] and len(sha)==295
    for n in NAMES:
        x=proof['certificates'][n]
        assert x['seed_original_centers']==sorted(lines[n][t]['ids'][i] for t,K in enumerate(seeds[n]) for i in K)
        assert x['remaining']==0 and x['certified_minimum_exchanges_if_reachable']==4
        assert x['original_count']==x['excluded_three_exchange_designs']==433680625
    old=root/'round-107'
    u=audited_parent(old,R107_SHA)
    assert digest(old/'verification.json')==d['R107_verification_sha256'] and u['midpoint_radius_exact_nm']==d['query_exact_nm']
    bounds=u['comparison']['fixed_count_signed_envelope']['bounds']
    alloc={n:[p for p in bounds if p['certificate']==n] for n in NAMES}
    fixed=max(decode(r['upper_exact_nm']) for r in bounds if r['allocation']==[27,24])
    assert encode_step(fixed)==d['inherited_fixed_upper_exact_nm']
    return cert,lines,seeds,points,registry,alloc,fixed


def independent_matrix(lines, retained, assignments, extra):
    norm=sum(l['zero'] for l in lines)
    pos=len(assignments)
    select=range(pos)
    proto=[{j:ONE for j in select}]
    lower,upper=[ONE],[ONE]
    bounds=[(ZERO,ONE)]*pos
    c=[ZERO]*pos
    kinds=[1]*pos
    details=[]

    def row(a,l=-np.inf,h=np.inf):
        proto.append(a)
        lower.append(l)
        upper.append(h)

    for t,z in enumerate(lines):
        tcoord,w=z['t'],z['w']
        term=signed_rows(tcoord)
        caps=[4*x*(1-x) for x in tcoord]
        edge=z['zero']/norm
        lam=range(pos,pos+len(term))
        slack=range(lam.stop,lam.stop+len(w))
        keep=range(slack.stop,slack.stop+len(w)-2)
        value_columns=range(lam.start,keep.start)
        bounds += [(ZERO,edge)]*len(value_columns)+[(ZERO,ONE)]*len(keep)
        c += [ONE]*len(value_columns)+[ZERO]*len(keep)
        kinds += [0]*len(value_columns)+[1]*len(keep)
        pos=keep.stop
        for i in range(len(w)):
            constant=-w[i]*caps[i]/norm
            for sign in (-1,1):
                A={col:sign*caps[i]*g.get(i,ZERO)/b for col,(g,b,_) in zip(lam,term,strict=True)}
                row({**A,slack[i]:-ONE},h=sign*constant)
        for j,col in enumerate(keep):
            A={v:ONE for v,(_,_,i) in zip(lam,term,strict=True) if i==j}
            assert len(A)==2
            row({**A,col:-edge},h=ZERO)
        val={i:ONE for i in value_columns}
        row(val,h=edge)
        row({**val,**{j:-z['floor'][a[t]]/norm for j,a in enumerate(assignments)}},l=ZERO)
        row({**dict.fromkeys(keep,ONE),**{j:-a[t] for j,a in enumerate(assignments)}},l=ZERO,h=ZERO)
        details.append((value_columns,keep,edge))

    h=(pos,pos+1)
    for t,(v,_,u) in enumerate(details):
        bounds.append((ZERO,u))
        row({h[t]:ONE,**{i:-ONE for i in v}},ZERO,ZERO)
    kinds += [0,0]
    c += [ZERO,ZERO]
    row({details[t][1][i-1]:ONE for t,K in enumerate(retained) for i in K},h=47)
    for t,block in enumerate(extra):
        for clause in block:
            s=decode(clause['score_exact'])/norm
            row({h[t]:ONE,**{details[t][1][i-1]:s for i in clause['local_centers']}},l=s)
    values,columns,pointer=[],[],[0]
    for a in proto:
        for k,x in sorted(a.items()):
            if x:
                columns.append(k)
                values.append(float(x))
        pointer.append(len(values))
    A=csr_matrix((values,columns,pointer),shape=(len(proto),pos+2))
    S=sha256()
    for x,kind in ((A.shape,'<i8'),(A.indptr,'<i8'),(A.indices,'<i8'),(A.data,'<f8'),
                   (lower,'<f8'),(upper,'<f8'),(c,'<f8'),(kinds,'<i8')):
        S.update(np.asarray(x,dtype=kind).tobytes())
    cap=sha256(np.asarray(list(zip(*bounds,strict=True)),dtype='<f8').tobytes()).hexdigest()
    return {'shape':list(A.shape),'nonzeros':A.nnz,'matrix_sha256':S.hexdigest(),
            'variable_bounds_sha256':cap,'normalizer_exact':encode_step(norm)}


def verify_models(run,d,lines,seeds,points,allocs,files):
    q=decode(d['query_exact_nm'])
    records=[]
    keep={}
    proof_counts={}
    for n in NAMES:
        f=run/d['inequality_proofs'][n]['file']
        assert f.name==f'{n}-witness-inequalities.json'
        assert digest(f)==d['inequality_proofs'][n]['sha256']
        files[f.name]=digest(f)
        detail=read_json(f)
        assert detail['all_allocation_certificates']==allocs[n]
        assert sorted(tuple(r['allocation']) for r in allocs[n])==[(k,51-k) for k in range(2,52)]
        opt=sorted(tuple(r['allocation']) for r in allocs[n] if decode(r['upper_exact_nm'])>=q)
        assert len(opt)==(19 if n==NAMES[0] else 16) and [list(x) for x in opt]==detail['allocations']
        keep[n]=opt
        original=lines[n]
        assert detail['seed_original_centers']==[sorted(z['ids'][i] for i in K) for z,K in zip(original,seeds[n],strict=True)]
        floors=[min(z['floor'][a[t]] for a in opt) for t,z in enumerate(original)]
        assert exact(floors)==detail['track_floor_minimum_exact']
        cuts=[]
        for t,z in enumerate(original):
            mapping={i:k for k,i in enumerate(z['ids'])}
            scored=raw_scores(z,points[t],t)
            rows=[]
            for V,(s,p) in scored.items():
                if s>floors[t]:
                    rows.append((frozenset(mapping[i] for i in V),s,p))
            rows.sort(key=lambda x:(len(x[0]),sorted(x[0])))
            chosen=[]
            for V,s,p in rows:
                if not any(W<=V and a>=s for W,a,_ in chosen):
                    chosen.append((V,s,p))
            assert all(any(W<=V and a>=s for W,a,_ in chosen) for V,s,_ in rows)
            packet=[{'original_centers':sorted(z['ids'][i] for i in V),'local_centers':sorted(V),
                     'score_exact':encode_step(s),'source':p} for V,s,p in chosen]
            cuts.append(packet)
        assert detail['certificate']==n and detail['track_witness_inequalities']==cuts
        assert list(map(len,cuts))==d['inequality_proofs'][n]['inequality_counts']
        proof_counts[n]=list(map(len,cuts))
        for method,x in zip(METHODS,(([],[]),cuts),strict=True):
            spec=independent_matrix(original,seeds[n],opt,x)
            assert spec['normalizer_exact']==detail['normalizer_exact']
            records.append((n,method,opt,spec))
    p=run/d['query_plan']['file']
    h=digest(p)
    assert p.name=='query-plan.json' and h==d['query_plan']['sha256']
    files[p.name]=h
    plan=[{'ordinal':i,'certificate':n,'method':m,'allocations':[list(x) for x in a],
           **{k:spec[k] for k in ('shape','nonzeros','matrix_sha256','variable_bounds_sha256')}}
          for i,(n,m,a,spec) in enumerate(records,1)]
    assert read_json(p)=={'query_exact_nm':d['query_exact_nm'],'mip_seconds':16.,'support_LP_seconds':4.,
                          'minimum_exchanges':4,'inequality_proofs':d['inequality_proofs'],'jobs':plan}
    assert [x['shape'] for x in plan]==[[324,641],[548,641],[324,638],[534,638]]
    return plan,records,proof_counts


def check_candidates(run,d,plan,models,lines,seeds,registry,cert,T,files):
    results=[]
    rows,positions=0,0
    support_files=set()
    for e,row,(_,_,A,spec) in zip(d['candidate_solves'],plan,models,strict=True):
        f=run/e['file']
        name,mode=row['certificate'],row['method']
        h=digest(f)
        assert f.name==f'design-{row["ordinal"]}-proof.json' and h==e['sha256']
        files[f.name]=h
        a=read_json(f)
        assert all(a[k]==e[k]==v for k,v in row.items())
        diag=a['MIP_diagnostic']
        assert all(diag[k]==v for k,v in spec.items()) and diag['time_limit']==16.
        assert diag['status']==e['status']==1 and 'Time limit' in diag['message'] and 0<diag['elapsed_seconds']<=d['wall_seconds']
        assert 0<diag['normalized_mip_dual_bound']<=diag['normalized_incumbent']
        candidate=a['candidate']
        layout=list(map(frozenset,candidate['kept_local']))
        allocation=tuple(map(len,layout))
        assert allocation==A[candidate['selected_selector']]==tuple(candidate['allocated_chords']) and sum(allocation)==51
        nmatch=sum(len(K&S) for K,S in zip(layout,seeds[name],strict=True))
        assert nmatch==candidate['retained_seed_centers']<=47 and 51-nmatch==candidate['actual_exchange_distance']
        L,U=ZERO,ZERO
        for t,(K,line,r) in enumerate(zip(layout,lines[name],candidate['tracks'],strict=True)):
            assert all(0<i<len(line['ids'])-1 for i in K) and r['track']==t
            centers=sorted(line['ids'][i] for i in K)
            assert r['centers']==centers and all(J!=K for J,_,_ in registry[name][t])
            path=run/r['file']
            assert path.name==f'actual-support-{row["ordinal"]}-{t}.json' and digest(path)==r['sha256']
            support_files.add(path.name)
            files[path.name]=r['sha256']
            p=read_json(path)
            assert [p[k] for k in ('certificate','track','centers','original_reference_indices')]==[name,t,centers,line['ids']]
            assert 0<p['elapsed_seconds']<=d['wall_seconds'] and p['support']['solver_status']==r['solver_status']==0
            (W,l,u),_,m,k=support_read(line,centers,p['support'])
            assert W==K and (m,k)==(p['signed_rows_replayed'],p['positions_replayed'])
            l=max(l,line['floor'][len(K)])
            assert r['support_interval_exact']==exact((l,u))
            L+=l
            U+=u
            rows+=m
            positions+=k
        assert exact((L,U))==candidate['support_interval_exact'] and U>=L>T[name]
        c=cert[name]
        bounds=[c['margin']/(c['extra']+x/c['norm']) for x in (U,L)]
        assert candidate['radius_interval_exact_nm']==e['candidate_radius_interval_exact_nm']==exact(bounds)
        assert candidate['classification_at_query']==e['candidate_classification']=='excluded' and candidate['valid_at_fixed_budget']
        results.append({'certificate':name,'method':mode,'slot':row['ordinal'],'allocation':list(allocation),
                        'actual_exchange_distance':51-nmatch,'radius_interval_exact_nm':exact(bounds),
                        'loss_threshold_gap_exact':encode_step(L-T[name]),'support_files':[r['file'] for r in candidate['tracks']],
                        'chosen_original_centers':[r['centers'] for r in candidate['tracks']]})
    assert len(support_files)==d['distinct_new_actual_support_LPs']==8 and d['all_slots_attempted']
    return results,rows,positions


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    job,state=[read_json(run/k) for k in ('job.json','status.json')]
    core=Path(__file__).resolve().parent
    assert (state['pid'],state['identity'],state['return_code'])==(14243,'10416547',0)
    p=Path(state['program'])
    assert p==core/'p95_reference_global_witness_search.py' and str(p)==job['program']
    assert job['args']==[str(run.parent/'round-114')]
    assert digest(p)==d['program_sha256'] and digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k not in ('analysis_status','wall_seconds','checkpoint_sha256')}
    assert d['analysis_status']==d['stage']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['per_MIP_seconds'],d['per_LP_seconds'],d['reserve_seconds'])==(16,4,16)
    assert (d['selected_total_chords'],d['original_allocation_count'],d['minimum_exchange_distance'])==(51,50,4)
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    controls(d['controls'])
    c,lines,seeds,points,registry,alloc,fixed=sources(run,d)
    q=decode(d['query_exact_nm'])
    T={n:x['norm']*(x['margin']/q-x['extra']) for n,x in c.items()}
    assert all(v>0 for v in T.values()) and d['strict_loss_thresholds_exact']=={n:encode_step(v) for n,v in T.items()}
    proof={}
    plan,models,counts=verify_models(run,d,lines,seeds,points,alloc,proof)
    outcomes,rows,positions=check_candidates(run,d,plan,models,lines,seeds,registry,c,T,proof)
    prior=[decode(v) for v in d['inherited_pooled_interval_exact_nm']]
    method_max={m:max([prior[0],*[decode(r['radius_interval_exact_nm'][0]) for r in outcomes if r['method']==m]]) for m in METHODS}
    endpoint=max(method_max.values())
    assert endpoint==prior[0] and d['pooled_interval_exact_nm']==exact(prior)
    assert d['best_reachable_by_method_exact_nm']=={m:encode_step(v) for m,v in method_max.items()}
    assert d['witness_method_strictly_improves_certified_lower']==(method_max[METHODS[1]]>method_max[METHODS[0]])
    assert d['certified_attained_original_query']==(endpoint>=q) and d['certified_strict_reallocation_gain']==(endpoint>fixed)
    assert read_json(run/'run.log')=={'status':'completed','query_attained':False,'slots':4,'interval_nm':d['pooled_interval_nm']}
    assert set(proof)=={p.name for p in run.glob('design-*-proof.json')}|{p.name for p in run.glob('actual-support-*.json')}|{p.name for p in run.glob('*witness-inequalities.json')}|{'query-plan.json'}
    register=run/'verified-actual-layouts.json'
    atomic_json(register,{'R115_result_sha256':RESULT_SHA,'query_exact_nm':d['query_exact_nm'],
                          'selected_total_chords':51,'strictly_excluded_at_query':outcomes})
    proof[register.name]=digest(register)
    acquired=verify_acquisition_units(run.parent)
    assert acquired['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert acquired['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'verification_status':'completed','result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proof,'proof_artifacts':len(proof),
            'replayed_witness_records':299,'replayed_inequality_counts':counts,'replayed_actual_LPs':8,
            'replayed_actual_signed_rows':rows,'replayed_actual_original_positions':positions,'MIP_time_limits':4,
            'replayed_candidate_intervals_nm':[{'certificate':r['certificate'],'method':r['method'],
                'allocation':r['allocation'],'radius_interval_nm':list(map(float,map(decode,r['radius_interval_exact_nm'])))} for r in outcomes],
            'pooled_interval_nm':d['pooled_interval_nm'],
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            **acquired}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    v=verify(a.run.resolve(),a.raw)
    atomic_json(a.output,v)
    print(json.dumps({k:r for k,r in v.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
