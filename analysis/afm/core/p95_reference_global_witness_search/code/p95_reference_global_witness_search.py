"""Search the remaining 51-chord domain with verified track witness inequalities."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import Bounds
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_pooled_design_witness import build_model, solve
from p95_reference_three_exchange_projection import original_evidence
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import NAMES, R107_SHA
from verify_reference_three_exchange_projection import RESULT_SHA as R114_SHA
from verify_reference_three_exchange_witness_cuts import RESULT_SHA as R113_SHA
from verify_reference_two_exchange_superdesign import profile, support_read


METHODS=('shared_support_dual','shared_support_dual_with_witnesses')
MIP_SECONDS, TOTAL_SECONDS, RESERVE = 16., 120., 16.
ZERO=Fraction(0)


def exact(values):
    return list(map(encode_step,values))


def read_sources(parent, recent):
    root=parent.parent
    v114=read_json(parent/'verification.json')
    receipt=read_json(parent/'archive_receipt.json')
    path=parent/'verified-three-exchange-closure.json'
    closure_sha=digest(path)
    assert closure_sha==receipt['closure_sha256']==v114['proof_files_sha256'][path.name]
    closure=read_json(path)
    assert closure['R114_result_sha256']==R114_SHA and closure['query_exact_nm']==recent['query_exact_nm']
    assert closure['selected_total_chords']==51
    p113=root/'round-113'
    prior=audited_parent(p113,R113_SHA)
    cert,tracks,seeds,points,registry,_,sha,_,_=original_evidence(p113,prior)
    assert recent['inherited_pooled_interval_exact_nm']==prior['pooled_interval_exact_nm']
    assert recent['original_readouts']==prior['original_readouts'] and recent['target_P95_exact_nm']==prior['target_P95_exact_nm']
    assert recent['original_reference_indices']==prior['original_reference_indices']
    rows,positions=0,0
    for entry in recent['new_supports']:
        f=parent/entry['file']
        h=digest(f)
        assert h==entry['sha256']==v114['proof_files_sha256'][f.name]
        a=read_json(f)
        n,t=a['certificate'],a['track']
        line=tracks[n][t]
        assert line['ids']==a['original_reference_indices'] and a['support']['solver_status']==0
        item,u,r,m=support_read(line,a['centers'],a['support'])
        assert exact(item[1:])==entry['bounds_exact'] and (r,m)==(a['signed_rows_replayed'],a['positions_replayed'])
        source=f'{parent.name}/{f.name}'
        sha[source]=h
        points[t][source]=u
        registry[n][t].append(item)
        rows+=r
        positions+=m
    assert (rows,positions)==(v114['verified_new_original_signed_rows'],v114['verified_new_positions'])==(27726,9580)
    assert len(recent['new_supports'])==176 and sum(map(len,points))==299
    for n in NAMES:
        C=closure['certificates'][n]
        assert C['certified_minimum_exchanges_if_reachable']==4 and C['remaining']==0
        assert C['original_count']==C['excluded_three_exchange_designs']==433680625
        seed=sorted(l['ids'][i] for l,K in zip(tracks[n],seeds[n],strict=True) for i in K)
        assert C['seed_original_centers']==seed and len(seed)==51
    p107=root/'round-107'
    old=audited_parent(p107,R107_SHA)
    assert recent['query_exact_nm']==old['midpoint_radius_exact_nm']
    blocks=old['comparison']['fixed_count_signed_envelope']['bounds']
    q=decode(recent['query_exact_nm'])
    rows_by_cert={n:[r for r in blocks if r['certificate']==n] for n in NAMES}
    full=[(i,51-i) for i in range(2,52)]
    for v in rows_by_cert.values():
        assert sorted(tuple(r['allocation']) for r in v)==full
    choices={n:sorted(tuple(r['allocation']) for r in v if decode(r['upper_exact_nm'])>=q) for n,v in rows_by_cert.items()}
    assert list(map(len,choices.values()))==[19,16]
    upper=max(decode(r['upper_exact_nm']) for r in blocks if r['allocation']==[27,24])
    return {'certificates':cert,'tracks':tracks,'seeds':seeds,'vectors':points,'registry':registry,
            'witness_files_sha256':sha,'allocations':choices,'all_allocation_certificates':rows_by_cert,
            'fixed_upper':upper,'R114_closure_sha256':closure_sha,
            'R107_verification_sha256':digest(p107/'verification.json')}


def witness_cuts(line, points, floor):
    record={}
    for source,u in points.items():
        bad,value=profile(line,u)
        if value<=floor:
            continue
        key=tuple(sorted(bad))
        if key not in record or value>record[key][0]:
            record[key]=value,source
    selected=[]
    for J,(L,source) in sorted(record.items(),key=lambda e:(len(e[0]),e[0])):
        bad=frozenset(J)
        if any(K<=bad and W>=L for K,W,_ in selected):
            continue
        selected.append((bad,L,source))
    return selected


def controls():
    F=Fraction
    line={'t':[ZERO,F(3,8),F(5,8),F(1)],'w':[ZERO,F(1),F(-1),ZERO]}
    points={'left':[ZERO,F(3,16),F(15,16),ZERO],
            'right':[ZERO,-F(15,16),-F(3,16),ZERO],
            'full':[ZERO,-F(15,64),F(15,64),ZERO],
            'none':[ZERO,-F(1,2),F(1,2),ZERO]}
    saved=witness_cuts(line,points,F(15,32))
    assert [(V,x) for V,x,_ in saved]==[(frozenset({1}),F(3,4)),(frozenset({2}),F(3,4)),(frozenset({1,2}),F(1))]
    values=[]
    passed=[]
    for W in (frozenset(),frozenset({1}),frozenset({2}),frozenset({1,2})):
        L=max([F(15,32),*[x*(1-len(V&W)) for V,x,_ in saved]])
        values.append(L)
        passed.append(L<=F(5,8))
    assert values==[F(1),F(3,4),F(3,4),F(15,32)] and passed==[False,False,False,True]
    return {'selected_support_exact':exact(values),'test_threshold_exact':encode_step(F(5,8)),
            'threshold_compatible':passed,'equality_at_full_support':values[-1]<=F(15,32)}


def augment_model(base, lines, seed, cuts):
    matrix=base['matrix']
    h=[matrix.shape[1]+i for i in (0,1)]
    scale=base['normalizer']
    rows,lower,upper=[],[],[]

    def append(row,lo,hi):
        rows.append(row)
        lower.append(float(lo))
        upper.append(float(hi))

    keep=[z['kept'] for z in base['columns']]
    for t, c in enumerate(base['columns']):
        # The original objective columns are the nonnegative support multipliers and box residuals.
        loss=range(c['support'].start,c['kept'].start)
        assert np.all(base['objective'][list(loss)]==1)
        append({h[t]:1,**{j:-1 for j in loss}},0,0)
    append({keep[t][j-1]:1 for t,W in enumerate(seed) for j in sorted(W)},-np.inf,47)
    for t,B in enumerate(cuts):
        for V,v,_ in B:
            f=v/scale
            append({h[t]:1,**{keep[t][j-1]:f for j in V}},f,np.inf)
    ij=[(i,j,float(a)) for i,B in enumerate(rows) for j,a in sorted(B.items()) if a]
    i,j,data=zip(*ij,strict=True)
    add=coo_matrix((data,(i,j)),shape=(len(rows),matrix.shape[1]+2)).tocsr()
    original=hstack((matrix,csr_matrix((matrix.shape[0],2))),format='csr')
    A=vstack((original,add),format='csr')
    b=np.r_[base['lhs'],lower]
    d=np.r_[base['rhs'],upper]
    xlo=np.r_[base['bounds'].lb,0.,0.]
    xhi=np.r_[base['bounds'].ub,*[float(z['zero']/scale) for z in lines]]
    cost=np.r_[base['objective'],0.,0.]
    flags=np.r_[base['integrality'],0,0]
    checksum=sha256()
    for z,kind in ((A.shape,'<i8'),(A.indptr,'<i8'),(A.indices,'<i8'),(A.data,'<f8'),
                   (b,'<f8'),(d,'<f8'),(cost,'<f8'),(flags,'<i8')):
        checksum.update(np.asarray(z,dtype=kind).tobytes())
    return {**base,'matrix':A,'lhs':b,'rhs':d,'bounds':Bounds(xlo,xhi),'objective':cost,'integrality':flags,
            'matrix_sha256':checksum.hexdigest(),
            'variable_bounds_sha256':sha256(np.vstack((xlo,xhi)).astype('<f8').tobytes()).hexdigest()}


def freeze(evidence, out, query):
    jobs=[]
    report={}
    for name in NAMES:
        lines=evidence['tracks'][name]
        seed=evidence['seeds'][name]
        choices=evidence['allocations'][name]
        floors=[min(z['floor'][pair[t]] for pair in choices) for t,z in enumerate(lines)]
        cuts=[witness_cuts(line,v,f) for line,v,f in zip(lines,evidence['vectors'],floors,strict=True)]
        ranked=[ [{'original_centers':sorted(z['ids'][j] for j in J),'local_centers':sorted(J),
                   'score_exact':encode_step(L),'source':p} for J,L,p in span] for z,span in zip(lines,cuts,strict=True)]
        raw=build_model(lines,choices,None)
        cert_rows=evidence['all_allocation_certificates'][name]
        path=out/f'{name}-witness-inequalities.json'
        atomic_json(path,{'certificate':name,'seed_original_centers':[sorted(z['ids'][i] for i in W)
             for z,W in zip(lines,seed,strict=True)],'allocations':choices,'all_allocation_certificates':cert_rows,
             'track_floor_minimum_exact':exact(floors),'normalizer_exact':encode_step(raw['normalizer']),
             'track_witness_inequalities':ranked})
        models=[augment_model(raw,lines,seed,v) for v in (([],[]),cuts)]
        assert models[1]['matrix'].shape[0]-models[0]['matrix'].shape[0]==sum(map(len,cuts))
        assert models[0]['variable_bounds_sha256']==models[1]['variable_bounds_sha256']
        report[name]={'file':path.name,'sha256':digest(path),'inequality_counts':list(map(len,cuts))}
        for m, model in zip(METHODS,models,strict=True):
            jobs.append((name,m,choices,model))
    plan=[{'ordinal':i,'certificate':n,'method':m,'allocations':a,'shape':list(z['matrix'].shape),
           'nonzeros':int(z['matrix'].nnz),'matrix_sha256':z['matrix_sha256'],
           'variable_bounds_sha256':z['variable_bounds_sha256']} for i,(n,m,a,z) in enumerate(jobs,1)]
    path=out/'query-plan.json'
    atomic_json(path,{'query_exact_nm':encode_step(query),'mip_seconds':MIP_SECONDS,'support_LP_seconds':LP_SECONDS,
                      'minimum_exchanges':4,'inequality_proofs':report,'jobs':plan})
    return jobs,plan,report,{'file':path.name,'sha256':digest(path)}


def certify_pick(name, pick, evidence, threshold, output, fresh, slot):
    tracks=evidence['tracks'][name]
    seed=evidence['seeds'][name]
    raw=evidence['registry'][name]
    choice=list(map(frozenset,pick['kept_local']))
    assert tuple(map(len,choice)) in evidence['allocations'][name] and sum(map(len,choice))==51
    retained=sum(len(K&S) for K,S in zip(choice,seed,strict=True))
    assert retained<=47
    results=[]
    for t,(line,K,archive) in enumerate(zip(tracks,choice,raw,strict=True)):
        assert all(0<j<len(line['ids'])-1 for j in K)
        coords=sorted(line['ids'][i] for i in K)
        key=(name,t,K)
        earlier=[(l,r) for C,l,r in archive if C==K]
        if earlier:
            a,b=max(l for l,_ in earlier),min(r for _,r in earlier)
            proof={'reused_archived_intervals':[exact(x) for x in earlier]}
        elif key in fresh:
            a,b,proof=fresh[key]
        else:
            begin=time.monotonic()
            _,_,W=support(line['t'],line['w'],K,line['base'],line['zero'])
            elapsed=time.monotonic()-begin
            (C,a,b),_,r,pos=support_read(line,coords,W)
            assert C==K
            file=output/f'actual-support-{slot}-{t}.json'
            atomic_json(file,{'certificate':name,'track':t,'original_reference_indices':line['ids'],'centers':coords,
                'support':W,'elapsed_seconds':elapsed,'signed_rows_replayed':r,'positions_replayed':pos})
            proof={'file':file.name,'sha256':digest(file),'solver_status':W['solver_status']}
            fresh[key]=(a,b,proof)
        a=max(a,line['floor'][len(K)])
        assert ZERO<a<=b
        results.append({'track':t,'centers':coords,'support_interval_exact':exact((a,b)),**proof})
    L,U=map(sum,zip(*(tuple(map(decode,x['support_interval_exact'])) for x in results),strict=True))
    cert=evidence['certificates']
    return {**pick,'retained_seed_centers':retained,'actual_exchange_distance':51-retained,'support_interval_exact':exact((L,U)),
            'radius_interval_exact_nm':exact(tolerance(cert[name],x) for x in (U,L)),
            'classification_at_query':'attained' if U<=threshold else 'excluded' if L>threshold else 'unresolved',
            'valid_at_fixed_budget':True,'tracks':results}


def main():
    started=time.monotonic()
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    parent,output=args.parent.resolve(),args.output.resolve()
    recent=audited_parent(parent,R114_SHA)
    here=Path(__file__).resolve().parent
    (output/'protocol.md').write_bytes((here/'protocol.md').read_bytes())
    query=decode(recent['query_exact_nm'])
    prior=list(map(decode,recent['inherited_pooled_interval_exact_nm']))
    state={'R114_result_sha256':R114_SHA,'R114_verification_sha256':digest(parent/'verification.json'),
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(here/'protocol.md'),
           'theory_sha256':digest(here/'theory.md'),'query_exact_nm':recent['query_exact_nm'],
           'target_P95_exact_nm':recent['target_P95_exact_nm'],'original_readouts':recent['original_readouts'],
           'original_reference_indices':recent['original_reference_indices'],'minimum_exchange_distance':4,
           'original_allocation_count':50,'selected_total_chords':51,'per_MIP_seconds':MIP_SECONDS,
           'per_LP_seconds':LP_SECONDS,'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,'controls':controls(),
           'inherited_pooled_interval_exact_nm':exact(prior),'new_real_acquisitions':0,'new_independent_calibrations':0,
           'new_simulated_acquisitions':0,'raw_rasters_rescored':0,'registered_R39_acquisitions':recent['registered_R39_acquisitions'],
           'prior_R55_replay_ids':recent['prior_R55_replay_ids']}
    cp=output/'checkpoint.json'

    def save(stage,**extra):
        state.update(extra,stage=stage)
        atomic_json(cp,state)

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        e=read_sources(parent,recent)
        threshold={n:c['norm']*(c['margin']/query-c['extra']) for n,c in e['certificates'].items()}
        assert all(v>0 for v in threshold.values())
        save('original_sources_replayed',raw_data_sha256=RAW_SHA,R114_closure_sha256=e['R114_closure_sha256'],
             R107_verification_sha256=e['R107_verification_sha256'],original_witness_artifact_sha256=e['witness_files_sha256'],
             original_witness_records_by_track=list(map(len,e['vectors'])),inherited_fixed_upper_exact_nm=encode_step(e['fixed_upper']),
             strict_loss_thresholds_exact={n:encode_step(T) for n,T in threshold.items()})
        tasks,plan,proofs,file=freeze(e,output,query)
        save('planned',query_plan=file,inequality_proofs=proofs)
        tested=[]
        fresh={}
        elapsed_budget=False
        for (name,method,choices,z),row in zip(tasks,plan,strict=True):
            if time.monotonic()-started+MIP_SECONDS+2*LP_SECONDS+RESERVE>TOTAL_SECONDS:
                elapsed_budget=True
                break
            pick,diag=solve(z,choices,None,MIP_SECONDS)
            candidate=certify_pick(name,pick,e,threshold[name],output,fresh,row['ordinal']) if pick is not None else None
            f=output/f'design-{row["ordinal"]}-proof.json'
            atomic_json(f,{**row,'MIP_diagnostic':diag,'candidate':candidate})
            tested.append({**row,'file':f.name,'sha256':digest(f),'status':diag['status'],
                           'candidate_classification':None if candidate is None else candidate['classification_at_query'],
                           'candidate_radius_interval_exact_nm':None if candidate is None else candidate['radius_interval_exact_nm']})
            save('per_design_completion',candidate_solves=tested,distinct_new_actual_support_LPs=len(fresh))
        ends={m:max([prior[0],*[decode(z['candidate_radius_interval_exact_nm'][0]) for z in tested
                         if z['method']==m and z['candidate_radius_interval_exact_nm'] is not None]]) for m in METHODS}
        value=max(ends.values())
        assert prior[0]<=value<=prior[1]
        save('matched_time_limit' if elapsed_budget else 'completed',candidate_solves=tested,
             distinct_new_actual_support_LPs=len(fresh),all_slots_attempted=len(tested)==4,
             pooled_interval_exact_nm=exact((value,prior[1])),pooled_interval_nm=list(map(float,(value,prior[1]))),
             best_reachable_by_method_exact_nm={m:encode_step(v) for m,v in ends.items()},
             certified_attained_original_query=value>=query,certified_strict_reallocation_gain=value>e['fixed_upper'],
             witness_method_strictly_improves_certified_lower=ends[METHODS[1]]>ends[METHODS[0]])
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=state['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':state['stage'],'wall_seconds':time.monotonic()-started,'checkpoint_sha256':digest(cp)}
    atomic_json(output/'results.json',result)
    print(json.dumps({'status':result['analysis_status'], 'query_attained':result.get('certified_attained_original_query'),
                      'slots':len(result.get('candidate_solves',[])), 'interval_nm':result.get('pooled_interval_nm')}))


if __name__=='__main__':
    main()
