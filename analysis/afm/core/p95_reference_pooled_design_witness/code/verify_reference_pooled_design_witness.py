"""Replay R108 without running its mixed-integer or support optimizers."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_reference_pooled_budget import original_design
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import ANCHORS, RAW_SHA, audited_parent, read_json
from verify_reference_half_chord_budget import verify_track
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA, source_tracks
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA


RESULT_SHA = 'ebeca37b59121e2541e3fad027fbdfcf11f4cfe2a844706be7452bc304ce32c8'
METHODS = ('fixed_allocation','pooled_allocation')
R107_METHOD = 'fixed_count_signed_envelope'
ZERO,ONE = Fraction(0), Fraction(1)
FIXED = (27,24)


def signed_rows(x):
    d = [v-u for u,v in zip(x[:-1],x[1:],strict=True)]
    e = [({j:-ONE,j+1:ONE},4*h,None) for j,h in enumerate(d)]
    f = [({j-1:r/(l+r),j:-ONE,j+1:l/(l+r)},4*l*r,j-1)
         for j,(l,r) in enumerate(zip(d[:-1],d[1:],strict=True),1)]
    return [({j:s*a for j,a in row.items()},cap,gate) for row,cap,gate in [*e,*f] for s in (1,-1)]


def independent_model(lines,allocations,fixed):
    """Assemble the original dual with an explicit sparse row dictionary."""
    scale = sum(line['zero'] for line in lines)
    nsel = len(allocations)
    pos = nsel
    low=[ONE if a==fixed else ZERO for a in allocations]
    high=[ONE if fixed is None or a==fixed else ZERO for a in allocations]
    c=[ZERO]*nsel
    integral=[1]*nsel
    A=[dict.fromkeys(range(nsel),ONE)]
    lhs=[ONE]
    rhs=[ONE]
    for tag,line in enumerate(lines):
        t,w = line['t'],line['w']
        n=len(t)
        U=line['zero']/scale
        F=[4*y*(1-y) for y in t]
        constrained=signed_rows(t)
        lambdas=list(range(pos,pos+len(constrained)))
        residual=list(range(pos+len(constrained),pos+len(constrained)+n))
        chosen=list(range(residual[-1]+1,residual[-1]+1+n-2))
        pos=chosen[-1]+1
        nt=len(lambdas)+n
        low += [ZERO]*(nt+n-2)
        high += [U]*nt+[ONE]*(n-2)
        c += [ONE]*nt+[ZERO]*(n-2)
        integral += [0]*nt+[1]*(n-2)
        for j in range(n):
            target=-w[j]*F[j]/scale
            for sign in (-1,1):
                E={k:sign*F[j]*a.get(j,ZERO)/cap for k,(a,cap,_) in zip(lambdas,constrained,strict=True)}
                E[residual[j]]=-ONE
                A.append(E)
                lhs.append(-np.inf)
                rhs.append(sign*target)
        for j,k in enumerate(chosen):
            E={i:ONE for i,(_,_,site) in zip(lambdas,constrained,strict=True) if site==j}
            assert len(E)==2
            E[k]=-U
            A.append(E)
            lhs.append(-np.inf)
            rhs.append(ZERO)
        loss=dict.fromkeys([*lambdas,*residual],ONE)
        A.append(loss)
        lhs.append(-np.inf)
        rhs.append(U)
        A.append({**loss,**{k:-line['floor'][a[tag]]/scale for k,a in enumerate(allocations)}})
        lhs.append(ZERO)
        rhs.append(np.inf)
        A.append({**dict.fromkeys(chosen,ONE),**{k:-a[tag] for k,a in enumerate(allocations)}})
        lhs.append(ZERO)
        rhs.append(ZERO)
    data,columns,boundaries=[],[],[0]
    for E in A:
        for j,a in sorted(E.items()):
            if a:
                data.append(float(a))
                columns.append(j)
        boundaries.append(len(columns))
    q=csr_matrix((data,columns,boundaries),shape=(len(A),pos))
    H=sha256()
    for z,kind in ((q.shape,'<i8'),(q.indptr,'<i8'),(q.indices,'<i8'),(q.data,'<f8'),(lhs,'<f8'),
                   (rhs,'<f8'),(c,'<f8'),(integral,'<i8')):
        H.update(np.asarray(z,dtype=kind).tobytes())
    digest_bounds=sha256(np.asarray([low,high],dtype='<f8').tobytes()).hexdigest()
    return dict(shape=list(q.shape),nonzeros=len(data),matrix_sha256=H.hexdigest(),
                variable_bounds_sha256=digest_bounds,normalizer_exact=encode_step(scale))


def controls(d):
    t=(ZERO,Fraction(3,8),Fraction(5,8),ONE)
    base=(ZERO,-Fraction(15,64),Fraction(15,64),ZERO)
    feasible=[(ZERO,-Fraction(1,2),Fraction(1,2),ZERO),(ZERO,Fraction(3,16),Fraction(15,16),ZERO),base]
    known=(ONE,Fraction(3,4),Fraction(15,32))
    plans=[(),(0,),(0,1)]
    for record,K,truth in zip(feasible,plans,known,strict=True):
        assert record[2]-record[1]==truth
        assert all(abs(v)<=4*x*(1-x) for v,x in zip(record,t,strict=True))
        for g,b,j in signed_rows(t):
            if j is None or j in K:
                assert sum(a*record[i] for i,a in g.items())<=b
    # The central first difference gives the unconditional upper bound 1. The
    # left chord and the right point cap imply 3/4, and summing both chords gives 15/32.
    assert 4*(t[2]-t[1])==known[0]
    assert Fraction(2,5)*Fraction(15,16)+Fraction(3,8)==known[1]
    assert Fraction(3,4)/Fraction(8,5)==known[2]
    tracks=[{'t':t,'w':[0,s,-s,0],'zero':s,'floor':[s*z for z in known]} for s in (ONE,2*ONE)]
    allowed=[(0,2),(1,1),(2,0)]
    totals={a:known[a[0]]+2*known[a[1]] for a in allowed}
    assert d['all_budget_losses_exact']==[{'allocation':list(a),'loss_exact':encode_step(totals[a])} for a in allowed]
    for method,restrict in zip(METHODS,((1,1),None),strict=True):
        record=d['controls'][method]
        a=tuple(record['chosen_allocation'])
        assert a==((1,1) if restrict else (0,2))
        loss=decode(record['known_loss_exact'])
        assert loss==totals[a]==(Fraction(9,4) if restrict else Fraction(31,16))
        assert list(map(decode,record['support_interval_exact']))==[loss,loss]
        assert list(map(len,record['chosen_original_centers']))==list(a)
        sha=independent_model(tracks,allowed,restrict)
        assert record['matrix_sha256']==sha['matrix_sha256'] and record['trial_bounds_sha256']==sha['variable_bounds_sha256']


def provenance(root,d,r107):
    p106=root/'round-106'
    r106=audited_parent(p106,R106_SHA)
    _,cert=source_tracks(r106,root/'round-105',root)
    assert d['original_reference_indices']==r106['original_reference_indices']==r107['original_reference_indices']
    assert d['target_P95_exact_nm']==r106['target_P95_exact_nm']==r107['target_P95_exact_nm']
    s={'target_P95_exact_nm':d['target_P95_exact_nm']}
    raw,slope,full,profiles=original_design(root/'round-105',s)
    assert d['source_proof_sha256_93_95_96_97']==r107['source_proof_sha256_93_95_96_97']==s['source_proof_sha256_93_95_96_97']
    result={}
    for name,record in cert.items():
        source=full['certificates'][name]
        u={i:decode(v) for i,*v in source['adverse_reference_error_per_nm']}
        grouped={0:[],1:[]}
        for row in raw['certificates'][name]['reference_rows']:
            i=row['index']
            k,t,h=profiles[i]
            assert k==row['track'] and h==decode(row['profile'])
            if k in grouped:
                grouped[k].append((t,i,decode(row['q_plus'])-decode(row['q_minus']),u[i]))
            else:
                assert i in ANCHORS and u[i]==0
        chain=[]
        for k,L in grouped.items():
            t,ids,w,base=map(list,zip(*sorted(L),strict=True))
            zero=decode(slope['certificates'][name]['tracks'][str(k)]['optimal_loss_exact'])
            q=-sum(x*y for x,y in zip(w,base,strict=True))
            assert q==decode(source['tracks'][str(k)]['chord_loss_exact']) and 0<q<=zero
            floor=list(map(decode,r107['all_track_lower_profiles_exact'][R107_METHOD][name][str(k)]))
            assert len(ids)-2==(53,49)[k] and len(floor)==len(ids)-1
            assert all(q<=v<=zero for v in floor)
            if k==0:
                path=p106/r106['graph_proofs'][name]['shared_directions']['file']
                assert digest(path)==r106['graph_proofs'][name]['shared_directions']['sha256']
                inherited=[decode(m['lower_exact']) for m in read_json(path)['profile']]
                assert (t,ids,w,base)==(record['t'],record['ids'],record['w'],record['base'])
            else:
                inherited=record['lower1']
            assert floor==inherited
            chain.append(dict(t=t,ids=ids,w=w,base=base,zero=zero,floor=floor))
        result[name]=chain
    return cert,result


def check_candidates(run,d,r107,cert,chain,proofs):
    alloc=[(i,51-i) for i in range(2,52)]
    frozen=[]
    totals={m:[] for m in METHODS}
    counts={'MIP_time_limits':0,'certified_designs':0,'optimal_support_LPs':0,'signed_rows_replayed':0,'primal_positions':0}
    table={(r['certificate'],tuple(r['allocation'])):r for r in r107['comparison'][R107_METHOD]['bounds']}
    widths=[]
    comparison=[]
    n=0
    for name,lines in chain.items():
        for method,restrict in zip(METHODS,(FIXED,None),strict=True):
            receipt=d['candidate_solves'][n]
            n+=1
            file=run/receipt['file']
            assert file.name==f'design-{n}-proof.json' and digest(file)==receipt['sha256']
            proofs[file.name]=receipt['sha256']
            entry=read_json(file)
            assert [entry[k] for k in ('query','method','certificate')]==[receipt[k] for k in ('query','method','certificate')]==[n,method,name]
            fit,p=entry['MIP_diagnostic'],entry['candidate']
            H=independent_model(lines,alloc,restrict)
            assert fit['status']==receipt['mip_status']==1 and fit['time_limit']==18 and 'Time limit' in fit['message']
            assert 0<fit['elapsed_seconds']<=d['wall_seconds'] and 0<fit['normalized_mip_dual_bound']<=fit['normalized_incumbent']
            assert all(fit[k]==v for k,v in H.items()) and H['shape']==[321,670] and H['nonzeros']==3929
            frozen.append({'method':method,'certificate':name,'matrix_sha256':H['matrix_sha256'],
                           'variable_bounds_sha256':H['variable_bounds_sha256'],'matrix_shape':H['shape']})
            assert p is not None
            counts['MIP_time_limits']+=1
            counts['certified_designs']+=1
            pair=tuple(p['allocated_chords'])
            assert list(pair)==receipt['allocation'] and alloc[p['selected_selector']]==pair
            assert tuple(map(len,p['kept_local']))==pair and sum(pair)==51 and (restrict is None or pair==restrict)
            a,b=ZERO,ZERO
            for j,(line,K,S) in enumerate(zip(lines,p['kept_local'],p['tracks'],strict=True)):
                ids=line['ids']
                assert len(K)==len(set(K))==pair[j] and all(1<=x<len(ids)-1 for x in K)
                saved=[ids[x] for x in K]
                assert S['chosen_original_centers']==saved and S['original_reference_indices']==ids
                assert S['support_LP_limit_seconds']==4 and decode(S['inherited_support_lower_exact'])==line['floor'][pair[j]]
                result={**S['support'],'reference_indices':ids,'chosen_chord_centers':sorted(saved)}
                l,u,nr,nu=verify_track(line['t'],ids,line['w'],set(saved),line['base'],line['zero'],result)
                assert u>=line['floor'][pair[j]]
                a+=max(l,line['floor'][pair[j]])
                b+=u
                counts['optimal_support_LPs']+=1
                counts['signed_rows_replayed']+=nr
                counts['primal_positions']+=nu
            assert [a,b]==list(map(decode,p['combined_support_exact'])) and 0<a<=b
            w=cert[name]
            r,S=(w['margin']/(w['extra']+q/w['norm']) for q in (b,a))
            assert [r,S]==list(map(decode,p['radius_interval_exact_nm']))
            assert receipt['attainable_lower_exact_nm']==p['radius_interval_exact_nm'][0]
            assert p['radius_interval_nm']==list(map(float,(r,S)))
            assert r<=S<=decode(table[name,pair]['upper_exact_nm'])
            widths.append(S-r)
            totals[method].append(r)
            comparison.append({'certificate':name,'method':method,'allocation':list(pair),
                               'radius_interval_nm':[float(r),float(S)],
                               'certified_support_interval':[float(a),float(b)]})
    assert n==len(d['candidate_solves'])==4
    for a,b in zip(frozen[::2],frozen[1::2],strict=True):
        assert a['matrix_sha256']==b['matrix_sha256'] and a['variable_bounds_sha256']!=b['variable_bounds_sha256']
    return alloc,frozen,totals,counts,comparison,float(max(widths))


def verify(run,archive):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).resolve().parent
    root=run.parent
    p107,p105=root/'round-107',root/'round-105'
    r107=audited_parent(p107,R107_SHA)
    audited_parent(p105,R105_SHA)
    s,job=[read_json(run/p) for p in ('status.json','job.json')]
    assert s['pid']==11610 and s['identity']=='7926713' and s['return_code']==0
    assert job['program']==s['program']==str(core/'p95_reference_pooled_design_witness.py') and job['args']==[str(p107)]
    assert d['raw_data_sha256']==digest(archive)==RAW_SHA and d['program_sha256']==digest(Path(s['program']))
    assert d['protocol_sha256']==digest(run/'protocol.md')==digest(core/'protocol.md') and d['theory_sha256']==digest(core/'theory.md')
    assert d['R107_result_sha256']==R107_SHA and d['R105_result_sha256']==R105_SHA
    assert digest(p107/'verification.json')==d['R107_verification_sha256']
    for k in ('original_readouts','first_fold_outer_nm','midpoint_radius_exact_nm','target_P95_exact_nm'):
        assert d[k]==r107[k]
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert (d['reserve_seconds'],d['per_MIP_limit_seconds'],d['per_support_LP_seconds'],d['selected_total_chords'])==(16,18,4,51)
    checkpoint=run/'checkpoint.json'
    assert digest(checkpoint)==d['checkpoint_sha256']
    extra=('analysis_status','checkpoint_sha256','wall_seconds')
    assert read_json(checkpoint)=={**{k:v for k,v in d.items() if k not in extra},'stage':'completed'}
    controls(d['controls'])
    cert,chain=provenance(root,d,r107)
    proofs={}
    alloc,plan,limits,counts,individual,width=check_candidates(run,d,r107,cert,chain,proofs)
    f=run/d['query_plan']['file']
    assert f.name=='query-plan.json' and digest(f)==d['query_plan']['sha256'] and d['query_plan']['solves']==4
    assert read_json(f)=={'plans':plan,'allowed_allocations':list(map(list,alloc)),'fixed_allocation':list(FIXED),
                         'midpoint_radius_exact_nm':d['midpoint_radius_exact_nm']}
    proofs[f.name]=digest(f)
    assert set(proofs)=={f.name,*[p.name for p in run.glob('design-*-proof.json')]}
    prior=r107['comparison'][R107_METHOD]
    rows=[r for r in prior['bounds'] if tuple(r['allocation'])==FIXED]
    fixed_hi=max(decode(r['upper_exact_nm']) for r in rows)
    fixed_lo=max([*[decode(r['lower_exact_nm']) for r in rows],*limits[METHODS[0]]])
    inherited,pool_hi=map(decode,prior['pooled_interval_exact_nm'])
    pool_lo=max([fixed_lo,inherited,*limits[METHODS[1]]])
    test=decode(d['midpoint_radius_exact_nm'])
    assert inherited<pool_lo<fixed_hi<test<pool_hi and fixed_lo==inherited
    e=d['endpoints']
    assert e['fixed_interval_exact_nm']==list(map(encode_step,(fixed_lo,fixed_hi)))
    assert e['pooled_interval_exact_nm']==list(map(encode_step,(pool_lo,pool_hi)))
    assert e['old_pooled_lower_exact_nm']==encode_step(inherited)
    assert e['fixed_interval_nm']==list(map(float,(fixed_lo,fixed_hi))) and e['pooled_interval_nm']==list(map(float,(pool_lo,pool_hi)))
    assert e['attains_original_query']==(pool_lo>=test)==False and e['strict_reallocation_gain']==(pool_lo>fixed_hi)==False
    assert e['strict_original_query_counterexample']==(pool_lo>test)==False
    assert e['valid_designs']=={m:len(v) for m,v in limits.items()}
    assert read_json(run/'run.log')=={'analysis_status':'completed','completed_MIPs':4,
                                    'fixed_interval_nm':e['fixed_interval_nm'],'pooled_interval_nm':e['pooled_interval_nm'],
                                    'strict_original_query_counterexample':False}
    units=verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_files_replayed':len(proofs),
            'counts':counts,'max_design_radius_interval_width_nm':width,'individual_designs':individual,
            'fixed_interval_nm':e['fixed_interval_nm'],'pooled_interval_nm':e['pooled_interval_nm'],
            'pooled_lower_improvement_nm':float(pool_lo-inherited),'remaining_to_fixed_upper_nm':float(fixed_hi-pool_lo),
            'remaining_to_query_nm':float(test-pool_lo),'remaining_global_width_nm':float(pool_hi-pool_lo),**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=verify(args.run.resolve(),args.archive)
    atomic_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
