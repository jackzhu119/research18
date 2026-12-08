"""Compare two frozen 51-chord rules using exact enclosures of the error support."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_shared_raw_rank_patterns import model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (ANCHORS, PEAK, R88_SHA, R90_SHA, TRACKS, audited_parent,
    exact_profiles, read_json, RESULT_SHA as R93_SHA)
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA


ZERO=Fraction(0)
ONE=Fraction(1)
QUOTAS=(27,24)
METHODS=('ranked_omission_loss','minimax_coverage')
LP_SECONDS=4.
TOTAL_BUDGET=120.


def cover(t,count):
    n=len(t)
    assert 0<=count<=n-2 and t[0]==0 and t[-1]==1
    cost={}
    for i in range(n):
        for j in range(i+1,n):
            k=bisect_left(t,(t[i]+t[j])/2,i+1,j)
            cost[i,j]=max((min(t[q]-t[i],t[j]-t[q]) for q in (k-1,k) if i<q<j),default=ZERO)
    states={0:(ZERO,(0,))}
    for _ in range(count+1):
        updated={}
        for j in range(1,n):
            value=[(max(v,cost[i,j]),(*prefix,j)) for i,(v,prefix) in states.items() if i<j]
            if value:
                updated[j]=min(value)
        states=updated
    level,path=states[n-1]
    assert len(path)==count+2 and path[0]==0 and path[-1]==n-1
    assert level==max(min(abs(z-t[i]) for i in path) for z in t)
    return path[1:-1],level


def lp_rows(t,selected):
    h=[b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(x>0 for x in h)
    assert all(0<j<len(t)-1 for j in selected)
    rows=[('adjacent',j,((j,-ONE),(j+1,ONE)),4*dt) for j,dt in enumerate(h)]
    for j in sorted(selected):
        a,b=h[j-1:j+1]
        rows.append(('chord',j,((j-1,b/(a+b)),(j,-ONE),(j+1,a/(a+b))),4*a*b))
    return [(kind,j,s,tuple((i,s*c) for i,c in terms),b)
            for kind,j,terms,b in rows for s in (1,-1)]


def dot(a,b):
    return sum((x*y for x,y in zip(a,b,strict=True)),ZERO)


def support(t,weights,selected,witness,known_upper):
    rows=lp_rows(t,selected)
    caps=[4*x*(1-x) for x in t]
    assert len(t)==len(witness)==len(weights)

    def row_dot(terms,u):
        return sum((c*u[i] for i,c in terms),ZERO)

    assert all(abs(y)<=cap for y,cap in zip(witness,caps,strict=True))
    assert all(row_dot(a,witness)<=b for _,_,_,a,b in rows)
    lower=-dot(weights,witness)
    assert 0<=lower<=known_upper
    upper=known_upper
    objective_scale=max(map(abs,weights),default=ZERO) or ONE
    mat=np.zeros((len(rows),len(t)))
    for k,(_,_,_,a,_) in enumerate(rows):
        for i,v in a:
            mat[k,i]=float(v)
    fit=linprog([float(a/objective_scale) for a in weights],A_ub=mat,
                b_ub=[float(b) for _,_,_,_,b in rows],bounds=[(-float(c),float(c)) for c in caps],method='highs',
                options={'time_limit':LP_SECONDS,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    assert fit.status in (0,1)
    u=witness
    witness_source='verified_all_chords'
    shrink=None
    trial=None
    if fit.x is not None and all(np.isfinite(fit.x)):
        trial=list(map(rat,fit.x))
        trial[0]=trial[-1]=ZERO
        evaluations=[(row_dot(a,trial),b) for _,_,_,a,b in rows]
        evaluations.extend((abs(y),c) for y,c in zip(trial,caps,strict=True))
        shrink=min([ONE]+[b/q for q,b in evaluations if q>b])
        valid=[v*shrink for v in trial]
        assert all(abs(v)<=c for v,c in zip(valid,caps,strict=True))
        assert all(row_dot(a,valid)<=b for _,_,_,a,b in rows)
        loss=-dot(weights,valid)
        if loss>=lower:
            u,lower,witness_source=valid,loss,'rational_primal'
    dual=None
    candidate_upper=None
    margins=getattr(getattr(fit,'ineqlin',None),'marginals',None)
    if margins is not None and len(margins)==len(rows) and all(np.isfinite(margins)):
        dual=[max(ZERO,-rat(x)*objective_scale) for x in margins]
        residual=[-a for a in weights]
        penalty=ZERO
        for lam,(_,_,_,a,b) in zip(dual,rows,strict=True):
            penalty+=lam*b
            for i,w in a:
                residual[i]-=lam*w
        candidate_upper=penalty+sum((f*abs(r) for f,r in zip(caps,residual,strict=True)),ZERO)
        upper=min(upper,candidate_upper)
    assert 0<=lower<=upper and lower==-dot(weights,u)
    return lower,upper,{'solver_status':int(fit.status),'max_loss_interval_exact':[encode_step(lower),encode_step(upper)],
                        'max_loss_interval':[float(lower),float(upper)],'adverse_errors_exact':[encode_step(y) for y in u],
                        'witness_source':witness_source,'primal_at_unit_endpoints_exact':None if trial is None else [encode_step(y) for y in trial],
                        'primal_shrink_exact':None if shrink is None else encode_step(shrink),
                        'dual_inequality_multipliers_exact':None if dual is None else [encode_step(y) for y in dual],
                        'dual_support_upper_exact':None if candidate_upper is None else encode_step(candidate_upper),
                        'signed_row_order':[[k,j,s] for k,j,s,_,_ in rows]}


def controls():
    t=[ZERO,Fraction(3,8),Fraction(5,8),ONE]
    a=[ZERO,ONE,-ONE,ZERO]
    u=[ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    results={}
    for label,selected,answer in (('zero',(),ONE),('one',(1,),Fraction(3,4)),('full',(1,2),Fraction(15,32))):
        lo,hi,_=support(t,a,selected,u,ONE)
        assert lo<=answer<=hi and hi-lo<=Fraction(1,10**9)
        results[label]=[encode_step(lo),encode_step(hi)]
    t=[ZERO,Fraction(1,7),Fraction(3,8),Fraction(5,8),Fraction(6,7),ONE]
    nodes,r=cover(t,2)
    small=min(max(min(abs(x-t[i]) for i in (0,*j,len(t)-1)) for x in t)
              for j in combinations(range(1,len(t)-1),2))
    assert r==small
    return {'adverse_loss_intervals_exact':results,'coverage_indices':list(nodes),'cover_radius_exact':encode_step(r)}


def read_sources(d,root,label):
    names=('proof','chain_proof','chord_proof','omission_proof')
    paths=[]
    seals=[]
    for rnd,field,result in zip((93,95,96,97),names,d,strict=True):
        case=next(a for a in result['cases'] if a['design']==label)
        artifact=root/f'round-{rnd}'/case[field]
        assert digest(artifact)==case[field+'_sha256']
        paths.append(read_json(artifact))
        seals.append(case[field+'_sha256'])
    return paths,seals


def score_selection(profile,refs,original,curves,slopes,hold,tau):
    L=decode(original['nominal_distance_lower_exact_nm'])
    norm=decode(original['direction_l1_exact'])
    assert L==decode(curves['nominal_distance_lower_exact_nm']) and L>tau>0 and norm>0
    assert norm==decode(curves['l1_direction_exact'])==decode(slopes['l1_direction_exact'])
    drift=decode(curves['theta_expansion_loss_exact'])+decode(curves['outward_rounding_loss_exact'])
    assert drift==decode(slopes['theta_box_extra_exact'])+decode(slopes['outward_rounding_extra_exact'])
    values={int(i):decode(a) for i,*a in curves['adverse_reference_error_per_nm']}
    assert list(values)==refs==[v['index'] for v in original['reference_rows']]
    lines={k:[] for k in TRACKS}
    for raw in original['reference_rows']:
        i=raw['index']
        line,t,f=profile[i]
        assert line==raw['track'] and f==decode(raw['profile'])
        plus,minus=decode(raw['q_plus']),decode(raw['q_minus'])
        assert plus<=0 and minus<=0
        if line in TRACKS:
            lines[line].append((t,i,plus-minus,values[i]))
        else:
            assert i in ANCHORS and values[i]==0
    lo=hi=ZERO
    details={}
    for k,entries in lines.items():
        t,idx,w,witness=map(list,zip(*sorted(entries),strict=True))
        active=[j for j,i in enumerate(idx) if i in hold[k]]
        assert len(active)==QUOTAS[k]
        full=decode(curves['tracks'][str(k)]['chord_loss_exact'])
        above=decode(slopes['tracks'][str(k)]['optimal_loss_exact'])
        assert -dot(w,witness)==full
        a,b,status=support(t,w,active,witness,above)
        lo+=a
        hi+=b
        details[str(k)]={'reference_indices':idx,'chosen_chord_centers':sorted(hold[k]),**status}
    lower=(L-tau)/(drift+hi/norm)
    upper=(L-tau)/(drift+lo/norm)
    assert decode(slopes['models']['adjacent_slope_bounded']['radius_exact_nm'])<=lower<=upper
    assert upper<=decode(curves['models']['chord_bounded']['radius_exact_nm'])
    return lower,upper,{'certificate_sha256':original['source_certificate_sha256'],'tracks':details,
                       'radius_interval_exact_nm':[encode_step(lower),encode_step(upper)],'radius_interval_nm':[float(lower),float(upper)]}


def run(parent,prior,output,head):
    root=parent.parent
    p88,p90,p93,p95,p96=(root/f'round-{i}' for i in (88,90,93,95,96))
    old=[audited_parent(q,seal) for q,seal in zip((p93,p95,p96),(R93_SHA,R95_SHA,R96_SHA),strict=True)]
    old.append(prior)
    d90=checked_result(p90,R90_SHA)
    shared,A,b,_,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==d90['parent_224_raw_system_sha256']
    assert score==decode(prior['target_P95_exact_nm'])<0
    profile,ends=exact_profiles(shared.model.coords)
    table=p90/d90['design_file']
    assert digest(table)==d90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    for lay in prior['cases']:
        name=lay['design']
        (raw,slope,chord,omit),seals=read_sources(old,root,name)
        refs=layouts[name]
        assert set((*ends,*ANCHORS,PEAK))<=set(refs) and len(refs)==112
        assert all(z['original_reference_indices']==refs for z in (raw,slope,chord,omit))
        impact={int(i):decode(x) for i,x in omit['layout_radius_drop_lower_exact_nm'].items()}
        chosen={name:{} for name in METHODS}
        geometric={}
        covered_all=set()
        for k,n in zip(TRACKS,QUOTAS,strict=True):
            order=sorted((profile[i][1],i) for i in refs if profile[i][0]==k)
            t,idx=map(list,zip(*order,strict=True))
            candidates=idx[1:-1]
            assert len(candidates)==(53,49)[k]
            covered_all.update(candidates)
            nodes,r=cover(t,n)
            chosen['minimax_coverage'][k]={idx[i] for i in nodes}
            chosen['ranked_omission_loss'][k]=set(sorted(candidates,key=lambda i:(-impact[i],i))[:n])
            geometric[str(k)]={method:encode_step(max(min(abs(profile[i][1]-x) for i in (*chosen[method][k],idx[0],idx[-1])) for x in t))
                               for method in METHODS}
            assert decode(geometric[str(k)]['minimax_coverage'])==r<=decode(geometric[str(k)]['ranked_omission_loss'])
        assert set(impact)==covered_all and len(impact)==102
        coeffs=raw['certificates']
        assert set(coeffs)==set(slope['certificates'])==set(chord['certificates'])==set(omit['certificates']) and len(coeffs)==2
        B0=max(decode(v['no_chords_radius_exact_nm']) for v in omit['certificates'].values())
        Bn=max(decode(v['all_chords_radius_exact_nm']) for v in omit['certificates'].values())
        bounds={}
        proof={}
        intervals={}
        for method in METHODS:
            passes={k:score_selection(profile,refs,coeffs[k],chord['certificates'][k],slope['certificates'][k],chosen[method],-score)
                    for k in coeffs}
            lo=max(z[0] for z in passes.values())
            hi=max(z[1] for z in passes.values())
            assert B0<=lo<=hi<=Bn and B0<Bn
            gain=[(x-B0)/(Bn-B0) for x in (lo,hi)]
            bounds[method]={'radius_interval_exact_nm':[encode_step(lo),encode_step(hi)],'radius_interval_nm':[float(lo),float(hi)],
                            'gain_fraction_interval_exact':[encode_step(v) for v in gain],
                            'gain_fraction_interval':list(map(float,gain))}
            intervals[method]=(lo,hi)
            proof[method]={'selected_chord_centers':{str(k):sorted(v) for k,v in chosen[method].items()},
                           'certificates':{k:v[2] for k,v in passes.items()}}
        a,b0=intervals['ranked_omission_loss'],intervals['minimax_coverage']
        relation='ranked_omission_loss' if a[0]>b0[1] else 'minimax_coverage' if b0[0]>a[1] else 'unresolved'
        artifact=output/f'{name}-half-chord-proof.json'
        atomic_json(artifact,{'original_reference_indices':refs,'source_proof_sha256_93_95_96_97':seals,
                              'coverage_distance_exact_by_track':geometric,'selection_rules':proof})
        row={'design':name,'reference_readouts':len(refs),'chords_per_rule':sum(QUOTAS),'chords_by_track':list(QUOTAS),
             'all_chords_radius_nm':float(Bn),'no_chords_radius_nm':float(B0),'methods':bounds,'larger_certified_interval':relation,
             'half_chord_proof':artifact.name,'half_chord_proof_sha256':digest(artifact)}
        head['cases'].append(row)
        atomic_json(output/'checkpoint.json',{**head,'stage':'layout_complete'})
        print(json.dumps({'design':name,'radius_intervals_nm':{k:v['radius_interval_nm'] for k,v in bounds.items()},
                          'larger_certified_interval':relation}),flush=True)


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,output=a.parent,a.output
    old=audited_parent(parent,R97_SHA)
    assert read_json(parent/'verification.json')['omissions_checked']==408
    script=Path(__file__)
    protocol=script.with_name('protocol.md')
    (output/'protocol.md').write_bytes(protocol.read_bytes())
    fields={'parent_R97_result_sha256':R97_SHA,'parent_R97_verification_sha256':digest(parent/'verification.json'),
            'program_sha256':digest(script),'protocol_sha256':digest(protocol),'theory_sha256':digest(script.with_name('theory.md')),
            'raw_data_sha256':old['raw_data_sha256'],'original_readouts':old['original_readouts'],'target_P95_exact_nm':old['target_P95_exact_nm'],
            'sign_margin_nm':old['sign_margin_nm'],'first_fold_outer_nm':old['first_fold_outer_nm'],
            'registered_R39_acquisitions':old['registered_R39_acquisitions'],'prior_R55_replay_ids':old['prior_R55_replay_ids'],
            'new_real_acquisitions':0,'main_LP_reoptimizations':0,'small_support_LP_seconds':LP_SECONDS,
            'total_budget_seconds':TOTAL_BUDGET,'controls':controls(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**fields,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        run(parent,old,output,fields)
        state='completed'
    except TimeoutError:
        state='budget_exhausted'
        fields=read_json(ck)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**fields,'certification_status':state,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
