"""Certify quota-wise AFM support floors by assembling disjoint track perturbations."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import digest
from p95_reference_half_chord_budget import lp_rows
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_witness_separation import RESULT_SHA as R116_SHA


METHODS=('best_single_block','disjoint_sum')
WIDTH,FIRSTS=5,(5,2)
LP_SECONDS,TOTAL_SECONDS,RESERVE=.25,120.,20.
ZERO,ONE=Fraction(0),Fraction(1)
ANCHOR_SCALE=ONE-Fraction(1,2**14)


def exact(values):
    return list(map(encode_step,values))


def dot(a,b):
    return sum((u*v for u,v in zip(a,b,strict=True)),ZERO)


def blocks(size,first):
    ends=[0,*range(first,size,WIDTH),size]
    return [tuple(range(a+1,b+1)) for a,b in zip(ends[:-1],ends[1:],strict=True)]


def quota_dp(tables,add):
    best={0:(ZERO,())}
    for factors in tables:
        updates={}
        for old,(v,plans) in best.items():
            for j,h in enumerate(factors):
                K=old+j
                candidate=((v+h if add else max(v,h)),(*plans,j))
                if K not in updates or candidate<updates[K]:
                    updates[K]=candidate
        best=updates
    return [best[i] for i in range(len(best))]


def controls():
    t=[Fraction(i,10) for i in range(11)]
    all_centers=set(range(1,10))
    moves=[]
    for i in (2,7):
        u=[ZERO]*len(t)
        u[i]=Fraction(2,25)
        assert all(abs(x)<=4*v*(1-v) for x,v in zip(u,t,strict=True))
        v=lp_rows(t,all_centers)
        bad={(kind,j) for kind,j,_,row,b in v if sum(a*u[k] for k,a in row)>b}
        assert bad=={('chord',i)}
        moves.append(u)
    pairs=all_centers-{2,7}
    combined=[x+y for x,y in zip(*moves,strict=True)]
    assert all(sum(a*combined[i] for i,a in row)<=b for _,_,_,row,b in lp_rows(t,pairs))
    limits={i:[] for i in (2,7)}
    for _,_,_,row,b in lp_rows(t,pairs):
        for j,a in row:
            if j in limits and a>0:
                limits[j].append(b/a)
    assert all(min(v)==Fraction(2,25) for v in limits.values())
    measured=list(combined)
    measured[2]=Fraction(1,25)
    assert all(sum(a*measured[i] for i,a in row)<=b for _,_,_,row,b in lp_rows(t,pairs|{2}))
    losses=[ONE,Fraction(3,4),Fraction(15,32)]
    gains=[losses,[2*v for v in losses]]
    brute=list((gains[0][a],gains[1][b]) for a,b in product(range(3),repeat=2) if a+b==2)
    L=quota_dp(gains,False)[2][0]
    U=quota_dp(gains,True)[2][0]
    assert L==min(map(max,brute))==ONE and U==min(map(sum,brute))==Fraction(31,16)
    return {'one_pulse_exact':encode_step(Fraction(2,25)), 'joint_pulse_exact':encode_step(combined[2]+combined[7]),
            'selected_pulse_exact':encode_step(measured[2]),'budget_two_single_block_exact':encode_step(L),
            'budget_two_disjoint_sum_exact':encode_step(U),'joint_compatible_vertices':exact(combined)}


def track_context(line):
    t,w=line['t'],line['w']
    base=[ANCHOR_SCALE*h for h in line['base']]
    full=lp_rows(t,range(1,len(t)-1))
    caps=[4*v*(1-v) for v in t]
    assert base[0]==base[-1]==0 and all(abs(x)<=b for x,b in zip(base,caps,strict=True))
    slack=[b-sum(a*base[i] for i,a in J) for _,_,_,J,b in full]
    assert all(b>0 for b in slack)
    L=-dot(w,base)
    assert 0<L<=line['floor'][-1]
    return base,caps,full,slack,L


def block_matrix(group,state):
    base,point,full,residual,_=state
    nodes=group[1:-1]
    slot={i:j for j,i in enumerate(nodes)}
    blueprints=[]
    for k,((kind,center,sgn,p,b),gap) in enumerate(zip(full,residual,strict=True)):
        terms={slot[i]:a for i,a in p if i in slot}
        if terms:
            assert kind!='chord' or center in group
            blueprints.append((k,kind,center,sgn,terms,gap,b))
    lo=[-point[i]-base[i] for i in nodes]
    hi=[point[i]-base[i] for i in nodes]
    assert all(a<0<b for a,b in zip(lo,hi,strict=True))
    return nodes,blueprints,lo,hi


def solve_block(weights,rows,lo,hi,allowed):
    d=len(weights)
    trial=None
    fit_status=None
    status='fixed_guards' if not d else 'zero_direction' if not any(weights) else 'budget_fallback'
    if d and any(weights) and allowed:
        scale=max(map(abs,weights))
        u=np.zeros((len(rows),d))
        for i,(_,_,_,_,a,_,b) in enumerate(rows):
            for j,x in a.items():
                u[i,j]=float(x/b)
        opt=linprog([float(a/scale) for a in weights],A_ub=u,b_ub=[float(r[-2]/r[-1]) for r in rows],
                    bounds=list(zip(map(float,lo),map(float,hi),strict=True)),method='highs',
                    options={'time_limit':LP_SECONDS,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        fit_status=int(opt.status)
        status='no_numerical_point'
        if opt.x is not None and len(opt.x)==d and all(np.isfinite(opt.x)):
            trial=list(map(rat,opt.x))
    alpha=None
    witness=[ZERO]*d
    if trial is not None:
        capacities=[(sum(a*trial[i] for i,a in A.items()),r) for _,_,_,_,A,r,_ in rows]
        capacities += [(v,b) for v,b in zip(trial,hi,strict=True)]+[(-v,-a) for v,a in zip(trial,lo,strict=True)]
        alpha=min([ONE,*[b/s for s,b in capacities if s>b]])
        assert ZERO<alpha<=ONE
        candidate=[alpha*v for v in trial]
        if dot(candidate,weights)<=0:
            witness=candidate
            status='rational_primal'
        else:
            status='anchor_better'
    assert all(a<=v<=b for a,v,b in zip(lo,witness,hi,strict=True))
    assert all(sum(a*witness[i] for i,a in A.items())<=r for _,_,_,_,A,r,_ in rows)
    gain=-dot(weights,witness)
    assert gain>=0
    return gain,{'solver_status':fit_status,'witness_origin':status,
        'trial_delta_exact':None if trial is None else exact(trial),'contraction_exact':None if alpha is None else encode_step(alpha),
        'feasible_delta_exact':exact(witness),'gain_exact':encode_step(gain)}


def partition_bound(line,group_first,ctx,available,out,name,track):
    base,caps,full,slack,s0=ctx
    groups=blocks(len(line['t'])-2,group_first)
    touch_count=Counter()
    tables=[]
    proofs=[]
    dispositions=Counter()
    diagnostics=Counter()
    total=0
    for C in groups:
        J,rows,lo,hi=block_matrix(C,ctx)
        weights=[line['w'][i] for i in J]
        touch_count.update(k for k,*_ in rows)
        lower=[]
        configs=[]
        for k in range(len(C)+1):
            values=[]
            for selected in combinations(C,k):
                K=set(selected)
                use=[a for a in rows if a[1]!='chord' or a[2] in K]
                gain,record=solve_block(weights,use,lo,hi,available())
                values.append(gain)
                configs.append({'selected_local_centers':list(selected),**record})
                total+=1
                dispositions[record['witness_origin']]+=1
                if record['solver_status'] is not None:
                    diagnostics[str(record['solver_status'])]+=1
            lower.append(min(values))
        assert len(configs)==2**len(C)
        tables.append(lower)
        proofs.append({'local_centers':list(C),'mutable_locations':list(J),
            'original_centers':[line['ids'][i] for i in C],
            'shift_caps_exact':[exact(V) for V in (lo,hi)],
            'signed_rows':[{'original_signed_row':k,'type':m,'center':i,'sign':s,
                'local_coefficients_exact':[[j,encode_step(w)] for j,w in v.items()],
                'anchor_slack_exact':encode_step(r),'normalizing_cap_exact':encode_step(b)} for k,m,i,s,v,r,b in rows],
            'subsets':configs,'minimum_gain_by_count_exact':exact(lower)})
    assert all(v==1 for v in touch_count.values())
    assert [j for C in groups for j in C]==list(range(1,len(line['t'])-1))
    exact_quota={}
    floors={}
    for m,add in zip(METHODS,(False,True),strict=True):
        d=quota_dp(tables,add)
        floors[m]=[s0+x for x,_ in d]
        assert len(d)==len(line['t'])-1 and all(s0<=v<=line['zero'] for v in floors[m])
        exact_quota[m]=[{'support_floor_exact':encode_step(s0+x),'one_minimizing_block_quota':list(k)} for x,k in d]
    p=out/f'{name}-track-{track}-first-{group_first}.json'
    atomic_json(p,{'certificate':name,'track':track,'first_block_size':group_first,
        'original_indices':line['ids'],'normalized_positions_exact':exact(line['t']),
        'direction_weights_exact':exact(line['w']),'calibrated_anchor_exact':exact(base),
        'point_caps_exact':exact(caps),'all_chord_signed_rows':len(full),
        'anchor_support_exact':encode_step(s0),'groups':proofs,
        'complete_quota_dp':exact_quota,'solvers':dict(diagnostics),'witness_origins':dict(dispositions),
        'local_subset_count':total})
    r={'certificate':name,'track':track,'first_block_size':group_first,'file':p.name,'sha256':digest(p),
       'local_subset_count':total,'solvers':dict(diagnostics),'witness_origins':dict(dispositions)}
    return floors,r


def combine(tracks,cert,history,floors,q,prior):
    old={(r['certificate'],tuple(r['allocation'])):decode(r['upper_exact_nm']) for r in history}
    assert len(old)==100
    proof={}
    for m in METHODS:
        rows=[]
        for n,lines in tracks.items():
            for k in range(2,52):
                a=(k,51-k)
                loss=[]
                for t,(z,j) in enumerate(zip(lines,a,strict=True)):
                    floor=max([z['floor'][j],*[floors[n,t,b][m][j] for b in FIRSTS]])
                    loss.append(floor)
                local=tolerance(cert[n],sum(loss))
                upper=min(old[n,a],local)
                rows.append({'certificate':n,'allocation':list(a),'loss_floor_by_track_exact':exact(loss),
                    'track_certificate_upper_exact_nm':encode_step(local),'inherited_upper_exact_nm':encode_step(old[n,a]),
                    'certified_upper_exact_nm':encode_step(upper),
                    'target_excluded':upper<q,'strictly_improved':upper<old[n,a],
                    'strictly_improved_target_quota':upper<old[n,a] and old[n,a]>=q})
        u=min(prior[1],max(decode(r['certified_upper_exact_nm']) for r in rows))
        assert u>=prior[0]
        qvalid={n:sum(r['certificate']==n and not r['target_excluded'] for r in rows) for n in NAMES}
        fixed=max(decode(r['certified_upper_exact_nm']) for r in rows if r['allocation']==[27,24])
        proof[m]={'allocations':rows,'target_compatible_quotas':qvalid,'pooled_interval_exact_nm':exact((prior[0],u)),
                  'pooled_interval_nm':list(map(float,(prior[0],u))),'fixed_27_24_upper_exact_nm':encode_step(fixed),
                  'new_strict_target_quota_improvements':sum(r['strictly_improved_target_quota'] for r in rows),
                  'all_target_allocations_excluded':not any(qvalid.values())}
    improvements=0
    for baseline,combined in zip(*(proof[m]['allocations'] for m in METHODS),strict=True):
        u=decode(baseline['certified_upper_exact_nm'])
        v=decode(combined['certified_upper_exact_nm'])
        assert v<=u
        improvements += v<u and decode(baseline['inherited_upper_exact_nm'])>=q
    return proof,improvements


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,out=a.parent.resolve(),a.output.resolve()
    recent=audited_parent(parent,R116_SHA)
    here=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((here/'protocol.md').read_bytes())
    q=decode(recent['query_exact_nm'])
    inherited=list(map(decode,recent['pooled_interval_exact_nm']))
    cp=out/'checkpoint.json'
    data={'R116_result_sha256':R116_SHA,'R116_verification_sha256':digest(parent/'verification.json'),
         'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(here/'protocol.md'),'theory_sha256':digest(here/'theory.md'),
         'query_exact_nm':recent['query_exact_nm'],'target_P95_exact_nm':recent['target_P95_exact_nm'],
         'original_readouts':recent['original_readouts'],'original_reference_indices':recent['original_reference_indices'],
         'selected_total_chords':51,'per_certificate_original_quotas':50,'first_block_sizes':list(FIRSTS),
         'block_width':WIDTH,'anchor_scale_exact':encode_step(ANCHOR_SCALE),'per_LP_seconds':LP_SECONDS,
         'total_seconds':TOTAL_SECONDS,'reserve_seconds':RESERVE,'controls':controls(),
         'registered_R39_acquisitions':recent['registered_R39_acquisitions'],'prior_R55_replay_ids':recent['prior_R55_replay_ids'],
         'inherited_pooled_interval_exact_nm':exact(inherited),'new_real_acquisitions':0,'new_simulated_acquisitions':0,
         'new_independent_calibrations':0,'raw_rasters_rescored':0}

    def save(stage,**s):
        data.update(s,stage=stage)
        atomic_json(cp,data)

    def available():
        return time.monotonic()-start+RESERVE+LP_SECONDS<=TOTAL_SECONDS

    save('inputs')
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-start)))
    try:
        assert digest(RAW_ARCHIVE)==recent['raw_data_sha256']==RAW_SHA
        root=parent.parent
        p107,p108=(root/f'round-{i}' for i in (107,108))
        a107=audited_parent(p107,R107_SHA)
        a108=audited_parent(p108,R108_SHA)
        cert,tracks=provenance(root,a108,a107)
        assert recent['query_exact_nm']==a107['midpoint_radius_exact_nm']==a108['midpoint_radius_exact_nm']
        for k in ('original_reference_indices','target_P95_exact_nm'):
            assert recent[k]==a107[k]==a108[k]
        h=a107['comparison']['fixed_count_signed_envelope']['bounds']
        assert len(h)==100
        plan=out/'block-plan.json'
        atomic_json(plan,{'certificates':list(NAMES),'methods':list(METHODS),'first_block_sizes':list(FIRSTS),
            'per_LP_seconds':LP_SECONDS,'raw_track_groups':{n:[[{'first_block_size':first,
                    'centers':[[line['ids'][j] for j in C] for C in blocks(len(line['t'])-2,first)]}
                    for first in FIRSTS] for line in lines] for n,lines in tracks.items()}})
        save('plan_frozen',raw_data_sha256=RAW_SHA,R107_result_sha256=R107_SHA,R108_result_sha256=R108_SHA,
             R107_verification_sha256=digest(p107/'verification.json'),
             block_plan={'file':plan.name,'sha256':digest(plan)})
        summaries=[]
        floors={}
        for n in NAMES:
            for t,line in enumerate(tracks[n]):
                ctx=track_context(line)
                for first in FIRSTS:
                    r,s=partition_bound(line,first,ctx,available,out,n,t)
                    floors[n,t,first]=r
                    summaries.append(s)
                    save('partitions',tilings=summaries)
        qproof,advances=combine(tracks,cert,h,floors,q,inherited)
        f=out/'quota-bound-proof.json'
        atomic_json(f,qproof)
        fallback=sum(g['witness_origins'].get('budget_fallback',0) for g in summaries)
        run_counts=Counter()
        for s in summaries:
            run_counts.update(s['solvers'])
        save('completed',tilings=summaries,processed_original_subsets=sum(r['local_subset_count'] for r in summaries),
             solver_status_counts=dict(run_counts),budget_fallback_subsets=fallback,
             quota_bounds={'file':f.name,'sha256':digest(f)},strict_improvements_over_matched_baseline_target_quotas=advances,
             comparisons={m:{k:v for k,v in s.items() if k!='allocations'} for m,s in qproof.items()})
    except TimeoutError:
        save('matched_time_limit',timed_out_from_stage=data['stage'])
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**data,'analysis_status':data['stage'],'wall_seconds':time.monotonic()-start,'checkpoint_sha256':digest(cp)}
    atomic_json(out/'results.json',result)
    print(json.dumps({'status':result['analysis_status'],'matched_baseline_improvements':result.get('strict_improvements_over_matched_baseline_target_quotas'),
                      'comparisons':result.get('comparisons')}))


if __name__=='__main__':
    main()
