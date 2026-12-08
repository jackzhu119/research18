"""Certify simultaneous reference-error perturbations at a fixed omission count."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from archive_equivalence import digest
from p95_reference_pooled_budget import original_design
from p95_shared_raw_rank_patterns import rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import ANCHORS, RAW_SHA, audited_parent, read_json
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_pair_omission_bound import chord_jumps, initial_track, releases, signed_values
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA


R106_VERIFICATION_SHA = '6c66763c11638e12dde8a21845d353ce1c5fa81528184bb995a5bacd8a1b9d27'
METHODS = ('positive_row_envelope', 'fixed_count_signed_envelope')
PARENT_METHOD = 'shared_directions'
R105_METHOD = 'segment_breakpoints'
ZERO, ONE = Fraction(0), Fraction(1)
LP_SECONDS, TOTAL_SECONDS, RESERVED_SECONDS = .5, 120., 15.


def packed_rationals(values):
    return [encode_step(x) for x in values]


def signed_impact(line, alpha, omit, mode):
    values = [a*x for a,x in zip(alpha,line,strict=True)]
    if mode == METHODS[0]:
        return sum((v for v in values if v>0),ZERO)
    return sum(sorted(values,reverse=True)[:omit], ZERO)


def rational_witness(raw, gains, rows, omitted, mode):
    coefficients = [min(ONE,max(ZERO,q)) for q in raw]
    impacts = [signed_impact(a,coefficients,omitted,mode) for a,_ in rows]
    scale = min([ONE]+[s/q for (_,s),q in zip(rows,impacts,strict=True) if q>s])
    assert ZERO<=scale<=ONE
    feasible = [scale*x for x in coefficients]
    extrema = [signed_impact(a,feasible,omitted,mode) for a,_ in rows]
    slacks = [b-v for (_,b),v in zip(rows,extrema,strict=True)]
    assert all(a>=0 for a in slacks)
    g = [a*x for a,x in zip(gains,feasible,strict=True)]
    worst = sorted(range(len(g)),key=lambda j:(g[j],j))[:omitted]
    attained = sum((g[j] for j in worst),ZERO)
    return attained, {'clipped_trial_exact':packed_rationals(coefficients),
              'scale_exact':encode_step(scale),'feasible_coefficients_exact':packed_rationals(feasible),
              'minimum_gain_omitted_local_indices':worst,'minimum_gain_exact':encode_step(attained),
              'minimum_signed_row_slack_exact':encode_step(min(slacks,default=ZERO))}


def solve(gains, rows, quota, mode):
    n = len(gains)
    omitted = n-quota
    assert 0<quota<n and all(g>=0 for g in gains)
    scale = max(gains) or ONE
    norm = [float(g/scale) for g in gains]
    bounds = [(0.,1.)]*(n+1)+[(0.,None)]*n
    i, j, data, rhs = [], [], [], []

    def upper(terms, value):
        for k,v in terms:
            if v:
                i.append(len(rhs))
                j.append(k)
                data.append(float(v))
        rhs.append(float(value))

    # The largest quota gains can be withheld by retained calibrations.
    for k,g in enumerate(norm):
        upper(((k,g),(n,-1),(n+1+k,-1)),0)
    active = 0
    for a,slack in rows:
        positive = [max(ZERO,q) for q in a]
        assert slack>=0 and max(positive)<=slack
        if sum(sorted(positive,reverse=True)[:omitted] if mode==METHODS[1] else positive)<=slack:
            continue
        active+=1
        divisor = max(slack,max(map(abs,a)))
        if mode==METHODS[0]:
            upper(enumerate(q/divisor for q in positive),slack/divisor)
        else:
            k = len(bounds)
            bounds.extend([(-1.,1.),*[(0.,None)]*n])
            for m,c in enumerate(a):
                upper(((m,c/divisor),(k,-1),(k+1+m,-1)),0)
            upper(((k,omitted),*((k+1+m,1) for m in range(n))),slack/divisor)
    costs = [*[-v for v in norm],quota,*[1.]*n,*[0.]*(len(bounds)-2*n-1)]
    matrix = coo_matrix((data,(i,j)), shape=(len(rhs),len(bounds))).tocsr()
    started = time.monotonic()
    fit = linprog(costs,A_ub=matrix,b_ub=rhs,bounds=bounds,method='highs',options={'time_limit':LP_SECONDS})
    elapsed = time.monotonic()-started
    trial = None
    if fit.x is not None and len(fit.x)==len(bounds) and np.all(np.isfinite(fit.x[:n])):
        trial = list(map(rat,fit.x[:n]))
    lo, proof = rational_witness(trial if trial is not None else [ZERO]*n,gains,rows,omitted,mode)
    diagnostic = {'status':int(fit.status),'message':str(fit.message),'shape':list(matrix.shape),'nonzeros':int(matrix.nnz),
                  'active_signed_rows':active,'elapsed_seconds':elapsed,
                  'numerical_gain':None if fit.fun is None or not np.isfinite(fit.fun) else float(-fit.fun*float(scale))}
    return lo,{'solver':diagnostic,'original_trial_exact':None if trial is None else packed_rationals(trial),
               'witness':proof}


def controls():
    gains = [ONE]*4
    rows = [([ONE,ONE,-ONE,-ONE],ONE)]
    totals = {}
    endpoints = [ONE]*4
    for p in (1,2,3):
        maximum = max(sum(rows[0][0][i] for i in O) for O in combinations(range(4),p))
        assert signed_impact(rows[0][0],endpoints,p,METHODS[1])==maximum
        totals[str(p)]=encode_step(maximum)
    left,a = solve(gains,rows,1,METHODS[0])
    right,b = solve(gains,rows,1,METHODS[1])
    assert a['solver']['status']==b['solver']['status']==0
    assert left==2 and right==3
    _, repair = rational_witness(endpoints,gains,rows,3,METHODS[0])
    assert decode(repair['scale_exact'])==Fraction(1,2)
    t = [ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w = [ZERO,ONE,-ONE,ZERO]
    base = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    gaps,slack,K,_ = initial_track(t,w,base)
    g,vectors,impacts,_ = releases(t,list(range(4)),w,slack,K,None)
    box = list(zip(zip(*impacts.values(),strict=True),slack,strict=True))
    gain, c = rational_witness([ONE,ONE],list(g.values()),box,1,METHODS[1])
    assert decode(c['scale_exact'])==ONE and gain==Fraction(9,32)
    for j,v in vectors.items():
        z = [a+x for a,x in zip(base,v,strict=True)]
        assert all(a<=b+c for a,b,c in zip(signed_values(z),signed_values(base),slack,strict=True))
        assert all(q==r for j2,(q,r) in enumerate(zip(chord_jumps(z,gaps),chord_jumps(base,gaps),strict=True),1) if j!=j2)
    return {'top_sum_exact_by_omitted_count':totals,'cancellation_gain_exact':packed_rationals((left,right)),
            'exact_shrink_for_positive_box':repair['scale_exact'],'original_chord_toy_gain_exact':encode_step(gain),
            'original_chord_toy_total_exact':encode_step(Fraction(15,32)+gain)}


def source_geometry(old, parent, r105, state):
    raw,_,full,profile = original_design(parent.parent/'round-105',state)
    assert len(state['original_reference_indices'])==112 and state['original_reference_indices']==old['original_reference_indices']
    assert state['source_proof_sha256_93_95_96_97']==old['source_proof_sha256_93_95_96_97']
    d97 = audited_parent(parent.parent/'round-97',R97_SHA)
    sealed = next(row for row in d97['cases'] if row['design']=='restricted_dual_support')
    source_path = parent.parent/'round-97'/sealed['omission_proof']
    assert digest(source_path)==sealed['omission_proof_sha256']
    source = read_json(source_path)
    assert source['original_reference_indices']==state['original_reference_indices']
    state['R97_release_certificate']={'file':source_path.name,'sha256':digest(source_path),'result_sha256':R97_SHA}
    tracks = {}
    for name, original in r105['certificates'].items():
        entry = full['certificates'][name]
        seed = {i:decode(x) for i,*x in entry['adverse_reference_error_per_nm']}
        regions = {0:[],1:[]}
        for row in raw['certificates'][name]['reference_rows']:
            i = row['index']
            line, t, _ = profile[i]
            if line in regions:
                regions[line].append((t,i,decode(row['q_plus'])-decode(row['q_minus']),seed[i]))
            else:
                assert i in ANCHORS and seed[i]==0
        model = {}
        for line, s in regions.items():
            t,ids,w,base = map(list,zip(*sorted(s),strict=True))
            assert len(ids)-2==(53,49)[line]
            _, slacks,K,_ = initial_track(t,w,base)
            prior = source['certificates'][name]['single_omissions']
            gain,_,impact,_ = releases(t,ids,w,slacks,K,prior)
            H = list(zip(zip(*(impact[i] for i in ids[1:-1]),strict=True),slacks,strict=True))
            full_value = -sum(a*b for a,b in zip(w,base,strict=True))
            assert full_value==decode(entry['tracks'][str(line)]['chord_loss_exact'])>0
            if line==0:
                proof = old['graph_proofs'][name][PARENT_METHOD]
                p = parent/proof['file']
                assert digest(p)==proof['sha256']
                value = read_json(p)
                assert value['original_reference_indices']==ids
                lower = [decode(z['lower_exact']) for z in value['profile']]
            else:
                lower = list(map(decode,original['tracks']['1']['lower_profiles'][R105_METHOD]))
            hi = list(map(decode,original['tracks'][str(line)]['upper_exact']))
            assert len(lower)==len(hi)==len(ids)-1 and all(full_value<=a<=b for a,b in zip(lower,hi,strict=True))
            model[line]={'ids':ids,'rows':H,'gains':[gain[i] for i in ids[1:-1]],'full':full_value,'lower':lower,'upper':hi}
        tracks[name]=model
    return tracks


def radius_results(prior,r105,track_profiles,mid):
    out = {}
    for method,certificates in track_profiles.items():
        bounds = []
        for row in prior['bounds']:
            name = row['certificate']
            a,b = row['allocation']
            original = r105['certificates'][name]
            M,N,d = (decode(original[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact'))
            x,y = certificates[name][0][a],certificates[name][1][b]
            hi = M/(d+(x+y)/N)
            assert decode(row['lower_exact_nm'])<=hi<=decode(row['upper_exact_nm'])
            bounds.append({**row,'upper_exact_nm':encode_step(hi),'upper_nm':float(hi)})
        biggest = max(bounds,key=lambda x:decode(x['upper_exact_nm']))
        lo = decode(prior['pooled_interval_exact_nm'][0])
        top = decode(biggest['upper_exact_nm'])
        residual = [r for r in bounds if decode(r['upper_exact_nm'])>mid]
        assert lo<=top
        out[method]={'bounds':bounds,'pooled_interval_exact_nm':packed_rationals((lo,top)),
                     'pooled_interval_nm':list(map(float,(lo,top))),'worst_upper':biggest,
                     'unexcluded_combinations':len(residual),'unexcluded_splits':len({tuple(q['allocation']) for q in residual}),
                     'midpoint_is_upper':top<=mid}
    a,b = (out[k] for k in METHODS)
    assert all(decode(y['upper_exact_nm'])<=decode(x['upper_exact_nm']) for x,y in zip(a['bounds'],b['bounds'],strict=True))
    return out


def run(parent, out, started, old, r105, state):
    track = source_geometry(old,parent,r105,state)
    prior = old['comparison'][PARENT_METHOD]
    mid = decode(old['midpoint_radius_exact_nm'])
    profiles = {m:{n:{i:list(s['lower']) for i,s in z.items()} for n,z in track.items()} for m in METHODS}
    state['comparison'] = radius_results(prior,r105,profiles,mid)
    assert all(v['bounds']==prior['bounds'] for v in state['comparison'].values())
    cases = sorted((r for r in prior['bounds'] if decode(r['upper_exact_nm'])>mid),
                   key=lambda r:(-decode(r['upper_exact_nm']),r['certificate'],r['allocation'][0]))
    assert len(cases)==35
    tasks = [(row['certificate'],i,k) for row in cases for i,k in enumerate(row['allocation'])]
    assert len(tasks)==len(set(tasks))==70
    plan = out/'query-plan.json'
    atomic_json(plan,{'R106_result_sha256':R106_SHA,'midpoint_radius_exact_nm':old['midpoint_radius_exact_nm'],
                      'cases':cases,'trajectory_slots':tasks,'methods':METHODS})
    state['query_plan']={'file':plan.name,'sha256':digest(plan),'trajectory_slots':len(tasks)}
    cp = out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'plan_frozen'})
    for j,(name,line,k) in enumerate(tasks,1):
        if TOTAL_SECONDS-(time.monotonic()-started) < RESERVED_SECONDS+2*LP_SECONDS:
            break
        item = track[name][line]
        proofs = {}
        for mode in METHODS:
            gain,p = solve(item['gains'],item['rows'],k,mode)
            value = item['full']+gain
            if mode==METHODS[1]:
                value = max(value,decode(proofs[METHODS[0]]['floor_candidate_exact']))
            assert value<=item['upper'][k]
            p['floor_candidate_exact']=encode_step(value)
            proofs[mode]=p
            for k0 in range(k+1):
                profiles[mode][name][line][k0] = max(profiles[mode][name][line][k0],value)
                assert profiles[mode][name][line][k0]<=item['upper'][k0]
        file = out/f'bundle-{j:02d}-proof.json'
        atomic_json(file,{'query':j,'certificate':name,'track':line,'quota':k,
                          'omitted_count':len(item['gains'])-k,'original_reference_indices':item['ids'],
                          'base_full_support_exact':encode_step(item['full']),'methods':proofs})
        state['solved_slots'].append({'query':j,'certificate':name,'track':line,'quota':k,
            'file':file.name,'sha256':digest(file),'statuses':[proofs[m]['solver']['status'] for m in METHODS]})
        if j%10==0 or j==len(tasks):
            state['comparison']=radius_results(prior,r105,profiles,mid)
            atomic_json(cp,{**state,'stage':'bounded_slots'})
    state['comparison']=radius_results(prior,r105,profiles,mid)
    state['all_track_lower_profiles_exact']={m:{n:{l:packed_rationals(z) for l,z in a.items()}
        for n,a in c.items()} for m,c in profiles.items()}
    atomic_json(cp,{**state,'stage':'completed_propagation'})


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    a = parser.parse_args()
    started = time.monotonic()
    parent,out = a.parent,a.output
    old = audited_parent(parent,R106_SHA)
    r105 = audited_parent(parent.parent/'round-105',R105_SHA)
    assert digest(parent/'verification.json')==R106_VERIFICATION_SHA
    assert r105['raw_data_sha256']==old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    inherited = ('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
                 'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in inherited}
    state.update(R106_result_sha256=R106_SHA,R106_verification_sha256=R106_VERIFICATION_SHA,
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_chord_budget=51,per_comparison_LP_seconds=LP_SECONDS,total_seconds=TOTAL_SECONDS,
                 reserved_proof_seconds=RESERVED_SECONDS,solved_slots=[],new_independent_calibrations=0,raw_rasters_rescored=0)
    cp = out/'checkpoint.json'
    atomic_json(cp,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_SECONDS-(time.monotonic()-started)))
    try:
        state['controls']=controls()
        run(parent,out,started,old,r105,state)
        status = 'completed' if len(state['solved_slots'])==70 else 'slot_budget_exhausted'
    except TimeoutError:
        state = read_json(cp)
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    report = state.get('comparison',{})
    result = {**state,'analysis_status':status,'comparison_LPs_completed':2*len(state['solved_slots']),
              'strict_global_upper_improvement':bool(report and decode(report[METHODS[1]]['pooled_interval_exact_nm'][1])
                                                           < decode(report[METHODS[0]]['pooled_interval_exact_nm'][1])),
              'checkpoint_sha256':digest(cp),'wall_seconds':time.monotonic()-started}
    atomic_json(out/'results.json',result)
    print(json.dumps({'analysis_status':status,'compared_trajectory_slots':len(state['solved_slots']),
                      'intervals_nm':{k:r['pooled_interval_nm'] for k,r in report.items()}}),flush=True)


if __name__=='__main__':
    main()
