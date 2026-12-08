"""Independently replay R100's rational witnesses and matching certificates."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import ONE, QUOTAS, ZERO, read_sources, support
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


RESULT_SHA = 'da0d5d378a8547826353e7e578d032204e16ec5c13884bef66bcafad03f4d0db'


def green(x,s):
    return x*(1-s)-max(x-s,0)


def negative_dot(w,y):
    return -sum(a*b for a,b in zip(w,y,strict=True))


def signed_values(y):
    return [sg*x for x in (*y,*(b-a for a,b in zip(y[:-1],y[1:],strict=True))) for sg in (1,-1)]


def chord_jumps(y,gaps):
    slope = [(b-a)/h for a,b,h in zip(y[:-1],y[1:],gaps,strict=True)]
    return [b-a for a,b in zip(slope[:-1],slope[1:],strict=True)]


def initial_track(t,w,u):
    assert len(t)==len(w)==len(u) and t[0]==u[0]==u[-1]==0 and t[-1]==1
    gaps = [b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert min(gaps)>0
    b = [v for x in t for v in (4*x*(1-x),)*2]+[v for h in gaps for v in (4*h,)*2]
    slack = [r-c for r,c in zip(b,signed_values(u),strict=True)]
    assert min(slack)>=0
    kernel = [sum(a*green(s,x) for a,x in zip(w,t,strict=True)) for s in t]
    limits = [4*(a+b) for a,b in zip(gaps[:-1],gaps[1:],strict=True)]
    jmp = chord_jumps(u,gaps)
    assert [x if k>0 else -x if k<0 else ZERO for k,x in zip(kernel[1:-1],limits,strict=True)]==jmp
    assert negative_dot(w,u)==sum(abs(k)*c for k,c in zip(kernel[1:-1],limits,strict=True))
    return gaps,slack,kernel,limits


def releases(t,ids,w,slack,kernel,old):
    gain,vectors,changes,steps = {},{},{},{}
    gaps = [b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    for j,i in enumerate(ids[1:-1],1):
        k = kernel[j]
        z = [green(x,t[j])*(-1 if k>0 else 1) for x in t]
        response = signed_values(z)
        cap = min((m/c for m,c in zip(slack,response,strict=True) if c>0),default=ZERO) if k else ZERO
        steps[i] = cap
        vectors[i] = [cap*x for x in z]
        changes[i] = signed_values(vectors[i])
        gain[i] = cap*abs(k)
        jumps = chord_jumps(vectors[i],gaps)
        assert all(c==0 for q,c in enumerate(jumps,1) if q!=j)
        assert negative_dot(w,vectors[i])==gain[i]
        if old is not None:
            s = old[str(i)]
            assert ids[j-1:j+2]==s['adjacent_reference_indices']
            assert (k,cap,gain[i])==tuple(decode(s[x]) for x in ('kernel_value_exact','release_step_exact','loss_increment_exact'))
    return gain,vectors,changes,steps


def joint_score(slack,x,y,ex,ey):
    alternatives = [(ex,ONE,ZERO,'first_only',None),(ey,ZERO,ONE,'second_only',None)]
    for a,b,c,d,label in ((0,0,1,1,'equal'),(1,0,0,1,'hold_first'),(0,1,1,0,'hold_second')):
        cap = []
        for j,(r,v,w) in enumerate(zip(slack,x,y,strict=True)):
            if c*v+d*w>0:
                cap.append(((r-a*v-b*w)/(c*v+d*w),j))
        if cap:
            q,j = min(cap)
            assert q>=0
            left,right = a+c*q,b+d*q
            alternatives.append((left*ex+right*ey,left,right,label,j))
    return max(alternatives,key=lambda a:a[0])


def matching_counts(ids,unary,pairs,q):
    forced = {i for i in ids if unary[i]>=q}
    mid = len(ids)//2
    out = {}
    for label,a,b in (('alternating',ids[::2],ids[1::2]),('halves',ids[:mid],ids[mid:])):
        left = [i for i in a if i not in forced]
        right = [i for i in b if i not in forced]
        matrix = csr_matrix(np.array([[pairs[tuple(sorted((i,j)))][0]>=q for j in right] for i in left],dtype=np.int8).reshape(len(left),len(right)))
        m = maximum_bipartite_matching(matrix,perm_type='column')
        out[label] = len(forced)+int(np.count_nonzero(m>=0))
    return out


def check_track(t,ids,w,u,prior96,prior97,old99,proof,k):
    gaps,slack,K,limits = initial_track(t,w,u)
    assert len(ids)==(55,51)[k] and ids==proof['original_reference_indices']==old99['reference_indices']
    quota = QUOTAS[k]
    assert quota==proof['quota'] and proof['shared_signed_rows']==len(slack)
    assert proof['retained_original_geometry']==len(ids)-2
    e,V,R,steps = releases(t,ids,w,slack,K,prior97)
    assert {str(i):encode_step(v) for i,v in e.items()}==proof['single_release_gains_exact']
    assert {str(i):encode_step(v) for i,v in steps.items()}==proof['single_release_steps_exact']
    atlas = {}
    improved = 0
    for original,row in zip(combinations(ids[1:-1],2),proof['pairs'],strict=True):
        i,j = sorted(original)
        assert [i,j]==row['original_centers'] and (i,j) not in atlas
        result = joint_score(slack,R[i],R[j],e[i],e[j])
        inc,a,b,path,binding = result
        simple = max(e[i],e[j])
        assert inc==decode(row['joint_gain_exact'])>=simple==decode(row['convex_gain_exact'])
        assert (a,b)==tuple(map(decode,row['steps_exact']))
        assert (path,binding)==(row['path'],row['limiting_raw_box_or_edge_index'])
        assert all(a*x+b*y<=d for x,y,d in zip(R[i],R[j],slack,strict=True))
        if binding is not None:
            assert a*R[i][binding]+b*R[j][binding]==slack[binding]
        atlas[i,j] = result
        improved += inc > simple
    baseline = sorted(e.values(),reverse=True)[quota]
    q = decode(proof['packing_gain_exact'])
    assert q>=baseline==decode(proof['baseline_gain_exact'])==decode(old99['global_omission_pivot_increment_exact'])
    levels = sorted(set(e.values())|{v[0] for v in atlas.values()})
    assert q in levels
    current = matching_counts(ids[1:-1],e,atlas,q)
    pivot = levels.index(q)+1
    nxt = levels[pivot] if pivot<len(levels) else None
    saved = proof['next_tested_gain_without_packing_exact']
    assert (nxt is None and saved is None) or (nxt is not None and decode(saved)==nxt)
    if nxt is not None:
        assert max(matching_counts(ids[1:-1],e,atlas,nxt).values())<=quota
    groups = proof['selected_packing']
    assert len(groups)==max(current.values())==current[proof['partition']]>quota
    part = ids[1:-1:2] if proof['partition']=='alternating' else ids[1:1+(len(ids)-2)//2]
    seen = set()
    rows_replayed = 0
    for g in groups:
        omit = tuple(g['omitted_original_centers'])
        assert len(omit) in (1,2) and set(omit)<=set(ids[1:-1]) and not seen.intersection(omit)
        seen.update(omit)
        y = list(map(decode,g['error_values_exact']))
        if len(omit)==1:
            i, = omit
            expected = [a+b for a,b in zip(u,V[i],strict=True)]
            inc = e[i]
        else:
            i,j = omit
            assert (i in part)!=(j in part)
            inc,a,b,_,_ = atlas[omit]
            expected = [x+a*y0+b*z for x,y0,z in zip(u,V[i],V[j],strict=True)]
        assert y==expected and y[0]==y[-1]==0 and inc==negative_dot(w,y)-negative_dot(w,u)==decode(g['gain_exact'])>=q
        dev = [a-b for a,b in zip(y,u,strict=True)]
        assert all(v<=d for v,d in zip(signed_values(dev),slack,strict=True))
        jmp = chord_jumps(y,gaps)
        assert all(abs(k0)<=c for i,k0,c in zip(ids[1:-1],jmp,limits,strict=True) if i not in omit)
        assert all(k0==0 for i,k0 in zip(ids[1:-1],chord_jumps(dev,gaps),strict=True) if i not in omit)
        rows_replayed += len(slack)+2*(len(limits)-len(omit))
    full = negative_dot(w,u)
    assert full==decode(proof['base_loss_exact'])==decode(prior96['chord_loss_exact'])
    assert full+baseline==decode(old99['global_support_interval_exact'][0])
    assert full+q<=decode(old99['global_support_interval_exact'][1])
    return full+q,improved,rows_replayed


def toys(c):
    a = joint_score([ONE],[ONE],[ONE],ONE,ONE)
    b = joint_score([ONE]*4,[ONE,-ONE,ONE,ZERO],[-ONE,ONE,ZERO,ONE],ONE,ONE)
    assert a[0]==decode(c['overlapping_box_gain_exact'])==1
    assert b[0]==decode(c['opposed_box_gain_exact'])==2
    e = {i:ONE for i in (1,2,3,4)}
    ids = list(e)
    for field,raised,need in (('disjoint_groups_gain_exact',{(1,2),(3,4)},2),('shared_index_gain_exact',{(1,2),(1,3)},1)):
        atlas = {ij:(Fraction(2 if ij in raised else 1),) for ij in combinations(ids,2)}
        real = max(q for q in (1,2) if max(matching_counts(ids,e,atlas,q).values())>1)
        assert real==decode(c[field])==need
    t = [ZERO,Fraction(1,6),Fraction(1,3),Fraction(2,3),Fraction(5,6),ONE]
    w = [ZERO,ONE,-ONE,ONE,-ONE,ZERO]
    K = [sum(a*green(x,s) for a,x in zip(w,t,strict=True)) for s in t[1:-1]]
    jump = [4*(t[i+1]-t[i-1])*((k>0)-(k<0)) for i,k in enumerate(K,1)]
    u = [-sum(q*green(x,s) for q,s in zip(jump,t[1:-1],strict=True)) for x in t]
    _,slack,full_K,_ = initial_track(t,w,u)
    e,_,R,_ = releases(t,list(range(6)),w,slack,full_K,None)
    atlas = {(i,j):joint_score(slack,R[i],R[j],e[i],e[j]) for i,j in combinations(range(1,5),2)}
    q = max(q for q in {*e.values(),*(a[0] for a in atlas.values())} if max(matching_counts(list(e),e,atlas,q).values())>1)
    assert decode(c['toy_packing_loss_lower_exact'])==negative_dot(w,u)+q
    cap = sum(abs(y)*4*x*(1-x) for x,y in zip(t,w,strict=True))
    ends = [support(t,w,(i,),u,cap)[:2] for i in range(1,5)]
    lo,hi = map(min,zip(*ends,strict=True))
    assert [lo,hi]==list(map(decode,c['toy_minimum_loss_interval_exact'])) and negative_dot(w,u)+q<=hi
    assert c['exhaustive_toy_subsets']==len(ends)==4 and t==list(map(decode,c['toy_parameters_exact']))


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core = Path(__file__).parent
    p = run.parent/'round-99'
    prior = audited_parent(p,R99_SHA)
    assert d['parent_R99_result_sha256']==R99_SHA and d['parent_R99_verification_sha256']==digest(p/'verification.json')
    assert d['certification_status']=='completed' and d['main_LP_reoptimizations']==0
    assert 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_reference_pair_omission_bound.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256']
    assert read_json(ck)=={**{k:v for k,v in d.items() if k not in ('elapsed_seconds','certification_status','checkpoint_sha256')},'stage':'track_complete'}
    status = read_json(run/'status.json')
    assert status['return_code']==0 and status['pid']==7864 and Path(status['program'])==core/'p95_reference_pair_omission_bound.py'
    assert read_json(run/'job.json')['args']==[str(p)]
    toys(d['controls'])
    root = run.parent
    label = 'restricted_dual_support'
    case = next(z for z in prior['cases'] if z['design']==label)
    proof_path = p/case['joint_chord_proof']
    assert digest(proof_path)==case['joint_chord_proof_sha256']==d['source_R99_proof_sha256']
    old = read_json(proof_path)
    p88 = root/'round-88'
    stock,A,b,target,_,_,score,_,pool,ids,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert rank95([rat(x)+z for x,z in zip(stock.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert float(-score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==prior['first_fold_outer_nm']
    assert model_digest(A,b,stock.caps)==old['R90_original_224_row_sha256']==r90['parent_224_raw_system_sha256']
    prof,ends = exact_profiles(stock.model.coords)
    table = root/'round-90'/r90['design_file']
    assert digest(table)==r90['design_sha256']
    with np.load(table,allow_pickle=False) as f:
        np.testing.assert_array_equal(pool,f['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,f['original_constraint_input_indices'])
        refs = f[label].tolist()
    assert refs==d['original_reference_indices']==old['original_reference_indices'] and len(refs)==112
    assert set((*ends,*ANCHORS,PEAK))<=set(refs)
    earlier = [audited_parent(root/f'round-{n}',h) for n,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omission),seals = read_sources(earlier,root,label)
    assert seals==d['source_proof_sha256_93_95_96_97']==old['source_proof_sha256_93_95_96_97']
    assert all(q['original_reference_indices']==refs for q in (raw,slope,chord,omission))
    keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
    M = A[keep].tocsr()
    assert model_digest(M,b[keep],stock.caps)==next(v for v in r90['cases'] if v['design']==label)['original_row_mask_sha256']
    theta = M.getcol(M.shape[1]-1).toarray().ravel()
    assert not np.any(theta[2*len(refs):]) and abs(stock.model.theta_signals[PEAK])==1
    total_pairs = strict_pairs = groups = paired_groups = row_count = 0
    caps = []
    ledger = {}
    assert set(d['certificates'])==set(raw['certificates'])==set(old['certificates'])
    for name,data in d['certificates'].items():
        a,s,f,o = [t['certificates'][name] for t in (raw,slope,chord,omission)]
        assert len({v['source_certificate_sha256'] for v in (a,s,f,o,old['certificates'][name])})==1
        weights = {k:[] for k in TRACKS}
        u = {i:decode(y) for i,*y in f['adverse_reference_error_per_nm']}
        assert refs==list(u)==[r['index'] for r in a['reference_rows']]
        L = decode(a['nominal_distance_lower_exact_nm'])
        norm = decode(a['direction_l1_exact'])
        drift = rnd = ZERO
        for j,row in enumerate(a['reference_rows']):
            i = row['index']
            k,t,cap = prof[i]
            vp,vm = decode(row['q_plus']),decode(row['q_minus'])
            z = rat(theta[2*j])
            ex = stock.model.theta_signals[i]
            eps = abs(ex-z)
            assert vp<=0 and vm<=0 and k==row['track'] and cap==decode(row['profile'])
            assert z==-rat(theta[2*j+1])==rat(float(ex)) and eps==decode(row['raw_float_theta_delta'])
            drift += (vp-vm)*z
            rnd -= (vp+vm)*eps
            if k in weights:
                weights[k].append((t,i,vp-vm,u[i]))
            else:
                assert i in ANCHORS and u[i]==0
        extra = prof[PEAK][2]*(abs(drift)+rnd)/norm
        assert -drift==decode(a['theta_residual_exact'])
        assert extra==decode(f['theta_expansion_loss_exact'])+decode(f['outward_rounding_loss_exact'])==decode(data['drift_loss_exact'])
        assert L+score==decode(data['margin_exact_nm'])>0 and norm==decode(data['norm_exact'])>0
        support_lo = ZERO
        for k,items in weights.items():
            tag = str(k)
            t,indices,w,y = map(list,zip(*sorted(items),strict=True))
            tr = data['tracks'][tag]
            fp = run/tr['pair_proof']
            assert digest(fp)==tr['pair_proof_sha256']
            z = read_json(fp)
            assert z['certificate_sha256']==a['source_certificate_sha256'] and z['track']==tag
            r99 = old['certificates'][name]['tracks'][tag]
            loss,strict,raw_rows = check_track(t,indices,w,y,f['tracks'][tag],o['single_omissions'],r99,z,k)
            assert loss==decode(tr['support_lower_exact']) and float(loss)==tr['new_support_lower']
            assert tr['old_support_lower']==float(decode(r99['global_support_interval_exact'][0]))
            assert tr['pair_count']==len(z['pairs']) and tr['groups']==len(z['selected_packing'])
            assert tr['paired_groups']==sum(len(q['omitted_original_centers'])==2 for q in z['selected_packing'])
            total_pairs += tr['pair_count']
            strict_pairs += strict
            groups += tr['groups']
            paired_groups += tr['paired_groups']
            row_count += raw_rows
            support_lo += loss
        top = (L+score)/(extra+support_lo/norm)
        old_top = decode(old['certificates'][name]['radius_intervals_exact_nm']['global'][1])
        assert top==decode(data['global_upper_exact_nm'])<=old_top==decode(data['prior_global_upper_exact_nm'])
        assert float(top)==data['global_upper_nm']
        ledger[name] = {'old_upper_nm':float(old_top),'new_upper_nm':float(top)}
        caps.append(top)
    lo,hi = map(decode,case['radius_intervals_exact_nm']['global'])
    max_new = max(caps)
    assert lo<=max_new<=hi and (max_new<hi)==d['strict_reduction_in_global_upper_bound']
    assert d['prior_global_radius_interval_nm']==list(map(float,(lo,hi)))
    assert d['new_global_radius_interval_nm']==list(map(float,(lo,max_new)))
    assert list(map(decode,d['new_global_radius_interval_exact_nm']))==[lo,max_new]
    assert next(z for z in prior['cases'] if z['design']=='nested_equal_coverage')['radius_intervals_nm']['global']==d['unchanged_equal_coverage_radius_interval_nm']
    counts = verify_acquisition_units(root)
    assert counts['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert counts['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'pair_scores_replayed':total_pairs,'strict_pair_gains':strict_pairs,'packing_groups_replayed':groups,
            'paired_groups_replayed':paired_groups,'packed_signed_rows_replayed':row_count,'toy_subsets_checked':4,
            'certificate_caps':ledger,'global_interval_nm':list(map(float,(lo,max_new))),
            'upper_bound_reduction_nm':float(hi-max_new),'source_R99_result_sha256':R99_SHA,'target_P95_nm':float(score),
            'original_readouts':d['original_readouts'],**counts}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    out = verify(args.run.resolve(),args.archive)
    atomic_json(args.output,out)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
