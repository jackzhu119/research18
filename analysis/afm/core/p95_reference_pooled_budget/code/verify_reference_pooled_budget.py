"""Check R105 support vectors, strict crossing events, and every allocation bound."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import ONE, QUOTAS, ZERO, read_sources
from p95_reference_pooled_budget import historical_supports, load_historical
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import check_separation
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_exact_pair_omissions import RESULT_SHA as R104_SHA
from verify_reference_half_chord_budget import verify_track
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_omission_vertex_cover import check_dag, slots, unpack
from verify_reference_pair_omission_bound import chord_jumps, green


RESULT_SHA = '5c79db5b8e17fcbf2e85874d79111c204b7260bceb99b157db5bedc4299f2046'
METHODS = ('archived_thresholds','segment_breakpoints')


def optimum(w,y):
    return -sum(a*b for a,b in zip(w,y,strict=True))


def segment(t,ids,w,u,v):
    assert all(y[0]==y[-1]==0 for y in (u,v))
    steps = [b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    limits = [4*(a+b) for a,b in zip(steps[:-1],steps[1:],strict=True)]
    for z in (u,v):
        assert all(abs(a)<=4*b*(1-b) for a,b in zip(z,t,strict=True))
        assert all(abs(b-a)<=4*d for a,b,d in zip(z[:-1],z[1:],steps,strict=True))
    left,right = chord_jumps(u,steps),chord_jumps(v,steps)
    assert all(abs(a)<=cap for a,cap in zip(left,limits,strict=True))
    levels = {ONE}
    for a,b,cap in zip(left,right,limits,strict=True):
        if abs(b)>cap:
            target = cap if b>0 else -cap
            x = (target-a)/(b-a)
            assert 0<=x<1
            levels.add(x)
    result = []
    for x in sorted(levels):
        failed = sorted(i for i,a,b,cap in zip(ids[1:-1],left,right,limits,strict=True) if abs((1-x)*a+x*b)>cap)
        result.append((x,failed,(1-x)*optimum(w,u)+x*optimum(w,v)))
    return result


def record(bank,indices,value,source):
    S = tuple(sorted(indices))
    assert 1<=len(S)<=2 and len(S)==len(set(S))
    if S not in bank or value>decode(bank[S]['support_exact']):
        bank[S] = {'omission_centers':list(S),'support_exact':encode_step(value),'source':source}


def base_support(t,w,u):
    edges = [b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    caps = [4*(a+b) for a,b in zip(edges[:-1],edges[1:],strict=True)]
    assert all(abs(x)<=c for x,c in zip(chord_jumps(u,edges),caps,strict=True))
    exact = sum(c*abs(sum(a*green(x,s) for x,a in zip(t,w,strict=True))) for s,c in zip(t[1:-1],caps,strict=True))
    assert exact==optimum(w,u)>0
    return exact


def verify_tracks(t,ids,w,base,zero,atlas,options,legacy,quota):
    full = base_support(t,w,base)
    n = len(ids)-2
    allowed = set(ids[1:-1])
    assert atlas['original_reference_indices']==ids and full==decode(atlas['base_loss_exact'])
    ordinary = {}
    for i,s in atlas['single_release_gains_exact'].items():
        record(ordinary,[int(i)],full+decode(s),{'round':100})
    for z in atlas['pairs']:
        record(ordinary,z['original_centers'],full+decode(z['joint_gain_exact']),{'round':100})
    assert set(ordinary)=={(i,) for i in allowed}|set(combinations(sorted(allowed),2))
    candidates = [(zero,[],{'round':95}),(full,sorted(allowed),{'round':96})]
    vectors = []
    signed = 0
    for x in options:
        keep = x['selected']
        cert = x['proof']
        assert set(keep)<=allowed and len(keep)==len(set(keep))
        lo,hi,rows,_ = verify_track(t,ids,w,set(keep),base,zero,{**cert,'reference_indices':ids,'chosen_chord_centers':keep})
        assert full<=lo<=hi<=zero
        signed += rows
        candidates.append((hi,keep,x['source']))
        y = list(map(decode,cert['adverse_errors_exact']))
        vectors.append((x['source'],y))
        cut = x['cut']
        if cut:
            q = decode(cut['support_exact'])
            E = check_separation(t,ids,w,base,set(keep),q,y,cut)
            if len(E)<=2:
                record(ordinary,E,q,x['source'])
    more = dict(ordinary)
    count = 0
    for source,v in vectors:
        for alpha,X,q in segment(t,ids,w,base,v):
            count += 1
            if 1<=len(X)<=2:
                record(more,X,q,{**source,'line_parameter_exact':encode_step(alpha)})
            elif not X:
                assert q<=full
    upper = []
    for k in range(n+1):
        val,K,source = min((x for x in candidates if len(x[1])<=k),key=lambda x:(x[0],len(x[1]),x[1]))
        extra = sorted(allowed-set(K))[:k-len(K)]
        upper.append({'upper_exact':encode_step(val),'retained_original_centers':sorted(K+extra),
                      'proof_original_centers':K,'source':source})
    initial = [max(full,legacy) if k<=quota else full for k in range(n+1)]
    changed = sum(decode(more[k]['support_exact'])>decode(ordinary[k]['support_exact']) for k in ordinary)
    return ordinary,more,upper,initial,{'archived_LP_rows':signed,'segment_points_checked':count,'strict_new_scores':changed}


def proof_profile(proof,ids,bank,initial,upper):
    singles = {v[0]:decode(w['support_exact']) for v,w in bank.items() if len(v)==1}
    pairs = {v:decode(w['support_exact']) for v,w in bank.items() if len(v)==2}
    levels = sorted(set(singles.values())|set(pairs.values()))
    assert list(map(encode_step,initial))==proof['inherited_lower_exact']
    assert [bank[k] for k in sorted(bank)]==proof['one_and_two_point_witnesses']
    assert ids==proof['centers'] and upper==proof['upper_witnesses']
    group_nodes = 0
    result = []
    for k,row in enumerate(proof['profile']):
        f,l = map(decode,(row['fallback_exact'],row['lower_exact']))
        assert k==row['quota'] and f==initial[k]<=l<=decode(upper[k]['upper_exact'])
        want = len(ids)-k
        e = row['exclusion']
        if e is None:
            assert f==l
        else:
            assert l==decode(e['level_exact']) and l in levels and l>f
            legal,graph = slots(ids,l,singles,pairs)
            z = e['proof']
            assert z['omitted_mask'] is None
            group_nodes += check_dag(z['proof_nodes'],z['proof_root'],legal,want,graph)
        i = bisect_right(levels,l)
        b = row['next_cover']
        if i==len(levels):
            assert b is None
        else:
            assert b is not None and decode(b['level_exact'])==levels[i]
            legal,graph = slots(ids,levels[i],singles,pairs)
            z = b['proof']
            chosen = unpack(z['omitted_mask'],len(ids))
            assert len(chosen)==want and chosen<=legal and all((chosen-{p})<=graph[p] for p in chosen)
            assert not z['proof_nodes'] and z['proof_root'] is None
        result.append(l)
    assert len(result)==len(ids)+1 and all(a>=b for a,b in zip(result[:-1],result[1:],strict=True))
    return result,group_nodes


def controls(d):
    t = [Fraction(i,4) for i in range(5)]
    u = [ZERO,Fraction(7,10),Fraction(-1,10),Fraction(3,10),ZERO]
    events = segment(t,list(range(5)),[ZERO,-ONE,ZERO,ZERO,ZERO],[ZERO]*5,u)
    assert [[encode_step(a),b,encode_step(c)] for a,b,c in events]==d['strict_breakpoints']
    assert [x[1] for x in events]==[[],[1],[1,2],[1,2,3]]
    w = {(10,):1,(20,):3,(10,30):4,(20,40):2,(30,40):5}
    assert [min(max([0]+[s for E,s in w.items() if not set(E)&set(K)]) for K in combinations((10,20,30,40),j)) for j in range(5)]==d['four_center_profiles']
    a,b = (6,4,1),(8,5,1)
    assert a[1]+b[1]==d['toy_fixed_support']==9 and min(x+y for x,y in zip(a,b[::-1],strict=True))==d['toy_pooled_support']==7


def allocation_bound(state,data):
    q = decode(state['midpoint_radius_exact_nm'])
    known = decode(state['R104_fixed_interval_exact_nm'][0])
    triples = {}
    for method in METHODS:
        rows = []
        for name,c in data.items():
            m,n,h = [decode(c[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact')]
            aa,bb = c['tracks']['0'],c['tracks']['1']
            for j in range(2,52):
                k = 51-j
                A = aa['lo'][method][j]+bb['lo'][method][k]
                B = aa['hi'][j]+bb['hi'][k]
                assert 0<A<=B
                low,high = m/(h+B/n),m/(h+A/n)
                rows.append({'certificate':name,'allocation':[j,k],'lower_exact_nm':encode_step(low),'upper_exact_nm':encode_step(high),
                             'lower_nm':float(low),'upper_nm':float(high)})
        observed = state['comparison'][method]
        assert rows==observed['all_certificate_allocation_bounds'] and len(rows)==100
        lower = max(rows,key=lambda r:decode(r['lower_exact_nm']))
        upper = max(rows,key=lambda r:decode(r['upper_exact_nm']))
        assert observed['largest_lower']==lower and observed['worst_upper']==upper
        end = [max(known,decode(lower['lower_exact_nm'])),decode(upper['upper_exact_nm'])]
        assert end==list(map(decode,observed['pooled_interval_exact_nm'])) and observed['pooled_interval_nm']==list(map(float,end))
        fixed = max(decode(u['upper_exact_nm']) for u in rows if u['allocation']==[27,24])
        assert fixed<=decode(state['R104_fixed_interval_exact_nm'][1]) and float(fixed)==observed['fixed_split_upper_nm']
        remain = [x for x in rows if decode(x['upper_exact_nm'])>q]
        assert observed['eligible_allocations']==50 and len(remain)==observed['certificate_allocations_unexcluded']
        assert len({tuple(v['allocation']) for v in remain})==observed['distinct_allocations_unexcluded']
        assert (end[1]<=q)==observed['midpoint_upper_survives'] and (end[0]>q)==observed['midpoint_counterexample']
        groups = {name: sorted(u['allocation'][0] for u in remain if u['certificate']==name) for name in data}
        triples[method] = {'pooled_interval_nm':list(map(float,end)),'fixed_split_upper_nm':float(fixed),
                           'remaining_allocations':groups,'largest_upper':upper}
    return triples


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core,root = Path(__file__).parent,run.parent
    p104 = root/'round-104'
    old = audited_parent(p104,R104_SHA)
    assert d['raw_data_sha256']==old['raw_data_sha256']==digest(archive)==RAW_SHA
    assert d['parent_R104_result_sha256']==R104_SHA and d['parent_R104_verification_sha256']==digest(p104/'verification.json')
    assert digest(core/'p95_reference_pooled_budget.py')==d['program_sha256']
    assert digest(run/'protocol.md')==digest(core/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256']
    assert read_json(ck)=={**{k:v for k,v in d.items() if k not in ('certification_status','elapsed_seconds','checkpoint_sha256')},'stage':'profiles'}
    status = read_json(run/'status.json')
    assert status['pid']==10179 and status['return_code']==0 and Path(status['program'])==core/'p95_reference_pooled_budget.py'
    assert read_json(run/'job.json')['args']==[str(p104)]
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert d['new_support_solves']==d['main_LP_reoptimizations']==0 and d['original_split']==[27,24] and d['selected_total_chords']==51
    assert d['internal_centers_per_track']==[53,49] and d['R104_fixed_interval_exact_nm']==old['global_interval_exact_nm']
    assert d['midpoint_radius_exact_nm']==old['midpoint_radius_exact_nm'] and d['midpoint_radius_nm']==old['midpoint_radius_nm']
    controls(d['controls'])
    paths,hist,early = load_historical(p104)
    p88 = root/'round-88'
    stock,A,b,target,_,_,score,_,pool,ids,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert rank95([rat(x)+z for x,z in zip(stock.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert d['first_fold_outer_nm']==old['first_fold_outer_nm'] and -float(score)==d['sign_margin_nm']
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    prof,ends = exact_profiles(stock.model.coords)
    design = root/'round-90'/r90['design_file']
    assert digest(design)==r90['design_sha256']
    with np.load(design,allow_pickle=False) as f:
        np.testing.assert_array_equal(pool,f['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,f['original_constraint_input_indices'])
        refs = f['restricted_dual_support'].tolist()
    assert refs==d['original_reference_indices'] and len(refs)==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
    locked = [audited_parent(root/f'round-{n}',sha) for n,sha in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omitted),seals = read_sources(locked,root,'restricted_dual_support')
    assert d['source_proof_sha256_93_95_96_97']==seals and all(a['original_reference_indices']==refs for a in (raw,slope,chord,omitted))
    keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
    B = A[keep].tocsr()
    assert model_digest(B,b[keep],stock.caps)==next(q for q in r90['cases'] if q['design']=='restricted_dual_support')['original_row_mask_sha256']
    tcol = B.getcol(B.shape[1]-1).toarray().ravel()
    assert not np.any(tcol[2*len(refs):]) and abs(stock.model.theta_signals[PEAK])==1
    all_proofs,by_cert,stats = {},{},{}
    for name,cert in d['certificates'].items():
        m,N = [decode(raw['certificates'][name][k]) for k in ('nominal_distance_lower_exact_nm','direction_l1_exact')]
        traj = {k:[] for k in TRACKS}
        base = {i:decode(x) for i,*x in chord['certificates'][name]['adverse_reference_error_per_nm']}
        dr,rd = ZERO,ZERO
        assert list(base)==refs==[z['index'] for z in raw['certificates'][name]['reference_rows']]
        for k,row in enumerate(raw['certificates'][name]['reference_rows']):
            i = row['index']
            p,q = decode(row['q_plus']),decode(row['q_minus'])
            j,t,h = prof[i]
            a = rat(tcol[2*k]); actual = stock.model.theta_signals[i]
            assert a==-rat(tcol[2*k+1])==rat(float(actual)) and p<=0 and q<=0 and h==decode(row['profile'])
            assert abs(actual-a)==decode(row['raw_float_theta_delta']) and j==row['track']
            dr += (p-q)*a
            rd -= (p+q)*abs(actual-a)
            if j in traj:
                traj[j].append((t,i,p-q,base[i]))
            else:
                assert i in ANCHORS and base[i]==0
        assert -dr==decode(raw['certificates'][name]['theta_residual_exact'])
        fac = prof[PEAK][2]/N
        assert [fac*abs(dr),fac*rd]==[decode(chord['certificates'][name][k]) for k in ('theta_expansion_loss_exact','outward_rounding_loss_exact')]
        assert [m+score,N,fac*(abs(dr)+rd)]==[decode(cert[x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact')]
        by_cert[name] = {**cert,'tracks':{}}
        stats[name] = {}
        for j,a in traj.items():
            tag = str(j)
            t,points,w,u = map(list,zip(*sorted(a),strict=True))
            r = hist[100]['certificates'][name]['tracks'][tag]
            path = paths[100]/r['pair_proof']
            assert digest(path)==r['pair_proof_sha256']
            atlas = read_json(path)
            inputs = historical_supports(p104,paths,hist,early,old,name,j,points)
            zero = decode(slope['certificates'][name]['tracks'][tag]['optimal_loss_exact'])
            f = decode(hist[101]['certificates'][name]['tracks'][tag]['support_lower_exact'])
            if name=='R89_transported':
                f = decode(hist[102]['tracks']['0']['support_lower_exact'] if j==0 else old['track1_support_interval_exact'][0])
            x,y,upper,initial,counts = verify_tracks(t,points,w,u,zero,atlas,inputs,f,QUOTAS[j])
            assert len(points)-2==d['internal_centers_per_track'][j]
            assert counts['strict_new_scores']==cert['tracks'][tag]['strict_new_scores']
            out = {'lo':{},'hi':[decode(x['upper_exact']) for x in upper]}
            assert cert['tracks'][tag]['upper_exact']==list(map(encode_step,out['hi']))
            dag = {}
            for method,bank in zip(METHODS,(x,y),strict=True):
                meta = cert['tracks'][tag]['proofs'][method]
                p = run/meta['file']
                assert digest(p)==meta['sha256']
                z = read_json(p)
                assert z['certificate']==name and z['track']==tag
                if counts['strict_new_scores']==0:
                    assert z['method']==METHODS[0] and meta==cert['tracks'][tag]['proofs'][METHODS[0]]
                else:
                    assert z['method']==method
                assert z['archived_primal_vectors']==len(inputs) and z['strict_new_scores']==counts['strict_new_scores']
                assert z['R100_atlas']=={'file':path.name,'sha256':r['pair_proof_sha256'],'round':100}
                assert decode(z['full_exact'])==optimum(w,u) and decode(z['zero_chord_exact'])==zero
                arr,dag[method] = proof_profile(z,points[1:-1],bank,initial,upper)
                assert list(map(encode_step,arr))==cert['tracks'][tag]['lower_profiles'][method]
                out['lo'][method] = arr
                all_proofs[p.name] = meta['sha256']
            by_cert[name]['tracks'][tag] = out
            stats[name][tag] = {**counts,'archived_support_records':len(inputs),'integer_proof_nodes':dag,'budgets':len(initial)}
    assert set(all_proofs)=={p.name for p in run.glob('*-track-*.json')}
    comp = allocation_bound(d,by_cert)
    a,b = (d['comparison'][k] for k in METHODS)
    improvements = sum(decode(y['upper_exact_nm'])<decode(x['upper_exact_nm']) for x,y in zip(
        a['all_certificate_allocation_bounds'],b['all_certificate_allocation_bounds'],strict=True))
    assert improvements==33 and a['pooled_interval_exact_nm']==b['pooled_interval_exact_nm']
    units = verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'proof_files_sha256':all_proofs,'proof_files_replayed':len(all_proofs),'track_checks':stats,
            'archived_support_records_replayed':sum(v['archived_support_records'] for m in stats.values() for v in m.values()),
            'strict_new_scores':sum(v['strict_new_scores'] for m in stats.values() for v in m.values()),
            'allocations_checked':50,'strict_certificate_allocation_upper_improvements':improvements,
            'comparison':comp,'midpoint_nm':d['midpoint_radius_nm'],'original_readouts':d['original_readouts'],**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    out = verify(a.run.resolve(),a.archive)
    atomic_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
