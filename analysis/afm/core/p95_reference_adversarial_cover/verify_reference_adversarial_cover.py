"""Replay all rational support, separation, and cover proofs from R102."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_adversarial_cover import cover_master
from p95_reference_half_chord_budget import ONE, QUOTAS, ZERO, read_sources, support
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_half_chord_budget import verify_track
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_omission_vertex_cover import check_dag, slots, unpack, RESULT_SHA as R101_SHA
from verify_reference_pair_omission_bound import chord_jumps, RESULT_SHA as R100_SHA


RESULT_SHA = '376530cd0e740cb15c2fe0cec45ca2978f3c9f197db5caf0a323c6353742c61f'


def mask_of(items):
    vals = list(items)
    assert len(vals)==len(set(vals))
    return sum(1<<i for i in vals)


def cover_result(found,nodes,free,neighbors,need,cuts):
    n = len(nodes)
    assert all(c and c<=set(range(n)) for c in cuts)
    if found['omitted_mask'] is not None:
        omit = unpack(found['omitted_mask'],n)
        assert len(omit)==need and omit<=free and all((omit-{i})<=neighbors[i] for i in omit)
        assert all(not E<=omit for E in cuts)
        assert not found['proof_nodes'] and found['proof_root'] is None
        return omit,0,0
    records = found['proof_nodes']
    assert records and found['proof_root']==len(records)-1
    prior = []
    leaf_nodes = 0
    for i,row in enumerate(records):
        available = unpack(row['available_mask'],n)
        assert available<=free
        if row['reason']=='pair_graph':
            p = row['proof']
            assert p['omitted_mask'] is None
            leaf_nodes += check_dag(p['proof_nodes'],p['proof_root'],available,need,neighbors)
        else:
            assert row['reason']=='omission_set' and 0<=row['cut_number']<len(cuts)
            E = cuts[row['cut_number']]
            branches = row['children']
            assert E<=available and len(branches)==len(E)==len({j for j,_ in branches})
            assert {j for j,_ in branches}==E
            for j,h in branches:
                assert 0<=h<i and prior[h]==available-{j}
        prior.append(available)
    assert prior[-1]==free
    return None,len(records),leaf_nodes


def check_separation(t,ids,w,base,selected,target,adverse,proof):
    val = lambda u:-sum(x*y for x,y in zip(w,u,strict=True))
    alpha = (target-val(base))/(val(adverse)-val(base))
    assert 0<alpha<=1 and alpha==decode(proof['scale_exact'])
    y = list(map(decode,proof['error_values_exact']))
    assert y==[(1-alpha)*x+alpha*z for x,z in zip(base,adverse,strict=True)]
    assert y[0]==y[-1]==0 and val(y)==target==decode(proof['support_exact'])
    assert all(abs(u)<=4*x*(1-x) for x,u in zip(t,y,strict=True))
    h = [b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(abs(z-x)<=4*b for x,z,b in zip(y[:-1],y[1:],h,strict=True))
    lim = [4*(a+b) for a,b in zip(h[:-1],h[1:],strict=True)]
    errors = {i for i,j,b in zip(ids[1:-1],chord_jumps(y,h),lim,strict=True) if abs(j)>b}
    assert errors and not errors.intersection(selected) and sorted(errors)==proof['violated_original_centers']
    return errors


def verify_snapshots(run,tag,final,status):
    manifests = {}
    for number,record in enumerate(final['iterations'],1):
        partial = {**final,'iterations':final['iterations'][:number],'cut_masks':final['cut_masks'][:number]}
        assert 'new_cut' in record and 'master' in record
        before = {**partial,'iterations':[*partial['iterations'][:-1],{k:v for k,v in record.items() if k!='master'}]}
        ending = 'cover_found' if record['master']['omitted_mask'] is not None else 'excluded'
        activities = [('witness_added',before),(ending,partial)]
        if number==len(final['iterations']) and status=='query_budget_exhausted':
            activities.append((status,partial))
        for stage,expected in activities:
            item = run/f'track-{tag}-iteration-{number:02d}-{stage}-proof.json'
            assert read_json(item)==expected
            manifests[item.name] = digest(item)
    assert set(manifests)=={a.name for a in run.glob(f'track-{tag}-iteration-*-proof.json')}
    return manifests


def prove_track(run,tag,t,ids,w,y,f95,f96,atlas,source,rc,old101,old99,target):
    loc = {i:j for j,i in enumerate(ids[1:-1])}
    nodes = list(loc)
    k = QUOTAS[int(tag)]
    P = read_json(run/rc['proof'])
    assert rc['proof_sha256']==digest(run/rc['proof'])
    assert ids==P['reference_indices']==atlas['original_reference_indices'] and source['original_centers_in_track_order']==nodes
    assert tag==P['track']==atlas['track']==source['track'] and k==P['quota']==source['quota']==atlas['quota']
    full = -sum(a*b for a,b in zip(w,y,strict=True))
    assert full==decode(atlas['base_loss_exact'])==decode(f96['chord_loss_exact'])
    q = target-full
    assert q>decode(source['excluded']['level_exact']) and q==decode(P['target_gain_exact'])
    singles = {int(i):decode(z) for i,z in atlas['single_release_gains_exact'].items()}
    pairs = {tuple(row['original_centers']):decode(row['joint_gain_exact']) for row in atlas['pairs']}
    assert set(singles)==set(nodes) and set(pairs)==set(combinations(sorted(nodes),2))
    free,neighbors = slots(nodes,q,singles,pairs)
    assert P['available_mask']==mask_of(free) and P['adjacency_masks']==list(map(mask_of,neighbors))
    assert P['R101_seed_cover']==source['next_cover']['cover']
    nxt = {loc[i] for i in P['R101_seed_cover']['omitted_original_centers']}
    num,anc = len(nodes)-k,decode(f95['optimal_loss_exact'])
    cuts = []
    levels = []
    total_rows = nodes_checked = leaves_checked = 0
    widths = []
    for item in P['iterations']:
        assert nxt is not None and unpack(item['omitted_mask'],len(nodes))==nxt
        assert len(nxt)==num and nxt<=free and all((nxt-{i})<=neighbors[i] for i in nxt)
        assert all(not E<=nxt for E in cuts)
        raw_omitted = {nodes[j] for j in nxt}
        selected = set(nodes)-raw_omitted
        assert len(selected)==k
        assert item['cover']=={'selected_original_centers':sorted(selected),'omitted_original_centers':sorted(raw_omitted)}
        cert = {**item['support_proof'],'reference_indices':ids,'chosen_chord_centers':sorted(selected)}
        lo,hi,rows,_ = verify_track(t,ids,w,selected,y,anc,cert)
        assert target<=lo<=hi
        levels.append(hi)
        widths.append(hi-lo)
        total_rows += rows
        adverse = list(map(decode,cert['adverse_errors_exact']))
        E = check_separation(t,ids,w,y,selected,target,adverse,item['new_cut'])
        cut = {loc[i] for i in E}
        assert cut<=nxt and cut not in cuts
        cuts.append(cut)
        nxt,nb,nl = cover_result(item['master'],nodes,free,neighbors,num,cuts)
        nodes_checked += nb
        leaves_checked += nl
    count = len(levels)
    assert len(P['cut_masks'])==count==rc['support_calls']==rc['new_cuts'] and count<=12
    assert P['cut_masks']==list(map(mask_of,cuts))
    status = rc['status']
    assert (status=='excluded' and nxt is None) or (status=='query_budget_exhausted' and nxt is not None and count==12)
    expected_lower = target if nxt is None else decode(old101['support_lower_exact'])
    expected_upper = min(decode(old99['global_support_interval_exact'][1]),*levels)
    assert expected_lower<=expected_upper
    assert expected_lower==decode(rc['support_lower_exact']) and expected_upper==decode(rc['support_upper_exact'])
    manifest = verify_snapshots(run,tag,P,status)
    return expected_lower,expected_upper,manifest,{'support_calls':count,'distinct_cut_masks':count,'signed_support_rows':total_rows,
        'master_nodes':nodes_checked,'leaf_proof_nodes':leaves_checked,'max_support_interval_width':float(max(widths)),
        'status':status,'target_support':float(target),'support_lower':float(expected_lower),'support_upper':float(expected_upper),
        'cut_sizes':[len(c) for c in cuts]}


def verify_controls(d):
    tests = 0
    ids = tuple(range(5))
    edges = {(0,2),(1,3),(3,4)}
    for required in (set(),{0},{0,2}):
        available = set(ids)-required
        n = [{j for j in available if j!=i and tuple(sorted((i,j))) not in edges} if i in available else set() for i in ids]
        for masks in ([],[7],[7,14],[7,14,28]):
            cuts = [unpack(m,5) for m in masks]
            for k in range(6):
                need = 5-k
                allowed = [set(x) for x in combinations(sorted(available),need)
                           if all(b in n[a] for a,b in combinations(x,2)) and not any(E<=set(x) for E in cuts)]
                proof = cover_master(list(map(mask_of,n)),mask_of(available),need,masks)
                yes,*_ = cover_result(proof,ids,available,n,need,cuts)
                assert (yes is None and not allowed) or (yes is not None and yes in allowed)
                tests += 1
    n = [set(range(4))-{i} for i in range(4)]
    good = d['three_shared_omitted_mask']
    assert good==14 and all(0 in unpack(m,4) for m in (7,11,13))
    bad = [unpack(m,4) for m in (7,11,13,14)]
    root = cover_master(list(map(mask_of,n)),15,3,[7,11,13,14])
    assert d['four_triple_cuts_blocked'] and cover_result(root,list(range(4)),set(range(4)),n,3,bad)[0] is None
    t,w,y = [ZERO,Fraction(3,8),Fraction(5,8),ONE],[ZERO,ONE,-ONE,ZERO],[ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    gate = decode(d['small_chain_target_exact'])
    assert gate==Fraction(5,8) and len(d['small_chain_cuts'])==2
    for j,c in enumerate(d['small_chain_cuts'],1):
        a,b,cert = support(t,w,(j,),y,ONE)
        assert a<=Fraction(3,4)<=b and a>gate
        p = list(map(decode,cert['adverse_errors_exact']))
        assert check_separation(t,[0,1,2,3],w,y,{j},gate,p,c)=={3-j}
    assert support(t,w,(1,2),y,ONE)[1]<gate and tests==d['exhaustive_master_decisions']==72
    return tests


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core,root = Path(__file__).parent,run.parent
    p101,p100,p99 = [root/f'round-{n}' for n in (101,100,99)]
    a101,a100,a99 = [audited_parent(p,q) for p,q in ((p101,R101_SHA),(p100,R100_SHA),(p99,R99_SHA))]
    assert d['parent_R101_result_sha256']==R101_SHA and d['parent_R101_verification_sha256']==digest(p101/'verification.json')
    assert d['raw_data_sha256']==a101['raw_data_sha256']==digest(archive)==RAW_SHA
    assert digest(core/'p95_reference_adversarial_cover.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256'] and digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={**{k:v for k,v in d.items() if k not in ('elapsed_seconds','certification_status','checkpoint_sha256')},'stage':'track_progress'}
    status = read_json(run/'status.json')
    assert status['return_code']==0 and status['pid']==8399 and Path(status['program'])==core/'p95_reference_adversarial_cover.py'
    assert read_json(run/'job.json')['args']==[str(p101)]
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert d['small_support_time_limit_seconds']==4 and d['max_support_calls_per_track']==12 and d['main_LP_reoptimizations']==0
    controls = verify_controls(d['controls'])
    case = next(r for r in a99['cases'] if r['design']=='restricted_dual_support')
    proof99 = p99/case['joint_chord_proof']
    assert digest(proof99)==case['joint_chord_proof_sha256']==a100['source_R99_proof_sha256']==d['R99_proof_sha256']
    p88 = root/'round-88'
    stock,A,b,target,_,_,score,_,pool,ids,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert rank95([rat(x)+z for x,z in zip(stock.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==a101['first_fold_outer_nm']
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    geometry,ends = exact_profiles(stock.model.coords)
    p90 = root/'round-90'/r90['design_file']
    assert digest(p90)==r90['design_sha256']
    with np.load(p90,allow_pickle=False) as F:
        np.testing.assert_array_equal(pool,F['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,F['original_constraint_input_indices'])
        refs = F['restricted_dual_support'].tolist()
    assert refs==a101['original_reference_indices']==d['original_reference_indices'] and len(refs)==112
    assert set((*ends,*ANCHORS,PEAK))<=set(refs)
    keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
    B = A[keep].tocsr()
    r90case = next(z for z in r90['cases'] if z['design']=='restricted_dual_support')
    assert model_digest(B,b[keep],stock.caps)==r90case['original_row_mask_sha256']
    theta = B.getcol(B.shape[1]-1).toarray().ravel()
    assert not np.any(theta[2*len(refs):]) and abs(stock.model.theta_signals[PEAK])==1
    previous = [audited_parent(root/f'round-{k}',h) for k,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (r93,r95,r96,r97),seals = read_sources(previous,root,'restricted_dual_support')
    assert seals==d['source_proof_sha256_93_95_96_97'] and all(s['original_reference_indices']==refs for s in (r93,r95,r96,r97))
    name = 'R89_transported'
    assert name==d['limiting_certificate']
    old,base99 = a101['certificates'][name],read_json(proof99)['certificates'][name]
    raw,slope,chord = [v['certificates'][name] for v in (r93,r95,r96)]
    assert len({x['source_certificate_sha256'] for x in (raw,slope,chord,base99)})==1
    L,N = [decode(raw[k]) for k in ('nominal_distance_lower_exact_nm','direction_l1_exact')]
    assert L+score==decode(d['margin_exact_nm'])==decode(old['margin_exact_nm'])>0
    assert N==decode(d['norm_exact'])==decode(old['norm_exact'])>0
    vals = {i:decode(u) for i,*u in chord['adverse_reference_error_per_nm']}
    assert list(vals)==refs==[r['index'] for r in raw['reference_rows']]
    rho,rnd = ZERO,ZERO
    tracks = {k:[] for k in TRACKS}
    for j,row in enumerate(raw['reference_rows']):
        i = row['index']
        k,t,f = geometry[i]
        v1,v2 = [decode(row[z]) for z in ('q_plus','q_minus')]
        exact,stored = stock.model.theta_signals[i],rat(theta[2*j])
        assert stored==-rat(theta[2*j+1])==rat(float(exact))
        assert k==row['track'] and f==decode(row['profile']) and v1<=0 and v2<=0
        assert abs(exact-stored)==decode(row['raw_float_theta_delta'])
        rho += (v1-v2)*stored
        rnd -= (v1+v2)*abs(exact-stored)
        if k in tracks:
            tracks[k].append((t,i,v1-v2,vals[i]))
        else:
            assert i in ANCHORS and vals[i]==0
    assert -rho==decode(raw['theta_residual_exact'])
    fac = geometry[PEAK][2]/N
    assert [fac*abs(rho),fac*rnd]==[decode(chord[k]) for k in ('theta_expansion_loss_exact','outward_rounding_loss_exact')]
    drift = fac*(abs(rho)+rnd)
    assert drift==decode(d['drift_loss_exact'])==decode(old['drift_loss_exact'])
    start,upper = map(decode,a101['new_global_interval_exact_nm'])
    mid = (start+upper)/2
    assert d['R101_interval_exact_nm']==a101['new_global_interval_exact_nm'] and mid==decode(d['midpoint_radius_exact_nm'])
    assert float(mid)==d['midpoint_radius_nm'] and upper==decode(old['global_upper_exact_nm'])
    others = {k:v['global_upper_exact_nm'] for k,v in a101['certificates'].items() if k!=name}
    assert d['other_certificate_upper_exact_nm']==others and all(decode(v)<mid for v in others.values())
    old_lo = {k:decode(v['support_lower_exact']) for k,v in old['tracks'].items()}
    old_hi = {k:decode(v['global_support_interval_exact'][1]) for k,v in base99['tracks'].items()}
    amount = N*((L+score)/mid-drift)
    a = (amount-sum(old_lo.values()))/(sum(old_hi.values())-sum(old_lo.values()))
    assert 0<a<1 and a==decode(d['target_mix_exact'])
    stats,manifest = {},{}
    bound_lower = bound_upper = ZERO
    for k,r in tracks.items():
        j = str(k)
        t,idx,w,y = map(list,zip(*sorted(r),strict=True))
        src,atlas = p101/old['tracks'][j]['cover_proof'],p100/a100['certificates'][name]['tracks'][j]['pair_proof']
        sig101,sig100 = digest(src),digest(atlas)
        assert sig101==old['tracks'][j]['cover_proof_sha256'] and sig100==a100['certificates'][name]['tracks'][j]['pair_proof_sha256']
        p = read_json(run/d['tracks'][j]['proof'])
        assert read_json(src)['R100_atlas_sha256']==sig100 and p['input_sha256']=={'R100_atlas':sig100,'R101_cover':sig101}
        target = old_lo[j]+a*(old_hi[j]-old_lo[j])
        assert target==decode(d['tracks'][j]['target_support_exact'])
        lo,hi,items,stats[j] = prove_track(run,j,t,idx,w,y,slope['tracks'][j],chord['tracks'][j],read_json(atlas),
                                          read_json(src),d['tracks'][j],old['tracks'][j],base99['tracks'][j],target)
        bound_lower += lo
        bound_upper += hi
        manifest.update(items)
    exact = ((L+score)/(drift+bound_upper/N),(L+score)/(drift+bound_lower/N))
    assert list(exact)==list(map(decode,d['limiting_certificate_interval_exact_nm']))
    global_end = [max(start,exact[0]),max(exact[1],*(decode(v) for v in others.values()))]
    assert global_end==list(map(decode,d['new_global_interval_exact_nm'])) and list(map(float,global_end))==d['new_global_interval_nm']
    assert (global_end[0]>=mid)==d['midpoint_attainable'] and (global_end[1]<=mid)==d['midpoint_upper_certified']
    assert a101['unchanged_equal_coverage_radius_interval_nm']==d['unchanged_equal_coverage_radius_interval_nm']
    units = verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'snapshots_sha256':manifest,'snapshot_count':len(manifest),'small_cover_controls_replayed':controls,'tracks':stats,
            'support_calls_replayed':sum(s['support_calls'] for s in stats.values()),
            'cuts_replayed':sum(s['distinct_cut_masks'] for s in stats.values()),'midpoint_nm':float(mid),
            'global_interval_nm':list(map(float,global_end)),'upper_reduction_nm':float(upper-global_end[1]),
            'target_P95_nm':float(score),'original_readouts':d['original_readouts'],**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    x = p.parse_args()
    out = verify(x.run.resolve(),x.archive)
    atomic_json(x.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='snapshots_sha256'}))


if __name__=='__main__':
    main()
