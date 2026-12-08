"""Replay the R99 budget certificates without rerunning the production optimizations."""

import argparse
from datetime import datetime
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import METHODS, QUOTAS, ZERO, support
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import replay_track, RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_half_chord_budget import verify_track, RESULT_SHA as R98_SHA
from verify_reference_lipschitz_robustness import chain, RESULT_SHA as R95_SHA


RESULT_SHA = '8b730fdf50f40d2507b7952dde409a9da3cb1ec55871b65fbfb5e463e4b95dcd'


def check_toys(controls):
    assert len(controls) == 4
    exact = (Fraction(1), Fraction(3,4), Fraction(15,32), None)
    compared = 0
    for j,item in enumerate(controls):
        t = list(map(decode,item['positions_exact']))
        a = list(map(decode,item['weights_exact']))
        if j < 3:
            assert t == [0,Fraction(3,8),Fraction(5,8),1] and a == [0,1,-1,0] and item['budget'] == j
        else:
            assert t == [0,Fraction(1,9),Fraction(2,5),Fraction(2,3),Fraction(8,9),1]
            assert a == [0,Fraction(1,3),-1,Fraction(3,4),-Fraction(1,2),0] and item['budget'] == 2
        u = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO] if j < 3 else [ZERO]*6
        cap = Fraction(1 if j < 3 else 3)
        subsets = list(combinations(range(1,len(t)-1),item['budget']))
        assert len(subsets) == item['exhaustive']
        compared += len(subsets)
        candidates = {c:support(t,a,c,u,cap)[:2] for c in subsets}
        boundary = tuple(map(min,zip(*candidates.values(),strict=True)))
        assert list(map(decode,item['exhaustive_loss_interval_exact'])) == list(boundary)
        selected = candidates[tuple(item['selected_centers'])]
        assert selected == tuple(map(decode,item['selected_loss_interval_exact']))
        assert selected[0] >= boundary[0] and selected[1] <= boundary[0]+Fraction(1,10**9)
        if exact[j] is not None:
            assert boundary[0] <= exact[j] <= boundary[1]
    return compared


def verify_attempt(run,d):
    p = run/'attempts/01'
    old,now = read_json(p/'status.json'),read_json(run/'status.json')
    review = read_json(p/'attempt-review.json')
    assert old['pid'] == 7495 and now['pid'] == 7546 and old['state'] == 'failed' and old['return_code'] == 1
    assert now['state'] == 'completed' and now['return_code'] == 0 and not (p/'results.json').exists()
    assert read_json(p/'job.json')['args'] == [str(run.parent/'round-98')]
    assert read_json(run/'job.json')['args'] == [str(run.parent/'round-98'),'--spent-seconds','15']
    assert review['scientific_result_saved'] is False and 'AssertionError' in (p/'run.log').read_text()
    for rel,key in (('program-attempt-01.py','program_sha256'),('checkpoint.json','checkpoint_sha256'),('run.log','run_log_sha256')):
        assert digest(p/rel) == review[key]
    assert digest(p/'protocol.md') == d['protocol_sha256']
    def seconds(status):
        start,end = (datetime.fromisoformat(status[k]) for k in ('started_at_utc','ended_at_utc'))
        return (end-start).total_seconds()
    reserved = d['prior_attempt_seconds_reserved']
    assert reserved == seconds(old)+1 == review['seconds_reserved_from_120_total'] == 15
    assert seconds(now)+1+reserved <= d['total_budget_seconds'] == 120
    assert 0 < d['elapsed_seconds']+reserved <= 120 and d['elapsed_seconds'] <= seconds(now)+1
    return {'first_wall_seconds':seconds(old),'retry_wall_seconds':seconds(now),
            'charged_seconds':reserved+d['elapsed_seconds'],'review_sha256':digest(p/'attempt-review.json')}


def check_track(tag,items,zero_witness,raw98,old95,old96,old97,cert,r99,L,norm,drift,tau):
    t,indices,w,y = map(list,zip(*sorted(items),strict=True))
    n = len(t)
    assert indices == r99['reference_indices'] and n-2 == (53,49)[int(tag)]
    quota = QUOTAS[int(tag)]
    assert all(abs(zero_witness[i]) <= 4*x*(1-x) for i,x in zip(indices,t,strict=True))
    s0,parts,seal = chain(zip(t,w,strict=True))
    z = old95['tracks'][tag]
    assert s0 == -sum(v*zero_witness[i] for v,i in zip(w,indices,strict=True)) == decode(z['optimal_loss_exact']) > 0
    assert (parts,seal) == (z['frontier_points'],z['exact_frontier_sha256'])
    assert all(abs(zero_witness[j]-zero_witness[i]) <= 4*(b-a)
               for i,j,a,b in zip(indices[:-1],indices[1:],t[:-1],t[1:],strict=True))
    full = decode(old96['tracks'][tag]['chord_loss_exact'])
    assert 0 < full <= s0
    stored = {i:old97['single_omissions'][str(i)] for i in indices[1:-1]}
    releases,sites,kept = replay_track(items,old96['tracks'][tag],stored,norm,L-tau,drift+full/norm+
                                     decode(old96['tracks'][str(1-int(tag))]['chord_loss_exact'])/norm)
    top = sorted(releases,key=lambda i:(-releases[i][1],i))[:quota+1]
    pivot = top[-1]
    delta = releases[pivot][1]
    assert pivot == r99['global_omission_pivot_index'] and delta == decode(r99['global_omission_pivot_increment_exact'])
    universal = full+delta
    old_intervals = []
    source = {}
    for name in METHODS:
        rule = raw98['selection_rules'][name]
        track = rule['certificates'][cert]['tracks'][tag]
        chosen = rule['selected_chord_centers'][tag]
        assert indices == track['reference_indices'] and chosen == track['chosen_chord_centers'] == r99['prior_choices'][name]
        old_intervals.append(list(map(decode,track['max_loss_interval_exact'])))
        source[name] = track
    best = tuple(min(b) for b in zip(*old_intervals,strict=True))
    tested = best
    trial = r99['candidate']
    numeric = r99['mip_diagnostic']
    assert numeric['shape'] == [3*n,6*n-8] and numeric['status'] in (0,1)
    assert numeric['elapsed_seconds'] <= 8.25
    rows = points = compared = 0
    difference = None
    if trial is not None:
        chosen = trial['selected_chord_centers']
        assert len(chosen) == len(set(chosen)) == quota and set(chosen) <= set(indices[1:-1])
        if trial['reused_R98_rule'] is None:
            assert all(q['chosen_chord_centers'] != chosen for q in source.values())
            replay = {**trial['certificate'],'reference_indices':indices,'chosen_chord_centers':chosen}
            lo,hi,rows,points = verify_track(t,indices,w,chosen,y,s0,replay)
            compared = 1
        else:
            archived = source[trial['reused_R98_rule']]
            assert archived['chosen_chord_centers'] == chosen
            lo,hi = map(decode,archived['max_loss_interval_exact'])
        tested = min(tested[0],lo),min(tested[1],hi)
        difference = abs(float(lo/s0)-numeric['normalized_incumbent'])
    bounds = {'baseline':(max(best[0],universal),best[1]),'tested':(max(tested[0],universal),tested[1]),
              'global':(universal,tested[1])}
    for label,(a,b) in bounds.items():
        assert full <= a <= b <= s0 and [a,b] == list(map(decode,r99[label+'_support_interval_exact']))
    stats = {'new_support_LPs_replayed':compared,'new_signed_rows_replayed':rows,'new_witness_positions_replayed':points,
             'single_omissions_replayed':len(releases),'omission_positions_replayed':sites,'retained_chords_replayed':kept,
             'zero_chord_chains_replayed':1}
    return bounds,stats,difference


def verify(run,archive):
    core = Path(__file__).parent
    d = checked_result(run,RESULT_SHA)
    assert d['certification_status'] == 'completed' and d['main_LP_reoptimizations'] == 0
    assert d['candidate_MIP_seconds'] == 8 and d['small_support_LP_seconds'] == 4
    assert digest(archive) == d['raw_data_sha256'] == RAW_SHA
    assert digest(core/'p95_reference_joint_chord_selection.py') == d['program_sha256']
    assert digest(core/'protocol.md') == digest(run/'protocol.md') == d['protocol_sha256']
    assert digest(core/'theory.md') == d['theory_sha256']
    assert digest(run/'checkpoint.json') == d['checkpoint_sha256']
    assert all(v == read_json(run/'checkpoint.json')[k] for k,v in d.items() if k not in ('elapsed_seconds','certification_status','checkpoint_sha256'))
    attempt = verify_attempt(run,d)
    toy_count = check_toys(d['controls'])
    r = run.parent
    p = r/'round-98'
    parent = audited_parent(p,R98_SHA)
    assert d['parent_R98_result_sha256'] == R98_SHA and d['parent_R98_verification_sha256'] == digest(p/'verification.json')
    ancestors = [audited_parent(r/f'round-{k}',h) for k,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    p88 = r/'round-88'
    stock,A,b,target,_,_,score,_,pool,ids,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(r/'round-90',R90_SHA)
    assert model_digest(A,b,stock.caps) == r90['parent_224_raw_system_sha256']
    assert rank95([rat(x)+z for x,z in zip(stock.center,target,strict=True)]) == score == decode(d['target_P95_exact_nm'])
    tau = -score
    assert tau > 0 and float(tau) == d['sign_margin_nm'] == parent['sign_margin_nm']
    profile,ends = exact_profiles(stock.model.coords)
    table = r/'round-90'/r90['design_file']
    assert digest(table) == r90['design_sha256']
    with np.load(table,allow_pickle=False) as f:
        np.testing.assert_array_equal(ids,f['original_constraint_input_indices'])
        np.testing.assert_array_equal(pool,f['original_224_reference_indices'])
        designs = {k:f[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    assert list(designs) == [v['design'] for v in d['cases']]
    layouts = {}
    diagnostics = []
    counts = {}
    statuses = []
    for c in d['cases']:
        name = c['design']
        refs = designs[name]
        assert len(refs) == c['reference_readouts'] == 112 and set((*ends,*ANCHORS,PEAK)) <= set(refs)
        assert c['chords_by_track'] == list(QUOTAS)
        bundle = []
        seals = []
        for k,key,x in zip((93,95,96,97,98,99),('proof','chain_proof','chord_proof','omission_proof','half_chord_proof','joint_chord_proof'),(*ancestors,parent,d),strict=True):
            entry = next(t for t in x['cases'] if t['design'] == name)
            path = r/f'round-{k}'/entry[key]
            assert digest(path) == entry[key+'_sha256']
            out = read_json(path)
            assert out['original_reference_indices'] == refs
            bundle.append(out)
            seals.append(digest(path))
        raw,slope,full,omit,old,out = bundle
        assert out['source_proof_sha256_93_95_96_97'] == seals[:4] == old['source_proof_sha256_93_95_96_97']
        assert out['half_chord_proof_sha256'] == seals[4]
        assert out['R90_original_224_row_sha256'] == r90['parent_224_raw_system_sha256']
        keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
        B = A[keep].tocsr()
        assert model_digest(B,b[keep],stock.caps) == next(t for t in r90['cases'] if t['design']==name)['original_row_mask_sha256']
        theta = B.getcol(B.shape[1]-1).toarray().ravel()
        assert not np.any(theta[2*len(refs):]) and abs(stock.model.theta_signals[PEAK]) == 1
        values = []
        nodes = []
        wins = {}
        for key,z in out['certificates'].items():
            a,s,f,o = [t['certificates'][key] for t in (raw,slope,full,omit)]
            assert len({t['source_certificate_sha256'] for t in (a,s,f,o,z)}) == 1
            L = decode(a['nominal_distance_lower_exact_nm'])
            norm = decode(a['direction_l1_exact'])
            assert L == decode(f['nominal_distance_lower_exact_nm']) > tau and norm == decode(f['l1_direction_exact']) > 0
            tracks = {k:[] for k in TRACKS}
            amp = noise = ZERO
            zs = {i:decode(v) for i,*v in s['adverse_reference_error_per_nm']}
            zf = {i:decode(v) for i,*v in f['adverse_reference_error_per_nm']}
            assert refs == list(zs) == list(zf) == [v['index'] for v in a['reference_rows']]
            for j,row in enumerate(a['reference_rows']):
                i = row['index']
                k,t,cap = profile[i]
                assert k == row['track'] and cap == decode(row['profile'])
                u,v = decode(row['q_plus']),decode(row['q_minus'])
                x = rat(theta[2*j])
                exact = stock.model.theta_signals[i]
                assert u <= 0 and v <= 0 and x == -rat(theta[2*j+1]) == rat(float(exact))
                error = abs(exact-x)
                assert error == decode(row['raw_float_theta_delta'])
                amp += (u-v)*x
                noise -= (u+v)*error
                if k in tracks:
                    tracks[k].append((t,i,u-v,zf[i]))
                else:
                    assert i in ANCHORS and zs[i] == zf[i] == 0
            scale = profile[PEAK][2]/norm
            assert -amp == decode(a['theta_residual_exact'])
            assert [scale*abs(amp),scale*noise] == [decode(f[x]) for x in ('theta_expansion_loss_exact','outward_rounding_loss_exact')]
            drift = scale*(abs(amp)+noise)
            ranges = []
            for k,items in tracks.items():
                q = z['tracks'][str(k)]
                bins,stats,err = check_track(str(k),items,zs,old,s,f,o,key,q,L,norm,drift,tau)
                ranges.append(bins)
                for metric,count in stats.items():
                    counts[metric] = counts.get(metric,0)+count
                diagnostics.append(err)
                nodes.append(q['mip_diagnostic']['status'])
            radius = {}
            for field in ('baseline','tested','global'):
                lo,hi = map(sum,zip(*(q[field] for q in ranges),strict=True))
                rad = tuple((L-tau)/(s0/norm+drift) for s0 in (hi,lo))
                assert list(map(encode_step,rad)) == z['radius_intervals_exact_nm'][field]
                radius[field] = rad
            values.append(radius)
            wins[key] = float(radius['global'][1])
        assert nodes == c['main_mip_statuses']
        statuses.extend(nodes)
        R0 = max(decode(v['no_chords_radius_exact_nm']) for v in omit['certificates'].values())
        Rn = max(decode(v['all_chords_radius_exact_nm']) for v in omit['certificates'].values())
        assert [float(R0),float(Rn)] == [c['nominal_bases_nm'][x] for x in ('no_chords','all_chords')]
        endpoints = {k:list(map(max,zip(*(v[k] for v in values),strict=True))) for k in values[0]}
        assert {k:list(map(encode_step,v)) for k,v in endpoints.items()} == c['radius_intervals_exact_nm']
        assert {k:list(map(float,v)) for k,v in endpoints.items()} == c['radius_intervals_nm']
        assert {k:[float((x-R0)/(Rn-R0)) for x in v] for k,v in endpoints.items()} == c['gain_fraction_intervals']
        decision = endpoints['tested'][0] > endpoints['baseline'][1]
        assert decision == c['strict_improvement_over_baseline']
        layouts[name] = {'proof_sha256':seals[-1],'intervals_nm':c['radius_intervals_nm'],
                         'strict_improvement':decision,'per_certificate_global_upper_nm':wins}
    units = verify_acquisition_units(r)
    assert d['registered_R39_acquisitions'] == units['registered_R39_acquisitions'] == 18
    assert d['prior_R55_replay_ids'] == units['prior_R55_replay_ids'] and d['new_real_acquisitions'] == 0
    assert d['original_readouts'] == {'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','layouts':layouts,
            'retry':attempt,'toy_subsets_checked':toy_count,'mip_statuses':statuses,
            'max_normalized_numeric_support_difference':max(e for e in diagnostics if e is not None),
            'original_readouts':d['original_readouts'],'target_P95_nm':float(score),**counts,**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    x = p.parse_args()
    result = verify(x.run.resolve(),x.archive)
    atomic_json(x.output,result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
