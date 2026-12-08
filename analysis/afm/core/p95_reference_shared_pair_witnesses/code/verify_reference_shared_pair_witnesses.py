"""Independently replay R106 in original coordinates without re-solving any LP."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import read_sources
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_half_chord_budget import verify_track
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_omission_vertex_cover import check_dag, slots, unpack
from verify_reference_pooled_budget import base_support, optimum, proof_profile, record, segment, RESULT_SHA as R105_SHA


RESULT_SHA = 'c6025947c606221a8bca61cb0d080db5301fc1270fd3155be1f4e4e81e0a25be'
OLD_METHOD = 'segment_breakpoints'
METHODS = ('original_direction', 'shared_directions')


def verify_controls(saved):
    t = [Fraction(i, 5) for i in range(6)]
    u = [Fraction(x, 5) for x in (0, -1, -2, 2, 1, 0)]
    specs = (
        ((0, 0, 1, -1, 0, 0), 1, Fraction(48, 125), Fraction(4, 5), True),
        ((0, -1, 0, 1, 0, 0), -1, Fraction(72, 125), Fraction(3, 5), True),
        ((0, -1, 0, 0, 0, 0), -1, Fraction(16, 25), Fraction(1, 5), False),
    )
    for (w, sign, bound, loss, gain), row in zip(specs, saved['sign_transfer'], strict=True):
        jump = [sum(a * (min(x, s) - x*s) for x, a in zip(t, w, strict=True)) for s in t[1:-1]]
        assert bound == sum(Fraction(8, 5)*abs(x) for x in jump)
        v = [sign * x for x in u]
        slope = [5*(b-a) for a, b in zip(v[:-1], v[1:], strict=True)]
        assert max(map(abs, slope)) == 4 and all(abs(a)<=4*x*(1-x) for x, a in zip(t, v, strict=True))
        failed = [i for i, (a, b) in enumerate(zip(slope[:-1], slope[1:], strict=True), 1) if abs(b-a)>Fraction(8, 5)]
        assert failed == [2, 3] and optimum(w, v) == loss
        assert row == {'orientation':sign, 'full_support':encode_step(bound), 'endpoint_loss':encode_step(loss),
                       'omitted_centers':failed, 'gain':gain}
    a, b = [saved[f'two_omissions_{x}'] for x in ('before','after')]
    assert unpack(a['omitted_mask'], 4) == {0, 1} and a['proof_root'] is None and not a['proof_nodes']
    assert b['omitted_mask'] is None
    return check_dag(b['proof_nodes'], b['proof_root'], set(range(4)), 2, [set() for _ in range(4)])


def source_tracks(d, prior, root):
    old = audited_parent(prior, R105_SHA)
    aud = read_json(prior/'verification.json')
    assert digest(prior/'verification.json') == d['R105_verification_sha256']
    assert aud['result_sha256'] == d['R105_result_sha256'] == R105_SHA
    assert aud['verification_status'] == 'completed' and aud['source_archive_sha256'] == RAW_SHA
    p88 = root/'round-88'
    stock, A, b, target, _, _, score, _, pool, ids, *_ = stock_coverage(p88, checked_result(p88, R88_SHA))
    r90 = checked_result(root/'round-90', R90_SHA)
    assert score == rank95([rat(x)+e for x,e in zip(stock.center,target,strict=True)]) == decode(d['target_P95_exact_nm']) < 0
    assert d['target_P95_exact_nm']==old['target_P95_exact_nm'] and d['midpoint_radius_exact_nm']==old['midpoint_radius_exact_nm']
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    profiles, ends = exact_profiles(stock.model.coords)
    auxiliary = [audited_parent(root/f'round-{j}', h) for j,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw, slope, chord, _), seals = read_sources(auxiliary, root, 'restricted_dual_support')
    table = root/'round-90'/r90['design_file']
    assert digest(table) == r90['design_sha256']
    with np.load(table, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['original_224_reference_indices'], pool)
        np.testing.assert_array_equal(z['original_constraint_input_indices'], ids)
        refs = z['restricted_dual_support'].tolist()
    assert refs == d['original_reference_indices'] == old['original_reference_indices'] and len(refs)==112
    assert set((*ends, *ANCHORS, PEAK))<=set(refs)
    assert seals==d['source_proof_sha256_93_95_96_97']==old['source_proof_sha256_93_95_96_97']
    keep = np.repeat((ids>=702)|np.isin(ids,refs),2)
    B = A[keep].tocsr()
    assert model_digest(B,b[keep],stock.caps)==next(x['original_row_mask_sha256'] for x in r90['cases'] if x['design']=='restricted_dual_support')
    tilt = B.getcol(B.shape[1]-1).toarray().ravel()
    assert not np.any(tilt[2*len(refs):]) and abs(stock.model.theta_signals[PEAK])==1
    result = {}
    for name, data in old['certificates'].items():
        src, source_full = raw['certificates'][name], chord['certificates'][name]
        values = {i:decode(q) for i,*q in source_full['adverse_reference_error_per_nm']}
        tracks = {0:[], 1:[]}
        raw_tilt = rounding = Fraction(0)
        for j, (i,z) in enumerate(zip(refs,src['reference_rows'],strict=True)):
            k,t,f = profiles[i]
            a,b = decode(z['q_plus']),decode(z['q_minus'])
            c = rat(tilt[2*j])
            delta = abs(c-stock.model.theta_signals[i])
            assert i==z['index'] and k==z['track'] and f==decode(z['profile']) and a<=0 and b<=0
            assert c==-rat(tilt[2*j+1]) and delta==decode(z['raw_float_theta_delta'])
            raw_tilt += (a-b)*c
            rounding -= (a+b)*delta
            if k in tracks:
                tracks[k].append((t,i,a-b,values[i]))
            else:
                assert i in ANCHORS and values[i]==0
        M, N, extra = (decode(data[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact'))
        assert M==decode(src['nominal_distance_lower_exact_nm'])+score and N==decode(src['direction_l1_exact'])
        assert extra==profiles[PEAK][2]*(abs(raw_tilt)+rounding)/N
        assert [profiles[PEAK][2]*x/N for x in (abs(raw_tilt),rounding)]==[decode(source_full[k]) for k in ('theta_expansion_loss_exact','outward_rounding_loss_exact')]
        t, idx, w, u = map(list,zip(*sorted(tracks[0]),strict=True))
        assert len(idx)==55 and len(tracks[1])==51
        previous = d['R105_track0_proofs'][name]
        assert previous==data['tracks']['0']['proofs'][OLD_METHOD]
        path = prior/previous['file']
        assert digest(path)==previous['sha256']==aud['proof_files_sha256'][path.name]
        proof = read_json(path)
        bank = {tuple(row['omission_centers']):row for row in proof['one_and_two_point_witnesses']}
        ids0 = set(idx[1:-1])
        assert proof['centers']==idx[1:-1] and set(bank)=={(j,) for j in ids0}|set(combinations(sorted(ids0),2))
        f = [decode(z['lower_exact']) for z in proof['profile']]
        h = [decode(z['upper_exact']) for z in proof['upper_witnesses']]
        assert f==list(map(decode,data['tracks']['0']['lower_profiles'][OLD_METHOD]))
        assert h==list(map(decode,data['tracks']['0']['upper_exact']))
        full = base_support(t,w,u)
        zero = decode(slope['certificates'][name]['tracks']['0']['optimal_loss_exact'])
        assert full==decode(proof['full_exact']) and zero==decode(proof['zero_chord_exact'])
        result[name] = dict(t=t,ids=idx,w=w,base=u,full=full,zero=zero,bank=bank,margin=M,norm=N,extra=extra,
                            lower0=f, upper0=h, proof=proof, parent=previous,
                            lower1=list(map(decode,data['tracks']['1']['lower_profiles'][OLD_METHOD])),
                            upper1=list(map(decode,data['tracks']['1']['upper_exact'])))
    a,b = result.values()
    assert a['t']==b['t'] and a['ids']==b['ids']
    return old,result


def verify_plan(plan, old, sources):
    mid = decode(old['midpoint_radius_exact_nm'])
    assert plan['midpoint_radius_exact_nm']==old['midpoint_radius_exact_nm']
    prior = old['comparison'][OLD_METHOD]['all_certificate_allocation_bounds']
    remaining = [q for q in prior if decode(q['upper_exact_nm'])>mid]
    assert len(remaining)==len(plan['prior_graph_covers'])==36
    rank = {n:{} for n in sources}
    for pre,row in zip(remaining,plan['prior_graph_covers'],strict=True):
        name = pre['certificate']
        c = sources[name]
        a,b = pre['allocation']
        cap = c['norm']*(c['margin']/mid-c['extra'])-c['lower1'][b]
        top = decode(pre['upper_exact_nm'])
        ids = c['ids'][1:-1]
        singles = {g[0]:decode(x['support_exact']) for g,x in c['bank'].items() if len(g)==1}
        pairs = {g:decode(x['support_exact']) for g,x in c['bank'].items() if len(g)==2}
        legal, links = slots(ids, cap, singles, pairs)
        cover = row['graph_proof']
        mask = unpack(cover['omitted_mask'],len(ids))
        omitted = [i for j,i in enumerate(ids) if j in mask]
        assert all((mask-{i})<=links[i] for i in mask)
        assert len(mask)==len(ids)-a and mask<=legal and a<27 and cap>c['lower0'][a]
        assert omitted==row['omitted'] and not cover['proof_nodes'] and cover['proof_root'] is None
        assert row['prior_upper_exact_nm']==pre['upper_exact_nm'] and row['certificate']==name and row['allocation']==[a,b]
        assert cap==decode(row['track_threshold_exact'])
        for pair in combinations(sorted(omitted),2):
            hits, peak = rank[name].get(pair,(0,Fraction(0)))
            rank[name][pair] = hits+1, max(peak,top)
    first = max(remaining,key=lambda row:decode(row['upper_exact_nm']))['certificate']
    assert first==plan['start_direction']=='R90_reoptimized'
    order = [first,*[n for n in sources if n!=first]]
    used = set()
    for j,row in enumerate(plan['queries'],1):
        name = order[(j-1)%2]
        table = rank[name]
        p = min((ab for ab in table if ab not in used),key=lambda ab:(-table[ab][0],-table[ab][1],ab))
        c,b = table[p]
        assert row=={'query':j,'direction':name,'omitted_pair':list(p),'prior_omission_masks_containing_pair':c,
                     'prior_upper_exact_nm':encode_step(b)}
        used.add(p)
    assert len(used)==96 and plan['queries'][0]['omitted_pair']==[9,135]


def replay_queries(run, d, plan, source, seals):
    banks = {m:{n:dict(z['bank']) for n,z in source.items()} for m in METHODS}
    counts = dict(primal_positions=0, signed_LP_rows=0, endpoint_assessments=0, line_evaluations=0,
                  strictly_adverse_cross_endpoints=0, cross_line_scores=0, fallback_to_full=0)
    for frozen, receipt in zip(plan['queries'],d['support_queries'],strict=True):
        assert all(receipt[k]==v for k,v in frozen.items())
        pid, name = frozen['query'],frozen['direction']
        c = source[name]
        file = run/receipt['file']
        assert file.name==f'query-{pid:03d}-proof.json' and digest(file)==receipt['sha256']
        seals[file.name] = receipt['sha256']
        info = read_json(file)
        assert all(info[k]==v for k,v in frozen.items())
        pair = set(frozen['omitted_pair'])
        kept = [i for i in c['ids'][1:-1] if i not in pair]
        assert info['retained_original_centers']==kept and len(kept)==51
        proof = info['support']
        assert receipt['solver_status']==proof['solver_status']==0 and receipt['witness_source']==proof['witness_source']
        counts['fallback_to_full'] += proof['witness_source']=='verified_all_chords'
        lo, hi, nr, nu = verify_track(c['t'],c['ids'],c['w'],set(kept),c['base'],c['zero'],
                                     {**proof,'reference_indices':c['ids'],'chosen_chord_centers':sorted(kept)})
        assert c['full']<=lo<=hi<=c['zero']
        counts['signed_LP_rows']+=nr
        counts['primal_positions']+=nu
        u = list(map(decode,proof['adverse_errors_exact']))
        assessments = []
        for n,z in source.items():
            for sign in (1,-1):
                y = [sign*x for x in u]
                value = optimum(z['w'],y)
                points = []
                counts['endpoint_assessments']+=1
                if value>z['full']:
                    counts['strictly_adverse_cross_endpoints']+=int(n!=name)
                    for a,E,g in segment(z['t'],z['ids'],z['w'],z['base'],y):
                        counts['line_evaluations']+=1
                        assert set(E)<=pair
                        if not E or g<=z['full']:
                            continue
                        data = {'query':pid,'solve_direction':name,'sign':sign,'line_parameter_exact':encode_step(a)}
                        record(banks[METHODS[1]][n],E,g,data)
                        if n==name:
                            record(banks[METHODS[0]][n],E,g,data)
                        else:
                            counts['cross_line_scores']+=1
                        points.append({'alpha_exact':encode_step(a),'omission_centers':E,'loss_exact':encode_step(g)})
                assessments.append({'certificate':n,'sign':sign,'loss_exact':encode_step(value),'points':points})
        assert assessments==info['assessments']
    return banks,counts


def verify_allocation_bounds(d, old, sources, floors):
    mid = decode(d['midpoint_radius_exact_nm'])
    saved = old['comparison'][OLD_METHOD]
    result = {}
    prior_rows = saved['all_certificate_allocation_bounds']
    for method in METHODS:
        reconstructed = []
        for n,t in sources.items():
            for a in range(2,52):
                b = 51-a
                upper = t['margin']/(t['extra']+(floors[method][n][a]+t['lower1'][b])/t['norm'])
                lower = t['margin']/(t['extra']+(t['upper0'][a]+t['upper1'][b])/t['norm'])
                reconstructed.append({'certificate':n,'allocation':[a,b],'lower_exact_nm':encode_step(lower),
                                      'upper_exact_nm':encode_step(upper),'lower_nm':float(lower),'upper_nm':float(upper)})
        info = d['comparison'][method]
        assert reconstructed==info['bounds'] and len(reconstructed)==len(prior_rows)==100
        h0 = [decode(q['upper_exact_nm']) for q in prior_rows]
        h1 = [decode(q['upper_exact_nm']) for q in reconstructed]
        l1 = [decode(q['lower_exact_nm']) for q in reconstructed]
        assert all(x==y['lower_exact_nm'] for x,y in zip(map(encode_step,l1),prior_rows,strict=True))
        assert all(l<=a<=b for l,a,b in zip(l1,h1,h0,strict=True))
        lo = max(max(l1),decode(saved['pooled_interval_exact_nm'][0]))
        top = max(h1)
        assert info['worst_upper']==reconstructed[h1.index(top)]
        assert info['pooled_interval_exact_nm']==list(map(encode_step,(lo,top))) and info['pooled_interval_nm']==list(map(float,(lo,top)))
        left = [row for row,end in zip(reconstructed,h1,strict=True) if end>mid]
        assert info['certificate_allocations_unexcluded']==len(left)
        assert info['distinct_allocations_unexcluded']==len({tuple(q['allocation']) for q in left})
        assert info['midpoint_upper_survives']==(top<=mid)
        result[method] = {'pooled_interval_nm':info['pooled_interval_nm'],
                          'pooled_interval_exact_nm':info['pooled_interval_exact_nm'],
                          'worst_upper':info['worst_upper'],
                          'strict_improvements_over_R105':sum(a<b for a,b in zip(h1,h0,strict=True)),
                          'remaining':{n:[q['allocation'][0] for q in left if q['certificate']==n] for n in sources},
                          'remaining_combinations':len(left),'remaining_splits':info['distinct_allocations_unexcluded']}
    a,b = (d['comparison'][m] for m in METHODS)
    diff = [decode(q['upper_exact_nm'])-decode(r['upper_exact_nm']) for q,r in zip(a['bounds'],b['bounds'],strict=True)]
    assert min(diff)>=0 and a['pooled_interval_exact_nm']==b['pooled_interval_exact_nm']
    assert a['certificate_allocations_unexcluded']-b['certificate_allocations_unexcluded']==d['extra_combinations_excluded_by_sharing']==0
    return result, {'additional_strict_individual_improvements':sum(v>0 for v in diff),
                    'largest_additional_individual_improvement_nm':float(max(diff)),
                    'extra_combinations_excluded':d['extra_combinations_excluded_by_sharing']}


def verify(run, archive):
    d = checked_result(run, RESULT_SHA)
    core = Path(__file__).resolve().parent
    prior = run.parent/'round-105'
    receipt = read_json(run/'status.json')
    job = read_json(run/'job.json')
    prog = core/'p95_reference_shared_pair_witnesses.py'
    assert job['program']==receipt['program']==str(prog) and job['args']==[str(prior)]
    assert receipt['pid']==10505 and receipt['return_code']==0
    assert digest(prog)==d['program_sha256'] and digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(run/'protocol.md')==digest(core/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256']
    final_only = ('analysis_status','new_support_solves','extra_combinations_excluded_by_sharing','checkpoint_sha256','wall_seconds')
    assert read_json(ck)=={**{k:v for k,v in d.items() if k not in final_only},'stage':'graph_proofs'}
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_budget_seconds']==120
    assert d['reserved_proof_seconds']==20 and d['per_query_seconds']==4 and d['selected_total_chords']==51
    assert d['new_support_solves']==len(d['support_queries'])==96 and d['main_LP_reoptimizations']==0
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    toy_nodes = verify_controls(d['controls'])
    old,sources = source_tracks(d,prior,run.parent)
    assert d['first_fold_outer_nm']==old['first_fold_outer_nm']
    plan = run/d['query_plan']['file']
    assert plan.name=='query-plan.json' and digest(plan)==d['query_plan']['sha256'] and d['query_plan']['length']==96
    frozen = read_json(plan)
    verify_plan(frozen,old,sources)
    seals = {plan.name:d['query_plan']['sha256']}
    banks, counts = replay_queries(run,d,frozen,sources,seals)
    assert set(seals)-{plan.name}=={p.name for p in run.glob('query-*-proof.json')}
    floors = {m:{} for m in METHODS}
    graph_counts = {}
    for n,x in sources.items():
        graph_counts[n] = {}
        for m in METHODS:
            meta = d['graph_proofs'][n][m]
            path = run/meta['file']
            assert digest(path)==meta['sha256']
            seals[path.name] = meta['sha256']
            proof = read_json(path)
            assert proof['original_reference_indices']==x['ids'] and proof['certificate']==n and proof['method']==m and proof['parent']==x['parent']
            ids = x['ids'][1:-1]
            bank = banks[m][n]
            floor, nodes = proof_profile({**proof,'inherited_lower_exact':list(map(encode_step,x['lower0'])),
                                          'centers':ids,'upper_witnesses':x['proof']['upper_witnesses']},
                                         ids,bank,x['lower0'],x['proof']['upper_witnesses'])
            changed = sum(decode(v['support_exact'])>decode(x['bank'][g]['support_exact']) for g,v in bank.items())
            assert changed==meta['stronger_scores']
            graph_counts[n][m]={'integer_proof_nodes':nodes,'stronger_witnesses':changed,'checked_quotas':len(floor)}
            floors[m][n]=floor
    assert set(seals)=={p.name for p in [plan,*sorted(run.glob('query-*-proof.json')),*sorted(run.glob('*-track-0-*.json'))]}
    comparison, gains = verify_allocation_bounds(d,old,sources,floors)
    units = verify_acquisition_units(run.parent)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':seals,
            'proof_files_replayed':len(seals),'query_LPs_replayed':96,'sealed_starting_covers':36,'allocations_checked':50,
            'support_replay':counts,'graph_replay':graph_counts,'small_graph_proof_nodes':toy_nodes,
            'comparison':comparison,'sharing_effect':gains,**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    result = verify(a.run.resolve(),a.archive)
    atomic_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
