"""Compare direction-specific and shared exact error witnesses on AFM track 0."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, ONE, TOTAL_BUDGET, ZERO, dot, lp_rows, support
from p95_reference_omission_vertex_cover import clique_decision, replay
from p95_reference_pooled_budget import add_witness, complement, original_design, plane, support_floors
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import ANCHORS, RAW_SHA, audited_parent, read_json
from verify_reference_pair_omission_bound import green


R105_SHA = '5c79db5b8e17fcbf2e85874d79111c204b7260bceb99b157db5bedc4299f2046'
R105_VERIFICATION_SHA = '9e222d1a009b5f7c4199031ab28ab58deb96f834cf50cae124c783d62e506b1e'
OLD_METHOD = 'segment_breakpoints'
METHODS = ('original_direction', 'shared_directions')
QUERIES_PER_DIRECTION = 48
RESERVED_PROOF_SECONDS = 20


def loss_levels(bank):
    return {group: decode(item['support_exact']) for group, item in bank.items()}


def controls():
    t = [Fraction(i, 5) for i in range(6)]
    ids = list(range(6))
    u = [ZERO, -Fraction(1, 5), -Fraction(2, 5), Fraction(2, 5), Fraction(1, 5), ZERO]
    weights = [list(map(Fraction, w)) for w in ((0, 0, 1, -1, 0, 0), (0, -1, 0, 1, 0, 0), (0, -1, 0, 0, 0, 0))]
    expected = [(Fraction(48, 125), Fraction(4, 5)), (Fraction(72, 125), Fraction(3, 5)), (Fraction(16, 25), Fraction(1, 5))]
    results = []
    for i, (w, (full, best)) in enumerate(zip(weights, expected, strict=True)):
        gamma = [sum((a * green(x, s) for x, a in zip(t, w, strict=True)), ZERO) for s in t[1:-1]]
        jumps = [Fraction(8, 5) * ((g > 0) - (g < 0)) for g in gamma]
        base = [-sum((d * green(x, s) for d, s in zip(jumps, t[1:-1], strict=True)), ZERO) for x in t]
        orientation = 1 if i == 0 else -1
        scored = [orientation * y for y in u]
        endpoint = plane(t, ids, w, base, scored)[-1]
        assert -dot(w, base) == full and endpoint == (ONE, (2, 3), best)
        assert (best > full) == (i < 2)
        results.append({'orientation': orientation, 'full_support': encode_step(full), 'endpoint_loss': encode_step(best),
                        'omitted_centers': [2, 3], 'gain': best > full})
    graph_ids = [0, 1, 2, 3]
    graph = {ab: ONE for ab in combinations(graph_ids, 2) if ab != (0, 1)}
    initial_free, initial_adj = complement(graph_ids, graph, ONE)
    before = clique_decision(initial_adj, initial_free, 2)
    replay(initial_adj, initial_free, 2, before)
    graph[0, 1] = ONE
    free, adj = complement(graph_ids, graph, ONE)
    after = clique_decision(adj, free, 2)
    replay(adj, free, 2, after)
    assert before['omitted_mask'] == 3 and after['omitted_mask'] is None
    return {'sign_transfer': results, 'two_omissions_before': before, 'two_omissions_after': after}


def load_track(parent, old, state):
    raw, adjacent, full, prof = original_design(parent, state)
    track = {}
    for name, certificate in old['certificates'].items():
        source = full['certificates'][name]
        error = {i: decode(q) for i, *q in source['adverse_reference_error_per_nm']}
        rows = []
        for entry in raw['certificates'][name]['reference_rows']:
            i = entry['index']
            k, t, _ = prof[i]
            if k == 0:
                rows.append((t, i, decode(entry['q_plus']) - decode(entry['q_minus']), error[i]))
            elif i in ANCHORS:
                assert error[i] == 0
        t, ids, w, base = map(list, zip(*sorted(rows), strict=True))
        track0 = certificate['tracks']['0']
        saved = track0['proofs'][OLD_METHOD]
        proof_file = parent / saved['file']
        assert digest(proof_file) == saved['sha256']
        proof = read_json(proof_file)
        floor = list(map(decode, track0['lower_profiles'][OLD_METHOD]))
        support_at_full = -dot(w, base)
        support_at_zero = decode(adjacent['certificates'][name]['tracks']['0']['optimal_loss_exact'])
        bank = {tuple(item['omission_centers']): item for item in proof['one_and_two_point_witnesses']}
        assert ids[1:-1] == proof['centers'] and len(ids) == 55
        assert floor == [decode(item['lower_exact']) for item in proof['profile']]
        assert support_at_full == decode(proof['full_exact']) and support_at_zero == decode(proof['zero_chord_exact'])
        track[name] = dict(t=t, ids=ids, w=w, base=base, floor=floor, full=support_at_full,
                           zero=support_at_zero, bank=bank, parent_proof=saved)
    a, b = track.values()
    assert a['t'] == b['t'] and a['ids'] == b['ids']
    assert len(old['comparison'][OLD_METHOD]['all_certificate_allocation_bounds']) == 100
    return track


def freeze_queries(old, track):
    mid = decode(old['midpoint_radius_exact_nm'])
    rows = old['comparison'][OLD_METHOD]['all_certificate_allocation_bounds']
    rank = {name: {} for name in track}
    masks = []
    for row in rows:
        upper = decode(row['upper_exact_nm'])
        if upper <= mid:
            continue
        name = row['certificate']
        k0, k1 = row['allocation']
        item = track[name]
        original = old['certificates'][name]
        M, N, drift = (decode(original[key]) for key in ('margin_exact_nm', 'norm_exact', 'drift_loss_exact'))
        track1_low = decode(original['tracks']['1']['lower_profiles'][OLD_METHOD][k1])
        goal = N * (M / mid - drift) - track1_low
        assert goal > item['floor'][k0] and k0 < 27
        ids = item['ids'][1:-1]
        free, adj = complement(ids, loss_levels(item['bank']), goal)
        need = len(ids) - k0
        candidate = clique_decision(adj, free, need)
        replay(adj, free, need, candidate)
        mask = candidate['omitted_mask']
        assert mask is not None
        omitted = [i for j, i in enumerate(ids) if mask & (1 << j)]
        assert len(omitted) == need
        masks.append({'certificate': name, 'allocation': [k0, k1], 'track_threshold_exact': encode_step(goal),
                      'prior_upper_exact_nm': row['upper_exact_nm'], 'omitted': omitted, 'graph_proof': candidate})
        for pair in combinations(sorted(omitted), 2):
            count, bound = rank[name].get(pair, (0, ZERO))
            rank[name][pair] = (count + 1, max(bound, upper))
    assert len(masks) == 36
    first = max(masks, key=lambda item: decode(item['prior_upper_exact_nm']))['certificate']
    order = sorted(rank, key=lambda name: name != first)
    queues = {name: iter(sorted(bank, key=lambda p: (-bank[p][0], -bank[p][1], p))) for name, bank in rank.items()}
    unique = set()
    plan = []
    for _ in range(QUERIES_PER_DIRECTION):
        for name in order:
            pair = next(p for p in queues[name] if p not in unique)
            unique.add(pair)
            count, largest = rank[name][pair]
            plan.append({'query': len(plan) + 1, 'direction': name, 'omitted_pair': list(pair),
                         'prior_omission_masks_containing_pair': count, 'prior_upper_exact_nm': encode_step(largest)})
    return {'midpoint_radius_exact_nm': old['midpoint_radius_exact_nm'], 'start_direction': first,
            'prior_graph_covers': masks, 'queries': plan}


def transfer_query(row, track, banks):
    name, pair = row['direction'], row['omitted_pair']
    origin = track[name]
    id_set = set(pair)
    kept = [j for j, i in enumerate(origin['ids'][1:-1], 1) if i not in id_set]
    assert len(kept) == 51
    _, _, fit = support(origin['t'], origin['w'], kept, origin['base'], origin['zero'])
    u = list(map(decode, fit['adverse_errors_exact']))
    assessments = []
    for target, item in track.items():
        for sign in (1, -1):
            oriented = [sign * y for y in u]
            loss = -dot(item['w'], oriented)
            if loss <= item['full']:
                assessments.append({'certificate': target, 'sign': sign, 'loss_exact': encode_step(loss), 'points': []})
                continue
            samples = plane(item['t'], item['ids'], item['w'], item['base'], oriented)
            added = []
            for alpha, group, value in samples:
                assert set(group) <= id_set
                if not group or value <= item['full']:
                    continue
                source = {'query': row['query'], 'solve_direction': name, 'sign': sign, 'line_parameter_exact': encode_step(alpha)}
                add_witness(banks[METHODS[1]][target], group, value, source)
                if target == name:
                    add_witness(banks[METHODS[0]][target], group, value, source)
                added.append({'alpha_exact': encode_step(alpha), 'omission_centers': list(group), 'loss_exact': encode_step(value)})
            assessments.append({'certificate': target, 'sign': sign, 'loss_exact': encode_step(loss), 'points': added})
    return {**row, 'retained_original_centers': [origin['ids'][j] for j in kept],
            'support': fit, 'assessments': assessments}


def evaluate(old, floors):
    mid = decode(old['midpoint_radius_exact_nm'])
    prior = old['comparison'][OLD_METHOD]
    results = {}
    for method, profiles in floors.items():
        rows = []
        for row in prior['all_certificate_allocation_bounds']:
            name = row['certificate']
            k0, k1 = row['allocation']
            c = old['certificates'][name]
            M, N, drift = (decode(c[key]) for key in ('margin_exact_nm', 'norm_exact', 'drift_loss_exact'))
            a = profiles[name][k0]
            b = decode(c['tracks']['1']['lower_profiles'][OLD_METHOD][k1])
            upper = M / (drift + (a + b) / N)
            assert decode(row['lower_exact_nm']) <= upper <= decode(row['upper_exact_nm'])
            rows.append({**row, 'upper_exact_nm': encode_step(upper), 'upper_nm': float(upper)})
        worst = max(rows, key=lambda row: decode(row['upper_exact_nm']))
        hi = decode(worst['upper_exact_nm'])
        lo = decode(prior['pooled_interval_exact_nm'][0])
        assert lo <= hi
        residual = [row for row in rows if decode(row['upper_exact_nm']) > mid]
        results[method] = {'pooled_interval_exact_nm': list(map(encode_step, (lo, hi))),
                           'pooled_interval_nm': list(map(float, (lo, hi))), 'bounds': rows, 'worst_upper': worst,
                           'certificate_allocations_unexcluded': len(residual),
                           'distinct_allocations_unexcluded': len({tuple(row['allocation']) for row in residual}),
                           'midpoint_upper_survives': hi <= mid}
    native, shared = (results[m] for m in METHODS)
    assert all(decode(a['upper_exact_nm']) >= decode(b['upper_exact_nm'])
               for a, b in zip(native['bounds'], shared['bounds'], strict=True))
    return results


def budgeted_run(parent, out, old, state, start):
    path = out / 'checkpoint.json'
    track = load_track(parent, old, state)
    plan = freeze_queries(old, track)
    frozen = out / 'query-plan.json'
    atomic_json(frozen, plan)
    state['query_plan'] = {'file': frozen.name, 'sha256': digest(frozen), 'length': len(plan['queries'])}
    state['R105_track0_proofs'] = {name: item['parent_proof'] for name, item in track.items()}
    banks = {m: {n: dict(x['bank']) for n, x in track.items()} for m in METHODS}
    floors = {m: {n: x['floor'] for n, x in track.items()} for m in METHODS}
    state['comparison'] = evaluate(old, floors)
    atomic_json(path, {**state, 'stage': 'plan_frozen'})
    for row in plan['queries']:
        if TOTAL_BUDGET - (time.monotonic() - start) < RESERVED_PROOF_SECONDS + LP_SECONDS:
            break
        proof = transfer_query(row, track, banks)
        file = out / f"query-{row['query']:03d}-proof.json"
        atomic_json(file, proof)
        fit = proof['support']
        state['support_queries'].append({**row, 'file': file.name, 'sha256': digest(file),
                                         'solver_status': fit['solver_status'], 'witness_source': fit['witness_source']})
        atomic_json(path, {**state, 'stage': 'support_queries'})
    state['graph_proofs'] = {}
    for name, item in track.items():
        pair_proofs = {}
        new_floors = {}
        for method in METHODS:
            bank = banks[method][name]
            profile = support_floors(item['ids'][1:-1], bank, item['floor'])
            final = [decode(row['lower_exact']) for row in profile]
            file = out / f'{name}-track-0-{method}.json'
            atomic_json(file, {'certificate': name, 'method': method, 'original_reference_indices': item['ids'],
                               'parent': item['parent_proof'], 'profile': profile,
                               'one_and_two_point_witnesses': [bank[group] for group in sorted(bank)]})
            prior_levels = loss_levels(item['bank'])
            changes = sum(value > prior_levels.get(group, ZERO) for group, value in loss_levels(bank).items())
            pair_proofs[method] = {'file': file.name, 'sha256': digest(file), 'stronger_scores': changes}
            new_floors[method] = final
        for method in METHODS:
            floors[method][name] = new_floors[method]
        state['graph_proofs'][name] = pair_proofs
        state['comparison'] = evaluate(old, floors)
        atomic_json(path, {**state, 'stage': 'graph_proofs'})


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    parent, out = args.parent, args.output
    start = time.monotonic()
    old = audited_parent(parent, R105_SHA)
    assert digest(parent / 'verification.json') == R105_VERIFICATION_SHA
    assert old['raw_data_sha256'] == RAW_SHA and old['new_real_acquisitions'] == 0
    core = Path(__file__).resolve().parent
    (out / 'protocol.md').write_bytes((core / 'protocol.md').read_bytes())
    inherited = ('raw_data_sha256', 'target_P95_exact_nm', 'midpoint_radius_exact_nm', 'original_readouts',
                 'first_fold_outer_nm', 'registered_R39_acquisitions', 'prior_R55_replay_ids', 'new_real_acquisitions')
    state = {key: old[key] for key in inherited}
    state.update(R105_result_sha256=R105_SHA, R105_verification_sha256=R105_VERIFICATION_SHA,
                 program_sha256=digest(Path(__file__)), protocol_sha256=digest(core / 'protocol.md'),
                 theory_sha256=digest(core / 'theory.md'), total_budget_seconds=TOTAL_BUDGET,
                 per_query_seconds=LP_SECONDS, reserved_proof_seconds=RESERVED_PROOF_SECONDS,
                 selected_total_chords=51, support_queries=[], main_LP_reoptimizations=0,
                 new_independent_calibrations=0, raw_rasters_rescored=0)
    ck = out / 'checkpoint.json'
    atomic_json(ck, {**state, 'stage': 'inputs'})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_BUDGET - (time.monotonic() - start)))
    try:
        state['controls'] = controls()
        budgeted_run(parent, out, old, state, start)
        status = 'completed' if len(state['support_queries']) == 2 * QUERIES_PER_DIRECTION else 'query_budget_exhausted'
    except TimeoutError:
        state = read_json(ck)
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    comparison = state.get('comparison', {})
    complete_graphs = len(state.get('graph_proofs', {})) == 2
    primary = None
    if comparison and complete_graphs:
        native, shared = (comparison[m] for m in METHODS)
        primary = native['certificate_allocations_unexcluded'] - shared['certificate_allocations_unexcluded']
        assert primary >= 0
    result = {**state, 'analysis_status': status, 'new_support_solves': len(state['support_queries']),
              'extra_combinations_excluded_by_sharing': primary, 'checkpoint_sha256': digest(ck),
              'wall_seconds': time.monotonic() - start}
    atomic_json(out / 'results.json', result)
    print(json.dumps({'analysis_status': status, 'queries': result['new_support_solves'],
                      'extra_combinations_excluded_by_sharing': primary,
                      'pooled_intervals_nm': {m: x['pooled_interval_nm'] for m, x in comparison.items()}}), flush=True)


if __name__ == '__main__':
    main()
