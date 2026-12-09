"""Certify three-exchange neighborhoods by replaying the original track errors."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, lp_rows, support
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pending_additions import (NAMES, RESULT_SHA as R112_SHA,
    R107_SHA, R108_SHA, R109_SHA, R110_SHA, R111_SHA)
from verify_reference_pooled_design_witness import provenance
from verify_reference_two_exchange_superdesign import profile, read_ancestors, support_read


MODES = ('augmentation_only', 'deletion_aware')
EXCHANGES, TESTS = 3, 2
TOTAL_BUDGET, RESERVE = 120., 16.
RAW_ARCHIVE = Path('/workspace/research18/data/raw/dzt-liquxian.zip')
ZERO = Fraction(0)


def exact(values):
    return list(map(encode_step, values))


def indices(bits):
    while bits:
        i = bits & -bits
        yield i
        bits ^= i


def bitset(values, bits):
    return sum(bits[i] for i in values)


def sealed_verification(path, source):
    v = path / 'verification.json'
    receipt = read_json(path / 'archive_receipt.json')
    assert digest(v) == receipt['verification_sha256']
    data = read_json(v)
    assert data['result_sha256'] == source and data['verification_status'] == 'completed'
    return data


def read_library(parent, result):
    root = parent.parent
    r107, r108, r109, r110, r111 = [audited_parent(root/f'round-{n}', h) for n, h in (
        (107, R107_SHA), (108, R108_SHA), (109, R109_SHA), (110, R110_SHA), (111, R111_SHA))]
    cert, tracks = provenance(root, r108, r107)
    assert result['midpoint_radius_exact_nm'] == r108['midpoint_radius_exact_nm']
    assert result['target_P95_exact_nm'] == r108['target_P95_exact_nm']
    assert result['original_reference_indices'] == r108['original_reference_indices']
    assert result['inherited_pooled_interval_exact_nm'] == r111['inherited_pooled_interval_exact_nm']
    assert r110['one_exchange_excluded'] and all(result['safe_required_exchanges_at_least_three'].values())
    registry, archived, seeds, files, rows, positions = read_ancestors(root, r108, r109, r110, tracks)
    assert result['original_ancestor_support_artifacts'] == files
    vectors = [{f'R108-R110/{j}/{i}': u for i, u in enumerate(line)} for j, line in enumerate(archived)]
    for n, h, record in ((111, R111_SHA, r111), (112, R112_SHA, result)):
        directory = root/f'round-{n}'
        v = sealed_verification(directory, h)
        for entry in record['queries']:
            p = directory/entry['file']
            seal = digest(p)
            assert seal == entry['sha256'] == v['proof_files_sha256'][p.name]
            w = read_json(p)
            name, t = w['certificate'], w['track']
            center_key = 'retained_original_centers' if n == 111 else 'chosen_original_centers'
            index_key = 'original_reference_indices' if n == 111 else 'original_readout_indices'
            assert w[index_key] == tracks[name][t]['ids'] and w['support']['solver_status'] == 0
            a, point, m, k = support_read(tracks[name][t], w[center_key], w['support'])
            registry[name][t].append(a)
            rows += m
            positions += k
            label = f'{directory.name}/{p.name}'
            files[label] = seal
            vectors[t][label] = point
    assert sum(map(len, vectors)) == 115 and len(files) == 111
    for name in NAMES:
        assert [len(x) for x in seeds[name]] == ([20, 31] if name == NAMES[0] else [22, 29])

    costs = {name: {} for name in NAMES}
    for entry in r108['candidate_solves']:
        p = root/'round-108'/entry['file']
        record = read_json(p)
        if record['method'] != 'pooled_allocation':
            continue
        name = record['certificate']
        for line, kept, q in zip(tracks[name], seeds[name], record['candidate']['tracks'], strict=True):
            W = q['support']
            for λ, (kind, i, _, _, cap) in zip(map(decode, W['dual_inequality_multipliers_exact']),
                                                 lp_rows(line['t'], kept), strict=True):
                assert λ >= 0
                if kind == 'chord':
                    j = line['ids'][i]
                    costs[name][j] = costs[name].get(j, ZERO) + λ * cap
        assert len(costs[name]) == 51
    return cert, tracks, seeds, vectors, registry, costs, files, rows, positions


def scores(lines, vectors, bits):
    tables = []
    for t, (line, pool) in enumerate(zip(lines, vectors, strict=True)):
        table = {}
        for source, point in [*pool.items(), (f'full-calibration-anchor/{t}', line['base'])]:
            bad, loss = profile(line, point)
            mask = bitset((line['ids'][i] for i in bad), bits)
            if mask not in table or loss > table[mask][0]:
                table[mask] = (loss, source)
        tables.append(table)
    return tables


def add_cut(cuts, seed, mask, p, q, threshold):
    loss = p[0] + q[0]
    if loss > threshold and (mask & seed).bit_count() <= EXCHANGES:
        if mask not in cuts or loss > cuts[mask][0]:
            cuts[mask] = (loss, p[1], q[1])


def make_cuts(lines, table, seed, count0, threshold):
    pair = {}
    for (v, p), (w, q) in product(*[m.items() for m in table]):
        add_cut(pair, seed, v | w, p, q, threshold)
    quotas = {}
    for k in range(count0-EXCHANGES, count0+EXCHANGES+1):
        p = (lines[0]['floor'][k], f'R107-floor/0/{k}')
        q = (lines[1]['floor'][51-k], f'R107-floor/1/{51-k}')
        cuts = {}
        add_cut(cuts, seed, 0, p, q, threshold)
        for mask, a in table[0].items():
            add_cut(cuts, seed, mask, a, q, threshold)
        for mask, b in table[1].items():
            add_cut(cuts, seed, mask, p, b, threshold)
        quotas[k] = cuts
    return pair, quotas


def drop_index(ordered, bits, track0):
    width = (len(ordered)+7)//8
    members = {i: bytearray(width) for i in bits}
    ntrack = [bytearray(width) for _ in range(len(ordered[0])+1)]
    for k, D in enumerate(ordered):
        row, m = divmod(k, 8)
        count = sum(bool(bits[i]&track0) for i in D)
        ntrack[count][row] |= 1 << m
        for i in D:
            members[i][row] |= 1 << m
    return ({bits[i]: int.from_bytes(v, 'little') for i, v in members.items()},
            [int.from_bytes(v, 'little') for v in ntrack], width)


def compile_masks(cuts, seed, member, all_drops):
    groups = {}
    for mask in cuts:
        required, forbidden = mask & seed, mask & ~seed
        keep = all_drops
        for i in indices(required):
            keep &= member[i]
        base, aware = groups.get(forbidden, (0, 0))
        groups[forbidden] = (base if required else base | keep, aware | keep)
    return [(bad, base, aware) for bad, (base, aware) in sorted(groups.items())]


def evaluate(groups, added):
    base, aware = 0, 0
    for forbidden, b, a in groups:
        if not added & forbidden:
            base |= b
            aware |= a
    return base, aware


def controls():
    bits = {i: 1 << i for i in range(6)}
    selected, rest = (0, 1, 2), (3, 4, 5)
    seed = bitset(selected, bits)
    raw = [(bits[2] | bits[3], Fraction(3, 4)), (bits[4], Fraction(2, 3)), (bits[1], Fraction(1, 2))]
    cuts = {}
    for bad, loss in raw:
        add_cut(cuts, seed, bad, (loss, 'first track'), (ZERO, 'second track'), Fraction(1, 2))
    drops = [(i,) for i in selected]
    member, counts, _ = drop_index(drops, {j: bits[j] for j in selected}, bits[0] | bits[2])
    assert counts == [2, 5]
    compiled = compile_masks(cuts, seed, member, 7)
    out = []
    for i in rest:
        p, q = evaluate(compiled, bits[i])
        assert p == (7 if any(not mask & (seed | bits[i]) for mask, loss in raw if loss > Fraction(1, 2)) else 0)
        assert q == sum(1 << k for k, (j,) in enumerate(drops)
                        if any(not mask & ((seed ^ bits[j]) | bits[i])
                               for mask, loss in raw if loss > Fraction(1, 2)))
        out.append([p.bit_count(), q.bit_count()])
    assert out == [[3, 3], [0, 1], [3, 3]]
    # On addition 4, force the two drops from track 0 through a count-only cut.
    p, q = evaluate(compiled, bits[4])
    a, b = evaluate(compile_masks({0: None}, seed, member, 7), bits[4])
    p, q = p | (a & counts[1]), q | (b & counts[1])
    assert (p, q) == (5, 5)
    return {'exclusions_per_add': out, 'total_exclusions': [6, 7],
            'drop_count_masks': counts, 'count_cut_masks_for_add_4': [p, q],
            'threshold_exact': encode_step(Fraction(1, 2)),
            'equality_cut_generated': bits[1] in cuts}


def scan(name, lines, seed_local, vectors, costs, threshold, output):
    sites = [line['ids'][1:-1] for line in lines]
    ordered_sites = sorted(sites[0]+sites[1])
    bits = {j: 1 << i for i, j in enumerate(ordered_sites)}
    ids = {v: i for i, v in bits.items()}
    track0 = bitset(sites[0], bits)
    original = sorted(line['ids'][i] for line, K in zip(lines, seed_local, strict=True) for i in K)
    seed = bitset(original, bits)
    count0 = len(seed_local[0])
    added = sorted(set(bits)-set(original))
    assert len(bits) == 102 and len(original) == len(added) == 51
    drops = sorted(combinations(original, EXCHANGES), key=lambda D: (sum(costs[i] for i in D), D))
    # D enumerates the same set in both methods. Its bit order breaks candidate ties.
    drop_costs = [sum(costs[i] for i in D) for D in drops]
    full = (1 << len(drops))-1
    member, by_count, width = drop_index(drops, {j: bits[j] for j in original}, track0)
    tables = scores(lines, vectors, bits)
    pair, quota = make_cuts(lines, tables, seed, count0, threshold)
    always = compile_masks(pair, seed, member, full)
    masked = {k: compile_masks(v, seed, member, full) for k, v in quota.items()}

    @lru_cache(maxsize=None)
    def augmented_track_bound(t, plus):
        active = seed | plus
        return max(loss for bad, (loss, _) in tables[t].items() if not active & bad)

    digests = [sha256(), sha256()]
    count = [0, 0]
    complete = [0, 0]
    best = [[], []]
    rows = []
    for A in combinations(added, EXCHANGES):
        a = bitset(A, bits)
        a0 = (a & track0).bit_count()
        base, aware = evaluate(always, a)
        ranked = [None, None]
        totals = [0, 0]
        for d0, slots in enumerate(by_count):
            k = count0 + a0 - d0
            one, two = evaluate(masked[k], a)
            for arm, denied in enumerate(((base | one) & slots, (aware | two) & slots)):
                totals[arm] |= denied
                free = slots ^ denied
                if free:
                    j = (free & -free).bit_length()-1
                    cost = sum(max(augmented_track_bound(t, a & sites_mask), lines[t]['floor'][q])
                               for t, (sites_mask, q) in enumerate(((track0, k), (~track0, 51-k))))
                    candidate = (cost, drop_costs[j], A, drops[j])
                    if ranked[arm] is None or candidate < ranked[arm]:
                        ranked[arm] = candidate
        assert not totals[0] & ~totals[1]
        nx = [x.bit_count() for x in totals]
        rows.append([list(A), *nx])
        for arm, (sig, mask, picked) in enumerate(zip(digests, totals, ranked, strict=True)):
            sig.update(mask.to_bytes(width, 'little'))
            count[arm] += nx[arm]
            complete[arm] += mask == full
            if picked is not None:
                best[arm].append(picked)
    assert len(rows) == len(drops) == comb(51, 3)

    def cut_proof(cuts):
        return [{'violated_centers': [ids[i] for i in indices(mask)], 'sources': [p, q],
                 'loss_exact': encode_step(loss)} for mask, (loss, p, q) in sorted(cuts.items())]

    total = len(rows)*len(drops)
    plan = {m: [{'added': list(A), 'deleted': list(D), 'ranking_loss_exact': encode_step(cost),
                 'delete_dual_cost_exact': encode_step(price)} for cost, price, A, D in sorted(L)[:TESTS]]
            for m, L in zip(MODES, best, strict=True)}
    report = {'certificate': name, 'seed_original_centers': original, 'unselected_original_centers': added,
              'strict_loss_threshold_exact': encode_step(threshold), 'design_count': total,
              'order_of_drop_triples_sha256': sha256(json.dumps(drops, separators=(',', ':')).encode()).hexdigest(),
              'drop_mask_bytes': width, 'cut_count': len(pair)+sum(map(len, quota.values())),
              'additional_exclusions_from_deleted_rows': count[1]-count[0],
              'comparison': {m: {'excluded': n, 'unresolved_before_actual_tests': total-n,
                  'fully_excluded_adds': x, 'excluded_masks_sha256': h.hexdigest()}
                  for m, n, x, h in zip(MODES, count, complete, digests, strict=True)},
              'add_triples': len(rows), 'drop_triples': len(drops), 'candidate_plan': plan}
    p = output/f'{name}-screening-proof.json'
    atomic_json(p, {**report, 'pair_cuts': cut_proof(pair),
        'allocation_cuts': {str(k): cut_proof(v) for k, v in quota.items()},
        'counts_by_add_triple': rows, 'source_masks': [cut_proof({mask: (a, w, '') for mask, (a, w) in v.items()}) for v in tables]})
    return {**report, 'file': p.name, 'sha256': digest(p)}


def tolerance(cert, loss):
    return cert['margin']/(cert['extra']+loss/cert['norm'])


def candidate_tests(screens, tracks, cert, cache, threshold, output, started, checkpoint):
    paid = dict.fromkeys(MODES, 0)
    live = {}
    supports = []
    tested = []
    stopped = False
    for screen in screens:
        name = screen['certificate']
        for method in MODES:
            for trial in screen['candidate_plan'][method]:
                actual = (set(screen['seed_original_centers'])-set(trial['deleted'])) | set(trial['added'])
                assert len(actual) == 51
                bounds, receipts = [], []
                for t, line in enumerate(tracks[name]):
                    K = frozenset(i for i, label in enumerate(line['ids']) if label in actual)
                    labels = sorted(line['ids'][i] for i in K)
                    key = (name, t, K)
                    old = [(a, b) for P, a, b in cache[name][t] if P == K]
                    if key not in live and not old:
                        if time.monotonic()-started+LP_SECONDS+RESERVE > TOTAL_BUDGET:
                            stopped = True
                            break
                        before = time.monotonic()
                        _, _, raw = support(line['t'], line['w'], K, line['base'], line['zero'])
                        elapsed = time.monotonic()-before
                        (W, lo, hi), _, m, r = support_read(line, labels, raw)
                        assert W == K
                        f = output/f'support-{len(live)+1:02d}.json'
                        atomic_json(f, {'certificate': name, 'track': t, 'centers': labels,
                            'reference_indices': line['ids'], 'support': raw, 'elapsed_seconds': elapsed,
                            'original_signed_rows_replayed': m, 'original_positions_replayed': r})
                        live[key] = (lo, hi, {'file': f.name, 'sha256': digest(f), 'status': raw['solver_status']})
                    paid[method] += 1
                    if old:
                        lo, hi = max(a for a, _ in old), min(b for _, b in old)
                        evidence = {'reused_original_intervals': [exact(q) for q in old]}
                    else:
                        lo, hi, evidence = live[key]
                    lo = max(lo, line['floor'][len(K)])
                    assert ZERO < lo <= hi
                    bounds.append((lo, hi))
                    receipts.append({'track': t, 'centers': labels, 'support_exact': exact((lo, hi)), **evidence})
                    supports.append({'certificate': name, 'method': method, **trial, **receipts[-1]})
                    checkpoint('actual_track_support', {'support_slots': supports, 'charged_slots': paid})
                if len(bounds) != 2:
                    tested.append({**trial, 'certificate': name, 'method': method, 'tracks': receipts,
                                   'classification': 'budget_unqueried'})
                    checkpoint('actual_layout_tests', {'tests': tested, 'charged_slots': paid})
                    continue
                lo, hi = map(sum, zip(*bounds, strict=True))
                kind = 'attained' if hi <= threshold[name] else 'excluded' if lo > threshold[name] else 'unresolved'
                tested.append({**trial, 'certificate': name, 'method': method, 'tracks': receipts,
                    'support_exact': exact((lo, hi)), 'classification': kind,
                    'tolerance_interval_exact_nm': exact(tolerance(cert[name], q) for q in (hi, lo))})
                checkpoint('actual_layout_tests', {'tests': tested, 'charged_slots': paid})
    assert max(paid.values()) <= 8 and len(live) <= 16
    return tested, paid, len(live), stopped


def main():
    started = time.monotonic()
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    parent, output = args.parent.resolve(), args.output.resolve()
    recent = audited_parent(parent, R112_SHA)
    here = Path(__file__).resolve().parent
    (output/'protocol.md').write_bytes((here/'protocol.md').read_bytes())
    query = decode(recent['midpoint_radius_exact_nm'])
    state = {'R112_result_sha256': R112_SHA, 'R112_verification_sha256': digest(parent/'verification.json'),
             'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(here/'protocol.md'),
             'theory_sha256': digest(here/'theory.md'), 'query_exact_nm': encode_step(query),
             'target_P95_exact_nm': recent['target_P95_exact_nm'], 'original_readouts': recent['original_readouts'],
             'original_reference_indices': recent['original_reference_indices'], 'selected_total_chords': 51,
             'exchange_count_per_design': EXCHANGES, 'max_track_slots_per_arm': 8, 'per_LP_seconds': LP_SECONDS,
             'total_seconds': TOTAL_BUDGET, 'reserve_seconds': RESERVE, 'controls': controls(),
             'inherited_pooled_interval_exact_nm': recent['inherited_pooled_interval_exact_nm'],
             'physical_first_fold_nm': recent['first_fold_outer_nm'], 'new_real_acquisitions': 0,
             'registered_R39_acquisitions': recent['registered_R39_acquisitions'],
             'prior_R55_replay_ids': recent['prior_R55_replay_ids'],
             'new_simulated_acquisitions': 0, 'new_independent_calibrations': 0, 'raw_rasters_rescored': 0}
    cp = output/'checkpoint.json'

    def checkpoint(stage, fields):
        state.update(fields, stage=stage)
        atomic_json(cp, state)

    checkpoint('inputs', {})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_BUDGET-(time.monotonic()-started)))
    try:
        assert digest(RAW_ARCHIVE) == recent['raw_data_sha256'] == RAW_SHA
        cert, tracks, seeds, vectors, registry, costs, seals, nrows, npos = read_library(parent, recent)
        threshold = {n: c['norm']*(c['margin']/query-c['extra']) for n, c in cert.items()}
        assert all(v > 0 for v in threshold.values())
        checkpoint('library_replayed', {'raw_data_sha256': RAW_SHA, 'archive_artifacts_sha256': seals,
            'original_vectors_by_track': list(map(len, vectors)), 'original_rows_replayed': nrows,
            'original_positions_replayed': npos})
        screens = []
        for name in NAMES:
            screens.append(scan(name, tracks[name], seeds[name], vectors, costs[name], threshold[name], output))
            checkpoint('screening', {'screens': screens})
        plan = output/'actual-layout-plan.json'
        atomic_json(plan, {s['certificate']: s['candidate_plan'] for s in screens})
        checkpoint('planned_actual_layout_tests', {'query_plan': {'file': plan.name, 'sha256': digest(plan)}})
        tests, paid, instances, stopped = candidate_tests(screens, tracks, cert, registry, threshold, output, started, checkpoint)
        decisions = {}
        for s in screens:
            name = s['certificate']
            proved = any(q['certificate'] == name and q['classification'] == 'attained' for q in tests)
            new_out = {(tuple(q['added']), tuple(q['deleted'])) for q in tests
                       if q['certificate'] == name and q['method'] == MODES[1] and q['classification'] == 'excluded'}
            remaining = s['comparison'][MODES[1]]['unresolved_before_actual_tests']-len(new_out)
            assert remaining >= 0 and (remaining or not proved)
            decisions[name] = {'outcome': 'three_suffice' if proved else 'at_least_four_if_reachable' if remaining == 0 else 'unresolved',
                               'unresolved_after_deletion_aware_actual_tests': remaining}
        L, U = map(decode, state['inherited_pooled_interval_exact_nm'])
        achieved = max([L, *[decode(q['tolerance_interval_exact_nm'][0])
                             for q in tests if 'tolerance_interval_exact_nm' in q]])
        assert achieved <= U
        checkpoint('completed', {'tests': tests, 'charged_slots': paid, 'distinct_LPs': instances,
            'stopped_for_time_budget': stopped, 'decisions': decisions, 'pooled_interval_exact_nm': exact((achieved, U)),
            'pooled_interval_nm': list(map(float, (achieved, U)))})
    except TimeoutError:
        state['timed_out_from_stage'] = state['stage']
        checkpoint('matched_time_limit', {})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result = {**state, 'analysis_status': state['stage'], 'wall_seconds': time.monotonic()-started, 'checkpoint_sha256': digest(cp)}
    atomic_json(output/'results.json', result)
    print(json.dumps({'status': result['analysis_status'], 'decisions': result.get('decisions'),
                      'distinct_LPs': result.get('distinct_LPs')}))


if __name__ == '__main__':
    main()
