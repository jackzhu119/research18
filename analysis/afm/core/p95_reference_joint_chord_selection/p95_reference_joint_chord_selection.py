"""Propose joint chord selections and certify bounds with the archived rational model."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import (
    LP_SECONDS, METHODS, ONE, QUOTAS, TOTAL_BUDGET, ZERO, dot, lp_rows, read_sources, support,
)
from p95_shared_raw_rank_patterns import model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (
    ANCHORS, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_half_chord_budget import RESULT_SHA as R98_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


MIP_SECONDS = 8.


def finite_field(result, name):
    value = getattr(result, name, None)
    return float(value) if value is not None and np.isfinite(value) else None


def propose(t, weights, quota, zero_chord):
    """Return a numerical subset only. No solver bound is used as a certificate."""
    started = time.monotonic()
    n = len(t)
    centers = range(1, n - 1)
    rows = lp_rows(t, centers)
    assert t[0] == 0 and t[-1] == 1 and 0 <= quota <= len(centers)
    assert zero_chord > 0 and len(weights) == n
    m = len(rows)
    binary_start = m + n
    cols = binary_start + len(centers)
    caps = [4 * v * (1 - v) for v in t]
    matrix = np.zeros((2*n + len(centers) + 2, cols))
    rhs = np.zeros(len(matrix))
    lhs = np.full(len(matrix), -np.inf)
    for j in range(n):
        offset = float(-weights[j] * caps[j] / zero_chord)
        rhs[j], rhs[n+j] = -offset, offset
        matrix[j, m+j] = matrix[n+j, m+j] = -1.
    for k, (kind, j, _, terms, b) in enumerate(rows):
        assert b > 0
        for i, a in terms:
            value = float(caps[i] * a / b)
            matrix[i, k], matrix[n+i, k] = -value, value
        if kind == 'chord':
            matrix[2*n+j-1, k] = 1.
            matrix[2*n+j-1, binary_start+j-1] = -1.
    matrix[-2, :binary_start] = 1.
    rhs[-2] = 1.
    matrix[-1, binary_start:] = 1.
    lhs[-1] = rhs[-1] = quota
    costs = matrix[-2].copy()
    integrality = np.zeros(cols, dtype=int)
    integrality[binary_start:] = 1
    fit = milp(costs, integrality=integrality, bounds=Bounds(np.zeros(cols), np.ones(cols)),
               constraints=LinearConstraint(csr_matrix(matrix), lhs, rhs),
               options={'time_limit': MIP_SECONDS, 'mip_rel_gap': 1.e-6})
    selected = None
    if fit.x is not None:
        z = np.asarray(fit.x[binary_start:])
        if len(z) == len(centers) and np.all(np.isfinite(z)):
            nearest = np.rint(z)
            if np.all((nearest == 0) | (nearest == 1)) and np.max(np.abs(nearest-z), initial=0.) <= 1.e-6:
                proposed = tuple(j for j, value in zip(centers, nearest, strict=True) if value == 1)
                if len(proposed) == quota:
                    selected = proposed
    return selected, {'status': int(fit.status), 'message': fit.message, 'shape': list(matrix.shape),
                      'elapsed_seconds': time.monotonic()-started,
                      'normalized_incumbent': finite_field(fit, 'fun'),
                      'normalized_mip_dual_bound': finite_field(fit, 'mip_dual_bound'),
                      'mip_gap': finite_field(fit, 'mip_gap'), 'mip_node_count': finite_field(fit, 'mip_node_count')}


def controls():
    t = [ZERO, Fraction(3,8), Fraction(5,8), ONE]
    a = [ZERO, ONE, -ONE, ZERO]
    u = [ZERO, -Fraction(15,64), Fraction(15,64), ZERO]
    tests = [([*t], [*a], [*u], ONE, k, r) for k, r in enumerate((ONE, Fraction(3,4), Fraction(15,32)))]
    tests.append(([ZERO, Fraction(1,9), Fraction(2,5), Fraction(2,3), Fraction(8,9), ONE],
                  [ZERO, Fraction(1,3), -ONE, Fraction(3,4), -Fraction(1,2), ZERO], [ZERO]*6, Fraction(3), 2, None))
    notes = []
    tolerance = Fraction(1,10**9)
    for t, a, u, S0, budget, exact in tests:
        choices = list(combinations(range(1, len(t)-1), budget))
        exhaustive = {k: support(t, a, k, u, S0)[:2] for k in choices}
        lower = min(v[0] for v in exhaustive.values())
        upper = min(v[1] for v in exhaustive.values())
        if exact is not None:
            assert lower <= exact <= upper
        found, status = propose(t, a, budget, S0)
        assert found in exhaustive and status['status'] == 0
        assert exhaustive[found][1] - lower <= tolerance
        notes.append({'positions_exact': list(map(encode_step, t)), 'weights_exact': list(map(encode_step, a)),
                      'budget': budget, 'exhaustive': len(choices), 'selected_centers': list(found),
                      'exhaustive_loss_interval_exact': list(map(encode_step, (lower, upper))),
                      'selected_loss_interval_exact': list(map(encode_step, exhaustive[found]))})
    return notes


def track_bounds(entries, track, certificate, archived, slope, chord, omission):
    t, indices, weights, witness = map(list, zip(*sorted(entries), strict=True))
    quota = QUOTAS[track]
    assert t[0] == 0 and t[-1] == 1 and len(indices)-2 == (53,49)[track]
    tag = str(track)
    S0 = decode(slope['tracks'][tag]['optimal_loss_exact'])
    full = decode(chord['tracks'][tag]['chord_loss_exact'])
    assert ZERO <= full == -dot(weights, witness) <= S0
    previous = {}
    old_costs = []
    for method in METHODS:
        rule = archived['selection_rules'][method]
        p = rule['certificates'][certificate]['tracks'][tag]
        subset = p['chosen_chord_centers']
        assert subset == rule['selected_chord_centers'][tag] and p['reference_indices'] == indices
        assert len(set(subset)) == quota and set(subset) <= set(indices[1:-1])
        lo, hi = map(decode, p['max_loss_interval_exact'])
        assert full <= lo <= hi <= S0
        previous[method] = subset
        old_costs.append((lo, hi))
    old_best = tuple(map(min, zip(*old_costs, strict=True)))
    impacts = sorted(((decode(omission['single_omissions'][str(i)]['loss_increment_exact']), i)
                      for i in indices[1:-1]), key=lambda v: (-v[0], v[1]))
    increment, critical_index = impacts[quota]
    assert increment >= 0
    global_lower = full + increment
    assert global_lower <= old_best[1]
    new_pos, fit = propose(t, weights, quota, S0)
    tested = old_best
    candidate = None
    if new_pos is not None:
        subset = sorted(indices[i] for i in new_pos)
        source = next((m for m, j in previous.items() if j == subset), None)
        candidate = {'selected_chord_centers': subset, 'reused_R98_rule': source}
        if source is None:
            lo, hi, proof = support(t, weights, new_pos, witness, S0)
            assert global_lower <= hi
            tested = min(tested[0], lo), min(tested[1], hi)
            candidate['certificate'] = proof
    baseline = max(old_best[0], global_lower), old_best[1]
    tested = max(tested[0], global_lower), tested[1]
    assert global_lower <= tested[0] <= tested[1] <= baseline[1] and tested[0] <= baseline[0]
    return {'reference_indices': indices, 'prior_choices': previous, 'candidate': candidate, 'mip_diagnostic': fit,
            'global_omission_pivot_index': critical_index, 'global_omission_pivot_increment_exact': encode_step(increment),
            'global_support_interval_exact': list(map(encode_step, (global_lower, tested[1]))),
            'tested_support_interval_exact': list(map(encode_step, tested)),
            'baseline_support_interval_exact': list(map(encode_step, baseline))}


def radii(tracks, L, tau, norm, extra, field):
    lo, hi = map(sum, zip(*(list(map(decode, q[field+'_support_interval_exact'])) for q in tracks.values()), strict=True))
    assert 0 <= lo <= hi and extra + lo/norm > 0
    return [(L-tau)/(extra+s/norm) for s in (hi, lo)]


def run(parent, previous, verification, out, state):
    root = parent.parent
    ancestors = [audited_parent(root/f'round-{r}', h)
                 for r, h in zip((93,95,96,97), (R93_SHA,R95_SHA,R96_SHA,R97_SHA), strict=True)]
    tau = -decode(previous['target_P95_exact_nm'])
    p88 = root/'round-88'
    shared, A, b, _, _, _, score, *_ = stock_coverage(p88, checked_result(p88, R88_SHA))
    r90 = checked_result(root/'round-90', R90_SHA)
    assert tau == -score > 0 and float(tau) == previous['sign_margin_nm']
    assert model_digest(A, b, shared.caps) == r90['parent_224_raw_system_sha256']
    profile, _ = exact_profiles(shared.model.coords)
    for layout in previous['cases']:
        design = layout['design']
        p = parent/layout['half_chord_proof']
        assert digest(p) == layout['half_chord_proof_sha256'] == verification['layouts'][design]['half_chord_proof_sha256']
        archived = read_json(p)
        (raw, slope, chord, omission), seals = read_sources(ancestors, root, design)
        refs = archived['original_reference_indices']
        assert all(z['original_reference_indices'] == refs for z in (raw,slope,chord,omission)) and len(refs) == 112
        assert seals == archived['source_proof_sha256_93_95_96_97']
        assert layout['chords_by_track'] == list(QUOTAS)
        base = max(decode(x['no_chords_radius_exact_nm']) for x in omission['certificates'].values())
        full = max(decode(x['all_chords_radius_exact_nm']) for x in omission['certificates'].values())
        assert full > base and [float(base), float(full)] == [layout['no_chords_radius_nm'],layout['all_chords_radius_nm']]
        assert set(raw['certificates']) == set(slope['certificates']) == set(chord['certificates']) == set(omission['certificates'])
        assert len(raw['certificates']) == 2
        result = {}
        proof = {}
        for certificate, a in raw['certificates'].items():
            s, c, o = [z['certificates'][certificate] for z in (slope, chord, omission)]
            assert a['source_certificate_sha256'] == s['source_certificate_sha256'] == c['source_certificate_sha256'] == o['source_certificate_sha256']
            L, norm = decode(a['nominal_distance_lower_exact_nm']), decode(a['direction_l1_exact'])
            extra = decode(c['theta_expansion_loss_exact']) + decode(c['outward_rounding_loss_exact'])
            assert L == decode(c['nominal_distance_lower_exact_nm']) > tau and norm == decode(c['l1_direction_exact']) > 0
            assert extra == decode(s['theta_box_extra_exact']) + decode(s['outward_rounding_extra_exact'])
            witness = {int(i):decode(v) for i,*v in c['adverse_reference_error_per_nm']}
            assert refs == list(witness) == [r['index'] for r in a['reference_rows']]
            tracks = {k: [] for k in TRACKS}
            for row in a['reference_rows']:
                i, k = row['index'], row['track']
                plus, minus = decode(row['q_plus']), decode(row['q_minus'])
                assert plus <= 0 and minus <= 0
                if k in tracks:
                    tag, t, f = profile[i]
                    assert tag == k and f == decode(row['profile'])
                    tracks[k].append((t, i, plus-minus, witness[i]))
                else:
                    assert i in ANCHORS and witness[i] == 0
            q = {str(k): track_bounds(x, k, certificate, archived, s, c, o) for k, x in tracks.items()}
            result[certificate] = {f:radii(q, L, tau, norm, extra, f) for f in ('baseline','tested','global')}
            b, x, g = (result[certificate][f] for f in ('baseline','tested','global'))
            # Maximizing over a larger tested library can increase both endpoints.
            assert decode(o['no_chords_radius_exact_nm']) <= b[0] <= x[0] == g[0] <= x[1]
            assert b[0] <= b[1] <= x[1]
            assert x[1] <= g[1] <= decode(o['all_chords_radius_exact_nm'])
            proof[certificate] = {'source_certificate_sha256': a['source_certificate_sha256'], 'tracks': q,
                                  'radius_intervals_exact_nm': {f:list(map(encode_step,y)) for f,y in result[certificate].items()}}
        combined = {f: list(map(max, zip(*(v[f] for v in result.values()), strict=True))) for f in ('baseline','tested','global')}
        assert combined['baseline'][0] >= max(decode(m['radius_interval_exact_nm'][0]) for m in layout['methods'].values())
        artifact = out/f'{design}-joint-chord-proof.json'
        atomic_json(artifact, {'original_reference_indices':refs, 'source_proof_sha256_93_95_96_97':seals,
                              'R90_original_224_row_sha256':r90['parent_224_raw_system_sha256'],
                              'half_chord_proof_sha256':digest(p), 'certificates':proof})
        entry = {'design':design, 'reference_readouts':len(refs), 'chords_by_track':list(QUOTAS),
                 'nominal_bases_nm':{'no_chords':float(base), 'all_chords':float(full)},
                 'radius_intervals_exact_nm':{f:list(map(encode_step,y)) for f,y in combined.items()},
                 'radius_intervals_nm':{f:list(map(float,y)) for f,y in combined.items()},
                 'gain_fraction_intervals':{f:[float((r-base)/(full-base)) for r in y] for f,y in combined.items()},
                 'strict_improvement_over_baseline':combined['tested'][0] > combined['baseline'][1],
                 'main_mip_statuses':[x['mip_diagnostic']['status'] for z in proof.values() for x in z['tracks'].values()],
                 'joint_chord_proof':artifact.name, 'joint_chord_proof_sha256':digest(artifact)}
        state['cases'].append(entry)
        atomic_json(out/'checkpoint.json', {**state, 'stage':'layout_complete'})
        print(json.dumps({k:entry[k] for k in ('design','radius_intervals_nm','strict_improvement_over_baseline','main_mip_statuses')}), flush=True)


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--spent-seconds', type=int, default=0, help='Conservative prior failed-attempt wall time')
    args = parser.parse_args()
    if not 0 <= args.spent_seconds < TOTAL_BUDGET:
        parser.error('Prior wall time must be inside the fixed total budget')
    start = time.monotonic()
    parent, out = args.parent, args.output
    p98 = audited_parent(parent, R98_SHA)
    verified = read_json(parent/'verification.json')
    assert verified['support_LPs_replayed'] == 16 and verified['source_archive_sha256'] == p98['raw_data_sha256'] == RAW_SHA
    script = Path(__file__)
    protocol = script.with_name('protocol.md')
    (out/'protocol.md').write_bytes(protocol.read_bytes())
    state = {k:p98[k] for k in ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm',
                                'sign_margin_nm','registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')}
    state.update(parent_R98_result_sha256=R98_SHA, parent_R98_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(script), protocol_sha256=digest(protocol), theory_sha256=digest(script.with_name('theory.md')),
                 main_LP_reoptimizations=0, candidate_MIP_seconds=MIP_SECONDS, small_support_LP_seconds=LP_SECONDS,
                 total_budget_seconds=TOTAL_BUDGET, prior_attempt_seconds_reserved=args.spent_seconds, cases=[])
    ck = out/'checkpoint.json'
    atomic_json(ck, {**state, 'stage':'inputs'})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001,TOTAL_BUDGET-args.spent_seconds-(time.monotonic()-start)))
    try:
        state['controls'] = controls()
        atomic_json(ck, {**state, 'stage':'controls'})
        run(parent, p98, verified, out, state)
        status = 'completed'
    except TimeoutError:
        state = read_json(ck)
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(out/'results.json', {**state, 'certification_status':status,
                                     'elapsed_seconds':time.monotonic()-start, 'checkpoint_sha256':digest(ck)})


if __name__ == '__main__':
    main()
