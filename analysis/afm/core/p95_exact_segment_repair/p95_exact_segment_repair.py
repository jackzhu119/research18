"""Certify a fixed repair segment against every original AFM readout."""

import argparse
from fractions import Fraction
import json
from math import lcm, nextafter, inf
from pathlib import Path
import signal
import time

from mpmath import iv
import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_curvature import FixedReadings, INNER_SECONDS
from p95_spline_readout_box import PhysicalModel
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import TOL, endpoints, p95
from verify_local_raster import RESULT_SHA as R69_SHA, exact_axis
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_witness import RESULT_SHA as R62_SHA


def binary(value):
    return Fraction(float(value))


def encode(value):
    return [str(value.numerator), str(value.denominator)]


def sum_products(weights, values):
    return sum(weight * values[j] for j, weight in weights.items())


def axis_basis(knots):
    rows = [exact_axis(knots, site) for site in NORMAL]
    denominator = lcm(*(weight.denominator for row in rows for weight in row.values()))
    return [{i: weight.numerator * (denominator // weight.denominator) for i, weight in row.items()}
            for row in rows], denominator


def integer_rasters(knots, first, second, stress):
    weights, axis_factor = axis_basis(knots)
    eps = binary(EPS[0])
    images = [list(map(binary, coeff)) for coeff in (first, second)]
    data_factor = max(eps.denominator, *(v.denominator for image in images for v in image))
    denominator = data_factor * axis_factor ** 2
    fields = []
    length = len(knots) - 4
    for image in images:
        numerator = [v.numerator * (data_factor // v.denominator) for v in image]
        reshaped = [numerator[j:j + length] for j in range(0, len(numerator), length)]
        stripe = [[sum_products(row, coeff) for row in weights] for coeff in reshaped]
        vertical = list(zip(*stripe, strict=True))
        fields.append([sum_products(row, col) for row in weights for col in vertical])
    caps = [(binary(e) - eps, binary(e) + eps) for e in stress]
    assert all(denominator % v.denominator == 0 for pair in caps for v in pair)
    lo, hi = [[int(pair[p] * denominator) for pair in caps] for p in (0, 1)]
    return fields, lo, hi, denominator


def step_limit(anchor, candidate, low, high):
    maximum = Fraction(1)
    active, blocked, violations = [], [], []
    for i, (a, b, lo, hi) in enumerate(zip(anchor, candidate, low, high, strict=True)):
        assert lo <= a <= hi
        if b < lo:
            t = Fraction(a - lo, a - b)
        elif b > hi:
            t = Fraction(hi - a, b - a)
        else:
            continue
        violations.append(i)
        if t == 0:
            blocked.append(i)
        if t < maximum:
            maximum, active = t, [i]
        elif t == maximum:
            active.append(i)
    return maximum, {'maximum_step': encode(maximum), 'fraction': float(maximum),
                     'limiting_pixels': active, 'same_side_blocked_pixels': blocked,
                     'candidate_violating_pixels': violations}


def original_box_after_step(anchor, candidate, low, high, denominator, step):
    n, d = step.numerator, step.denominator
    margin, peak_native, peak_error = None, 0, 0
    for a, b, lo, hi in zip(anchor, candidate, low, high, strict=True):
        height = a * (d - n) + b * n
        slack = min(height - lo * d, hi * d - height)
        assert slack >= 0
        margin = slack if margin is None else min(margin, slack)
        peak_native = max(peak_native, abs(height))
        peak_error = max(peak_error, abs((lo + hi) * d - 2 * height))
    return {'exact_native_readouts_verified': len(candidate),
            'exact_minimum_native_slack_nm': encode(Fraction(margin, denominator * d)),
            'maximum_native_readout_error_nm': float(Fraction(peak_error, 2 * denominator * d)),
            'maximum_native_error_shift_nm': float(Fraction(peak_native, denominator * d))}


def coefficients(knots, u, q):
    length = len(knots) - 4
    u = np.array(list(map(binary, u)), dtype=object).reshape(length, length)
    q = np.array(list(map(binary, q)), dtype=object).reshape(length, 3)
    triples = [knots[i + 1:i + 4] for i in range(length)]
    polynomial = np.array([(Fraction(1), (a + b + c) / 3, (a*b + a*c + b*c) / 3)
                           for a, b, c in triples], dtype=object)
    return u + q @ polynomial.T


def reference_certificate(knots, coeff, baseline, fixed):
    g = fixed.geometry
    xs, ys = np.r_[g.tx.ravel(), g.zx.ravel()], np.r_[g.ty.ravel(), g.zy.ravel()]
    along = np.r_[g.ty.ravel(), g.zx.ravel()]
    line = np.r_[np.tile(np.arange(3), len(g.active)), 3 + np.repeat(np.arange(2), 3)]
    errors = []
    for x, y, position, i, e in zip(xs, ys, along, line, fixed.error[N*N:], strict=True):
        bx, by = exact_axis(knots, x), exact_axis(knots, y)
        perturbation = sum(a * sum_products(bx, coeff[j]) for j, a in by.items())
        error = binary(e) - perturbation - baseline[2*i] - binary(position) * baseline[2*i + 1]
        errors.append(abs(error))
    assert len(errors) == 702
    worst = [max(errors[:696]), max(errors[696:])]
    return {'signed_margin_nm': [float(binary(lim) - value) for lim, value in zip(EPS[1:], worst, strict=True)],
            'maximum_reference_error_nm': [float(v) for v in worst], 'all_references_pass':
                all(v <= binary(lim) for lim, v in zip(EPS[1:], worst, strict=True))}


def interval(value):
    return iv.mpf(value.numerator) / iv.mpf(value.denominator)


def outward_upper(v):
    return binary(nextafter(float(v.b), inf))


def gaussian_bound(bounds, center, width, differentiate):
    a, b = [(v - center) / width for v in bounds]
    if not differentiate:
        distance = max(a, -b, 0)
        return outward_upper(iv.exp(-interval(Fraction(distance) ** 2)))
    endpoints = [abs(4 * interval(u*u) - 2) * iv.exp(-interval(u*u)) for u in (a, b)]
    upper = max(map(outward_upper, endpoints))
    if a <= 0 <= b:
        upper = max(upper, Fraction(2))
    critical_squared = Fraction(3, 2)
    positive = b > 0 and b*b >= critical_squared and (a <= 0 or a*a <= critical_squared)
    negative = a < 0 and a*a >= critical_squared and (b >= 0 or b*b <= critical_squared)
    if positive or negative:
        upper = max(upper, outward_upper(4 * iv.exp(-interval(critical_squared))))
    return upper / width**2


def curve_envelopes(knots):
    iv.dps = 36
    cubic = list(zip(knots[:-4], knots[4:], strict=True))
    linear = list(zip(knots[2:-4], knots[4:-2], strict=True))
    amplitude = Fraction('2.2')
    peaks = [(Fraction(m), Fraction(x), Fraction(y), Fraction(sx), Fraction(sy)) for m, x, y, sx, sy
             in [('8', '-.19', '-.47', '.20', '.12'), ('2', '.16', '.48', '.11', '.14')]]
    extent = (knots[0], knots[-1])
    bounds = []
    for axis, frequency in enumerate((4, 2)):
        x_support, y_support = (linear, cubic) if axis == 0 else (cubic, linear)
        smooth = amplitude * frequency**2
        totals = [[smooth for _ in x_support] for _ in y_support]
        halfplanes = [smooth, smooth]
        for mass, xc, yc, sx, sy in peaks:
            bx = [gaussian_bound(p, xc, sx, axis == 0) for p in x_support]
            by = [gaussian_bound(p, yc, sy, axis == 1) for p in y_support]
            for j, wy in enumerate(by):
                for i, wx in enumerate(bx):
                    totals[j][i] += mass * wx * wy
            lo, hi = extent
            split = [(lo, Fraction(0)), (Fraction(0), hi)]
            for j, half in enumerate(split):
                bx_half = gaussian_bound(extent if axis == 0 else half, xc, sx, axis == 0)
                by_half = gaussian_bound(half if axis == 0 else extent, yc, sy, axis == 1)
                halfplanes[j] += mass * bx_half * by_half
        global_outer = max(halfplanes)
        bounds.append([min(v, global_outer) / binary(SCALE_NM)**2 for row in totals for v in row])
    return bounds


def derivative(knots, coeff, degree):
    return [degree * (b-a) / (hi-lo) for a, b, lo, hi in zip(
        coeff[:-1], coeff[1:], knots[1:-degree-1], knots[degree+1:-1], strict=True)]


def curvature_certificate(knots, coeff, envelope, fixed):
    physical = [k * binary(SCALE_NM) for k in knots]
    outputs = []
    for axis, rows in enumerate((coeff, coeff.T)):
        second = [derivative(physical[1:-1], derivative(physical, row, 3), 2) for row in rows]
        derivative_field = np.asarray(second, dtype=object)
        aligned = derivative_field if axis == 0 else derivative_field.T
        worst = max(abs(v) + b for v, b in zip(aligned.ravel(), envelope[axis], strict=True))
        outputs.append(worst)
    return {'continuous_curvature_upper_nm_inverse': [float(v) for v in outputs],
            'signed_margin_nm_inverse': [float(binary(lim)-v) for lim, v in zip(fixed.caps, outputs, strict=True)],
            'full_continuous_curvature_pass': all(v <= binary(lim) for lim, v in zip(fixed.caps, outputs, strict=True))}


def controls():
    low, high, bad = [0, 0], [6, 6], [-6, -6]
    a, b, middle = [0, 6], [6, 0], [3, 3]
    t1, first = step_limit(a, bad, low, high)
    t2, second = step_limit(b, bad, low, high)
    t3, third = step_limit(middle, bad, low, high)
    same, _ = step_limit([0, 3], bad, low, high)
    assert t1 == t2 == same == 0 and t3 == Fraction(1, 3)
    assert first['same_side_blocked_pixels'] == [0] and second['same_side_blocked_pixels'] == [1]
    assert third['limiting_pixels'] == [0, 1]
    original_box_after_step(middle, bad, low, high, 6, t3)
    return {'single_anchor_maximum_steps': [encode(t1), encode(t2)],
            'complementary_midpoint_maximum_step': encode(t3), 'shared_saturation_maximum_step': encode(same)}


def read_surface(path, model):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['knots_nm'], model.spline.knots)
        u = data['readout_coefficients_nm']
        q = data['row_polynomial_coefficients_nm']
        r = data['reference_baseline']
    return u, q, r


def physical_scores(model, surface):
    height = model.readings.base + model.spline.native @ np.asarray(surface, dtype=float).ravel()
    depth = endpoints(height.reshape(N, N))[0]
    np.testing.assert_allclose(depth.ravel(), model.readings.aperture @ height, atol=TOL, rtol=0)
    return depth, p95(depth)


def evaluate(root, parent, output):
    r69 = checked_result(root / 'round-69', R69_SHA)
    r67 = checked_result(root / 'round-67', R67_SHA)
    r62 = checked_result(root / 'round-62', R62_SHA)
    r69_path = root / 'round-69' / r69['best_witness_file']
    r67_path = root / 'round-67' / r67['coefficient_witness_file']
    assert digest(r69_path) == r69['best_witness_sha256']
    assert digest(r67_path) == r67['coefficient_witness_sha256']
    seal = json.loads((root / 'round-69' / 'archive_receipt.json').read_text())
    assert seal['results_sha256'] == R69_SHA and not seal['strict_original_native_box_passed']
    assert parent['original_readouts'] == r69['original_reads']
    model = PhysicalModel(FixedReadings(r62))
    fixed = model.readings
    kn = [binary(k) / binary(SCALE_NM) for k in model.spline.knots]
    anchor_u, anchor_q, anchor_ref = read_surface(r67_path, model)
    trial_u, trial_q, trial_ref = read_surface(r69_path, model)
    (r67_field, r69_field), low, high, denominator = integer_rasters(kn, anchor_u, trial_u, fixed.error[:N*N])
    zero = [0] * (N*N)
    _, a = step_limit(r67_field, r69_field, low, high)
    _, b = step_limit(zero, r69_field, low, high)
    assert a['fraction'] == 0
    middle_twice = r67_field
    target_twice = [2*v for v in r69_field]
    lo2, hi2 = [2*v for v in low], [2*v for v in high]
    t, combined = step_limit(middle_twice, target_twice, lo2, hi2)
    common = sorted(set(a['same_side_blocked_pixels']) & set(b['same_side_blocked_pixels']))
    assert common == combined['same_side_blocked_pixels']
    native = original_box_after_step(middle_twice, target_twice, lo2, hi2, 2 * denominator, t)
    excess = max(max(l - v, v - h, 0) for l, h, v in zip(low, high, r69_field, strict=True))
    checkpoint = {'stage': 'original_raster_verified', 'R67_to_R69': a, 'analytic_to_R69': b,
                  'midpoint_to_R69': combined, 'exact_candidate_native_excess_nm': float(Fraction(excess, denominator)),
                  'exact_native_integer_denominator': str(denominator), **native}
    atomic_json(output / 'checkpoint.json', checkpoint)
    print(f'Exact native replay: {len(combined["candidate_violating_pixels"])} R69 violations, '
          f'{len(common)} shared blockers, maximum midpoint step {float(t):.16g}', flush=True)

    c67 = coefficients(kn, anchor_u, anchor_q)
    c69 = coefficients(kn, trial_u, trial_q)
    mid = c67 * Fraction(1, 2)
    selected = (1 - t) * mid + t * c69
    selected_ref = [(1 - t) * binary(a) / 2 + t * binary(b) for a, b in zip(anchor_ref, trial_ref, strict=True)]
    references = reference_certificate(kn, selected, selected_ref, fixed)
    curves = curvature_certificate(kn, selected, curve_envelopes(kn), fixed)
    d69, q69 = physical_scores(model, c69)
    _, q67 = physical_scores(model, c67)
    depths, scores = physical_scores(model, selected)
    np.testing.assert_allclose(q67, parent['R67_preserved_feasible_p95_nm'], atol=TOL, rtol=0)
    np.testing.assert_allclose(q69, r69['best']['p95_nm'], atol=TOL, rtol=0)
    movement = 2 * (1 - t) * max(abs(v) for v in (c69 - mid).ravel())
    assert np.max(abs(depths - d69)) <= float(movement) + TOL
    assert np.max(abs(scores - q69)) <= float(movement) + TOL
    certified = references['all_references_pass'] and curves['full_continuous_curvature_pass']
    negative = bool(certified and scores[1] + TOL < 0)
    required = r69['R66_required_shift_lower_nm']
    if negative:
        assert native['maximum_native_error_shift_nm'] >= required - TOL
    strict_prior = parent['R67_preserved_feasible_p95_nm'][1]
    adopted = bool(certified and t > 0 and scores[1] + TOL < strict_prior)
    upper = nextafter(float(scores[1] + TOL), inf) if adopted else strict_prior
    path = output / 'exact-segment-witness.npz'
    np.savez_compressed(path, knots_nm=model.spline.knots, anchor_u=anchor_u, anchor_q=anchor_q,
                        anchor_reference=anchor_ref, candidate_u=trial_u, candidate_q=trial_q,
                        candidate_reference=trial_ref, exact_weights=np.array([*encode((1-t)/2), *encode(t)]),
                        depths_nm=depths, p95_nm=scores)
    physical = {'R67_p95_nm': q67.tolist(), 'R69_tolerance_only_p95_nm': q69.tolist(),
                'segment_p95_nm': scores.tolist(), 'p95_movement_upper_nm': float(movement),
                'P95_reporting_outward_nm': TOL, 'R66_conditional_required_native_shift_nm': required,
                'full_model_second_fold_minimum_bracket_nm': [parent['second_fold_combined_outer_nm'][0], upper],
                'certified_original_observations_and_curvature': certified,
                'improved_feasible_upper_adopted': adopted,
                'certified_negative': negative}
    atomic_json(output / 'checkpoint.json', {**checkpoint, 'stage': 'physical_replay_completed',
                                            'reference_certificate': references, 'curvature_certificate': curves,
                                            'p95': physical, 'witness_sha256': digest(path)})
    return {**checkpoint, 'stage': 'physical_replay_completed',
            'reference_certificate': references, 'curvature_certificate': curves,
            'R67_source_npz_sha256': digest(r67_path), 'R69_source_npz_sha256': digest(r69_path),
            'R69_result_sha256': R69_SHA, 'R67_result_sha256': R67_SHA,
            'witness_npz_sha256': digest(path), 'witness_npz_file': path.name, **physical}


def time_limit(_signum, _frame):
    raise TimeoutError('Fixed 120-second certification budget exhausted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    parent = checked_result(args.parent, R70_SHA)
    receipt = json.loads((args.parent / 'archive_receipt.json').read_text())
    assert receipt['results_sha256'] == R70_SHA
    protocol = Path(__file__).with_name('protocol.md')
    (args.output / 'protocol.md').write_bytes(protocol.read_bytes())
    checks = controls()
    base = {'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(protocol),
            'theory_sha256': digest(protocol.with_name('theory.md')), 'parent_result_sha256': R70_SHA,
            'inherited_source_archive_sha256': parent['inherited_source_archive_sha256'],
            'original_readouts': parent['original_readouts'], 'original_error_box_nm': EPS.tolist(),
            'original_global_curvature_nm_inverse': parent['physical_curvature_bounds_nm_inverse'],
            'R70_intersected_outer_second_fold_nm': parent['second_fold_combined_outer_nm'],
            'fixed_certification_budget_seconds': INNER_SECONDS, 'small_controls': checks}
    atomic_json(args.output / 'checkpoint.json', {'stage': 'controls_passed', **base})
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, INNER_SECONDS)
    try:
        report = evaluate(args.parent.parent, parent, args.output)
    except TimeoutError:
        report = {'certification_status': 'budget_exhausted', 'improved_feasible_upper_adopted': False,
                  'full_model_second_fold_minimum_bracket_nm': [parent['second_fold_combined_outer_nm'][0],
                                                              parent['R67_preserved_feasible_p95_nm'][1]]}
    else:
        report['certification_status'] = 'completed'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(args.output / 'results.json', {**base, **report,
                'checkpoint_sha256': digest(args.output / 'checkpoint.json'),
                'elapsed_seconds': time.monotonic()-started})
    print(json.dumps({k: report[k] for k in ('certification_status', 'improved_feasible_upper_adopted',
                                             'full_model_second_fold_minimum_bracket_nm')}), flush=True)


if __name__ == '__main__':
    main()
