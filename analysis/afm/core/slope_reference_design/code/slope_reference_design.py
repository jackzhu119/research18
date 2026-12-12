"""Compare repeat scanning and two reference designs against a known slope."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np
from scipy.signal import max_len_seq

HERE = Path(__file__).resolve().parent
METHODS = ("repeat", "rectangle", "balanced_rectangle", "broadband")
TOL = 1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def csv_write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coefficients(profile):
    return np.fft.rfft(profile, norm="forward")[1:]


def rms_slope(amplitude, numbers, pitch, length):
    return float(np.linalg.norm(np.sqrt(2) * (2 * np.sin(np.pi * numbers / length) / pitch) * amplitude))


def artifacts(bits, contrast):
    sequence = max_len_seq(bits)[0].astype(int) * 2 - 1
    length = 2**bits - 1
    assert len(sequence) == length and abs(int(sequence.sum())) == 1
    periodic_autocorrelation = [int(sequence.dot(np.roll(sequence, k))) for k in range(length)]
    assert periodic_autocorrelation == [length] + [-1] * (length - 1)
    broadband = contrast * sequence
    ideal_min = contrast * np.sqrt(length + 1) / length
    np.testing.assert_allclose(np.abs(coefficients(broadband)), ideal_min, rtol=1e-13, atol=0)

    def rectangle(duty):
        return contrast * np.where(np.arange(length) < duty, 1, -1)

    candidate_duties = range(1, (length + 1) // 2)
    min_amplitudes = [float(np.min(np.abs(coefficients(rectangle(duty))))) for duty in candidate_duties]
    index = int(np.argmax(min_amplitudes))
    duty = list(candidate_duties)[index]
    standard = rectangle(duty)
    return broadband, standard, dict(
        period=length, rectangle_duty=duty, rectangle_duties_evaluated=len(min_amplitudes),
        rectangle_minimum_amplitude_nm=min_amplitudes[index],
        broadband_minimum_amplitude_nm=float(np.min(np.abs(coefficients(broadband)))),
        binary_minimax_bound_nm=ideal_min,
    )


def physical_profile(family, length, replicate, rms_nm, rng):
    phase = rng.uniform(0, 2 * np.pi, size=length // 2)
    xx = np.arange(length) / length
    if family == "ripple":
        z = sum(np.cos(2 * np.pi * k * xx + phase[k-1]) / k for k in [1, 3, 5])
    elif family == "trench":
        center = (length // 4 + 3 * replicate) % length
        circular_dist = np.minimum((np.arange(length)-center) % length, (center-np.arange(length)) % length)
        z = -2. * (circular_dist <= 1 + replicate) + .2 * np.cos(2 * np.pi * 2 * xx + phase[1])
    elif family == "grain":
        frequencies = np.fft.rfftfreq(length)
        random = rng.standard_normal(length)
        z = np.fft.irfft(np.fft.rfft(random) * np.exp(-0.5 * (6.0 * frequencies)**2), n=length)
    elif family == "corrugation":
        harmonics = np.arange(length // 2 - 4, length // 2 + 1)
        z = sum(np.cos(2 * np.pi * k * xx + phase[k-1]) for k in harmonics)
    else:
        raise ValueError(f"Unknown shape {family}")
    centered = z - np.mean(z)
    return centered * (rms_nm * np.sqrt(length) / np.linalg.norm(centered))


def temporal(omega, tau, speed):
    alpha = np.exp(-1 / (tau * speed))
    forward = (1-alpha) / (1-alpha * np.exp(-1j * omega))
    return np.stack((forward, forward.conjugate()))


def blur(omega, sigma):
    return np.exp(-.5 * (sigma * omega)**2)


def disk(rng, shape, radius):
    return radius * np.sqrt(rng.random(shape)) * np.exp(2j*np.pi*rng.random(shape))


def receive(truth, spatial, transfer, noise):
    return truth * spatial * transfer + noise


def product_interval(measured, transfer, noise):
    magnitude = np.abs(measured)
    temporal_size = np.abs(transfer)
    lower = np.maximum(0.0, magnitude - noise) / temporal_size
    upper = (magnitude + noise) / temporal_size
    return np.max(lower, axis=0), np.min(upper, axis=0)


def certify_gain(standard_magnitudes, observed_product, error, spatial_lower):
    lower, upper = observed_product
    base_low = np.maximum(0, standard_magnitudes-error)
    base_high = standard_magnitudes + error
    inferred_low = np.divide(lower, base_high, out=np.zeros_like(lower), where=base_high > 0)
    inferred_high = np.divide(upper, base_low, out=np.ones_like(upper), where=base_low > 0)
    return np.maximum(spatial_lower, inferred_low), np.minimum(1., inferred_high)


def invert_interval(target, gain, numbers, pitch, length):
    lower, upper = target
    g_low, g_high = gain
    bad = int(np.count_nonzero((lower > upper + TOL) | (g_low > g_high + TOL) | (g_high <= 0)))
    if bad:
        return None, None, bad
    l = rms_slope(lower / g_high, numbers, pitch, length)
    u = rms_slope(upper / g_low, numbers, pitch, length)
    assert l <= u + TOL
    return l, max(l, u), 0


def controls():
    expected = {"pure_delay_phase_changes": True, "blur_ambiguity": True,
                "reference_removes_ambiguity": True, "mismatched_transfer_excludes_truth": True}
    n = 31
    k = np.arange(1, (n + 1) // 2)
    w = 2*np.pi*k/n
    g = blur(w, .45)
    x = np.zeros(len(k), dtype=complex)
    x[-1] = 2j
    p = x * g
    tf = temporal(w, .48, 1.)
    t2 = temporal(w, .48, 2.)
    y = receive(x, g, tf, np.zeros(tf.shape))
    np.testing.assert_allclose(y, receive(p, np.ones_like(g), tf, np.zeros(tf.shape)), atol=1e-14)
    np.testing.assert_allclose(receive(x, g, t2, np.zeros(tf.shape)), receive(p, np.ones_like(g), t2, np.zeros(tf.shape)), atol=1e-14)
    shifted = y * np.exp(1j * w * np.array([[2], [-2]]))
    assert not np.allclose(shifted, y)
    raw = product_interval(y, tf, 0.)
    for a, b in zip(raw, product_interval(shifted, tf, 0.), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-14)
    reference = coefficients(artifacts(5, 2.)[0])
    cal = receive(reference, g, tf, np.zeros(tf.shape))
    gain = certify_gain(np.abs(reference), product_interval(cal, tf, 0.), 0., g)
    test = invert_interval(raw, gain, k, 4., n)
    truth = rms_slope(np.abs(x), k, 4., n)
    np.testing.assert_allclose(test[:2], [truth, truth], rtol=0, atol=1e-14)
    unsafe = receive(reference, np.ones_like(g), tf, np.zeros(tf.shape))
    bad = invert_interval(raw, certify_gain(np.abs(reference), product_interval(unsafe, tf, 0.), 0., g), k, 4., n)
    assert bad[1] < truth
    return expected


def science_summary(records, references):
    groups = defaultdict(list)
    for row in records:
        groups[(row["condition"], row["family"], row["method"])].append(row)
    lines = []
    for (condition, family, method), rows in sorted(groups.items()):
        widths = [a["width"] for a in rows if a["width"] is not None]
        lines.append(dict(
            condition=condition, family=family, method=method, cases=len(rows),
            valid_cases=len(widths), cover=sum(a["covers"] for a in rows),
            inconsistent=sum(a["inconsistent_bins"] > 0 for a in rows),
            width_median=float(np.median(widths)) if widths else None,
            median_repeat_lower=float(np.median([a["repeat_lower_width"] for a in rows])),
        ))
    by_case = defaultdict(dict)
    for row in records:
        if row["condition"] == "shared":
            by_case[row["case"]][row["method"]] = row
    paired = defaultdict(list)
    for case in by_case.values():
        wide, rect, balanced, repeat = (case[name] for name in (
            "broadband", "rectangle", "balanced_rectangle", "repeat"
        ))
        if any(x["width"] is None for x in (wide, rect, balanced)):
            continue
        rectangle_oracle = min(rect["width"], balanced["width"])
        paired[wide["family"]].append((rectangle_oracle-wide["width"],
                                      repeat["repeat_lower_width"]-wide["width"]))
    scores = {family: dict(
        cases=len(gains),
        median_narrower_than_rectangle=float(np.median([g[0] for g in gains])),
        median_narrower_than_repeat_lower_bound=float(np.median([g[1] for g in gains])),
        narrower_than_both=sum(all(x > TOL for x in g) for g in gains))
        for family, gains in sorted(paired.items())}
    lawful = [a for a in records if a["condition"] == "shared"]
    failures = [a for a in records if a["condition"] == "mismatched" and a["method"] != "repeat" and not a["covers"]]
    return dict(
        references=references,
        lawful_constraints_check=all(a["covers"] for a in lawful),
        width_prediction_met=len(scores)==4 and all(x["cases"]==36
            and x["median_narrower_than_rectangle"] > TOL
            and x["median_narrower_than_repeat_lower_bound"] > TOL for x in scores.values()),
        mismatch_detected_or_missed_truth=len(failures),
        families=scores,
        groups=lines,
    )


def run(output):
    signal.alarm(120)
    started = time.monotonic()
    output.mkdir(exist_ok=True)
    for name in ("protocol.md", "design.json"):
        shutil.copyfile(HERE / name, output / name)
    design = json.loads((HERE / "design.json").read_text())
    checks = controls()
    results, proof_rows, references = [], [], []
    seed = design["rng_seed"]
    eps = design["coefficient_noise_nm"]
    delta = design["certified_coefficient_error_nm"]
    pitch = design["pitch_nm"]
    first_speed, second_speed = design["normalized_speeds"]
    case_no = 0
    for bits in design["register_bits"]:
        wide, rectangle, reference_meta = artifacts(bits, design["reference_half_contrast_nm"])
        references.append(reference_meta)
        n = len(wide)
        ordinary = design["reference_half_contrast_nm"] * np.where(np.arange(n) < n // 2, 1, -1)
        standard = {"broadband": coefficients(wide), "rectangle": coefficients(rectangle),
                    "balanced_rectangle": coefficients(ordinary)}
        k = np.arange(1, (n+1)//2)
        omega = 2*np.pi*k/n
        physical_lower = blur(omega, design["blur_prior_max_pixels"])
        for family_no, family in enumerate(design["families"]):
            for replicate, rms_nm in enumerate(design["truth_rms_nm_by_replicate"]):
                rng = np.random.default_rng([seed, bits, family_no, replicate])
                latent = physical_profile(family, n, replicate, rms_nm, rng)
                truth = coefficients(latent)
                exact = rms_slope(np.abs(truth), k, pitch, n)
                np.testing.assert_allclose(exact, np.std((np.roll(latent, -1)-latent) / pitch), rtol=1e-12)
                for scanner_id, scanner in enumerate(design["scanner_configs"]):
                    case_no += 1
                    rng = np.random.default_rng([seed, bits, family_no, replicate, scanner_id, 99])
                    sigma = scanner["blur_pixels"]
                    t1 = temporal(omega, scanner["temporal_samples"], first_speed)
                    t2 = temporal(omega, scanner["temporal_samples"], second_speed)
                    g = blur(omega, sigma)
                    z_first = disk(rng, t1.shape, eps)
                    z_second = disk(rng, t2.shape, eps)
                    artifact_error = disk(rng, truth.shape, delta)
                    first = receive(truth, g, t1, z_first)
                    second = receive(truth, g, t2, z_second)
                    first_bounds = product_interval(first, t1, eps)
                    repeat_bounds = product_interval(np.vstack((first, second)), np.vstack((t1, t2)), eps)
                    # These two profiles differ in actual slope and give identical recordings.
                    blur_product = truth * g
                    low_world = blur_product
                    high_world = blur_product / physical_lower
                    for measurement, T, noise in ((first, t1, z_first), (second, t2, z_second)):
                        np.testing.assert_allclose(receive(low_world, np.ones_like(g), T, noise), measurement, rtol=1e-13, atol=1e-14)
                        np.testing.assert_allclose(receive(high_world, physical_lower, T, noise), measurement, rtol=1e-13, atol=1e-14)
                    repeat_low = rms_slope(np.abs(low_world), k, pitch, n)
                    repeat_high = rms_slope(np.abs(high_world), k, pitch, n)
                    guaranteed_width = repeat_high - repeat_low
                    for condition in ("shared", "mismatched"):
                        ref_sigma = sigma if condition == "shared" else design["shifted_reference_blur_pixels"]
                        cal_gain = blur(omega, ref_sigma)
                        for method in METHODS:
                            if method == "repeat":
                                gain = physical_lower, np.ones_like(physical_lower)
                                target = repeat_bounds
                            else:
                                nominal = standard[method]
                                measured = receive(nominal + artifact_error, cal_gain, t1, z_second)
                                gain = certify_gain(np.abs(nominal), product_interval(measured, t1, eps), delta, physical_lower)
                                target = first_bounds
                            lo, hi, bad = invert_interval(target, gain, k, pitch, n)
                            covers = lo is not None and lo - TOL <= exact <= hi + TOL
                            if condition == "shared":
                                assert np.all(gain[0] <= g + TOL) and np.all(g <= gain[1] + TOL)
                            row = dict(case=case_no, length=n, family=family, replicate=replicate, scanner=scanner_id,
                                       condition=condition, method=method, ground_truth=exact,
                                       lo=lo, hi=hi, width=hi-lo if hi is not None else None,
                                       covers=bool(covers), inconsistent_bins=bad,
                                       repeat_world_low=repeat_low, repeat_world_high=repeat_high,
                                       repeat_lower_width=guaranteed_width)
                            results.append(row)
                            for at, harmonic in enumerate(k):
                                proof_rows.append(dict(case=case_no, condition=condition, method=method, harmonic=harmonic,
                                                       target_lo=target[0][at], target_hi=target[1][at],
                                                       gain_lo=gain[0][at], gain_hi=gain[1][at],
                                                       true_amplitude=abs(truth[at]), physical_gain=g[at]))
                    write_json(output / "checkpoint.json", dict(cases=case_no, scored_rows=len(results)))
    assert case_no == 144 and len(results) == 1152
    csv_write(output / "slope_intervals.csv", results)
    csv_write(output / "frequency_bounds.csv", proof_rows)
    hashes = {name: sha(output / name) for name in (
        "protocol.md", "design.json", "checkpoint.json", "slope_intervals.csv", "frequency_bounds.csv"
    )}
    write_json(output / "results.json", dict(
        cases=case_no, rows=len(results), band_bounds=len(proof_rows),
        independent_physical_records=0, synthetic_latent_profiles=48,
        controls=checks, proof_files_sha256=hashes, program_sha256=sha(Path(__file__)),
        **science_summary(results, references), elapsed_s=time.monotonic()-started,
    ))
    signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
