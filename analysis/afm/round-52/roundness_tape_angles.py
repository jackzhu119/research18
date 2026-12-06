"""Measure probe angles from tape records and test a frozen roundness transfer."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from roundness_center_transfer import (
    ARCHIVE_TURNS, ORDERS, PRIMARY_TURNS, PULSES, SOURCE_MD5, SOURCE_SHA,
    digest, final_package_records, measured_probes,
)


PIECES = ("TK1", "TK2")
R51_SHA = "bb628f262990e6a47598158a89f09586e8f720f633af6ea751a0928f744fc2e4"
NOMINAL_PAIRS = np.array([49.75, 88.75, 39.0])
PAIR_PROBES = ((0, 1), (0, 2), (1, 2))
PAIR_DESIGN = np.array([[1, 0], [0, 1], [-1, 1]])
ENCODER_DEG = 360 / PULSES
BOX_CELLS = 32


def match_turn(turn):
    difference = np.roll(turn, -3, axis=0) - np.roll(turn, 3, axis=0)
    leading = difference.argmax(axis=0)
    trailing = difference.argmin(axis=0)
    width = ENCODER_DEG * ((trailing - leading) % PULSES)
    index = np.arange(PULSES)
    flags = []
    dominance = []
    for probe in range(3):
        for edge, sign in ((leading[probe], 1), (trailing[probe], -1)):
            distance = abs((index - edge + PULSES // 2) % PULSES - PULSES // 2)
            values = sign * difference[:, probe]
            dominance.append(float(values[edge] / max(1e-12, np.max(values[distance > 8]))))
    if min(dominance) < 3 or np.any((width < 1) | (width > 20)):
        flags.append("marker_shape")
    transform = np.fft.rfft(difference, axis=0)
    norm = np.linalg.norm(difference, axis=0)
    pairs = []
    for pair, (i, j) in enumerate(PAIR_PROBES):
        corr = np.fft.irfft(transform[:, i].conjugate() * transform[:, j])
        corr /= max(1e-12, norm[i] * norm[j])
        candidates = index[abs(index * ENCODER_DEG - NOMINAL_PAIRS[pair]) <= 5]
        peak = candidates[corr[candidates].argmax()]
        away = candidates[abs(candidates - peak) > 8]
        gap = float(corr[peak] - corr[away].max())
        if corr[peak] < 0.75 or gap < 0.20 or peak in (candidates[0], candidates[-1]):
            flags.append(f"pair_{i+1}{j+1}_ambiguous_peak")
        left, middle, right = corr[peak - 1 : peak + 2]
        curvature = left - 2 * middle + right
        subpixel = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
        lag = peak + subpixel
        left_lag = (leading[j] - leading[i]) % PULSES
        right_lag = (trailing[j] - trailing[i]) % PULSES
        if max(abs(left_lag - lag), abs(right_lag - lag)) > 3:
            flags.append(f"pair_{i+1}{j+1}_edge_delay")
        pairs.append({
            "pairs": f"{i+1}{j+1}", "correlation_peak": float(middle), "runner_up_gap": gap,
            "lag_samples": float(lag), "leading_lag_samples": int(left_lag),
            "trailing_lag_samples": int(right_lag),
        })
    closure = pairs[0]["lag_samples"] + pairs[2]["lag_samples"] - pairs[1]["lag_samples"]
    if abs(closure) > 2:
        flags.append("closure")
    return pairs, float(closure), min(dominance), width.tolist(), flags


def calibration_control():
    starts = np.array([0.0, 345.25, 616.40])
    u = np.arange(PULSES)[:, None] - starts
    known = np.tanh((u - 475) / 4) - np.tanh((u - 538) / 4)
    pairs, closure, _, _, flags = match_turn(known)
    errors = [row["lag_samples"] - (starts[j] - starts[i]) for row, (i, j) in zip(pairs, PAIR_PROBES)]
    if flags or max(abs(np.array(errors))) >= 0.1:
        raise ValueError("Known tape shifts are not recovered")
    return {"lag_max_abs_error_samples": float(max(abs(np.array(errors)))), "closure_samples": closure}


def tape_fit(source, piece):
    identifier = f"multiprobe/{piece}_tapes.csv"
    with source.open(identifier) as stream:
        raw = np.loadtxt(stream, delimiter=",")
    if raw.shape != (10 * PULSES, 5) or not np.isfinite(raw).all() or not np.array_equal(raw[:, 0], np.arange(len(raw))):
        raise ValueError(f"Malformed tape trace {identifier}")
    rows = []
    flags = []
    marker_ratio = []
    widths_deg = []
    for i, turn in enumerate(raw[:, 1:4].reshape(10, PULSES, 3) / 409.6, 1):
        pairs, closure, dominance, widths, reasons = match_turn(turn)
        rows.extend({
            "piece": piece, "turn": i, "role": "estimate" if i <= 5 else "tape_holdout",
            "closure_samples": closure, "minimum_edge_dominance": dominance,
            "marker_widths_deg": "/".join(f"{v:.3f}" for v in widths), **r,
        } for r in pairs)
        flags.extend(f"turn_{i}_{reason}" for reason in reasons)
        marker_ratio.append(dominance)
        widths_deg.extend(widths)
    lags, leads, trails = (
        np.array([r[key] for r in rows]).reshape(10, 3)
        for key in ("lag_samples", "leading_lag_samples", "trailing_lag_samples")
    )
    medians = np.median(lags[:5], axis=0)
    fitted = np.linalg.lstsq(PAIR_DESIGN, medians, rcond=None)[0]
    fit_pairs = PAIR_DESIGN @ fitted
    holdout_deviation = abs(lags[5:] - fit_pairs).max(axis=0)
    if np.any(holdout_deviation > 2):
        flags.append("heldout_tape_lag")
    radius = np.stack([abs(data[:, :2] - fitted) for data in (lags, leads, trails)]).max(axis=(0, 1)) + 1
    angles_deg = (fitted * ENCODER_DEG).tolist()
    radii_deg = (radius * ENCODER_DEG).tolist()
    return {
        "record_id": identifier, "winding_from_marker_order": -1, "dev_med_pairs_deg": (medians * ENCODER_DEG).tolist(),
        "angle_s2_s3_relative_s1_deg": angles_deg, "empirical_half_width_deg": radii_deg,
        "heldout_max_abs_deviation_deg": (holdout_deviation * ENCODER_DEG).tolist(),
        "max_abs_closure_deg": max(abs(r["closure_samples"]) for r in rows) * ENCODER_DEG,
        "correlation_min": min(r["correlation_peak"] for r in rows), "min_peak_gap": min(r["runner_up_gap"] for r in rows),
        "min_edge_dominance": min(marker_ratio), "marker_width_deg_min_max": [min(widths_deg), max(widths_deg)],
        "qualifying": not flags, "flags": flags,
    }, rows


def response(angles_deg, winding):
    phi = np.deg2rad(np.c_[np.zeros(len(angles_deg)), angles_deg])
    weights = np.cross(np.cos(phi), np.sin(phi))
    vectors = np.exp(1j * winding * ORDERS[None, :, None] * phi[:, None, :])
    denominator = np.sum(weights[:, None, :] * vectors, axis=-1)
    return weights, vectors, denominator


def magnitude_at(spectra, angles, winding):
    weights, _, denom = response(np.array([angles]), winding)
    return abs(np.sum(spectra * weights[0], axis=1) / denom[0])


def angular_bounds(spectra, ref, angles, widths, winding):
    widths = np.array(widths, dtype=float)
    unit_cells = -1 + (2 * np.arange(BOX_CELLS) + 1) / BOX_CELLS
    delta = np.stack(np.meshgrid(unit_cells, unit_cells), axis=-1).reshape(-1, 2)
    points = angles + delta * widths
    weights, vectors, denom = response(points, winding)
    d2, d3 = np.deg2rad(widths / BOX_CELLS)
    b = np.array([d2 + d3, d3, d2])
    t = ORDERS[:, None] * [0, d2, d3]
    L = abs(denom) - b.sum() - abs(weights) @ t.T
    if np.min(L) <= 0:
        return None
    h = (weights @ spectra.T) / denom
    radius = (
        abs(spectra[None, :, :] - h[:, :, None] * vectors) @ b
        + abs(h) * ((abs(weights) + b) @ t.T)
    ) / L + 1e-12
    amplitude = abs(h)
    errors = np.sqrt(np.mean((amplitude - ref) ** 2, axis=1))
    spread = np.sqrt(np.mean(radius**2, axis=1))
    return {
        "rmse_um": [max(0.0, float(np.min(errors - spread))), float(np.max(errors + spread))],
        "measured_angle_grid_rmse_um": [float(np.min(errors)), float(np.max(errors))],
        "spectrum_low_um": np.maximum(0, np.min(amplitude - radius, axis=0)).tolist(),
        "spectrum_high_um": np.max(amplitude + radius, axis=0).tolist(),
    }


def iso_angle_radius(spectra, ref, angles, winding, rmse, baseline):
    safe = 0.0
    maximum = 5.0
    if rmse == baseline:
        return safe
    for _ in range(10):
        mid = (safe + maximum) / 2
        band = angular_bounds(spectra, ref, angles, [mid, mid], winding)
        if band and (band["rmse_um"][1] < baseline if rmse < baseline else band["rmse_um"][0] > baseline):
            safe = mid
        else:
            maximum = mid
    return safe


def score_case(source, piece, tape, r51, rows_r51):
    winding = r51["winding_from_first_record"]
    first, _ = measured_probes(source, piece, 1)
    held, _ = measured_probes(source, piece, 2)
    angles = np.array(tape["angle_s2_s3_relative_s1_deg"])
    output = {}
    table = []
    for n in (PRIMARY_TURNS, ARCHIVE_TURNS):
        rows = [r for r in rows_r51 if r["piece"] == piece and int(r["technical_turns_per_run"]) == n]
        numbers = [int(row["harmonic_upr"]) for row in rows]
        if numbers != ORDERS.tolist():
            raise ValueError("R51 harmonic ordering differs from the frozen analysis")
        ref = np.array([float(r["tr31c_amplitude_um"]) for r in rows])
        spectra = held[:n].mean(axis=0)
        estimated = magnitude_at(spectra, angles, winding)
        earlier = magnitude_at(first[:n].mean(axis=0), angles, winding)
        rmse = float(np.sqrt(np.mean((estimated - ref)**2)))
        bounds = angular_bounds(spectra, ref, angles, tape["empirical_half_width_deg"], winding)
        metrics = {}
        for comparison, label in (
            ("projection", "nominal_projection"), ("coherent_average", "coherent_average"), ("median_amplitude", "median_amplitude"),
        ):
            base = np.array([float(r[f"{comparison}_second_amplitude_um"]) for r in rows])
            rmse_base = r51[str(n)]["holdout_external_rmse_um"][comparison]
            delta = rmse**2 - rmse_base**2
            difference = float(np.mean(abs(estimated - base)))
            metrics[label] = {
                "sealed_r51_rmse_um": rmse_base,
                "delta_rmse_tape_minus_baseline_um": rmse - rmse_base,
                "reference_rank_reversal_radius_um": abs(delta) / (2 * difference) if difference else None,
            }
            if n == PRIMARY_TURNS and label in ("nominal_projection", "coherent_average"):
                metrics[label]["certified_isotropic_angle_radius_deg"] = iso_angle_radius(
                    spectra, ref, angles, winding, rmse, rmse_base
                )
        for i, row in enumerate(rows):
            table.append({
                **row, "tape_angle_first_amp_um": float(earlier[i]), "tape_angle_second_amp_um": float(estimated[i]),
                "tape_angle_second_error_um": float(estimated[i] - ref[i]),
                "angle_envelope_spectrum_low_um": bounds["spectrum_low_um"][i] if bounds else None,
                "angle_envelope_spectrum_high_um": bounds["spectrum_high_um"][i] if bounds else None,
            })
        output[str(n)] = {
            "tape_angle_external_rmse_um": rmse, "tape_angle_repeat_rmse_um": float(np.sqrt(np.mean((estimated - earlier)**2))),
            "angle_envelope_reference_fixed_rmse_um": bounds["rmse_um"] if bounds else None,
            "angle_grid_reference_fixed_rmse_um": bounds["measured_angle_grid_rmse_um"] if bounds else None,
            "baseline_comparison": metrics,
        }
    return output, table


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    return digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "protocol", "ledger", "r51_directory", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if digest(args.archive) != SOURCE_SHA or digest(args.archive, "md5") != SOURCE_MD5:
        raise ValueError("Zenodo raw archive differs from the pinned release")
    prev_results = args.r51_directory / "results.json"
    if digest(prev_results) != R51_SHA:
        raise ValueError("R51 result digest mismatch")
    tape_rows = []
    estimate = {}
    control = calibration_control()
    result = {
        "round": "round-52", "source_sha256": SOURCE_SHA, "source_md5": SOURCE_MD5, "r51_result_sha256": R51_SHA,
        "protocol_sha256": digest(args.protocol), "script_sha256": digest(Path(__file__)),
        "encoder_step_deg": ENCODER_DEG, "tape_control": control,
        "source_report": "no independent tape-to-untaped fixture continuity or axial plane certificate",
    }
    with ZipFile(args.archive) as source:
        original, aliases, supporting = final_package_records(source, args.ledger)
        for piece in PIECES:
            estimate[piece], rows = tape_fit(source, piece)
            tape_rows.extend(rows)
        calibrated = np.array([estimate[p]["angle_s2_s3_relative_s1_deg"] for p in PIECES])
        half = np.array([estimate[p]["empirical_half_width_deg"] for p in PIECES])
        overlap = np.all(np.max(calibrated - half, axis=0) <= np.min(calibrated + half, axis=0))
        eligible = bool(overlap and all(row["qualifying"] for row in estimate.values()))
        estimate_path = args.output / "tape_calibration.json"
        write_json(estimate_path, {"pieces": estimate, "overlapping_probe_angle_ranges": bool(overlap), "eligible": eligible})
        result.update(
            source_acquisitions=original, tr31c_alias_csv_files=aliases, support_files=supporting, taped_acquisitions=2,
            tape_calibration_sha256=digest(estimate_path),
            tape_delay_csv_sha256=write_csv(args.output / "tape_delays.csv", tape_rows),
            tape_calibration=estimate, scoring_status="ineligible_geometry",
        )
        if eligible:
            r51 = json.loads(prev_results.read_text(encoding="utf-8"))
            prev_table = args.r51_directory / "harmonics.csv"
            if digest(prev_table) != r51["harmonics_sha256"]:
                raise ValueError("R51 harmonic table differs from sealed result")
            with prev_table.open(encoding="utf-8", newline="") as stream:
                rows_r51 = list(csv.DictReader(stream))
            same_winding = all(estimate[p]["winding_from_marker_order"] == r51["workpieces"][p]["winding_from_first_record"] for p in PIECES)
            if same_winding:
                workpieces = {}
                harmonic_rows = []
                for piece in PIECES:
                    workpieces[piece], rows = score_case(source, piece, estimate[piece], r51["workpieces"][piece], rows_r51)
                    harmonic_rows.extend(rows)
                result.update(
                    scoring_status="completed_conditional_transfer", workpieces=workpieces,
                    harmonics_sha256=write_csv(args.output / "harmonics.csv", harmonic_rows),
                )
            else:
                result["scoring_status"] = "ineligible_winding_transfer"
    write_json(args.output / "results.json", result)
    print(result["scoring_status"])


if __name__ == "__main__":
    main()
