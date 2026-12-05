"""Compare registered TGZ1 step heights with and without the synchronous probe."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from interferometer_phase_transfer import ARCHIVE_SHA256, DATASET, load_measurements, save_table


TRAIN_LINES = 6
BLOCK_SIZE = 6
HALF_WINDOW = 0.10
NOMINAL_STEP_NM = 21.4
STEP_REFERENCE_HALF_WIDTH_NM = 1.5


def probe_calibration(calibrations):
    signal = calibrations[:, :, 3]
    lower = signal.min(axis=1).max()
    upper = signal.max(axis=1).min()
    guard = 0.1 * (upper - lower)
    lower, upper = lower + guard, upper - guard
    middle, half = (upper + lower) / 2, (upper - lower) / 2
    if half <= 0:
        raise ValueError("The probe calibrations have no common support")
    fitted = []
    for row in calibrations:
        amplitude = row[:, 3]
        mask = (amplitude >= lower) & (amplitude <= upper)
        normalized = (amplitude[mask] - middle) / half
        z = (row[mask, 2] - row[0, 2]) * 1e9
        coefficients = np.polynomial.polynomial.polyfit(normalized, z, 3)
        coefficients[0] = 0.0
        fitted.append(coefficients)
    return lower, upper, np.mean(fitted, axis=0)


def trajectory(scans):
    xy = scans[:, :, :2] * 1e6
    origin = xy[:TRAIN_LINES, 0].mean(axis=0)
    axis = (xy[:TRAIN_LINES, -1] - xy[:TRAIN_LINES, 0]).mean(axis=0)
    axis /= np.linalg.norm(axis)
    transverse = np.array((-axis[1], axis[0]))
    along = (xy - origin) @ axis
    cross = (xy - origin) @ transverse
    if not np.all(np.diff(along, axis=1) > 0):
        raise ValueError("The pinned trajectories do not all advance along the common line")
    return along, cross, axis


def detrended(x, values):
    centered = x - x.mean()
    return values - values.mean() - centered * (centered @ values) / (centered @ centered)


def carrier(x, height, period):
    return np.exp(-2j * np.pi * x / period) @ detrended(x, height)


def windows_from_training(along, stage):
    common_left, common_right = along[:, 0].max(), along[:, -1].min()
    grid = np.arange(common_left, common_right, 0.005)
    training = np.stack([
        np.interp(grid, x, h) for x, h in zip(along[:TRAIN_LINES], stage[:TRAIN_LINES], strict=True)
    ])
    reference = training.mean(axis=0)
    periods = np.linspace(2.95, 3.05, 101)
    amplitude = np.array([carrier(grid, reference, p) for p in periods])
    best = np.argmax(abs(amplitude))
    period, phase = periods[best], np.angle(amplitude[best])
    first = -phase * period / (2 * np.pi)
    half_support = (0.5 + HALF_WINDOW) * period
    k_min = int(np.ceil((common_left + half_support - first) / period))
    k_max = int(np.floor((common_right - half_support - first) / period))
    centers = first + np.arange(k_min, k_max + 1) * period
    if len(centers) == 0 or amplitude[best] == 0:
        raise ValueError("No periodic platform windows in the shared training support")
    return period, phase, centers, grid


def step_weights(x, center, period):
    relative = (x - center) / period
    bands = tuple(abs(relative - c) <= HALF_WINDOW for c in (-0.5, 0, 0.5))
    if any(np.count_nonzero(w) < 2 for w in bands):
        raise ValueError("Incomplete low/high/low window")
    use = bands[0] | bands[1] | bands[2]
    indicator = bands[1][use].astype(float)
    independent = detrended(relative[use], indicator)
    return use, independent / (independent @ indicator)


def material_steps(along, stage, probe, centers, period, records):
    stage_steps = np.empty((len(along), len(centers)))
    probe_steps = np.empty_like(stage_steps)
    rows = []
    for i in range(TRAIN_LINES, len(along)):
        for j, center in enumerate(centers):
            use, weights = step_weights(along[i], center, period)
            direct = float(weights @ stage[i, use])
            correction = float(weights @ probe[i, use])
            stage_steps[i, j] = direct
            probe_steps[i, j] = correction
            rows.append({
                "member": records[i]["member"], "line": i + 1,
                "holdout_block": (i - TRAIN_LINES) // BLOCK_SIZE + 1,
                "step": j + 1, "center_um": float(center),
                "native_samples": int(use.sum()), "interferometer_nm": direct,
                "synchronous_probe_component_nm": correction, "with_probe_nm": direct + correction,
            })
    return stage_steps[TRAIN_LINES:], probe_steps[TRAIN_LINES:], rows


def component_summary(stage, correction, name):
    direct_var = stage.var(axis=0, ddof=1).mean()
    correction_var = correction.var(axis=0, ddof=1).mean()
    cross = ((stage - stage.mean(axis=0)) * (correction - correction.mean(axis=0))).sum(axis=0)
    cross = cross.mean() / (len(stage) - 1)
    with_probe = stage + correction
    corrected_var = with_probe.var(axis=0, ddof=1).mean()
    if not np.isclose(corrected_var - direct_var, correction_var + 2 * cross, rtol=1e-9, atol=1e-12):
        raise ValueError("The paired variance does not reconcile")
    return {
        "cohort": name, "n_lines": len(stage), "n_steps": stage.shape[1],
        "stage_sigma_nm": float(np.sqrt(direct_var)),
        "synchronous_sigma_nm": float(np.sqrt(corrected_var)),
        "probe_sigma_nm": float(np.sqrt(correction_var)),
        "stage_probe_covariance_nm2": float(cross),
        "stage_line_mean_sigma_nm": float(stage.mean(axis=1).std(ddof=1)),
        "synchronous_line_mean_sigma_nm": float(with_probe.mean(axis=1).std(ddof=1)),
        "stage_mean_height_nm": float(stage.mean()),
        "synchronous_mean_height_nm": float(with_probe.mean()),
    }


def controls():
    x = np.linspace(-0.7, 0.7, 1401)
    use, weights = step_weights(x, 0.0, 1.0)
    true_step = 21.4
    terrace = 5 + 2 * x + true_step * (abs(x) < 0.25)
    disturbance = 2 * (abs(x) < 0.25)
    if not np.allclose(
        [weights @ terrace[use], weights @ (terrace - disturbance)[use] + weights @ disturbance[use]],
        true_step, atol=1e-10,
    ):
        raise ValueError("The known terrace height was not recovered")
    stage = np.array([[21.0, 21.1], [21.4, 21.5], [21.8, 21.9]])
    correction = np.array([[.4, .4], [0, 0], [-.4, -.4]])
    paired = component_summary(stage, correction, "known_synchronous")
    shifted = component_summary(stage, np.roll(correction, 1, axis=0), "known_non_synchronous")
    if not (paired["synchronous_sigma_nm"] < 1e-10 < shifted["synchronous_sigma_nm"]):
        raise ValueError("The correct pairing failed its technical-repeat control")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("r42_manifest", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    controls()
    with args.archive.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint != ARCHIVE_SHA256:
        raise ValueError("The Zenodo archive differs from the recorded release")
    with ZipFile(args.archive) as archive:
        calibration, calibration_records = load_measurements(
            archive, "10_Calibrations", 50, 1101, "reused_contact_calibration",
        )
        scans, scan_records = load_measurements(archive, "40_Scans", 30, 90002, "holdout_step_scan")
    with args.r42_manifest.open(encoding="utf-8", newline="") as stream:
        used = {r["member"]: r["sha256"] for r in csv.DictReader(stream)}
    if any(used.get(r["member"]) != r["sha256"] for r in calibration_records):
        raise ValueError("Contact calibration does not match R42's exposure record")
    if any(r["member"] in used for r in scan_records):
        raise ValueError("A proposed step scan was previously used in R42")
    for record in scan_records[:TRAIN_LINES]:
        record["role"] = "development_geometry"

    lo, hi, response = probe_calibration(calibration)
    amplitude = scans[:, :, 3]
    if np.any(amplitude < lo) or np.any(amplitude > hi):
        raise ValueError("At least one registered scan exceeds the calibration domain")
    stage = -(scans[:, :, 2] - scans[:, :1, 2]) * 1e9
    normalized = (2 * amplitude - lo - hi) / (hi - lo)
    probe = np.polynomial.polynomial.polyval(normalized, response)
    along, cross, axis = trajectory(scans)
    period, phase, centers, grid = windows_from_training(along, stage)
    geometry, start_times = [], []
    for record, x, y, h, a in zip(scan_records, along, cross, stage, amplitude, strict=True):
        line_phase = np.angle(carrier(grid, np.interp(grid, x, h), period))
        shift = np.angle(np.exp(1j * (phase - line_phase))) * period / (2 * np.pi)
        if abs(shift) + HALF_WINDOW * period >= 0.25 * period:
            raise ValueError(f"Same-feature support is unresolved for {record['member']}")
        time = datetime.strptime(Path(record["member"]).stem.removeprefix("Scan "), "%Y-%m-%d_%H.%M.%S")
        start_times.append(time)
        geometry.append({
            "member": record["member"], "role": record["role"], "start_time_in_archive": time.isoformat(),
            "start_um": float(x[0]), "end_um": float(x[-1]),
            "mean_cross_track_nm": float(y.mean() * 1000), "cross_track_span_nm": float(np.ptp(y) * 1000),
            "median_projected_spacing_nm": float(np.median(np.diff(x)) * 1000),
            "carrier_shift_nm": float(shift * 1000), "min_probe_count": int(a.min()),
            "max_probe_count": int(a.max()),
        })
    direct, component, steps = material_steps(along, stage, probe, centers, period, scan_records)
    scoring = [component_summary(direct, component, "holdout_all")]
    for number, first in enumerate(range(0, len(direct), BLOCK_SIZE), 1):
        selection = slice(first, first + BLOCK_SIZE)
        scoring.append(component_summary(direct[selection], component[selection], f"holdout_block_{number}"))
    controls_by_shift = []
    for shift in range(1, len(direct)):
        shifted = np.roll(component, shift, axis=0)
        result = component_summary(direct, shifted, f"shift_{shift:d}")
        controls_by_shift.append({
            "shift_sweeps": shift, "non_synchronous_sigma_nm": result["synchronous_sigma_nm"],
            "non_synchronous_covariance_nm2": result["stage_probe_covariance_nm2"],
        })
    records = calibration_records + scan_records
    tables = {
        "record_manifest.csv": records, "scan_geometry.csv": geometry, "holdout_steps.csv": steps,
        "repeatability.csv": scoring, "non_synchronous_controls.csv": controls_by_shift,
    }
    checksums = {name: save_table(args.output, name, rows) for name, rows in tables.items()}
    counts = {
        "registered": len(scans), "development": TRAIN_LINES,
        "scored": len(direct), "fully_supported_steps": len(centers),
        "reused_calibrations": len(calibration),
    }
    gaps = [(b - a).total_seconds() for a, b in zip(start_times[:-1], start_times[1:], strict=True)]
    summary = {
        "source_doi": DATASET, "archive_sha256": fingerprint, "n": counts,
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(), "sha256_by_table": checksums,
        "r42_manifest_sha256": hashlib.sha256(args.r42_manifest.read_bytes()).hexdigest(),
        "nominal_step_height_nm": NOMINAL_STEP_NM, "reference_half_width_nm": STEP_REFERENCE_HALF_WIDTH_NM,
        "time_sampling": {
            "inter_record_start_gap_range_s": [min(gaps), max(gaps)], "native_sample_clock_available": False,
            "reported_nominal_along_track_spacing_nm": 1.0, "reported_nominal_scan_speed_um_s": 5.0,
        },
        "line_axis": [float(value) for value in axis],
        "mean_along_spacing_nm": float(np.diff(along, axis=1).mean() * 1000),
        "midline_cross_track_span_nm": float(np.ptp(cross.mean(axis=1)) * 1000),
        "max_abs_carrier_shift_nm": max(abs(r["carrier_shift_nm"]) for r in geometry),
        "period_um": float(period), "window_half_width_um": HALF_WINDOW * float(period),
        "calibration_bounds_adc_counts": [float(lo), float(hi)],
        "calibration_polynomial_nm": [float(value) for value in response], "synthetic_controls_passed": True,
        "repeatability": scoring, "non_synchronous_range_nm": [
            min(r["non_synchronous_sigma_nm"] for r in controls_by_shift),
            max(r["non_synchronous_sigma_nm"] for r in controls_by_shift),
        ],
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Registered {len(scans)} scans, scored {len(direct)} at {len(centers)} fixed steps.", flush=True)


if __name__ == "__main__":
    main()
