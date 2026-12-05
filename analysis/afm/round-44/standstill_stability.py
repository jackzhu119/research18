"""Test a frozen synchronous probe correction on independent standstill records."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from interferometer_phase_transfer import ARCHIVE_SHA256, DATASET, load_measurements, save_table


R43_SHA256 = "f5992b0f4a5d77a4003fc6066a87c55a40e32546ed8f1c52177463c703475619"
SAMPLES_PER_WINDOW = 750
WINDOWS_PER_INTERVAL = 250
NOMINAL_SAMPLING_HZ = 6250
N_FILES = 3
NATIVE_SAMPLES = 562501


def window_means(samples, size):
    count, remainder = divmod(len(samples), size)
    if count < 2:
        raise ValueError("Two complete windows are needed for the adjacent difference")
    return samples[:count * size].reshape(count, size).mean(axis=1), remainder


def component_metrics(first, second):
    direct = float(np.mean(first ** 2) / 2)
    probe = float(np.mean(second ** 2) / 2)
    cross = float(np.mean(first * second))
    combined = float(np.mean((first + second) ** 2) / 2)
    if not np.isclose(combined, direct + probe + cross, rtol=1e-9, atol=1e-13):
        raise ValueError("The paired adjacent-difference variance does not reconcile")
    return {
        "n_adjacent_differences": len(first), "direct_sigma_nm": float(np.sqrt(direct)),
        "probe_sigma_nm": float(np.sqrt(probe)), "synchronous_sigma_nm": float(np.sqrt(combined)),
        "direct_variance_nm2": direct, "probe_variance_nm2": probe,
        "synchronous_variance_nm2": combined, "paired_cross_nm2": cross,
        "synchronous_minus_direct_nm": float(np.sqrt(combined) - np.sqrt(direct)),
    }


def shifted_metrics(stage_delta, probe_delta):
    for offset in range(1, len(stage_delta)):
        report = component_metrics(stage_delta, np.roll(probe_delta, offset))
        yield {
            "offset_windows": offset,
            "non_synchronous_sigma_nm": report["synchronous_sigma_nm"],
            "non_synchronous_cross_nm2": report["paired_cross_nm2"],
        }


def verify_controls():
    stage = np.repeat([2., 2., 5., 4., 6.], 750)
    stage = np.append(stage, 99.)
    a, tail = window_means(stage, 750)
    b, _ = window_means(-stage + 97., 750)
    dz, dd = np.diff(a), np.diff(b)
    sync = component_metrics(dz, dd)
    mispaired = list(shifted_metrics(dz, dd))
    if (
        tail != 1 or sync["synchronous_sigma_nm"] != 0.0
        or not np.isclose(sync["paired_cross_nm2"], -2 * sync["direct_variance_nm2"])
        or min(row["non_synchronous_sigma_nm"] for row in mispaired) <= 0
    ):
        raise ValueError("Known cancellation or non-synchronous control failed")


def inspect_record(samples, record, lower, upper, coefficients):
    member = record["member"]
    first = -(samples[:, 2] - samples[0, 2]) * 1e9
    signal = samples[:, 3]
    if np.any((signal < lower) | (signal > upper)):
        raise ValueError(f"Probe amplitude exceeds the registered calibration range in {member}")
    x = (2 * signal - lower - upper) / (upper - lower)
    second = np.polynomial.polynomial.polyval(x, coefficients)
    stage, tail = window_means(first, SAMPLES_PER_WINDOW)
    probe, _ = window_means(second, SAMPLES_PER_WINDOW)
    dz, dd = np.diff(stage), np.diff(probe)
    info = Path(member).stem.removeprefix("Stay_in_setpoint ")
    start = datetime.strptime(info, "%Y-%m-%d_%H.%M.%S")
    meta = {
        **record, "start_time_in_archive": start.isoformat(), "complete_windows": len(stage),
        "discarded_tail_samples": tail, "x_span_nm": float(np.ptp(samples[:, 0]) * 1e9),
        "y_span_nm": float(np.ptp(samples[:, 1]) * 1e9), "min_probe_adc": int(signal.min()),
        "max_probe_adc": int(signal.max()),
    }
    controls = list(shifted_metrics(dz, dd))
    control_sigmas = [q["non_synchronous_sigma_nm"] for q in controls]
    primary = {
        "member": member, "n_windows": len(stage), **component_metrics(dz, dd),
        "min_non_synchronous_sigma_nm": min(control_sigmas),
        "median_non_synchronous_sigma_nm": float(np.median(control_sigmas)),
        "max_non_synchronous_sigma_nm": max(control_sigmas),
    }
    intervals = []
    for i, begin in enumerate(range(0, len(stage), WINDOWS_PER_INTERVAL), 1):
        end = begin + WINDOWS_PER_INTERVAL
        intervals.append({
            "member": member, "interval": i, "n_windows": len(stage[begin:end]),
            **component_metrics(np.diff(stage[begin:end]), np.diff(probe[begin:end])),
        })
    means = [
        {"member": member, "window": i, "direct_mean_nm": float(z), "probe_mean_nm": float(d)}
        for i, (z, d) in enumerate(zip(stage, probe, strict=True), 1)
    ]
    return meta, primary, intervals, means, [{"member": member, **row} for row in controls]


def main():
    p = argparse.ArgumentParser()
    for name in ("archive", "r43_results", "protocol", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    verify_controls()
    r43 = args.r43_results.read_bytes()
    if hashlib.sha256(r43).hexdigest() != R43_SHA256:
        raise ValueError("R43's archived calibration receipt does not match")
    calibration = json.loads(r43)
    with args.archive.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint != ARCHIVE_SHA256 or calibration["archive_sha256"] != fingerprint:
        raise ValueError("The Zenodo archive differs from the pinned release")
    nominal_time = 2 * calibration["window_half_width_um"] / calibration["time_sampling"]["reported_nominal_scan_speed_um_s"]
    if not np.isclose(nominal_time * NOMINAL_SAMPLING_HZ, SAMPLES_PER_WINDOW):
        raise ValueError("The fixed standstill window no longer corresponds to R43's physical scale")

    with ZipFile(args.archive) as f:
        signals, records = load_measurements(
            f, "20_Standstill-Measurements", N_FILES, NATIVE_SAMPLES, "standstill_primary",
        )
    lower, upper = calibration["calibration_bounds_adc_counts"]
    coefficients = calibration["calibration_polynomial_nm"]
    metadata, primary, intervals, windows, shifts = [], [], [], [], []
    for native, record in zip(signals, records, strict=True):
        info, result, parts, averages, shams = inspect_record(native, record, lower, upper, coefficients)
        metadata.append(info)
        primary.append(result)
        intervals.extend(parts)
        windows.extend(averages)
        shifts.extend(shams)
    tables = {
        "record_manifest.csv": metadata, "stability.csv": primary, "temporal_intervals.csv": intervals,
        "window_means.csv": windows, "non_synchronous_controls.csv": shifts,
    }
    checksums = {filename: save_table(args.output, filename, rows) for filename, rows in tables.items()}
    summary = {
        "source_doi": DATASET, "archive_sha256": fingerprint, "r43_results_sha256": R43_SHA256,
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(), "sha256_by_table": checksums,
        "n_registered_records": N_FILES, "n_scored_records": len(primary), "n_instruments": 1,
        "native_samples_per_record": NATIVE_SAMPLES, "samples_per_window": SAMPLES_PER_WINDOW,
        "windows_per_temporal_interval": WINDOWS_PER_INTERVAL,
        "nominal_sampling_hz": NOMINAL_SAMPLING_HZ, "nominal_window_seconds": nominal_time,
        "native_sample_clock_available": False, "calibration_bounds_adc_counts": [lower, upper],
        "calibration_polynomial_nm": coefficients, "synthetic_controls_passed": True,
        "records": primary,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Scored {len(primary)} standstill records at {SAMPLES_PER_WINDOW} samples per window.", flush=True)


if __name__ == "__main__":
    main()
