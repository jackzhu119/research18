"""Evaluate paired adjacent height changes after NMM-1 re-engagement."""

import argparse
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from interferometer_phase_transfer import ARCHIVE_SHA256, DATASET, save_table


R43_SHA256 = "f5992b0f4a5d77a4003fc6066a87c55a40e32546ed8f1c52177463c703475619"
N_VISITS = 107
CYCLE_S = 600
N_BLOCKS = 3


def read_visits(archive, calibration):
    names = sorted(
        name for name in archive.namelist()
        if Path(name).parent.name == "30_Long-Term-Precision" and Path(name).suffix == ".txt"
    )
    if not len(names) == len(set(names)) == N_VISITS:
        raise ValueError(f"Expected {N_VISITS} unrepeated visit records, got {len(names)}")
    lower, upper = calibration["calibration_bounds_adc_counts"]
    response = calibration["calibration_polynomial_nm"]
    times, records = [], []
    origin = None
    for i, name in enumerate(names, 1):
        payload = archive.read(name)
        values = np.loadtxt(io.BytesIO(payload))
        if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
            raise ValueError(f"Unexpected raw column count or missing samples in {name}")
        amp = values[:, 3]
        if np.any((amp < lower) | (amp > upper)):
            raise ValueError(f"R43 probe support does not cover {name}")
        if origin is None:
            origin = values[0, 2]
        time = datetime.strptime(
            Path(name).stem.removeprefix("Stay_in_setpoint "), "%Y-%m-%d_%H.%M.%S",
        )
        times.append(time)
        x = (2 * amp - lower - upper) / (upper - lower)
        stage = float(-(values[:, 2] - origin).mean() * 1e9)
        probe = float(np.polynomial.polynomial.polyval(x, response).mean())
        records.append({
            "source": DATASET, "ordinal": i, "member": name, "session": "NMM-1 / 2021-06-26",
            "sha256": hashlib.sha256(payload).hexdigest(), "start_time_in_archive": time.isoformat(),
            "native_points": len(values), "mean_x_nm": float(values[:, 0].mean() * 1e9),
            "mean_y_nm": float(values[:, 1].mean() * 1e9),
            "x_span_nm": float(np.ptp(values[:, 0]) * 1e9), "y_span_nm": float(np.ptp(values[:, 1]) * 1e9),
            "min_probe_adc": int(amp.min()), "max_probe_adc": int(amp.max()),
            "direct_mean_nm": stage, "probe_mean_nm": probe, "combined_mean_nm": stage + probe,
        })
    return times, records


def increment_metrics(direct, probe):
    z_sq = float(np.mean(direct ** 2))
    d_sq = float(np.mean(probe ** 2))
    cross = float(2 * np.mean(direct * probe))
    joint_sq = float(np.mean((direct + probe) ** 2))
    z_rms, d_rms, joint_rms = (float(np.sqrt(v)) for v in (z_sq, d_sq, joint_sq))
    delta = joint_rms - z_rms
    if not np.isclose(joint_sq, z_sq + d_sq + cross, rtol=1e-10, atol=1e-12):
        raise ValueError("Measured variance difference does not reconcile with its components")
    if abs(delta) > d_rms + 1e-12:
        raise ValueError("The measured RMS shift violates the triangle bound")
    return {
        "n_adjacent_pairs": len(direct), "direct_rms_nm": z_rms, "probe_rms_nm": d_rms,
        "combined_rms_nm": joint_rms, "combined_minus_direct_nm": delta,
        "probe_mean_square_nm2": d_sq, "twice_cross_product_nm2": cross,
    }


def offset_controls(direct, probe):
    return [
        {"offset_pairs": i, **increment_metrics(direct, np.roll(probe, i))}
        for i in range(1, len(direct))
    ]


def known_control():
    direct = np.diff([1., 6., 3., 1., 2.])
    probe = -direct
    paired = increment_metrics(direct, probe)
    shifts = offset_controls(direct, probe)
    if paired["combined_rms_nm"] != 0.0 or min(row["combined_rms_nm"] for row in shifts) <= 0.0:
        raise ValueError("Failed to recover known cancellation")


def pair_visits(times, records):
    intervals = np.array([(after - before).total_seconds()
                          for before, after in zip(times[:-1], times[1:], strict=True)])
    eligible = (intervals >= CYCLE_S / 2) & (intervals < 1.5 * CYCLE_S)
    if not eligible.all():
        raise ValueError("Unexpected break in the pinned visit schedule. Check reported gaps before scoring.")
    direct = np.diff([r["direct_mean_nm"] for r in records])
    probe = np.diff([r["probe_mean_nm"] for r in records])
    pair_rows = []
    for pair, (earlier, later, gap, dz, dd) in enumerate(zip(
        records[:-1], records[1:], intervals, direct, probe, strict=True,
    ), 1):
        pair_rows.append({
            "pair": pair, "earlier_member": earlier["member"], "later_member": later["member"],
            "elapsed_seconds": int(gap), "direct_change_nm": float(dz),
            "probe_change_nm": float(dd), "combined_change_nm": float(dz + dd),
        })
    return intervals, direct, probe, pair_rows


def main():
    parser = argparse.ArgumentParser()
    for name in ("archive", "r43_results", "protocol", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    known_control()
    r43 = args.r43_results.read_bytes()
    if hashlib.sha256(r43).hexdigest() != R43_SHA256:
        raise ValueError("R43's frozen calibration fingerprint does not agree")
    calibration = json.loads(r43)
    with args.archive.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint != ARCHIVE_SHA256 or calibration["archive_sha256"] != fingerprint:
        raise ValueError("Zenodo archive differs from the pinned release")
    with ZipFile(args.archive) as archive:
        times, visits = read_visits(archive, calibration)
    intervals, direct, probe, pairs = pair_visits(times, visits)
    blocks = [{"chronological_block": i, **increment_metrics(direct[index], probe[index])}
              for i, index in enumerate(np.array_split(np.arange(len(direct)), N_BLOCKS), 1)]
    controls = offset_controls(direct, probe)
    tables = {
        "visit_means.csv": visits, "adjacent_pairs.csv": pairs,
        "chronological_blocks.csv": blocks, "non_synchronous_controls.csv": controls,
    }
    checksums = {name: save_table(args.output, name, rows) for name, rows in tables.items()}
    main_score = increment_metrics(direct, probe)
    shifted_rms = [v["combined_rms_nm"] for v in controls]
    summary = {
        "source_doi": DATASET, "archive_sha256": fingerprint, "r43_results_sha256": R43_SHA256,
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "sha256_by_table": checksums, "n_registered_visits": N_VISITS,
        "n_analyzed_visits": len(visits), "n_adjacent_pairs": len(pairs),
        "n_interrupted_internal_intervals": 0, "n_instruments": 1,
        "first_time_in_archive": times[0].isoformat(), "last_time_in_archive": times[-1].isoformat(),
        "adjacent_start_gap_seconds": [int(intervals.min()), int(intervals.max())],
        "native_points_range": [min(r["native_points"] for r in visits),
                                max(r["native_points"] for r in visits)],
        "native_sample_clock_available": False, "calibration_from_the_following_day": True,
        "calibration_bounds_adc_counts": calibration["calibration_bounds_adc_counts"],
        "peak_to_peak_record_centroids_nm": {
            axis: float(np.ptp([r[f"mean_{axis}_nm"] for r in visits])) for axis in ("x", "y")
        },
        "main": main_score, "chronological_blocks": blocks,
        "non_synchronous_range_nm": [min(shifted_rms), max(shifted_rms)],
        "non_synchronous_lower_than_paired": sum(v < main_score["combined_rms_nm"] for v in shifted_rms),
        "synthetic_controls_passed": True,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Scored {len(visits)} visits and {len(pairs)} eligible adjacent intervals.", flush=True)


if __name__ == "__main__":
    main()
