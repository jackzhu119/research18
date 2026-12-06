"""Compare pooled and depth-specific calibration on held-out XL-80 runs."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np


RAW_HASH = "18483ee6bafc17539692734719b6f4a5a350671acae76918e35cb6a93d969c98"
RAW_MD5 = "9a6becf4dbba6a24e7ff9142daa02479"
DEPTHS_NM = (240, 750, 2400, 7500, 24000, 75000)
NAME = re.compile(r"Renishaw_XL-80/([\d.]+)um/\1_(S[12])_1_Renishaw_XL-80\.rtx")
RATE = 50_000
SAMPLES = 2_047_916
PLANNED_STEPS = 8
SCENARIO_NM = 19


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def decode(payload):
    marker = b"Run Target Data:\r\n"
    footer = b"\r\nEOF::\r\n"
    header, found, binary = payload.partition(marker)
    if not (found and header.startswith(b"HEADER::\r\n") and binary.endswith(footer)):
        raise ValueError("Missing RTX header, target-data marker, or footer")
    rate = int(re.search(rb"Actual sample rate\s*:\s*(\d+)", header)[1])
    count = int(float(re.search(rb"Sample no\s*:\s*([\d.]+)", header)[1]))
    stamp = datetime.fromisoformat(re.search(rb"Date:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", header)[1].decode())
    env = float(re.search(rb"Env factor\s*:\s*([\d.]+)", header)[1])
    if rate != RATE or count != SAMPLES or len(binary) - len(footer) != count * 8:
        raise ValueError("RTX sampling metadata and target-data payload disagree")
    signal = np.frombuffer(binary, dtype="<f8", count=count)
    if not np.isfinite(signal).all() or not 0.31 < env < 0.32:
        raise ValueError("Invalid numeric data or unexpected effective wavelength")
    counts = signal[:120] / (env * 1e-3 / 32768)
    grid_error = float(np.max(np.abs(counts - np.rint(counts))))
    return stamp, signal * 1e6, env, grid_error


def extract_steps(signal):
    """Locate edges at 10 ms and read all three windows on the native grid."""
    chunk = RATE // 100
    blocks = len(signal) // chunk
    medians = np.median(signal[: blocks * chunk].reshape(blocks, chunk), axis=1)
    low, high = np.quantile(medians, [0.15, 0.85])
    above = medians > (low + high) / 2
    sign = 1 if above.mean() < 0.5 else -1
    plateau = above if sign == 1 else ~above
    edges = np.flatnonzero(np.diff(np.r_[False, plateau, False]))
    quarter = RATE // 4
    steps = []
    for start, end in edges.reshape(-1, 2):
        if end - start < 20:
            continue
        start_sample, end_sample = int(start * chunk), int(end * chunk)
        width = (end_sample - start_sample) / RATE
        middle = (start_sample + end_sample) // 2
        pre = (start_sample - 3 * quarter, start_sample - quarter)
        center = (middle - quarter, middle + quarter)
        post = (end_sample + quarter, end_sample + 3 * quarter)
        row = {
            "step": len(steps) + 1,
            "entry_sample": start_sample,
            "exit_sample": end_sample,
            "width_s": width,
            "pre_start_sample": pre[0],
            "center_start_sample": center[0],
            "post_start_sample": post[0],
        }
        if start == 0 or end == blocks or pre[0] < 0 or post[1] > blocks * chunk:
            row["disposition"] = "edge_or_window_outside_record"
        elif not 1.25 <= width <= 2.00:
            row["disposition"] = "outside_fixed_duration"
        elif plateau[pre[0] // chunk : pre[1] // chunk].any() or plateau[post[0] // chunk : post[1] // chunk].any():
            row["disposition"] = "baseline_window_crosses_plateau"
        else:
            left, level, right = (float(np.mean(signal[a:b])) for a, b in (pre, center, post))
            row.update(
                disposition="scored", pre_nm=left, center_nm=level, post_nm=right,
                step_height_nm=sign * (level - (left + right) / 2),
            )
        steps.append(row)
    for unused in range(len(steps), PLANNED_STEPS):
        steps.append({"step": unused + 1, "disposition": "planned_step_without_detected_interval"})
    return sign, high - low, steps


def verify_extraction():
    time = np.arange(10 * RATE) / RATE
    pulses = (time < 0.8) | ((3 <= time) & (time < 4.6)) | (time >= 9.3)
    known = 23.0
    output = {}
    for sign in (1, -1):
        mapped_sign, _, steps = extract_steps(17 + 0.81 * time + sign * known * pulses)
        scored = [row["step_height_nm"] for row in steps if row["disposition"] == "scored"]
        clipped = sum(row["disposition"] == "edge_or_window_outside_record" for row in steps)
        if sign != mapped_sign or len(scored) != 1 or clipped != 2 or abs(scored[0] - known) > 1e-10:
            raise ValueError("Known-height linear-drift and clipped-window control failed")
        output[str(sign)] = {"height_error_nm": scored[0] - known, "clipped_steps": clipped}
    return output


def verify_registration(raw, ledger):
    with ledger.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["raw_id"] == RAW_HASH]
    ids = sorted(info.filename for info in raw.infolist() if info.filename.lower().endswith((".rtx", ".sbf")))
    if sorted(row["record_id"] for row in rows) != ids or len(set(ids)) != 192:
        raise ValueError("Original record identifiers disagree with the 192-record ledger")
    laser = [entry for entry in ids if entry.lower().endswith(".rtx")]
    if len(laser) != 12 or any(NAME.fullmatch(entry) is None for entry in laser):
        raise ValueError("Expected 12 named XL-80 records")
    return laser, ids


def read_records(raw, names):
    records = []
    all_steps = []
    for name in names:
        nominal, series = NAME.fullmatch(name).groups()
        depth = round(float(nominal) * 1000)
        stamp, signal, env, grid_error = decode(raw.read(name))
        sign, range_nm, steps = extract_steps(signal)
        values = [row["step_height_nm"] for row in steps if row["disposition"] == "scored"]
        records.append({
            "record_id": name, "nominal_nm": depth, "series_label": series,
            "device_clock_start": stamp.isoformat(sep=" "), "actual_rate_hz": RATE,
            "samples": len(signal), "environment_factor_header": env,
            "early_samples_grid_residual_in_numeric_increments": grid_error,
            "plateau_direction": sign, "coarse_q85_minus_q15_nm": float(range_nm),
            "planned_steps": PLANNED_STEPS, "scored_steps": len(values),
            "disposition": "eligible" if len(values) >= 4 else "fewer_than_four_complete_steps",
            "mean_height_nm": float(np.mean(values)) if values else None,
            "within_record_sd_nm": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        })
        all_steps.extend({"record_id": name, **row} for row in steps)
    if Counter(record["nominal_nm"] for record in records) != dict.fromkeys(DEPTHS_NM, 2):
        raise ValueError("Expected two actual recordings at each of the six registered depths")
    if {record["device_clock_start"][:10] for record in records} != {"2022-08-10"}:
        raise ValueError("Unexpected recording dates")
    return records, all_steps


def compare(records):
    pairs = []
    for depth in DEPTHS_NM:
        early, late = sorted((row for row in records if row["nominal_nm"] == depth), key=lambda row: row["device_clock_start"])
        gap = datetime.fromisoformat(late["device_clock_start"]) - datetime.fromisoformat(early["device_clock_start"])
        if gap.total_seconds() <= 0:
            raise ValueError("Recording order at a depth is unresolvable")
        early["role"], late["role"] = "calibration", "holdout"
        pairs.append({
            "nominal_nm": depth, "early_id": early["record_id"], "late_id": late["record_id"],
            "gap_s": gap.total_seconds(), "early_mean_nm": early["mean_height_nm"],
            "late_mean_nm": late["mean_height_nm"], "early_sd_nm": early["within_record_sd_nm"],
            "late_sd_nm": late["within_record_sd_nm"],
            "disposition": "paired" if early["disposition"] == late["disposition"] == "eligible" else "incomplete_pair",
        })
    training = [row for row in records if row["role"] == "calibration" and row["disposition"] == "eligible"]
    paired = [row for row in pairs if row["disposition"] == "paired"]
    if len(paired) < 3:
        return pairs, {"state": "fewer_than_three_eligible_pairs"}
    depth = np.array([row["nominal_nm"] for row in training], dtype=float)
    reading = np.array([row["mean_height_nm"] for row in training])
    centered = depth - depth.mean()
    slope = float(np.dot(centered, reading - reading.mean()) / np.dot(centered, centered))
    intercept = float(reading.mean() - slope * depth.mean())
    train_errors = reading - (intercept + slope * depth)
    for row in paired:
        affine = intercept + slope * row["nominal_nm"]
        row.update(
            affine_prediction_nm=affine, per_depth_prediction_nm=row["early_mean_nm"],
            affine_error_nm=affine - row["late_mean_nm"],
            per_depth_error_nm=row["early_mean_nm"] - row["late_mean_nm"],
        )
    small = [row for row in paired if row["nominal_nm"] in DEPTHS_NM[:2]]
    return pairs, {
        "state": "scored", "intercept_nm": intercept, "slope": slope, "training_records": len(training),
        "training_r2": float(1 - np.sum(train_errors**2) / np.sum((reading - reading.mean())**2)),
        "all_eligible_depths": metrics(paired),
        "two_smallest_depths": metrics(small) if len(small) == 2 else {"state": "incomplete_small_depths"},
    }


def metrics(rows):
    affine = np.array([row["affine_error_nm"] for row in rows])
    per_depth = np.array([row["per_depth_error_nm"] for row in rows])
    delta = float(np.mean((affine - per_depth) * (affine + per_depth)))
    radius = float(2 * SCENARIO_NM * np.mean(np.abs(affine - per_depth)))
    result = {
        "depths": len(rows), "delta_mse_nm2": delta, "late_reference_scenario_nm": SCENARIO_NM,
        "delta_mse_scenario_nm2": [delta - radius, delta + radius],
    }
    for name, errors in (("affine", affine), ("per_depth", per_depth)):
        magnitude = np.abs(errors)
        result[name] = {
            "rmse_nm": float(np.sqrt(np.mean(errors**2))),
            "max_absolute_error_nm": float(np.max(magnitude)),
            "rmse_scenario_nm": [
                float(np.sqrt(np.mean(np.maximum(magnitude - SCENARIO_NM, 0)**2))),
                float(np.sqrt(np.mean((magnitude + SCENARIO_NM)**2))),
            ],
        }
    return result


def write_table(output, name, rows):
    path = output / name
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        table.writerows(rows)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "protocol", "ledger", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    archive_hash = digest(args.archive)
    archive_md5 = digest(args.archive, "md5")
    if archive_hash != RAW_HASH or archive_md5 != RAW_MD5:
        raise ValueError("Input archive does not match Zenodo 7297897")
    control = verify_extraction()
    with ZipFile(args.archive) as raw:
        names, all_ids = verify_registration(raw, args.ledger)
        records, steps = read_records(raw, names)
    pairs, comparison = compare(records)
    tables = {
        name: write_table(args.output, name, rows)
        for name, rows in (("records.csv", records), ("steps.csv", steps), ("holdout.csv", pairs))
    }
    result = {
        "round": "round-49", "protocol_sha256": digest(args.protocol), "script_sha256": digest(Path(__file__)),
        "source": {
            "doi": "10.5281/zenodo.7297897", "archive_sha256": archive_hash, "archive_md5": archive_md5,
            "full_registered_records": len(all_ids), "xl80_registered_records": len(records),
            "taylor_hobson_unscored_records": len(all_ids) - len(records),
            "original_record_ids_sha256": hashlib.sha256(("\n".join(all_ids) + "\n").encode()).hexdigest(),
            "device_sessions_scored": 1, "timestamp_zone": "not specified in RTX",
            "physical_step_heights_verified_by": "same independently sensed Renishaw XL-80 displacement",
            "per_file_absolute_uncertainty_available": False,
        },
        "control": control, "planned_step_slots": PLANNED_STEPS * len(records),
        "step_dispositions": dict(Counter(row["disposition"] for row in steps)),
        "record_dispositions": dict(Counter(row["disposition"] for row in records)),
        "table_sha256": tables, "comparison": comparison,
    }
    with (args.output / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"comparison": comparison, "step_dispositions": result["step_dispositions"]}, allow_nan=False))


if __name__ == "__main__":
    main()
