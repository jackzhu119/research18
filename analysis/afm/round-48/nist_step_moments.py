"""Reproduce a fixed NIST step height from per-interval weighted moments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter_ns
import zlib

import h5py
import numpy as np

from interferometer_phase_transfer import save_table
from nist_step_return import (
    BETA, CATALOG_SHA, FIRST_FRAME, LAST_FRAME, MIN_COVERAGE, TOTAL_FRAMES,
    integrated_at, plateau_coverage, profile, rms, set_up_roi, sha256, surface,
)


R47_SHA = "fbcdb7558a701ef593aee12139ee2512f851f47b6be8abaf21751ddba9c1ee58"
NUMERIC_TOLERANCE_NM = 1e-6
REPETITIONS = 5
METHODS = ("pixel", "intercept", "moments")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def locked_inputs(root, previous):
    result_path = previous / "results.json"
    receipt = json.loads((previous / "status.json").read_bytes())
    if (receipt["state"] != "completed" or receipt["return_code"] != 0
            or receipt["result_sha256"] != R47_SHA or sha256(result_path) != R47_SHA):
        raise ValueError("R47 receipt or result differs from the frozen input")
    result = json.loads(result_path.read_bytes())
    if sha256(root / "records.json") != CATALOG_SHA or result["catalog_sha256"] != CATALOG_SHA:
        raise ValueError("The NIST release catalog differs from R47")
    for name, fingerprint in result["sha256_by_table"].items():
        if sha256(previous / name) != fingerprint:
            raise ValueError(f"R47 frozen table differs: {name}")
    catalog = json.loads((root / "records.json").read_bytes())["ResultData"][0]
    source = {r["filepath"]: r for r in catalog["components"] if r.get("filepath", "").endswith(".datx")}
    records = read_csv(previous / "acquisitions.csv")
    if len(records) != 368 or {row["file"] for row in records} != set(source):
        raise ValueError("The published denominator is incomplete or contains repeated acquisitions")
    raw_bytes = 0
    for row in records:
        name = row["file"]
        meta = source[name]
        original = root / name
        size = original.stat().st_size
        if size != meta["size"] or not sha256(original) == row["raw_sha256"] == meta["checksum"]["hash"]:
            raise ValueError(f"Raw NIST input differs: {name}")
        if row["status"] == "scored":
            raw_bytes += size
    pairs = read_csv(previous / "pairs.csv")
    if len(pairs) != 19 or any(p["status"] != "scored" for p in pairs):
        raise ValueError("The R47 fixed-pair set is incomplete")
    curve = read_csv(previous / "calibration_curve.csv")
    grid = np.array([float(r["long_frame_from_top"]) for r in curve])
    frequency = np.array([float(r["frequency_cycles_per_frame"]) for r in curve])
    return result, records, pairs, grid, frequency, raw_bytes


def piecewise_coefficients(grid, frequency):
    if len(grid) < 2 or not (np.diff(grid) > 0).all() or frequency.shape != grid.shape:
        raise ValueError("Invalid frozen knot grid or frequency array")
    calibration = profile(grid, frequency)
    _, _, accumulated, slopes = calibration
    anchor = integrated_at(calibration, LAST_FRAME)
    return np.column_stack((anchor - accumulated[:-1], -BETA * frequency[:-1], -slopes / 2))


def locate(grid, q):
    if np.any(~np.isfinite(q) | (q < FIRST_FRAME) | (q > LAST_FRAME)):
        raise ValueError("Positions leave the prior frozen support")
    indices = np.searchsorted(grid, q, side="right") - 1
    if np.any((indices < 0) | (indices >= len(grid) - 1)):
        raise ValueError("The calibration grid does not cover the frozen support")
    return indices, q - grid[indices]


def evaluate_pixels(grid, coefficients, q):
    indices, distance = locate(grid, q)
    return (coefficients[indices, 0]
            + distance * (coefficients[indices, 1] + distance * coefficients[indices, 2]))


def build_moments(grid, q, weights):
    indices, distance = locate(grid, q)
    weighted_distance = weights * distance
    moments = np.column_stack([
        np.bincount(indices, weights=values, minlength=len(grid) - 1)
        for values in (weights, weighted_distance, weighted_distance * distance)
    ])
    active = np.flatnonzero(np.any(moments != 0, axis=1))
    return active.astype(np.uint16), moments[active]


def moment_height(coefficients, indices, moments):
    return float(np.einsum("ij,ij->", coefficients[indices], moments))


def q_coordinate(z, increment):
    return TOTAL_FRAMES - 1 - z / increment


def known_controls():
    grid = np.array([0, 500, 1000, 1500, 2099], dtype=float)
    q = np.array([8, 499, 500, 504, 1000, 1410, 2091], dtype=float)
    weights = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2, -0.5])
    indices, moments = build_moments(grid, q, weights)
    for freq in (np.array([.27, .26, .25, .24, .27]), np.full(len(grid), .26)):
        coeff = piecewise_coefficients(grid, freq)
        assert np.isclose(moment_height(coeff, indices, moments), weights @ evaluate_pixels(grid, coeff, q),
                          rtol=0, atol=NUMERIC_TOLERANCE_NM)
    for outside in (7.999, 2091.001, np.nan):
        try:
            build_moments(grid, np.array([outside]), np.array([1.]))
        except ValueError:
            pass
        else:
            raise ValueError("An unsupported position was accepted")
    x = np.arange(4.)
    a, b = np.array([0., 3., 0., 1.]) / 4, np.array([1., 0., 3., 0.]) / 4
    assert all(a @ (x**order) == b @ (x**order) for order in (0, 1, 2))
    effect = float((a - b) @ np.maximum(x - 1.5, 0)**2)
    assert effect == 0.375
    return effect


def pair_data(root, shots, pair, roi):
    cols, x, y, high = roi
    values, valid = [], []
    for row in shots:
        inc = float(row["increment_nm"])
        with h5py.File(root / row["file"], "r") as data:
            img = surface(data)
            z = img[200:800, :][::-1, cols]
            keep = np.isfinite(z) & (z < img.attrs["No Data"][0])
        q = q_coordinate(z, inc)
        keep &= (q >= FIRST_FRAME) & (q <= LAST_FRAME)
        old_coverage = list(map(float, (row["coverage_low"], row["coverage_high"])))
        coverage = plateau_coverage(high, keep)
        if min(coverage) < MIN_COVERAGE or not np.allclose(coverage, old_coverage, rtol=0, atol=1e-12):
            raise ValueError(f"R47 per-frame ROI support differs: {row['file']}")
        values.append(z)
        valid.append(keep)
    common = np.logical_and.reduce(valid)
    expected = list(map(float, (pair["common_low_fraction"], pair["common_high_fraction"])))
    coverage = plateau_coverage(high, common)
    if min(coverage) < MIN_COVERAGE or not np.allclose(coverage, expected, rtol=0, atol=1e-12):
        raise ValueError("R47 common mask coverage differs")
    design = np.column_stack((np.ones(common.sum()), x[common], y[common], high[common]))
    targets = np.eye(4)[:, [0, 3]]
    weights = design @ np.linalg.solve(design.T @ design, targets)
    if not np.allclose(weights.T @ design, targets.T, rtol=0, atol=1e-10):
        raise ValueError("The fixed shared-plane contrasts are not reproduced")
    return [z[common] for z in values], common, weights[:, 0].copy(), weights[:, 1].copy()


def measure_image(raw, increment, grid, coefficients, origin_weight, w, index):
    def pixel():
        return float(w @ evaluate_pixels(grid, coefficients, q_coordinate(raw, increment)))

    def intercept():
        low = origin_weight @ raw
        high = low + w @ raw
        calibrated = evaluate_pixels(grid, coefficients, q_coordinate(np.array([low, high]), increment))
        return float(calibrated[1] - calibrated[0])

    def moments():
        indices, packed = build_moments(grid, q_coordinate(raw, increment), w)
        return moment_height(coefficients, indices, packed), indices, packed

    methods = (pixel, intercept, moments)
    times = np.zeros((REPETITIONS, len(METHODS)))
    primary = [None] * len(METHODS)
    for rep in range(REPETITIONS):
        for j in range(len(methods)):
            m = (index + rep + j) % len(methods)
            before = perf_counter_ns()
            value = methods[m]()
            times[rep, m] = (perf_counter_ns() - before) / 1e9
            if rep == 0:
                primary[m] = value
    return primary, times


def assemble_records(root, records, pairs, grid, coeff):
    scores, moment_index, moments, masks, pair_masks = [], [], [], [], []
    full_bytes = compressed_roi_bytes = 0
    compression_seconds = common_seconds = 0.
    time_by_rep = np.zeros((REPETITIONS, len(METHODS)))
    for pair_index, pair in enumerate(pairs):
        con = perf_counter_ns()
        tag, pid = int(pair["standard_um"]), pair["pair"]
        shots = [r for r in records if r["standard_um"] == str(tag) and r["status"] == "scored" and r["geometry_pair"] == pid]
        if len(shots) != 16 or set(r["level"] for r in shots) != {pair["down_level"], pair["up_level"]}:
            raise ValueError("The R47 same-support comparison needs all fixed originals for a pair")
        raw_arrays, mask, intercept_w, w = pair_data(root, shots, pair, set_up_roi(tag))
        packed_mask = np.packbits(mask.ravel(), bitorder="little")
        masks.append(packed_mask)
        pair_masks.append({"standard_um": tag, "pair": int(pid), "packed_index": pair_index,
                           "mask_rows": mask.shape[0], "mask_columns": mask.shape[1], "valid_pixels": int(mask.sum()),
                           "packed_mask_sha256": array_sha(packed_mask), "step_weight_sha256": array_sha(w.astype("<f8"))})
        common_seconds += (perf_counter_ns() - con) / 1e9
        for row, raw in zip(shots, raw_arrays, strict=True):
            inc = float(row["increment_nm"])
            primary, times = measure_image(raw, inc, grid, coeff, intercept_w, w, len(scores))
            pixel, intercept, (moment, idx, stat) = primary
            time_by_rep += times
            old = float(row["nonlinear_height_nm"])
            scores.append({"artifact_um": tag, "pair": int(pid), "pair_index": pair_index,
                           "direction": "up" if row["level"] == pair["up_level"] else "down",
                           "level": int(row["level"]), "repeat": int(row["repeat"]), "file": row["file"],
                           "raw_sha256": row["raw_sha256"], "increment_nm": inc, "valid_pixels": len(raw),
                           "active_intervals": len(idx), "r47_nonlinear_nm": old, "r47_linear_nm": float(row["linear_height_nm"]),
                           "pixel_nm": pixel, "moments_nm": moment, "intercept_nm": intercept,
                           "moments_minus_pixel_nm": moment - pixel, "intercept_minus_pixel_nm": intercept - pixel,
                           "pixel_minus_r47_nm": pixel - old})
            moment_index.append(idx)
            moments.append(stat)
            before = perf_counter_ns()
            payload = raw.astype("<f8", copy=False).tobytes()
            full_bytes += len(payload)
            compressed_roi_bytes += len(zlib.compress(payload, level=6))
            compression_seconds += (perf_counter_ns() - before) / 1e9
    if len(scores) != sum(r["status"] == "scored" for r in records) or len(scores) != 304:
        raise ValueError("The R48 scored comparison does not match R47")
    return (scores, moment_index, moments, masks, pair_masks, time_by_rep, common_seconds,
            full_bytes, compressed_roi_bytes, compression_seconds)


def row_fields(scores, masks, pair_masks, grid, frequency, calibration_sha):
    return {
        "files": np.array([r["file"] for r in scores], dtype="S"),
        "original_sha256": np.array([r["raw_sha256"] for r in scores], dtype="S64"),
        "pair_index": np.array([r["pair_index"] for r in scores], dtype=np.uint8),
        "is_up": np.array([r["direction"] == "up" for r in scores], dtype=bool),
        "increment_nm": np.array([r["increment_nm"] for r in scores]),
        "frozen_grid": grid, "frequency_cycles_per_frame": frequency,
        "support": np.array([FIRST_FRAME, LAST_FRAME], dtype=np.uint16),
        "r47_result_sha256": np.array(R47_SHA, dtype="S64"),
        "r47_calibration_sha256": np.array(calibration_sha, dtype="S64"),
        "mask_offsets": np.r_[0, np.cumsum([mask.size for mask in masks])],
        "packed_masks": np.concatenate(masks),
        "mask_artifact_um": np.array([r["standard_um"] for r in pair_masks], dtype=np.uint8),
        "mask_pair": np.array([r["pair"] for r in pair_masks], dtype=np.uint8),
        "mask_shape": np.array([(r["mask_rows"], r["mask_columns"]) for r in pair_masks], dtype=np.uint16),
        "mask_sha256": np.array([r["packed_mask_sha256"] for r in pair_masks], dtype="S64"),
        "step_weight_sha256": np.array([r["step_weight_sha256"] for r in pair_masks], dtype="S64"),
    }


def replay(path, *, grid=None, frequency=None):
    """Evaluate a saved moment record on its original coordinate and knot grid."""
    with np.load(path, allow_pickle=False) as data:
        saved_grid = data["frozen_grid"]
        if grid is not None and not np.array_equal(grid, saved_grid):
            raise ValueError("A changed knot grid requires moments on the original partition or source images")
        rates = data["frequency_cycles_per_frame"] if frequency is None else frequency
        if not np.array_equal(data["support"], [FIRST_FRAME, LAST_FRAME]):
            raise ValueError("Unknown profile support")
        coeff = piecewise_coefficients(saved_grid, rates)
        offsets, index, moments = data["moment_offsets"], data["interval_ids"], data["weighted_moments"]
        if (offsets[0] != 0 or offsets[-1] != len(index) or not np.all(np.diff(offsets) > 0)
                or moments.shape != (len(index), 3) or index.max() >= len(coeff)):
            raise ValueError("Invalid interval record dimensions")
        height = np.add.reduceat(np.einsum("ij,ij->i", coeff[index], moments), offsets[:-1])
        if len(height) != len(data["files"]) or not np.isfinite(height).all():
            raise ValueError("Moment records do not cover the registered results")
        return height


def benchmark_replay(output, shared, index, moments, scores, r47):
    moment_path, scalar_path = (output / path for path in ("moments.npz", "scalar_results.npz"))
    now = perf_counter_ns()
    np.savez_compressed(moment_path, **shared, moment_offsets=np.r_[0, np.cumsum([len(m) for m in index])],
                        interval_ids=np.concatenate(index), weighted_moments=np.concatenate(moments))
    write_moments = (perf_counter_ns() - now) / 1e9
    pixel = np.array([r["pixel_nm"] for r in scores])
    now = perf_counter_ns()
    np.savez_compressed(scalar_path, **shared, step_height_nm=pixel)
    write_scalar = (perf_counter_ns() - now) / 1e9
    read_replay, read_scalar = [], []
    for _ in range(REPETITIONS):
        now = perf_counter_ns()
        result = replay(moment_path)
        read_replay.append((perf_counter_ns() - now) / 1e9)
        now = perf_counter_ns()
        with np.load(scalar_path, allow_pickle=False) as data:
            cached = data["step_height_nm"]
            sources = data["files"]
        read_scalar.append((perf_counter_ns() - now) / 1e9)
        if not np.array_equal(cached, pixel) or not np.array_equal(sources, shared["files"]):
            raise ValueError("Saved scalar baseline fails its round-trip")
    changed = np.full(len(shared["frozen_grid"]), r47["linear_increment_nm"] / BETA)
    linear = replay(moment_path, frequency=changed)
    altered_grid = shared["frozen_grid"].copy()
    altered_grid[2] += 0.125
    try:
        replay(moment_path, grid=altered_grid)
    except ValueError:
        pass
    else:
        raise ValueError("Saved records accepted a changed knot grid")
    for r, replay_value, linear_value in zip(scores, result, linear, strict=True):
        r["replay_minus_pixel_nm"] = float(replay_value - r["pixel_nm"])
        r["same_grid_linear_replay_minus_r47_nm"] = float(linear_value - r["r47_linear_nm"])
    return (read_replay, read_scalar, write_moments, write_scalar, {p.name: p.stat().st_size for p in (moment_path, scalar_path)})


def statistics(scores, pairs, r47):
    pair_rows, standards = [], []
    for original in pairs:
        tag, pid = int(original["standard_um"]), int(original["pair"])
        selected = [row for row in scores if row["artifact_um"] == tag and row["pair"] == pid]
        row = {"standard_um": tag, "pair": pid, "down_level": int(original["down_level"]),
               "up_level": int(original["up_level"]), "r47_return_nm": float(original["nonlinear_difference_nm"])}
        for method in METHODS:
            down, up = (np.mean([r[method + "_nm"] for r in selected if r["direction"] == dr]) for dr in ("down", "up"))
            row[method + "_return_nm"] = float(up - down)
            row[method + "_pair_mean_nm"] = float((up + down) / 2)
        for method in ("moments", "intercept"):
            row[method + "_return_minus_pixel_nm"] = row[method + "_return_nm"] - row["pixel_return_nm"]
        pair_rows.append(row)
    for earlier in r47["standards"]:
        tag = earlier["standard_um"]
        images = [r for r in scores if r["artifact_um"] == tag]
        paired = [r for r in pair_rows if r["standard_um"] == tag]
        s = {"standard_um": tag, "registration_denominator": earlier["published_acquisitions"],
             "scored_comparisons": len(images), "paired_comparisons": len(paired), "limits": {}}
        for name in ("pixel_minus_r47_nm", "moments_minus_pixel_nm", "intercept_minus_pixel_nm",
                     "replay_minus_pixel_nm", "same_grid_linear_replay_minus_r47_nm"):
            a = np.array([r[name] for r in images])
            s["limits"][name] = {"max_absolute": float(abs(a).max()), "rms": rms(a)}
        for method in METHODS:
            s[method] = {"return_rms_nm": rms([r[method + "_return_nm"] for r in paired]),
                         "cross_position_sd_nm": float(np.std([r[method + "_pair_mean_nm"] for r in paired], ddof=1))}
            if method != "pixel":
                diffs = np.array([r[method + "_return_minus_pixel_nm"] for r in paired])
                s[method]["return_max_absolute_difference_nm"] = float(abs(diffs).max())
                s[method]["return_rms_difference_nm"] = rms(diffs)
        standards.append(s)
    return standards, pair_rows


def timing_summary(values):
    return {"first_s": float(values[0]), "median_s": float(np.median(values)),
            "min_s": float(np.min(values)), "max_s": float(np.max(values))}


def main():
    parser = argparse.ArgumentParser()
    for arg in ("inputs", "r47", "protocol", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    counterexample = known_controls()
    start = perf_counter_ns()
    previous, raw_records, pairs, grid, frequency, raw_bytes = locked_inputs(args.inputs, args.r47)
    verification_s = (perf_counter_ns() - start) / 1e9
    coeff = piecewise_coefficients(grid, frequency)
    (scores, index, moments, masks, pair_masks, timings, common_s, roi_bytes,
     roi_zip_bytes, roi_zip_s) = assemble_records(args.inputs, raw_records, pairs, grid, coeff)
    start = perf_counter_ns()
    shared = row_fields(scores, masks, pair_masks, grid, frequency, previous["sha256_by_table"]["calibration_curve.csv"])
    metadata_s = (perf_counter_ns() - start) / 1e9
    replay_s, scalar_s, write_m, write_s, bytes_on_disk = benchmark_replay(args.output, shared, index, moments, scores, previous)
    stats, pair_rows = statistics(scores, pairs, previous)
    threshold = min(s["nonlinear"]["repeat_budget_rms_nm"] for s in previous["standards"]) / 10
    exact = all(all(s["limits"][k]["max_absolute"] <= NUMERIC_TOLERANCE_NM for k in (
        "pixel_minus_r47_nm", "moments_minus_pixel_nm", "replay_minus_pixel_nm", "same_grid_linear_replay_minus_r47_nm"
    )) for s in stats)
    timing_records = [{"pass": i + 1, **{m + "_s": timings[i, j] for j, m in enumerate(METHODS)},
                       "moment_reload_s": replay_s[i], "scalar_reload_s": scalar_s[i]} for i in range(REPETITIONS)]
    byte_sizes = {"matched_original_datx": raw_bytes, "matching_float64_roi_payload": roi_bytes,
                  "roi_payload_per_image_deflate": roi_zip_bytes, "packed_mask_payload_uncompressed": sum(a.size for a in masks),
                  "moment_float64_payload": sum(a.nbytes for a in moments),
                  "scalar_float64_payload": len(scores) * np.dtype(np.float64).itemsize, **bytes_on_disk}
    cost = {m: timing_summary(timings[:, j]) for j, m in enumerate(METHODS)}
    cost.update(moment_record_reload=timing_summary(replay_s), scalar_record_reload=timing_summary(scalar_s),
                common_raw_io_mask_and_weights_s=common_s, source_fingerprint_verification_s=verification_s,
                metadata_assembly_s=metadata_s, moment_record_write_s=write_m, scalar_record_write_s=write_s,
                matching_roi_payload_compression_s=roi_zip_s,
                first_raw_pixel_s=common_s+float(timings[0, 0]),
                first_moments_with_write_s=common_s+float(timings[0, 2])+metadata_s+write_m,
                first_pixel_with_scalar_write_s=common_s+float(timings[0, 0])+metadata_s+write_s)
    tables = {"per_image.csv": scores, "pair_replay.csv": pair_rows, "masks.csv": pair_masks, "timings.csv": timing_records}
    hashes = {name: save_table(args.output, name, rows) for name, rows in tables.items()}
    for name in ("moments.npz", "scalar_results.npz"):
        hashes[name] = sha256(args.output / name)
    result = {"source": previous["source_doi"], "catalog_sha256": CATALOG_SHA, "r47_sha256": R47_SHA,
              "protocol_sha256": sha256(args.protocol), "registered_denominator": len(raw_records),
              "compared_images": len(scores), "compared_pairs": len(pair_rows), "original_device_count": 1,
              "same_grid_numeric_tolerance_nm": NUMERIC_TOLERANCE_NM, "practical_intercept_budget_nm": threshold,
              "moment_numerical_agreement": exact,
              "intercept_within_budget_for_both_artifacts": all(s["limits"]["intercept_minus_pixel_nm"]["max_absolute"] <= threshold
                  and s["intercept"]["return_max_absolute_difference_nm"] <= threshold for s in stats),
              "grid_refinement_counterexample_difference": counterexample,
              "active_intervals_min_median_max": [min(map(len, index)), float(np.median([len(v) for v in index])), max(map(len, index))],
              "standards": stats, "byte_sizes": byte_sizes, "cost_s": cost,
              "benchmark_environment": {"python": platform.python_version(), "numpy": np.__version__,
                                        "platform": platform.machine(), "blas_threads_at_launch": 1},
              "sha256_by_artifact": hashes}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Compared three fixed calculations for {len(scores)} original images and {len(pair_rows)} return pairs.", flush=True)


if __name__ == "__main__":
    main()
