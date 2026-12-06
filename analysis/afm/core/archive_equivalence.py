"""Test observational equivalence on the raw AFM geometries already used in R39."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import linprog
from scipy.signal import convolve

from feedback_annular_relief import KERNEL
from height_channel_transfer import calibrated_map
from height_equal_area_relief import GRID
from height_nested_curvature import TEST, component_depths
from height_separate_acquisitions import PITCH_NM, on_common_grid
from prepare import ARCHIVE_SHA256, MARKER


R39_SHA = "bc91b2ca981acec55a712bebcdd9b128d30da19169cda6a938b64b9aa94e0f5f"
R41_SHA = "4ac3734c61d8f948293bedf770ad206e4ddba08859e1f20019bd68f383e9c6fe"
SOURCE_COLUMNS = ("height_forward_id", "sensor_forward_id", "height_backward_id", "sensor_backward_id")
ROTATION = re.compile(r"(?m)^\s*Rotation\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)")
LEVELING = re.compile(r"(?m)^Leveling[ \t]*=[ \t]*([^\r\n]+)")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_result(run, pinned):
    receipt = json.loads((run / "status.json").read_text(encoding="utf-8"))
    result = run / "results.json"
    sha = digest(result)
    if receipt["state"] != "completed" or receipt["result_sha256"] != sha or pinned != sha:
        raise ValueError(f"Historical result seal does not match {run.name}")
    return json.loads(result.read_text(encoding="utf-8"))


def read_rotations(source, images, cohort):
    for entry in images:
        with source.open(entry["path"]) as member:
            head, marker, _ = member.read(4096).partition(MARKER)
        if not marker:
            raise ValueError(f"Unable to read FLT header for {entry['id']}")
        header = head.decode("latin1")
        fields = ROTATION.findall(header)
        leveling = LEVELING.findall(header)
        if not leveling or leveling[-1].strip() != entry["leveling"]:
            raise ValueError(f"FLT leveling metadata changed for {entry['id']}")
        yield {
            "original_id": entry["id"], "instrument_reported_rotation_deg": float(fields[0]) if len(fields) == 1 else None,
            "n_rotation_fields": len(fields), "channel": entry["channel"], "direction": entry["direction"],
            "in_r39_comparison": entry["id"] in cohort, "instrument_leveling_label": leveling[-1].strip(),
        }


def minimum_uniform_row_witness():
    count = 256
    native_pitch = 1000 / count
    coord = np.linspace(-1, 1, count)
    detrend = np.eye(count) - np.ones((count, count))/count - np.outer(coord, coord)/(coord @ coord)
    blurred = gaussian_filter1d(detrend, 20 / native_pitch, axis=0, truncate=3)
    size = GRID[1]
    lines = (count - 1) / 2 + (np.arange(size) - (size - 1) / 2) * PITCH_NM / native_pitch
    sample_grid = np.meshgrid(lines, np.arange(count), indexing="ij")
    resampled = map_coordinates(blurred, sample_grid, order=1, mode="nearest")
    depths = convolve(resampled, KERNEL.sum(axis=1)[:, None], mode="same")
    design = np.concatenate([depths[sl] for sl in TEST], axis=0)
    required = np.full(len(design), 3.0)
    inequalities = np.c_[np.r_[np.eye(count), -np.eye(count)], -np.ones(2 * count)]
    solution = linprog(np.r_[np.zeros(count), 1], A_ub=inequalities, b_ub=np.zeros(2*count),
                       A_eq=np.c_[design, np.zeros(len(design))], b_eq=required,
                       bounds=[(None, None)]*count + [(0, None)], method="highs")
    if not solution.success:
        raise ValueError("Uniform row-offset counterexample could not be certified")
    latent = solution.x[:-1]
    dual = solution.eqlin.marginals
    dual_norm = np.linalg.norm(design.T @ dual, ord=1)
    lower = float((required @ dual) / max(1, dual_norm))
    assert np.max(abs(design @ latent-required)) < 1e-8 and abs(lower-solution.fun) < 1e-7
    return np.broadcast_to(latent[:, None], (count, count)), {
        "uniform_target_shift_nm": 3.0, "number_of_native_row_offsets": count, "heldout_rows": len(design),
        "minimum_offset_linf_nm": float(solution.fun), "dual_lower_bound_nm": lower, "dual_norm": float(dual_norm),
        "max_primal_constraint_error_nm": float(np.max(abs(design @ latent-required))),
        "offset_vector_nm": latent.tolist(), "dual_certificate": dual.tolist(),
    }


def run_equivalence(source_image, gauge, small_witness):
    candidates = (source_image, source_image + gauge, source_image - gauge, source_image + gauge.T)
    raw_plus, raw_minus = candidates[1] - gauge, candidates[2] + gauge
    native_error = max(np.max(abs(raw_plus-source_image)), np.max(abs(raw_minus-source_image)))
    small_up = source_image + small_witness
    small_down = source_image - small_witness
    native_error = max(native_error, np.max(abs(small_up-small_witness-source_image)),
                       np.max(abs(small_down+small_witness-source_image)))
    coarsened = on_common_grid((*candidates, small_up, small_down), 1, GRID[1])
    full_shift, projected_shift, measurable_shift = [], [], []
    p95_difference = []
    small_error = []
    small_projection = []
    for test in TEST:
        observed, up, down, fast, bounded_up, bounded_down = [component_depths(image, test) for image in coarsened]
        full_shift.extend((up["full"] - observed["full"]).ravel())
        full_shift.extend((observed["full"] - down["full"]).ravel())
        projected_shift.extend(abs(up["wide"] - observed["wide"]).ravel())
        projected_shift.extend(abs(down["wide"] - observed["wide"]).ravel())
        measurable_shift.extend((fast["wide"] - observed["wide"]).ravel())
        p95_difference.append(float(np.quantile(up["full"], .95) - np.quantile(down["full"], .95)))
        small_error.extend(abs(bounded_up["full"]-bounded_down["full"]-6).ravel())
        small_projection.extend(abs(bounded_up["wide"]-bounded_down["wide"]).ravel())
    return {
        "native_identical_max_difference_nm": float(native_error),
        "fast_axis_second_difference_of_slow_witness_nm": float(np.max(abs(np.diff(gauge, n=2, axis=1)))),
        "fast_axis_second_difference_of_fast_control_nm": float(np.max(abs(np.diff(gauge.T, n=2, axis=1)))),
        "projected_readout_max_change_nm": float(max(projected_shift)),
        "same_full_readout_change_nm_min": float(min(full_shift)), "same_full_readout_change_nm_max": float(max(full_shift)),
        "p95_plus_minus_nm_min": min(p95_difference), "p95_plus_minus_nm_max": max(p95_difference),
        "fast_axis_control_median_projected_change_nm": float(np.median(measurable_shift)),
        "bounded_witness_max_absolute_deviation_from_6_nm": float(max(small_error)),
        "bounded_witness_max_projected_depth_change_nm": float(max(small_projection)),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "manifest", "runs", "output"):
        p.add_argument(argument, type=Path)
    args = p.parse_args()
    if digest(args.archive) != ARCHIVE_SHA256:
        raise ValueError("The raw archive digest does not match")
    r39_path = args.runs / "round-39"
    checked_result(r39_path, R39_SHA)
    r41 = checked_result(args.runs / "round-41", R41_SHA)
    manifest = json.loads(args.manifest.read_text())
    if manifest["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Source manifest is for a different archive")
    with (r39_path / "nested_curvature_sources.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    r41_source = args.runs / "round-41" / "nested_sources.csv"
    if digest(r41_source) != r41["table_sha256"]["nested_sources"]:
        raise ValueError("R41 source cohort is not sealed")
    with r41_source.open(encoding="utf-8", newline="") as stream:
        baseline = list(csv.DictReader(stream))
    key = lambda row: (row["scan"], float(row["size_um"]), *(row[c] for c in SOURCE_COLUMNS))
    if {key(row) for row in records} != {key(row) for row in baseline}:
        raise ValueError("R39 and R41 original members no longer agree")
    entries = [m for m in manifest["entries"] if m["kind"] == "map"]
    images = {m["id"]:m for m in entries}
    cohort = {r[c] for r in records for c in SOURCE_COLUMNS}
    late = [r for r in records if float(r["size_um"]) == 1]
    if (len(entries), len(images), len(records), len(cohort), len(late)) != (708, 708, 18, 72, 4):
        raise ValueError("AFM image counts differ from the frozen cohort")
    middle = KERNEL.shape[0] // 2
    y = (np.arange(KERNEL.shape[0]) - middle) * PITCH_NM
    moment = float(np.sum(KERNEL * y[:, None]**2))
    native = (np.arange(256) - 127.5) * 1000 / 256
    gauge = np.broadcast_to(((3 / moment) * native**2)[:, None], (256, 256))
    small_witness, certificate = minimum_uniform_row_witness()
    out = []
    with ZipFile(args.archive) as raw:
        rotations = list(read_rotations(raw, entries, cohort))
        summary = Counter(str(r["instrument_reported_rotation_deg"]) for r in rotations)
        if any(r["n_rotation_fields"] != 1 for r in rotations) or summary != {"0.0":708}:
            raise ValueError("FLT rotations differ from the independently inspected fixed archive")
        for record in records:
            for column in SOURCE_COLUMNS:
                member = images[record[column]]
                z = calibrated_map(raw, member)
                if z.shape != (256, 256) or member["date"] != record["day"] or member["x_um"] != float(record["size_um"]):
                    raise ValueError("Frozen raster metadata changed")
                if record not in late:
                    continue
                # Work in the fixed R41 Sensor scale for both exported signals.
                z *= r41["gain_height_to_sensor"] if member["channel"] == "Height" else 1
                out.append({"acquisition": record["scan"], "member": member["id"], "channel": member["channel"],
                            "direction": member["direction"], "native_member_sha256":member["sha256"],
                            **run_equivalence(z, gauge, small_witness)})
    assert len(out) == 16 and len({r["acquisition"] for r in out}) == 4
    assert all(row["native_identical_max_difference_nm"] < 1e-9 and row["projected_readout_max_change_nm"] < 1e-9
               and abs(row["p95_plus_minus_nm_max"] - 6) < 1e-8
               and abs(row["p95_plus_minus_nm_min"] - 6) < 1e-8
               and abs(row["fast_axis_control_median_projected_change_nm"] - 3) < 1e-8
               and row["bounded_witness_max_absolute_deviation_from_6_nm"] < 1e-8
               and row["bounded_witness_max_projected_depth_change_nm"] < 1e-9 for row in out)
    report = {
        "source_sha256": ARCHIVE_SHA256, "r39_sha256": R39_SHA, "r41_sha256": R41_SHA,
        "r39_source_table_sha256": digest(r39_path / "nested_curvature_sources.csv"),
        "recorded_rotation_counts": dict(summary), "native_r39_rasters_verified": len(cohort),
        "recorded_leveling_label_counts": dict(Counter(row["instrument_leveling_label"] for row in rotations)),
        "r39_leveling_acquisition_counts": dict(Counter(row["leveling"] for row in records)),
        "injected_equivalent_representation_scope": {"later_acquisitions": len(late), "technical_members": len(out)},
        "gauge_is_a_known_algebraic_witness": True, "independent_absolute_truth_available": False,
        "fixed_r39_moment_nm2": moment, "single_side_quadratic_coefficient_per_nm": 3/moment,
        "single_side_max_native_row_offset_nm": float(gauge.max()),
        "max_projected_depth_change_nm": max(row["projected_readout_max_change_nm"] for row in out),
        "max_raw_observation_change_nm": max(row["native_identical_max_difference_nm"] for row in out),
        "min_p95_plus_minus_nm": min(row["p95_plus_minus_nm_min"] for row in out),
        "max_p95_plus_minus_nm": max(row["p95_plus_minus_nm_max"] for row in out),
        "min_axis_changed_control_nm": min(row["fast_axis_control_median_projected_change_nm"] for row in out),
        "minimal_uniform_row_witness": certificate,
        "rotation_index_sha256": write_csv(args.output / "rotation_index.csv", rotations),
        "equivalent_readouts_table_sha256": write_csv(args.output / "archive_witnesses.csv", out),
    }
    (args.output / "real_data_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
