"""Bound the annular contrast shared by repeated AFM observations."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from common import write_json
from feedback_annular_relief import INSET, KERNEL, SMOOTH_MARGIN
from feedback_aperture_relief import REFERENCE_X
from height_channel_transfer import DIRECTIONS
from height_early_consensus import MODELS, depth_parts, verified_inputs as consensus_inputs
from height_nested_curvature import TEST, centered_patch, maps_from_archive, verified_inputs as nested_inputs
from height_phase_transfer_reference import INSTRUMENT, verified_round
from height_row_revisit import COLUMNS, COMMON_GRID, REFERENCE, TEST_ROWS, depths, physical_scores, recorded_headers
from height_separate_acquisitions import on_common_grid
from height_third_acquisition import CENTRAL_SIZE
from prepare import ARCHIVE_SHA256
from step_metrology import FIELDS, flatten_from_plateaus, interior_terraces, plateau_levels, verify_nist_inputs


REPEAT = "map_0057"
REPEAT_PAIR = (REFERENCE, REPEAT)
NIST_STRIPS = (slice(32, 96), slice(160, 224), slice(288, 352), slice(416, 480))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_inputs(prepared, archive, previous):
    r40, consensus = verified_round(previous, "round-40")
    r37, scaling = verified_round(previous.with_name("round-37"), "round-37")
    r38, _ = verified_round(previous.with_name("round-38"), "round-38")
    r30, external = verified_round(previous.with_name("round-30"), "round-30")
    manifest, scans, poses, _, entries, upstream = consensus_inputs(
        prepared, archive, previous.with_name("round-39"),
    )
    if any(upstream[k] != consensus[k] for k in upstream):
        raise ValueError("Round 40 used different frozen inputs")
    if len(scans) != consensus["n_source_scans"] or sorted(poses.day.unique()) != consensus["test_dates"]:
        raise ValueError("Round 40 scan coverage differs")
    scale_table = previous.with_name("round-37") / "height_scale_outside_test_dates.csv"
    rates = pd.read_csv(scale_table)
    gain = scaling["height_to_sensor_gain"]
    if (
        set(rates.day) & set(poses.day) or len(rates) != scaling["n_calibration_dates"]
        or not np.isclose(rates.weighted_relative_gain.mean(), gain, atol=1e-12, rtol=0)
    ):
        raise ValueError("Round 37 calibration must use dates outside the nested experiment")
    _, _, _, revisit, _ = nested_inputs(prepared, archive, previous.with_name("round-38"))
    return manifest, scans, poses, entries, revisit, gain, {
        **upstream, "round_40_sha256": r40, "round_38_sha256": r38, "round_37_sha256": r37,
        "round_30_sha256": r30, "gain_calibration_table_sha256": digest(scale_table),
    }, external


def endpoints(values):
    return np.min(values, axis=0), np.max(values, axis=0)


def required_radius(extrema):
    return float(np.max(extrema[1] - extrema[0])) / 2


def q95(values):
    return float(np.quantile(values, .95))


def stage_bounds(early, late, radius):
    """Compute the exact residual breakpoints without estimating latent pixel heights."""
    early_min, early_max = endpoints(early)
    late_min, late_max = endpoints(late)
    r_early = required_radius((early_min, early_max))
    r_late = required_radius((late_min, late_max))
    r_shared = required_radius((np.minimum(early_min, late_min), np.maximum(early_max, late_max)))
    floor, ceiling = q95(late_max) - q95(early_min), q95(late_min) - q95(early_max)
    split_feasible = max(r_early, r_late) <= radius + 1e-9
    if split_feasible:
        bounds = (floor - 2 * radius, ceiling + 2 * radius)
        minimum_change = max(0., 2 * (r_shared - radius))
    else:
        bounds = (None, None)
        minimum_change = None
    return {
        "early_radius_nm": r_early, "late_radius_nm": r_late, "common_radius_nm": r_shared,
        "split_feasible_at_reference": bool(split_feasible),
        "common_feasible_at_reference": bool(r_shared <= radius + 1e-9),
        "p95_lower_intercept_nm": floor, "p95_upper_intercept_nm": ceiling,
        "p95_lower_at_reference_nm": bounds[0], "p95_upper_at_reference_nm": bounds[1],
        "minimum_max_change_at_reference_nm": minimum_change,
    }, (early_min, early_max, late_min, late_max)


def repeat_budget(archive, manifest, source, previous, gain):
    images, metadata, minutes = recorded_headers(archive, manifest, source)
    prior_dir = previous.with_name("round-38")
    headers = pd.read_csv(prior_dir / "revisit_source_headers.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(metadata, headers, check_dtype=False)
    prior = pd.read_csv(prior_dir / "held_out_revisit_alignment.csv")
    pair = prior[prior.pair.eq("same_setting_revisit")]
    if len(pair) != 4 or not pair[["dy_px", "dx_px"]].eq(0).all().all():
        raise ValueError("The same-setting calibration repeat no longer has zero shift")
    grids = {scan: on_common_grid(images[scan], 10., COMMON_GRID) for scan in REPEAT_PAIR}
    rows = []
    for y, x in product(TEST_ROWS, COLUMNS):
        maps = [depths(factor * gr, y, x)["wide"] for scan in REPEAT_PAIR
                for gr, factor in zip(grids[scan], (gain, 1., gain, 1.), strict=True)]
        rows.append({
            "first": REFERENCE, "second": REPEAT, "native_row": y, "native_column": x,
            "both_channel_radius_nm": required_radius(endpoints(maps)),
            "sensor_radius_nm": required_radius(endpoints(maps[1::2])),
        })
    detail = pd.DataFrame(rows)
    return detail, float(detail.both_channel_radius_nm.max()), minutes


def scan_depths(grids, pose, fold, gain):
    parts = {"full": [], "wide": []}
    for i, direction in enumerate(DIRECTIONS):
        dy, dx = (0, 0) if pose is None else pose[direction]
        for gr, factor in zip(grids[2 * i:2 * i + 2], (gain, 1.), strict=True):
            readings = depth_parts(centered_patch(gr, dy, dx) * factor, fold)
            for name in parts:
                parts[name].append(readings[name])
    return {name: np.stack(values) for name, values in parts.items()}


def predict_late(early, late, tag):
    target = late["wide"][1::2].mean(axis=0)
    known = early["wide"]
    estimates = {
        "projected_dual_mean": known.mean(axis=0),
        "projected_dual_midrange": np.mean(endpoints(known), axis=0),
        "projected_sensor_mean": known[1::2].mean(axis=0),
        "full_dual_mean": early["full"].mean(axis=0),
    }
    out = []
    for method, calc in estimates.items():
        expected = late["full"][1::2].mean(axis=0) if method == "full_dual_mean" else target
        out.append({
            **tag, "method": method, **physical_scores(expected, calc),
            "maximum_absolute_error_nm": float(np.max(abs(calc - expected))),
        })
    return out


def measured_stages(images, poses, radius, gain):
    comparisons, predictions, spatial, margins = [], [], [], []
    keys = ["site", "day", "fold", "model"]
    for labels, data in poses.groupby(keys):
        tag = dict(zip(keys, labels, strict=True))
        fold, site = tag["fold"], tag["site"]
        late = scan_depths(images[site], None, fold, gain)
        candidates = {}
        for name, observations in data.groupby("target"):
            translations = {r.direction: (r.dy_grid_px, r.dx_grid_px) for r in observations.itertuples()}
            candidates[name] = scan_depths(images[name], translations, fold, gain)
        source_by_role = data.groupby("role").target.unique().to_dict()
        early_3 = candidates[source_by_role["matched_3"].item()]
        early_5 = candidates[source_by_role["matched_5"].item()]
        early = {name: np.concatenate((early_3[name], early_5[name])) for name in late}
        for channels, selection in (("sensor", slice(1, None, 2)), ("dual", slice(None))):
            outputs, limits = stage_bounds(early["wide"][selection], late["wide"][selection], radius)
            comparisons.append({**tag, "channels": channels, **outputs})
            for y, x in np.ndindex(limits[0].shape):
                low_early, high_early, low_late, high_late = (q[y, x] for q in limits)
                margins.append({
                    **tag, "channels": channels, "row": TEST[fold - 1].start + y, "column": INSET + x,
                    "early_min_nm": low_early, "early_max_nm": high_early,
                    "late_min_nm": low_late, "late_max_nm": high_late,
                })
        predictions.extend(predict_late(early, late, tag))
        expected = early_3["wide"][1::2].mean(axis=0)
        matched = physical_scores(expected, early_5["wide"][1::2].mean(axis=0))["depth_rmse_nm"]
        for name in source_by_role["different_5"]:
            ctl = physical_scores(expected, candidates[name]["wide"][1::2].mean(axis=0))["depth_rmse_nm"]
            spatial.append({
                **tag, "sham": name, "matched_rmse_nm": matched, "sham_rmse_nm": ctl,
                "matched_advantage_nm": ctl - matched,
            })
    return tuple(pd.DataFrame(r) for r in (comparisons, predictions, spatial, margins))


def finite_operators():
    count = 13
    ids = np.arange(count**2).reshape(count, count)
    horizontal = (ids[:, :-2], ids[:, 1:-1], ids[:, 2:])
    vertical = (ids[:-2], ids[1:-1], ids[2:])
    diagonal = (ids[:-2, :-2], ids[1:-1, 1:-1], ids[2:, 2:])
    cartesian = np.eye(count**2)
    parts = [cartesian[a.ravel()] - 2 * cartesian[b.ravel()] + cartesian[c.ravel()]
             for a, b, c in (horizontal, vertical, diagonal)]
    dims = [count**2 - int(np.linalg.matrix_rank(np.concatenate(parts[:i]))) for i in (1, 2, 3)]
    if dims != [26, 4, 3]:
        raise ValueError("Directional null-space ranks differ from the model")
    radius = KERNEL.shape[0] // 2
    coefficients = []
    for test in TEST:
        for y, x in product(range(test.start, test.stop), range(INSET, CENTRAL_SIZE - INSET)):
            w = np.zeros((CENTRAL_SIZE, CENTRAL_SIZE))
            w[y - radius:y + radius + 1, x - radius:x + radius + 1] = KERNEL[::-1, ::-1]
            cols = w[:, SMOOTH_MARGIN:-SMOOTH_MARGIN]
            cols -= cols.mean(axis=1, keepdims=True) + (cols @ REFERENCE_X)[:, None] * REFERENCE_X / (REFERENCE_X @ REFERENCE_X)
            coefficients.append(w.ravel())
    matrix = np.stack(coefficients)
    rank = int(np.linalg.matrix_rank(matrix))
    yy, xx = np.indices((CENTRAL_SIZE, CENTRAL_SIZE), dtype=float)
    pilot = np.sin(xx / 2 + yy / 3)
    depths_vector = np.concatenate([depth_parts(pilot, k)["wide"].ravel() for k in (1, 2)])
    if rank != len(coefficients) or not np.allclose(matrix @ pilot.ravel(), depths_vector, atol=1e-10):
        raise ValueError("The frozen projected contrasts do not match the response operator")
    return {
        "parallel_null_dimension": dims[0], "orthogonal_null_dimension": dims[1],
        "three_direction_null_dimension": dims[2], "held_out_response_rank": rank,
        "held_out_response_number": len(coefficients),
    }


def simulate():
    y, x = np.indices((CENTRAL_SIZE, CENTRAL_SIZE), dtype=float)
    surface = 3 * np.sin(x / 4 + y / 5)
    bias = 8 * np.sin(y / 3) + .22 * (x - 25) * np.cos(y / 4)
    gauge = -7 * np.exp(-.5 * ((y - 14) / 2)**2)
    pit = gauge * np.exp(-.5 * ((x - 25) / 2.2)**2)
    channel_error = .15 * np.sin(x / 3 + y / 5)
    def view(field):
        return depth_parts(field, 1)

    if np.max(abs(fftconvolve((x - 25) * (y - 25), KERNEL, mode="valid"))) > 1e-8:
        raise ValueError("The symmetric annulus must annihilate a bilinear gauge")
    first = [surface + bias + channel_error, surface - bias - channel_error]
    radius = float(np.max(abs(view(channel_error)["wide"])))
    records = []
    cases = (
        ("shared_affine_bias", surface, first),
        ("indistinguishable_slow_axis_depression", surface + gauge, first),
        ("late_local_depression", surface + pit, [z + pit for z in first]),
        ("shared_non_affine_response_outside_budget", surface, [z + pit for z in first]),
    )
    for name, ground, measured in cases:
        one = [view(z)["wide"] for z in first]
        two = [view(z)["wide"] for z in measured]
        bounds, _ = stage_bounds(one, two, radius)
        true_p95 = q95(view(ground)["wide"]) - q95(view(surface)["wide"])
        lower, upper = bounds["p95_lower_at_reference_nm"], bounds["p95_upper_at_reference_nm"]
        covers = lower - 1e-9 <= true_p95 <= upper + 1e-9
        records.append({
            "case": name, "noise_radius_nm": radius, "true_projected_p95_change_nm": true_p95,
            "true_full_p95_change_nm": q95(view(ground)["full"]) - q95(view(surface)["full"]),
            "true_max_full_depth_change_nm": float(np.max(abs(view(ground)["full"] - view(surface)["full"]))),
            "bounds_cover_known_truth": bool(covers), **bounds,
        })
    if [r["bounds_cover_known_truth"] for r in records] != [True, True, True, False] or [
        r["common_feasible_at_reference"] for r in records
    ] != [True, True, False, False]:
        raise ValueError("The controls failed to distinguish the identifiable changes")
    if not np.allclose((surface + gauge) + (bias - gauge) + channel_error, first[0], atol=1e-10):
        raise ValueError("The record must be identical for the two gauge-equivalent worlds")
    return pd.DataFrame(records)


def staircase(reference, expected_digests):
    files = verify_nist_inputs(reference)
    out = []
    for field, (nominal, pitch, unit_factor) in FIELDS.items():
        file = reference / f"crossing_points_indices_saved_{field}.txt"
        files[file.name] = digest(file)
        bounds = np.loadtxt(file, dtype=int).reshape(-1, 2)
        stage = []
        for direction in ("Trace", "Retrace"):
            raw = np.loadtxt(reference / f"SiC_{field}_{direction}.txt") * unit_factor
            if field == "A_0005":
                raw = raw.T
            if raw.shape != (512, 512) or not np.isfinite(raw).all():
                raise ValueError("The reference maps must be complete 512×512 fields")
            stage.append(raw)
        plateaus = interior_terraces(bounds, stage[0].shape[1])
        columns = np.concatenate([np.arange(low, high + 1) for _, low, high in plateaus])
        label = np.concatenate([np.full(high - low + 1, k) for k, low, high in plateaus]).astype(float)
        x = columns - columns.mean()
        n = label - label.mean()
        shape = n - (n @ x) / (x @ x) * x
        direction_sign = 1 if field == "A_0005" else -1
        for direction, raw in zip(("Trace", "Retrace"), stage, strict=True):
            for fold, section in enumerate(NIST_STRIPS, 1):
                raster = direction_sign * raw[section]
                anchored = float(np.mean(raster[:, columns] @ shape) / (shape @ shape))
                ordinary = float(np.polyfit(
                    [k for k, _, _ in plateaus], plateau_levels(flatten_from_plateaus(raster, plateaus), plateaus), 1,
                )[0])
                for model, step in (("known_terrace_profile", anchored), ("plateau_flattening", ordinary)):
                    out.append({
                        "field": field, "instrument": INSTRUMENT[field], "direction": direction, "strip": fold,
                        "method": model, "nominal_step_nm": nominal, "step_nm": step,
                        "signed_step_error_pm": (step - nominal) * 1000, "pitch_nm": pitch / 512,
                        "normalized_terrace_support": float(np.linalg.norm(shape) / np.linalg.norm(n)),
                    })
    if files != expected_digests:
        raise ValueError("The public reference sources differ from the verified round 30 inputs")
    return pd.DataFrame(out), files


def main():
    p = argparse.ArgumentParser()
    for name in ("prepared", "raw", "previous", "reference", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    manifest, scans, poses, metadata, revisit, gain, hashes, older = checked_inputs(args.prepared, args.raw, args.previous)
    ranks = finite_operators()
    digital = simulate()
    external, digests = staircase(args.reference, older["external_sources_sha256"])
    print("Verified the finite response operators and known controls", flush=True)
    with ZipFile(args.raw) as archive:
        calibrations, radius, minutes = repeat_budget(archive, manifest, revisit, args.previous, gain)
        images, members = maps_from_archive(archive, manifest, scans)
    members["creation_time"] = [metadata[s]["creation_time"] for s in members.scan]
    original = pd.read_csv(args.previous / "early_consensus_sources.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(members, original, check_dtype=False)
    comparison, prediction, spatial, limits = measured_stages(images, poses, radius, gain)
    tables = {
        "nested_compatibility": comparison, "held_out_depth_predictions": prediction,
        "different_center_predictions": spatial, "readout_extrema": limits,
        "nested_sources": members, "repeat_error_budget": calibrations,
        "known_identification_controls": digital, "external_reference_steps": external,
    }
    for name, data in tables.items():
        data.to_csv(args.output / f"{name}.csv", index=False)
    records = comparison[comparison.model.eq("curvature_translation")]
    site_summary = records.groupby(["site", "channels"], as_index=False).agg(
        maximum_early_radius_nm=("early_radius_nm", "max"),
        maximum_late_radius_nm=("late_radius_nm", "max"),
        maximum_common_radius_nm=("common_radius_nm", "max"),
        common_feasible_both_folds=("common_feasible_at_reference", "all"),
        split_feasible_both_folds=("split_feasible_at_reference", "all"),
    )
    write_json(args.output / "results.json", {
        "archive_sha256": ARCHIVE_SHA256, **hashes, **ranks, "nist_input_sha256": digests,
        "n_original_nested_acquisitions": len(members), "n_real_nested_sites": int(records.site.nunique()),
        "test_dates": sorted(records.day.unique()), "geometry_models": list(MODELS), "gain_height_to_sensor": gain,
        "repeat_minutes": minutes, "reference_error_radius_nm": radius,
        "compatibility_by_site": site_summary.to_dict("records"),
        "table_sha256": {name: digest(args.output / f"{name}.csv") for name in tables},
    })
    print("Completed repeat-calibrated compatibility, held-out checks and public reference heights", flush=True)


if __name__ == "__main__":
    main()
