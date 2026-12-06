"""Verify sparse transverse reference sampling for the frozen R39 aperture."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from archive_equivalence import R39_SHA, checked_result, digest, write_csv
from feedback_annular_relief import FOOTPRINT, KERNEL
from height_channel_transfer import DIRECTIONS, calibrated_map
from height_equal_area_relief import GRID
from height_nested_curvature import COLS, TEST, component_depths
from height_separate_acquisitions import PITCH_NM, on_common_grid
from prepare import ARCHIVE_SHA256


COUNT = 256
NATIVE_PITCH = 1000 / COUNT
COORD = (np.arange(COUNT) - (COUNT - 1) / 2) * NATIVE_PITCH
COARSE_PIXELS = (COUNT - 1) / 2 + (np.arange(GRID[1]) - (GRID[1] - 1) / 2) * PITCH_NM / NATIVE_PITCH
SMOOTH_SIGMA = 20 / NATIVE_PITCH
SMOOTH_RADIUS = int(3 * SMOOTH_SIGMA + 0.5)
SPREAD = (62, 193)
CLOSE = (103, 152)
TOL = 1e-9
ERROR_IMAGE, ERROR_REFERENCE = 0.2, 0.1
R39_SOURCES_SHA = "6fa0de0d556a2ccdccfbe423b89f9054b02f857c491fee97c2b79bad3cb8a939"
ROW_WITNESS_SHA = "f0f350c5d31a47271225c2ae209431007ef11b438da7fe53209be0bcc1b34e1d"
SOURCES = {"map_0261": "map_0259", "map_0285": "map_0283", "map_0363": "map_0361", "map_0387": "map_0385"}


def max_abs(values):
    return float(np.max(np.abs(values)))


def endpoints(image):
    sampled, = on_common_grid((image,), 1, GRID[1])
    results = [component_depths(sampled, held) for held in TEST]
    return np.stack([fold["full"] for fold in results]), np.stack([fold["wide"] for fold in results])


def p95(full):
    return np.quantile(full, 0.95, axis=(1, 2))


def interpolation(columns, x):
    left, right = COORD[list(columns)]
    weight_right = (x - left) / (right - left)
    return np.stack((1 - weight_right, weight_right), axis=-1)


def apply_reference(image, reference, columns, rows):
    corrected = image.copy()
    difference = image[np.ix_(rows, columns)] - reference
    corrected[rows] -= difference @ interpolation(columns, COORD).T
    return corrected


def exact_row_support(center_rows):
    # Denominators from ring/disk means, smoothing and half-pixel interpolation
    # are common and strictly positive. The remaining polynomials are integral.
    weighted_rows = (FOOTPRINT.annulus.sum(1) * FOOTPRINT.center.sum()
                     - FOOTPRINT.center.sum(1) * FOOTPRINT.annulus.sum())
    polynomials = np.zeros((len(center_rows), COUNT, SMOOTH_RADIUS ** 2 + 1), dtype=np.int64)
    lags = np.arange(-SMOOTH_RADIUS, SMOOTH_RADIUS + 1)
    for row, coefficients in zip(center_rows, polynomials, strict=True):
        for distance, weight in enumerate(weighted_rows, start=-FOOTPRINT.margin):
            if weight == 0:
                continue
            site = COARSE_PIXELS[row + distance]
            left = int(site)
            if site - left != 0.5 or left - SMOOTH_RADIUS < 0 or left + 1 + SMOOTH_RADIUS >= COUNT:
                raise ValueError("Exact support requires interior half-pixel interpolation")
            for pixel in (left, left + 1):
                coefficients[pixel + lags, lags ** 2] += weight
    return np.any(polynomials, axis=2)


def aperture_weights(center_rows, center_cols):
    smoother = gaussian_filter1d(np.eye(COUNT), SMOOTH_SIGMA, axis=0, truncate=3)
    grid = np.meshgrid(COARSE_PIXELS, np.arange(COUNT), indexing="ij")
    resample = map_coordinates(smoother, grid, order=1, mode="nearest")
    margin = FOOTPRINT.margin
    for j, row in enumerate(center_rows):
        row_filter = resample[row - margin:row + margin + 1]
        for i, col in enumerate(center_cols):
            col_filter = resample[col - margin:col + margin + 1]
            yield j, i, row_filter.T @ KERNEL @ col_filter


def noise_weights(weights, row_mass, horizontal_center, columns):
    anchor_weights = row_mass[:, None] * interpolation(columns, horizontal_center)
    image_weights = weights.copy()
    image_weights[:, list(columns)] -= anchor_weights
    return image_weights, anchor_weights


def evaluate_geometry(center_rows, center_cols, support, noisy_image, true_full, rows, references):
    center_x = (COARSE_PIXELS[center_cols] - (COUNT - 1) / 2) * NATIVE_PITCH
    shape = (len(center_rows), len(center_cols))
    bounds = {columns: np.empty((*shape, 2)) for columns in (SPREAD, CLOSE)}
    recovery = np.empty(shape)
    worst_check = {}
    worst_full = {}
    max_row_response_error = 0.0
    max_omitted_row_weight = 0.0
    minimum_supported_row_mass = float("inf")
    moments = np.empty(shape)
    for j, i, weights in aperture_weights(center_rows, center_cols):
        row_mass = weights.sum(1)
        max_row_response_error = max(max_row_response_error, max_abs(weights @ COORD - center_x[i] * row_mass))
        max_omitted_row_weight = max(max_omitted_row_weight, max_abs(row_mass[~support[j]]))
        minimum_supported_row_mass = min(minimum_supported_row_mass, float(np.min(abs(row_mass[support[j]]))))
        moments[j, i] = row_mass @ COORD ** 2
        for columns in bounds:
            image_weights, anchor_weights = noise_weights(weights, row_mass, center_x[i], columns)
            bounds[columns][j, i] = np.abs(image_weights).sum(), np.abs(anchor_weights).sum()
            if columns == SPREAD:
                recovery[j, i] = np.sum(image_weights * noisy_image) + np.sum(anchor_weights[rows] * references[columns])
            if (j, i) == (0, 0):
                corrupted_image = noisy_image + ERROR_IMAGE * np.sign(image_weights)
                corrupted_reference = references[columns] + ERROR_REFERENCE * np.sign(anchor_weights[rows])
                outputs, _ = endpoints(apply_reference(corrupted_image, corrupted_reference, columns, rows))
                achieved = float(outputs[0, 0, 0] - true_full[0, 0, 0])
                expected = bounds[columns][j, i] @ [ERROR_IMAGE, ERROR_REFERENCE]
                worst_check[columns] = {"sharp_radius_nm": float(expected), "attained_nm": achieved}
                worst_full[columns] = outputs
                np.testing.assert_allclose(achieved, expected, atol=TOL, rtol=0)

    np.testing.assert_allclose(recovery.reshape(true_full.shape), true_full, atol=TOL, rtol=0)
    assert max_row_response_error < TOL and max_omitted_row_weight < 1e-14 and minimum_supported_row_mass > 0
    summary = {}
    for label, columns in (("bracketed", SPREAD), ("narrow", CLOSE)):
        multiplier = bounds[columns]
        radius = (multiplier @ [ERROR_IMAGE, ERROR_REFERENCE]).reshape(true_full.shape)
        adversarial_full = worst_full[columns]
        assert np.max(abs(adversarial_full - true_full) - radius) < TOL
        p95_interval = np.stack((p95(adversarial_full - radius), p95(adversarial_full + radius)), axis=-1)
        summary[label] = {
            "native_columns_zero_based": columns, "line_separation_nm": float(np.diff(COORD[list(columns)])[0]),
            "max_reference_extrapolation_factor": float(np.max(np.abs(interpolation(columns, center_x)).sum(1))),
            "image_error_multiplier_min_max": [float(multiplier[..., 0].min()), float(multiplier[..., 0].max())],
            "reference_error_multiplier_min_max": [float(multiplier[..., 1].min()), float(multiplier[..., 1].max())],
            "example_error_bound_nm_min_max": [float(radius.min()), float(radius.max())],
            "first_aperture_adversarial_check": worst_check[columns],
            "adversarial_fold_p95_nm": p95(adversarial_full).tolist(),
            "true_fold_p95_nm": p95(true_full).tolist(),
            "conservative_fold_p95_intervals_nm": p95_interval.tolist(),
            "per_aperture_example_error_radius_nm": radius.tolist(),
        }
    return moments, {"max_row_first_moment_error_nm": max_row_response_error,
                     "min_nonzero_row_mass": minimum_supported_row_mass,
                     "max_outside_exact_row_support_mass": max_omitted_row_weight,
                     "direct_linear_recovery_max_abs_error_nm": max_abs(recovery.reshape(true_full.shape) - true_full),
                     "absolute_error_example_nm": {"raster": ERROR_IMAGE, "reference": ERROR_REFERENCE}, **summary}


def known_truth(by_row, center_rows, center_cols, rows):
    y, x = COORD[:, None], COORD[None, :]
    height = (1.5 * np.sin(x / 93 + y / 71) - 6 * np.exp(-((x + 89) / 65) ** 2 - ((y + 230) / 92) ** 2)
              + 3 * np.exp(-((x - 61) / 39) ** 2 - ((y - 233) / 76) ** 2))
    observed = height + 7 * np.cos(y / 82) + x * (0.015 * np.sin(y / 66))
    baseline = np.c_[2 + 0.006 * y[:, 0], -4 + 0.003 * y[:, 0]]
    references = {pair: height[np.ix_(rows, pair)] + baseline[rows] for pair in (SPREAD, CLOSE)}
    true_full, _ = endpoints(height)
    _, projected = endpoints(observed)
    moments, bounds = evaluate_geometry(center_rows, center_cols, by_row, observed, true_full, rows, references)
    noiseless = {}
    for label, columns in (("bracketed", SPREAD), ("narrow", CLOSE)):
        estimate, _ = endpoints(apply_reference(observed, references[columns], columns, rows))
        np.testing.assert_allclose(estimate, true_full, atol=TOL, rtol=0)
        noiseless[label] = {"max_abs_depth_error_nm": max_abs(estimate - true_full),
                            "max_abs_p95_error_nm": max_abs(p95(estimate) - p95(true_full))}

    # Remove just the right reference sample on a supported row. Adding this
    # row-affine surface leaves the entire raster and every remaining reference unchanged.
    missing_row = 63
    assert by_row[0, missing_row]
    witness = np.zeros_like(height)
    witness[missing_row] = (COORD - COORD[SPREAD[0]]) * (10 / np.ptp(COORD))
    reference_changes = witness[np.ix_(rows, SPREAD)]
    assert np.count_nonzero(reference_changes) == 1
    depth, _ = endpoints(witness)
    if p95(depth)[0] <= 0:
        depth = -depth
    assert p95(depth)[0] > TOL

    # Invisibility on the two continuous tilted profiles can be verified at the
    # exact physical coordinates, without interpolating a synthetic raster.
    tilt_deg = 0.5
    skew = np.tan(np.deg2rad(tilt_deg))
    separation = COORD[SPREAD[1]] - COORD[SPREAD[0]]
    beta = 1 / (separation * np.ptp(COORD[rows]))
    slanted = COORD[list(SPREAD)] + skew * y
    on_lines = beta * y * (slanted - COORD[SPREAD[0]] - skew * y)
    line_cancellation = max_abs(on_lines - beta * y * [0, separation])
    assert line_cancellation < TOL
    tilted_full, _ = endpoints(beta * y * (x - COORD[SPREAD[0]] - skew * y))
    predicted_tilt = -beta * skew * moments.reshape(tilted_full.shape)
    np.testing.assert_allclose(tilted_full, predicted_tilt, atol=TOL, rtol=0)
    bow_full, _ = endpoints(np.broadcast_to(1e-3 * x ** 2, height.shape))
    np.testing.assert_allclose(bow_full, 1e-3 * moments.reshape(bow_full.shape), atol=TOL, rtol=0)
    assert max_abs(bow_full) > 1 and max_abs(tilted_full) > 1e-5
    return {"known_surface": noiseless, "raster_only_projected_max_abs_error_against_full_nm": max_abs(projected - true_full),
            "finite_geometry_error_bounds": bounds,
            "omitted_one_sample": {"native_row_zero_based": missing_row, "missing_col_zero_based": SPREAD[1],
                                   "flat_p95_difference_nm_by_fold": p95(depth).tolist()},
            "tilt_counterexample": {"degrees": tilt_deg, "differential_datum_variation_nm": 1,
                                   "active_distance_nm": float(np.ptp(COORD[rows])),
                                   "fixed_aperture_moment_nm2": float(np.mean(moments)),
                                   "max_reference_difference_after_affine_compensation_nm": line_cancellation,
                                   "max_depth_ambiguity_for_signed_perturbation_nm": max_abs(tilted_full),
                                   "max_formula_error_nm": max_abs(tilted_full - predicted_tilt)},
            "row_quadratic_counterexample": {"quadratic_coefficient_per_nm": 1e-3,
                                             "max_invisible_complete_depth_shift_nm": max_abs(bow_full)}}


def replay_archive(archive_path, manifest_path, run_dir, rows, center_cols):
    if digest(archive_path) != ARCHIVE_SHA256:
        raise ValueError("The original archive does not match its recorded digest")
    checked_result(run_dir, R39_SHA)
    source_table = run_dir / "nested_curvature_sources.csv"
    witness_path = Path(__file__).resolve().parents[1] / "real_data_validation.json"
    if digest(source_table) != R39_SOURCES_SHA or digest(witness_path) != ROW_WITNESS_SHA:
        raise ValueError("The source cohort or prior row witness no longer matches")
    with source_table.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    late = [r for r in records if float(r["size_um"]) == 1]
    assert len(records) == 18 and {r["scan"]: r["sensor_forward_id"] for r in late} == SOURCES
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["archive_sha256"] == ARCHIVE_SHA256
    members = {m["id"]: m for m in manifest["entries"] if m["kind"] == "map"}
    witness = json.loads(witness_path.read_text(encoding="utf-8"))["minimal_uniform_row_witness"]
    ramp = interpolation(SPREAD, COORD)[:, 1]
    perturbation = np.asarray(witness["offset_vector_nm"])[:, None] * ramp
    center_x = (COARSE_PIXELS[center_cols] - (COUNT - 1) / 2) * NATIVE_PITCH
    expected_shift = 2 * witness["uniform_target_shift_nm"] * interpolation(SPREAD, center_x)[:, 1]
    output = []
    with ZipFile(archive_path) as archive:
        for record in late:
            meta = members[record["sensor_forward_id"]]
            assert meta["channel"] == "Height Sensor" and meta["direction"] == DIRECTIONS[0]
            assert meta["date"] == record["day"] and meta["x_um"] == 1
            observed = calibrated_map(archive, meta)
            assert observed.shape == (COUNT, COUNT)
            surfaces = (observed - perturbation, observed + perturbation)
            readings = [endpoints(surface) for surface in surfaces]
            simulated_references = [surface[np.ix_(rows, SPREAD)] for surface in surfaces]
            recovered = [endpoints(apply_reference(observed, refs, SPREAD, rows))[0] for refs in simulated_references]
            change = readings[1][0] - readings[0][0]
            differences = {
                "same_native_raster_max_abs_difference_nm": max_abs((surfaces[1] - perturbation) - (surfaces[0] + perturbation)),
                "one_reference_max_abs_difference_nm": max_abs(simulated_references[1][:, 0] - simulated_references[0][:, 0]),
                "second_reference_max_abs_difference_nm": max_abs(simulated_references[1][:, 1] - simulated_references[0][:, 1]),
                "projected_readout_max_abs_difference_nm": max_abs(readings[1][1] - readings[0][1]),
                "paired_synthetic_reference_max_abs_recovery_error_nm": max(max_abs(a - b[0]) for a, b in zip(recovered, readings)),
                "max_error_against_analytic_shift_nm": max_abs(change - expected_shift),
                "min_local_complete_depth_difference_nm": float(change.min()),
                "max_local_complete_depth_difference_nm": float(change.max()),
                "fold_1_p95_difference_nm": float(p95(readings[1][0])[0] - p95(readings[0][0])[0]),
                "fold_2_p95_difference_nm": float(p95(readings[1][0])[1] - p95(readings[0][0])[1]),
            }
            assert all(value < TOL for key, value in differences.items()
                       if key in ("one_reference_max_abs_difference_nm", "projected_readout_max_abs_difference_nm")
                       or "error" in key or key.startswith("same_native"))
            output.append({"original_acquisition": record["scan"], "original_sensor_forward": meta["id"],
                           "original_date": record["day"], "recorded_leveling": record["leveling"],
                           "original_member_sha256": meta["sha256"], **differences})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "r39_run_directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    center_rows = np.concatenate([np.arange(held.start, held.stop) for held in TEST])
    center_cols = np.arange(COLS.start, COLS.stop)
    support = exact_row_support(center_rows)
    rows = np.flatnonzero(support.any(0))
    result = {
        "protocol_sha256": digest(Path(__file__).with_name("protocol.md")),
        "primary_endpoint": "R39 fixed discrete complete annular depth and original fold P95",
        "nominal_native_height_samples": COUNT ** 2, "native_pitch_nm": NATIVE_PITCH,
        "n_fixed_local_endpoints": len(center_cols) * len(center_rows),
        "native_reference_rows_zero_based": rows.tolist(),
        "exact_support_rows_per_aperture_center_row": support.sum(1).tolist(),
        "minimum_additional_point_samples_for_all_endpoints": 2 * len(rows),
        "fraction_of_second_full_grid": 2 * len(rows) / COUNT ** 2,
        "known_truth_controls": known_truth(support, center_rows, center_cols, rows),
    }
    replay = replay_archive(args.archive, args.manifest, args.r39_run_directory, rows, center_cols)
    result["archive_replay"] = {
        "dzt_liquxian_sha256": ARCHIVE_SHA256, "r39_results_sha256": R39_SHA,
        "r39_source_table_sha256": R39_SOURCES_SHA, "parent_witness_sha256": ROW_WITNESS_SHA,
        "declared_acquisition_denominator": 18, "replayed_later_1um_acquisitions": len(replay),
        "independent_new_reference_or_truth": False,
        "max_native_difference_nm": max(row["same_native_raster_max_abs_difference_nm"] for row in replay),
        "max_projected_difference_nm": max(row["projected_readout_max_abs_difference_nm"] for row in replay),
        "min_max_p95_shift_nm": [min(row[key] for row in replay for key in ("fold_1_p95_difference_nm", "fold_2_p95_difference_nm")),
                                 max(row[key] for row in replay for key in ("fold_1_p95_difference_nm", "fold_2_p95_difference_nm"))],
        "max_recovery_error_nm": max(row["paired_synthetic_reference_max_abs_recovery_error_nm"] for row in replay),
        "archive_replay_table_sha256": write_csv(args.output / "archive_replay.csv", replay),
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
