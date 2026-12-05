"""Compare row-baseline depth in separately acquired contact scans."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from common import write_json
from contact_feedback_integral import acquisition_header
from feedback_annular_relief import INSET, KERNEL
from feedback_aperture_relief import explicit_window
from height_channel_transfer import calibrated_map
from height_dispersion_rate import read_settings
from height_phase_transfer_reference import verified_round
from height_separate_acquisitions import PITCH_NM, on_common_grid
from height_third_acquisition import CENTRAL_SIZE
from prepare import ARCHIVE_SHA256
from scan_pilots import fit_shift


REFERENCE = "map_0051"
COMPARISONS = {"same_setting_revisit": "map_0057", "shifted_header_candidate": "map_0063"}
WIDTH = 256
NATIVE_PITCH = 10000 / WIDTH
COMMON_GRID = 511
RADIUS = 12
STRIPS = (slice(94, 119), slice(137, 162))
TEST_ROWS = (104, 152)
COLUMNS = (40, 80, 120, 160, 200)
COMPONENTS = ("full", "wide", "row_affine")


def verified_inputs(prepared, source, prior):
    receipt, _ = verified_round(prior, "round-37")
    r32 = prior.with_name("round-32")
    source_receipt, effects = verified_round(r32, "round-32")
    manifest = json.loads((prepared / "manifest.json").read_text())
    with source.open("rb") as stream:
        original = hashlib.file_digest(stream, "sha256").hexdigest()
    if original != ARCHIVE_SHA256 or manifest["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("The pinned raw archive differs from the previous rounds")
    pairs = r32 / "contact_deflection_pairings.csv"
    table = pd.read_csv(pairs, keep_default_na=False)
    if len(table) != effects["n_contact_scans"] or table.scan.duplicated().any():
        raise ValueError("The previously verified contact records are incomplete")
    scans = table.set_index("scan").loc[[REFERENCE, *COMPARISONS.values()]]
    return manifest, scans, {
        "round_37_sha256": receipt, "round_32_sha256": source_receipt,
        "round_32_original_pairings_sha256": hashlib.sha256(pairs.read_bytes()).hexdigest(),
    }


def recorded_headers(archive, manifest, sources):
    entries = {m["id"]: m for m in manifest["entries"] if m["kind"] == "map"}
    images, rows, settings_by_scan = {}, [], {}
    for scan, data in sources.iterrows():
        original = tuple(entries[data[key]] for key in (
            "height_forward_id", "sensor_forward_id", "height_backward_id", "sensor_backward_id",
        ))
        first = original[0]
        if (
            any(acquisition_header(rec) != acquisition_header(first) for rec in original[1:])
            or first["width"] != WIDTH or first["height"] != WIDTH or first["x_um"] != 10. or first["y_um"] != 10.
            or first["scan_rate"] != "6.0000 µm/s" or first["date"] != data.day
        ):
            raise ValueError(f"The original paired measurements changed for {scan}")
        settings = [read_settings(archive, rec) for rec in original]
        if any(value != settings[0] for value in settings[1:]):
            raise ValueError(f"The controller settings do not identify one acquisition for {scan}")
        settings_by_scan[scan] = settings[0]
        images[scan] = tuple(calibrated_map(archive, row) for row in original)
        rows.append({
            "scan": scan, "day": first["date"], "creation_time": first["creation_time"], "height_leveling": first["leveling"],
            "offset_x_um": float(first["offset_x"].split()[0]), "offset_y_um": float(first["offset_y"].split()[0]),
            "field_um": first["x_um"], "nominal_speed_um_s": 6., "native_pitch_nm": NATIVE_PITCH,
            **{f"{name}_id": r["id"] for name, r in zip(
                ("height_forward", "sensor_forward", "height_backward", "sensor_backward"), original, strict=True,
            )},
        })
    table = pd.DataFrame(rows).set_index("scan")
    if table.day.nunique() != 1 or table.offset_x_um.nunique() != 1:
        raise ValueError("The three acquisitions do not share the expected date and nominal X position")
    if any(s != settings_by_scan[REFERENCE] for s in settings_by_scan.values()):
        raise ValueError("The previously inspected controller comparison changed")
    first, revisit, shifted = table.loc[[REFERENCE, *COMPARISONS.values()]].itertuples()
    minutes = (pd.Timestamp(revisit.creation_time) - pd.Timestamp(first.creation_time)).total_seconds() / 60
    if first.offset_y_um != revisit.offset_y_um or shifted.offset_y_um - first.offset_y_um != 3. or not (0 < minutes < 60):
        raise ValueError("The fixed revisit or shifted header contrast differs from the protocol")
    return images, table.reset_index(), minutes


def curvature(image):
    surface = gaussian_filter(image, 1.)
    values = np.zeros_like(surface)
    values[:, 1:-1] = surface[:, 2:] - 2 * surface[:, 1:-1] + surface[:, :-2]
    return values


def train_alignment(left, right, train, center_options):
    margin = RADIUS + 4
    sample = left[train, margin:-margin]
    candidates = []
    for nominal_y in center_options:
        offset = right[
            train.start + nominal_y - RADIUS:train.stop + nominal_y + RADIUS,
            margin - RADIUS:WIDTH - margin + RADIUS,
        ]
        local_y, dx, score = fit_shift(sample, offset, RADIUS)
        candidates.append((float(score), nominal_y, local_y, dx))
    score, base, dy, dx = max(candidates, key=lambda q: q[0])
    return {
        "nominal_y_px": base, "dy_px": dy + base, "dx_px": dx, "training_curvature_correlation": score,
        "search_boundary": bool(abs(dy) == RADIUS or abs(dx) == RADIUS),
    }


def depths(grid, y, x):
    row, col = (2 * pos - (CENTRAL_SIZE - 1) // 2 for pos in (y, x))
    if min(row, col) < 0 or max(row, col) + CENTRAL_SIZE > len(grid):
        raise ValueError("A frozen validation aperture exceeds a measured field")
    chip = grid[row:row + CENTRAL_SIZE, col:col + CENTRAL_SIZE]
    raw = fftconvolve(chip, KERNEL, mode="same")[INSET:-INSET, INSET:-INSET]
    identifiable = explicit_window(grid, row, col)
    return dict(zip(COMPONENTS, (raw, identifiable, raw - identifiable), strict=True))


def physical_scores(expected, available):
    diff = available - expected
    a, b = expected.ravel(), available.ravel()
    a, b = a - np.mean(a), b - np.mean(b)
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "depth_rmse_nm": float(np.sqrt(np.mean(diff**2))),
        "p95_error_nm": float(np.quantile(available, .95) - np.quantile(expected, .95)),
        "correlation": float(np.dot(a, b) / size) if size > 0 else None,
    }


def assess_pair(h1, z1, h2, z2, centers, info):
    c1, c2 = (curvature(a) for a in (h1, h2))
    a, b = on_common_grid((z1, z2), 10., COMMON_GRID)
    training, observations = [], []
    for index, (train, y) in enumerate(zip(STRIPS[::-1], TEST_ROWS, strict=True), 1):
        fitted = train_alignment(c1, c2, train, centers)
        dy, dx = fitted["dy_px"], fitted["dx_px"]
        tag = {**info, "fold": index}
        training.append({**tag, "trained_row_start": train.start, "trained_row_stop": train.stop, **fitted})
        methods = {
            "file_coordinates": (0, 0), "file_rows": (0, dx), "curvature_translation": (dy, dx),
            "displaced_y": (dy + (16 if index == 1 else -16), dx),
        }
        for x in COLUMNS:
            reference = depths(a, y, x)
            for name, (move_y, move_x) in methods.items():
                candidate = depths(b, y + move_y, x + move_x)
                for part in COMPONENTS:
                    observations.append({
                        **tag, "center_native_y": y, "center_native_x": x, "component": part, "model": name,
                        **physical_scores(reference[part], candidate[part]),
                    })
    return training, observations


def known_controls():
    rng = np.random.default_rng(809780)
    shape = gaussian_filter(rng.normal(size=(WIDTH, WIDTH)), (2.6, 1.6), mode="wrap")
    shape *= 3. / shape.std()
    y = np.arange(WIDTH)[:, None]
    line = 8 * np.sin(y / 3.1) + 5 * np.cos(y / 7.2)
    dy, dx = 6, -5
    first = shape + line
    shifted_ground = np.roll(shape, (dy, dx), axis=(0, 1))
    training, measurements = [], []
    for case, second in (
        ("surface_following", np.roll(first, (dy, dx), axis=(0, 1))),
        ("file_row_fixed", shifted_ground + line),
    ):
        fitted, evaluated = assess_pair(first, first, second, second, [0], {"case": case})
        training.extend(fitted)
        measurements.extend(evaluated)
    if any((r["dy_px"], r["dx_px"]) != (dy, dx) for r in training):
        raise ValueError("Curvature did not recover the known raster translation")
    scores = pd.DataFrame(measurements)
    row = scores[scores.component.eq("row_affine")].groupby(["case", "model"]).depth_rmse_nm.median()
    if row["surface_following", "curvature_translation"] >= row["surface_following", "file_rows"] or (
        row["file_row_fixed", "file_rows"] >= row["file_row_fixed", "curvature_translation"]
    ):
        raise ValueError("The controls did not separate terrain-following and file-row baselines")
    return pd.DataFrame(training), scores


def measurements(images, metadata):
    poses, results = [], []
    reference = images[REFERENCE]
    table = metadata.set_index("scan")
    for label, scan in COMPARISONS.items():
        target = images[scan]
        y = round(abs(table.loc[scan, "offset_y_um"] - table.loc[REFERENCE, "offset_y_um"]) * 1000 / NATIVE_PITCH)
        choices = [-y, y] if y else [0]
        for direction, i in (("FORWARD", 0), ("BACKWARD", 2)):
            tags = {"pair": label, "reference": REFERENCE, "target": scan, "direction": direction}
            fitted, readouts = assess_pair(reference[i], reference[i + 1], target[i], target[i + 1], choices, tags)
            poses.extend(fitted)
            results.extend(readouts)
    return pd.DataFrame(poses), pd.DataFrame(results)


def summarize(rows):
    grouping = ["pair", "component", "model"]
    summary = {}
    for keys, group in rows.groupby(grouping):
        summary["/".join(keys)] = {
            "n_technical_windows": len(group),
            "median_rmse_nm": float(group.depth_rmse_nm.median()),
            "median_absolute_p95_error_nm": float(group.p95_error_nm.abs().median()),
            "median_correlation": float(group.correlation.median()) if group.correlation.notna().any() else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest, sources, hashes = verified_inputs(args.prepared, args.archive, args.previous)
    control_paths, control_readings = known_controls()
    print("Verified geometry-following and fixed-row simulation controls", flush=True)
    with ZipFile(args.archive) as archive:
        captured, metadata, minutes = recorded_headers(archive, manifest, sources)
    paths, rows = measurements(captured, metadata)
    for name, d in (
        ("revisit_source_headers", metadata), ("held_out_revisit_alignment", paths),
        ("held_out_revisit_depths", rows), ("known_revisit_alignment", control_paths),
        ("known_revisit_row_controls", control_readings),
    ):
        d.to_csv(args.output / f"{name}.csv", index=False)
    write_json(args.output / "results.json", {
        "archive_sha256": ARCHIVE_SHA256, **hashes, "n_original_acquisitions": len(metadata),
        "same_setting_minutes_between_acquisitions": minutes, "n_alignment_folds": len(paths),
        "n_control_rows": len(control_readings), "measured_contrasts": summarize(rows),
    })
    print("Completed independent-acquisition and co-located held-out depth comparisons", flush=True)


if __name__ == "__main__":
    main()
