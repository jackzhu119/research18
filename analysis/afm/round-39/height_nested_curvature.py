"""Validate curvature-only registration on the frozen nested AFM cohort."""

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
from feedback_annular_relief import INSET, KERNEL
from feedback_aperture_relief import explicit_window
from height_channel_transfer import DIRECTIONS, calibrated_map, source_groups
from height_equal_area_relief import GRID
from height_phase_transfer_reference import verified_round
from height_row_revisit import COMMON_GRID, REFERENCE, physical_scores, recorded_headers
from height_sampling_replay import verify_parent
from height_separate_acquisitions import PITCH_NM, RADIUS, on_common_grid
from height_third_acquisition import CENTRAL_SIZE
from prepare import ARCHIVE_SHA256
from scan_pilots import fit_shift


TRAIN = (slice(8, 14), slice(37, 43))
TEST = (slice(12, 16), slice(35, 39))
COLS = slice(12, 39)
MODES = ("nominal", "height_translation", "curvature_translation")
COMPONENTS = ("full", "wide", "row_affine")
REPEAT = "map_0057"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_inputs(prepared, archive, previous):
    r38, proof = verified_round(previous, "round-38")
    r36, recent = verified_round(previous.with_name("round-36"), "round-36")
    pinned = previous.with_name("round-24")
    same, sources, r24, envelope = verify_parent(pinned)
    if recent["round_24_sha256"] != r24 or recent["round_24_envelopes_sha256"] != envelope:
        raise ValueError("The original nested comparisons changed after review")
    manifest = json.loads((prepared / "manifest.json").read_text())
    with archive.open("rb") as f:
        raw_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if raw_sha != ARCHIVE_SHA256 or manifest["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("The pinned raw ZIP does not match")
    keys = ["site", "target", "role", "day"]
    detailed = pd.read_csv(pinned / "equal_area_relief_comparisons.csv")
    pairs = detailed[detailed.region.eq("full_measured_field")][keys].drop_duplicates()
    matched = pairs[pairs.role.ne("different_5")].set_index(keys).sort_index()
    if (
        not matched.index.equals(same[keys].drop_duplicates().set_index(keys).sort_index().index)
        or pairs.role.value_counts().to_dict() != {"different_5": 15, "matched_3": 4, "matched_5": 4}
        or (set(pairs.site) | set(pairs.target)) != set(sources.scan)
    ):
        raise ValueError("The fixed nested and different-center cohorts differ")
    r32 = previous.with_name("round-32")
    table = r32 / "contact_deflection_pairings.csv"
    if digest(table) != proof["round_32_original_pairings_sha256"]:
        raise ValueError("The verified technical-repeat sources changed")
    repeat_headers = pd.read_csv(table, keep_default_na=False).set_index("scan").loc[[REFERENCE, REPEAT, "map_0063"]]
    return manifest, pairs, sources, repeat_headers, {
        "round_38_sha256": r38, "round_36_sha256": r36, "round_24_sha256": r24,
        "round_24_envelope_table_sha256": envelope,
        "round_24_sources_sha256": digest(pinned / "equal_area_source_rasters.csv"),
        "round_38_repeat_source_sha256": digest(previous / "revisit_source_headers.csv"),
    }


def maps_from_archive(archive, manifest, sources):
    candidates = {g[0]["id"]: g for g in source_groups(x for x in manifest["entries"] if x["kind"] == "map")}
    maps, details = {}, []
    for row in sources.itertuples():
        group = candidates[row.scan]
        h, s, hb, sb = group
        if (
            (s["id"], sb["id"]) != (row.forward_sensor_id, row.backward_sensor_id)
            or row.day != h["date"] or row.size_um != h["x_um"] or h["height"] != 256 or h["width"] != 256
        ):
            raise ValueError(f"Original nested raster membership changed for {row.scan}")
        data = tuple(calibrated_map(archive, r) for r in group)
        maps[row.scan] = on_common_grid(data, row.size_um, GRID[row.size_um])
        details.append({
            "scan": row.scan, "day": row.day, "size_um": row.size_um, "leveling": h["leveling"],
            "height_forward_id": h["id"], "sensor_forward_id": s["id"],
            "height_backward_id": hb["id"], "sensor_backward_id": sb["id"],
        })
    return maps, pd.DataFrame(details)


def centered_patch(large, dy=0, dx=0):
    offset = (len(large) - CENTRAL_SIZE) // 2
    y, x = offset + dy, offset + dx
    if min(y, x) < 0 or max(y, x) + CENTRAL_SIZE > len(large):
        raise ValueError("Validation patch exceeds an observed field")
    return large[y:y + CENTRAL_SIZE, x:x + CENTRAL_SIZE]


def registration_data(height):
    z = gaussian_filter(height, 40 / PITCH_NM, truncate=3)
    derivative = np.zeros_like(z)
    derivative[:, 1:-1] = z[:, :-2] - 2 * z[:, 1:-1] + z[:, 2:]
    return z, derivative


def fitted_offset(template, field, rows):
    centered = (len(field) - CENTRAL_SIZE) // 2
    neighborhood = field[
        centered + rows.start - RADIUS:centered + rows.stop + RADIUS,
        centered + COLS.start - RADIUS:centered + COLS.stop + RADIUS,
    ]
    dy, dx, correlation = fit_shift(template[rows, COLS], neighborhood, RADIUS)
    return dy, dx, correlation


def component_depths(sensor, held):
    band = slice(held.start - INSET, held.stop - INSET)
    full = fftconvolve(sensor, KERNEL, mode="same")[INSET:-INSET, INSET:-INSET][band]
    wide = explicit_window(sensor, 0, 0)[band]
    return dict(zip(COMPONENTS, (full, wide, full - wide), strict=True))


def heldout_comparison(reference, previous, tags):
    ref_modes = registration_data(reference[0])
    target_modes = registration_data(previous[0])
    fits, depths = [], []
    for index, (train, test) in enumerate(zip(TRAIN[::-1], TEST, strict=True), 1):
        nominal = (0, 0, None)
        poses = [
            nominal, *(fitted_offset(a, b, train) for a, b in zip(ref_modes, target_modes, strict=True)),
        ]
        expected = component_depths(reference[1], test)
        for model, (dy, dx, quality) in zip(MODES, poses, strict=True):
            info = {**tags, "model": model, "fold": index}
            fits.append({
                **info, "dy_grid_px": dy, "dx_grid_px": dx, "dy_nm": dy * PITCH_NM, "dx_nm": dx * PITCH_NM,
                "training_correlation": quality, "search_boundary": bool(max(abs(dy), abs(dx)) == RADIUS),
            })
            candidate = component_depths(centered_patch(previous[1], dy, dx), test)
            for part in COMPONENTS:
                scores = physical_scores(expected[part], candidate[part])
                depths.append({
                    **info, "component": part, "n_technical_centers": expected[part].size,
                    "depth_rmse_nm": scores["depth_rmse_nm"],
                    "later_minus_earlier_p95_nm": -scores["p95_error_nm"],
                    "depth_correlation": scores["correlation"],
                })
    return fits, depths


def compare_scans(pairs, images):
    fits, depths = [], []
    for row in pairs.to_dict(orient="records"):
        first, second = images[row["site"]], images[row["target"]]
        for direction, i in zip(DIRECTIONS, (0, 2), strict=True):
            observations = heldout_comparison(first[i:i + 2], second[i:i + 2], {**row, "direction": direction})
            fits.extend(observations[0])
            depths.extend(observations[1])
    return pd.DataFrame(fits), pd.DataFrame(depths)


def technical_control(archive, manifest, source):
    data, meta, minutes = recorded_headers(archive, manifest, source)
    grids = {
        k: on_common_grid(data[k], 10., COMMON_GRID) for k in (REFERENCE, REPEAT)
    }
    reductions, locations = [], []
    for direction, i in zip(DIRECTIONS, (0, 2), strict=True):
        reference = tuple(centered_patch(a) for a in grids[REFERENCE][i:i + 2])
        target = grids[REPEAT][i:i + 2]
        fits, depths = heldout_comparison(reference, target, {
            "site": REFERENCE, "target": REPEAT, "role": "same_sampling_repeat",
            "day": meta.day.iloc[0], "direction": direction,
        })
        locations.extend(fits)
        reductions.extend(depths)
    return pd.DataFrame(locations), pd.DataFrame(reductions), meta, minutes


def analytic_surface(size, shift, case):
    x = (np.arange(256) - 127.5) * size * 1000 / 256
    yy, xx = np.meshgrid(x, x, indexing="ij")
    y = yy + shift[0] * PITCH_NM
    x = xx + shift[1] * PITCH_NM
    z = (
        6 * np.sin(x / 41 + y / 82) + 5 * np.cos(x / 53 - y / 63)
        + 4 * np.sin(x / 106 - y / 37) + 4 * np.cos(x / 34 + y / 141)
        - 18 * np.exp(-.5 * ((x + 135) / 198)**2 - .5 * ((y + 124) / 89)**2)
    )
    if case == "row_affine":
        z += 24 * np.cos(yy / 137) + (xx / 24) * np.sin(yy / 109)
    if case == "unrelated":
        z = 7 * np.cos(x / 82) * np.cos(y / 28) + 6 * np.sin((x + y) / 58)
    return on_common_grid((z, z), size, GRID[size])


def digital_controls():
    planted = (8, -7)
    earlier = analytic_surface(3, (0, 0), "clean")
    rows, poses = [], []
    for case in ("clean", "row_affine", "unrelated"):
        later = analytic_surface(1, planted, case)
        fits, scores = heldout_comparison(later, earlier, {"case": case})
        poses.extend(fits)
        rows.extend(scores)
    location, depth = pd.DataFrame(poses), pd.DataFrame(rows)
    q = location[location.model.eq("curvature_translation") & location.case.ne("unrelated")]
    known = depth[depth.model.eq("curvature_translation") & depth.case.ne("unrelated") & depth.component.eq("wide")]
    if not (
        (q.dy_grid_px.sub(planted[0]).abs() <= 3).all() and (q.dx_grid_px.sub(planted[1]).abs() <= 3).all()
        and (known.depth_correlation >= .75).all()
    ):
        raise ValueError(f"Curvature transfer did not recover the known physical shift\n{q}\n{known}")
    return location, depth


def summary(data):
    keys = ["site", "target", "role", "day", "model", "component"]
    readouts = ["depth_rmse_nm", "later_minus_earlier_p95_nm", "depth_correlation"]
    groups = data.groupby(keys, as_index=False)[readouts].median()
    report = {}
    for (role, model, part), rows in groups.groupby(["role", "model", "component"]):
        site = rows.groupby("site")[readouts].median()
        report[f"{role}/{model}/{part}"] = {
            "n_archived_pairs": len(rows), "n_sites": len(site),
            **{name: float(site[name].median()) if site[name].notna().any() else None for name in readouts},
        }
    return groups, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest, pairs, sources, repeat_header, hashes = verified_inputs(args.prepared, args.archive, args.prior)
    simulated_locations, simulated_depths = digital_controls()
    print("Verified the planned curvature simulation with and without affine row contamination", flush=True)
    with ZipFile(args.archive) as archive:
        fields, members = maps_from_archive(archive, manifest, sources)
        repeat_locations, repeat_depths, repeat_members, minutes = technical_control(archive, manifest, repeat_header)
    poses, depths = compare_scans(pairs, fields)
    by_pair, effects = summary(depths)
    _, repeat = summary(repeat_depths)
    outputs = {
        "nested_curvature_sources": members, "nested_curvature_translations": poses, "nested_curvature_depths": depths,
        "nested_curvature_effects_by_pair": by_pair, "measured_repeat_translations": repeat_locations,
        "measured_repeat_depths": repeat_depths, "measured_repeat_source_headers": repeat_members,
        "known_nested_curvature_translations": simulated_locations, "known_nested_curvature_depths": simulated_depths,
    }
    for name, d in outputs.items():
        d.to_csv(args.output / f"{name}.csv", index=False)
    write_json(args.output / "results.json", {
        "archive_sha256": ARCHIVE_SHA256, **hashes, "n_nested_source_scans": len(members),
        "n_nested_comparisons": len(pairs), "n_original_nested_sites": int(pairs.site.nunique()),
        "n_matched_targets": int(pairs.role.ne("different_5").sum()), "n_different_center_controls": int(pairs.role.eq("different_5").sum()),
        "n_digital_control_depth_rows": len(simulated_depths),
        "measured_repeat_minutes_between_acquisitions": minutes, "measured_repeat": repeat, "nested_effects": effects,
    })
    print(f"Completed the 23 frozen nested contrasts, measured repeat and held-out physical endpoints", flush=True)


if __name__ == "__main__":
    main()
