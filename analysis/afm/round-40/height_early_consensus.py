"""Compare matched early AFM scans on their frozen held-out locations."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from common import write_json
from feedback_annular_relief import INSET
from feedback_aperture_relief import CENTER_X, annular_views, window_batch
from height_nested_curvature import TEST, analytic_surface, centered_patch, maps_from_archive
from height_nested_curvature import verified_inputs as curvature_inputs
from height_phase_transfer_reference import verified_round
from height_row_revisit import physical_scores
from height_separate_acquisitions import PITCH_NM, RADIUS
from prepare import ARCHIVE_SHA256


MODELS = ("nominal", "curvature_translation")
COMPONENTS = ("full", "wide", "row_affine", "row_intercept", "row_slope")
ESTIMANDS = (
    "early_disagreement_nm", "late_vs_3_nm", "late_vs_5_nm", "late_excess_rmse_nm",
    "late_excess_p95_nm", "early_p95_disagreement_nm", "early_correlation",
)
ROW_KEYS = ["site", "target", "role", "direction", "fold", "model", "component"]


def verified_inputs(prepared, archive, previous):
    sha, output = verified_round(previous, "round-39")
    manifest, pairs, sources, _, hashes = curvature_inputs(prepared, archive, previous.with_name("round-38"))
    if any(output[key] != value for key, value in hashes.items()) or len(pairs) != output["n_nested_comparisons"]:
        raise ValueError("The frozen site and aperture provenance does not match")
    poses_file = previous / "nested_curvature_translations.csv"
    positions = pd.read_csv(poses_file)
    poses = positions[positions.model.isin(MODELS)]
    key = ROW_KEYS[:-1]
    expected = pairs[["site", "target", "role", "day"]].merge(
        pd.DataFrame([(direction, fold, mode) for direction in ("FORWARD", "BACKWARD") for fold in (1, 2)
                      for mode in MODELS], columns=["direction", "fold", "model"]),
        how="cross",
    )
    if (
        poses.duplicated(key).any() or len(poses) != len(expected)
        or not poses.set_index(key + ["day"]).sort_index().index.equals(expected.set_index(key + ["day"]).sort_index().index)
        or not poses[["dy_grid_px", "dx_grid_px"]].abs().le(RADIUS).all().all()
        or not poses.loc[poses.model.eq("nominal"), ["dy_grid_px", "dx_grid_px"]].eq(0).all().all()
        or not np.allclose(poses[["dy_nm", "dx_nm"]], poses[["dy_grid_px", "dx_grid_px"]] * PITCH_NM)
    ):
        raise ValueError("The frozen per-direction position rows do not match the protocol")
    endpoint_file = previous / "nested_curvature_depths.csv"
    depths = pd.read_csv(endpoint_file)
    dates = {m["id"]: m for m in manifest["entries"] if m["kind"] == "map"}
    for site, part in pairs[pairs.role.ne("different_5")].groupby("site"):
        if any(dates[p]["creation_time"] >= dates[site]["creation_time"] for p in part.target):
            raise ValueError(f"Earlier and later acquisitions are out of order for {site}")
    hashes = {
        "round_39_sha256": sha, "round_24_envelope_table_sha256": hashes["round_24_envelope_table_sha256"],
        "round_39_translation_table_sha256": hashlib.sha256(poses_file.read_bytes()).hexdigest(),
        "round_39_endpoint_table_sha256": hashlib.sha256(endpoint_file.read_bytes()).hexdigest(),
    }
    return manifest, sources, poses, depths, dates, hashes


def depth_parts(patch, fold):
    views = annular_views(patch)
    test = TEST[fold - 1]
    band = slice(test.start - INSET, test.stop - INSET)
    full = views[0][0, 0, band]
    wide = window_batch(views, slice(0, 1))[0, 0, band]
    level = np.broadcast_to(views[1][0, 0, band, None], full.shape)
    tilt = views[2][0, 0, band, None] * CENTER_X
    row = full - wide
    if not np.allclose(row, level + tilt, rtol=0, atol=1e-9):
        raise ValueError("The row-affine terms do not reassemble the known depth")
    return dict(zip(COMPONENTS, (full, wide, row, level, tilt), strict=True))


def triplet_readings(late, early3, early5, info):
    out = []
    for part in COMPONENTS:
        z, a, b = (item[part] for item in (late, early3, early5))
        repeat, a_change, b_change = (physical_scores(left, right)
                                      for left, right in ((a, b), (z, a), (z, b)))
        older = repeat["depth_rmse_nm"]
        near1, near2 = a_change["depth_rmse_nm"], b_change["depth_rmse_nm"]
        out.append({
            **info, "component": part, "n_technical_centers": z.size,
            "early_disagreement_nm": older, "late_vs_3_nm": near1, "late_vs_5_nm": near2,
            "late_excess_rmse_nm": min(near1, near2) - older,
            "late_excess_p95_nm": -max(a_change["p95_error_nm"], b_change["p95_error_nm"]),
            "early_p95_disagreement_nm": abs(repeat["p95_error_nm"]), "early_correlation": repeat["correlation"],
        })
    return out


def recomputed_nested(late, earlier, info):
    out = []
    for kind in ("full", "wide", "row_affine"):
        metrics = physical_scores(late[kind], earlier[kind])
        out.append({
            **info, "component": kind, "depth_rmse_nm": metrics["depth_rmse_nm"],
            "later_minus_earlier_p95_nm": -metrics["p95_error_nm"], "depth_correlation": metrics["correlation"],
        })
    return out


def evaluate_archive(maps, positions):
    keys = ["site", "day", "direction", "fold", "model"]
    actual, nominal_shams, previous = [], [], []
    for labels, fits in positions.groupby(keys):
        tag = dict(zip(keys, labels, strict=True))
        index = 1 if tag["direction"] == "FORWARD" else 3
        fold = tag["fold"]
        late = depth_parts(maps[tag["site"]][index], fold)
        mapped = {}
        for row in fits.itertuples():
            chip = centered_patch(maps[row.target][index], row.dy_grid_px, row.dx_grid_px)
            mapped[row.target] = depth_parts(chip, fold)
            previous.extend(recomputed_nested(late, mapped[row.target], {
                **tag, "target": row.target, "role": row.role,
            }))
        earlier3 = fits.loc[fits.role.eq("matched_3"), "target"].item()
        earlier5 = fits.loc[fits.role.eq("matched_5"), "target"].item()
        match3, match5 = mapped[earlier3], mapped[earlier5]
        compare = triplet_readings(late, match3, match5, {**tag, "early_3_id": earlier3, "early_5_id": earlier5})
        actual.extend(compare)
        for row in fits[fits.role.eq("different_5")].itertuples():
            sham = mapped[row.target]
            for item in compare:
                component = item["component"]
                error = physical_scores(match3[component], sham[component])
                nominal_shams.append({
                    **tag, "early_3_id": earlier3, "matched_5_id": earlier5, "control_5_id": row.target,
                    "component": component, "matched_rmse_nm": item["early_disagreement_nm"],
                    "control_rmse_nm": error["depth_rmse_nm"], "control_correlation": error["correlation"],
                    "matched_over_control_nm": error["depth_rmse_nm"] - item["early_disagreement_nm"],
                })
    return pd.DataFrame(actual), pd.DataFrame(nominal_shams), pd.DataFrame(previous)


def validate_previous(previous, observed):
    cols = ["depth_rmse_nm", "later_minus_earlier_p95_nm", "depth_correlation"]
    expected = previous[previous.model.isin(MODELS)].set_index(ROW_KEYS).sort_index()[cols]
    reread = observed.set_index(ROW_KEYS).sort_index()[cols]
    pd.testing.assert_frame_equal(expected, reread, rtol=1e-7, atol=1e-9, check_dtype=False)


def digital_controls():
    shared = analytic_surface(1, (0, 0), "clean")[1]
    y, x = np.indices(shared.shape, dtype=float)
    level = 12 * np.sin(y / 2.8)
    tilt = 0.8 * (x - (shared.shape[1] - 1) / 2) * np.cos(y / 3.5)
    expected_components = {"late_intercept": "row_intercept", "late_slope": "row_slope"}
    configurations = {
        "late_intercept": (shared + level, shared, shared), "late_slope": (shared + tilt, shared, shared),
        "early_only_change": (shared, shared + level, shared),
    }
    rows = []
    for case, maps in configurations.items():
        for fold in (1, 2):
            tested = triplet_readings(*(depth_parts(p, fold) for p in maps), {"case": case, "fold": fold})
            detail = {q["component"]: q for q in tested}
            if abs(detail["wide"]["late_excess_rmse_nm"]) > 1e-8:
                raise ValueError("A known affine row change altered the identifiable component")
            if case in expected_components:
                name = expected_components[case]
                other = "row_slope" if name == "row_intercept" else "row_intercept"
                if detail[name]["late_excess_rmse_nm"] <= 0.1 or detail[other]["late_excess_rmse_nm"] > 1e-8:
                    raise ValueError("The planted row term was not localized")
            elif detail["row_affine"]["late_excess_rmse_nm"] >= 0:
                raise ValueError("A single changed earlier view was mistaken for a later departure")
            rows.extend(tested)
    return pd.DataFrame(rows)


def summarize(data, controls):
    per_site = data.groupby(["site", "day", "model", "component"], as_index=False)[list(ESTIMANDS)].median()
    by_site = controls.groupby(["site", "day", "model", "component"], as_index=False).matched_over_control_nm.median()
    summary = {}
    for (model, part), group in per_site.groupby(["model", "component"]):
        spatial = by_site[by_site.model.eq(model) & by_site.component.eq(part)]
        summary[f"{model}/{part}"] = {
            "n_sites": len(group),
            "n_sites_late_more_different": int(group.late_excess_rmse_nm.gt(0).sum()),
            "n_sites_late_p95_above_both_earlier": int(group.late_excess_p95_nm.gt(0).sum()),
            "median_matched_over_different_center_nm": float(spatial.matched_over_control_nm.median()),
            **{name: float(group[name].median()) if group[name].notna().any() else None for name in ESTIMANDS},
        }
    return per_site, by_site, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest, sources, positions, reference, original, hashes = verified_inputs(args.prepared, args.archive, args.previous)
    known = digital_controls()
    print("Verified known intercept, slope and earlier-only change controls", flush=True)
    with ZipFile(args.archive) as archive:
        images, members = maps_from_archive(archive, manifest, sources)
    members["creation_time"] = [original[scan]["creation_time"] for scan in members.scan]
    data, comparison, check = evaluate_archive(images, positions)
    validate_previous(reference, check)
    print("Reproduced the complete frozen round 39 endpoint subset", flush=True)
    per_site, spatial, effects = summarize(data, comparison)
    tables = {
        "early_consensus_sources": members, "early_consensus_held_out": data,
        "early_consensus_different_center": comparison, "early_consensus_by_site": per_site,
        "early_consensus_spatial_controls_by_site": spatial, "known_early_consensus_controls": known,
    }
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    write_json(args.output / "results.json", {
        "archive_sha256": ARCHIVE_SHA256, **hashes,
        "n_source_scans": len(members), "n_test_sites": int(data.site.nunique()),
        "n_verified_previous_depth_rows": len(check), "n_control_rows": len(known),
        "test_dates": sorted(data.day.unique()), "triplet_comparisons": effects,
    })
    print("Completed earlier-to-earlier and later-to-earlier comparison on four original triplets", flush=True)


if __name__ == "__main__":
    main()
