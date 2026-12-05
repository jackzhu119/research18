"""Compare the archived height channels on the omitted window component."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from common import write_json
from contact_feedback_integral import acquisition_header
from feedback_annular_relief import equal_area_effects
from feedback_aperture_relief import CORE, annular_views, frozen_sources, known_controls as aperture_controls, window_batch
from height_channel_transfer import calibrated_map, day_terms, load_real
from height_equal_area_relief import GRID
from height_phase_transfer_reference import verified_round
from height_sampling_replay import METRICS
from height_separate_acquisitions import on_common_grid
from prepare import ARCHIVE_SHA256


COMPONENTS = ("full", "wide", "omitted")


def inputs(prepared, raw, latest):
    r36, result = verified_round(latest, "round-36")
    manifest, source, baseline, _, _, hashes = frozen_sources(prepared, raw, latest.with_name("round-35"))
    if any(result[k] != value for k, value in hashes.items()) or len(source) != result["n_test_scans"]:
        raise ValueError("The original apertures or source pairs differ from round 36")
    r18, gain_results = verified_round(latest.with_name("round-18"), "round-18")
    scans = load_real(raw, prepared)
    if len(scans) != gain_results["n_scan_acquisitions"]:
        raise ValueError("The original height scale calibration cohort changed")
    dates = sorted(source.day.unique())
    cal = [q for q in scans if q.metadata["day"] not in dates]
    terms = day_terms(cal)
    table = pd.DataFrame([{"day": d, "weighted_relative_gain": float(q[1][0])} for d, q in terms.items()])
    gain = float(table.weighted_relative_gain.mean())
    return manifest, source, baseline, gain, table, len(cal), {
        "round_36_sha256": r36,
        "round_18_sha256": r18,
        "round_24_envelope_table_sha256": hashes["round_24_envelopes_sha256"],
        "round_36_aperture_table_sha256": hashlib.sha256((latest / "equal_area_aperture_comparisons.csv").read_bytes()).hexdigest(),
    }


def observed_components(views, batch):
    full = views[0][batch]
    wide = window_batch(views, batch)
    return {"full": full, "wide": wide, "omitted": full - wide}


def matched_depths(sensor, scaled_height):
    views = {
        "sensor": annular_views(sensor),
        "height": annular_views(scaled_height),
        "reflected": annular_views(scaled_height[::-1]),
    }
    shape = views["sensor"][0].shape[:2]
    outputs = {
        f"{component}_{channel}": {stat: np.empty(shape) for stat in METRICS}
        for channel in ("sensor", "height") for component in COMPONENTS
    }
    totals = {(part, model): np.zeros(2) for part in COMPONENTS for model in ("height", "reflected", "zero")}
    for start in range(0, shape[0], 4):
        region = slice(start, start + 4)
        actual, measured, reflected = (observed_components(views[key], region) for key in ("sensor", "height", "reflected"))
        for part in COMPONENTS:
            for key, q in (("sensor", actual), ("height", measured)):
                rec = outputs[f"{part}_{key}"]
                rec["annular_95_nm"][region] = np.quantile(q[part], .95, axis=(2, 3))
                rec["annular_max_nm"][region] = np.max(q[part], axis=(2, 3))
            for name, estimate in (("height", measured[part]), ("reflected", reflected[part]), ("zero", 0.)):
                delta = estimate - actual[part]
                totals[part, name] += (np.sum(delta), np.sum(delta**2))
    n = shape[0] * shape[1] * CORE**2
    errors = [
        {
            "component": part, "comparison": model, "window_center_observations": n,
            "bias_nm": float(bias / n), "rmse_nm": float(np.sqrt(power / n)),
        }
        for (part, model), (bias, power) in totals.items()
    ]
    return outputs, errors


def measure_fields(archive, manifest, source, gain):
    raw = {m["id"]: m for m in manifest["entries"] if m["kind"] == "map"}
    by_scan, errors, members = {}, [], []
    for item in source.to_dict(orient="records"):
        scan, field = item["scan"], item["field_um"]
        by_scan[scan] = []
        tags = {"scan": scan, "day": item["day"], "field_um": field, "leveling": item["height_leveling"]}
        for direction in ("forward", "backward"):
            height, sensor = (raw[item[f"{name}_{direction}_id"]] for name in ("height", "sensor"))
            if (
                acquisition_header(height) != acquisition_header(sensor) or sensor["x_um"] != field
                or sensor["date"] != item["day"] or sensor["direction"] != direction.upper()
                or height["direction"] != direction.upper() or sensor["width"] != 256 or sensor["height"] != 256
            ):
                raise ValueError(f"The dual-height raw headers differ for {scan} {direction}")
            h, z = (calibrated_map(archive, rec) for rec in (height, sensor))
            s_grid, h_grid = on_common_grid((z, gain * h), field, GRID[field])
            fields, outcomes = matched_depths(s_grid, h_grid)
            tags_direction = {**tags, "direction": direction.upper()}
            by_scan[scan].append(fields)
            errors.extend({**tags_direction, **q} for q in outcomes)
            members.append({**tags_direction, "height_id": height["id"], "sensor_id": sensor["id"]})
    return by_scan, pd.DataFrame(errors), pd.DataFrame(members)


def controls(previous):
    earlier = pd.read_csv(previous / "known_aperture_projection_controls.csv")
    pd.testing.assert_frame_equal(earlier, aperture_controls(), check_dtype=False, rtol=1e-7, atol=1e-9)
    coord = (np.arange(256) - 127.5) * 1000 / 256
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    surface = -31 * np.exp(-.5 * ((xx + 56) / 210)**2 - .5 * ((yy - 57) / 62)**2)
    row = 8 * np.cos((yy + 90) / 39) + (xx / 70) * np.sin(yy / 72)
    gain = .84
    recorded = surface + row
    cases = []
    for label, other in (("shared_row_component", recorded), ("sensor_only_row_component", surface)):
        g1, g2 = on_common_grid((recorded, gain * (other / gain)), 1, GRID[1])
        _, q = matched_depths(g1, g2)
        matches = {r["component"]: r["rmse_nm"] for r in q if r["comparison"] == "height"}
        if (
            matches["wide"] > 1e-8 or (label == "shared_row_component" and matches["omitted"] > 1e-8)
            or (label == "sensor_only_row_component" and matches["omitted"] < 1.)
        ):
            raise ValueError("The known differential row-baseline control did not reproduce")
        cases.extend({"case": label, **row} for row in q)
    return pd.DataFrame(cases)


def summarize_errors(errors):
    measured = errors.pivot(
        index=["scan", "day", "field_um", "direction", "component"], columns="comparison", values="rmse_nm",
    )
    measured["height_over_zero_nm"] = measured.zero - measured.height
    measured["height_over_reflected_nm"] = measured.reflected - measured.height
    per_scan = measured.groupby(level=["scan", "day", "field_um", "component"]).median().reset_index()
    return per_scan, {
        f"{day}/{component}": group[list(measured.columns)].median().to_dict()
        for (day, component), group in per_scan.groupby(["day", "component"])
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    m, source, frozen, gain, scale, count, hashes = inputs(args.prepared, args.archive, args.previous)
    known = controls(args.previous)
    print(f"Verified the old aperture and channel-specific controls, and froze the gain from {count} earlier-cohort scans", flush=True)
    with ZipFile(args.archive) as archive:
        fields, errors, members = measure_fields(archive, m, source, gain)
    effects = equal_area_effects(frozen, fields)
    old = pd.read_csv(args.previous / "equal_area_aperture_comparisons.csv")
    keys = ["site", "earlier_scan", "metric"]
    wide = effects[effects.model.eq("wide_sensor")].set_index(keys).sort_index()
    prior = old[old.model.eq("wide_sensor")].set_index(keys).sort_index()
    if not wide.index.equals(prior.index) or not np.allclose(wide.gap_nm, prior.gap_nm, rtol=0, atol=1e-9):
        raise ValueError("The archived Sensor wide-aperture endpoint did not reproduce")
    per_scan, diagnostic = summarize_errors(errors)
    tables = {
        "height_scale_outside_test_dates": scale, "verified_dual_height_sources": members,
        "dual_height_component_errors": errors, "dual_height_errors_by_scan": per_scan,
        "dual_height_nested_envelopes": effects, "known_row_baseline_controls": known,
    }
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    positive = effects[effects.metric.eq("annular_95_nm") & effects.original_gap_nm.gt(0)]
    write_json(args.output / "results.json", {
        "archive_sha256": ARCHIVE_SHA256, **hashes, "test_dates": sorted(source.day.unique()),
        "n_test_scans": len(source), "n_calibration_scans": count, "n_calibration_dates": len(scale),
        "height_to_sensor_gain": gain, "n_control_rows": len(known), "local_errors_by_date": diagnostic,
        "original_positive_gap_rows": positive.to_dict(orient="records"),
    })
    print("Completed co-located height channel and nested whole-field comparisons", flush=True)


if __name__ == "__main__":
    main()
