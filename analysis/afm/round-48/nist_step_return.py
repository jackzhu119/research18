"""Compare step-height readings on the NIST coarse-stage return visits."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid

from interferometer_phase_transfer import save_table
from nist_scan_transfer import BETA, CATALOG_SHA, LONG, aggregate, integral, open_scan, sha256


DOI = "10.18434/mds2-3116"
R46_EXPECTED = "811313b227ac16a1f261b34dc2c16c4899e65d027f91808889b82b91df97a488"
FIRST_FRAME, LAST_FRAME, TOTAL_FRAMES = 8, 2091, 2100
MOVE_NM, MATCH_NM, MIN_COVERAGE = 5000, 1000, 0.8
METHODS = ("raw", "linear", "nonlinear")
STANDARD_CONFIG = {
    23: ("23 um step - 07-05-2023", "2023-07-05", 26),
    50: ("50 um step - 06-07-2023", "2023-06-06", 20),
}


def surface(handle):
    group = handle["Data/Surface"]
    if len(group) != 1:
        raise ValueError("Expected one surface per original image")
    return next(iter(group.values()))


def inspect_header(path, expected_date):
    with h5py.File(path) as handle:
        attributes = next(obj.attrs for obj in handle["Attributes"].values()
                          if any(k.endswith(".Data Stage Z:Value") for k in obj.attrs))
        meta = {key.rsplit(".", 1)[-1]: v[0] for key, v in attributes.items()}
        expected = {"System Type": "Nexview NX2", "System Serial Number": "88067", "Scan Device": "PZT",
                    "Scan Direction": "Downward", "Scan Length": "145 um", "Scan Origin": "Center", "Scan Rate": "1X",
                    "Scan Increment:Unit": "Meters", "Data Stage Z:Unit": "MilliMeters"}
        if any(meta[key] != value for key, value in expected.items()):
            raise ValueError("Scan settings disagree with the archived full-range cohort")
        img = surface(handle)
        if img.shape != (1000, 1000) or img.attrs["Unit"][0] != "NanoMeters":
            raise ValueError("Surface grid or native units do not support the frozen ROI")
        pixel_size = [float(img.attrs[f"{axis} Converter"][0]["Parameters"][1]) * 1e6 for axis in ("X", "Y")]
        stamp = meta["Time Stamp"]
        local_zone = timezone(timedelta(minutes=int(stamp["timezone"])))
        timestamp = datetime.fromtimestamp(int(stamp["time"]), local_zone)
        if timestamp.date().isoformat() != expected_date:
            raise ValueError("Original timestamp is outside the registered measurement date")
        coarse = float(meta["Data Stage Z:Value"]) * 1e6
        x, y = (float(meta[f"Data Stage {axis}:Value"]) for axis in ("X", "Y"))
        increment = float(meta["Scan Increment:Value"]) * 1e9
        if not np.isfinite([coarse, x, y, increment, *pixel_size]).all() or increment <= 0 or min(pixel_size) <= 0:
            raise ValueError("Invalid stage or scale metadata")
    return {"time": timestamp.isoformat(), "coarse_nm": coarse, "stage_x_mm": x, "stage_y_mm": y,
            "increment_nm": increment, "pixel_x_um": pixel_size[0], "pixel_y_um": pixel_size[1]}


def read_headers(root, catalog, tag):
    directory, date, n_levels = STANDARD_CONFIG[tag]
    records = []
    for level in range(n_levels):
        for repeat in range(8):
            name = f"{directory}/{tag} um Linearity Test level{level:02d} repeat{repeat:02d}.datx"
            source = catalog[name]
            row = {"standard_um": tag, "level": level, "repeat": repeat, "file": name,
                   "raw_sha256": source["checksum"]["hash"], "time": None, "coarse_nm": None,
                   "stage_x_mm": None, "stage_y_mm": None, "increment_nm": None, "pixel_x_um": None,
                   "pixel_y_um": None, "status": "header_verified", "geometry_pair": None,
                   "coverage_low": None, "coverage_high": None, **{m + "_height_nm": None for m in METHODS},
                   "detail": ""}
            path = root / name
            try:
                if (path.stat().st_size != source["size"] or sha256(path) != source["checksum"]["hash"]):
                    raise ValueError("Original file fingerprint differs from the release")
                row.update(inspect_header(path, date))
            except (OSError, KeyError, StopIteration, ValueError) as error:
                row.update(status="unavailable_header", detail=str(error))
            records.append(row)
    expected = {name for name in catalog if name.startswith(directory + "/") and name.endswith(".datx")}
    if expected != {rec["file"] for rec in records}:
        raise ValueError(f"Published raw file set differs from the frozen denominator of {tag} µm")
    checked = [r for r in records if r["status"] == "header_verified"]
    if checked:
        reference = checked[0]
        lateral_keys = ("stage_x_mm", "stage_y_mm", "pixel_x_um", "pixel_y_um")
        for row in checked[1:]:
            if any(not np.isclose(row[k], reference[k], rtol=0, atol=1e-9) for k in lateral_keys):
                row.update(status="unavailable_header", detail="Lateral geometry differs from the first verified header")
    return records


def geometry(records):
    visits = []
    previous = None
    for level in sorted({r["level"] for r in records}):
        chosen = sorted((r for r in records if r["level"] == level and r["status"] == "header_verified"),
                        key=lambda r: datetime.fromisoformat(r["time"]))
        times = [datetime.fromisoformat(r["time"]).timestamp() for r in chosen]
        if any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
            raise ValueError(f"Two original repeats have the same timestamp at level {level}")
        center = float(np.median([r["coarse_nm"] for r in chosen])) if chosen else None
        direction = "unknown"
        if chosen and previous and previous["coarse_nm"] is not None:
            if times[0] <= previous["last_epoch"]:
                raise ValueError("Stage levels do not follow recorded chronological order")
            move = center - previous["coarse_nm"]
            if abs(move) >= MOVE_NM:
                direction = "up" if move > 0 else "down"
        visit = {"standard_um": records[0]["standard_um"], "level": level, "published_images": 8,
                 "header_count": len(chosen), "coarse_nm": center, "direction": direction,
                 "first_time": chosen[0]["time"] if chosen else None,
                 "last_time": chosen[-1]["time"] if chosen else None, "last_epoch": times[-1] if times else None,
                 "center_epoch": float(np.median(times)) if chosen else None, "pair": None}
        visits.append(visit)
        previous = visit
    candidates = [(a, b) for a in visits if a["direction"] == "down" for b in visits
                  if b["direction"] == "up" and abs(a["coarse_nm"] - b["coarse_nm"]) <= MATCH_NM]
    pairs = [(a, b) for a, b in candidates if sum(p is a or q is b for p, q in candidates) == 1]
    for i, (a, b) in enumerate(pairs, 1):
        a["pair"] = b["pair"] = i
    return visits, pairs


def set_up_roi(tag):
    columns = np.r_[100:400, 600:900] if tag == 23 else np.r_[50:280, 400:600, 720:950]
    top = columns >= 600 if tag == 23 else ((columns < 280) | (columns >= 720))
    x, y = np.meshgrid((columns - 499.5) / 500, (np.arange(200, 800) - 499.5) / 500)
    top = np.broadcast_to(top, x.shape)
    return columns, x, y, top


def contrast_weights(x, y, top):
    design = np.column_stack((np.ones(len(x)), x, y, top))
    direction = np.array([0, 0, 0, 1])
    weights = design @ np.linalg.solve(design.T @ design, direction)
    if not np.allclose(weights @ design, direction, rtol=0, atol=1e-10):
        raise ValueError("Step contrast does not satisfy the shared-plane model")
    return weights


def profile(grid, frequencies):
    if not np.isfinite(frequencies).all() or not np.all(frequencies > 0):
        raise ValueError("Long-scan frequency support is incomplete")
    cdf = cumulative_trapezoid(frequencies * BETA, grid, initial=0)
    rate_slope = np.diff(frequencies * BETA) / np.diff(grid)
    return grid, frequencies, cdf, rate_slope


def integrated_at(calibration, position):
    grid, f, cdf, slope = calibration
    i = np.searchsorted(grid, position, side="right") - 1
    if np.any((i < 0) | (i >= len(slope))):
        raise ValueError("Calibration query requires extrapolation")
    dx = position - grid[i]
    return cdf[i] + dx * (BETA * f[i] + 0.5 * slope[i] * dx)


def corrected(calibration, raw, d):
    q = TOTAL_FRAMES - 1 - raw / d
    return integrated_at(calibration, LAST_FRAME) - integrated_at(calibration, q)


def plateau_coverage(top, valid):
    return float(valid[~top].mean()), float(valid[top].mean())


def shift_bound(calibration, q_min, q_max, min_d, shift_nm, positive_weights):
    enlargement = shift_nm / min_d
    left, right = q_min - enlargement, q_max + enlargement
    if left < FIRST_FRAME or right > LAST_FRAME:
        return None
    grid, f, *_ = calibration
    points = np.r_[left, grid[(grid > left) & (grid < right)], right]
    slope_range = float(np.ptp(np.interp(points, grid, f)) * BETA / min_d)
    return slope_range * shift_nm * positive_weights


def score_pair(root, records, pair, roi, calibration, linear_increment):
    before, after = pair
    columns, x, y, top = roi
    result = {"standard_um": before["standard_um"], "pair": before["pair"],
              "down_level": before["level"], "up_level": after["level"], "down_head_count": before["header_count"],
              "up_head_count": after["header_count"], "up_minus_down_coarse_nm": after["coarse_nm"] - before["coarse_nm"],
              "return_delay_min": (after["center_epoch"] - before["center_epoch"]) / 60,
              "down_scored_images": 0, "up_scored_images": 0, "status": "awaiting_score",
              "common_low_fraction": None, "common_high_fraction": None,
              "q_min": None, "q_max": None, "max_cross_visit_coarse_nm": None, "positive_weight_sum": None,
              "position_mismatch_bound_nm": None,
              **{f"{m}_{v}_nm": None for m in METHODS for v in ("down", "up", "difference", "repeat_budget")}}
    chosen = []
    for r in records:
        if r["level"] not in (before["level"], after["level"]):
            continue
        r["geometry_pair"] = before["pair"]
        if r["status"] != "header_verified":
            continue
        with h5py.File(root / r["file"]) as handle:
            obj = surface(handle)
            values = obj[200:800, :][::-1, columns]
            valid = np.isfinite(values) & (values < obj.attrs["No Data"][0])
        q = TOTAL_FRAMES - 1 - values / r["increment_nm"]
        valid &= (q >= FIRST_FRAME) & (q <= LAST_FRAME)
        low, high = plateau_coverage(top, valid)
        r.update(coverage_low=low, coverage_high=high)
        if min(low, high) < MIN_COVERAGE:
            r["status"] = "low_roi_or_calibration_coverage"
        else:
            chosen.append((r, values, valid))
    down = [item for item in chosen if item[0]["level"] == before["level"]]
    up = [item for item in chosen if item[0]["level"] == after["level"]]
    if min(len(down), len(up)) < 2:
        result["status"] = "insufficient_direction_repeats"
        return result
    common = np.logical_and.reduce([valid for _, _, valid in chosen])
    result["common_low_fraction"], result["common_high_fraction"] = plateau_coverage(top, common)
    if min(result["common_low_fraction"], result["common_high_fraction"]) < MIN_COVERAGE:
        result["status"] = "insufficient_common_coverage"
        return result
    w = contrast_weights(x[common], y[common], top[common])
    min_q, max_q = float("inf"), float("-inf")
    for r, v, _ in chosen:
        raw = v[common]
        d = r["increment_nm"]
        q = TOTAL_FRAMES - 1 - raw / d
        min_q, max_q = min(min_q, float(q.min())), max(max_q, float(q.max()))
        raw_height = float(w @ raw)
        r.update(raw_height_nm=raw_height, linear_height_nm=raw_height * linear_increment / d,
                 nonlinear_height_nm=float(w @ corrected(calibration, raw, d)), status="scored")
    shift = max(abs(u[0]["coarse_nm"] - d[0]["coarse_nm"]) for u in up for d in down)
    min_d = min(r["increment_nm"] for r, _, _ in chosen)
    pos_weights = float(w[w > 0].sum())
    result.update(down_scored_images=len(down), up_scored_images=len(up), status="scored", q_min=min_q, q_max=max_q,
                  max_cross_visit_coarse_nm=shift, positive_weight_sum=pos_weights,
                  position_mismatch_bound_nm=shift_bound(calibration, min_q, max_q, min_d, shift, pos_weights))
    for method in METHODS:
        minus = np.array([entry[0][method + "_height_nm"] for entry in down])
        plus = np.array([entry[0][method + "_height_nm"] for entry in up])
        result[method + "_down_nm"] = float(minus.mean())
        result[method + "_up_nm"] = float(plus.mean())
        result[method + "_difference_nm"] = float(plus.mean() - minus.mean())
        result[method + "_repeat_budget_nm"] = float(np.sqrt(minus.var(ddof=1)/len(minus) + plus.var(ddof=1)/len(plus)))
    return result


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def summarize(tag, original, visits, pairs):
    valid = [r for r in pairs if r["status"] == "scored"]
    missing = sum(row["status"] == "unavailable_header" for row in original)
    s = {"standard_um": tag, "published_acquisitions": len(original), "published_visits": len(visits),
         "unavailable_acquisitions": missing, "geometry_pairs": len(pairs), "scored_pairs": len(valid),
         "scored_acquisitions": sum(row["status"] == "scored" for row in original)}
    if not valid:
        return s
    s.update(median_position_mismatch_range_nm=[min(abs(r["up_minus_down_coarse_nm"]) for r in valid),
                                                max(abs(r["up_minus_down_coarse_nm"]) for r in valid)],
             delay_range_min=[min(r["return_delay_min"] for r in valid), max(r["return_delay_min"] for r in valid)])
    for method in METHODS:
        differences = np.array([p[f"{method}_difference_nm"] for p in valid])
        pair_means = np.array([(p[f"{method}_down_nm"] + p[f"{method}_up_nm"]) / 2 for p in valid])
        budgets = np.array([p[f"{method}_repeat_budget_nm"] for p in valid])
        s[method] = {"return_rms_nm": rms(differences), "mean_signed_nm": float(differences.mean()),
                     "maximum_abs_nm": float(np.abs(differences).max()), "repeat_budget_rms_nm": rms(budgets),
                     "matched_pair_mean_sd_nm": float(pair_means.std(ddof=1)) if len(valid)>1 else None}
    linear, nonlinear = (np.array([p[m + "_difference_nm"] for p in valid]) for m in ("linear", "nonlinear"))
    bound = rms(nonlinear - linear)
    delta = rms(nonlinear) - rms(linear)
    if abs(delta) > bound + 1e-9:
        raise ValueError("Return improvement violates the contrast triangle bound")
    s.update(nonlinear_minus_linear_nm=delta, rms_delta_of_return_contrast_nm=bound,
             n_pairs_smaller_abs_after_nonlinearity=int((abs(nonlinear)<abs(linear)).sum()))
    if len(valid) > 1:
        jack = [rms(np.delete(nonlinear, i)) - rms(np.delete(linear, i)) for i in range(len(valid))]
        s["leave_one_pair_change_range_nm"] = [min(jack), max(jack)]
    shift_limits = [p["position_mismatch_bound_nm"] for p in valid if p["position_mismatch_bound_nm"] is not None]
    s.update(position_bound_pairs=len(shift_limits),
             maximum_position_mismatch_bound_nm=max(shift_limits,default=None),
             rms_position_mismatch_bound_nm=rms(shift_limits) if shift_limits else None)
    return s


def known_control():
    xx, yy = np.meshgrid([-2, -1, 1, 2], [-1, 0, 1])
    x, y, top = xx.ravel(), yy.ravel(), xx.ravel()>0
    raw = 70_000 - 900*x + 60*y + 23_000*top
    w = contrast_weights(x, y, top)
    assert np.isclose(w @ raw, 23_000) and np.isclose(w @ (raw + 500), 23_000)
    grid = np.linspace(0, 2099, 500)
    f = 0.26 + 1e-6*grid
    cal = profile(grid, f)
    d = 71.18
    constant = profile(grid,np.full(len(grid),0.26))
    assert np.isclose(w @ corrected(constant,raw,d), 23_000*BETA*0.26/d)
    q = TOTAL_FRAMES - 1 - raw/d
    delta = w @ (corrected(cal,raw+500,d)-corrected(cal,raw,d))
    assert abs(delta) <= shift_bound(cal,q.min(),q.max(),d,500,w[w>0].sum())+1e-9


def main():
    parser = argparse.ArgumentParser()
    for name in ("inputs", "r46_results", "protocol", "output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    known_control()
    if sha256(args.r46_results) != R46_EXPECTED or sha256(args.inputs/"records.json") != CATALOG_SHA:
        raise ValueError("Published catalog or frozen R46 result differs")
    r46 = json.loads(args.r46_results.read_bytes())
    source = json.loads((args.inputs/"records.json").read_bytes())["ResultData"][0]
    catalog = {row["filepath"]:row for row in source["components"] if "filepath" in row}
    x, f, w, _, _, cache_sha = open_scan(args.inputs, catalog, LONG)
    if cache_sha != r46["long_cache_sha256"]:
        raise ValueError("Frozen long-scan calibration data differs from the prior round")
    full = aggregate(f,w,slice(None))
    calibration = profile(x,full)
    linear_increment = integral(x,full,569.5,1529.5)/960
    all_records = {tag:read_headers(args.inputs,catalog,tag) for tag in STANDARD_CONFIG}
    planned = {tag:geometry(rows) for tag,rows in all_records.items()}
    visits = [row for group,_ in planned.values() for row in group]
    geometry_sha = save_table(args.output,"visits.csv",visits)
    complete, all_pairs = [], []
    for tag,(visit_rows,pairs) in planned.items():
        roi=set_up_roi(tag)
        rows=all_records[tag]
        scored_pairs=[score_pair(args.inputs,rows,pair,roi,calibration,linear_increment) for pair in pairs]
        for row in rows:
            if row["status"] == "header_verified":
                row["status"] = "unpaired_geometry" if row["geometry_pair"] is None else "pair_unscored"
        complete.append(summarize(tag,rows,visit_rows,scored_pairs))
        all_pairs += scored_pairs
    tables = {"acquisitions.csv":[row for rows in all_records.values() for row in rows],
              "calibration_curve.csv":[{"long_frame_from_top":float(q), "frequency_cycles_per_frame":float(v)}
                                       for q,v in zip(x,full,strict=True)]}
    if all_pairs:
        tables["pairs.csv"]=all_pairs
    checks={name:save_table(args.output,name,rows) for name,rows in tables.items()}
    checks["visits.csv"] = geometry_sha
    outcome = {"source_doi":DOI,"source_version":source["version"],"catalog_sha256":CATALOG_SHA,
               "protocol_sha256":sha256(args.protocol), "r46_sha256":R46_EXPECTED,"long_cache_sha256":cache_sha,
               "one_device":True,"n_artifact_sessions":2,"linear_increment_nm":linear_increment,
               "calibration_supported_frames_from_top":[FIRST_FRAME,LAST_FRAME],"known_control_passed":True,
               "standards":complete,"sha256_by_table":checks}
    (args.output/"results.json").write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Verified 368 acquisition slots and evaluated {sum(r['scored_pairs'] for r in complete)} matched position pairs.",flush=True)


if __name__ == "__main__":
    main()
