"""Test fixed-coordinate transfer between the NIST long and short sweeps."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
from scipy.optimize import curve_fit

from interferometer_phase_transfer import save_table


CATALOG_SHA = "12ff91452142e5322f372741c3938924273c0e3afc36679b409157143b970a89"
DOI = "10.18434/mds2-3116"
BETA = 547.090 * 1.000422 / 2
STEP = 16
STARTS = np.arange(8, 968, STEP)
STOP = 968
MIN_MODULATION = 0.20
N_CENTERS = 500
AUDIT_CENTERS = (30, 95, 160, 225, 290, 355, 420, 485)
AUDIT_MAX_FREQUENCY_ERROR = 2e-6
LONG = ("Long Interferograms - 02-10-2023", 145, 557, 2100, "2023-02-10",
        (0, 69, 138, 208, 278, 348, 417, 487, 556))
SHORT = ("Short Interferograms - 03-15-2023", 65, 304, 977, "2023-03-16",
         (0, 38, 76, 114, 152, 190, 227, 265, 303))
SHIFT = (LONG[3] - SHORT[3]) / 2


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class NumericCache(pickle.Unpickler):
    """Read the numeric masked arrays in the pinned author caches."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.ma.core", "MaskedArray"): np.ma.MaskedArray,
            ("numpy.ma.core", "_mareconstruct"): np.ma.core._mareconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected object {module}.{name} in numeric cache")
        return allowed[module, name]


def open_scan(root, catalog, config):
    directory, label, count, n_frames, date, audit_indices = config
    records = [catalog[f"{directory}/Interferogram {label} {i:03d}.swlx"] for i in range(count)]
    in_catalog = {name for name in catalog if name.startswith(directory + "/") and name.endswith(".swlx")}
    if in_catalog != {record["filepath"] for record in records}:
        raise ValueError(f"Public cohort differs from the archived denominator in {directory}")
    cache = catalog[f"{directory}/frequencies15.pickle"]
    cache_path = root / cache["filepath"]
    if sha256(cache_path) != cache["checksum"]["hash"]:
        raise ValueError(f"SHA-256 discrepancy for {cache_path.name} in {directory}")
    with cache_path.open("rb") as handle:
        arrays = [NumericCache(handle).load() for _ in range(6)]
        if handle.read(1):
            raise ValueError("Unexpected contents following the numeric arrays")
    offsets, native_centers, period, residual, modulation, amplitude = (
        np.ma.asarray(array, dtype=float).filled(np.nan) for array in arrays
    )
    if offsets.shape != (count,) or native_centers.shape != (N_CENTERS,):
        raise ValueError(f"Unexpected scan or center count in {directory}")
    if any(array.shape != (count, 4, N_CENTERS) for array in (period, residual, modulation, amplitude)):
        raise ValueError(f"Local fit arrays do not match the original record count in {directory}")
    grid = native_centers + n_frames / 2
    if not np.allclose(grid, np.linspace(0, n_frames - 1, N_CENTERS), rtol=0, atol=1e-9):
        raise ValueError(f"Unexpected sampling grid in {directory}")
    eligible = (np.isfinite(modulation) & (modulation >= MIN_MODULATION)
                & np.isfinite(period) & (period > 0) & np.isfinite(residual) & (residual > 0))
    audited = [audit_raw(root, records[i], i, n_frames, date, offsets[i], grid,
                         period[i], eligible[i]) for i in audit_indices]
    if any(a["timestamp"] >= b["timestamp"] for a, b in zip(audited[:-1], audited[1:], strict=True)):
        raise ValueError(f"Recorded times among the raw audit files disagree with file numbering in {directory}")
    if not any(record["refit_positions"] for record in audited):
        raise ValueError(f"No eligible fixed positions for an optical cache audit in {directory}")
    fits = eligible.sum(axis=1)
    denominator = np.maximum(fits, 1)
    frequency = np.divide(2, period, out=np.zeros_like(period), where=eligible).sum(axis=1) / denominator
    sigma = np.where(eligible, residual, 0).sum(axis=1) / denominator
    weight = np.divide(1, sigma ** 2, out=np.zeros_like(sigma), where=fits > 0)
    cohort = "long" if label == LONG[1] else "short"
    acquisition_rows = [
        {"cohort": cohort, "acquisition_index": i, "file": record["filepath"],
         "raw_sha256": record["checksum"]["hash"], "session_date": date,
         "coarse_stage_z_mm": offsets[i], "valid_patch_fits": int(eligible[i].sum()),
         "valid_centers": int((fits[i] > 0).sum()), "raw_audit": i in audit_indices}
        for i, record in enumerate(records)
    ]
    return grid, frequency, weight, audited, acquisition_rows, cache["checksum"]["hash"]


def fit_frequency(trace, center):
    index = np.arange(len(trace))
    use = abs(index - center) < 7.5
    x = index[use] - center
    y = trace[use]
    sigma = 1 / np.cos(np.linspace(-np.pi / 2, np.pi / 2, len(x) + 2)[1:-1]) ** 2

    def wave(x, period, phase, amplitude, background, slope=0):
        return amplitude * np.cos(4 * np.pi * x / period + phase) * (1 + slope * x) + background

    p0 = (3.844 * 2, 0, np.ptp(y) / 2, y.mean())
    try:
        seed, _ = curve_fit(wave, x, y, p0=p0, sigma=sigma)
    except RuntimeError:
        seed, _ = curve_fit(wave, x, y, p0=(p0[0], np.pi / 2, *p0[2:]), sigma=sigma)
    try:
        params, _ = curve_fit(wave, x, y, p0=(*seed, 0), sigma=sigma)
    except RuntimeError:
        params = seed
    return 2 / params[0]


def audit_raw(root, record, ordinal, n_frames, date, cached_z, grid, period, eligible):
    path = root / record["filepath"]
    if sha256(path) != record["checksum"]["hash"]:
        raise ValueError(f"SHA-256 discrepancy for {path}")
    with h5py.File(path, "r") as handle:
        acquisition = handle["Acquisition"]
        attributes = {key.split(".")[-1]: val[0] for key, val in acquisition["Attributes"].attrs.items()}
        expected = {"System Type": "Nexview NX2", "System Serial Number": "88067", "Acquisition Type": "RAM",
                    "Scan Device": "PZT", "Scan Direction": "Downward", "Scan Origin": "Center", "Scan Rate": "1X",
                    "AStopID": "Films-50X", "FStopID": "Max Open", "Source Mode": "Mono-Yellow"}
        for key, value in expected.items():
            if attributes[key] != value:
                raise ValueError(f"Unexpected {key} for {path}")
        frames = acquisition["FrameBuffer"]
        if frames.shape != (n_frames, 84, 84) or frames.attrs["Scan Direction"][0] != "TopDown":
            raise ValueError(f"Unexpected original frames or scan direction for {path}")
        # The authors flip the camera rows before forming four quadrant means.
        traces = frames[()][:, ::-1, :].reshape(n_frames, 2, 42, 2, 42).mean(axis=(2, 4)).reshape(n_frames, 4)
    stamp = attributes["Time Stamp"]
    local_time = datetime.fromtimestamp(int(stamp["time"]), timezone(timedelta(minutes=int(stamp["timezone"]))))
    if local_time.date().isoformat() != date or abs(attributes["Data Stage Z:Value"] - cached_z) > 1e-7:
        raise ValueError(f"Raw acquisition date or cached coarse-stage position disagrees for {path}")
    # Use the same centered coordinates as the published fit for audit reproducibility.
    differences = [abs(fit_frequency(traces[:, patch], grid[k]) - 2 / period[patch, k])
                   for patch in range(4) for k in AUDIT_CENTERS if eligible[patch, k]]
    if any(not np.isfinite(diff) or diff > AUDIT_MAX_FREQUENCY_ERROR for diff in differences):
        raise ValueError(f"Published cache is not reproduced on fixed strong-contrast positions in {path.name}: {differences}")
    return {"file": record["filepath"], "ordinal": ordinal, "raw_sha256": record["checksum"]["hash"],
            "timestamp": local_time.isoformat(), "serial": attributes["System Serial Number"], "frame_count": n_frames,
            "scan_length_setting": attributes["Scan Length"], "scan_origin": attributes["Scan Origin"],
            "scan_direction": attributes["Scan Direction"], "increment_nm": attributes["Scan Increment:Value"] * 1e9,
            "coarse_z_mm": cached_z, "x_mm": attributes["Data Stage X:Value"], "y_mm": attributes["Data Stage Y:Value"],
            "refit_positions": len(differences), "largest_frequency_error_cycles_per_frame": max(differences, default=None)}


def aggregate(frequency, weights, rows):
    f = frequency[rows]
    w = weights[rows]
    total = w.sum(axis=0)
    return np.divide((f * w).sum(axis=0), total, out=np.full(len(total), np.nan), where=total > 0)


def integral(grid, f, left, right):
    if left < grid[0] or right > grid[-1]:
        raise ValueError("Prediction would extrapolate beyond an observed scan")
    x = np.r_[left, grid[(grid > left) & (grid < right)], right]
    return float(BETA * np.trapezoid(np.interp(x, grid, f), x))


def displacements(grid, f, shift=0):
    return np.array([integral(grid, f, s + shift, s + shift + STEP) for s in STARTS])


def predictions(grid, f, shift=SHIFT):
    linear = integral(grid, f, STARTS[0] + shift, STOP + shift) / len(STARTS)
    return {"start": displacements(grid, f), "stage": displacements(grid, f, shift),
            "linear": np.full(len(STARTS), linear)}


def metrics(pred, target):
    use = np.isfinite(target) & np.logical_and.reduce([np.isfinite(v) for v in pred.values()])
    out = {"n_scored_intervals": int(use.sum()), "n_planned_intervals": len(use)}
    for name, prediction in pred.items():
        error = prediction[use] - target[use]
        out.update({f"{name}_{key}_nm": float(value(error)) if len(error) else None for key, value in (
            ("rmse", lambda x: np.sqrt(np.mean(x ** 2))), ("mean_signed_error", np.mean),
            ("max_abs_error", lambda x: np.max(np.abs(x))),
        )})
    return out


def finite(value):
    return float(value) if np.isfinite(value) else None


def known_control():
    grid = np.linspace(0, LONG[3] - 1, N_CENTERS)
    slope = 1.0e-6
    synthetic = 0.26 + slope * grid
    values = predictions(grid, synthetic)
    expected = BETA * STEP * (0.26 + slope * (STARTS + STEP / 2))
    if not np.allclose(values["start"], expected, rtol=0, atol=1e-10):
        raise ValueError("Integration or descent convention does not match the known case")
    shift_size = BETA * STEP * slope * SHIFT
    if not np.allclose(values["stage"] - values["start"], shift_size, rtol=0, atol=1e-10):
        raise ValueError("Incorrect stage coordinate transformation")
    for generating_model, other in (("start", "stage"), ("stage", "start")):
        score = metrics(values, values[generating_model])
        if score[f"{generating_model}_rmse_nm"] != 0 or score[f"{other}_rmse_nm"] <= 0:
            raise ValueError("The competing model is not separated in a known synthetic case")
    flat = predictions(grid, np.full(len(grid), 0.26))
    if not np.allclose(flat["start"], flat["stage"], rtol=0, atol=1e-10):
        raise ValueError("A linear scan should not separate the coordinate models")


def analyze(long_scan, short_scan):
    lx, lf, lw, *_ = long_scan
    sx, sf, sw, *_ = short_scan
    lfreq = aggregate(lf, lw, slice(None))
    sfreq = aggregate(sf, sw, slice(None))
    pred = predictions(lx, lfreq)
    target = displacements(sx, sfreq)
    lsplit = np.array_split(np.arange(len(lf)), 4)
    ssplit = np.array_split(np.arange(len(sf)), 4)
    short_blocks, long_blocks = [], []
    for i, (lheld, sheld) in enumerate(zip(lsplit, ssplit, strict=True), 1):
        sf_block = aggregate(sf, sw, sheld)
        short_blocks.append({"block": i, "first_record": int(sheld[0]), "last_record": int(sheld[-1]),
                             "n_records": len(sheld), **metrics(pred, displacements(sx, sf_block))})
        long_ref = aggregate(lf, lw, lheld)
        train = np.setdiff1d(np.arange(len(lf)), lheld)
        long_train = aggregate(lf, lw, train)
        repeat = {"block": i, "first_record": int(lheld[0]), "last_record": int(lheld[-1]), "n_records": len(lheld)}
        for name, offset in (("start", 0), ("stage", SHIFT)):
            within = metrics({name: displacements(lx, long_train, offset)}, displacements(lx, long_ref, offset))
            repeat[f"{name}_rmse_nm"] = within[f"{name}_rmse_nm"]
            repeat[f"{name}_n_scored_intervals"] = within["n_scored_intervals"]
        long_blocks.append(repeat)
    spatial = [{"quarter": i, "first_frame": int(STARTS[pos[0]]), "last_frame": int(STARTS[pos[-1]] + STEP),
                **metrics({k: v[pos] for k, v in pred.items()}, target[pos])}
               for i, pos in enumerate(np.array_split(np.arange(len(STARTS)), 4), 1)]
    sensitivity = [{"stage_shift_frames": shift, **metrics(predictions(lx, lfreq, shift), target)}
                   for shift in (SHIFT - 0.5, SHIFT + 0.5)]
    intervals = [{"first_short_frame": int(s), "last_short_frame": int(s + STEP),
                  "first_nominal_stage_frame": float(s + SHIFT), "target_nm": finite(target[i]),
                  **{name + "_predicted_nm": finite(v[i]) for name, v in pred.items()}}
                 for i, s in enumerate(STARTS)]
    summary = {"main": metrics(pred, target), "short_blocks": short_blocks, "long_within_session_folds": long_blocks,
               "spatial_quarters": spatial, "stage_shift_sensitivity": sensitivity}
    return summary, {"intervals.csv": intervals, "short_blocks.csv": short_blocks, "long_repeat.csv": long_blocks,
                     "spatial_quarters.csv": spatial, "stage_shift_sensitivity.csv": sensitivity}


def main():
    parser = argparse.ArgumentParser()
    for arg in ("inputs", "protocol", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    known_control()
    catalog_file = args.inputs / "records.json"
    if sha256(catalog_file) != CATALOG_SHA:
        raise ValueError("The NIST release catalog differs from the pinned version")
    content = json.loads(catalog_file.read_bytes())["ResultData"][0]
    if content["version"] != "1.0.1" or content["doi"] != "doi:" + DOI:
        raise ValueError("Unexpected version or dataset")
    catalog = {v["filepath"]: v for v in content["components"] if "filepath" in v}
    long_scan, short_scan = (open_scan(args.inputs, catalog, config) for config in (LONG, SHORT))
    result, tables = analyze(long_scan, short_scan)
    tables.update({"raw_audit.csv": long_scan[3] + short_scan[3], "acquisitions.csv": long_scan[4] + short_scan[4]})
    result.update({
        "source_doi": DOI, "source_version": content["version"], "catalog_sha256": CATALOG_SHA,
        "protocol_sha256": sha256(args.protocol), "long_cache_sha256": long_scan[5], "short_cache_sha256": short_scan[5],
        "long_sweeps_attempted": 600, "long_sweeps_published": LONG[2], "long_sweeps_unsaved": 600 - LONG[2],
        "short_sweeps_attempted": None, "short_sweeps_published": SHORT[2], "original_device_count": 1,
        "session_dates": [LONG[4], SHORT[4]], "nominal_stage_offset_frames": SHIFT, "optical_factor_nm": BETA,
        "raw_audit_files": len(tables["raw_audit.csv"]), "synthetic_controls_passed": True,
        "sha256_by_table": {name: save_table(args.output, name, rows) for name, rows in tables.items()},
    })
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Analyzed the 557 long and 304 short original acquisitions through author frequency caches.", flush=True)


if __name__ == "__main__":
    main()
