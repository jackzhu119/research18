"""Freeze directional power tests before evaluating new AFM instruments."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np
from scipy.fft import rfft

from read_pairs import read_pairs

HERE = Path(__file__).resolve().parent
INDEX_SHA256 = "2aec23d0be3ed845333f6254af94a2e99e0adcdac4dfd1c47cbce23965192ab9"
MODELS = ("balanced", "train_constant", "test_constant", "test_affine", "per_bin")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def power(array_nm, dx_nm):
    edges = np.diff(array_nm, axis=-1) / dx_nm
    edges -= edges.mean(axis=-1, keepdims=True)
    padded_length = 2 * edges.shape[-1] + 1
    amplitudes = rfft(edges, n=padded_length, norm="ortho", axis=-1)
    density = np.abs(amplitudes)**2
    density[:, 1:] *= 2
    np.testing.assert_allclose(
        density.sum(axis=-1), (edges**2).sum(axis=-1), rtol=1e-10, atol=1e-12
    )
    return density


def fraction(p, q):
    weights = p + q
    return np.divide(p, weights, out=np.full_like(p, 0.5), where=weights > 0)


def scalar_balance(p, q):
    total = float((p + q).sum())
    return float(p.sum() / total) if total else 0.5


def score(calibration, evaluation):
    p_cal, q_cal = calibration
    p_test, q_test = evaluation
    weights = p_test + q_test
    target = fraction(p_test, q_test)
    total = float(weights.sum())
    scalar = scalar_balance(p_test, q_test)
    frequency_sq = np.linspace(0, 1, len(weights))**2
    regressor = np.stack((np.ones_like(frequency_sq), frequency_sq), axis=1)
    root_weight = np.sqrt(weights)
    coef = np.linalg.lstsq(
        regressor * root_weight[:, None], target * root_weight, rcond=None
    )[0]
    affine = coef[0] + coef[1] * frequency_sq
    model = (0.5, scalar_balance(p_cal, q_cal), scalar, affine, fraction(p_cal, q_cal))
    scores = {
        key: float(np.sum(weights * (target - pred)**2))
        for key, pred in zip(MODELS, model, strict=True)
    }
    assert scores["test_affine"] <= scores["test_constant"] + 1e-12 * max(1, total)
    assert scores["test_constant"] <= scores["train_constant"] + 1e-12 * max(1, total)
    return {"weight": total, **scores}


def envelope(forward, reverse, edges):
    ef = float(forward.sum())
    er = float(reverse.sum())
    overlap = float(np.sqrt(forward * reverse).sum())
    assert overlap <= np.sqrt(ef * er) + 1e-12 * max(1, ef, er)
    discrepancy = np.sum((np.sqrt(forward) - np.sqrt(reverse))**2)
    bound = max(0.0, 1 - overlap**2 / (ef * er)) if ef * er else None
    return dict(
        trace_rms_slope=float(np.sqrt(ef / edges)),
        retrace_rms_slope=float(np.sqrt(er / edges)),
        unavoidable_rms_at_unit_gain=float(np.sqrt(discrepancy / edges)),
        relative_squared_residual_after_gain=bound,
        mean_rms_slope_ceiling=float(np.sqrt((ef + er + 2 * overlap) / (4 * edges))),
        arithmetic_mean_minimum_fractional_energy_loss=float(discrepancy / (2 * (ef + er))) if ef + er else 0.0,
    )


def controls():
    profile = np.zeros((4, 32))
    profile[:, 7:16] = [1, 2, 4, 2, 0, -1, 2, -1, 1]
    x = power(profile, 1.0).sum(axis=0)
    x2 = power(np.roll(profile, 3, axis=-1), 1.0).sum(axis=0)
    np.testing.assert_allclose(x, x2, rtol=1e-12, atol=1e-13)
    shifted = envelope(x, x2, 124)
    assert shifted["unavoidable_rms_at_unit_gain"] < 1e-14
    uniform = envelope(x, x2 * 4, 124)
    assert uniform["relative_squared_residual_after_gain"] < 1e-14
    np.testing.assert_allclose(uniform["unavoidable_rms_at_unit_gain"], uniform["trace_rms_slope"])
    p = np.array([4., 1., 4.])
    q = np.array([1., 4., 1.])
    repeated = score((p, q), (p, q))
    flipped = score((q, p), (p, q))
    shape = envelope(p, q, 3)
    np.testing.assert_allclose(repeated["test_constant"] / repeated["weight"], 0.08)
    np.testing.assert_allclose(shape["relative_squared_residual_after_gain"], 1 / 3)
    assert repeated["per_bin"] < repeated["test_affine"] and flipped["per_bin"] > flipped["test_constant"]
    np.testing.assert_allclose(flipped["per_bin"] / flipped["weight"], 0.36)
    same_blur = envelope(x / 4, x / 4, 124)
    np.testing.assert_allclose(same_blur["mean_rms_slope_ceiling"], shifted["trace_rms_slope"] / 2)
    assert same_blur["unavoidable_rms_at_unit_gain"] == 0
    zero = score((np.zeros_like(p), np.zeros_like(q)), (np.zeros_like(p), np.zeros_like(q)))
    assert all(value == 0 for value in zero.values())
    return dict(
        translation_invariance=shifted, scalar_gain=uniform,
        spectral_shape=shape, matched_spectral_scores=repeated,
        nonstationary_scores=flipped, common_attenuation=same_blur, zero=zero,
    )


def summarize(rows):
    output = {}
    groups = defaultdict(list)
    for item in rows:
        groups[(item["specimen"], item["channel"])].append(item)
    for (specimen, channel), group in sorted(groups.items()):
        summary = dict(submission=group[0]["submission"], files=len(group))
        for key in [
            *MODELS, "gain_test_constant", "gain_test_affine", "trace_rms_slope",
            "retrace_rms_slope", "unavoidable_rms_at_unit_gain",
            "relative_squared_residual_after_gain", "mean_rms_slope_ceiling",
            "arithmetic_mean_minimum_fractional_energy_loss",
        ]:
            values = [r[key] for r in group if r[key] is not None]
            summary[key + "_median"] = float(np.median(values)) if values else None
            if key.startswith("gain_"):
                summary[key + "_range"] = [float(min(values)), float(max(values))]
                summary[key + "_wins"] = sum(value > 0 for value in values)
                summary[key + "_ties"] = sum(value == 0 for value in values)
        output[specimen + "_" + channel] = summary
    return output


def scan(record, mirror, spectra):
    item = mirror / str(record["id"])
    payload = item.read_bytes()
    if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("Data size or SHA-256 mismatch for public id " + str(record["id"]))
    pairs, dx_nm = read_pairs(payload, record)
    folds = []
    scans = []
    for channel, directions in pairs.items():
        trace, retrace = (power(directions[sign], dx_nm) for sign in (0, 1))
        midpoint = len(trace) // 2
        halves = tuple((trace[part].sum(axis=0), retrace[part].sum(axis=0))
                       for part in (slice(None, midpoint), slice(midpoint, None)))
        header = dict(id=record["id"], specimen=record["specimen"],
                      submission=record["submission"], channel=channel)
        results = [score(halves[1-half], halves[half]) for half in (0, 1)]
        for half, ((p, q), loss) in enumerate(zip(halves, results, strict=True)):
            folds.append({**header, "test_half": half, **loss})
            for k, (power_f, power_r) in enumerate(zip(p, q, strict=True)):
                spectra.writerow((record["id"], channel, half, k, power_f, power_r))
        energy = sum(s["weight"] for s in results)
        risks = {key: sum(s[key] for s in results) / energy if energy else 0.0 for key in MODELS}
        full = envelope(trace.sum(axis=0), retrace.sum(axis=0), record["y"] * (record["x"] - 1))
        scans.append(dict(
            **header, **risks, dx_nm=dx_nm, energy=energy,
            gain_test_constant=risks["test_constant"]-risks["per_bin"],
            gain_test_affine=risks["test_affine"]-risks["per_bin"],
            **full,
        ))
    return folds, scans


def run(mirror, output):
    signal.alarm(120)
    start = time.monotonic()
    index = HERE / "public_index.json"
    assert digest(index) == INDEX_SHA256
    records = json.loads(index.read_text())
    assert len(records) == len({row["sha256"] for row in records}) == 39
    output.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "protocol.md", output / "protocol.md")
    checks = controls()
    folds, scans = [], []
    with (output / "spectra.csv").open("w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(("id", "channel", "half", "k", "trace_power", "retrace_power"))
        for number, rec in enumerate(records, 1):
            half_rows, file_rows = scan(rec, mirror, table)
            folds.extend(half_rows)
            scans.extend(file_rows)
            handle.flush()
            json_write(output / "checkpoint.json", dict(files=number, id=rec["id"], file_scores=len(scans)))
    assert len(scans) == 78 and len(folds) == 156
    csv_write(output / "scans.csv", scans)
    csv_write(output / "folds.csv", folds)
    groups = summarize(scans)
    files = ("checkpoint.json", "scans.csv", "folds.csv", "spectra.csv")
    json_write(output / "results.json", dict(
        controls=checks, index_sha256=INDEX_SHA256, protocol_sha256=digest(output / "protocol.md"),
        code_sha256={file: digest(HERE / file) for file in (
            "directional_slope_spectra.py", "read_pairs.py"
        )},
        proof_files_sha256={file: digest(output / file) for file in files},
        files=len(records), unique_specimens=4, instruments=2, channel_pairs=len(scans),
        new_acquisitions=0, test_halves=len(folds), row_pairs=sum(rec["y"] for rec in records),
        spectrum_rows=sum(4*rec["x"] for rec in records), groups=groups,
        primary_prediction_met=all(groups[key]["gain_test_constant_median"] > 0 for key in groups if key.endswith("_sensor")),
        elapsed_s=time.monotonic() - start,
    ))
    signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("public_mirror", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.public_mirror, args.output)
