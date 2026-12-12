"""Rebuild R137 scores from deposited bytes with a full complex Fourier basis."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len

from binary_check import inputs, rd, rows

HERE = Path(__file__).resolve().parent
PIN = "43d530585a08709fccb9468377137f8be0f6e87dfd8c4182e062c0bb13923f8f"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(saved, calculated, label):
    np.testing.assert_allclose(
        float(saved), calculated, rtol=1e-8, atol=5e-10, err_msg=str(label)
    )


def centered_edges(values):
    return values[:, 1:] - values[:, :-1] - (values[:, -1:] - values[:, :1]) / (values.shape[1] - 1)


def spectrum(forward, reverse):
    length = 2 * forward.shape[1] + 1
    first = np.fft.fft(forward, n=length)
    second = np.fft.fft(reverse, n=length)
    return (first.conjugate() * second) / length


def grid_extrema(bins, angle):
    length = bins.shape[-1]
    size = next_fast_len(64 * length, real=True)
    split = (length + 1) // 2
    samples = np.zeros((*bins.shape[:-1], size), dtype=complex)
    samples[..., :split] = bins[..., :split]
    samples[..., -(length // 2):] = bins[..., split:]
    sampled = np.fft.ifft(samples, norm="forward").real
    ids = sampled.argmax(axis=-1)
    peak = sampled.max(axis=-1)
    displacement = (ids - size * (ids > size / 2)) * length / size
    # Verify that the grid maximum corresponds to a realizable translation.
    dot = (bins * np.exp(1j * displacement[..., None] * angle)).real.sum(axis=-1)
    np.testing.assert_allclose(dot, peak, rtol=1e-8, atol=5e-10)
    smooth_bound = np.sum(abs(bins) * angle**2, axis=-1) * (length / size)**2 / 8
    return displacement, peak, np.minimum(peak + smooth_bound, abs(bins).sum(axis=-1)), size


def evaluate_half(cal, test, energy, angle):
    cal_sum, test_sum = cal.sum(axis=0), test.sum(axis=0)
    phases = np.exp(-1j * np.angle(cal_sum))
    selected, _, _, _ = grid_extrema(cal_sum, angle)
    test_selected, grid_value, grid_bound, grid_size = grid_extrema(test_sum, angle)
    rows_lower, rows_upper = 0.0, 0.0
    for index in range(0, len(test), 16):
        _, lower, upper, _ = grid_extrema(test[index:index + 16], angle)
        rows_lower += lower.sum()
        rows_upper += upper.sum()
    # All displacements denote coordinates in the stored physical x direction.
    scores = {
        "zero": test_sum.real.sum(),
        "fixed": (test_sum * np.exp(-2j * angle)).real.sum(),
        "reverse": (test_sum * np.exp(2j * angle)).real.sum(),
        "trainshift": (test_sum * np.exp(1j * angle * selected)).real.sum(),
        "phase": (test_sum * phases).real.sum(),
        "shared_grid": grid_value,
        "shared_upper": grid_bound,
        "row_grid": rows_lower,
        "row_upper": rows_upper,
        "ceiling": abs(test_sum).sum(),
        "cap": energy / 2,
    }
    assert scores["phase"] <= scores["ceiling"] + 1e-10 * max(1, energy)
    assert scores["row_upper"] <= scores["cap"] + 1e-10 * max(1, energy)
    return scores, selected, test_selected, grid_size


def compare_controls(controls):
    # Known shift of a compact, zero-mean sequence has its maximum at +3.
    a = np.zeros((4, 48))
    a[:, 9:13] = [1, -1, 2, -2]
    b = np.roll(a, 3, axis=-1)
    bins = spectrum(a, b)
    angle = 2 * np.pi * np.fft.fftfreq(bins.shape[1])
    compare((bins * np.exp(3j * angle)).real.sum(), 40, "known shift")
    compare(controls["pure_delay"], grid_extrema(bins.sum(axis=0), angle)[0], "shift grid")
    compare(controls["phase"], abs(bins.sum(axis=0)).sum(), "pure-delay phase")
    compare(controls["zero"], 0, "zero")
    # C=4(±1) at frequencies ±1 and ±2. Optimize 8(1+t−2t²).
    tone = np.zeros((4, 17), dtype=complex)
    tone[:, [1, -1, 2, -2]] = [1, 1, -1, -1]
    result, _, _, _ = evaluate_half(tone, tone, 32.0, 2 * np.pi * np.fft.fftfreq(17))
    for key, val in result.items():
        compare(controls["two_tone"][key], val, key)
    assert result["shared_grid"] <= 9.0 <= result["shared_upper"] < result["phase"]


def check_summary(recorded, scans):
    assert int(recorded["files"]) == len(scans)
    for key, value in recorded.items():
        if key.endswith("_median"):
            compare(value, np.median([s[key[:-7]] for s in scans]), key)
        if key.endswith("_positive"):
            assert int(value) == sum(s[key[:-9]] > 0 for s in scans)
        if key.endswith("_zero"):
            assert int(value) == sum(s[key[:-5]] == 0 for s in scans)
        if key.endswith("_min_abs"):
            compare(value, min(abs(s[key[:-8]]) for s in scans), key)


def run(directory, mirror):
    result = rd(directory / "results.json")
    assert PIN == sha(directory / "results.json")
    if (directory / "status.json").is_file():
        receipt = rd(directory / "status.json")
        assert receipt["state"] == "completed" and receipt["result_sha256"] == PIN
    for filename, key in (
        ("public_index.json", "index"),
        ("protocol.md", "protocol"),
        ("slope_phase_envelope.py", "program"),
        ("phase_model.py", "model"),
    ):
        assert sha(HERE / filename) == result[key + "_sha256"]
    assert sha(directory / "protocol.md") == result["protocol_sha256"]
    registry = rd(HERE / "public_index.json")
    assert len({rec["sha256"] for rec in registry}) == len(registry) == 73
    scans = {int(s["id"]): s for s in rows(directory / "scans.csv")}
    folds = {(int(f["id"]), int(f["test_half"])): f for f in rows(directory / "folds.csv")}
    assert len(scans) == 73 and len(folds) == 146
    compare_controls(result["controls"])
    by_specimen = defaultdict(list)
    by_vendor = defaultdict(list)
    total_rows = total_edges = total_samples = 0

    for rec in registry:
        file_id = rec["id"]
        channels = {sign: z["primary" if rec["vendor"] == "drive" else "other"]
                    for sign, _, z in inputs(mirror, rec)}
        x, y = map(centered_edges, (channels[1], channels[-1]))
        row_count, width = x.shape
        assert row_count == rec["y"] and width + 1 == rec["x"]
        freq = 2 * np.pi * np.fft.fftfreq(2 * width + 1)
        bins = spectrum(x, y)
        energy_per_row = (x*x + y*y).sum(axis=-1)
        halves = (slice(None, row_count // 2), slice(row_count // 2, None))
        both = defaultdict(float)
        pitch = rec["size_um"] * 1000 / rec["x"]
        scanned = scans[file_id]
        for label in ("vendor", "mode", "specimen", "x", "y"):
            assert str(rec[label]) == scanned[label]
        compare(scanned["dx_nm"], pitch, (file_id, "pitch"))
        for index, part in enumerate(halves):
            energy = energy_per_row[part].sum()
            scores, pred, oracle, size = evaluate_half(bins[halves[1-index]], bins[part], energy, freq)
            row = folds[file_id, index]
            for label in ("vendor", "mode", "specimen", "x", "y"):
                assert str(rec[label]) == row[label]
            compare(row["E"], energy, (file_id, index, "energy"))
            compare(row["d_train"], pred, (file_id, index, "d_train"))
            compare(row["d_oracle_grid"], oracle, (file_id, index, "d_oracle_grid"))
            for k, v in scores.items():
                compare(row[k], v, (file_id, index, k))
                both[k] += v
            total_samples += size * (len(bins[part]) + 2)
        energy = energy_per_row.sum()
        compare(scanned["energy"], energy, (file_id, "energy"))
        independent = {}
        for k, value in both.items():
            independent[k] = 2 * value / energy
            independent[k + "_rms_slope"] = np.sqrt((energy + 2 * value) / (4 * x.size)) / pitch
        for key in ["zero", "fixed", "trainshift", "shared_upper", "row_upper"]:
            independent["gain_" + key] = independent["phase"] - independent[key]
        independent["phase_gap"] = independent["ceiling"] - independent["phase"]
        for k, value in independent.items():
            compare(scanned[k], value, (file_id, k))
        by_specimen[rec["vendor"], rec["mode"], rec["specimen"]].append(independent)
        by_vendor[rec["vendor"]].append(independent)
        total_rows += row_count
        total_edges += x.size

    assert len(by_specimen) == 12 and total_rows == result["rowpairs"] and total_edges == result["slope_edges"]
    for summary in rows(directory / "groups.csv"):
        check_summary(summary, by_specimen[summary["vendor"], summary["mode"], summary["specimen"]])
    for vendor, summary in result["summary"].items():
        check_summary(summary, by_vendor[vendor])
    audit = dict(
        verification_status="completed",
        result_sha256=PIN,
        program_sha256=result["program_sha256"],
        model_sha256=result["model_sha256"],
        input_manifest_sha256=result["index_sha256"],
        protocol_sha256=result["protocol_sha256"],
        files=len(scans),
        row_pairs=total_rows,
        edge_pairs=total_edges,
        test_halves=len(folds),
        full_complex_grid_evaluations=total_samples,
        group_count=len(by_specimen),
        unique_specimens=len({r["specimen"] for r in registry}),
        accepted_groups=[
            k for k, values in by_specimen.items()
            if np.median([x["gain_shared_upper"] for x in values]) > 0
        ],
        proof_files_sha256={
            name: sha(directory / name) for name in (
                "scans.csv", "folds.csv", "groups.csv", "protocol.md", "checkpoint.json"
            )
        },
    )
    checkpoint = rd(directory / "checkpoint.json")
    assert checkpoint == {"files": len(registry), "id": registry[-1]["id"]}
    tmp = directory / "verification.tmp"
    tmp.write_text(json.dumps(audit, indent=2) + "\n")
    os.replace(tmp, directory / "verification.json")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("public_mirror", type=Path)
    args = parser.parse_args()
    run(args.run_directory, args.public_mirror)
