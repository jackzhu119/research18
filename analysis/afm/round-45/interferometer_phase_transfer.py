"""Compare optical-phase and time predictors on withheld NMM-1 calibrations."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


DATASET = "10.5281/zenodo.7318734"
ARCHIVE_SHA256 = "56f2d3990b7bac093e7ad44827b3a6bc93405bd4dc10418f0e62d0f34316ac09"
FRINGE_NM = 632.8 / 2
HARMONIC = 6
ANCHOR_POINTS = 32
N_GRID = 161
N_BLOCKS = 5


def load_measurements(archive, group, expected_count, expected_points, role):
    names = sorted(
        path for path in archive.namelist()
        if Path(path).parent.name == group and Path(path).suffix == ".txt"
    )
    if len(names) != expected_count or len(set(names)) != expected_count:
        raise ValueError(f"Registered {expected_count} distinct files for {group}; found {len(names)}")
    arrays, records = [], []
    for filename in names:
        payload = archive.read(filename)
        values = np.loadtxt(io.BytesIO(payload))
        if values.shape != (expected_points, 6) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected native shape or missing value in {filename}")
        arrays.append(values)
        records.append({
            "source": DATASET, "role": role, "member": filename, "native_points": len(values),
            "sha256": hashlib.sha256(payload).hexdigest(), "session": "NMM-1 / 2021-06-27",
        })
    return np.stack(arrays), records


def calibration_ellipse(quadrature):
    """Fit the published quadratic model after numerical centering."""
    samples = quadrature.reshape(-1, 2)
    offset = samples.mean(axis=0)
    scale = samples.std(axis=0)
    x, y = ((samples - offset) / scale).T
    f = np.column_stack((x * x, y * y, x * y, x, y))
    a, b, c, d, e = np.linalg.lstsq(f, np.ones(len(f)), rcond=None)[0]
    conic = np.array(((a, c / 2), (c / 2, b)))
    center = -np.linalg.solve(2 * conic, (d, e))
    alpha = np.arcsin(c / (2 * np.sqrt(a * b)))
    ratio = np.sqrt(b / a)
    if not np.isfinite(alpha) or abs(np.cos(alpha)) <= np.finfo(float).eps:
        raise ValueError("The free-air quadrature is not a nondegenerate ellipse")
    return offset, scale, center, float(alpha), float(ratio)


def recorded_phase(quadrature, ellipse):
    offset, scale, center, alpha, ratio = ellipse
    a, b = np.moveaxis((quadrature - offset) / scale - center, -1, 0)
    b_corrected = (a * np.sin(alpha) + ratio * b) / np.cos(alpha)
    return np.unwrap(np.arctan2(b_corrected, a), axis=-1)


def affine_projector(count):
    basis = np.column_stack((np.ones(count), np.linspace(-1, 1, count)))
    q, _ = np.linalg.qr(basis)
    return np.eye(count) - q @ q.T


def harmonic_features(angles):
    phase = HARMONIC * angles
    return np.stack((np.cos(phase), np.sin(phase)), axis=-1)


def probe_grid_and_readouts(contact, angles):
    signal = contact[:, :, 3]
    low, high = signal.min(axis=1).max(), signal.max(axis=1).min()
    guard = (high - low) / 10
    if guard <= 0 or not (signal[:, 0] > signal[:, -1]).all():
        raise ValueError("The registered approach sweeps lack a common descending signal interval")
    x = np.linspace(high - guard, low + guard, N_GRID)
    readings = []
    for amp, theta in zip(signal, angles, strict=True):
        unique, indices, counts = np.unique(amp, return_inverse=True, return_counts=True)
        mean_theta = np.bincount(indices, weights=theta) / counts
        readings.append(np.interp(x, unique, mean_theta))
    return x, np.stack(readings)


def fit_features(features, residuals, train, test):
    relative = features - features[train[0]]
    centered = relative - relative[train].mean(axis=0)
    design = centered[train].reshape(-1, centered.shape[-1])
    beta, _, rank, singular = np.linalg.lstsq(design, residuals.ravel(), rcond=None)
    return centered[test] @ beta, beta, rank, singular, design


def principal_alignment(first, second):
    if min(np.linalg.matrix_rank(first), np.linalg.matrix_rank(second)) < 2:
        return None
    qa, _ = np.linalg.qr(first)
    qb, _ = np.linalg.qr(second)
    return float(min(1., np.linalg.svd(qa.T @ qb, compute_uv=False).max()))


def heldout_metrics(theta, native_members):
    relative = theta * FRINGE_NM / (2 * np.pi)
    n_sweeps, n_grid = relative.shape
    hold = slice(ANCHOR_POINTS, None)
    projector = affine_projector(n_grid - ANCHOR_POINTS)
    observed = relative[:, hold] @ projector
    ordinal = np.linspace(-1, 1, n_sweeps)
    all_records = np.arange(n_sweeps)
    rows, blocks = [], []
    for block, test in enumerate(np.array_split(all_records, N_BLOCKS), 1):
        train = np.setdiff1d(all_records, test, assume_unique=True)
        template = (theta[train] - theta[train, :1]).mean(axis=0)
        anchor = np.angle(np.exp(1j * (theta[:, :ANCHOR_POINTS] - template[:ANCHOR_POINTS])).mean(axis=1))
        reference_anchor = np.angle(np.exp(1j * anchor[train]).mean())
        predicted = anchor[:, None] + template[None, hold]
        optical = projector @ harmonic_features(predicted)
        probe_time = projector @ (
            ordinal[:, None, None] * harmonic_features(reference_anchor + template[hold])[None, :, :]
        )
        baseline = observed[train].mean(axis=0)
        residual = observed[train] - baseline
        optical_fit, optical_beta, orank, osing, optical_design = fit_features(optical, residual, train, test)
        time_fit, time_beta, trank, tsing, time_design = fit_features(probe_time, residual, train, test)
        error = observed[test] - baseline
        scores = np.sqrt(np.mean(np.stack((error, error - optical_fit, error - time_fit)) ** 2, axis=2))
        unwrapped_anchor = np.unwrap(anchor)
        blocks.append({
            "block": block, "train_sweeps": len(train), "test_sweeps": len(test),
            "optical_sine_cosine_amplitude_nm": float(np.linalg.norm(optical_beta)),
            "time_sine_cosine_amplitude_nm": float(np.linalg.norm(time_beta)),
            "optical_rank": int(orank), "time_rank": int(trank),
            "optical_min_singular_value": float(osing.min()), "time_min_singular_value": float(tsing.min()),
            "design_max_correlation": principal_alignment(optical_design, time_design),
            "anchor_span_nm": float(np.ptp(unwrapped_anchor) * FRINGE_NM / (2 * np.pi)),
            "anchor_ordinal_correlation": float(np.corrcoef(unwrapped_anchor, ordinal)[0, 1]),
            "mean_baseline_rmse_nm": float(scores[0].mean()),
            "mean_phase_rmse_nm": float(scores[1].mean()),
            "mean_time_rmse_nm": float(scores[2].mean()),
        })
        for k, i in enumerate(test):
            rows.append({
                "member": native_members[i]["member"], "block": block, "ordinal": int(i + 1),
                "anchor_phase_rad": float(anchor[i]), "baseline_rmse_nm": float(scores[0, k]),
                "phase_rmse_nm": float(scores[1, k]), "time_rmse_nm": float(scores[2, k]),
            })
    return rows, blocks


def algebra_check():
    seed = 7134
    rng = np.random.default_rng(seed)
    angles = np.linspace(-1, 1, 33)[None, :] + rng.uniform(-1, 1, (10, 1))
    features = affine_projector(angles.shape[1]) @ harmonic_features(angles)
    train, test = np.arange(8), np.arange(8, 10)
    coefficients = np.array([.2, -.15])
    residual = (features[train] - features[train].mean(axis=0)) @ coefficients
    predicted, fitted, rank, _, _ = fit_features(features, residual, train, test)
    if rank != 2 or not np.allclose(fitted, coefficients) or not np.allclose(
        predicted, (features[test] - features[train].mean(axis=0)) @ coefficients
    ):
        raise ValueError("The phase design failed the known-coefficient check")
    identical = np.broadcast_to(features[:1], features.shape)
    _, _, rank, _, _ = fit_features(identical, np.zeros_like(residual), train, test)
    if rank != 0:
        raise ValueError("Identical starting phases must not identify an optical term")


def save_table(output, filename, records):
    path = output / filename
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    algebra_check()
    with args.archive.open("rb") as stream:
        archive_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if archive_digest != ARCHIVE_SHA256:
        raise ValueError("The Zenodo archive hash differs from the pinned release")
    with ZipFile(args.archive) as archive:
        air, air_members = load_measurements(archive, "50_SINCOS", 30, 2001, "free_air_ellipse")
        contact, contact_members = load_measurements(archive, "10_Calibrations", 50, 1101, "contact_holdout")
    ellipse = calibration_ellipse(air[:, :, 4:6])
    air_phase = recorded_phase(air[:, :, 4:6], ellipse)
    air_z = (air[:, :, 2] - air[:, :1, 2]) * 1e9
    dx = air_z[:, -1]
    phase_span = air_phase[:, -1] - air_phase[:, 0]
    sign = np.sign(phase_span / dx)
    if not (np.abs(phase_span) > 2 * np.pi).all() or not (sign == sign[0]).all():
        raise ValueError("The free-air sweeps must share a phase direction and span full fringes")
    angles = sign[0] * recorded_phase(contact[:, :, 4:6], ellipse)
    grid, track = probe_grid_and_readouts(contact, angles)
    scores, blocks = heldout_metrics(track, contact_members)
    tables = {
        "record_manifest.csv": air_members + contact_members,
        "holdout_sweeps.csv": scores,
        "holdout_blocks.csv": blocks,
    }
    hashes = {name: save_table(args.output, name, rows) for name, rows in tables.items()}
    result = {
        "source_doi": DATASET, "archive_sha256": archive_digest, "sha256_by_table": hashes,
        "registered_free_air_sweeps": 30, "registered_contact_sweeps": 50,
        "used_free_air_sweeps": len(air), "used_contact_sweeps": len(contact),
        "nominal_fringe_nm": FRINGE_NM,
        "median_apparent_air_fringe_nm": float(np.median(dx / np.abs(phase_span) * 2 * np.pi)),
        "grid_bounds_adc_counts": [float(grid[-1]), float(grid[0])],
        "n_phase_anchor_points": ANCHOR_POINTS, "n_scored_points": N_GRID - ANCHOR_POINTS,
        "algebra_controls_passed": True,
        "blocks": blocks,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(air)} free-air and {len(contact)} contact records. Saved {len(scores)} held-out scores.", flush=True)


if __name__ == "__main__":
    main()
