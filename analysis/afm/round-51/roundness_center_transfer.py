"""Compare same-budget center-motion removal against independent roundness profiles."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SOURCE_SHA = "e284745a50d6d43a972c1bb8c83000f7b2c38b3c9932315696300eff4eb271bf"
SOURCE_MD5 = "273fd6535591242b7ec84013b2eace8b"
R50_SHA = "f8ee2328485baebd56403f949ee90baa8e03a5deff05aecb5500683eff33ae71"
ANGLES = np.deg2rad([0, 49.75, 88.75])
ORDERS = np.arange(2, 16)
PULSES = 2500
PRIMARY_TURNS = 10
ARCHIVE_TURNS = 50
COSINE = np.cos(ANGLES)
SINE = np.sin(ANGLES)
WEIGHTS = np.cross(COSINE, SINE)
WEIGHTS /= np.linalg.norm(WEIGHTS)
METHODS = ("projection", "coherent_average", "median_amplitude")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def final_package_records(source, ledger):
    with ledger.open(encoding="utf-8", newline="") as stream:
        recorded = {r["record_id"] for r in csv.DictReader(stream) if r["raw_id"] == SOURCE_SHA}
    files = [i.filename for i in source.infolist() if not i.is_dir()]
    original = {f for f in files if f.endswith(".PLN") or f.startswith("multiprobe/")}
    aliases = {f for f in files if f.startswith("talyrond/") and f.endswith(".csv")}
    if original != recorded or len(original) != 11 or len(aliases) != 5 or len(set(files)) != 22:
        raise ValueError("Public archive files do not match the 11 original acquisitions")
    return [len(original), len(aliases), len(files) - len(original) - len(aliases)]


def measured_ref(source, piece):
    primary = source.read(f"talyrond/{piece}.PLN")
    microns = np.frombuffer(primary, dtype="<i4", count=3600, offset=14901) * 0.001
    microns -= microns.mean()
    with source.open(f"talyrond/{piece}.csv") as stream:
        published = np.loadtxt(stream)
    if published.shape != microns.shape or not np.allclose(published, microns, rtol=0, atol=1e-9):
        raise ValueError(f"PLN decode differs from published calibration and CSV on {piece}")
    return abs(np.fft.rfft(microns)[ORDERS]) * (2 / len(microns))


def measured_probes(source, piece, number):
    identifier = f"multiprobe/{piece}_threeprobe_{number}.csv"
    with source.open(identifier) as stream:
        record = np.loadtxt(stream, delimiter=",")
    if record.shape != (ARCHIVE_TURNS * PULSES, 5) or not np.isfinite(record).all():
        raise ValueError(f"Unexpected shape or nonfinite raw values in {identifier}")
    if not np.array_equal(record[:, 0], np.arange(len(record)) % 65536):
        raise ValueError(f"Encoder counter does not advance through the archived wrap in {identifier}")
    probes = record[:, 1:4]
    agreements = [
        float(np.corrcoef(channel[PULSES:], channel[:-PULSES])[0, 1])
        for channel in probes.T
    ]
    if min(agreements) < 0.9:
        raise ValueError(f"Documented 2500-pulse period lacks support in {identifier}")
    circles = probes.reshape(ARCHIVE_TURNS, PULSES, 3) / 409.6
    spectrum = np.fft.rfft(circles, axis=1)[:, ORDERS] * (2 / PULSES)
    return spectrum, agreements


def winding_vectors(direction):
    return np.exp(1j * direction * ORDERS[:, None] * ANGLES[None, :])


def coherent(values, vectors):
    return np.sum(values * vectors.conjugate(), axis=-1) / 3


def projected(values, vectors):
    return (values @ WEIGHTS) / (vectors @ WEIGHTS)


def transfer_control():
    vectors = winding_vectors(1)
    known_profile = (ORDERS + 0.1j) / 10
    surface = known_profile[:, None] * vectors
    x = (2 + 0.1j) * ORDERS
    y = (0.2 - 0.4j) * ORDERS**2
    with_center = surface + x[:, None] * COSINE + y[:, None] * SINE
    normal_center_error = float(np.max(abs(projected(with_center, vectors) - known_profile)))
    no_center_error = float(np.max(abs(projected(surface, vectors) - known_profile)))
    coherent_no_center_error = float(np.max(abs(coherent(surface, vectors) - known_profile)))
    if max(normal_center_error, no_center_error, coherent_no_center_error) > 1e-10:
        raise ValueError("The known-profile and imposed central-motion algebra check failed")
    return {
        "projection_added_center_max_difference_um": normal_center_error,
        "projection_zero_center_max_difference_um": no_center_error,
        "coherent_zero_center_max_difference_um": coherent_no_center_error,
        "coherent_added_center_max_difference_um": float(np.max(abs(coherent(with_center, vectors) - known_profile))),
    }


def compare(source, piece):
    reference = measured_ref(source, piece)
    dev, corr_dev = measured_probes(source, piece, 1)
    held, corr_test = measured_probes(source, piece, 2)
    scores = {}
    for winding in (1, -1):
        vectors = winding_vectors(winding)
        chosen = dev[:PRIMARY_TURNS]
        residual = chosen - coherent(chosen, vectors)[..., None] * vectors
        scores[winding] = float(np.sum(abs(residual)**2))
    winding = min(scores, key=scores.get)
    vectors = winding_vectors(winding)
    result = {
        "winding_from_first_record": winding,
        "development_winding_residual": scores,
        "lag_2500_probe_correlations": [corr_dev, corr_test],
    }
    rows = []
    for turns in (PRIMARY_TURNS, ARCHIVE_TURNS):
        dev_amplitude = amplitudes(dev[:turns], vectors)
        held_amplitude = amplitudes(held[:turns], vectors)
        comparison, record_rows = score(
            piece, turns, reference, dev_amplitude, held_amplitude, abs(vectors @ WEIGHTS)
        )
        result[str(turns)] = comparison
        rows.extend(record_rows)
    return result, rows


def amplitudes(samples, vectors):
    mean = samples.mean(axis=0)
    return {
        "projection": abs(projected(mean, vectors)),
        "coherent_average": abs(coherent(mean, vectors)),
        "median_amplitude": np.median(abs(mean), axis=1),
    }


def score(piece, turns, reference, dev_amplitude, held_amplitude, response):
    errors = {method: held_amplitude[method] - reference for method in METHODS}
    repeat_difference = {method: held_amplitude[method] - dev_amplitude[method] for method in METHODS}
    mse = {method: float(np.mean(errors[method]**2)) for method in METHODS}
    comparisons = {}
    for method in METHODS[1:]:
        delta = mse["projection"] - mse[method]
        norm = float(np.mean(abs(held_amplitude["projection"] - held_amplitude[method])))
        comparisons[method] = {
            "mse_projection_minus_baseline_um2": delta,
            "reference_perturbation_to_possible_flip_um": abs(delta)/(2*norm) if norm else None,
            "harmonics_projection_closer": int(np.sum(abs(errors["projection"]) < abs(errors[method]))),
        }
    metrics = {
        "holdout_external_rmse_um": {key: value**0.5 for key, value in mse.items()},
        "holdout_vs_first_record_rmse_um": {
            method: float(np.sqrt(np.mean(repeat_difference[method]**2))) for method in METHODS
        },
        "paired_comparisons": comparisons,
    }
    record_rows = []
    for i, harmonic in enumerate(ORDERS):
        row = {
            "piece": piece, "technical_turns_per_run": turns, "harmonic_upr": int(harmonic),
            "tr31c_amplitude_um": float(reference[i]), "projection_response_abs": float(response[i]),
        }
        for method in METHODS:
            row[f"{method}_first_amplitude_um"] = float(dev_amplitude[method][i])
            row[f"{method}_second_amplitude_um"] = float(held_amplitude[method][i])
            row[f"{method}_second_error_um"] = float(errors[method][i])
        record_rows.append(row)
    return metrics, record_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "protocol", "ledger", "r50_results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if digest(args.archive) != SOURCE_SHA or digest(args.archive, "md5") != SOURCE_MD5:
        raise ValueError("Zenodo 7004548 source file checksums disagree")
    if digest(args.r50_results) != R50_SHA:
        raise ValueError("R50 reference-eligibility result changed")
    control = transfer_control()
    results = {}
    rows = []
    with ZipFile(args.archive) as source:
        original, derived, support = final_package_records(source, args.ledger)
        for piece in ("TK1", "TK2"):
            results[piece], values = compare(source, piece)
            rows.extend(values)
    table = args.output / "harmonics.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    response = abs(winding_vectors(1) @ WEIGHTS)
    result = {
        "round": "round-51", "raw_sha256": SOURCE_SHA, "raw_md5": SOURCE_MD5, "r50_results_sha256": R50_SHA,
        "protocol_sha256": digest(args.protocol), "script_sha256": digest(Path(__file__)),
        "original_acquisitions": original, "derived_tr31c_csv": derived, "support_files": support,
        "cohort": {"devices": 2, "matched_physical_workpieces": 2, "romes_runs_compared": 4, "tr31c_runs_compared": 2},
        "first_N_turns_primary": PRIMARY_TURNS, "archive_turns_per_romes_run": ARCHIVE_TURNS,
        "declared_turns_per_romes_file": 10, "angular_samples_per_romes_turn": PULSES,
        "primary_orders": ORDERS.tolist(), "reference_uncertainty_um": None,
        "geometry": {
            "probe_angles_deg": np.rad2deg(ANGLES).tolist(), "null_weights": WEIGHTS.tolist(),
            "max_unit_noise_gain": float(1 / response.min()), "weakest_order_upr": int(ORDERS[response.argmin()]),
        },
        "algebraic_control": control, "workpieces": results, "harmonics_sha256": digest(table),
    }
    with (args.output / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for piece, report in results.items():
        print(piece, json.dumps(report[str(PRIMARY_TURNS)], allow_nan=False))


if __name__ == "__main__":
    main()
