"""Check physical tape support and evaluate the already-sealed probe angles."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import csv

import numpy as np

from roundness_tape_angles import (
    ENCODER_DEG, PIECES, PULSES, R51_SHA, SOURCE_MD5, SOURCE_SHA,
    digest, final_package_records, score_case, write_csv, write_json,
)


R52_SHA = "77a6ddf771ee59f95cb52a0975d8a90312eff49f4fa0c4e337c6c15fa68d9e17"


def check_tape_support(source, piece, frozen):
    with source.open(frozen["record_id"]) as stream:
        points = np.loadtxt(stream, delimiter=",")
    if points.shape != (10 * PULSES, 5) or not np.isfinite(points).all():
        raise ValueError(f"Tape samples do not match the registered format for {piece}")
    if not np.array_equal(points[:, 0], np.arange(len(points))):
        raise ValueError(f"Tape encoder index mismatch for {piece}")
    index = np.arange(PULSES)
    rows = []
    for i, turn in enumerate(points[:, 1:4].reshape(10, PULSES, 3) / 409.6, 1):
        derivative = np.roll(turn, -3, axis=0) - np.roll(turn, 3, axis=0)
        for j, signal in enumerate(derivative.T, 1):
            lead = int(signal.argmax())
            trail = int(signal.argmin())
            width = (trail - lead) % PULSES
            support = (index - lead + 8) % PULSES <= width + 16
            for name, edge, sign in (("lead", lead, 1), ("trail", trail, -1)):
                values = sign * signal
                apart = abs((index - edge + PULSES // 2) % PULSES - PULSES // 2) > 8
                old_peak = int(index[apart][values[apart].argmax()])
                exterior_peak = int(index[~support][values[~support].argmax()])
                old_dominance = float(values[edge] / max(1e-12, values[old_peak]))
                exterior_dominance = float(values[edge] / max(1e-12, values[exterior_peak]))
                rows.append({
                    "piece": piece, "turn": i, "probe": j, "edge": name, "lead_index": lead, "trail_index": trail,
                    "width_deg": width * ENCODER_DEG, "initial_alternative_index": old_peak,
                    "initial_alternative_in_marker_support": bool(support[old_peak]),
                    "initial_peak_ratio": old_dominance, "initial_pass": old_dominance >= 3,
                    "exterior_alternative_index": exterior_peak, "exterior_peak_ratio": exterior_dominance,
                    "physical_pass": exterior_dominance >= 3 and 1 <= width * ENCODER_DEG <= 20,
                })
    old_flags = {
        f"turn_{r['turn']}_marker_shape" for r in rows
        if not r["initial_pass"] or not 1 <= r["width_deg"] <= 20
    }
    if old_flags != {flag for flag in frozen["flags"] if flag.endswith("_marker_shape")}:
        raise ValueError(f"Original gate no longer reproduces on {piece}")
    other_flags = [flag for flag in frozen["flags"] if not flag.endswith("_marker_shape")]
    return {
        "original_marker_checks_failed": len([r for r in rows if not r["initial_pass"]]),
        "original_failed_edges_inside_same_marker_count": sum(
            not r["initial_pass"] and r["initial_alternative_in_marker_support"] for r in rows
        ),
        "minimum_exterior_peak_ratio": min(r["exterior_peak_ratio"] for r in rows),
        "non_marker_flags": other_flags,
        "qualified": all(r["physical_pass"] for r in rows) and not other_flags,
    }, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "protocol", "ledger", "r51_directory", "r52_directory", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prior52 = args.r52_directory / "results.json"
    sealed_file = args.r52_directory / "tape_calibration.json"
    if digest(args.archive) != SOURCE_SHA or digest(args.archive, "md5") != SOURCE_MD5 or digest(prior52) != R52_SHA:
        raise ValueError("Source archive or R52 result is inconsistent with the pinned release")
    original52 = json.loads(prior52.read_text(encoding="utf-8"))
    if original52["scoring_status"] != "ineligible_geometry" or digest(sealed_file) != original52["tape_calibration_sha256"]:
        raise ValueError("R52 preregistered geometry audit or sealed angles do not match")
    tape = json.loads(sealed_file.read_text(encoding="utf-8"))
    qualification = {}
    marker_rows = []
    result = {
        "round": "round-53", "source_sha256": SOURCE_SHA, "source_md5": SOURCE_MD5,
        "r51_results_sha256": R51_SHA, "r52_results_sha256": R52_SHA,
        "r52_frozen_tape_calibration_sha256": digest(sealed_file), "protocol_sha256": digest(args.protocol),
        "script_sha256": digest(Path(__file__)),
        "unchanged_frozen_angles": tape["pieces"],
        "scoring_status": "ineligible_corrected_geometry",
    }
    with ZipFile(args.archive) as source:
        n, aliases, support = final_package_records(source, args.ledger)
        for piece in PIECES:
            qualification[piece], rows = check_tape_support(source, piece, tape["pieces"][piece])
            marker_rows.extend(rows)
        result.update(
            original_acquisitions=n, derived_aliases=aliases, support_files=support, marker_qualification=qualification,
            marker_support_sha256=write_csv(args.output / "marker_support.csv", marker_rows),
        )
        qualification_path = args.output / "qualification.json"
        eligible = tape["overlapping_probe_angle_ranges"] and all(r["qualified"] for r in qualification.values())
        write_json(qualification_path, {
            "frozen_calibration_sha256": digest(sealed_file),
            "marker_qualification": qualification, "geometry_eligible": eligible,
        })
        result["qualification_sha256"] = digest(qualification_path)
        if eligible:
            r51_path = args.r51_directory / "results.json"
            table_path = args.r51_directory / "harmonics.csv"
            if digest(r51_path) != R51_SHA:
                raise ValueError("R51 result changed since the steering round")
            r51 = json.loads(r51_path.read_text(encoding="utf-8"))
            if digest(table_path) != r51["harmonics_sha256"]:
                raise ValueError("R51 baseline and reference harmonics changed")
            with table_path.open(encoding="utf-8", newline="") as stream:
                rows_r51 = list(csv.DictReader(stream))
            if any(tape["pieces"][p]["winding_from_marker_order"] != r51["workpieces"][p]["winding_from_first_record"] for p in PIECES):
                raise ValueError("Winding inferred from tape is incompatible with R51")
            scores = {}
            harmonics = []
            for piece in PIECES:
                scores[piece], rows = score_case(source, piece, tape["pieces"][piece], r51["workpieces"][piece], rows_r51)
                harmonics.extend(rows)
            result.update(
                scoring_status="completed_conditional_transfer", workpieces=scores,
                harmonics_sha256=write_csv(args.output / "harmonics.csv", harmonics),
            )
    write_json(args.output / "results.json", result)
    print(result["scoring_status"])


if __name__ == "__main__":
    main()
