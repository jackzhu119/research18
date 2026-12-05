"""Recompute the reported intervals from an exported round 41 bundle."""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def quantile95(samples):
    values = sorted(samples)
    index = .95 * (len(values) - 1)
    left, right = math.floor(index), math.ceil(index)
    return values[left] + (index - left) * (values[right] - values[left])


def read_table(folder, name):
    path = folder / (name + ".csv")
    if path.is_file():
        return path.read_bytes()
    return gzip.decompress(path.with_suffix(".csv.gz").read_bytes())


def key(row):
    return tuple(row[name] for name in ("site", "day", "fold", "model", "channels"))


def compare(expected, observed):
    if not math.isclose(float(observed), expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"The reported value {observed} differs from the recomputation {expected}")


def main():
    folder = Path(__file__).resolve().parent
    payload = (folder / "results.json").read_bytes()
    result = json.loads(payload)
    receipt_hash = (folder / "result-sha256.txt").read_text().strip()
    if hashlib.sha256(payload).hexdigest() != receipt_hash:
        raise ValueError("The result does not match its completed-run digest")
    tables = {}
    for name, expected in result["table_sha256"].items():
        raw = read_table(folder, name)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Table digest changed for {name}")
        tables[name] = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    observations = defaultdict(list)
    for row in tables["readout_extrema"]:
        observations[key(row)].append(row)
    radius = max(float(row["both_channel_radius_nm"]) for row in tables["repeat_error_budget"])
    compare(radius, result["reference_error_radius_nm"])
    no_sign = 0
    actual_keys = set()
    for fit in tables["nested_compatibility"]:
        group = key(fit)
        if group in actual_keys:
            raise ValueError(f"Duplicate condition {group}")
        actual_keys.add(group)
        rows = observations[group]
        if len({(row["row"], row["column"]) for row in rows}) != 108 or len(rows) != 108:
            raise ValueError(f"Unexpected number of readout coordinates for {group}")
        columns = ("early_min_nm", "early_max_nm", "late_min_nm", "late_max_nm")
        early_min, early_max, late_min, late_max = ([float(row[c]) for row in rows] for c in columns)
        early = max(b - a for a, b in zip(early_min, early_max, strict=True)) / 2
        late = max(b - a for a, b in zip(late_min, late_max, strict=True)) / 2
        shared = max(max(b, d) - min(a, c) for a, b, c, d in zip(
            early_min, early_max, late_min, late_max, strict=True,
        )) / 2
        low = quantile95(late_max) - quantile95(early_min)
        high = quantile95(late_min) - quantile95(early_max)
        expected_values = {
            "early_radius_nm": early, "late_radius_nm": late, "common_radius_nm": shared,
            "p95_lower_intercept_nm": low, "p95_upper_intercept_nm": high,
        }
        minimum = max(early, late)
        if minimum <= radius + 1e-9:
            expected_values.update({
                "p95_lower_at_reference_nm": low - 2 * radius,
                "p95_upper_at_reference_nm": high + 2 * radius,
                "minimum_max_change_at_reference_nm": max(0., 2 * (shared - radius)),
            })
        for name, value in expected_values.items():
            compare(value, fit[name])
        no_sign += low - 2 * minimum <= 1e-10 and high + 2 * minimum >= -1e-10
    if actual_keys != set(observations):
        raise ValueError("The compatibility and readout conditions differ")
    print(f"Verified {len(tables)} tables and {len(actual_keys)} compatibility conditions.")
    print(f"Zero p95 change is within the smallest feasible split-epoch interval in {no_sign} conditions.")


if __name__ == "__main__":
    main()
