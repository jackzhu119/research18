"""Verify the public SBF and XL-80 records before any roundness calibration fit."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import numpy as np


SOURCE_SHA = "18483ee6bafc17539692734719b6f4a5a350671acae76918e35cb6a93d969c98"
SOURCE_MD5 = "9a6becf4dbba6a24e7ff9142daa02479"
SBF_NAME = re.compile(r"Taylor_Hobson_130/([\d.]+)um/\1_(S[12])_(\d+)_Taylor_Hobson_130\.SBF")
DATE_PREFIX = bytes.fromhex("aa fc 00 20 af bc e5 16 03 00 00 00 22 00 00 00")
DATE_SUFFIX = bytes.fromhex("11 00 00 00 00 00 00 00 0f 00 04 00")
PROFILE_FOOTER = bytes.fromhex("01 00 00 00 00 00 00 00 00 00 00 00 9a 99 99 99 99 99 b9 3f 00 00 00 00")
INSTRUMENT = "Talyrond130".encode("utf-16le")
STYLUS = "Conisphere Stylus".encode("utf-16le")
SBF_SAMPLES = 3600
DEPTHS = [0.24, 0.75, 2.4, 7.5, 24.0, 75.0]


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def coarse_geometry(values, label_um):
    blocks = np.median(values.reshape(-1, 9), axis=1)
    low, high = np.quantile(blocks, [0.10, 0.90])
    if low == high:
        return 0, None
    high_state = blocks > (low + high) / 2
    groove = high_state if high_state.mean() < 0.5 else ~high_state
    edges = np.flatnonzero(np.diff(np.r_[False, groove, False])).reshape(-1, 2)
    complete = sum(
        24 <= end - start <= 60 and start >= 20 and end <= len(groove) - 20
        and not np.any(groove[start - 20 : start]) and not np.any(groove[end : end + 20])
        for start, end in edges
    )
    log_ratio = float(np.log10(1000 * (high - low) / label_um))
    return int(complete), round(log_ratio, 1)


def read_sbf(entry, data):
    match = SBF_NAME.fullmatch(entry.filename)
    if not match:
        raise ValueError(f"Unexpected SBF identifier {entry.filename}")
    size = len(data)
    offset = size - SBF_SAMPLES * 8 - len(PROFILE_FOOTER)
    count = struct.unpack_from("<H", data, offset - 2)[0]
    declared = struct.unpack_from("<I", data)[0]
    if size != declared + 4 or count != SBF_SAMPLES or not data.endswith(PROFILE_FOOTER):
        raise ValueError(f"Inconsistent SBF container lengths in {entry.filename}")
    header = data[:offset]
    if header.count(DATE_PREFIX) != 1 or INSTRUMENT not in header or STYLUS not in header:
        raise ValueError(f"Unresolved time or probe fields in {entry.filename}")
    stamp_offset = header.index(DATE_PREFIX) + len(DATE_PREFIX)
    if header[stamp_offset + 4 : stamp_offset + 4 + len(DATE_SUFFIX)] != DATE_SUFFIX:
        raise ValueError(f"Inconsistent native time field in {entry.filename}")
    encoded_time = struct.unpack_from("<I", header, stamp_offset)[0]
    clock = datetime.fromtimestamp(encoded_time, timezone.utc).replace(tzinfo=None)
    exported = datetime(*entry.date_time)
    values = np.frombuffer(data, dtype="<f8", count=count, offset=offset)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite SBF values {entry.filename}")
    depth, series, repeat = match.groups()
    complete, scale = coarse_geometry(values, float(depth))
    return {
        "raw_id": entry.filename, "device": "Talyrond130", "depth_um": float(depth), "series": series,
        "repeat": int(repeat), "device_time_as_encoded": clock.isoformat(sep=" "),
        "zip_local_file_time": exported.isoformat(sep=" "), "time_field_offset": stamp_offset,
        "export_minus_device_time_seconds_unadjusted": (exported - clock).total_seconds(),
        "native_samples": count, "profile_offset": offset,
        "profile_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "complete_groove_geometry": complete, "coarse_log10_scale_ratio_if_mm": scale,
        "probe_header": "Conisphere Stylus",
    }


def read_laser(entry, data):
    header, tag, payload = data.partition(b"Run Target Data:\r\n")
    count = re.search(rb"Sample no\s*:\s*([\d.]+)", header)
    stamp = re.search(rb"Date:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", header)
    footer = b"\r\nEOF::\r\n"
    if not tag or not count or not stamp or not payload.endswith(footer):
        raise ValueError(f"Missing laser header or footer {entry.filename}")
    samples = int(float(count[1]))
    if len(payload) - len(footer) != samples * 8:
        raise ValueError(f"Laser payload does not match sample count {entry.filename}")
    return {
        "raw_id": entry.filename, "device": "XL-80", "depth_um": float(entry.filename.split("/")[1][:-2]),
        "series": Path(entry.filename).stem.split("_")[1],
        "device_time_as_encoded": stamp[1].decode(), "zip_local_file_time": datetime(*entry.date_time).isoformat(sep=" "),
        "native_samples": samples,
    }


def series_table(rows):
    output = []
    for depth in DEPTHS:
        series = {}
        for tag in ("S1", "S2"):
            records = sorted(
                (r for r in rows if r["depth_um"] == depth and r["series"] == tag),
                key=lambda row: row["repeat"],
            )
            if [r["repeat"] for r in records] != list(range(1, 16)):
                raise ValueError(f"Missing or repeated identifier in {depth} {tag}")
            stamps = [datetime.fromisoformat(r["device_time_as_encoded"]) for r in records]
            if any(a >= b for a, b in zip(stamps, stamps[1:])):
                raise ValueError(f"Nonascending native times in {depth} {tag}")
            series[tag] = {"first": stamps[0], "last": stamps[-1]}
        gap = series["S2"]["first"] - series["S1"]["last"]
        if gap.total_seconds() <= 0:
            raise ValueError(f"Overlapping SBF series at {depth}")
        output.append({
            "depth_um": depth, "s1_start": series["S1"]["first"].isoformat(sep=" "),
            "s1_end": series["S1"]["last"].isoformat(sep=" "), "s2_start": series["S2"]["first"].isoformat(sep=" "),
            "s2_end": series["S2"]["last"].isoformat(sep=" "), "within_depth_gap_seconds": gap.total_seconds(),
        })
    return output


def ambiguity_witness():
    reading = 1000 * np.array(DEPTHS)
    curvature = 1e-8
    different_height = 2 * reading / (1 + np.sqrt(1 + 4 * curvature * reading))
    same_reading = different_height + curvature * different_height**2
    closure = float(np.max(np.abs(reading - same_reading)))
    assert closure <= 2e-11 and np.all(different_height < reading)
    return {
        "synthetic_algebra_check": True,
        "max_readout_disagreement_nm": closure,
        "max_differing_latent_height_nm": float(np.max(reading - different_height)),
    }


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "protocol", "ledger", "r49_results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if digest(args.archive) != SOURCE_SHA or digest(args.archive, "md5") != SOURCE_MD5:
        raise ValueError("Source archive is not the pinned Zenodo 7297897 file")
    r49_hash = digest(args.r49_results)
    if r49_hash != "c9b79d787c2c4f008d5234ad9d1139e29181655923cc29a417d0aaa53f50bc0e":
        raise ValueError("R49 result changed")
    with args.ledger.open(encoding="utf-8", newline="") as stream:
        registered = [r["record_id"] for r in csv.DictReader(stream) if r["raw_id"] == SOURCE_SHA]
    records = []
    with ZipFile(args.archive) as source:
        files = [entry for entry in source.infolist() if not entry.is_dir()]
        if len(set(registered)) != 192 or sorted(registered) != sorted(entry.filename for entry in files):
            raise ValueError("Published record identifiers do not match the original ledger")
        for entry in files:
            loader = read_sbf if entry.filename.lower().endswith(".sbf") else read_laser
            records.append(loader(entry, source.read(entry)))
    sbf = [r for r in records if r["device"] == "Talyrond130"]
    laser = [r for r in records if r["device"] == "XL-80"]
    if len(sbf) != 180 or len(laser) != 12 or len({r["profile_sha256"] for r in sbf}) != len(sbf):
        raise ValueError("Unexpected source counts or duplicate native profiles")
    chronology = series_table(sbf)
    th_dates = sorted({r["device_time_as_encoded"][:10] for r in sbf})
    xl_dates = sorted({r["device_time_as_encoded"][:10] for r in laser})
    scales = [r["coarse_log10_scale_ratio_if_mm"] for r in sbf if r["coarse_log10_scale_ratio_if_mm"] is not None]
    result = {
        "round": "round-50", "archive_sha256": SOURCE_SHA, "archive_md5": SOURCE_MD5,
        "r49_results_sha256": r49_hash, "protocol_sha256": digest(args.protocol), "script_sha256": digest(Path(__file__)),
        "registered_records": len(records), "sbf_records": len(sbf), "laser_records": len(laser),
        "distinct_native_profiles": len({r["profile_sha256"] for r in sbf}),
        "sbf_device_date": th_dates, "laser_device_date": xl_dates, "recorded_devices": 2,
        "recorded_date_gap_days": (datetime.fromisoformat(xl_dates[0])-datetime.fromisoformat(th_dates[-1])).days,
        "sbf_complete_groove_counts": dict(Counter(r["complete_groove_geometry"] for r in sbf)),
        "coarse_log10_scale_ratio_if_mm_min_max": [min(scales), max(scales)],
        "optical_same_session_reference_available": False,
        "verified_loaded_actuator_transfer_uncertainty_nm": None,
        "calibration_scoring": "ineligible",
        "ambiguity_witness": ambiguity_witness(),
        "files_sha256": {
            "record_audit.csv": write_csv(args.output / "record_audit.csv", records),
            "sbf_series.csv": write_csv(args.output / "sbf_series.csv", chronology),
        },
    }
    with (args.output / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
