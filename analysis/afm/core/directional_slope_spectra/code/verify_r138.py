"""Independent raw-byte, full-complex FFT, and weighted regression audit of R138."""

import argparse
from collections import Counter, defaultdict
import configparser
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = "7e900d34224e00e8d2e866142a26888e93aa997e55e48b1df29238e035fb0b73"
MODELS = ("balanced", "train_constant", "test_constant", "test_affine", "per_bin")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(path):
    return json.loads(path.read_text())


def same(a, b, key):
    if b is None:
        assert a in ("", None), key
    elif isinstance(b, (bool, int, np.integer)):
        assert int(a) == b, key
    else:
        np.testing.assert_allclose(float(a), b, rtol=3e-9, atol=2e-12, err_msg=str(key))


def nid(buffer, record):
    delim = buffer.index(b"#!")
    config = configparser.ConfigParser(interpolation=None, strict=False)
    config.optionxform = str
    config.read_string(buffer[:delim].decode("latin-1"))
    global_header = config["DataSet"]
    sequence = [section for tag, section in global_header.items() if re.fullmatch(r"Gr[01]-Ch\d+", tag)]
    rows, columns = record["y"], record["x"]
    points = rows * columns
    assert len(sequence) == 8
    assert len(buffer) == delim + 2 + 4 * points * len(sequence)
    channels = defaultdict(dict)
    pitches = set()
    nonterminal_line_indexes = set()
    for index, key in enumerate(sequence):
        tags = config[key]
        direction = ["Scan forward", "Scan backward"].index(tags["Frame"])
        assert (tags["SaveMode"], tags["SaveSign"], tags["SaveOrder"], tags.getint("SaveBits")) == ("Binary", "Signed", "Intel", 32)
        assert (tags.getint("Lines"), tags.getint("Points")) == (rows, columns)
        current_line = tags.getint("CurLine")
        assert 0 <= current_line < rows
        if current_line != rows - 1:
            nonterminal_line_indexes.add(current_line)
        label = {"Z-Axis": "controller", "Z-Axis Sensor": "sensor"}.get(tags["Dim2Name"])
        if label is None:
            continue
        assert tags["Dim0Unit"] == tags["Dim2Unit"] == "m"
        z = np.frombuffer(buffer, "<i4", points, delim + 2 + index * points * 4)
        channels[label][direction] = (z.reshape(rows, columns), tags.getfloat("Dim2Range") * (1e9 / 2**32))
        pitches.add(tags.getfloat("Dim0Range") * 1e9 / columns)
    assert set(channels) == {"sensor", "controller"} and len(pitches) == 1
    return channels, pitches.pop(), sorted(nonterminal_line_indexes)


def tiff(buffer, record):
    marker = buffer[:2]
    assert marker in (b"MM", b"II")
    endian = ">" if marker == b"MM" else "<"
    assert struct.unpack_from(endian + "H", buffer, 2) == (42,)
    location = struct.unpack_from(endian + "I", buffer, 4)[0]
    fields = {2: "c", 3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d"}
    channels = defaultdict(dict)
    context = {}
    visited = set()
    while location:
        assert location not in visited
        visited.add(location)
        count, = struct.unpack_from(endian + "H", buffer, location)
        directory = {}
        for start in range(location + 2, location + 2 + count * 12, 12):
            key, kind, numbers = struct.unpack_from(endian + "HHI", buffer, start)
            directory[key] = (kind, numbers, start + 8)

        def tag(key):
            kind, numbers, start = directory[key]
            fmt = endian + str(numbers) + fields[kind]
            size = struct.calcsize(fmt)
            offset = start if size <= 4 else struct.unpack_from(endian + "I", buffer, start)[0]
            if kind == 2:
                return buffer[offset:offset + size].rstrip(b"\0").decode("ascii")
            items = struct.unpack_from(fmt, buffer, offset)
            return items[0] if len(items) == 1 else items

        if len(visited) == 1:
            context = {"reflect": tag(0x8045), "pitch": tag(0x8042) * 1e9 / record["x"]}
            assert tag(0x8046) == record["x"] and tag(0x8047) == record["y"]
        label = {"height": "controller", "measuredHeight": "sensor"}.get(tag(0x8050))
        if label:
            assert (tag(256), tag(257)) == (record["x"], record["y"])
            assert (tag(258), tag(259), tag(277), tag(339)) == (32, 1, 1, 2)
            refs = [0x8090 + 0x30 * slot for slot in range(tag(0x8080))
                    if tag(0x8090 + 0x30 * slot) == tag(0x8081)]
            assert len(refs) == 1
            base, = refs
            assert tag(base + 0x12) == "m" and tag(base + 0x13) == "LinearScaling"
            strips = [buffer[a:a+n] for a, n in zip(tag(273), tag(279), strict=True)]
            samples = np.frombuffer(b"".join(strips), dtype=endian + "i4").reshape(record["y"], record["x"])
            if not (tag(0x8045) if 0x8045 in directory else context["reflect"]):
                samples = samples[::-1]
            channels[label][int(tag(0x8051))] = (samples, tag(base + 0x14) * 1e9)
        location = struct.unpack_from(endian + "I", buffer, location + 2 + count * 12)[0]
    assert all(set(v) == {0, 1} for v in channels.values()) and len(channels) == 2
    return channels, context["pitch"], []


def density(samples, scale, pitch):
    # A constant height offset cancels before conversion to physical slopes.
    ints = samples.astype(np.int64)
    row_width = ints.shape[1] - 1
    edges = ((ints[:, 1:] - ints[:, :-1]) - (ints[:, -1:] - ints[:, :1]) / row_width)
    length = 2 * row_width + 1
    bins = np.fft.fft(edges * (scale / pitch), n=length, axis=1)
    energy = np.abs(bins)**2 / length
    return np.concatenate((energy[:, :1], energy[:, 1:row_width+1] + energy[:, -1:-row_width-1:-1]), axis=1)


def numerical_scores(train, test):
    pos, neg = test
    total = pos + neg
    weight = float(total.sum())
    if weight == 0:
        return dict(weight=0.0, **dict.fromkeys(MODELS, 0.0))
    # Solve the one-parameter added trend using centered weighted moments.
    p_floor = pos.sum() / weight
    f2 = np.arange(len(total), dtype=float)**2
    f_mean = total.dot(f2) / weight
    var = total.dot((f2 - f_mean)**2)
    trend = (pos - p_floor * total).dot(f2 - f_mean) / var if var else 0
    train_total = train[0] + train[1]
    proportions = np.divide(train[0], train_total, out=np.full_like(train_total, 0.5), where=train_total != 0)
    preds = (0.5, train[0].sum() / train_total.sum() if train_total.sum() else 0.5,
             p_floor, p_floor + trend * (f2 - f_mean), proportions)
    errs = {name: float(np.sum((pos[total > 0] - (pred + np.zeros_like(total))[total > 0] * total[total > 0])**2 / total[total > 0]))
            for name, pred in zip(MODELS, preds, strict=True)}
    return dict(weight=weight, **errs)


def geometric_bounds(p, q, n_edges):
    # Norms of frequency-amplitude vectors. Scalar gain optimum by projection.
    a, b = np.sqrt(p), np.sqrt(q)
    aa, bb, ab = a.dot(a), b.dot(b), a.dot(b)
    remaining = np.linalg.norm(a - ab / bb * b)**2 / aa if aa > 0 and bb > 0 else None
    gap = np.linalg.norm(a - b)**2
    return dict(trace_rms_slope=np.linalg.norm(a) / np.sqrt(n_edges),
                retrace_rms_slope=np.linalg.norm(b) / np.sqrt(n_edges),
                unavoidable_rms_at_unit_gain=np.sqrt(gap / n_edges),
                relative_squared_residual_after_gain=remaining,
                mean_rms_slope_ceiling=np.linalg.norm(a + b) / (2 * np.sqrt(n_edges)),
                arithmetic_mean_minimum_fractional_energy_loss=gap / (2 * (aa + bb)) if aa + bb else 0.0)


def control_audit(saved):
    def check_group(values, computed):
        assert set(values) == set(computed)
        for field, val in computed.items():
            same(values[field], val, field)
    x = np.zeros((4, 32))
    x[:, 7:16] = [1, 2, 4, 2, 0, -1, 2, -1, 1]
    a = density(x, 1, 1).sum(axis=0)
    b = density(np.roll(x, 3, axis=1), 1, 1).sum(axis=0)
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    check_group(saved["translation_invariance"], geometric_bounds(a, b, 124))
    check_group(saved["scalar_gain"], geometric_bounds(a, 4*b, 124))
    check_group(saved["common_attenuation"], geometric_bounds(a / 4, a / 4, 124))
    p, q = np.asarray([4., 1., 4.]), np.asarray([1., 4., 1.])
    check_group(saved["spectral_shape"], geometric_bounds(p, q, 3))
    check_group(saved["matched_spectral_scores"], numerical_scores((p, q), (p, q)))
    check_group(saved["nonstationary_scores"], numerical_scores((q, p), (p, q)))
    zero = np.zeros_like(p)
    check_group(saved["zero"], numerical_scores((zero, zero), (zero, zero)))
    same(saved["spectral_shape"]["relative_squared_residual_after_gain"], 1 / 3, "exact control")
    assert saved["nonstationary_scores"]["per_bin"] > saved["nonstationary_scores"]["test_constant"]


def read_table(directory, name, keys):
    with (directory / name).open() as stream:
        table = list(csv.DictReader(stream))
    keyed = {tuple(row[key] for key in keys): row for row in table}
    assert len(keyed) == len(table)
    return keyed


def verify(directory, mirror):
    result = manifest(directory / "results.json")
    assert digest((directory / "results.json").read_bytes()) == RESULT
    if (directory / "status.json").exists():
        status = manifest(directory / "status.json")
        assert status["state"] == "completed" and status["return_code"] == 0 and status["result_sha256"] == RESULT
    assert digest((directory / "protocol.md").read_bytes()) == digest((HERE / "protocol.md").read_bytes()) == result["protocol_sha256"]
    index = HERE / "public_index.json"
    assert digest(index.read_bytes()) == result["index_sha256"]
    for name, sha in result["code_sha256"].items():
        assert digest((HERE / name).read_bytes()) == sha
    for name, sha in result["proof_files_sha256"].items():
        assert digest((directory / name).read_bytes()) == sha
    records = manifest(index)
    assert len(records) == len({rec["sha256"] for rec in records}) == result["files"] == 39
    control_audit(result["controls"])
    scans = read_table(directory, "scans.csv", ("id", "channel"))
    folds = read_table(directory, "folds.csv", ("id", "channel", "test_half"))
    spectra = read_table(directory, "spectra.csv", ("id", "channel", "half", "k"))
    groups = defaultdict(list)
    numbers = Counter()
    files_with_nonterminal_line_index = {}
    for rec in records:
        identity = str(rec["id"])
        data = (mirror / identity).read_bytes()
        assert len(data) == rec["bytes"] and digest(data) == rec["sha256"]
        parse = nid if rec["submission"] == "nanocore" else tiff
        channels, pitch, line_flags = parse(data, rec)
        if line_flags:
            diagnostic = []
            for direction in sorted(channels["sensor"]):
                raster = channels["sensor"][direction][0]
                diagnostic.append({
                    "direction": direction,
                    "constant_rows": int(np.count_nonzero(np.all(raster == raster[:, :1], axis=1))),
                    "adjacent_equal_rows": int(np.count_nonzero(np.all(raster[1:] == raster[:-1], axis=1))),
                })
            files_with_nonterminal_line_index[identity] = dict(curline=line_flags, raw_sensor=diagnostic)
        independent_pitch = rec["size"] * {"µm": 1000, "nm": 1}[rec["unit"]] / rec["x"]
        np.testing.assert_allclose(pitch, independent_pitch, atol=0, rtol=5e-5)
        for label, channels_by_direction in channels.items():
            row = scans.pop((identity, label))
            assert row["specimen"] == rec["specimen"] and row["submission"] == rec["submission"]
            same(row["dx_nm"], pitch, (identity, label, "pitch"))
            f, r = [density(*channels_by_direction[direction], pitch) for direction in range(2)]
            halves = list(zip([z.sum(axis=0) for z in np.array_split(f, 2)],
                              [z.sum(axis=0) for z in np.array_split(r, 2)], strict=True))
            verification = []
            for half, (a, b) in enumerate(halves):
                for k, (p, q) in enumerate(zip(a, b, strict=True)):
                    saved = spectra.pop((identity, label, str(half), str(k)))
                    same(saved["trace_power"], p, ("trace", identity, label, half, k))
                    same(saved["retrace_power"], q, ("retrace", identity, label, half, k))
                    numbers["frequency_rows"] += 1
                check = numerical_scores(halves[1-half], halves[half])
                fold = folds.pop((identity, label, str(half)))
                for k, v in check.items():
                    same(fold[k], v, (identity, label, half, k))
                verification.append(check)
                numbers["test_halves"] += 1
            weight = sum(entry["weight"] for entry in verification)
            same(row["energy"], weight, (identity, label, "energy"))
            values = {name: sum(entry[name] for entry in verification) / weight if weight else 0 for name in MODELS}
            for baseline in ("test_constant", "test_affine"):
                values["gain_" + baseline] = values[baseline] - values["per_bin"]
            values.update(geometric_bounds(f.sum(axis=0), r.sum(axis=0), rec["y"] * (rec["x"] - 1)))
            for k, v in values.items():
                same(row[k], v, (identity, label, k))
            groups[rec["specimen"] + "_" + label].append(values)
            numbers["channel_pairs"] += 1
        numbers["files"] += 1
        numbers["raw_row_pairs"] += rec["y"]

    assert not scans and not folds and not spectra
    assert numbers == dict(files=39, channel_pairs=78, test_halves=156, frequency_rows=79872, raw_row_pairs=19968)
    assert set(groups) == set(result["groups"])
    for group, entries in groups.items():
        summary = result["groups"][group]
        assert summary["files"] == len(entries)
        for k in entries[0]:
            v = [entry[k] for entry in entries if entry[k] is not None]
            same(summary[k + "_median"], np.median(v) if v else None, (group, k))
            if k.startswith("gain_"):
                same(summary[k + "_range"][0], min(v), (group, k, "min"))
                same(summary[k + "_range"][1], max(v), (group, k, "max"))
                assert summary[k + "_wins"] == sum(a > 0 for a in v)
                assert summary[k + "_ties"] == sum(a == 0 for a in v)
    primary_prediction_met = all(np.median([e["gain_test_constant"] for e in v]) > 0
                                 for k, v in groups.items() if k.endswith("_sensor"))
    assert result["primary_prediction_met"] == primary_prediction_met
    assert manifest(directory / "checkpoint.json") == dict(files=39, id=records[-1]["id"], file_scores=78)
    out = dict(
        verification_status="completed", result_sha256=RESULT,
        protocol_sha256=result["protocol_sha256"], raw_index_sha256=result["index_sha256"],
        independent_program_sha256=digest(Path(__file__).read_bytes()),
        proof_files_sha256={**result["proof_files_sha256"], "protocol.md": result["protocol_sha256"]},
        **numbers, primary_prediction_met=primary_prediction_met,
        files_with_nonterminal_line_index=files_with_nonterminal_line_index,
        sensor_wins=sum(e["gain_test_constant"] > 0 for k, v in groups.items() if k.endswith("_sensor") for e in v),
        controller_wins=sum(e["gain_test_constant"] > 0 for k, v in groups.items() if k.endswith("_controller") for e in v),
    )
    tmp = directory / "verification.tmp"
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(directory / "verification.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("mirror", type=Path)
    arguments = parser.parse_args()
    verify(arguments.run, arguments.mirror)
