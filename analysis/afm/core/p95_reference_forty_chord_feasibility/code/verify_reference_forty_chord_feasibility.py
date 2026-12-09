"""Replay the original-coordinate R121 cuts and all actual 15+25 supports."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import cover_result
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_dual_recombination import RESULT_SHA as R119_SHA, history, track_record
from verify_reference_exact_pair_omissions import fold
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA, radius
from verify_reference_pending_additions import NAMES
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "155fe4b179d7819de0bc5d5662e98364999676231d5b946902b88f1b461b91c1"
METHODS = ("endpoint_witnesses", "segment_breakpoints")
QUOTA = (15, 25)


def exact(items):
    return list(map(encode_step, items))


def index_set(mask, length):
    assert 0 <= mask < (1 << length)
    return {i for i in range(length) if mask & (1 << i)}


def mask(indices):
    return sum(1 << j for j in indices)


def line_samples(line, point):
    """Form each signed residual at the two ends and check the exact crossing."""
    t, w, anchor = (line[k] for k in ("t", "w", "base"))
    assert len(t) == len(w) == len(point) == len(anchor)
    objective = lambda v: -sum(a * x for a, x in zip(w, v, strict=True))
    x = point if objective(point) >= 0 else [-v for v in point]
    h = [b - a for a, b in zip(t[:-1], t[1:], strict=True)]
    for y in (x, anchor):
        assert y[0] == y[-1] == 0
        assert all(abs(a) <= 4 * s * (1 - s) for a, s in zip(y, t, strict=True))
        assert all(abs(b - a) <= 4 * gap for a, b, gap in zip(y[:-1], y[1:], h, strict=True))
    crossings = {}
    for i, (a, b) in enumerate(zip(h[:-1], h[1:], strict=True), 1):
        chord = lambda y: y[i] - (b * y[i - 1] + a * y[i + 1]) / (a + b)
        v0, v1, cap = chord(anchor), chord(x), 4 * a * b
        assert abs(v0) <= cap
        if abs(v1) > cap:
            border = cap if v1 > 0 else -cap
            crossing = (border - v0) / (v1 - v0)
            assert 0 <= crossing < 1
            crossings[i - 1] = crossing
    left, right = objective(anchor), objective(x)
    return [(q, mask(i for i, v in crossings.items() if v < q), (1 - q) * left + q * right)
            for q in sorted({F(1), *crossings.values()})]


def add(table, source, values):
    for parameter, m, y in values:
        if m not in table or table[m][0] < y:
            table[m] = y, source, parameter


def control(saved):
    line = {"t": [F(k, 4) for k in range(5)], "w": [0, -1, 0, 0, 0], "base": [F(0)] * 5}
    y = [F(0), F(7, 10), -F(1, 10), F(3, 10), F(0)]
    q = line_samples(line, y)
    assert q == [(F(1, 3), 0, F(7, 30)), (F(5, 12), 1, F(7, 24)), (F(5, 7), 3, F(1, 2)), (F(1), 7, F(7, 10))]
    for points, ans in zip((q[-1:], q), (0, F(7, 30)), strict=True):
        vals = [max([F(0), *[v for _, m, v in points if m & (1 << i) == 0]]) for i in range(3)]
        assert min(vals) == ans
        assert min(a + 2 * b for a, b in product(vals, repeat=2)) == 3 * ans
    assert saved == {"segment_points": [[encode_step(a), m, encode_step(s)] for a, m, s in q],
                     "one_track_endpoint_and_segment_exact": exact((0, F(7, 30))),
                     "joint_endpoint_and_segment_exact": exact((0, F(7, 10))), "one_track_layouts": 3,
                     "two_track_layouts": 9, "query_equality_retained": True}


def sources(run, d):
    root = run.parent
    parent, p119 = root / "round-120", root / "round-119"
    old = audited_parent(parent, R120_SHA)
    r119 = audited_parent(p119, R119_SHA)
    receipt, review = [read_json(parent / fn) for fn in ("archive_receipt.json", "verification.json")]
    assert d["R120_result_sha256"] == R120_SHA and d["R120_verification_sha256"] == receipt["verification_sha256"]
    assert d["inherited_minimum_count_interval"] == [40, 50]
    for name, field in (("verified-count-frontier.json", "frontier_sha256"), ("allocation-upper-bounds.json", "allocation_sha256")):
        key = "R120_count_frontier_sha256" if name.startswith("verified") else "R120_50_allocations_sha256"
        assert digest(parent / name) == d[key] == receipt[field] == review["proof_files_sha256"][name]
    frontier = read_json(parent / "verified-count-frontier.json")
    for k in ("original_readouts", "query_exact_nm", "target_P95_exact_nm", "original_reference_indices",
              "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert d[k] == old[k] == r119[k]
    assert frontier["query_exact_nm"] == d["query_exact_nm"] and frontier["R120_result_sha256"] == R120_SHA
    assert frontier["count_interval"] == [40, 50] and frontier["passing_50_layout"]["classification"] == "attained"
    query = decode(d["query_exact_nm"])
    assert decode(frontier["passing_50_layout"]["radius_interval_exact_nm"][0]) >= query
    cert, tracks, _, _, _, _ = history(p119, r119)
    vectors = [{}, {}]
    files = dict(r119["source_file_hashes"])
    for label, sha in sorted(files.items()):
        p = root / label
        assert digest(p) == sha
        for _, t, _, ids, proof in track_record(int(p.parent.name[6:]), read_json(p)):
            assert ids == tracks[NAMES[0]][t]["ids"]
            vectors[t][f"{label}#{t}"] = list(map(decode, proof["adverse_errors_exact"]))
    for prior in (p119, parent):
        data = read_json(prior / "verification.json")
        for name, sha in sorted(data["proof_files_sha256"].items()):
            if not name.startswith("actual-support-"):
                continue
            p = prior / name
            case = read_json(p)
            t, n = case["track"], case["certificate"]
            assert digest(p) == sha and case["original_reference_indices"] == tracks[n][t]["ids"]
            _, v, _, _ = support_read(tracks[n][t], case["centers"], case["support"])
            label = f"{prior.name}/{name}"
            assert label not in files
            files[label] = sha
            vectors[t][f"{label}#{t}"] = v
    assert len(files) == 463 and files == d["prior_support_sha256"]
    assert list(map(len, vectors)) == d["original_vectors_by_track"] == [346, 121]
    return cert, tracks, vectors, read_json(parent / "allocation-upper-bounds.json")


def registered(path, ref, files):
    p = path / ref["file"]
    assert p.name == ref["file"] and p.name not in files and digest(p) == ref["sha256"]
    files[p.name] = ref["sha256"]
    return read_json(p)


def allocation_screen(run, d, cert, tracks, old, query, files):
    table = []
    for n, lines in tracks.items():
        for a in range(41):
            b = 40 - a
            L = [lines[0]["floor"][a], lines[1]["floor"][b]]
            upper = radius(cert[n], sum(L))
            table.append({"certificate": n, "allocation": [a, b], "track_floor_exact": exact(L),
                          "upper_exact_nm": encode_step(upper), "strictly_excluded": upper < query})
    assert table == registered(run, d["original_40_allocations"], files)
    survivor, = [r for r in table if not r["strictly_excluded"]]
    assert (survivor["certificate"], survivor["allocation"]) == (NAMES[0], [15, 25])
    assert len(table) == d["original_allocation_count"] == 82 and d["prior_excluded_allocations"] == 81
    assert survivor["upper_exact_nm"] == old["max_upper_by_budget_exact_nm"][40]
    assert max(map(decode, old["max_upper_by_budget_exact_nm"][:40])) < query
    return max(decode(r["upper_exact_nm"]) for r in table if r["strictly_excluded"])


def verify_cut(test, catalog, cutoff, centers, quota):
    n = len(centers)
    violated = [index_set(m, n) for m, (s, _, _) in catalog.items() if s > cutoff]
    required = [m for m in violated if not any(b < m for b in violated)]
    required.sort(key=lambda E: (len(E), mask(E)))
    assert test["cuts"] == list(map(mask, required))
    status = test["status"]
    if status == "time_limit":
        assert test["omitted_mask"] is None and "proof" not in test
        return
    if not required:
        assert test["constant_witness"] is False and status == "feasible"
        assert test["omitted_mask"] == (1 << (n - quota)) - 1
        return
    if required == [set()]:
        assert test["constant_witness"] is True and status == "infeasible" and test["omitted_mask"] is None
        return
    p = test["proof"]
    U = set(range(n))
    free, adjacent, high = fold(U, [U - {j} for j in range(n)], required)
    assert p["available_mask"] == mask(free) and p["adjacency_masks"] == list(map(mask, adjacent))
    assert p["higher_cut_masks"] == list(map(mask, high))
    Z, _, _ = cover_result(p["master"], centers, free, adjacent, n - quota, high)
    assert status == ("infeasible" if Z is None else "feasible")
    assert test["omitted_mask"] == (None if Z is None else mask(Z))


def track_minimum(p, line, bank, quota):
    center = line["ids"][1:-1]
    assert p["quota"] == quota and p["original_centers"] == center
    assert p["catalog"] == [{"omission_mask": m, "loss_exact": encode_step(s), "source": src,
                             "segment_parameter_exact": encode_step(a)} for m, (s, src, a) in sorted(bank.items())]
    floor = line["floor"][quota]
    values = sorted({floor, *[s for s, _, _ in bank.values() if s > floor]})
    assert p["levels_exact"] == exact(values)
    a, b = -1, len(values) - 1
    Z = None
    for j, test in enumerate(p["trace"]):
        level = b if not j else (a + b) // 2
        assert level == test["level_index"] and test["cutoff_exact"] == encode_step(values[level])
        verify_cut(test, bank, values[level], center, quota)
        if test["status"] == "time_limit":
            assert j + 1 == len(p["trace"])
            break
        if test["status"] == "feasible":
            b = level
            Z = test["omitted_mask"]
        else:
            assert j
            a = level
    assert Z == p["omitted_mask"] and p["finite_minimum_resolved"] == (a + 1 == b)
    K = sorted(set(center) - {center[i] for i in index_set(Z, len(center))})
    assert K == p["feasible_selected_original_centers"] and len(K) == quota
    upper = max([floor, *[s for m, (s, _, _) in bank.items() if Z & m == m]])
    L = values[a + 1]
    assert p["lower_upper_exact"] == exact((L, upper))
    assert floor <= L <= upper <= values[b]
    return L, K


def comparison(run, d, lines, cert, vectors, other_upper, files):
    new = {}
    rows = positions = 0
    for q in d["actual_supports"]:
        p = registered(run, q, files)
        t = p["track"]
        line = lines[t]
        K = p["chosen_original_centers"]
        assert p["original_reference_indices"] == line["ids"] and len(K) == QUOTA[t]
        (_, lo, hi), y, a, b = support_read(line, K, p["support"])
        assert p["status"] == "certified" and (a, b) == (p["replayed_rows"], p["replayed_positions"])
        assert q["loss_interval_exact"] == exact((lo, hi)) and q["source"] == f"{run.name}/{q['file']}#{t}"
        assert q["source"] not in new
        new[q["source"]] = t, K, y, p["method"]
        rows += a
        positions += b
    assert len(new) == 5
    endpoint, affine = ([{}, {}] for _ in METHODS)
    count = []
    for t, group in enumerate(vectors):
        samples = 0
        for source, v in group.items():
            nodes = line_samples(lines[t], v)
            add(endpoint[t], source, nodes[-1:])
            add(affine[t], source, nodes)
            samples += len(nodes)
        count.append(samples)
    assert count == d["original_segment_points_by_track"] == [1615, 534]
    assert d["original_distinct_masks"] == {m: list(map(len, b)) for m, b in zip(METHODS, (endpoint, affine), strict=True)}
    starts = [z["floor"][k] for z, k in zip(lines, QUOTA, strict=True)]
    cap, starting_loss = [decode(d[k]) for k in ("loss_cap_exact", "initial_loss_lower_exact")]
    assert starting_loss == sum(starts) < cap
    assert radius(cert, cap) == decode(d["query_exact_nm"])
    active = set()
    timing, trials = Counter(), Counter()
    all_upper = []
    latest = {}
    for name, bank in zip(METHODS, (endpoint, affine), strict=True):
        outcome = d["completed_methods"][name]
        steps = outcome["steps"]
        bound, actual_high = starting_loss, []
        assert len(steps) == 3
        for j, step in enumerate(steps):
            assert step["iteration"] == j
            track = [registered(run, ref, files) for ref in step["finite_tracks"]]
            ans = [track_minimum(p, line, bank[t], q) for t, (p, line, q) in enumerate(zip(track, lines, QUOTA, strict=True))]
            assert all(p["finite_minimum_resolved"] for p in track)
            trials.update(test["status"] for p in track for test in p["trace"])
            candidates = [k for _, k in ans]
            bound = max(bound, sum(v for v, _ in ans))
            assert step["certified_loss_lower_exact"] == encode_step(bound) == encode_step(starting_loss)
            if j == 2:
                assert step["support_status"] == "slot_or_time_limit" and "actual_supports" not in step
                latest[name] = step["finite_tracks"]
                continue
            assert candidates == step["selected_original_centers"]
            intervals = []
            for t, (row, mode) in enumerate(zip(step["actual_supports"], step["provenance"], strict=True)):
                source = row["source"]
                index, K, point, origin = new[source]
                assert row in d["actual_supports"] and t == index and K == candidates[t]
                assert mode == ("reused_new" if source in active else "solved")
                assert source in active or origin == name
                timing[mode] += 1
                active.add(source)
                values = line_samples(lines[t], point)
                add(bank[t], source, values if name == METHODS[1] else values[-1:])
                intervals.append(list(map(decode, row["loss_interval_exact"])))
            lo, hi = map(sum, zip(*intervals, strict=True))
            assert step["actual_support_interval_exact"] == exact((lo, hi)) and lo > cap
            actual_high.append(hi)
        assert outcome["best_actual_loss_upper_exact"] == encode_step(min(actual_high))
        assert outcome["verdict"] == "open" and outcome["certified_loss_lower_exact"] == encode_step(bound)
        result = max(other_upper, radius(cert, bound))
        assert outcome["global_40_radius_upper_exact_nm"] == encode_step(result)
        all_upper.append(min(actual_high))
    assert len(active) == 5 and timing == {"solved": 5, "reused_new": 3}
    assert trials == {"feasible": 96}
    return rows, positions, min(all_upper), latest


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    p = here / "p95_reference_forty_chord_feasibility.py"
    s, job = [read_json(run / fn) for fn in ("status.json", "job.json")]
    assert (s["pid"], s["identity"], s["return_code"]) == (20829, "12576526", 0)
    assert s["program"] == job["program"] == str(p) and job["args"] == [str(run.parent / "round-120")]
    assert digest(p) == d["program_sha256"] and digest(raw) == d["raw_archive_sha256"] == RAW_SHA
    assert digest(here / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(here / "theory.md") == d["theory_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert (d["target_direction"], d["original_budget"], d["open_allocation"]) == (NAMES[0], 40, [15, 25])
    assert (d["per_LP_seconds"], d["per_track_search_seconds"], d["per_cover_query_seconds"],
            d["max_actual_pairs_per_method"], d["total_seconds"], d["reserved_replay_seconds"]) == (4, 3, 1.5, 2, 120, 20)
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] < d["total_seconds"]
    assert not any(d[k] for k in ("new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored"))
    control(d["controls"])
    query = decode(d["query_exact_nm"])
    cert, tracks, vectors, old = sources(run, d)
    files = {}
    rest = allocation_screen(run, d, cert, tracks, old, query, files)
    chosen = NAMES[0]
    a, b, best_support, latest = comparison(run, d, tracks[chosen], cert[chosen], vectors, rest, files)
    assert (a, b) == (726, 263)
    upper = max(rest, radius(cert[chosen], decode(d["initial_loss_lower_exact"])))
    assert d["best_global_40_upper_exact_nm"] == encode_step(upper)
    assert d["budget_40_verdict"] == "open" and d["minimum_count_interval"] == [40, 50]
    assert read_json(run / "run.log") == {"stage": "complete", "budget_40_verdict": "open",
                                         "minimum_count_interval": [40, 50], "new_support_LPs": 5}
    assert set(files) == {p.name for p in run.glob("*-track-*.json")} | {
        p.name for p in run.glob("actual-support-*.json")} | {"allocation-screen.json"}
    p = run / "verified-forty-chord-frontier.json"
    atomic_json(p, {"R121_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"], "allocation": [15, 25],
                    "certificate": chosen, "count_interval": [40, 50], "remaining_allocation": "open",
                    "loss_cap_exact": d["loss_cap_exact"], "initial_loss_lower_exact": d["initial_loss_lower_exact"],
                    "last_track_evidence": latest, "global_40_radius_upper_exact_nm": d["best_global_40_upper_exact_nm"],
                    "best_tested_radius_lower_exact_nm": encode_step(radius(cert[chosen], best_support))})
    files[p.name] = digest(p)
    unit = verify_acquisition_units(run.parent)
    assert unit["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert unit["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files,
            "proof_artifacts": len(files), "original_support_vectors_replayed": sum(map(len, vectors)),
            "original_segment_points_replayed": sum(d["original_segment_points_by_track"]),
            "cover_decisions_replayed": 96, "track_minima_replayed": 12, "new_actual_LPs_replayed": 5,
            "reused_actual_slots_replayed": 3, "new_signed_rows_replayed": a, "new_positions_replayed": b,
            "target_count_interval": [40, 50], "global_40_radius_upper_nm": float(upper),
            "best_tested_radius_lower_nm": float(radius(cert[chosen], best_support)),
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")}, **unit}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "raw", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    r = verify(a.run.resolve(), a.raw)
    atomic_json(a.output, r)
    print(json.dumps({k: v for k, v in r.items() if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
