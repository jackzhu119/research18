"""Independently replay the three R125 error points and full allocation bounds."""

import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_reference_compact_omission_witnesses import read_historical_keys
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_compact_omission_witnesses import pair_only
from verify_reference_fifty_chord_budget import radius
from verify_reference_forty_chord_feasibility import (
    RESULT_SHA as R121_SHA, add, exact, index_set, line_samples, registered, verify_cut,
)
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA, allocation_rows
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_threshold_quota_frontier import RESULT_SHA as R124_SHA
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "14e88a7331422e2d8661bb328617180cb63f7b7e4363cc632700dd68d2db5558"
METHODS = ("maximum_support", "minimum_excess")
BUDGETS = tuple(range(44, 50))
CASES = ((16, 28), (17, 27))


def score(line, u):
    return -sum(a * b for a, b in zip(line["w"], u, strict=True))


def check_point(line, retained, result, target):
    x = line["t"]
    n = len(x)
    ids = line["ids"]
    K = {i for i, j in enumerate(ids) if j in retained}
    assert len(K) == len(retained) and K <= set(range(1, n - 1))
    D = sorted(set(range(1, n - 1)) - K)
    assert result["matrix_shape"] == [4 * n - 5, n + len(D)]
    assert result["omitted_original_centers"] == [ids[i] for i in D]
    assert result["construction_loss_exact"] == encode_step(target) and result["solver_status"] == 0
    h = [b - a for a, b in zip(x[:-1], x[1:], strict=True)]

    def chord(u, i):
        l, r = h[i - 1:i + 1]
        return abs(u[i] - (r * u[i - 1] + l * u[i + 1]) / (l + r)), 4 * l * r

    u = list(map(decode, result["raw_error_exact"]))
    assert u[0] == u[-1] == 0 and len(u) == n
    caps = [4 * t * (1 - t) for t in x]
    hard = list(zip(map(abs, u), caps, strict=True))
    hard.extend((abs(u[j + 1] - u[j]), 4 * v) for j, v in enumerate(h))
    hard.extend(chord(u, i) for i in K)
    alpha = min([F(1), *[b / a for a, b in hard if a > b]])
    assert 0 < alpha <= 1 and result["contraction_exact"] == encode_step(alpha)
    assert all(alpha * v <= cap for v, cap in hard)
    exact_point = [w * alpha for w in u]
    assert result["exact_point"] == exact(exact_point)
    z = [max(F(0), a / b - 1) for a, b in (chord(exact_point, i) for i in D)]
    assert result["actual_excess_exact"] == encode_step(sum(z))
    assert result["validated_loss_exact"] == encode_step(score(line, exact_point))
    return exact_point


def toy(c):
    m = {"ids": list(range(5)), "t": [F(i, 4) for i in range(5)], "w": [0, 1, 0, -1, 0]}
    u = [F(0), -F(1, 4), F(0), F(1, 2), F(0)]
    g = F(3, 4)
    assert score(m, u) == g and c["analytic_valid_witness"] == exact(u)
    assert c["target_exact"] == encode_step(g)
    # With center 1 retained, t3-t1 <= 1/2 + the absolute chord excess at center 3.
    assert 4 * (g - F(1, 2)) == decode(c["analytic_excess_minimum_exact"]) == 1
    # The hard rows imply u1 >= u2/2-1/4, u3 <= min(3/4,u2+1).
    x = [F(0), -F(3, 8), -F(1, 4), F(3, 4), F(0)]
    assert score(m, x) == F(9, 8)
    assert c["full_support_interval_exact"] == exact((F(9, 8), F(9, 8)))
    v = check_point(m, [1], c["sparse_solution"], g)
    assert score(m, v) == g and c["sparse_solution"]["actual_excess_exact"] == encode_step(F(1))
    assert c["out_of_box_status"] == 2 and 2 > F(3, 2)
    assert c["analytic_score_equals_target"] and not score(m, u) > g


def source(run, r):
    root = run.parent
    p124, p123, p121 = (root / f"round-{j}" for j in (124, 123, 121))
    r124, r123, r121, r107, r108 = [audited_parent(*e) for e in ((p124, R124_SHA), (p123, R123_SHA), (p121, R121_SHA),
        (root / "round-107", R107_SHA), (root / "round-108", R108_SHA))]
    cert, models = provenance(root, r108, r107)
    q = p124 / "verified-threshold-count-frontier.json"
    archive = read_json(p124 / "archive_receipt.json")
    review = read_json(p124 / "verification.json")
    assert r["R124_result_sha256"] == R124_SHA and r["R124_review_sha256"] == archive["verification_sha256"]
    assert digest(q) == r["R124_frontier_sha256"] == archive["frontier_sha256"] == review["proof_files_sha256"][q.name]
    frontier = read_json(q)
    assert frontier["count_interval"] == r["original_count_interval"] == [44, 50] and frontier["R124_result_sha256"] == R124_SHA
    for k in ("query_exact_nm", "original_readouts", "original_reference_indices", "target_P95_exact_nm",
              "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert r[k] == r124[k] == r123[k] == r121[k]
    assert frontier["query_exact_nm"] == r["query_exact_nm"]
    assert digest(p123 / "verified-high-order-count-frontier.json") == frontier["R123_frontier_sha256"]
    n = NAMES[0]
    line = models[n][1]
    ref = frontier["prior_R123_full_catalog_sources"][f"{n}/1"]
    p = p123 / ref["file"]
    assert digest(p) == ref["sha256"] == read_json(p123 / "verification.json")["proof_files_sha256"][p.name]
    w = read_json(p)
    assert w["original_centers"] == line["ids"][1:-1]
    C = {v["omission_mask"]: (decode(v["loss_exact"]), v["source"], decode(v["segment_parameter_exact"])) for v in w["catalog"]}
    assert len(C) == r["initial_catalog_size"] == 1425
    seals = dict(r121["prior_support_sha256"])
    v121 = read_json(p121 / "verification.json")
    for row in r121["actual_supports"]:
        path = p121 / row["file"]
        sig = digest(path)
        assert sig == row["sha256"] == v121["proof_files_sha256"][path.name]
        seals[f"{p121.name}/{path.name}"] = sig
    seals[f"{p123.name}/{p.name}"] = ref["sha256"]
    assert seals == r["source_artifact_sha256"] and len(seals) == 469
    configs = [set(), set()]
    assert read_historical_keys(root, models[n], configs) == r["prior_geometry_proofs_sha256"]
    assert len(configs[1]) == 90 and len(r["prior_geometry_proofs_sha256"]) == 179
    profiles = {name: [list(map(decode, v)) for v in rows] for name, rows in frontier["combined_lower_profiles_exact"].items()}
    ledger = p124 / frontier["combined_ledger"]["file"]
    assert digest(ledger) == frontier["combined_ledger"]["sha256"] == review["proof_files_sha256"][ledger.name]
    return cert, line, C, profiles, frontier, [row for row in read_json(ledger) if row["total"] in BUDGETS]


def gates(cert, d, frontier, initial):
    n = NAMES[0]
    q = decode(d["query_exact_nm"])
    c = cert[n]
    lim = (c["margin"] * c["norm"]) / q - c["extra"] * c["norm"]
    todo = [s for s in initial if s["total"] == 44 and not s["strictly_excluded"]]
    assert todo == frontier["remaining_at_44"] and [tuple(s["allocation"]) for s in todo] == list(CASES)
    data = []
    for r in todo:
        a, b = map(decode, r["track_lower_exact"])
        gate = lim - a
        assert radius(c, a + gate) == q and b < gate
        data.append({"allocation": r["allocation"], "original_track0_lower_exact": encode_step(a),
                     "previous_track1_lower_exact": encode_step(b), "original_track_gate_exact": encode_step(gate),
                     "minimum_excess_target_exact": encode_step(gate + (gate - b) / 64)})
    return data


def sweeps(run, d, line, initial, floors, goals, files):
    n = NAMES[0]
    centers = line["ids"][1:-1]
    bank = {m: dict(initial) for m in METHODS}
    profiles = {m: {k: [list(row) for row in H] for k, H in floors.items()} for m in METHODS}
    stopped = {m: set() for m in METHODS}
    new = Counter()
    graph, new_masks, subgroups = Counter(), Counter(), Counter()
    times = dict.fromkeys(METHODS, 0.)
    records = iter(d["sweeps"])
    vectors = []
    mask_sizes = {m: [] for m in METHODS}
    configs = {m: set() for m in METHODS}
    for k in range(5):
        for goal in goals:
            quota = goal["allocation"][1]
            gate = decode(goal["original_track_gate_exact"])
            target = decode(goal["minimum_excess_target_exact"])
            for m in METHODS:
                if quota in stopped[m] and k != 4:
                    continue
                row = next(records)
                assert (row["sweep"], row["allocation"], row["method"]) == (k, goal["allocation"], m)
                assert row["old_catalog_size"] == len(bank[m])
                assert row["gate"]["file"] == f"{m}-{k:02d}-quota-{quota}-cover.json"
                g = registered(run, row["gate"], files)
                assert (g["decision"], g["quota"], g["original_centers"]) == (row["status"], quota, centers)
                assert g["target_exact"] == encode_step(gate)
                profile = profiles[m][n][1]
                assert g["starting_floor_exact"] == encode_step(profile[quota])
                if row["status"] == "inherited_strict":
                    assert g["cover_decisions"] == 0 and profile[quota] > gate
                    lower = profile[quota]
                else:
                    assert profile[quota] <= gate and g["decision"] == g["test"]["status"] and g["cover_decisions"] == 1
                    graph[m] += 1
                    verify_cut(g["test"], bank[m], gate, centers, quota)
                    if g["decision"] == "infeasible":
                        lower = min(x[0] for x in bank[m].values() if x[0] > gate)
                        assert g["next_higher_exact"] == encode_step(lower) and lower > gate
                        pair_only(g["test"], centers, quota)
                        subgroups[m] += len(g["test"]["proof"]["master"]["proof_nodes"])
                    else:
                        assert g["decision"] == "feasible" and g["next_higher_exact"] is None
                        lower = profile[quota]
                assert g["certified_lower_exact"] == encode_step(lower)
                for i in range(quota + 1):
                    profile[i] = max(profile[i], lower)
                if g["decision"] != "feasible" or k == 4:
                    assert "proposal" not in row
                    stopped[m].add(quota)
                else:
                    O = index_set(g["test"]["omitted_mask"], len(centers))
                    K = sorted(centers[i] for i in range(len(centers)) if i not in O)
                    assert len(K) == quota and K == row["selected_original_centers"] and tuple(K) not in configs[m]
                    configs[m].add(tuple(K))
                    ref = row["proposal"]
                    assert ref["file"] == f"{m}-{k:02d}-quota-{quota}-proposal.json"
                    p = registered(run, ref, files)
                    if m == METHODS[0]:
                        assert p["origin"] == "new_support" and row["proposal_status"] == "support_solved"
                        _, u, _, _ = support_read(line, K, p["support"])
                    else:
                        assert p["origin"] == "new_excess" and row["proposal_status"] == "excess_point"
                        u = check_point(line, K, p["excess"], target)
                    assert score(line, u) > gate and row["validated_endpoint_loss_exact"] == encode_step(score(line, u))
                    samples = line_samples(line, u)
                    assert p["segment_points"] == [[encode_step(a), V, encode_step(s)] for a, V, s in samples]
                    assert all(index_set(V, len(centers)) <= O for _, V, _ in samples)
                    few = min(V.bit_count() for _, V, s in samples if s > gate)
                    assert row["least_strict_violations"] == few
                    mask_sizes[m].append(few)
                    gain = sum(V not in bank[m] or s > bank[m][V][0] for _, V, s in samples)
                    assert gain == row["new_improved_masks"] > 0
                    add(bank[m], f"{run.name}/{ref['file']}", samples)
                    new_masks[m] += gain
                    new[m] += 1
                    vectors.append({**ref, "certificate": n, "track": 1, "method": m, "retained_original_centers": K,
                                    "endpoint_exact": exact(u), "least_strict_violations": few})
                assert 0 < row["elapsed_seconds"] <= d["wall_seconds"]
                times[m] += row["elapsed_seconds"]
    assert next(records, None) is None
    assert new == d["new_lps_by_method"] == {METHODS[0]: 1, METHODS[1]: 2}
    assert new_masks == d["improved_masks"] == {METHODS[0]: 3, METHODS[1]: 2}
    assert d["spent_seconds"] == times and all(v < d["matched_seconds_per_method"] for v in times.values())
    assert mask_sizes == {METHODS[0]: [3], METHODS[1]: [3, 2]}
    combined = {k: [[max(a, b) for a, b in zip(profiles[METHODS[0]][k][t], profiles[METHODS[1]][k][t], strict=True)]
                    for t in (0, 1)] for k in NAMES}
    return {**profiles, "combined": combined}, vectors, graph, subgroups, mask_sizes


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    s, job = [read_json(run / a) for a in ("status.json", "job.json")]
    code = here / "p95_reference_targeted_excess_witnesses.py"
    assert (s["pid"], s["identity"], s["return_code"]) == (21972, "14051977", 0)
    assert s["program"] == job["program"] == str(code) and job["args"] == [str(run.parent / "round-124")]
    assert digest(raw) == d["raw_archive_sha256"] == RAW_SHA and digest(code) == d["program_sha256"]
    assert digest(here / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(here / "theory.md") == d["theory_sha256"] and digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] < d["total_seconds"] == 120
    assert (d["margin_divisor"], d["per_lp_seconds"], d["slots_per_gate_per_method"], d["per_cover_seconds"],
            d["reserved_replay_seconds"]) == (64, 4, 4, 1.5, 20)
    assert not any(d[v] for v in ("new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored"))
    toy(d["controls"])
    cert, line, bank, old, prior, rows = source(run, d)
    q = decode(d["query_exact_nm"])
    files = {}
    initial, before = allocation_rows(cert, old, BUDGETS, q)
    assert initial == rows == registered(run, d["original_ledger"], files) and d["original_bounds"] == before
    assert len(initial) == d["original_allocation_cases"] == 570 and sum(x["strictly_excluded"] for x in initial) == 468
    goals = gates(cert, d, prior, initial)
    assert goals == registered(run, d["query_plan"], files)
    paths, endpoints, graphs, nodes, sizes = sweeps(run, d, line, bank, old, goals, files)
    latest = {}
    for m, bounds in paths.items():
        step = d["decisions"][m]
        data, summary = allocation_rows(cert, bounds, BUDGETS, q)
        assert data == registered(run, step["final_ledger"], files) and summary == step["budget_bounds"]
        first = next(v["total"] for v in summary if v["unexcluded"])
        keep = [r for r in data if r["total"] == first and not r["strictly_excluded"]]
        assert first == step["first_unexcluded"] == 45 and keep == step["remaining_at_boundary"]
        assert len(keep) == 7 and step["additional_exclusions"] == sum(x["strictly_excluded"] for x in data) - 468 == 2
        assert summary[0]["total"] == 44 and summary[0]["unexcluded"] == 0 and decode(summary[0]["upper_exact_nm"]) < q
        latest[m] = keep
    assert d["certification_count_interval"] == [45, 50] and len(endpoints) == 3
    assert read_json(run / "run.log") == {"stage": "complete", "count_interval": [45, 50],
        "new_lps_by_method": {"maximum_support": 1, "minimum_excess": 2}, "improved_masks": {"maximum_support": 3, "minimum_excess": 2}}
    p = run / "verified-targeted-excess-frontier.json"
    atomic_json(p, {"R125_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"], "count_interval": [45, 50],
                    "remaining_at_45": latest["combined"], "combined_ledger": d["decisions"]["combined"]["final_ledger"],
                    "combined_lower_profiles_exact": {n: list(map(exact, v)) for n, v in paths["combined"].items()},
                    "original_R123_catalog_sources": prior["prior_R123_full_catalog_sources"],
                    "R124_frontier_sha256": d["R124_frontier_sha256"], "new_witness_endpoints": endpoints,
                    "certified_44_upper_exact_nm": d["decisions"]["combined"]["budget_bounds"][0]["upper_exact_nm"]})
    files[p.name] = digest(p)
    unit = verify_acquisition_units(run.parent)
    assert unit["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert unit["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files, "proof_artifacts": len(files),
            "original_allocations_replayed": len(initial), "new_lps_by_method": d["new_lps_by_method"], "strict_mask_sizes": sizes,
            "cover_decisions": dict(graphs), "branch_nodes": dict(nodes), "count_interval": [45, 50], "unexcluded_at_45": 7,
            "upper_44_nm": {m: float(decode(v["budget_bounds"][0]["upper_exact_nm"])) for m, v in d["decisions"].items()},
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")}, **unit}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "raw", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    v = verify(a.run.resolve(), a.raw)
    atomic_json(a.output, v)
    print(json.dumps({k: v[k] for k in v if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
