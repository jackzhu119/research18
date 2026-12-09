"""Replay R122's merged witness catalogs and strict count exclusion."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_cut_compression import RESULT_SHA as R103_SHA
from verify_reference_dual_recombination import track_record
from verify_reference_exact_pair_omissions import RESULT_SHA as R104_SHA
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA, radius
from verify_reference_forty_chord_feasibility import (
    RESULT_SHA as R121_SHA, add, exact, index_set, line_samples, mask, registered, track_minimum,
)
from verify_reference_omission_vertex_cover import check_dag
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA, R105_SHA


RESULT_SHA = "76c9419e5f5272adcb5e1c630fc9c5a3a4bde6dde61914feb50cdb1184f7ce1d"
QUOTA = (15, 25)
METHODS = ("two_omissions", "three_omissions")


def toy(d):
    line = {"t": [F(i, 4) for i in range(5)], "w": [0, -1, 0, 0, 0], "base": [F(0)] * 5}
    y = [F(0), F(7, 10), -F(1, 10), F(3, 10), F(0)]
    points = line_samples(line, y)
    assert points == [(F(1, 3), 0, F(7, 30)), (F(5, 12), 1, F(7, 24)), (F(5, 7), 3, F(1, 2)), (F(1), 7, F(7, 10))]
    families = ([(3, F(1, 2))], [(m, s) for _, m, s in points])
    minima = []
    for rows in families:
        v = [max([F(0), *[s for m, s in rows if not m & 1 << i]]) for i in range(3)]
        minimum = min(v)
        assert any(all(m & 1 << i for m, s in rows if s > minimum) for i in range(3))
        minima.append(minimum)
    assert minima == [0, F(7, 30)]
    score = dict(families[-1])
    pairs = [(1 << i) | (1 << j) for i, j in combinations(range(3), 2)]
    pairs.sort(key=lambda m: (-max(score.get(v, 0) for v in (m, m & -m, m ^ (m & -m))),
                             -sum(score.get(v, 0) for v in (m, m & -m, m ^ (m & -m))), m))
    assert pairs[:2] == [3, 5]
    assert d == {"segment_parameters_masks_scores": [[encode_step(a), m, encode_step(s)] for a, m, s in points],
                 "minima_exact": exact(minima), "toy_layouts_per_catalog": 3, "equality_feasible": True,
                 "initial_best_pair": 3, "next_pair_after_skip": 5, "initial_triple": 7}


def rebuild(run, d):
    root = run.parent
    p121, p120, p107, p108 = (root / f"round-{j}" for j in (121, 120, 107, 108))
    p105, p106 = root / "round-105", root / "round-106"
    r121, _, r107, r108, r105, r106 = [audited_parent(*x) for x in (
        (p121, R121_SHA), (p120, R120_SHA), (p107, R107_SHA), (p108, R108_SHA), (p105, R105_SHA), (p106, R106_SHA))]
    cert, tracks = provenance(root, r108, r107)
    name = NAMES[0]
    lines = tracks[name]
    old_receipt = read_json(p121 / "archive_receipt.json")
    p = p121 / "verified-forty-chord-frontier.json"
    assert digest(p) == old_receipt["frontier_sha256"] == d["R121_count_frontier_sha256"]
    assert digest(p121 / "verification.json") == d["R121_verification_sha256"] == old_receipt["verification_sha256"]
    assert d["R121_result_sha256"] == R121_SHA
    v = read_json(p)
    assert v["R121_result_sha256"] == R121_SHA and v["count_interval"] == [40, 50] and v["remaining_allocation"] == "open"
    for k in ("original_readouts", "original_reference_indices", "query_exact_nm", "target_P95_exact_nm",
              "registered_R39_acquisitions", "prior_R55_replay_ids", "loss_cap_exact"):
        assert d[k] == r121[k]
    files = {}

    def source(parent, descriptor, checked=None):
        q = parent / descriptor["file"]
        h = descriptor["sha256"]
        assert q.name == descriptor["file"] and digest(q) == h
        if checked is not None:
            assert h == checked["proof_files_sha256"][q.name]
        files[f"{parent.name}/{q.name}"] = h
        return read_json(q)

    old = v["last_track_evidence"]["segment_breakpoints"]
    small = (r106["graph_proofs"][name]["shared_directions"], r105["certificates"][name]["tracks"]["1"]["proofs"]["segment_breakpoints"])
    banks = []
    for t, (line, q, card, parent) in enumerate(zip(lines, old, small, (p106, p105), strict=True)):
        left = source(p121, q, read_json(p121 / "verification.json"))
        ids = line["ids"][1:-1]
        assert left["original_centers"] == ids and left["quota"] == QUOTA[t]
        merges = {e["omission_mask"]: (decode(e["loss_exact"]), e["source"], decode(e["segment_parameter_exact"]))
                  for e in left["catalog"]}
        right = source(parent, card, read_json(parent / "verification.json"))
        assert right["certificate"] == name
        assert (right["original_reference_indices"][1:-1] if t == 0 else right["centers"]) == ids
        records = right["one_and_two_point_witnesses"]
        assert len(records) == d["prior_short_witness_records"][t] == (1431, 1225)[t]
        for j, e in enumerate(records):
            C = e["omission_centers"]
            assert len(set(C)) == len(C) in (1, 2)
            source_label = f"{parent.name}/{card['file']}#record-{j}"
            add(merges, source_label, [(F(1), mask(ids.index(i) for i in C), decode(e["support_exact"]))])
        banks.append(merges)
    assert list(map(len, banks)) == d["matched_starting_catalog_sizes"] == [2302, 1424]

    configs = [set(), set()]
    for label, sha in sorted(r121["prior_support_sha256"].items()):
        p = root / label
        assert digest(p) == sha
        r = read_json(p)
        tag = int(p.parent.name[6:])
        entries = [(r["certificate"], r["track"], r["centers"], r["original_reference_indices"], r["support"])] if tag >= 119 else track_record(tag, r)
        for _, t, K, ids, _ in entries:
            assert ids == lines[t]["ids"]
            configs[t].add(tuple(sorted(K)))
    parents = read_json(p121 / "verification.json")
    for a in r121["actual_supports"]:
        p = source(p121, a, parents)
        configs[p["track"]].add(tuple(sorted(p["chosen_original_centers"])))
    for j, h in ((102, R102_SHA), (103, R103_SHA), (104, R104_SHA), (106, R106_SHA)):
        directory = root / f"round-{j}"
        result = audited_parent(directory, h)
        if j == 102:
            for t, r in result["tracks"].items():
                proof = source(directory, {"file": r["proof"], "sha256": r["proof_sha256"]})
                configs[int(t)].update(tuple(sorted(row["cover"]["selected_original_centers"])) for row in proof["iterations"])
        elif j == 103:
            for a in result["methods"].values():
                for r in a["queries"]:
                    proof = source(directory, {"file": r["support"], "sha256": r["support_sha256"]})
                    configs[1].add(tuple(sorted(proof["retained_original_centers"])))
        else:
            for row in result["queries" if j == 104 else "support_queries"]:
                proof = source(directory, row)
                if j == 104 or proof["direction"] == name:
                    configs[int(j == 104)].add(tuple(sorted(proof["retained_original_centers"])))
    assert files == d["prior_proofs_sha256"] and len(files) == 188
    omitted = []
    for t, (model, layouts) in enumerate(zip(lines, configs, strict=True)):
        ids = model["ids"][1:-1]
        assert all(set(K) <= set(ids) for K in layouts)
        masks = {mask(j for j, k in enumerate(ids) if k not in K) for K in layouts if len(ids) - len(K) in (2, 3)}
        omitted.append(sorted(masks))
    assert omitted == d["previously_solved_omission_masks"] and list(map(len, omitted)) == [48, 66]
    return cert, tracks, banks


def pair_only(test, centers, quota):
    g = test["proof"]
    avail = index_set(g["available_mask"], len(centers))
    adj = [index_set(m, len(centers)) for m in g["adjacency_masks"]]
    v = g["pair_only_decision"]
    required = len(centers) - quota
    omit = v["omitted_mask"]
    if omit is None:
        check_dag(v["proof_nodes"], v["proof_root"], avail, required, adj)
        return False
    subset = index_set(omit, len(centers))
    assert len(subset) == required and subset <= avail and all(subset - {i} <= adj[i] for i in subset)
    assert v["proof_root"] is None and not v["proof_nodes"]
    return True


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    exe = here / "p95_reference_compact_omission_witnesses.py"
    status, job = [read_json(run / name) for name in ("status.json", "job.json")]
    assert (status["pid"], status["identity"], status["return_code"]) == (21118, "12940808", 0)
    assert status["program"] == job["program"] == str(exe) and job["args"] == [str(run.parent / "round-121")]
    assert digest(exe) == d["program_sha256"] and digest(raw) == d["raw_archive_sha256"] == RAW_SHA
    assert digest(here / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(here / "theory.md") == d["theory_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] < d["total_seconds"] == 120
    assert (d["allocation"], d["target_direction"], d["original_budget"]) == ([15, 25], NAMES[0], 40)
    assert (d["per_LP_seconds"], d["auxiliary_slots_per_track_per_method"], d["per_track_search_seconds"],
            d["per_cover_query_seconds"], d["reserved_replay_seconds"]) == (4, 4, 3, 1.5, 20)
    assert not any(d[k] for k in ("new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored"))
    toy(d["controls"])
    cert, tracks, catalogs = rebuild(run, d)
    q, cap = [decode(d[k]) for k in ("query_exact_nm", "loss_cap_exact")]
    name = NAMES[0]
    assert radius(cert[name], cap) == q
    table = []
    for n in NAMES:
        for k in range(41):
            quota = k, 40 - k
            a = [z["floor"][n] for z, n in zip(tracks[n], quota, strict=True)]
            b = radius(cert[n], sum(a))
            table.append({"certificate": n, "allocation": list(quota), "track_floor_exact": exact(a),
                          "upper_exact_nm": encode_step(b), "strictly_excluded": b < q})
    files = {}
    assert table == registered(run, d["original_allocation_proof"], files)
    assert len(table) == d["original_allocations_replayed"] == 82
    assert [(a["certificate"], a["allocation"]) for a in table if not a["strictly_excluded"]] == [(name, [15, 25])]
    other = max(decode(v["upper_exact_nm"]) for v in table if v["strictly_excluded"])
    stats = Counter()
    minima = []
    for m in METHODS:
        r = d["prior_methods"][m]
        step, = r["steps"]
        assert step["step"] == 0 and not step["auxiliary"] and r["actual_candidate"] is None
        assert r["matched_seconds"] == d["prior_methods"][METHODS[0]]["matched_seconds"] > 0
        L = []
        for t, (ref, bank, line) in enumerate(zip(step["track_proofs"], catalogs, tracks[name], strict=True)):
            assert ref["file"] == f"{m}-0-track-{t}.json"
            p = registered(run, ref, files)
            lo, _ = track_minimum(p, line, bank, QUOTA[t])
            assert p["finite_minimum_resolved"] and p["lower_upper_exact"] == exact((lo, lo))
            L.append(lo)
            for test in p["trace"]:
                stats[test["status"]] += 1
                if test["status"] == "infeasible":
                    stats["cover_nodes"] += len(test["proof"]["master"]["proof_nodes"])
                    stats["pair_only_feasible"] += pair_only(test, line["ids"][1:-1], QUOTA[t])
        assert step["track_loss_lower_exact"] == exact(L)
        assert r["loss_lower_exact"] == encode_step(sum(L)) and sum(L) > cap and r["verdict"] == "excluded"
        assert r["global_40_radius_upper_exact_nm"] == encode_step(max(other, radius(cert[name], sum(L))))
        minima.append(L)
    assert stats == {"feasible": 24, "infeasible": 16, "cover_nodes": 2756, "pair_only_feasible": 16}
    assert minima[0] == minima[1] and d["three_point_strict_gain"] is False and not d["support_trials"]
    excluded_radius = max(other, radius(cert[name], sum(minima[0])))
    assert excluded_radius < q and d["budget_40_verdict"] == "excluded" and d["minimum_count_interval"] == [41, 50]
    assert set(files) == {p.name for p in run.glob("*-track-*.json")} | {"allocation-screen.json"}
    # A smaller per-track quota has at least the minimum support at a larger one.
    propagated = []
    for direction in NAMES:
        for left in range(42):
            quota = (left, 41 - left)
            loss = [max(line["floor"][k], minima[0][t] if direction == name and k <= QUOTA[t] else F(0))
                    for t, (line, k) in enumerate(zip(tracks[direction], quota, strict=True))]
            U = radius(cert[direction], sum(loss))
            propagated.append({"certificate": direction, "allocation": list(quota), "track_lower_exact": exact(loss),
                               "upper_exact_nm": encode_step(U), "strictly_excluded": U < q})
    assert len(propagated) == 84 and all(r["strictly_excluded"] for r in propagated)
    upper_41 = max(decode(r["upper_exact_nm"]) for r in propagated)
    p = run / "verified-41-allocation-propagation.json"
    atomic_json(p, {"source_count_interval": [41, 50], "propagated_count_interval": [42, 50],
                    "global_41_upper_exact_nm": encode_step(upper_41), "allocations": propagated})
    files[p.name] = digest(p)
    propagation_ref = {"file": p.name, "sha256": files[p.name]}
    p = run / "verified-compact-count-frontier.json"
    atomic_json(p, {"R122_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"], "count_interval": [41, 50],
                    "certificate": name, "allocation": [15, 25], "track_lower_exact": exact(minima[0]),
                    "loss_cap_exact": d["loss_cap_exact"], "global_40_upper_exact_nm": encode_step(excluded_radius),
                    "R89_15_25_upper_exact_nm": encode_step(radius(cert[name], sum(minima[0]))),
                    "R89_merged_track_proofs": d["prior_methods"][METHODS[0]]["steps"][0]["track_proofs"],
                    "propagated_count_interval": [42, 50], "global_41_upper_exact_nm": encode_step(upper_41),
                    "propagated_41_allocations": propagation_ref})
    files[p.name] = digest(p)
    acq = verify_acquisition_units(run.parent)
    assert acq["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert acq["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    assert read_json(run / "run.log") == {"stage": "complete", "budget_40_verdict": "excluded",
        "minimum_count_interval": [41, 50], "new_support_LPs": 0, "three_point_strict_gain": False}
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files, "proof_artifacts": len(files),
            "cover_decisions_replayed": 40, "cover_nodes_replayed": stats["cover_nodes"], "pair_only_feasible_at_rejected_trials": 16,
            "new_support_LPs": 0, "count_interval": [41, 50], "track_loss_lower": list(map(float, minima[0])),
            "total_loss_lower": float(sum(minima[0])), "loss_cap": float(cap), "global_40_upper_nm": float(excluded_radius),
            "R89_15_25_upper_nm": float(radius(cert[name], sum(minima[0]))),
            "global_41_upper_nm": float(upper_41), "propagated_count_interval": [42, 50], "allocations_at_41_replayed": 84,
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")}, **acq}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "raw", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = verify(args.run.resolve(), args.raw)
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
