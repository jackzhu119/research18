"""Independently replay the R123 exact cover proofs and all 744 original cases."""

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
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_compact_omission_witnesses import RESULT_SHA as R122_SHA
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA, radius
from verify_reference_forty_chord_feasibility import (
    RESULT_SHA as R121_SHA, add, exact, line_samples, registered, sources, track_minimum,
)
from verify_reference_pending_additions import NAMES
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA, R105_SHA
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "cb42178c66733c2b32e67ff6ef564310adbc20a68fe5595ddaadd6b44f365c7a"
METHODS = ("short_witnesses", "all_witnesses")
BUDGETS = tuple(range(42, 50))


def toy(d):
    caps = [{1: F(1, 4), 7: F(1)}, {2: F(1, 4), 7: F(1)}]
    results = []
    O = set(range(6))
    full = []
    for k in range(3):
        full.append(list(combinations(O, k)))
    assert sum(map(len, full)) == 22
    for m in METHODS:
        optima = []
        for layouts in full:
            losses = []
            for K in layouts:
                row = [sum(1 << (i % 3) for i in K if i // 3 == t) for t in (0, 1)]
                losses.append(sum(max([F(0), *[x for u, x in C.items() if not u & k and
                                              (u.bit_count() <= 2 or m == METHODS[1])]])
                                  for k, C in zip(row, caps, strict=True)))
            optima.append(min(losses))
        results.append(optima)
    q = F(1, 2)
    assert results == [[q, F(1, 4), F(0)], [F(2), F(1), F(0)]]
    assert d == {"allowed_loss_exact": encode_step(q), "optima_exact": list(map(exact, results)),
                 "track_layouts_checked_per_mode": 16, "joint_zero_one_two_cases": 22, "equality_allowed": True}


def archive_inputs(run, d):
    root = run.parent
    p122, p121, p120, p106, p105 = (root / f"round-{j}" for j in (122, 121, 120, 106, 105))
    r122, r121, r120, r106, r105 = [audited_parent(*a) for a in (
        (p122, R122_SHA), (p121, R121_SHA), (p120, R120_SHA), (p106, R106_SHA), (p105, R105_SHA))]
    root_hash = read_json(p122 / "archive_receipt.json")
    assert d["R122_result_sha256"] == R122_SHA and d["R122_verification_sha256"] == root_hash["verification_sha256"]
    q = p122 / "verified-compact-count-frontier.json"
    assert digest(q) == d["R122_frontier_sha256"] == root_hash["frontier_sha256"]
    v = read_json(q)
    assert v["R122_result_sha256"] == R122_SHA and v["propagated_count_interval"] == d["original_count_interval"] == [42, 50]
    for k in ("query_exact_nm", "original_readouts", "target_P95_exact_nm", "original_reference_indices",
              "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert d[k] == r122[k] == r121[k] == r120[k]
    assert v["query_exact_nm"] == d["query_exact_nm"]
    qi = decode(d["query_exact_nm"])
    assert decode(r120["global_50_interval_exact_nm"][0]) >= qi
    cert, lines, vectors, _ = sources(p121, r121)
    seals = dict(r121["prior_support_sha256"])

    def read_sealed(parent, card):
        p = parent / card["file"]
        old = read_json(parent / "verification.json")
        sig = card["sha256"]
        assert sig == old["proof_files_sha256"][p.name] == digest(p)
        seals[f"{parent.name}/{p.name}"] = sig
        return read_json(p)

    discarded = [[], []]
    reused = {a["source"] for z in r121["completed_methods"]["segment_breakpoints"]["steps"] for a in z.get("actual_supports", [])}
    for r in r121["actual_supports"]:
        s = read_sealed(p121, r)
        t = s["track"]
        _, u, _, _ = support_read(lines[NAMES[0]][t], s["chosen_original_centers"], s["support"])
        assert r["source"] not in vectors[t]
        vectors[t][r["source"]] = u
        if r["source"] not in reused:
            discarded[t].append(r["source"])
    assert list(map(len, vectors)) == [348, 124] and discarded == [[], ["round-121/actual-support-004.json#1"]]
    bank = {n: [{}, {}] for n in NAMES}
    n0, n1 = NAMES
    p90 = [r106["graph_proofs"][n1]["shared_directions"], r105["certificates"][n1]["tracks"]["1"]["proofs"]["segment_breakpoints"]]
    source_sizes, samples, short_counts = [], [], []
    for t, (row, name, parent) in enumerate(zip(v["R89_merged_track_proofs"], p90, (p106, p105), strict=True)):
        a = read_sealed(p122, row)
        assert a["original_centers"] == lines[n0][t]["ids"][1:-1]
        for w in a["catalog"]:
            add(bank[n0][t], w["source"], [(decode(w["segment_parameter_exact"]), w["omission_mask"], decode(w["loss_exact"]))])
        source_sizes.append(len(bank[n0][t]))
        for s in discarded[t]:
            add(bank[n0][t], s, line_samples(lines[n0][t], vectors[t][s]))
        q = read_sealed(parent, name)
        centers = lines[n1][t]["ids"][1:-1]
        assert (q["original_reference_indices"][1:-1] if t == 0 else q["centers"]) == centers and q["certificate"] == n1
        count = 0
        for e, u in vectors[t].items():
            states = line_samples(lines[n1][t], u)
            count += len(states)
            add(bank[n1][t], e, states)
        samples.append(count)
        for j, e in enumerate(q["one_and_two_point_witnesses"]):
            C = e["omission_centers"]
            assert len(set(C)) == len(C) in (1, 2)
            key = sum(1 << centers.index(i) for i in C)
            add(bank[n1][t], f"{parent.name}/{name['file']}#record-{j}", [(F(1), key, decode(e["support_exact"]))])
        short_counts.append(len(q["one_and_two_point_witnesses"]))
    assert len(seals) == 472 and seals == d["input_artifacts_sha256"]
    assert d["build"] == {"vectors_by_track": [348, 124], "R89_reused_masks": source_sizes,
                          "R89_extra_vector_sources": discarded, "R90_segment_points_by_track": samples,
                          "R90_short_records_by_track": short_counts}
    p = p122 / v["propagated_41_allocations"]["file"]
    assert digest(p) == v["propagated_41_allocations"]["sha256"] == root_hash["allocation_41_sha256"]
    return cert, lines, bank, v, read_json(p)


def allocation_rows(cert, profiles, budgets, query):
    cases, stats = [], []
    for b in budgets:
        rows = []
        for n in NAMES:
            for a in range(b + 1):
                z = [profiles[n][0][a], profiles[n][1][b - a]]
                U = radius(cert[n], sum(z))
                rows.append({"certificate": n, "total": b, "allocation": [a, b - a], "track_lower_exact": exact(z),
                             "upper_exact_nm": encode_step(U), "strictly_excluded": U < query})
        high = max(decode(r["upper_exact_nm"]) for r in rows)
        stats.append({"total": b, "upper_exact_nm": encode_step(high), "unexcluded": sum(not r["strictly_excluded"] for r in rows),
                      "original_cases": len(rows)})
        cases.extend(rows)
    assert all(decode(a["upper_exact_nm"]) <= decode(b["upper_exact_nm"]) for a, b in zip(stats, stats[1:]))
    return cases, stats


def planned(original, n0, inherited_slots):
    rest = [x for x in original if not x["strictly_excluded"]]
    d = {}
    for z in rest:
        for t, k in enumerate(z["allocation"]):
            n = z["certificate"]
            if n != n0 or k != inherited_slots[t]:
                d.setdefault((n, t, k), []).append(z["total"])
    found = []
    for (n, t, k), b in d.items():
        gain = sum(z["certificate"] == n and z["allocation"][t] <= k for z in rest)
        obj = {"certificate": n, "track": t, "quota": k, "first_open_total": min(b), "propagated_open_cases": gain}
        found.append(((min(b), -gain, n, t, k), obj))
    return [x[1] for x in sorted(found)[:12]]


def apply_searches(run, d, base, lines, library, plan, files):
    criteria = {m: {n: [list(v) for v in tracks] for n, tracks in base.items()} for m in METHODS}
    design = [(i, row, mode) for i, row in enumerate(plan, 1) for mode in METHODS]
    stats = Counter()
    saves, time = {}, dict.fromkeys(METHODS, 0.)
    count = Counter()
    for s, (i, key, m) in zip(d["searches"], design, strict=True):
        assert all(s[z] == v for z, v in key.items())
        assert s["method"] == m and s["slot"] == i and s["status"] == "searched" and s["resolved"]
        assert 0 < s["elapsed_seconds"] < d["per_track_seconds"]
        n, t, k = [key[z] for z in ("certificate", "track", "quota")]
        X = criteria[m][n][t]
        ref = s["proof"]
        assert ref["file"] == f"{m}-{i:02d}-track-{t}.json"
        q = registered(run, ref, files)
        lo, _ = track_minimum(q, {**lines[n][t], "floor": X}, library[m][n][t], k)
        assert q["finite_minimum_resolved"] and q["lower_upper_exact"] == exact((lo, lo))
        assert s["certified_lower_exact"] == encode_step(lo)
        for a in range(k + 1):
            X[a] = max(X[a], lo)
        for row in q["trace"]:
            stats[row["status"]] += 1
            if row["status"] == "infeasible":
                stats["cover_nodes"] += len(row["proof"]["master"]["proof_nodes"])
        time[m] += s["elapsed_seconds"]
        count[m] += 1
        if m == METHODS[1]:
            saves.setdefault(f"{n}/{t}", ref)
    assert count == d["resolved_track_slots"] == dict.fromkeys(METHODS, 12)
    assert d["spent_seconds"] == time and all(v < d["matched_seconds_per_method"] for v in time.values())
    assert stats["time_limit"] == 0 and len(saves) == 4
    combined = {}
    for n in NAMES:
        combined[n] = [[max(x) for x in zip(*(criteria[m][n][t] for m in METHODS), strict=True)] for t in (0, 1)]
    return {**criteria, "combined": combined}, stats, saves


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    exe = here / "p95_reference_high_order_count_frontier.py"
    s, j = [read_json(run / fn) for fn in ("status.json", "job.json")]
    assert (s["pid"], s["identity"], s["return_code"]) == (21351, "13292302", 0)
    assert s["program"] == j["program"] == str(exe) and j["args"] == [str(run.parent / "round-122")]
    assert digest(exe) == d["program_sha256"] and digest(raw) == d["raw_archive_sha256"] == RAW_SHA
    assert digest(here / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(here / "theory.md") == d["theory_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] <= d["total_seconds"] == 120
    assert (d["per_track_seconds"], d["per_cover_seconds"], d["matched_track_slots"], d["reserved_replay_seconds"]) == (3, 1.5, 12, 20)
    assert d["original_budgets"] == list(BUDGETS)
    assert not any(d[k] for k in ("new_support_LPs", "new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored"))
    toy(d["controls"])
    cert, lines, all_rows, v, proof_41 = archive_inputs(run, d)
    bank = {METHODS[0]: {n: [{m: v for m, v in C.items() if m.bit_count() <= 2} for C in tracks] for n, tracks in all_rows.items()},
            METHODS[1]: all_rows}
    assert d["masks"] == {m: {n: list(map(len, tracks)) for n, tracks in z.items()} for m, z in bank.items()}
    n0 = v["certificate"]
    quotas = v["allocation"]
    assert n0 == NAMES[0] and quotas == [15, 25]
    base = {}
    for n, seq in lines.items():
        base[n] = [[max(x, decode(v["track_lower_exact"][t])) if n == n0 and i <= quotas[t] else x
                    for i, x in enumerate(line["floor"])] for t, line in enumerate(seq)]
    query = decode(d["query_exact_nm"])
    q, _ = allocation_rows(cert, base, (41,), query)
    assert [{k: v for k, v in y.items() if k != "total"} for y in q] == proof_41["allocations"]
    assert len(q) == 84 and all(x["strictly_excluded"] for x in q)
    files = {}
    initial, summary = allocation_rows(cert, base, BUDGETS, query)
    assert initial == registered(run, d["original_ledger"], files) and summary == d["original_budget_bounds"]
    assert len(initial) == d["original_allocation_cases"] == 744 and sum(a["strictly_excluded"] for a in initial) == d["original_excluded_cases"] == 592
    plan = planned(initial, n0, quotas)
    assert plan == registered(run, d["query_plan"], files) and len(plan) == 12
    models, stats, catalogs = apply_searches(run, d, base, lines, bank, plan, files)
    selections, first, remaining = {}, {}, {}
    for m, lower in models.items():
        table, b = allocation_rows(cert, lower, BUDGETS, query)
        assert table == registered(run, d["final_ledgers"][m], files) and b == d["final_budgets"][m]
        first[m] = next((r["total"] for r in b if r["unexcluded"]), 50)
        selections[m] = {i for i, x in enumerate(table) if x["strictly_excluded"]}
        remaining[m] = [x for x in table if x["total"] == first[m] and not x["strictly_excluded"]]
    hi_extra = len(selections[METHODS[1]] - selections[METHODS[0]])
    lo_extra = len(selections[METHODS[0]] - selections[METHODS[1]])
    ci = [first["combined"], 50]
    assert d["full_only_excluded_cases"] == hi_extra == 34 and d["short_only_excluded_cases"] == lo_extra == 0
    assert first == d["first_unexcluded_budget"] == {METHODS[0]: 42, METHODS[1]: 43, "combined": 43}
    assert d["certification_count_interval"] == ci == [43, 50]
    assert [(a["certificate"], a["allocation"]) for a in remaining["combined"]] == [(NAMES[0], [9, 34]), (NAMES[0], [10, 33])]
    x42 = d["final_budgets"]["combined"][0]
    assert x42["total"] == 42 and x42["unexcluded"] == 0 and decode(x42["upper_exact_nm"]) < query
    assert read_json(run / "run.log") == {"stage": "complete", "count_interval": ci,
        "full_only_excluded_cases": 34, "track_slots": 24}
    p = run / "verified-high-order-count-frontier.json"
    atomic_json(p, {"R123_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"],
                    "count_interval": ci, "certified_42_radius_upper_exact_nm": x42["upper_exact_nm"],
                    "original_case_count": len(initial),
                    "combined_ledger": d["final_ledgers"]["combined"], "remaining_at_43": remaining["combined"],
                    "combined_lower_profiles_exact": {n: list(map(exact, seq)) for n, seq in models["combined"].items()},
                    "resolved_track_keys": [[t["certificate"], t["track"], t["quota"]] for t in plan],
                    "full_catalog_sources": catalogs, "prior_R122_frontier_sha256": d["R122_frontier_sha256"]})
    files[p.name] = digest(p)
    acq = verify_acquisition_units(run.parent)
    assert acq["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert acq["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files, "proof_artifacts": len(files),
            "original_allocations_replayed": len(initial), "cover_decisions_replayed": stats["feasible"] + stats["infeasible"],
            "infeasible_decisions_replayed": stats["infeasible"], "cover_nodes_replayed": stats["cover_nodes"],
            "resolved_slots": 24, "full_only_exclusions": hi_extra, "new_support_LPs": 0,
            "count_interval": ci, "certified_42_radius_upper_nm": float(decode(x42["upper_exact_nm"])),
            "unexcluded_at_43": len(remaining["combined"]),
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")}, **acq}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "raw", "output"):
        parser.add_argument(field, type=Path)
    a = parser.parse_args()
    report = verify(a.run.resolve(), a.raw)
    atomic_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
