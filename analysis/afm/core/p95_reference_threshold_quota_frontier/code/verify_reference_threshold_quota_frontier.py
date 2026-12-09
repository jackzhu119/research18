"""Replay R124's gates, full minima and the three complete allocation ledgers."""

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
from verify_reference_compact_omission_witnesses import RESULT_SHA as R122_SHA, pair_only
from verify_reference_fifty_chord_budget import radius
from verify_reference_forty_chord_feasibility import exact, registered, track_minimum, verify_cut
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA, allocation_rows
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance


RESULT_SHA = "d18b72c7ae033fc98f416259ddab3bbe89877b9ae7a9a4118527dfa05f93f7e5"
METHODS = ("full_minimum", "single_gate")
BUDGETS = tuple(range(43, 50))


def control(saved):
    rows = [(0, F(1, 4)), (0, F(1, 2)), (1, F(1, 4)), (1, F(0))]
    claims = []
    scores = {frozenset({0}): F(1, 4), frozenset({0, 1, 2}): F(1, 2)}
    for k, q in rows:
        choices = list(combinations(range(3), k))
        val = min(max([F(0), *[s for V, s in scores.items() if V.isdisjoint(S)]]) for S in choices)
        dec = "feasible" if val <= q else "infeasible"
        bump = min(x for x in scores.values() if x > q) if val > q else F(0)
        claims.append({"quota": k, "target_exact": encode_step(q), "decision": dec, "brute_minimum_exact": encode_step(val),
                       "gate_lower_exact": encode_step(bump), "layouts": len(choices)})
    assert claims[1]["brute_minimum_exact"] == claims[1]["target_exact"]
    assert saved == {"toy_cases": claims, "query_equality_retained": True}


def prepare(run, d):
    root = run.parent
    p = root / "round-123"
    q = root / "round-122"
    r123, r122, r107, r108 = [audited_parent(*x) for x in ((p, R123_SHA), (q, R122_SHA),
        (root / "round-107", R107_SHA), (root / "round-108", R108_SHA))]
    cert, lines = provenance(root, r108, r107)
    seals = read_json(p / "verification.json")["proof_files_sha256"]
    archive = read_json(p / "archive_receipt.json")
    ref = p / "verified-high-order-count-frontier.json"
    assert digest(ref) == seals[ref.name] == archive["frontier_sha256"] == d["R123_frontier_sha256"]
    assert d["R123_result_sha256"] == R123_SHA and d["R123_review_sha256"] == archive["verification_sha256"]
    f = read_json(ref)
    assert f["R123_result_sha256"] == R123_SHA and f["count_interval"] == d["original_count_interval"] == [43, 50]
    assert f["query_exact_nm"] == d["query_exact_nm"]
    for key in ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
                "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert r123[key] == r122[key] == d[key]
    cat, start = {}, {}
    assert len(d["input_catalog_proofs"]) == 4
    for n, models in lines.items():
        cat[n], start[n] = [], []
        for t, line in enumerate(models):
            tag = f"{n}/{t}"
            desc = f["full_catalog_sources"][tag]
            artifact = p / desc["file"]
            assert desc == d["input_catalog_proofs"][tag] and digest(artifact) == desc["sha256"] == seals[artifact.name]
            data = read_json(artifact)
            assert data["original_centers"] == line["ids"][1:-1]
            C = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"])) for a in data["catalog"]}
            assert len(C) == len(data["catalog"]) == r123["masks"]["all_witnesses"][n][t]
            assert all(0 <= m < 1 << len(data["original_centers"]) for m in C)
            v = list(map(decode, f["combined_lower_profiles_exact"][n][t]))
            assert all(0 < x <= y <= line["zero"] for x, y in zip(line["floor"], v, strict=True))
            assert all(a >= b for a, b in zip(v, v[1:]))
            cat[n].append(C)
            start[n].append(v)
    old = q / "verified-compact-count-frontier.json"
    assert digest(old) == f["prior_R122_frontier_sha256"] == read_json(q / "archive_receipt.json")["frontier_sha256"]
    witness = read_json(old)
    known = {tuple(k) for k in f["resolved_track_keys"]}
    known.update((witness["certificate"], t, k) for t, k in enumerate(witness["allocation"]))
    assert sorted(known) == list(map(tuple, d["known_exact_track_keys"])) and len(known) == 14
    ledger = p / f["combined_ledger"]["file"]
    assert digest(ledger) == f["combined_ledger"]["sha256"] == seals[ledger.name]
    ledger_rows = [r for r in read_json(ledger) if r["total"] in BUDGETS]
    return cert, lines, cat, start, known, ledger_rows


def plan_for(rows, known, cert, query):
    open_rows = [r for r in rows if not r["strictly_excluded"]]
    keys = {(r["certificate"], t, q) for r in open_rows for t, q in enumerate(r["allocation"])} - known
    plan = []
    for n, t, k in keys:
        r = min((z for z in open_rows if z["certificate"] == n and z["allocation"][t] == k), key=lambda z: z["total"])
        c = cert[n]
        max_loss = c["margin"] * c["norm"] / query - c["extra"] * c["norm"]
        partner = decode(r["track_lower_exact"][1 - t])
        need = max_loss - partner
        assert radius(c, need + partner) == query and need >= decode(r["track_lower_exact"][t])
        n_cases = sum(z["certificate"] == n and z["allocation"][t] <= k for z in open_rows)
        rank = (r["total"], -n_cases, n, t, k)
        plan.append((rank, {"certificate": n, "track": t, "quota": k, "first_open_total": r["total"],
              "related_allocation": r["allocation"], "propagated_open_cases": n_cases,
              "frozen_total_loss_cap_exact": encode_step(max_loss), "frozen_partner_lower_exact": encode_step(partner),
              "track_gate_exact": encode_step(need)}))
    return [r for _, r in sorted(plan)[:12]]


def replay(run, d, plan, data, start, files):
    tracks, bank = data
    bounds = {m: {n: [list(v) for v in X] for n, X in start.items()} for m in METHODS}
    visits, covers = Counter(), Counter()
    times = dict.fromkeys(METHODS, 0.)
    new_exact = []
    slots = [(i, r, m) for i, r in enumerate(plan, 1) for m in METHODS]
    for s, (i, key, m) in zip(d["searches"], slots, strict=True):
        assert s["method"] == m and s["slot"] == i and all(s[k] == v for k, v in key.items())
        n, t, k = key["certificate"], key["track"], key["quota"]
        assert s["proof"]["file"] == f"{m}-{i:02d}-track-{t}.json"
        q = registered(run, s["proof"], files)
        floor = bounds[m][n][t]
        line = {**tracks[n][t], "floor": floor}
        C = bank[n][t]
        centers = line["ids"][1:-1]
        gate = decode(key["track_gate_exact"])
        if m == METHODS[0]:
            bound, _ = track_minimum(q, line, C, k)
            assert q["finite_minimum_resolved"] and s["status"] == "resolved" and s["cover_decisions"] == len(q["trace"])
            tests = q["trace"]
            new_exact.append([n, t, k])
        else:
            assert q["quota"] == k and q["original_centers"] == centers and q["target_exact"] == key["track_gate_exact"]
            assert q["starting_floor_exact"] == encode_step(floor[k]) and floor[k] <= gate
            tests = [q["test"]]
            verify_cut(q["test"], C, gate, centers, k)
            assert q["decision"] == s["status"] == q["test"]["status"]
            assert q["cover_decisions"] == s["cover_decisions"] == 1
            if q["decision"] == "infeasible":
                extra = min(e[0] for e in C.values() if e[0] > gate)
                assert q["next_higher_exact"] == encode_step(extra) and extra > gate
                bound = extra
            else:
                assert q["decision"] == "feasible" and q["next_higher_exact"] is None
                bound = floor[k]
            assert q["certified_lower_exact"] == encode_step(bound)
        visits.update((m, x["status"]) for x in tests)
        for a in tests:
            if a["status"] == "infeasible":
                pair_only(a, centers, k)
                covers[m] += len(a["proof"]["master"]["proof_nodes"])
        assert encode_step(bound) == s["certified_lower_exact"] and bound >= floor[k]
        for h in range(k + 1):
            floor[h] = max(floor[h], bound)
        assert 0 < s["elapsed_seconds"] <= d["per_track_seconds"]
        times[m] += s["elapsed_seconds"]
    counts = {m: sum(c for (n, _), c in visits.items() if n == m) for m in METHODS}
    assert counts == d["cover_decisions_by_method"] == {METHODS[0]: 118, METHODS[1]: 12}
    assert visits[(METHODS[1], "infeasible")] == visits[(METHODS[1], "feasible")] == 6
    assert d["spent_seconds"] == times and all(v <= d["matched_seconds_per_method"] for v in times.values())
    union = {n: [[max(x) for x in zip(*(bounds[m][n][t] for m in METHODS), strict=True)] for t in (0, 1)] for n in NAMES}
    return {**bounds, "combined": union}, visits, covers, new_exact


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    code = here / "p95_reference_threshold_quota_frontier.py"
    s, j = [read_json(run / k) for k in ("status.json", "job.json")]
    assert (s["pid"], s["identity"], s["return_code"]) == (21620, "13673081", 0)
    assert s["program"] == j["program"] == str(code) and j["args"] == [str(run.parent / "round-123")]
    assert digest(code) == d["program_sha256"] and digest(raw) == d["raw_archive_sha256"] == RAW_SHA
    assert digest(run / "protocol.md") == digest(here / "protocol.md") == d["protocol_sha256"]
    assert digest(here / "theory.md") == d["theory_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] < d["total_seconds"] == 120
    assert (d["original_budgets"], d["matched_track_slots"], d["per_track_seconds"], d["per_cover_seconds"],
            d["reserved_replay_seconds"]) == (list(BUDGETS), 12, 3, 1.5, 20)
    assert not any(d[k] for k in ("new_support_LPs", "new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored"))
    control(d["controls"])
    cert, lines, bank, start, known, inherited = prepare(run, d)
    query = decode(d["query_exact_nm"])
    files = {}
    rows, before = allocation_rows(cert, start, BUDGETS, query)
    assert rows == inherited == registered(run, d["original_ledger"], files)
    assert d["original_budget_bounds"] == before and len(rows) == d["original_allocation_cases"] == 658
    origin = sum(v["strictly_excluded"] for v in rows)
    assert origin == 540
    plan = plan_for(rows, known, cert, query)
    assert plan == registered(run, d["query_plan"], files) and len(plan) == 12
    assert [a["related_allocation"] for a in plan[:2]] == [[10, 33], [9, 34]]
    matrices, visits, cover_nodes, new = replay(run, d, plan, (lines, bank), start, files)
    latest = {}
    for m, profiles in matrices.items():
        table, b = allocation_rows(cert, profiles, BUDGETS, query)
        assert table == registered(run, d["final_ledgers"][m], files) and b == d["final_budget_bounds"][m]
        first = min([50, *[r["total"] for r in table if not r["strictly_excluded"]]])
        open_rows = [r for r in table if r["total"] == first and not r["strictly_excluded"]]
        latest[m] = {"first_unexcluded": first, "unexcluded_at_boundary": open_rows,
                     "additional_exclusions": sum(r["strictly_excluded"] for r in table) - origin}
        assert first == 44 and b[0]["unexcluded"] == 0 and decode(b[0]["upper_exact_nm"]) < query
    assert latest == d["method_endpoints"] and d["both_43_excluded"]
    assert [latest[m]["additional_exclusions"] for m in (*METHODS, "combined")] == [16, 6, 16]
    ci = [latest["combined"]["first_unexcluded"], 50]
    assert ci == d["certification_count_interval"] == [44, 50]
    survivors = latest["combined"]["unexcluded_at_boundary"]
    assert [(r["certificate"], r["allocation"]) for r in survivors] == [(NAMES[0], [16, 28]), (NAMES[0], [17, 27])]
    p = run / "verified-threshold-count-frontier.json"
    atomic_json(p, {"R124_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"], "count_interval": ci,
                    "combined_ledger": d["final_ledgers"]["combined"], "remaining_at_44": survivors,
                    "resolved_track_keys": sorted([list(x) for x in known] + new),
                    "combined_lower_profiles_exact": {n: list(map(exact, v)) for n, v in matrices["combined"].items()},
                    "prior_R123_full_catalog_sources": d["input_catalog_proofs"],
                    "R123_frontier_sha256": d["R123_frontier_sha256"],
                    "certified_43_upper_exact_nm": d["final_budget_bounds"]["combined"][0]["upper_exact_nm"]})
    files[p.name] = digest(p)
    assert read_json(run / "run.log") == {"stage": "complete", "count_interval": [44, 50],
        "both_43_excluded": True, "cover_decisions_by_method": d["cover_decisions_by_method"]}
    unit = verify_acquisition_units(run.parent)
    assert unit["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert unit["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files, "proof_artifacts": len(files),
            "allocation_cases_replayed": len(rows), "matched_track_slots": 24, "cover_decisions_by_method": d["cover_decisions_by_method"],
            "cover_nodes_replayed_by_method": dict(cover_nodes),
            "infeasible_decisions_by_method": {m: visits[(m, "infeasible")] for m in METHODS},
            "extra_exclusions": [16, 6, 16], "count_interval": ci,
            "certified_43_upper_nm_by_method": {m: float(decode(d["final_budget_bounds"][m][0]["upper_exact_nm"])) for m in METHODS},
            "combined_44_open": len(survivors),
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")}, **unit}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "raw", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    out = verify(a.run.resolve(), a.raw)
    atomic_json(a.output, out)
    print(json.dumps({k: v for k, v in out.items() if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
