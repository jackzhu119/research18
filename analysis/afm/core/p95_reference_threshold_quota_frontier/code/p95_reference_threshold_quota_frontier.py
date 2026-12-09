"""Compare full finite optimization and direct gates on the remaining AFM counts."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_forty_chord_feasibility import COVER_SECONDS, TRACK_SEARCH_SECONDS, cut_trial, exact, finite_minimum
from p95_reference_high_order_count_frontier import ledger
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_compact_omission_witnesses import RESULT_SHA as R122_SHA
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance


METHODS = ("full_minimum", "single_gate")
BUDGETS = tuple(range(43, 50))
MAX_SLOTS = 12
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20


def gate_certificate(line, quota, catalog, target, deadline):
    floor = line["floor"][quota]
    ids = line["ids"][1:-1]
    p = {"quota": quota, "original_centers": ids, "target_exact": encode_step(target),
         "starting_floor_exact": encode_step(floor)}
    if floor > target:
        return {**p, "decision": "inherited_strict", "certified_lower_exact": encode_step(floor),
                "cover_decisions": 0, "next_higher_exact": None}
    result = cut_trial(catalog, target, len(ids), quota, deadline)
    value = None
    lower = floor
    if result["status"] == "infeasible":
        value = min(score for score, _, _ in catalog.values() if score > target)
        lower = max(floor, value)
        assert lower > target
    return {**p, "decision": result["status"], "certified_lower_exact": encode_step(lower), "test": result,
            "cover_decisions": 1, "next_higher_exact": None if value is None else encode_step(value)}


def controls():
    model = {"ids": list(range(5)), "floor": [F(0)] * 4}
    simple = {1: (F(1, 4), "toy", F(1)), 7: (F(1, 2), "toy", F(1))}
    result = []
    cases = [(0, F(1, 4), "infeasible", F(1, 2)),
             (0, F(1, 2), "feasible", F(0)),
             (1, F(1, 4), "feasible", F(0)),
             (1, F(0), "feasible", F(0))]
    for quota, target, decision, bump in cases:
        d = gate_certificate(model, quota, simple, target, time.monotonic() + TRACK_SEARCH_SECONDS)
        groups = list(combinations(range(3), quota))
        brute = min(max([F(0), *[v[0] for m, v in simple.items() if not any((1 << j) & m for j in K)]]) for K in groups)
        assert d["decision"] == decision and decode(d["certified_lower_exact"]) == bump <= brute
        assert (brute <= target) == (decision == "feasible")
        result.append({"quota": quota, "target_exact": encode_step(target), "decision": decision,
                       "brute_minimum_exact": encode_step(brute), "gate_lower_exact": encode_step(bump),
                       "layouts": len(groups)})
    assert result[0]["brute_minimum_exact"] == result[1]["target_exact"]
    return {"toy_cases": result, "query_equality_retained": True}


def load(parent, old, frontier, review):
    root = parent.parent
    p107, p108, p122 = (root / f"round-{n}" for n in (107, 108, 122))
    q107, q108, q122 = [audited_parent(*v) for v in ((p107, R107_SHA), (p108, R108_SHA), (p122, R122_SHA))]
    cert, lines = provenance(root, q108, q107)
    assert old["query_exact_nm"] == q122["query_exact_nm"] == frontier["query_exact_nm"]
    assert old["target_P95_exact_nm"] == q122["target_P95_exact_nm"] == q108["target_P95_exact_nm"]
    assert old["original_reference_indices"] == q122["original_reference_indices"] == q108["original_reference_indices"]
    old122 = p122 / "verified-compact-count-frontier.json"
    assert digest(old122) == frontier["prior_R122_frontier_sha256"] == read_json(p122 / "archive_receipt.json")["frontier_sha256"]
    witnesses = read_json(old122)
    known = {tuple(k) for k in frontier["resolved_track_keys"]}
    known.update((witnesses["certificate"], t, v) for t, v in enumerate(witnesses["allocation"]))
    assert len(known) == 14
    libs, bounds, seal = {}, {}, {}
    for n in NAMES:
        libs[n], bounds[n] = [], []
        for t, line in enumerate(lines[n]):
            co = frontier["full_catalog_sources"][f"{n}/{t}"]
            p = parent / co["file"]
            assert digest(p) == co["sha256"] == review["proof_files_sha256"][p.name]
            saved = read_json(p)
            assert saved["original_centers"] == line["ids"][1:-1]
            catalog = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"]))
                       for a in saved["catalog"]}
            assert len(catalog) == len(saved["catalog"]) and len(catalog) == old["masks"]["all_witnesses"][n][t]
            assert all(0 <= m < 1 << len(saved["original_centers"]) for m in catalog)
            L = list(map(decode, frontier["combined_lower_profiles_exact"][n][t]))
            assert len(L) == len(line["floor"]) and all(L[i] >= L[i + 1] for i in range(len(L) - 1))
            assert all(0 < a <= v <= line["zero"] for a, v in zip(line["floor"], L, strict=True))
            libs[n].append(catalog)
            bounds[n].append(L)
            seal[f"{n}/{t}"] = co
    q = parent / frontier["combined_ledger"]["file"]
    assert digest(q) == frontier["combined_ledger"]["sha256"] == review["proof_files_sha256"][q.name]
    initial = [z for z in read_json(q) if z["total"] in BUDGETS]
    new, summary = ledger(cert, bounds, BUDGETS, decode(old["query_exact_nm"]))
    assert new == initial and len(initial) == 658
    return cert, lines, libs, bounds, known, initial, summary, seal


def freeze(initial, known, cert, query):
    remaining = [r for r in initial if not r["strictly_excluded"]]
    available = {}
    for r in remaining:
        n = r["certificate"]
        for t, q in enumerate(r["allocation"]):
            key = n, t, q
            if key not in known:
                available.setdefault(key, r)
    plan = []
    for (n, t, k), r in available.items():
        c = cert[n]
        allowed = (c["margin"] / query - c["extra"]) * c["norm"]
        assert allowed > 0
        other = decode(r["track_lower_exact"][1 - t])
        target = allowed - other
        assert target >= decode(r["track_lower_exact"][t])
        support = sum(x["certificate"] == n and x["allocation"][t] <= k for x in remaining)
        p = {"certificate": n, "track": t, "quota": k, "first_open_total": r["total"],
             "related_allocation": r["allocation"], "propagated_open_cases": support,
             "frozen_total_loss_cap_exact": encode_step(allowed), "frozen_partner_lower_exact": encode_step(other),
             "track_gate_exact": encode_step(target)}
        plan.append(p)
    plan.sort(key=lambda r: (r["first_open_total"], -r["propagated_open_cases"], r["certificate"], r["track"], r["quota"]))
    return plan[:MAX_SLOTS]


def run(parent, output):
    now = time.monotonic
    start = now()
    here = Path(__file__).resolve().parent
    old = audited_parent(parent, R123_SHA)
    query = decode(old["query_exact_nm"])
    receipt, review = [read_json(parent / n) for n in ("archive_receipt.json", "verification.json")]
    p = parent / "verified-high-order-count-frontier.json"
    assert digest(p) == receipt["frontier_sha256"] == review["proof_files_sha256"][p.name]
    frontier = read_json(p)
    assert frontier["R123_result_sha256"] == R123_SHA and frontier["count_interval"] == [43, 50]
    assert digest(RAW_ARCHIVE) == old["raw_archive_sha256"] == RAW_SHA
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {k: old[k] for k in ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
             "registered_R39_acquisitions", "prior_R55_replay_ids", "raw_archive_sha256", "new_real_acquisitions",
             "new_support_LPs", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored")}
    state.update(R123_result_sha256=R123_SHA, R123_review_sha256=receipt["verification_sha256"],
                 R123_frontier_sha256=receipt["frontier_sha256"], program_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(here / "protocol.md"), theory_sha256=digest(here / "theory.md"),
                 original_count_interval=frontier["count_interval"], original_budgets=list(BUDGETS),
                 matched_track_slots=MAX_SLOTS, per_track_seconds=TRACK_SEARCH_SECONDS,
                 per_cover_seconds=COVER_SECONDS, total_seconds=TOTAL_SECONDS, reserved_replay_seconds=RESERVE_SECONDS)

    def save(stage, **values):
        state.update(values, stage=stage)
        atomic_json(cp, state)

    def record(label, obj):
        p = output / f"{label}.json"
        atomic_json(p, obj)
        return {"file": p.name, "sha256": digest(p)}

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (now() - start)))
    try:
        cert, lines, libs, base, known, initial, pre_summary, seal = load(parent, old, frontier, review)
        plan = freeze(initial, known, cert, query)
        assert {(r["certificate"], r["track"], r["quota"]) for r in plan[:2]} == {(NAMES[0], 0, 9), (NAMES[0], 0, 10)}
        save("plan_frozen", controls=controls(), original_allocation_cases=len(initial), input_catalog_proofs=seal,
             known_exact_track_keys=[list(x) for x in sorted(known)], original_budget_bounds=pre_summary,
             original_ledger=record("original-allocations", initial), query_plan=record("query-plan", plan))
        floors = {m: {n: [list(q) for q in rows] for n, rows in base.items()} for m in METHODS}
        searches = []
        allowed = max(0., (TOTAL_SECONDS - RESERVE_SECONDS - (now() - start)) / len(METHODS))
        time_used = dict.fromkeys(METHODS, 0.)
        coverage = Counter()
        for i, key in enumerate(plan, 1):
            n, t, k = [key[z] for z in ("certificate", "track", "quota")]
            for m in METHODS:
                began = now()
                remaining = min(allowed - time_used[m], start + TOTAL_SECONDS - RESERVE_SECONDS - began)
                out = {"method": m, "slot": i, **key, "time_available_seconds": max(0., remaining)}
                if remaining > 0:
                    line = {**lines[n][t], "floor": floors[m][n][t]}
                    stop = began + min(remaining, TRACK_SEARCH_SECONDS)
                    if m == METHODS[0]:
                        proof = finite_minimum(line, k, libs[n][t], stop)
                        new = decode(proof["lower_upper_exact"][0])
                        decisions = len(proof["trace"])
                        mark = "resolved" if proof["finite_minimum_resolved"] else "partial"
                    else:
                        proof = gate_certificate(line, k, libs[n][t], decode(key["track_gate_exact"]), stop)
                        new = decode(proof["certified_lower_exact"])
                        decisions = proof["cover_decisions"]
                        mark = proof["decision"]
                    assert new >= line["floor"][k]
                    for h in range(k + 1):
                        floors[m][n][t][h] = max(floors[m][n][t][h], new)
                    out.update(status=mark, certified_lower_exact=encode_step(new), cover_decisions=decisions,
                               proof=record(f"{m}-{i:02d}-track-{t}", proof))
                    coverage[m] += decisions
                else:
                    out.update(status="time_budget", cover_decisions=0)
                out["elapsed_seconds"] = now() - began
                time_used[m] += out["elapsed_seconds"]
                searches.append(out)
            save("matched_slots", searches=searches, matched_seconds_per_method=allowed, spent_seconds=time_used,
                 cover_decisions_by_method=dict(coverage))
        union = {n: [[max(a, b) for a, b in zip(floors[METHODS[0]][n][t], floors[METHODS[1]][n][t], strict=True)]
                       for t in (0, 1)] for n in NAMES}
        histories, final, details = {}, {}, {}
        for m, profile in [*floors.items(), ("combined", union)]:
            table, summary = ledger(cert, profile, BUDGETS, query)
            assert len(table) == len(initial)
            histories[m] = record(f"{m}-allocation-ledger", table)
            final[m] = summary
            pending = [a for a in table if not a["strictly_excluded"]]
            first = min([50, *[a["total"] for a in pending]])
            details[m] = {"first_unexcluded": first, "unexcluded_at_boundary": [a for a in pending if a["total"] == first],
                          "additional_exclusions": sum(r["strictly_excluded"] for r in table) - sum(r["strictly_excluded"] for r in initial)}
        save("complete", final_ledgers=histories, final_budget_bounds=final, method_endpoints=details,
             certification_count_interval=[details["combined"]["first_unexcluded"], 50],
             both_43_excluded=all(details[m]["first_unexcluded"] > 43 for m in METHODS))
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result = {**state, "wall_seconds": now() - start, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", result)
    print(json.dumps({"stage": result["stage"], "count_interval": result.get("certification_count_interval"),
                      "both_43_excluded": result.get("both_43_excluded"),
                      "cover_decisions_by_method": result.get("cover_decisions_by_method")}))


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    run(a.parent.resolve(), a.output.resolve())


if __name__ == "__main__":
    main()
