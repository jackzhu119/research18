"""Compare independent and complementary exact gates for the last 45-chord allocations."""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_compact_omission_witnesses import read_historical_keys
from p95_reference_forty_chord_feasibility import COVER_SECONDS, evidence, exact
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_high_order_count_frontier import ledger
from p95_reference_threshold_quota_frontier import gate_certificate
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_forty_chord_feasibility import RESULT_SHA as R121_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_shared_boundary_witnesses import RESULT_SHA as R126_SHA
from verify_reference_targeted_excess_witnesses import RESULT_SHA as R125_SHA
from verify_reference_two_exchange_superdesign import support_read


METHODS = ("independent_bisection", "complementary_gates")
FOCUS = NAMES[0]
ALLOCATIONS = ((18, 27), (19, 26))
BUDGETS = tuple(range(45, 50))
MAX_COVERS = 12
SEARCH_SECONDS, TOTAL_SECONDS, RESERVE_SECONDS = 14, 120, 20
FRONTIER_SHA = "e1245ed5f053a961dc122270eb044b27cec7aab442e32f44a5db887608db755c"
FIELDS = ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
          "registered_R39_acquisitions", "prior_R55_replay_ids")


@dataclass
class Bracket:
    lower: F
    upper: F
    omitted: int

    def record(self):
        return {"interval_exact": exact((self.lower, self.upper)), "omitted_mask": self.omitted}


def finite_score(omitted, floor, bank):
    applicable = (s for m, (s, _, _) in bank.items() if omitted & m == m)
    return max(floor, max(applicable, default=floor))


def selected(line, omitted, k):
    ids = line["ids"][1:-1]
    assert 0 <= omitted < (1 << len(ids)) and omitted.bit_count() == len(ids) - k
    return sorted(j for i, j in enumerate(ids) if not omitted & (1 << i))


def decision(bounds, cap):
    if sum(b.lower for b in bounds) > cap:
        return "strictly_excluded"
    if sum(b.upper for b in bounds) <= cap:
        return "finite_cover"
    return "unresolved"


def next_gate(method, bounds, levels, cap, tried):
    if method == METHODS[0]:
        available = [[g for g in row if b.lower <= g < b.upper and (t, g) not in tried]
                     for t, (row, b) in enumerate(zip(levels, bounds, strict=True))]
        t = max((0, 1), key=lambda j: (len(available[j]), -j))
        if not available[t]:
            return None
        g = available[t][len(available[t]) // 2]
        return t, g, None

    widths = [b.upper - b.lower for b in bounds]
    fraction = (cap - sum(b.lower for b in bounds)) / sum(widths)
    assert 0 <= fraction < 1
    gates = [b.lower + fraction * w for b, w in zip(bounds, widths, strict=True)]
    assert sum(gates) == cap
    for t in sorted((0, 1), key=lambda j: (-widths[j], j)):
        if gates[t] < bounds[t].upper and (t, gates[t]) not in tried:
            return t, gates[t], gates
    return None


def search(method, quota, cap, tracks, bank, initial, deadline):
    bounds = [Bracket(*r) for r in initial]
    levels = [sorted({b.lower, *(s for s, _, _ in C.values() if b.lower <= s <= b.upper)})
              for b, C in zip(bounds, bank, strict=True)]
    attempted = set()
    trials = []
    while len(trials) < MAX_COVERS and time.monotonic() < deadline and decision(bounds, cap) == "unresolved":
        next_test = next_gate(method, bounds, levels, cap, attempted)
        if next_test is None:
            break
        t, g, both = next_test
        attempted.add((t, g))
        b = bounds[t]
        floor = list(tracks[t]["floor"])
        floor[quota[t]] = b.lower
        before = [x.record() for x in bounds]
        doc = gate_certificate({**tracks[t], "floor": floor}, quota[t], bank[t], g, deadline)
        if doc["decision"] == "infeasible":
            b.lower = decode(doc["certified_lower_exact"])
        elif doc["decision"] == "feasible":
            b.omitted = doc["test"]["omitted_mask"]
            b.upper = finite_score(b.omitted, floor[quota[t]], bank[t])
            assert b.upper <= g
        else:
            assert doc["decision"] == "time_limit"
        assert b.lower <= b.upper
        trials.append({"track": t, "cutoff_exact": encode_step(g), "complementary_cutoffs_exact": None if both is None else exact(both),
                       "before": before, "after": [x.record() for x in bounds], "gate": doc})
    final = decision(bounds, cap)
    return {"method": method, "allocation": list(quota), "allowed_loss_exact": encode_step(cap),
            "initial_brackets": [Bracket(*r).record() for r in initial], "decision": final, "checks": trials,
            "brackets": [b.record() for b in bounds], "loss_interval_exact": exact(sum(getattr(b, k) for b in bounds) for k in ("lower", "upper")),
            "candidate_centers": [selected(z, b.omitted, q) for z, b, q in zip(tracks, bounds, quota, strict=True)]
            if final == "finite_cover" else None}


def controls():
    bank = [{m: (x, "toy", F(1)) for m, x in rows} for rows in (
        [(1, F(3, 5)), (2, F(2, 5)), (4, F(1, 5))],
        [(1, F(4, 5)), (2, F(7, 10)), (4, F(1, 5))])]
    tracks = [{"ids": list(range(5)), "floor": [F(0)] * 4}] * 2
    values = [[finite_score(7 ^ (1 << i), F(0), C) for i in range(3)] for C in bank]
    assert list(map(min, values)) == [F(2, 5), F(7, 10)]
    initial = [(F(0), row[2], 3) for row in values]
    allowed = (F(1), F(11, 10))
    baseline_single = [gate_certificate(z, 1, C, allowed[0], time.monotonic() + 2)["decision"]
                       for z, C in zip(tracks, bank, strict=True)]
    assert baseline_single == ["feasible", "feasible"]
    checks = []
    for cap in allowed:
        minimum_sum = min(a + b for a in values[0] for b in values[1])
        expected = "strictly_excluded" if minimum_sum > cap else "finite_cover"
        for mode in METHODS:
            result = search(mode, (1, 1), cap, tracks, bank, initial, time.monotonic() + 8)
            assert result["decision"] == expected
            lo, hi = map(decode, result["loss_interval_exact"])
            assert lo <= minimum_sum <= hi and (expected != "finite_cover" or minimum_sum == hi == cap)
            checks.append(result)
    return {"minimum_by_track_exact": exact(map(min, values)), "layouts_per_cap": 9,
            "frozen_single_gate_decisions_at_1": baseline_single, "results": checks}


def load(parent):
    root = parent.parent
    p120, p121, p125 = (root / f"round-{j}" for j in (120, 121, 125))
    d = audited_parent(parent, R126_SHA)
    r120, r121, r125 = [audited_parent(*a) for a in ((p120, R120_SHA), (p121, R121_SHA), (p125, R125_SHA))]
    assert all(d[k] == r120[k] == r121[k] == r125[k] for k in FIELDS)
    assert digest(RAW_ARCHIVE) == d["raw_archive_sha256"] == RAW_SHA
    assert decode(d["P95_decision_threshold_exact_nm"]) == 0 and decode(d["target_P95_exact_nm"]) < 0
    query = decode(d["query_exact_nm"])
    assert r120["global_50_classification"] == "attained" and decode(r120["global_50_interval_exact_nm"][0]) >= query
    cert, tracks, sources, _, cache = evidence(p120, r120)
    proof_index = read_json(parent / "verification.json")["proof_files_sha256"]
    receipt = read_json(parent / "archive_receipt.json")
    path = parent / "verified-shared-boundary-frontier.json"
    assert digest(path) == proof_index[path.name] == receipt["frontier_sha256"] == FRONTIER_SHA
    frontier = read_json(path)
    assert frontier["R126_result_sha256"] == R126_SHA and frontier["query_exact_nm"] == d["query_exact_nm"]
    assert frontier["count_interval"] == d["certification_count_interval"] == [45, 50]
    sources[f"{parent.name}/{path.name}"] = FRONTIER_SHA

    floors = {n: [list(map(decode, row)) for row in frontier["combined_lower_profiles_exact"][n]] for n in NAMES}
    initial, summary = ledger(cert, floors, BUDGETS, query)
    ref = frontier["combined_ledger"]
    p = parent / ref["file"]
    assert digest(p) == ref["sha256"] == proof_index[p.name] == receipt["combined_ledger_sha256"]
    assert read_json(p) == initial and len(initial) == 480 and summary[0]["original_cases"] == 92
    sources[f"{parent.name}/{p.name}"] = ref["sha256"]
    remaining = [r for r in initial if r["total"] == 45 and not r["strictly_excluded"]]
    assert remaining == frontier["remaining_at_45"]
    assert [(r["certificate"], tuple(r["allocation"])) for r in remaining] == [(FOCUS, a) for a in ALLOCATIONS]

    banks = []
    for t, z in enumerate(tracks[FOCUS]):
        ref = frontier["full_catalog_sources"][f"{FOCUS}/{t}"]
        p = parent / ref["file"]
        assert digest(p) == ref["sha256"] == proof_index[p.name]
        C = read_json(p)
        assert C["certificate"] == FOCUS and C["track"] == t and C["original_centers"] == z["ids"][1:-1]
        bank = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"]))
                for a in C["catalog"]}
        assert len(bank) == ref["masks"] == len(C["catalog"])
        assert all(0 <= m < 1 << (len(z["ids"]) - 2) for m in bank)
        banks.append(bank)
        sources[f"{parent.name}/{p.name}"] = ref["sha256"]

    def remember(path, sha, n, t, centers, support_proof):
        (K, lo, hi), _, _, _ = support_read(tracks[n][t], centers, support_proof)
        source = f"{path.parent.name}/{path.name}"
        cache[n][t].setdefault(K, []).append((source, lo, hi))
        sources[source] = sha

    s121 = read_json(p121 / "verification.json")["proof_files_sha256"]
    for row in r121["actual_supports"]:
        p = p121 / row["file"]
        assert digest(p) == row["sha256"] == s121[p.name]
        q = read_json(p)
        t = q["track"]
        assert q["original_reference_indices"] == tracks[FOCUS][t]["ids"]
        remember(p, row["sha256"], FOCUS, t, q["chosen_original_centers"], q["support"])
    s125 = read_json(p125 / "verification.json")["proof_files_sha256"]
    f125 = p125 / "verified-targeted-excess-frontier.json"
    assert digest(f125) == frontier["R125_frontier_sha256"] == s125[f125.name]
    sources[f"{p125.name}/{f125.name}"] = s125[f125.name]
    prior_count = read_json(f125)
    assert prior_count["count_interval"] == [45, 50] and decode(prior_count["certified_44_upper_exact_nm"]) < query
    for row in prior_count["new_witness_endpoints"]:
        if row["method"] != "maximum_support":
            continue
        p = p125 / row["file"]
        assert digest(p) == row["sha256"] == s125[p.name]
        remember(p, row["sha256"], row["certificate"], row["track"], row["retained_original_centers"], read_json(p)["support"])
    for ref in frontier["new_support_proofs"]:
        p = parent / ref["file"]
        assert digest(p) == ref["sha256"] == proof_index[p.name]
        q = read_json(p)
        n, t = q["certificate"], q["track"]
        assert q["original_reference_indices"] == tracks[n][t]["ids"] and q["status"] == "new_support"
        remember(p, ref["sha256"], n, t, q["retained_original_centers"], q["support"])
    known = [set(), set()]
    sources.update(read_historical_keys(root, tracks[FOCUS], known))

    c = cert[FOCUS]
    T = (c["margin"] / query - c["extra"]) * c["norm"]
    assert T > 0 and tolerance(c, T) == query
    starting = {}
    for A in ALLOCATIONS:
        pair = []
        for t, (k, z, C) in enumerate(zip(A, tracks[FOCUS], banks, strict=True)):
            row, = [r for r in d["final_gates"] if r["method"] == "shared_directions" and
                    r["certificate"] == FOCUS and tuple(r["allocation"]) == A and r["track"] == t]
            ref = row["proof"]
            p = parent / ref["file"]
            assert digest(p) == ref["sha256"] == proof_index[p.name]
            check = read_json(p)
            Z = check["test"]["omitted_mask"]
            assert row["decision"] == check["decision"] == "feasible" and len(selected(z, Z, k)) == k
            lo = floors[FOCUS][t][k]
            hi = finite_score(Z, lo, C)
            assert lo <= hi <= decode(row["gate_exact"])
            pair.append((lo, hi, Z))
            sources[f"{parent.name}/{p.name}"] = ref["sha256"]
        assert decision([Bracket(*b) for b in pair], T) != "strictly_excluded"
        starting[A] = pair
    return {"source": d, "cert": cert, "tracks": tracks, "query": query, "allowed": T, "catalogs": banks, "floors": floors,
            "starting": starting, "initial": initial, "input_hashes": sources, "cache": cache, "known": known}


def record(output, name, doc):
    p = output / name
    atomic_json(p, doc)
    return {"file": name, "sha256": digest(p)}


def verify_layout(data, row, output, deadline):
    solved = []
    tracks = data["tracks"][FOCUS]
    for t, (z, K) in enumerate(zip(tracks, row["candidate_centers"], strict=True)):
        key = frozenset(i for i, j in enumerate(z["ids"]) if j in K)
        assert len(K) == len(key) == row["allocation"][t]
        label = {"track": t, "certificate": FOCUS, "selected_centers": K}
        prior = data["cache"][FOCUS][t].get(key, [])
        if prior:
            srclo, lo, _ = max(prior, key=lambda r: r[1])
            srchi, _, hi = min(prior, key=lambda r: r[2])
            assert lo <= hi
            entry = {"status": "reused", "lower_source": srclo, "upper_source": srchi}
        elif tuple(K) in data["known"][t]:
            solved.append({**label, "status": "known_without_cached_certificate"})
            continue
        elif time.monotonic() + LP_SECONDS + .2 > deadline:
            solved.append({**label, "status": "not_solved_budget"})
            continue
        else:
            start = time.monotonic()
            lo, hi, proof = support(z["t"], z["w"], key, z["base"], z["zero"])
            (K2, a, b), _, signed_rows, positions = support_read(z, K, proof)
            assert (K2, a, b) == (key, lo, hi)
            ref = record(output, f"{row['method']}-{row['allocation'][0]}-support-track-{t}.json",
                         {**label, "reference_indices": z["ids"], "support": proof, "replayed_rows": signed_rows,
                          "replayed_positions": positions, "elapsed_seconds": time.monotonic() - start})
            data["cache"][FOCUS][t].setdefault(key, []).append((f"{output.name}/{ref['file']}", lo, hi))
            entry = {"status": "new_support", "proof": ref, "solver_status": proof["solver_status"]}
        solved.append({**label, **entry, "loss_interval_exact": exact((lo, hi))})
    report = {"certificate": FOCUS, "method": row["method"], "allocation": row["allocation"], "supports": solved}
    if not all("loss_interval_exact" in x for x in solved):
        return {**report, "classification": "unresolved_support"}
    a, b = [sum(decode(x["loss_interval_exact"][j]) for x in solved) for j in (0, 1)]
    cap = data["allowed"]
    return {**report, "loss_interval_exact": exact((a, b)),
            "radius_interval_exact_nm": exact(tolerance(data["cert"][FOCUS], v) for v in (b, a)),
            "classification": "attained" if b <= cap else "excluded_design" if a > cap else "unresolved_design"}


def run(parent, output):
    started = time.monotonic()
    here = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    data = load(parent)
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    state = {k: data["source"][k] for k in (*FIELDS, "P95_decision_threshold_exact_nm")}
    state.update({"raw_archive_sha256": RAW_SHA, "R126_result_sha256": R126_SHA, "R126_frontier_sha256": FRONTIER_SHA,
                  "R120_result_sha256": R120_SHA, "program_sha256": digest(Path(__file__)),
                  "protocol_sha256": digest(here / "protocol.md"), "theory_sha256": digest(here / "theory.md"),
                  "original_budgets": list(BUDGETS), "original_allocations": len(data["initial"]),
                  "upper_count_from_R120": 50, "original_count_interval": [45, 50],
                  "per_search_seconds": SEARCH_SECONDS, "per_cover_seconds": COVER_SECONDS, "max_cover_checks": MAX_COVERS,
                  "per_LP_seconds": LP_SECONDS, "total_seconds": TOTAL_SECONDS, "reserved_replay_seconds": RESERVE_SECONDS,
                  "new_real_acquisitions": 0, "new_simulated_acquisitions": 0, "new_independent_calibrations": 0,
                  "raw_rasters_rescored": 0, "input_sha256": data["input_hashes"], "controls": controls(),
                  "allocations": [list(A) for A in ALLOCATIONS], "finite_searches": [], "actual_validations": []})
    cpath = output / "checkpoint.json"

    def save(stage):
        state["stage"] = stage
        atomic_json(cpath, state)

    plan = [{"certificate": FOCUS, "allocation": list(A), "loss_cap_exact": encode_step(data["allowed"]),
             "starting_brackets": [Bracket(*b).record() for b in data["starting"][A]],
             "matched_search_order": list(METHODS if i == 0 else METHODS[::-1])} for i, A in enumerate(ALLOCATIONS)]
    state["plan"] = record(output, "frozen-plan.json", plan)
    state["original_ledger"] = record(output, "original-allocation-ledger.json", data["initial"])
    save("frozen")
    deadline = started + TOTAL_SECONDS - RESERVE_SECONDS
    search_deadline = deadline - 8 * (LP_SECONDS + .2)
    results = {}
    for row in plan:
        A = tuple(row["allocation"])
        for mode in row["matched_search_order"]:
            start = time.monotonic()
            d = search(mode, A, data["allowed"], data["tracks"][FOCUS], data["catalogs"], data["starting"][A],
                       min(start + SEARCH_SECONDS, search_deadline))
            d["elapsed_seconds"] = time.monotonic() - start
            results[mode, A] = d
            ref = record(output, f"{mode}-{A[0]}-finite.json", d)
            state["finite_searches"].append({"method": mode, "allocation": list(A), "decision": d["decision"],
                                             "covers": len(d["checks"]), "loss_interval_exact": d["loss_interval_exact"], "proof": ref})
            save("finite")
    for (mode, A), d in results.items():
        if d["decision"] == "finite_cover":
            state["actual_validations"].append(verify_layout(data, d, output, deadline))
            save("layout_validation")

    comparison = []
    for A in ALLOCATIONS:
        a, b = (results[m, A] for m in METHODS)
        ex_a, ex_b = (r["decision"] == "strictly_excluded" for r in (a, b))
        improvement = ex_b and (not ex_a or len(b["checks"]) < len(a["checks"]))
        comparison.append({"allocation": list(A), "baseline_strict": ex_a, "complementary_strict": ex_b,
                           "baseline_covers": len(a["checks"]), "complementary_covers": len(b["checks"]),
                           "prediction_supported": improvement})
    state["comparison"] = comparison

    updated = {m: {n: [list(a) for a in data["floors"][n]] for n in NAMES} for m in METHODS}
    for (m, A), d in results.items():
        for t, (k, b) in enumerate(zip(A, d["brackets"], strict=True)):
            lower = decode(b["interval_exact"][0])
            p = updated[m][FOCUS][t]
            p[:k + 1] = [max(x, lower) for x in p[:k + 1]]
    updated["combined"] = {n: [list(map(max, zip(*[updated[m][n][j] for m in METHODS], strict=True)))
                                for j in (0, 1)] for n in NAMES}
    state["ledgers"] = {}
    for m, floors in updated.items():
        rows, stats = ledger(data["cert"], floors, BUDGETS, data["query"])
        assert len(rows) == len(data["initial"])
        state["ledgers"][m] = {"proof": record(output, f"{m}-allocation-ledger.json", rows), "budgets": stats,
                               "track_lower_exact": {n: [exact(c) for c in p] for n, p in floors.items()}}
        if m == "combined":
            state["remaining_at_45"] = [r for r in rows if r["total"] == 45 and not r["strictly_excluded"]]
    lows = state["ledgers"]["combined"]["budgets"]
    lower = next((r["total"] for r in lows if r["unexcluded"]), 50)
    upper = 45 if any(r["classification"] == "attained" for r in state["actual_validations"]) else 50
    assert lower <= upper
    state["certification_count_interval"] = [lower, upper]
    state["wall_seconds"] = time.monotonic() - started
    save("completed")
    atomic_json(output / "results.json", {**state, "checkpoint_sha256": digest(cpath)})


def main():
    sys.set_int_max_str_digits(20000)
    signal.signal(signal.SIGALRM, time_limit)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--preflight", action="store_true")
    a = parser.parse_args()
    if a.preflight:
        data = load(a.parent.resolve())
        check = controls()
        print(json.dumps({"input_hashes": len(data["input_hashes"]), "original_allocations": len(data["initial"]),
                          "catalog_sizes": list(map(len, data["catalogs"])),
                          "remaining_allocations": [list(A) for A in ALLOCATIONS], "fixed_loss_upper": float(data["allowed"]),
                          "starting_brackets": [[list(map(float, x[:2])) for x in data["starting"][A]] for A in ALLOCATIONS],
                          "toy_minima_exact": check["minimum_by_track_exact"], "toy_layouts_per_cap": check["layouts_per_cap"],
                          "toy_decisions": [x["decision"] for x in check["results"]]}))
    elif a.output:
        run(a.parent.resolve(), a.output.resolve())
    else:
        parser.error("provide an output directory for a research run")


if __name__ == "__main__":
    main()
