"""Apply short and full omission catalogs to the remaining frozen AFM budgets."""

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
from p95_reference_forty_chord_feasibility import (
    COVER_SECONDS, TRACK_SEARCH_SECONDS, evidence, exact, finite_minimum, insert, masked_points,
)
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_compact_omission_witnesses import RESULT_SHA as R122_SHA
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_forty_chord_feasibility import RESULT_SHA as R121_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA, R105_SHA
from verify_reference_two_exchange_superdesign import support_read


METHODS = ("short_witnesses", "all_witnesses")
BUDGETS = tuple(range(42, 50))
MAX_SLOTS = 12
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20


def controls():
    lines = [{"ids": list(range(5)), "floor": [F(0)] * 4} for _ in (0, 1)]
    full = [{1: (F(1, 4), "toy", F(1)), 7: (F(1), "toy", F(1))},
            {2: (F(1, 4), "toy", F(1)), 7: (F(1), "toy", F(1))}]
    cases = []
    for short in (True, False):
        a = [{m: v for m, v in z.items() if not short or m.bit_count() <= 2} for z in full]
        result = []
        for line, table in zip(lines, a, strict=True):
            brute = [min(max([F(0), *[v[0] for m, v in table.items() if all(not m & (1 << i) for i in K)]])
                         for K in combinations(range(3), q)) for q in range(4)]
            certificates = [finite_minimum(line, q, table, time.monotonic() + TRACK_SEARCH_SECONDS) for q in range(4)]
            assert all(x["lower_upper_exact"] == exact((v, v)) for x, v in zip(certificates, brute, strict=True))
            assert all(x >= y for x, y in zip(brute, brute[1:]))
            result.append(brute)
        budgets = [min(result[0][j] + result[1][k - j] for j in range(k + 1)) for k in range(3)]
        cases.append(budgets)
    assert cases[0] == [F(1, 2), F(1, 4), F(0)]
    assert cases[1] == [F(2), F(1), F(0)]
    query = F(1, 2)
    assert cases[0][0] == query and cases[1][1] > query
    return {"allowed_loss_exact": encode_step(query), "optima_exact": [exact(v) for v in cases],
            "track_layouts_checked_per_mode": 16, "joint_zero_one_two_cases": 22, "equality_allowed": True}


def catalogs(parent, d, frontier):
    root = parent.parent
    p120, p121, p105, p106 = (root / f"round-{j}" for j in (120, 121, 105, 106))
    r120, r121, r105, r106 = [audited_parent(*a) for a in (
        (p120, R120_SHA), (p121, R121_SHA), (p105, R105_SHA), (p106, R106_SHA))]
    cert, tracks, files, vectors, _ = evidence(p120, r120)
    for k in ("query_exact_nm", "original_readouts", "target_P95_exact_nm", "original_reference_indices"):
        assert d[k] == r121[k] == r120[k]
    assert frontier["query_exact_nm"] == d["query_exact_nm"] and frontier["propagated_count_interval"] == [42, 50]
    assert decode(r120["global_50_interval_exact_nm"][0]) >= decode(d["query_exact_nm"])
    receipts = {p: read_json(p / "verification.json") for p in (p121, p105, p106, parent)}
    used = {s["source"] for p in r121["completed_methods"]["segment_breakpoints"]["steps"] for s in p.get("actual_supports", [])}
    added = [[], []]

    def sealed(p, r):
        f = p / r["file"]
        assert f.name == r["file"] and digest(f) == r["sha256"] == receipts[p]["proof_files_sha256"][f.name]
        files[f"{p.name}/{f.name}"] = r["sha256"]
        return read_json(f)

    for row in r121["actual_supports"]:
        x = sealed(p121, row)
        t = x["track"]
        _, v, _, _ = support_read(tracks[NAMES[0]][t], x["chosen_original_centers"], x["support"])
        assert row["source"] not in vectors[t]
        vectors[t][row["source"]] = v
        if row["source"] not in used:
            added[t].append(row["source"])
    assert list(map(len, vectors)) == [348, 124] and list(map(len, added)) == [0, 1]
    full = {n: [{}, {}] for n in NAMES}
    reused_89, transformed_90 = [0, 0], [0, 0]
    for t, r in enumerate(frontier["R89_merged_track_proofs"]):
        x = sealed(parent, r)
        line = tracks[NAMES[0]][t]
        assert x["original_centers"] == line["ids"][1:-1]
        full[NAMES[0]][t] = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"]))
                             for a in x["catalog"]}
        reused_89[t] = len(full[NAMES[0]][t])
        for label in added[t]:
            insert(full[NAMES[0]][t], label, masked_points(line, vectors[t][label]))
    n = NAMES[1]
    refs = [r106["graph_proofs"][n]["shared_directions"], r105["certificates"][n]["tracks"]["1"]["proofs"]["segment_breakpoints"]]
    shorts = []
    for t, (p, r, line) in enumerate(zip((p106, p105), refs, tracks[n], strict=True)):
        x = sealed(p, r)
        ids = line["ids"][1:-1]
        assert x["certificate"] == n
        assert (x["original_reference_indices"][1:-1] if t == 0 else x["centers"]) == ids
        for label, point in vectors[t].items():
            packet = masked_points(line, point)
            insert(full[n][t], label, packet)
            transformed_90[t] += len(packet)
        rows = x["one_and_two_point_witnesses"]
        shorts.append(len(rows))
        for j, row in enumerate(rows):
            G = row["omission_centers"]
            assert len(set(G)) == len(G) in (1, 2)
            k = sum(1 << ids.index(i) for i in G)
            insert(full[n][t], f"{p.name}/{r['file']}#record-{j}", [(F(1), k, decode(row["support_exact"]))])
    return cert, tracks, full, files, {"vectors_by_track": list(map(len, vectors)), "R89_reused_masks": reused_89,
        "R89_extra_vector_sources": added, "R90_segment_points_by_track": transformed_90,
        "R90_short_records_by_track": shorts}


def initial_floors(tracks, frontier):
    f = {n: [list(t["floor"]) for t in lines] for n, lines in tracks.items()}
    n = frontier["certificate"]
    assert n == NAMES[0] and frontier["allocation"] == [15, 25]
    for t, (k, v) in enumerate(zip(frontier["allocation"], map(decode, frontier["track_lower_exact"]), strict=True)):
        for j in range(k + 1):
            f[n][t][j] = max(f[n][t][j], v)
    return f


def ledger(cert, floors, budgets, query):
    cases = []
    summary = []
    for b in budgets:
        top = F(0)
        open_count = 0
        for n in NAMES:
            for k in range(b + 1):
                q = k, b - k
                lower = [f[j] for f, j in zip(floors[n], q, strict=True)]
                upper = tolerance(cert[n], sum(lower))
                top = max(top, upper)
                open_count += upper >= query
                cases.append({"certificate": n, "total": b, "allocation": list(q), "track_lower_exact": exact(lower),
                              "upper_exact_nm": encode_step(upper), "strictly_excluded": upper < query})
        summary.append({"total": b, "upper_exact_nm": encode_step(top), "unexcluded": open_count,
                        "original_cases": 2 * (b + 1)})
    assert all(decode(a["upper_exact_nm"]) <= decode(b["upper_exact_nm"]) for a, b in zip(summary, summary[1:]))
    return cases, summary


def order_queries(table, frontier):
    pending = [row for row in table if not row["strictly_excluded"]]
    first = {}
    known = {(frontier["certificate"], t, q) for t, q in enumerate(frontier["allocation"])}
    for row in pending:
        for t, q in enumerate(row["allocation"]):
            key = (row["certificate"], t, q)
            if key not in known:
                first.setdefault(key, row["total"])
    ranking = []
    for (n, t, k), b in first.items():
        influence = sum(row["certificate"] == n and row["allocation"][t] <= k for row in pending)
        ranking.append((b, -influence, n, t, k))
    return [{"certificate": n, "track": t, "quota": k, "first_open_total": b, "propagated_open_cases": -a}
            for b, a, n, t, k in sorted(ranking)[:MAX_SLOTS]]


def run(parent, output):
    now = time.monotonic
    start = now()
    here = Path(__file__).resolve().parent
    prior = audited_parent(parent, R122_SHA)
    query = decode(prior["query_exact_nm"])
    receipt = read_json(parent / "archive_receipt.json")
    verify = read_json(parent / "verification.json")
    p = parent / "verified-compact-count-frontier.json"
    assert digest(p) == receipt["frontier_sha256"] == verify["proof_files_sha256"][p.name]
    frontier = read_json(p)
    assert frontier["R122_result_sha256"] == R122_SHA and frontier["propagated_count_interval"] == [42, 50]
    assert prior["budget_40_verdict"] == "excluded" and digest(RAW_ARCHIVE) == prior["raw_archive_sha256"] == RAW_SHA
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {k: prior[k] for k in ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
              "registered_R39_acquisitions", "prior_R55_replay_ids", "new_real_acquisitions", "new_independent_calibrations",
              "new_simulated_acquisitions", "raw_rasters_rescored", "raw_archive_sha256")}
    state.update({"R122_result_sha256": R122_SHA, "R122_verification_sha256": receipt["verification_sha256"],
                  "R122_frontier_sha256": receipt["frontier_sha256"], "program_sha256": digest(Path(__file__)),
                  "protocol_sha256": digest(here / "protocol.md"), "theory_sha256": digest(here / "theory.md"),
                  "original_budgets": list(BUDGETS), "total_seconds": TOTAL_SECONDS, "reserved_replay_seconds": RESERVE_SECONDS,
                  "per_track_seconds": TRACK_SEARCH_SECONDS, "per_cover_seconds": COVER_SECONDS, "matched_track_slots": MAX_SLOTS,
                  "original_count_interval": [42, 50], "new_support_LPs": 0})

    def save(stage, **rows):
        state.update(rows, stage=stage)
        atomic_json(cp, state)

    def report_file(label, obj):
        p = output / f"{label}.json"
        atomic_json(p, obj)
        return {"file": p.name, "sha256": digest(p)}

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (now() - start)))
    try:
        cert, tracks, full, sources, build = catalogs(parent, prior, frontier)
        short = {n: [{m: r for m, r in X.items() if m.bit_count() <= 2} for X in parts] for n, parts in full.items()}
        libraries = dict(zip(METHODS, (short, full), strict=True))
        bases = initial_floors(tracks, frontier)
        rows_41, _ = ledger(cert, bases, (41,), query)
        old = frontier["propagated_41_allocations"]
        f = parent / old["file"]
        assert digest(f) == old["sha256"] == receipt["allocation_41_sha256"] == verify["proof_files_sha256"][f.name]
        assert read_json(f)["allocations"] == [{k: v for k, v in row.items() if k != "total"} for row in rows_41]
        assert all(a["strictly_excluded"] for a in rows_41)
        initial, before = ledger(cert, bases, BUDGETS, query)
        assert len(initial) == 744
        selection = order_queries(initial, frontier)
        assert len(selection) <= MAX_SLOTS
        counts = {m: {n: list(map(len, parts)) for n, parts in lib.items()} for m, lib in libraries.items()}
        save("plan_frozen", input_artifacts_sha256=sources, build=build, controls=controls(), masks=counts,
             original_allocation_cases=len(initial), original_ledger=report_file("original-allocations", initial),
             original_budget_bounds=before, query_plan=report_file("query-plan", selection))
        f = {m: {n: [list(z) for z in y] for n, y in bases.items()} for m in METHODS}
        actual = []
        allowed = max(0., (TOTAL_SECONDS - RESERVE_SECONDS - (now() - start)) / len(METHODS))
        spent = dict.fromkeys(METHODS, 0.)
        for i, row in enumerate(selection, 1):
            n, t, k = (row[x] for x in ("certificate", "track", "quota"))
            for m in METHODS:
                began = now()
                time_left = min(allowed - spent[m], start + TOTAL_SECONDS - RESERVE_SECONDS - began)
                q = dict(row, method=m, slot=i, time_available_seconds=max(0., time_left))
                if time_left > 0:
                    leaf = finite_minimum({**tracks[n][t], "floor": f[m][n][t]}, k, libraries[m][n][t],
                                          began + min(time_left, TRACK_SEARCH_SECONDS))
                    lo = decode(leaf["lower_upper_exact"][0])
                    for j in range(k + 1):
                        f[m][n][t][j] = max(f[m][n][t][j], lo)
                    q.update(status="searched", certified_lower_exact=encode_step(lo), resolved=leaf["finite_minimum_resolved"],
                             proof=report_file(f"{m}-{i:02d}-track-{t}", leaf))
                else:
                    q["status"] = "time_budget"
                elapsed = now() - began
                q["elapsed_seconds"] = elapsed
                spent[m] += elapsed
                actual.append(q)
            save("cover_slots", matched_seconds_per_method=allowed, spent_seconds=spent, searches=actual)
        combined = {n: [[max(u, v) for u, v in zip(f[METHODS[0]][n][t], f[METHODS[1]][n][t], strict=True)]
                         for t in (0, 1)] for n in NAMES}
        final, bounds = {}, {}
        excluded = {}
        for m, base in [*f.items(), ("combined", combined)]:
            full_ledger, summary = ledger(cert, base, BUDGETS, query)
            assert len(full_ledger) == len(initial)
            final[m] = report_file(f"{m}-allocation-ledger", full_ledger)
            bounds[m] = summary
            excluded[m] = {i for i, r in enumerate(full_ledger) if r["strictly_excluded"]}
        first = {m: next((r["total"] for r in summary if r["unexcluded"]), 50) for m, summary in bounds.items()}
        save("complete", final_ledgers=final, final_budgets=bounds, first_unexcluded_budget=first,
             certification_count_interval=[first["combined"], 50],
             full_only_excluded_cases=len(excluded[METHODS[1]] - excluded[METHODS[0]]),
             short_only_excluded_cases=len(excluded[METHODS[0]] - excluded[METHODS[1]]),
             original_excluded_cases=sum(r["strictly_excluded"] for r in initial),
             resolved_track_slots=dict(Counter(x["method"] for x in actual if x.get("resolved"))))
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    d = {**state, "wall_seconds": now() - start, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", d)
    print(json.dumps({"stage": d["stage"], "count_interval": d.get("certification_count_interval"),
                      "full_only_excluded_cases": d.get("full_only_excluded_cases"),
                      "track_slots": len(d.get("searches", []))}))


def main():
    sys.set_int_max_str_digits(20000)
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "output"):
        ap.add_argument(field, type=Path)
    args = ap.parse_args()
    run(args.parent.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
