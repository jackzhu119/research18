"""Generate exact counterexample cuts for the two remaining 44-chord allocations."""

import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import digest
from p95_reference_compact_omission_witnesses import read_historical_keys
from p95_reference_forty_chord_feasibility import COVER_SECONDS, evidence, exact, insert, masked_points
from p95_reference_half_chord_budget import LP_SECONDS, dot, lp_rows, support
from p95_reference_high_order_count_frontier import ledger
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE
from p95_reference_threshold_quota_frontier import gate_certificate
from p95_shared_raw_rank_patterns import rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_forty_chord_feasibility import RESULT_SHA as R121_SHA
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_threshold_quota_frontier import RESULT_SHA as R124_SHA
from verify_reference_two_exchange_superdesign import profile, support_read


METHODS = ("maximum_support", "minimum_excess")
BUDGETS = tuple(range(44, 50))
CASES = ((16, 28), (17, 27))
SLOTS_PER_GATE = 4
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20
MARGIN_DIVISOR = 64


def normalized_excess(line, u):
    values = {}
    for kind, j, _, terms, bound in lp_rows(line["t"], range(1, len(u) - 1)):
        if kind == "chord":
            values[j] = max(values.get(j, F(0)), sum(c * u[i] for i, c in terms) / bound - 1)
    return values


def minimum_excess(line, kept, target):
    t, w = line["t"], line["w"]
    n = len(t)
    caps = [4 * v * (1 - v) for v in t]
    omitted = sorted(set(range(1, n - 1)) - kept)
    col = {j: n + k for k, j in enumerate(omitted)}
    rows = lp_rows(t, range(1, n - 1))
    hard = lp_rows(t, kept)
    matrix = np.zeros((len(rows) + 1, n + len(omitted)))
    rhs = np.ones(len(rows) + 1)
    for q, (kind, j, _, terms, b) in enumerate(rows):
        assert b > 0
        for i, c in terms:
            matrix[q, i] = float(c / b)
        if kind == "chord" and j in col:
            matrix[q, col[j]] = -1.
    scale = line["zero"]
    assert scale > 0
    matrix[-1, :n] = [float(y / scale) for y in w]
    rhs[-1] = float(-target / scale)
    opt = linprog([0.] * n + [1.] * len(omitted), A_ub=matrix, b_ub=rhs,
                  bounds=[(-float(v), float(v)) for v in caps] + [(0., None)] * len(omitted),
                  method="highs", options={"time_limit": LP_SECONDS, "primal_feasibility_tolerance": 1.e-9,
                                           "dual_feasibility_tolerance": 1.e-9})
    answer = {"solver_status": int(opt.status), "solver_message": str(opt.message),
              "matrix_shape": list(matrix.shape), "construction_loss_exact": encode_step(target),
              "omitted_original_centers": [line["ids"][j] for j in omitted]}
    if opt.x is None or not np.all(np.isfinite(opt.x)):
        return None, answer
    u = list(map(rat, opt.x[:n]))
    u[0] = u[-1] = F(0)
    values = [(abs(v), cap) for v, cap in zip(u, caps, strict=True)]
    values.extend((sum(c * u[i] for i, c in terms), b) for _, _, _, terms, b in hard)
    alpha = min([F(1), *[b / a for a, b in values if a > b]])
    point = [v * alpha for v in u]
    bad, _ = profile(line, point)
    assert bad.isdisjoint(kept)
    residuals = normalized_excess(line, point)
    assert all(residuals[j] == 0 for j in kept)
    answer.update(raw_error_exact=exact(u), contraction_exact=encode_step(alpha), exact_point=exact(point),
                  validated_loss_exact=encode_step(-dot(w, point)),
                  actual_excess_exact=encode_step(sum(residuals.values())))
    return point, answer


def controls():
    line = {"t": [F(j, 4) for j in range(5)], "ids": list(range(5)), "w": [0, 1, 0, -1, 0],
            "base": [F(0)] * 5, "zero": F(3, 2)}
    kept = frozenset({1})
    q = F(3, 4)
    v = [F(0), -F(1, 4), F(0), F(1, 2), F(0)]
    bad, loss = profile(line, v)
    assert bad == {3} and loss == q and sum(normalized_excess(line, v).values()) == 1
    lo, hi, p = support(line["t"], line["w"], kept, line["base"], line["zero"])
    assert lo <= F(9, 8) <= hi and hi - lo < F(1, 10**9)
    u, e = minimum_excess(line, kept, q)
    assert e["solver_status"] == 0 and abs(-dot(line["w"], u) - q) < F(1, 10**9)
    assert abs(decode(e["actual_excess_exact"]) - 1) < F(1, 10**9)
    assert p["solver_status"] == 0 and -dot(line["w"], u) > F(2, 3)
    fail, f = minimum_excess(line, kept, F(2))
    assert fail is None and f["solver_status"] == 2
    return {"target_exact": encode_step(q), "analytic_excess_minimum_exact": encode_step(F(1)),
            "analytic_valid_witness": exact(v), "full_support_interval_exact": exact((lo, hi)),
            "sparse_solution": e, "out_of_box_status": f["solver_status"],
            "analytic_score_equals_target": loss == q and not loss > q}


def inputs(parent, old, frontier, verified):
    root = parent.parent
    p120, p121, p123 = (root / f"round-{j}" for j in (120, 121, 123))
    r120, r121, r123 = [audited_parent(*a) for a in ((p120, R120_SHA), (p121, R121_SHA), (p123, R123_SHA))]
    cert, tracks, source_files, vectors, cache = evidence(p120, r120)
    n = NAMES[0]
    line = tracks[n][1]
    for k in ("query_exact_nm", "original_readouts", "original_reference_indices", "target_P95_exact_nm"):
        assert old[k] == r123[k] == r121[k]
    assert old["query_exact_nm"] == frontier["query_exact_nm"]
    assert decode(r120["global_50_interval_exact_nm"][0]) >= decode(old["query_exact_nm"])
    assert frontier["count_interval"] == [44, 50] and frontier["R124_result_sha256"] == R124_SHA
    p = p123 / "verified-high-order-count-frontier.json"
    assert digest(p) == frontier["R123_frontier_sha256"] == read_json(p123 / "archive_receipt.json")["frontier_sha256"]
    ref = frontier["prior_R123_full_catalog_sources"][f"{n}/1"]
    p = p123 / ref["file"]
    assert digest(p) == ref["sha256"] == read_json(p123 / "verification.json")["proof_files_sha256"][p.name]
    packet = read_json(p)
    assert packet["original_centers"] == line["ids"][1:-1]
    catalog = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"]))
               for a in packet["catalog"]}
    assert len(catalog) == len(packet["catalog"]) == 1425
    source_files[f"{p123.name}/{p.name}"] = ref["sha256"]
    rver = read_json(p121 / "verification.json")
    for row in r121["actual_supports"]:
        p = p121 / row["file"]
        assert digest(p) == row["sha256"] == rver["proof_files_sha256"][p.name]
        x = read_json(p)
        j = x["track"]
        (K, lo, hi), v, _, _ = support_read(tracks[n][j], x["chosen_original_centers"], x["support"])
        cache[n][j].setdefault(K, []).append((row["source"], lo, hi))
        vectors[j][row["source"]] = v
        source_files[f"{p121.name}/{p.name}"] = row["sha256"]
    seen = [set(), set()]
    auxiliary_keys = read_historical_keys(root, tracks[n], seen)
    bounds = {d: [list(map(decode, row)) for row in seq] for d, seq in frontier["combined_lower_profiles_exact"].items()}
    query = decode(old["query_exact_nm"])
    original, summary = ledger(cert, bounds, BUDGETS, query)
    q = parent / frontier["combined_ledger"]["file"]
    assert digest(q) == frontier["combined_ledger"]["sha256"] == verified["proof_files_sha256"][q.name]
    assert original == [r for r in read_json(q) if r["total"] in BUDGETS] and len(original) == 570
    survivor = [r for r in original if r["total"] == 44 and not r["strictly_excluded"]]
    assert survivor == frontier["remaining_at_44"] and [(x["certificate"], tuple(x["allocation"])) for x in survivor] == [(n, q) for q in CASES]
    allowed = (cert[n]["margin"] / query - cert[n]["extra"]) * cert[n]["norm"]
    goals = []
    for row in survivor:
        a, b = map(decode, row["track_lower_exact"])
        cap = allowed - a
        assert cap > b == bounds[n][1][row["allocation"][1]]
        goals.append({"allocation": row["allocation"], "original_track0_lower_exact": encode_step(a),
                      "previous_track1_lower_exact": encode_step(b), "original_track_gate_exact": encode_step(cap),
                      "minimum_excess_target_exact": encode_step(cap + (cap - b) / MARGIN_DIVISOR)})
    return cert, line, catalog, bounds, original, summary, goals, cache[n][1], vectors[1], seen[1], source_files, auxiliary_keys


def run(parent, output):
    now = time.monotonic
    started = now()
    here = Path(__file__).resolve().parent
    old = audited_parent(parent, R124_SHA)
    receipt, reviewed = [read_json(parent / k) for k in ("archive_receipt.json", "verification.json")]
    p = parent / "verified-threshold-count-frontier.json"
    assert digest(p) == receipt["frontier_sha256"] == reviewed["proof_files_sha256"][p.name]
    frontier = read_json(p)
    assert digest(RAW_ARCHIVE) == old["raw_archive_sha256"] == RAW_SHA
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {k: old[k] for k in ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
             "registered_R39_acquisitions", "prior_R55_replay_ids", "raw_archive_sha256", "new_real_acquisitions",
             "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored")}
    state.update(R124_result_sha256=R124_SHA, R124_frontier_sha256=receipt["frontier_sha256"],
                 R124_review_sha256=receipt["verification_sha256"], program_sha256=digest(Path(__file__)),
                 protocol_sha256=digest(here / "protocol.md"), theory_sha256=digest(here / "theory.md"),
                 original_count_interval=[44, 50], original_budgets=list(BUDGETS), margin_divisor=MARGIN_DIVISOR,
                 per_lp_seconds=LP_SECONDS, slots_per_gate_per_method=SLOTS_PER_GATE,
                 per_cover_seconds=COVER_SECONDS, total_seconds=TOTAL_SECONDS, reserved_replay_seconds=RESERVE_SECONDS)

    def save(stage, **values):
        state.update(values, stage=stage)
        atomic_json(cp, state)

    def register(label, obj):
        p = output / f"{label}.json"
        atomic_json(p, obj)
        return {"file": p.name, "sha256": digest(p)}

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (now() - started)))
    try:
        cert, line, archive, base, original, before, goals, cached, vectors, past, sources, old_keys = inputs(parent, old, frontier, reviewed)
        query = decode(old["query_exact_nm"])
        n = NAMES[0]
        ids = line["ids"][1:-1]
        save("plan_frozen", source_artifact_sha256=sources, prior_geometry_proofs_sha256=old_keys, controls=controls(),
             initial_catalog_size=len(archive), original_allocation_cases=len(original), original_bounds=before,
             original_ledger=register("original-allocations", original), query_plan=register("query-plan", goals))
        bank = {m: dict(archive) for m in METHODS}
        bounds = {m: {z: [list(f) for f in pair] for z, pair in base.items()} for m in METHODS}
        main = {m: bounds[m][n][1] for m in METHODS}
        done = {m: set() for m in METHODS}
        visited = {m: set() for m in METHODS}
        rows = []
        counted = Counter()
        dynamics = Counter()
        allowed = max(0., (TOTAL_SECONDS - RESERVE_SECONDS - (now() - started)) / len(METHODS))
        spent = dict.fromkeys(METHODS, 0.)
        for k in range(SLOTS_PER_GATE + 1):
            for goal in goals:
                q = goal["allocation"][1]
                gate = decode(goal["original_track_gate_exact"])
                target = decode(goal["minimum_excess_target_exact"])
                for m in METHODS:
                    if q in done[m] and k != SLOTS_PER_GATE:
                        continue
                    mark = now()
                    remaining = min(allowed - spent[m], started + TOTAL_SECONDS - RESERVE_SECONDS - mark)
                    row = {"method": m, "allocation": goal["allocation"], "sweep": k,
                           "old_catalog_size": len(bank[m]), "status": "time_budget"}
                    rows.append(row)
                    if remaining <= 0:
                        done[m].add(q)
                        continue
                    stamp = f"{m}-{k:02d}-quota-{q}"
                    cover = gate_certificate({**line, "floor": main[m]}, q, bank[m], gate, mark + remaining)
                    row.update(gate=register(f"{stamp}-cover", cover), status=cover["decision"])
                    lower = decode(cover["certified_lower_exact"])
                    for h in range(q + 1):
                        main[m][h] = max(main[m][h], lower)
                    if cover["decision"] != "feasible" or k == SLOTS_PER_GATE:
                        done[m].add(q)
                    elif remaining - (now() - mark) < LP_SECONDS:
                        row["proposal_status"] = "time_budget"
                        done[m].add(q)
                    else:
                        O = cover["test"]["omitted_mask"]
                        K = frozenset(i + 1 for i in range(len(ids)) if not O & (1 << i))
                        picked = sorted(line["ids"][i] for i in K)
                        assert len(K) == q
                        row["selected_original_centers"] = picked
                        point, proof = None, None
                        if (q, K) in visited[m]:
                            row["proposal_status"] = "repeated_candidate"
                        elif m == METHODS[0] and K in cached:
                            source, lo, _ = max(cached[K], key=lambda x: x[1])
                            point = vectors[source]
                            proof = {"origin": "archive", "source": source, "loss_lower_exact": encode_step(lo)}
                            row["proposal_status"] = "archive_reused"
                        elif m == METHODS[0] and tuple(picked) in past:
                            row["proposal_status"] = "previously_solved_geometry"
                        elif m == METHODS[0]:
                            _, _, fit = support(line["t"], line["w"], K, line["base"], line["zero"])
                            counted[m] += 1
                            proof = {"origin": "new_support", "support": fit}
                            if fit["solver_status"] == 0:
                                _, point, _, _ = support_read(line, picked, fit)
                            row["proposal_status"] = "support_solved" if point is not None else "support_incomplete"
                        else:
                            point, fit = minimum_excess(line, K, target)
                            counted[m] += 1
                            proof = {"origin": "new_excess", "excess": fit}
                            row["proposal_status"] = "excess_point" if point is not None else "no_excess_point"
                        visited[m].add((q, K))
                        updated = 0
                        if point is not None and -dot(line["w"], point) > gate:
                            masks = masked_points(line, point)
                            assert all(V & O == V for _, V, _ in masks)
                            assert any(s > gate for _, _, s in masks)
                            updated = insert(bank[m], f"{output.name}/{stamp}-proposal.json", masks)
                            dynamics[m] += updated
                            row.update(least_strict_violations=min(V.bit_count() for _, V, s in masks if s > gate),
                                       validated_endpoint_loss_exact=encode_step(-dot(line["w"], point)))
                            proof["segment_points"] = [[encode_step(a), V, encode_step(s)] for a, V, s in masks]
                        if proof is not None:
                            row["proposal"] = register(f"{stamp}-proposal", proof)
                        row["new_improved_masks"] = updated
                        if not updated:
                            done[m].add(q)
                    row["elapsed_seconds"] = now() - mark
                    spent[m] += row["elapsed_seconds"]
            save("sweeps", sweeps=rows, new_lps_by_method=dict(counted), improved_masks=dict(dynamics),
                 matched_seconds_per_method=allowed, spent_seconds=spent)
        united = {z: [[max(a, b) for a, b in zip(bounds[METHODS[0]][z][t], bounds[METHODS[1]][z][t], strict=True)]
                      for t in (0, 1)] for z in NAMES}
        updates = {}
        old_count = sum(r["strictly_excluded"] for r in original)
        for m, f in [*bounds.items(), ("combined", united)]:
            pairs, notes = ledger(cert, f, BUDGETS, query)
            pending = [r for r in pairs if not r["strictly_excluded"]]
            first = min([50, *[r["total"] for r in pending]])
            updates[m] = {"final_ledger": register(f"{m}-allocation-ledger", pairs), "budget_bounds": notes,
                          "first_unexcluded": first, "remaining_at_boundary": [r for r in pending if r["total"] == first],
                          "additional_exclusions": sum(r["strictly_excluded"] for r in pairs) - old_count}
        assert all(counted[m] <= SLOTS_PER_GATE * len(goals) for m in METHODS)
        save("complete", decisions=updates, certification_count_interval=[updates["combined"]["first_unexcluded"], 50],
             new_lps_by_method=dict(counted), improved_masks=dict(dynamics))
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    d = {**state, "wall_seconds": now() - started, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", d)
    print(json.dumps({"stage": d["stage"], "count_interval": d.get("certification_count_interval"),
                      "new_lps_by_method": d.get("new_lps_by_method"), "improved_masks": d.get("improved_masks")}))


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    run(a.parent.resolve(), a.output.resolve())


if __name__ == "__main__":
    main()
