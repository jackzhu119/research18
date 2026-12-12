"""Compare local and shared scoring of original AFM error witnesses at 45 chords."""

import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_compact_omission_witnesses import read_historical_keys
from p95_reference_forty_chord_feasibility import COVER_SECONDS, evidence, exact, insert, masked_points
from p95_reference_half_chord_budget import LP_SECONDS, dot, support
from p95_reference_high_order_count_frontier import ledger
from p95_reference_threshold_quota_frontier import gate_certificate
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_forty_chord_feasibility import RESULT_SHA as R121_SHA, line_samples
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_targeted_excess_witnesses import RESULT_SHA as R125_SHA, check_point
from verify_reference_two_exchange_superdesign import support_read


METHODS = ("source_direction", "shared_directions")
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20
BUDGETS = tuple(range(45, 50))
TARGET_LAYOUTS = (
    (NAMES[0], (11, 34)), (NAMES[0], (14, 31)), (NAMES[0], (16, 29)),
    (NAMES[0], (17, 28)), (NAMES[0], (18, 27)), (NAMES[0], (19, 26)),
    (NAMES[1], (11, 34)),
)
MAX_SUPPORT_SLOTS = 14
SHARED_FIELDS = ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
                 "registered_R39_acquisitions", "prior_R55_replay_ids")


def scored(line, point):
    points = masked_points(line, point)
    assert points == line_samples(line, point)
    return points


def controls():
    t = [F(i, 4) for i in range(5)]
    point = [F(0), -F(3, 4), F(0), F(3, 4), F(0)]
    a = {"ids": list(range(5)), "t": t, "base": [F(0)] * 5, "floor": [F(0)] * 4}
    lines = [{**a, "w": w} for w in ([0, 1, 0, -1, 0], [0, -1, 0, 0, 0], [0, 0, -1, 0, 0])]
    joined = [scored(line, point) for line in lines]
    assert joined == [
        [(F(1, 3), 0, F(1, 2)), (F(1), 5, F(3, 2))],
        [(F(1, 3), 0, F(1, 4)), (F(1), 5, F(3, 4))],
        [(F(1, 3), 0, F(0)), (F(1), 5, F(0))],
    ]
    assert -dot(lines[1]["w"], point) == -F(3, 4)
    bank = {}
    insert(bank, "toy", joined[1])
    cases = []
    for quota, threshold, catalog, decision in (
        (0, F(1, 2), {}, "feasible"), (0, F(1, 2), bank, "infeasible"),
        (1, F(1, 2), bank, "feasible"), (0, F(3, 4), bank, "feasible"),
    ):
        proof = gate_certificate(lines[1], quota, catalog, threshold, time.monotonic() + 2)
        assert proof["decision"] == decision
        cases.append(proof)
    assert decode(cases[1]["certified_lower_exact"]) == F(3, 4)
    return {"endpoint_scores_exact": exact(x[-1][2] for x in joined),
            "crossing_parameter_exact": encode_step(F(1, 3)), "endpoint_mask": 5,
            "sign_flip_in_other_direction": True, "gates": cases}


def load(parent):
    root = parent.parent
    p120, p121, p123 = (root / f"round-{i}" for i in (120, 121, 123))
    old = audited_parent(parent, R125_SHA)
    r120, r121, r123 = [audited_parent(*args) for args in ((p120, R120_SHA), (p121, R121_SHA), (p123, R123_SHA))]
    assert all(old[k] == r120[k] == r121[k] == r123[k] for k in SHARED_FIELDS)
    assert digest(RAW_ARCHIVE) == old["raw_archive_sha256"] == r120["raw_data_sha256"] == RAW_SHA
    assert decode(old["target_P95_exact_nm"]) < 0 and len(old["original_reference_indices"]) == 112
    query = decode(old["query_exact_nm"])
    assert r120["global_50_classification"] == "attained"
    assert decode(r120["global_50_interval_exact_nm"][0]) >= query
    cert, tracks, sources, vectors, cache = evidence(p120, r120)
    receipt = read_json(parent / "archive_receipt.json")
    proof_files = read_json(parent / "verification.json")["proof_files_sha256"]
    path = parent / "verified-targeted-excess-frontier.json"
    frontier_sha = digest(path)
    assert frontier_sha == receipt["frontier_sha256"] == proof_files[path.name]
    f = read_json(path)
    assert f["R125_result_sha256"] == R125_SHA and f["query_exact_nm"] == old["query_exact_nm"]
    assert f["count_interval"] == old["certification_count_interval"] == [45, 50]
    assert decode(f["certified_44_upper_exact_nm"]) < query
    sources[f"{parent.name}/{path.name}"] = frontier_sha

    floors = {name: [list(map(decode, row)) for row in f["combined_lower_profiles_exact"][name]] for name in NAMES}
    initial, summary = ledger(cert, floors, BUDGETS, query)
    path = parent / f["combined_ledger"]["file"]
    sources[f"{parent.name}/{path.name}"] = digest(path)
    assert digest(path) == f["combined_ledger"]["sha256"] == receipt["combined_ledger_sha256"] == proof_files[path.name]
    assert initial == [r for r in read_json(path) if r["total"] in BUDGETS]
    assert len(initial) == 480 and summary[0]["original_cases"] == 92
    survivors = [r for r in initial if r["total"] == 45 and not r["strictly_excluded"]]
    assert survivors == f["remaining_at_45"]
    assert tuple((r["certificate"], tuple(r["allocation"])) for r in survivors) == TARGET_LAYOUTS

    catalog_proofs = read_json(p123 / "verification.json")["proof_files_sha256"]
    catalogs = {name: [] for name in NAMES}
    for name in NAMES:
        for t, line in enumerate(tracks[name]):
            c = f["original_R123_catalog_sources"][f"{name}/{t}"]
            p = p123 / c["file"]
            assert digest(p) == c["sha256"] == catalog_proofs[p.name]
            packet = read_json(p)
            assert packet["original_centers"] == line["ids"][1:-1]
            assert 0 < len(floors[name][t]) == len(line["floor"])
            bound = floors[name][t]
            assert all(x >= y for x, y in zip(bound, bound[1:]))
            assert all(0 < x <= y <= line["zero"] for x, y in zip(line["floor"], bound, strict=True))
            catalog = {a["omission_mask"]: (decode(a["loss_exact"]), a["source"], decode(a["segment_parameter_exact"]))
                       for a in packet["catalog"]}
            assert len(catalog) == len(packet["catalog"]) and all(0 <= m < 1 << (len(line["ids"]) - 2) for m in catalog)
            catalogs[name].append(catalog)
            sources[f"{p123.name}/{p.name}"] = c["sha256"]
    assert [list(map(len, catalogs[n])) for n in NAMES] == [[2302, 1425], [2338, 1411]]

    def remember(n, t, centers, proof, label):
        (key, lo, hi), point, _, _ = support_read(tracks[n][t], centers, proof)
        cache[n][t].setdefault(key, []).append((label, lo, hi))
        vectors[t][label] = point

    old_proofs = read_json(p121 / "verification.json")["proof_files_sha256"]
    for r in r121["actual_supports"]:
        p = p121 / r["file"]
        assert digest(p) == r["sha256"] == old_proofs[p.name]
        a = read_json(p)
        n, t = NAMES[0], a["track"]
        assert a["original_reference_indices"] == tracks[n][t]["ids"]
        remember(n, t, a["chosen_original_centers"], a["support"], r["source"])
        sources[f"{p121.name}/{p.name}"] = r["sha256"]

    seeds = []
    known = {n: [set(), set()] for n in NAMES}
    sources.update(read_historical_keys(root, tracks[NAMES[0]], known[NAMES[0]]))
    for record in f["new_witness_endpoints"]:
        p = parent / record["file"]
        assert digest(p) == record["sha256"] == proof_files[p.name]
        n, t = record["certificate"], record["track"]
        q = read_json(p)
        assert n == NAMES[0] and t == 1
        label = f"{parent.name}/{p.name}"
        source = f"{label}#{t}"
        point = list(map(decode, record["endpoint_exact"]))
        centers = record["retained_original_centers"]
        if record["method"] == "maximum_support":
            assert q["support"]["adverse_errors_exact"] == record["endpoint_exact"]
            remember(n, t, centers, q["support"], source)
        else:
            extra = q["excess"]
            assert point == check_point(tracks[n][t], centers, extra, decode(extra["construction_loss_exact"]))
        for other in NAMES:
            insert(catalogs[other][t], source, scored(tracks[other][t], point))
        seeds.append({"source": source, "original_centers": centers, "sha256": record["sha256"]})
        sources[label] = record["sha256"]
    assert len(seeds) == 3
    return {"old": old, "query": query, "cert": cert, "tracks": tracks, "catalogs": catalogs, "floors": floors,
            "initial": initial, "summary": summary, "survivors": survivors, "cache": cache, "vectors": vectors,
            "known": known, "sources": sources, "seeds": seeds, "frontier_sha": frontier_sha}


def freeze(data):
    plan = []
    for i, row in enumerate(data["survivors"], 1):
        n = row["certificate"]
        c = data["cert"][n]
        query = data["query"]
        cap = (c["margin"] / query - c["extra"]) * c["norm"]
        assert cap > 0 and tolerance(c, cap) == query
        for t, k in enumerate(row["allocation"]):
            other = decode(row["track_lower_exact"][1 - t])
            gate = cap - other
            assert gate >= data["floors"][n][t][k]
            plan.append({"slot": len(plan) + 1, "layout_number": i, "certificate": n, "track": t,
                         "allocation": row["allocation"], "quota": k, "total_loss_cap_exact": encode_step(cap),
                         "frozen_partner_lower_exact": encode_step(other), "gate_exact": encode_step(gate)})
    assert len(plan) == MAX_SUPPORT_SLOTS
    return plan


def proof_file(output, name, body):
    p = output / name
    atomic_json(p, body)
    return {"file": name, "sha256": digest(p)}


def certify(row, data, bank, floors, deadline):
    n, t, k = (row[v] for v in ("certificate", "track", "quota"))
    line = data["tracks"][n][t]
    return gate_certificate({**line, "floor": floors[n][t]}, k, bank[n][t],
                            decode(row["gate_exact"]), deadline)


def propagate(curve, quota, bound):
    for j in range(quota + 1):
        curve[j] = max(curve[j], bound)


def actual_support(row, centers, data, deadline):
    n, t = row["certificate"], row["track"]
    line = data["tracks"][n][t]
    key = frozenset(i for i, j in enumerate(line["ids"]) if j in centers)
    assert len(key) == len(centers) == row["quota"]
    past = data["cache"][n][t].get(key, [])
    if past:
        src, lo, _ = max(past, key=lambda r: r[1])
        bound_src, _, hi = min(past, key=lambda r: r[2])
        u = data["vectors"][t][src]
        assert lo <= hi and -dot(line["w"], u) == lo
        meta = {"status": "reused", "lower_source": src, "upper_source": bound_src}
    elif tuple(sorted(centers)) in data["known"][n][t]:
        return {"status": "known_geometry_without_cached_interval"}
    elif time.monotonic() + LP_SECONDS + 1 > deadline:
        return {"status": "not_solved_budget"}
    else:
        started = time.monotonic()
        lo, hi, doc = support(line["t"], line["w"], key, line["base"], line["zero"])
        (verified_key, a, b), u, signed_rows, positions = support_read(line, centers, doc)
        assert (verified_key, a, b) == (key, lo, hi)
        meta = {"status": "new_support", "elapsed_seconds": time.monotonic() - started, "support": doc,
                "replayed_signed_rows": signed_rows, "replayed_positions": positions,
                "solver_status": doc["solver_status"]}
    return {**meta, "retained_original_centers": centers, "original_reference_indices": line["ids"],
            "loss_interval_exact": exact((lo, hi)), "endpoint_exact": exact(u)}


def points_record(line, point):
    return {"signed_endpoint_score_exact": encode_step(-dot(line["w"], point)),
            "points": [[encode_step(a), m, encode_step(s)] for a, m, s in scored(line, point)]}


def actual_layouts(state, data, plan):
    layouts = []
    for i in range(1, len(data["survivors"]) + 1):
        slots = [r for r in state["support_slots"] if r["layout_number"] == i and "loss_interval_exact" in r]
        if len(slots) != 2:
            continue
        n = plan[2 * (i - 1)]["certificate"]
        lo = sum(decode(s["loss_interval_exact"][0]) for s in slots)
        hi = sum(decode(s["loss_interval_exact"][1]) for s in slots)
        cap = decode(plan[2 * (i - 1)]["total_loss_cap_exact"])
        assert 0 < lo <= hi
        interval = tolerance(data["cert"][n], hi), tolerance(data["cert"][n], lo)
        if hi <= cap:
            label = "attained"
        elif lo > cap:
            label = "excluded_design"
        else:
            label = "unresolved_design"
        layouts.append({"layout_number": i, "certificate": n, "allocation": plan[2 * (i - 1)]["allocation"],
                        "tracks": [s["proof"] for s in slots], "reference_centers": [s["retained_original_centers"] for s in slots],
                        "loss_interval_exact": exact((lo, hi)), "radius_interval_exact_nm": exact(interval),
                        "radius_interval_nm": list(map(float, interval)), "classification": label})
    return layouts


def run(parent, output):
    start = time.monotonic()
    here = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    data = load(parent)
    plan = freeze(data)
    work_end = start + TOTAL_SECONDS - RESERVE_SECONDS
    solve_end = work_end - 2 * len(plan) * (COVER_SECONDS + .05)
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    state = {k: data["old"][k] for k in SHARED_FIELDS}
    state.update(R125_result_sha256=R125_SHA, R125_frontier_sha256=data["frontier_sha"],
                 R120_result_sha256=R120_SHA, raw_archive_sha256=RAW_SHA,
                 program_sha256=digest(Path(__file__)), protocol_sha256=digest(here / "protocol.md"),
                 theory_sha256=digest(here / "theory.md"), inherited_count_interval=[45, 50],
                 P95_decision_threshold_exact_nm=encode_step(F(0)),
                 calibration_centers=[53, 49], original_budgets=list(BUDGETS), original_allocations=480,
                 max_support_slots=MAX_SUPPORT_SLOTS, per_lp_seconds=LP_SECONDS,
                 per_cover_seconds=COVER_SECONDS, total_seconds=TOTAL_SECONDS, reserved_replay_seconds=RESERVE_SECONDS,
                 new_real_acquisitions=0, new_independent_calibrations=0, new_simulated_acquisitions=0,
                 raw_rasters_rescored=0, controls=controls(), sources_sha256=data["sources"],
                 common_seed_endpoints=data["seeds"], prepared_gates=[], support_slots=[], final_gates=[])
    state["frozen_plan"] = proof_file(output, "frozen-query-plan.json", plan)
    state["original_ledger"] = proof_file(output, "original-allocation-ledger.json", data["initial"])
    checkpoint = output / "checkpoint.json"

    def save(stage):
        state["stage"] = stage
        atomic_json(checkpoint, state)

    save("frozen")
    common = data["catalogs"]
    original_floors = data["floors"]
    floors = {name: [list(v) for v in original_floors[name]] for name in NAMES}
    retained = {}
    for row in plan:
        proof = certify(row, data, common, original_floors, solve_end)
        n, t, k = row["certificate"], row["track"], row["quota"]
        propagate(floors[n][t], k, decode(proof["certified_lower_exact"]))
        if proof["decision"] == "feasible":
            omitted = proof["test"]["omitted_mask"]
            ids = data["tracks"][n][t]["ids"][1:-1]
            assert omitted.bit_count() == len(ids) - k
            retained[row["slot"]] = sorted(j for i, j in enumerate(ids) if not omitted & 1 << i)
        reference = proof_file(output, f"shared-initial-gate-{row['slot']:02d}.json", {**row, **proof})
        state["prepared_gates"].append({**row, "decision": proof["decision"], "proof": reference,
                                        "retained_original_centers": retained.get(row["slot"])})
        save("preparing")
    assert len(retained) <= MAX_SUPPORT_SLOTS
    banks = {m: {n: [dict(c) for c in common[n]] for n in NAMES} for m in METHODS}
    gain = Counter()
    for row in plan:
        slot = row["slot"]
        if slot not in retained:
            state["support_slots"].append({**row, "status": "no_finite_cover"})
            continue
        n, t = row["certificate"], row["track"]
        e = actual_support(row, retained[slot], data, solve_end)
        saved = {**row, **{k: v for k, v in e.items() if k not in ("support", "endpoint_exact", "original_reference_indices")}}
        if "endpoint_exact" in e:
            u = list(map(decode, e["endpoint_exact"]))
            scored_by_direction = {v: points_record(data["tracks"][v][t], u) for v in NAMES}
            filename = f"shared-support-{slot:02d}.json"
            for mode in METHODS:
                recipients = (n,) if mode == METHODS[0] else NAMES
                for v in recipients:
                    points = [(decode(a), mask, decode(s)) for a, mask, s in scored_by_direction[v]["points"]]
                    gain[mode, v, t] += insert(banks[mode][v][t], filename, points)
            saved["proof"] = proof_file(output, filename, {**row, **e, "direction_scores": scored_by_direction})
        state["support_slots"].append(saved)
        save("shared_supports")
    state["actual_layouts"] = actual_layouts(state, data, plan)
    state["common_start_floors_exact"] = {n: [exact(row) for row in floors[n]] for n in NAMES}
    end_floors = {m: {n: [list(v) for v in floors[n]] for n in NAMES} for m in METHODS}
    for row in plan:
        n, t, k, slot = (row[key] for key in ("certificate", "track", "quota", "slot"))
        order = METHODS if slot % 2 else METHODS[::-1]
        for mode in order:
            proof = certify(row, data, banks[mode], floors, work_end)
            propagate(end_floors[mode][n][t], k, decode(proof["certified_lower_exact"]))
            reference = proof_file(output, f"{mode}-final-gate-{slot:02d}.json", {**row, **proof})
            state["final_gates"].append({**row, "method": mode, "decision": proof["decision"],
                                         "certified_lower_exact": proof["certified_lower_exact"], "proof": reference})
        save("final_gates")

    combined = {n: [list(map(max, zip(*[end_floors[m][n][t] for m in METHODS], strict=True)))
                    for t in (0, 1)] for n in NAMES}
    state["summaries"] = {}
    tables = {}
    for label, bounds in [("common", floors), *end_floors.items(), ("combined", combined)]:
        cases, counts = ledger(data["cert"], bounds, BUDGETS, data["query"])
        assert len(cases) == len(data["initial"])
        tables[label] = cases
        state["summaries"][label] = {"bounds_by_budget": counts, "track_lower_exact": {n: [exact(r) for r in bounds[n]] for n in NAMES},
                                     "ledger": proof_file(output, f"{label}-allocation-ledger.json", cases)}
    c, d = (tables[k] for k in METHODS)
    state["strictly_improved_upper_cases_shared_vs_source"] = sum(decode(b["upper_exact_nm"]) < decode(a["upper_exact_nm"]) for a, b in zip(c, d, strict=True))
    state["additional_exclusions_shared_vs_source"] = sum(b["strictly_excluded"] and not a["strictly_excluded"] for a, b in zip(c, d, strict=True))
    state["additional_exclusions_source_vs_shared"] = sum(a["strictly_excluded"] and not b["strictly_excluded"] for a, b in zip(c, d, strict=True))
    state["strictly_improved_track_quota_floors_shared_vs_source"] = sum(
        b > a for n in NAMES for t in (0, 1)
        for a, b in zip(end_floors[METHODS[0]][n][t], end_floors[METHODS[1]][n][t], strict=True))
    state["catalog_updates"] = [{"method": m, "certificate": n, "track": t, "updates": gain[m, n, t]}
                                for m in METHODS for n in NAMES for t in (0, 1)]
    state["shared_support_status_counts"] = dict(Counter(v["status"] for v in state["support_slots"]))
    state["remaining_at_45"] = [v for v in tables["combined"] if v["total"] == 45 and not v["strictly_excluded"]]
    bounds = state["summaries"]["combined"]["bounds_by_budget"]
    lo = next((b["total"] for b in bounds if b["unexcluded"]), 50)
    attained = [v for v in state["actual_layouts"] if v["classification"] == "attained"]
    hi = 45 if attained else 50
    assert lo <= hi
    state["certification_count_interval"] = [lo, hi]
    state["wall_seconds"] = time.monotonic() - start
    save("completed")
    atomic_json(output / "results.json", {**state, "checkpoint_sha256": digest(checkpoint)})


def main():
    sys.set_int_max_str_digits(20000)
    signal.signal(signal.SIGALRM, time_limit)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        data = load(args.parent.resolve())
        plan = freeze(data)
        tests = controls()
        print(json.dumps({"allocation_cases": len(data["initial"]), "original_45_cases": data["summary"][0]["original_cases"],
                          "surviving_45_allocations": len(data["survivors"]), "shared_slots": len(plan),
                          "R125_frontier_sha256": data["frontier_sha"], "source_artifacts": len(data["sources"]),
                          "common_catalog_sizes": {n: list(map(len, data["catalogs"][n])) for n in NAMES},
                          "control_scores_exact": tests["endpoint_scores_exact"], "control_gates": [r["decision"] for r in tests["gates"]]}))
    elif args.output:
        run(args.parent.resolve(), args.output.resolve())
    else:
        parser.error("provide an output directory for a research run")


if __name__ == "__main__":
    main()
