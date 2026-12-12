"""Recompute R126 proof inputs, signed supports, exact cuts and all quota ledgers."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_reference_compact_omission_witnesses import read_historical_keys
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA, radius
from verify_reference_forty_chord_feasibility import (
    RESULT_SHA as R121_SHA, exact, index_set, registered, verify_cut,
)
from verify_reference_high_order_count_frontier import RESULT_SHA as R123_SHA, allocation_rows
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_targeted_excess_witnesses import RESULT_SHA as R125_SHA, check_point
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "b514f614cbefb57ff5cc7602dc0ec2280b8035284d4df64bcad6da1bbf4b040d"
PROGRAM_SHA = "5ce3e26f85e6d10caecc8e03ccf02b6144ac9dc3278de9bbe6b2f51ed8bcce4d"
FRONTIER_125_SHA = "5b29ecb75ac54b8e682aadbea7c881a81cc80caf5753f0aad99293e6d78335f9"
MODES = ("source_direction", "shared_directions")
BUDGETS = range(45, 50)


def scalar(weights, point):
    return -sum(a * u for a, u in zip(weights, point, strict=True))


def points(line, y):
    x, w, base = (line[k] for k in ("t", "w", "base"))
    h = [b - a for a, b in zip(x, x[1:])]
    caps = [4 * z * (1 - z) for z in x]
    B = [4 * a * b for a, b in zip(h, h[1:])]
    sign_score = scalar(w, y)
    z = list(y) if sign_score >= 0 else [-u for u in y]

    def replay(a):
        assert a[0] == a[-1] == 0
        assert all(abs(v) <= b for v, b in zip(a, caps, strict=True))
        assert all(abs(a[j + 1] - a[j]) <= 4 * gap for j, gap in enumerate(h))
        return [a[j] - (b * a[j - 1] + l * a[j + 1]) / (l + b)
                for j, (l, b) in enumerate(zip(h, h[1:]), 1)]

    p = replay(base)
    q = replay(z)
    assert all(abs(v) <= b for v, b in zip(p, B, strict=True))
    borders = {F(1)}
    for a, c, b in zip(p, q, B, strict=True):
        if abs(c) > b:
            cut = ((b if c > 0 else -b) - a) / (c - a)
            assert 0 <= cut < 1
            borders.add(cut)
    out = []
    for k in sorted(borders):
        a = [u + k * (v - u) for u, v in zip(base, z, strict=True)]
        X = replay(a)
        bits = sum(1 << j for j, (v, b) in enumerate(zip(X, B, strict=True)) if abs(v) > b)
        out.append((k, bits, scalar(w, a)))
    return sign_score, out


def add(bank, source, samples):
    updated = 0
    for a, bits, s in samples:
        if bits not in bank or s > bank[bits][0]:
            bank[bits] = s, source, a
            updated += 1
    return updated


def bump(curve, k, v):
    curve[:k + 1] = [max(x, v) for x in curve[:k + 1]]


def verify_gate(doc, center, quota, gate, floor, bank, counts, mode):
    assert doc["original_centers"] == center and doc["quota"] == quota
    assert doc["target_exact"] == encode_step(gate) and doc["starting_floor_exact"] == encode_step(floor)
    if floor > gate:
        assert (doc["decision"], doc["cover_decisions"]) == ("inherited_strict", 0) and "test" not in doc
        upper_mask = None
        greater = None
        bound = floor
    else:
        check = doc["test"]
        verify_cut(check, bank, gate, center, quota)
        assert doc["decision"] == check["status"] and doc["cover_decisions"] == 1
        greater = min(x for x, _, _ in bank.values() if x > gate) if doc["decision"] == "infeasible" else None
        bound = greater if greater is not None else floor
        counts[mode, "cover"] += 1
        if "proof" in check:
            assert 0 < check["elapsed_seconds"] <= 1.5
            counts[mode, "branch"] += len(check["proof"]["master"]["proof_nodes"])
        upper_mask = check["omitted_mask"]
    assert doc["next_higher_exact"] == (None if greater is None else encode_step(greater))
    assert decode(doc["certified_lower_exact"]) == bound
    counts[mode, doc["decision"]] += 1
    if upper_mask is None:
        return bound, None
    K = sorted(set(center) - {center[i] for i in index_set(upper_mask, len(center))})
    assert len(K) == quota
    return bound, K


def verify_controls(c):
    line = {"t": [F(j, 4) for j in range(5)], "base": [F(0)] * 5}
    u = [F(0), -F(3, 4), F(0), F(3, 4), F(0)]
    a, b, z = [points({**line, "w": w}, u) for w in ([0, 1, 0, -1, 0], [0, -1, 0, 0, 0], [0, 0, -1, 0, 0])]
    assert (a[0], b[0], z[0]) == (F(3, 2), -F(3, 4), F(0))
    assert [v[1][0][:2] for v in (a,b,z)] == [(F(1, 3), 0)] * 3
    assert c["endpoint_scores_exact"] == exact([F(3, 2), F(3, 4), F(0)])
    assert c["crossing_parameter_exact"] == encode_step(F(1, 3)) and c["endpoint_mask"] == 5
    assert c["sign_flip_in_other_direction"]
    vals = [(0, F(1, 2), False), (0, F(1, 2), True), (1, F(1, 2), True), (0, F(3, 4), True)]
    for check, (k, gate, use) in zip(c["gates"], vals, strict=True):
        bank = {}
        if use:
            add(bank, "toy", b[1])
        true_min = min(max([F(0), *[s for m,(s,_,_) in bank.items() if all(not m & (1 << j) for j in K)]])
                       for K in combinations(range(3), k))
        assert (check["decision"] == "feasible") == (true_min <= gate)
        verify_gate(check, [1, 2, 3], k, gate, F(0), bank, Counter(), "toy")


def old_inputs(run, d, verified):
    root = run.parent
    p107, p108, p120, p121, p123, p125 = (root / f"round-{k}" for k in (107, 108, 120, 121, 123, 125))
    prior = [(p107, R107_SHA), (p108, R108_SHA), (p120, R120_SHA), (p121, R121_SHA), (p123, R123_SHA), (p125, R125_SHA)]
    r107, r108, r120, r121, r123, r125 = [audited_parent(*e) for e in prior]
    cert, tracks = provenance(root, r108, r107)
    ref = p125 / "verified-targeted-excess-frontier.json"
    assert digest(ref) == read_json(p125 / "archive_receipt.json")["frontier_sha256"] == d["R125_frontier_sha256"] == FRONTIER_125_SHA
    f = read_json(ref)
    assert f["count_interval"] == [45, 50] and f["R125_result_sha256"] == d["R125_result_sha256"] == R125_SHA
    assert d["R120_result_sha256"] == R120_SHA
    for k in ("original_readouts", "query_exact_nm", "target_P95_exact_nm", "original_reference_indices",
              "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert d[k] == r120[k] == r121[k] == r123[k] == r125[k]
    assert d["original_readouts"] == {"native":65536,"reference":702,"fixed_apertures":216,"new_real_measurements":0}
    assert len(d["original_reference_indices"]) == 112
    query = decode(d["query_exact_nm"])
    assert decode(f["certified_44_upper_exact_nm"]) < query
    assert decode(d["P95_decision_threshold_exact_nm"]) == 0 and decode(d["target_P95_exact_nm"]) < 0
    assert r120["global_50_classification"] == "attained" and decode(r120["global_50_interval_exact_nm"][0]) >= query
    assert d["raw_archive_sha256"] == r120["raw_data_sha256"] == RAW_SHA

    prev = dict(r121["prior_support_sha256"])
    for x in r121["actual_supports"]:
        prev[f"{p121.name}/{x['file']}"] = x["sha256"]
    prev[f"{p125.name}/{ref.name}"] = FRONTIER_125_SHA
    combined = p125 / f["combined_ledger"]["file"]
    assert digest(combined) == f["combined_ledger"]["sha256"]
    prev[f"{p125.name}/{combined.name}"] = f["combined_ledger"]["sha256"]
    profiles = {n:[list(map(decode, v)) for v in f["combined_lower_profiles_exact"][n]] for n in NAMES}
    initial, summary = allocation_rows(cert, profiles, BUDGETS, query)
    assert initial == [r for r in read_json(combined) if r["total"] in BUDGETS]
    assert len(initial) == d["original_allocations"] == 480 and summary[0]["original_cases"] == 92
    assert initial == registered(run, d["original_ledger"], verified)
    survivors = [r for r in initial if r["total"] == 45 and not r["strictly_excluded"]]
    assert survivors == f["remaining_at_45"] and len(survivors) == 7

    library = {n:[] for n in NAMES}
    v123 = read_json(p123 / "verification.json")["proof_files_sha256"]
    for n in NAMES:
        for t, line in enumerate(tracks[n]):
            file = f["original_R123_catalog_sources"][f"{n}/{t}"]
            m = p123 / file["file"]
            assert digest(m) == file["sha256"] == v123[m.name]
            prev[f"{p123.name}/{m.name}"] = file["sha256"]
            catalog = read_json(m)
            assert catalog["original_centers"] == line["ids"][1:-1]
            bank = {row["omission_mask"]:(decode(row["loss_exact"]),row["source"],decode(row["segment_parameter_exact"]))
                    for row in catalog["catalog"]}
            assert len(bank) == len(catalog["catalog"])
            assert all(0 <= v < 1 << (len(line["ids"]) - 2) for v in bank)
            library[n].append(bank)
            assert tracks[NAMES[0]][t]["ids"] == tracks[NAMES[1]][t]["ids"]
            assert tracks[NAMES[0]][t]["t"] == tracks[NAMES[1]][t]["t"]
            assert all(lo <= v <= line["zero"] for lo,v in zip(line["floor"],profiles[n][t],strict=True))
    assert d["calibration_centers"] == [53,49]
    v125 = read_json(p125 / "verification.json")["proof_files_sha256"]
    keys = [set(),set()]
    prev.update(read_historical_keys(root, tracks[NAMES[0]], keys))
    for seed, row in zip(d["common_seed_endpoints"], f["new_witness_endpoints"], strict=True):
        m = p125 / row["file"]
        assert digest(m) == row["sha256"] == seed["sha256"] == v125[m.name]
        n,t = row["certificate"],row["track"]
        K = row["retained_original_centers"]
        u = list(map(decode,row["endpoint_exact"]))
        rec = read_json(m)
        if row["method"] == "maximum_support":
            _, p, _, _ = support_read(tracks[n][t], K, rec["support"])
            assert list(p) == u
        else:
            p = rec["excess"]
            assert check_point(tracks[n][t], K, p, decode(p["construction_loss_exact"])) == u
        label = f"{p125.name}/{m.name}"
        assert seed["source"] == f"{label}#{t}" and seed["original_centers"] == K
        for direction in NAMES:
            add(library[direction][t], seed["source"], points(tracks[direction][t],u)[1])
        prev[label] = seed["sha256"]
    assert len(d["common_seed_endpoints"]) == 3
    assert d["sources_sha256"] == prev and len(prev) == 656
    assert all(digest(root/name) == sha for name,sha in prev.items())
    assert [list(map(len,library[n])) for n in NAMES] == [[2302,1429],[2338,1415]]
    return cert, tracks, library, profiles, survivors, query, keys


def derive_plan(cert, rows, query):
    plan = []
    for i, r in enumerate(rows, 1):
        n = r["certificate"]
        c = cert[n]
        cap = c["margin"] * c["norm"] / query - c["extra"] * c["norm"]
        assert cap > 0 and radius(c, cap) == query
        for t, k in enumerate(r["allocation"]):
            other = decode(r["track_lower_exact"][1 - t])
            g = cap - other
            plan.append({"slot":len(plan)+1,"layout_number":i,"certificate":n,"track":t,
                         "allocation":r["allocation"],"quota":k,"total_loss_cap_exact":encode_step(cap),
                         "frozen_partner_lower_exact":encode_step(other),"gate_exact":encode_step(g)})
    return plan


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    o = Path(__file__).resolve().parent
    path = o / "p95_reference_shared_boundary_witnesses.py"
    s, job = [read_json(run / f) for f in ("status.json", "job.json")]
    assert (s["state"],s["pid"],s["identity"],s["return_code"]) == ("completed",1239,"415844",0)
    assert job["program"] == s["program"] == str(path) and job["args"] == [str(run.parent / "round-125")]
    assert digest(raw) == RAW_SHA and digest(path) == d["program_sha256"] == PROGRAM_SHA
    assert digest(o / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(o / "theory.md") == d["theory_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k:v for k,v in d.items() if k != "checkpoint_sha256"}
    assert d["stage"] == "completed" and 0 < d["wall_seconds"] < d["total_seconds"] == 120
    assert (d["max_support_slots"],d["per_lp_seconds"],d["per_cover_seconds"],d["reserved_replay_seconds"]) == (14,4,1.5,20)
    assert d["original_budgets"] == list(BUDGETS)
    assert not any(d[k] for k in ("new_real_acquisitions","new_independent_calibrations","new_simulated_acquisitions","raw_rasters_rescored"))
    verify_controls(d["controls"])

    files = {}
    cert, tracks, lib, start, todo, query, old_keys = old_inputs(run, d, files)
    plan = derive_plan(cert, todo, query)
    assert len(plan) == 14 and registered(run, d["frozen_plan"], files) == plan
    stats = Counter()
    before = {n:[list(row) for row in start[n]] for n in NAMES}
    selected = {}
    for row, g in zip(plan, d["prepared_gates"], strict=True):
        n,t,k,i = (row[z] for z in ("certificate","track","quota","slot"))
        proof = registered(run, g["proof"], files)
        assert g["proof"]["file"] == f"shared-initial-gate-{i:02d}.json"
        assert all(g[z] == proof[z] == v for z,v in row.items()) and g["decision"] == proof["decision"]
        v,K = verify_gate(proof, tracks[n][t]["ids"][1:-1], k, decode(row["gate_exact"]), start[n][t][k], lib[n][t], stats, "common")
        assert K == g["retained_original_centers"]
        bump(before[n][t], k, v)
        if K is not None:
            selected[i] = K
    assert d["common_start_floors_exact"] == {n:[exact(v) for v in before[n]] for n in NAMES}

    banks = {m:{n:[dict(c) for c in lib[n]] for n in NAMES} for m in MODES}
    cache, used, updates = {}, set(), Counter()
    signed_rows, positions, segment_points = 0, 0, 0
    for row, trial in zip(plan, d["support_slots"], strict=True):
        n,t,i = (row[z] for z in ("certificate","track","slot"))
        assert all(trial[z] == v for z,v in row.items())
        if i not in selected:
            assert trial == {**row,"status":"no_finite_cover"}
            continue
        p = registered(run, trial["proof"], files)
        assert p["status"] == trial["status"] == "new_support"
        assert trial["proof"]["file"] == f"shared-support-{i:02d}.json"
        assert all(trial[k] == p[k] for k in trial.keys() - {"proof"})
        K = selected[i]
        assert K == p["retained_original_centers"] and (n,t,tuple(K)) not in used
        used.add((n,t,tuple(K)))
        assert tuple(K) not in old_keys[t] or n != NAMES[0]
        m = tracks[n][t]
        assert m["ids"] == p["original_reference_indices"]
        (_,lo,hi), u, a, b = support_read(m, K, p["support"])
        assert (a,b) == (p["replayed_signed_rows"],p["replayed_positions"])
        assert exact(u) == p["endpoint_exact"] and exact((lo,hi)) == p["loss_interval_exact"]
        assert p["solver_status"] == p["support"]["solver_status"] == 0 and 0 < p["elapsed_seconds"] <= 4
        signed_rows += a
        positions += b
        cache[i] = lo, hi, trial["proof"], K
        for direction in NAMES:
            score, S = points(tracks[direction][t],u)
            assert p["direction_scores"][direction] == {
                "signed_endpoint_score_exact":encode_step(score),
                "points":[[encode_step(x),y,encode_step(loss)] for x,y,loss in S]}
            segment_points += len(S)
            updates[MODES[1],direction,t] += add(banks[MODES[1]][direction][t], trial["proof"]["file"], S)
            if direction == n:
                updates[MODES[0],n,t] += add(banks[MODES[0]][n][t], trial["proof"]["file"], S)
    d_status = Counter(x["status"] for x in d["support_slots"])
    assert d_status == d["shared_support_status_counts"] == {"new_support":11,"no_finite_cover":3}
    assert d["catalog_updates"] == [{"method":m,"certificate":n,"track":t,"updates":updates[m,n,t]}
                                    for m in MODES for n in NAMES for t in (0,1)]

    layouts = []
    for i,r in enumerate(todo,1):
        if 2*i-1 not in cache or 2*i not in cache:
            continue
        a,b = cache[2*i-1],cache[2*i]
        lo,hi = a[0]+b[0], a[1]+b[1]
        n = r["certificate"]
        R = radius(cert[n],hi),radius(cert[n],lo)
        status = "attained" if R[0] >= query else "excluded_design" if R[1] < query else "unresolved_design"
        layouts.append({"layout_number":i,"certificate":n,"allocation":r["allocation"],
                        "tracks":[a[2],b[2]],"reference_centers":[a[3],b[3]],"loss_interval_exact":exact((lo,hi)),
                        "radius_interval_exact_nm":exact(R),"radius_interval_nm":list(map(float,R)),"classification":status})
    assert layouts == d["actual_layouts"] and len(layouts) == 4
    assert all(a["classification"] == "excluded_design" for a in layouts)

    after = {m:{n:[list(row) for row in before[n]] for n in NAMES} for m in MODES}
    order = [(row,m) for row in plan for m in (MODES if row["slot"]%2 else MODES[::-1])]
    for (row,m),trial in zip(order,d["final_gates"],strict=True):
        n,t,k,i = [row[z] for z in ("certificate","track","quota","slot")]
        proof = registered(run,trial["proof"],files)
        assert trial["method"] == m and trial["proof"]["file"] == f"{m}-final-gate-{i:02d}.json"
        assert all(trial[z] == proof[z] == v for z,v in row.items())
        assert all(trial[z] == proof[z] for z in ("decision","certified_lower_exact"))
        v,_ = verify_gate(proof,tracks[n][t]["ids"][1:-1],k,decode(row["gate_exact"]),before[n][t][k],banks[m][n][t],stats,m)
        bump(after[m][n][t],k,v)

    shared,local = after[MODES[1]],after[MODES[0]]
    assert shared == local
    tables = {}
    for mode, v in (("common",before),*after.items(),("combined",shared)):
        rows,summary = allocation_rows(cert,v,BUDGETS,query)
        note = d["summaries"][mode]
        assert note["track_lower_exact"] == {n:[exact(a) for a in v[n]] for n in NAMES}
        assert note["bounds_by_budget"] == summary and registered(run,note["ledger"],files) == rows
        tables[mode] = rows
    final = tables["combined"]
    assert tables[MODES[0]] == tables[MODES[1]] == final
    for k in ("strictly_improved_upper_cases_shared_vs_source","additional_exclusions_shared_vs_source",
              "additional_exclusions_source_vs_shared","strictly_improved_track_quota_floors_shared_vs_source"):
        assert d[k] == 0
    left = [r for r in final if r["total"] == 45 and not r["strictly_excluded"]]
    assert left == d["remaining_at_45"] and [(v["certificate"],v["allocation"]) for v in left] == [(NAMES[0],[18,27]),(NAMES[0],[19,26])]
    assert d["certification_count_interval"] == [45,50]
    assert [sum(r["total"]==45 and not r["strictly_excluded"] for r in tables[x]) for x in ("common","combined")] == [4,2]
    assert len(files) == 2 + 14 + 11 + 28 + 4 and set(files) <= {p.name for p in run.iterdir()}
    total_counts = {m:{k:v for (n,k),v in stats.items() if n == m} for m in ("common",*MODES)}
    assert all(total_counts[m].get("time_limit",0) == 0 for m in total_counts)
    registry = {}
    for n in NAMES:
        for t,b in enumerate(banks[MODES[1]][n]):
            p = run / f"verified-catalog-{n}-track-{t}.json"
            atomic_json(p, {"certificate":n,"track":t,"original_centers":tracks[n][t]["ids"][1:-1],
                            "catalog":[{"omission_mask":bits,"loss_exact":encode_step(v),"source":src,"segment_parameter_exact":encode_step(x)}
                                       for bits,(v,src,x) in sorted(b.items())]})
            files[p.name] = digest(p)
            registry[f"{n}/{t}"] = {"file":p.name,"sha256":files[p.name],"masks":len(b)}
    frontier = run / "verified-shared-boundary-frontier.json"
    atomic_json(frontier, {"R126_result_sha256":RESULT_SHA,"query_exact_nm":d["query_exact_nm"],
                           "count_interval":d["certification_count_interval"],"remaining_at_45":left,
                           "combined_ledger":d["summaries"]["combined"]["ledger"],
                           "combined_lower_profiles_exact":d["summaries"]["combined"]["track_lower_exact"],
                           "full_catalog_sources":registry,"common_seed_endpoints":d["common_seed_endpoints"],
                           "new_support_proofs":[r["proof"] for r in d["support_slots"] if r["status"]=="new_support"],
                           "R125_frontier_sha256":FRONTIER_125_SHA})
    files[frontier.name] = digest(frontier)
    units = verify_acquisition_units(run.parent)
    assert units["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert units["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status":"completed","result_sha256":RESULT_SHA,"source_archive_sha256":RAW_SHA,
            "verification_implementation_sha256":digest(Path(__file__)),"proof_files_sha256":files,
            "proof_artifacts":len(files),"input_artifacts":len(d["sources_sha256"]),"original_allocations_replayed":len(final),
            "new_support_LPs":len(cache),"new_support_rows":signed_rows,"new_support_positions":positions,"segment_points":segment_points,
            "coverage_records":total_counts,"catalog_updates_by_method":{m:sum(v for (label,_,_),v in updates.items() if m==label) for m in MODES},
            "new_strict_exclusions_shared_vs_source":0,"new_strict_quota_lower_bounds_shared_vs_source":0,
            "count_interval":[45,50],"open_45_counts":[7,4,2],"covered_actual_layouts":len(layouts),
            "best_actual_layout_upper_nm":max(a["radius_interval_nm"][1] for a in layouts),
            "upper_45_nm":float(decode(d["summaries"]["combined"]["bounds_by_budget"][0]["upper_exact_nm"])),
            **{k:d[k] for k in ("program_sha256","protocol_sha256","theory_sha256","checkpoint_sha256","wall_seconds")},**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("run","raw","output"):
        p.add_argument(n,type=Path)
    a = p.parse_args()
    v = verify(a.run.resolve(), a.raw)
    atomic_json(a.output,v)
    print(json.dumps({k:v[k] for k in v if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
