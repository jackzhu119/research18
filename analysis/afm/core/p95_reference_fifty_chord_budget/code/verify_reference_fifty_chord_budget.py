"""Independently replay R120's rational supports, complete families and count bound."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
from typing import NamedTuple

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_dual_recombination import RESULT_SHA as R119_SHA, compare_plans, history
from verify_reference_pending_additions import NAMES
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "32b6bacbce28651d4fc1b906ce122e279348814a61da7f406a83a790dbe38260"
BUDGET = 50


class Option(NamedTuple):
    chosen: tuple
    donor: tuple
    upper: F
    label: str
    deleted: int
    scale: F


def encode(values):
    return list(map(encode_step, values))


def radius(cert, loss):
    return cert["margin"] * cert["norm"] / (cert["extra"] * cert["norm"] + loss)


def classify(interval, query):
    lo, hi = interval
    return "excluded" if hi < query else "attained" if query <= lo else "open"


def control(saved):
    t = [F(0), F(3, 8), F(5, 8), F(1)]
    bounds = [4 * x * (1 - x) for x in t]
    h = [b - a for a, b in zip(t[:-1], t[1:], strict=True)]
    cases = [
        ((), [F(0), -F(1, 2), F(1, 2), F(0)], 4 * h[1]),
        ((1,), [F(0), F(3, 16), F(15, 16), F(0)], F(3, 8) + F(2, 5) * bounds[2]),
        ((1, 2), [F(0), -F(15, 64), F(15, 64), F(0)], 2 * F(3, 8) * F(5, 8)),
    ]
    maxima = []
    for chosen, y, dual in cases:
        assert all(abs(v) <= b for v, b in zip(y, bounds, strict=True))
        assert all(abs(b - a) <= 4 * d for a, b, d in zip(y[:-1], y[1:], h, strict=True))
        for j in chosen:
            left, right = h[j - 1:j + 1]
            assert abs(y[j] - (right * y[j - 1] + left * y[j + 1]) / (left + right)) <= 4 * left * right
        assert y[2] - y[1] == dual
        maxima.append(dual)
    assert saved == {"track_loss_exact": encode(maxima), "single_deletion_exact": encode_step(F(9, 4)),
                     "mixed_loss_exact": encode_step(F(31, 16)), "mixed_allocation": [0, 2],
                     "equal_radius_is_attained": True}
    scores = [maxima[k] + 2 * maxima[2 - k] for k in range(3)]
    assert min(scores[1:]) == F(9, 4) and min(scores) == scores[0] == F(31, 16)
    assert classify((scores[0], scores[0]), scores[0]) == "attained"
    assert classify((scores[0], scores[0]), 2) == "excluded"
    assert classify((scores[0], 2), 2) == "open"


def replay_parent(run, d):
    parent = run.parent / "round-119"
    old = audited_parent(parent, R119_SHA)
    assert d["R119_result_sha256"] == R119_SHA and d["R119_verification_sha256"] == digest(parent / "verification.json")
    for key in ("query_exact_nm", "target_P95_exact_nm", "original_readouts", "original_reference_indices",
                "registered_R39_acquisitions", "prior_R55_replay_ids"):
        assert d[key] == old[key]
    assert d["inherited_51_interval_exact_nm"] == old["pooled_interval_exact_nm"]
    cert, lines, records, cache, _, _ = history(parent, old)
    assert sum(map(len, records)) == 327
    checked_files = {}
    plan, _ = compare_plans(parent, old, lines, cert, records, checked_files)
    review, receipt = [read_json(parent / fname) for fname in ("verification.json", "archive_receipt.json")]
    for name, field in (("verified-actual-layouts.json", "actual_layouts_sha256"),
                        ("pairing-plan.json", "pairing_plan_sha256")):
        assert digest(parent / name) == review["proof_files_sha256"][name] == receipt[field] == d[f"R119_{field}"]
    assert checked_files["pairing-plan.json"] == receipt["pairing_plan_sha256"]

    expected = dict(old["source_file_hashes"])
    for name, sha in sorted(review["proof_files_sha256"].items()):
        if name.startswith("actual-support-"):
            path = parent / name
            assert digest(path) == sha
            f = read_json(path)
            n, t = f["certificate"], f["track"]
            assert f["original_reference_indices"] == lines[n][t]["ids"]
            (K, a, b), _, _, _ = support_read(lines[n][t], f["centers"], f["support"])
            key = f"{parent.name}/{name}"
            cache[n][t].setdefault(K, []).append((f"{key}#{t}", a, b))
            expected[key] = sha
    assert len(expected) == 328 and expected == d["prior_files_sha256"]
    register = read_json(parent / "verified-actual-layouts.json")
    assert register["R119_result_sha256"] == R119_SHA and register["selected_total_chords"] == 51
    assert register["query_exact_nm"] == d["query_exact_nm"]
    parents = {}
    for n in NAMES:
        parents[n] = [item["chosen_original_centers"] for item in register["attaining_layouts"] if item["certificate"] == n]
        assert len(parents[n]) == 2 and all(list(map(len, pair)) == [19, 32] for pair in parents[n])
    assert parents[NAMES[0]] == parents[NAMES[1]]
    return cert, lines, cache, parents, plan


def read_proofs(run, d, lines, bank, parents, files):
    queue, sessions = [], {}
    for n, trials in parents.items():
        for i, S in enumerate(trials):
            for t, C in enumerate(S):
                for j in C:
                    pair = [list(S[0]), list(S[1])]
                    pair[t].remove(j)
                    node = {"certificate": n, "parent_index": i, "removed_track": t,
                            "removed_original_center": j, "original_centers": pair}
                    queue.append(node)
                    sessions.setdefault((n, t, frozenset(lines[n][t]["ids"].index(c) for c in pair[t])), None)
    info = d["deletion_plan"]
    p = run / info["file"]
    assert p.name == "deletion-plan.json" and digest(p) == info["sha256"] and read_json(p) == queue
    files[p.name] = info["sha256"]
    assert d["original_deletion_cases"] == len(queue) == 204 and d["distinct_deletion_support_keys"] == len(sessions) == 138
    unique_layouts = {(r["certificate"], tuple(map(tuple, r["original_centers"]))) for r in queue}
    assert len(unique_layouts) == 202
    unresolved = [(n, t, K) for n, t, K in sessions if K not in bank[n][t]]
    assert d["shared_probe_counts"] == {"reused": len(sessions) - len(unresolved), "solved": len(unresolved)} == {
        "reused": 3, "solved": 135,
    }
    rows = positions = 0
    elapsed = 0.
    assert len(d["actual_supports"]) == len(unresolved) == d["unique_new_support_LPs"] == 135
    for i, ((n, t, K), row) in enumerate(zip(unresolved, d["actual_supports"], strict=True), 1):
        p = run / row["file"]
        assert p.name == f"actual-support-{i:03d}.json" and digest(p) == row["sha256"]
        f = read_json(p)
        assert {k: f[k] for k in row if k not in ("file", "sha256")} == {
            k: v for k, v in row.items() if k not in ("file", "sha256")
        }
        line = lines[n][t]
        assert (f["certificate"], f["track"], f["original_reference_indices"]) == (n, t, line["ids"])
        assert f["phase"] == "shared_single_deletion" and f["solver_status"] == f["support"]["solver_status"] == 0
        (Q, a, b), _, nrows, npos = support_read(line, f["centers"], f["support"])
        assert K == Q and (row["rows"], row["positions"]) == (nrows, npos)
        assert 0 < f["elapsed_seconds"] <= d["wall_seconds"]
        elapsed += f["elapsed_seconds"]
        rows += nrows
        positions += npos
        files[p.name] = row["sha256"]
        bank[n][t][K] = [(f"{run.name}/{p.name}#{t}", a, b)]
    assert elapsed < d["wall_seconds"]
    return queue, rows, positions


def layout(n, method, centers, cert, lines, bank, query, extra=None):
    records = []
    bounds = []
    for t, C in enumerate(centers):
        line = lines[n][t]
        assert C == sorted(set(C)) and set(C) <= set(line["ids"][1:-1])
        K = frozenset(line["ids"].index(j) for j in C)
        evidence = bank[n][t].get(K, [])
        upper = min([line["zero"], *[h for _, _, h in evidence]])
        lower = max([line["floor"][len(K)], *[l for _, l, _ in evidence]])
        if extra:
            assert set(extra[t].chosen) <= K
            upper = min(upper, extra[t].upper)
        assert 0 < lower <= upper
        bounds.append((lower, upper))
        records.append({"track": t, "original_centers": C, "support_interval_exact": encode((lower, upper)),
                        "exact_configuration_evidence": [src for src, _, _ in evidence]})
    assert sum(map(len, centers)) == 50
    lo, hi = (sum(b[j] for b in bounds) for j in (0, 1))
    rho = radius(cert[n], hi), radius(cert[n], lo)
    assert rho[0] <= rho[1]
    return {"certificate": n, "method": method, "allocation": list(map(len, centers)), "tracks": records,
            "support_interval_exact": encode((lo, hi)), "radius_interval_exact_nm": encode(rho),
            "radius_interval_nm": list(map(float, rho)), "classification": classify(rho, query)}


def from_saved(line, saved, caller):
    return Option(tuple(line["ids"].index(i) for i in saved["required_original_centers"]),
                  tuple(line["ids"].index(i) for i in saved["source_original_centers"]),
                  decode(saved["support_upper_exact"]), f"round-119/{caller}/{saved['source']}",
                  saved["positive_deletions"], decode(saved["ray_scale_exact"]))


def packaged(line, o):
    return {"source": o.label, "positive_deletions": o.deleted,
            "required_original_centers": [line["ids"][k] for k in o.chosen],
            "source_original_centers": [line["ids"][k] for k in o.donor], "ray_scale_exact": encode_step(o.scale),
            "support_upper_exact": encode_step(o.upper)}


def derive_pair(n, tracks, bank, old_plan):
    keep = []
    for t, line in enumerate(tracks):
        records = [Option((), (), line["zero"], "verified_empty_track", 0, F(0))]
        for d in old_plan:
            if d["certificate"] == n:
                records.extend(from_saved(line, x, d["method"]) for x in d["option_by_selected_count"][t])
        for K, entries in bank[n][t].items():
            C = tuple(sorted(K))
            records.extend(Option(C, C, b, s, 0, F(1)) for s, _, b in entries)
        keep.append([
            min((x for x in records if len(x.chosen) == k), key=lambda x: (
                x.upper, [line["ids"][i] for i in x.chosen], x.label, x.deleted,
            ))
            for k in sorted({len(x.chosen) for x in records})
        ])
    pair = min((ab for ab in product(*keep) if sum(len(x.chosen) for x in ab) <= BUDGET), key=lambda ab: (
        sum(x.upper for x in ab), -sum(len(x.chosen) for x in ab),
        tuple((x.chosen, x.label, x.deleted) for x in ab),
    ))
    filled = [set(x.chosen) for x in pair]
    for priority in (True, False):
        ordered = sorted((z, t, j) for t, line in enumerate(tracks) for j, z in enumerate(line["ids"][1:-1], 1)
                         if j not in filled[t] and (j in pair[t].donor) == priority)
        for _, t, j in ordered[: BUDGET - sum(map(len, filled))]:
            filled[t].add(j)
    return keep, pair, [sorted(line["ids"][j] for j in K) for line, K in zip(tracks, filled, strict=True)]


def replay_comparison(run, d, cert, lines, bank, queue, old_plan, files):
    query = decode(d["query_exact_nm"])
    by_name = {n: [] for n in NAMES}
    for z in queue:
        n = z["certificate"]
        row = layout(n, "one_deletion", z["original_centers"], cert, lines, bank, query)
        by_name[n].append({**row, **{k: z[k] for k in ("parent_index", "removed_track", "removed_original_center")}})
    tag = d["single_deletion_intervals"]
    p = run / tag["file"]
    assert p.name == "single-deletion-intervals.json" and digest(p) == tag["sha256"] and read_json(p) == by_name
    files[p.name] = tag["sha256"]
    maxima, passing = {}, []
    for n, entries in by_name.items():
        lower = lambda r: decode(r["radius_interval_exact_nm"][0])
        upper = lambda r: decode(r["radius_interval_exact_nm"][1])
        best = max(entries, key=lower)
        whole = lower(best), max(map(upper, entries))
        observed = d["comparison"][n]
        assert observed["one_deletion_best"] == best and observed["one_deletion_family_interval_exact_nm"] == encode(whole)
        assert observed["one_deletion_classification"] == classify(whole, query)
        assert observed["one_deletion_case_states"] == dict(Counter(r["classification"] for r in entries))
        options, pair, filled = derive_pair(n, lines[n], bank, old_plan)
        assert observed["mixed_per_count_options"] == [[packaged(line, o) for o in opts]
            for line, opts in zip(lines[n], options, strict=True)]
        assert observed["paired_options"] == [packaged(line, o) for line, o in zip(lines[n], pair, strict=True)]
        mixed = layout(n, "cross_track_pairing", filled, cert, lines, bank, query, pair)
        assert observed["mixed_candidate"] == mixed and observed["mixed_validation"] == ["reused", "reused"]
        assert observed["strict_certified_radius_gain"] == (lower(mixed) > whole[0])
        assert observed["strict_gain_over_entire_deletion_family"] == (lower(mixed) > whole[1])
        assert lower(mixed) >= whole[0]
        assert filled == [track["original_centers"] for track in best["tracks"]]
        maxima[n] = max(lower(best), lower(mixed))
        passing.extend(r for r in entries if r["classification"] == "attained")
        if mixed["classification"] == "attained":
            passing.append(mixed)
    return maxima, passing


def count_bound(run, d, cert, lines, maxima, files):
    data = d["allocation_bounds"]
    p = run / data["file"]
    assert p.name == "allocation-upper-bounds.json" and digest(p) == data["sha256"]
    files[p.name] = data["sha256"]
    query = decode(d["query_exact_nm"])
    cap = decode(d["inherited_51_interval_exact_nm"][1])
    table, maxima_by_total = [], [F(0)] * 51
    for n, tracks in lines.items():
        L0, L1 = [line["floor"] for line in tracks]
        for a, b in product(range(len(L0)), range(len(L1))):
            if a + b > BUDGET:
                continue
            upper = min(cap, radius(cert[n], L0[a] + L1[b]))
            maxima_by_total[a + b] = max(maxima_by_total[a + b], upper)
            if a + b == BUDGET:
                table.append({"certificate": n, "allocation": [a, b], "radius_upper_exact_nm": encode_step(upper),
                              "strictly_excluded": upper < query})
    assert len(table) == d["original_allocation_cases"] == 100
    assert read_json(p) == {"budget_50": table, "max_upper_by_budget_exact_nm": encode(maxima_by_total)}
    previous = next(i for i, r in enumerate(maxima_by_total) if r >= query)
    assert previous == d["target_count_lower_bound"] == 40 and max(maxima_by_total[:40]) < query
    bound = max(maxima.values()), maxima_by_total[-1]
    assert 0 < bound[0] <= bound[1] and bound[0] >= query
    assert d["global_50_interval_exact_nm"] == encode(bound) and d["global_50_interval_nm"] == list(map(float, bound))
    assert d["global_50_classification"] == classify(bound, query) == "attained" and d["target_count_upper_bound"] == BUDGET
    return bound, maxima_by_total[39], sum(r["strictly_excluded"] for r in table)


def verify(run, raw):
    d = checked_result(run, RESULT_SHA)
    here = Path(__file__).resolve().parent
    source = here / "p95_reference_fifty_chord_budget.py"
    s, job = [read_json(run / name) for name in ("status.json", "job.json")]
    assert (s["pid"], s["identity"], s["return_code"]) == (18581, "12251898", 0)
    assert s["program"] == job["program"] == str(source) and job["args"] == [str(run.parent / "round-119")]
    assert digest(source) == d["program_sha256"] and digest(raw) == d["raw_data_sha256"] == RAW_SHA
    assert digest(here / "theory.md") == d["theory_sha256"]
    assert digest(here / "protocol.md") == digest(run / "protocol.md") == d["protocol_sha256"]
    assert digest(run / "checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run / "checkpoint.json") == {k: v for k, v in d.items() if k not in ("wall_seconds", "checkpoint_sha256")}
    assert d["stage"] == "complete" and 0 < d["wall_seconds"] <= d["total_seconds"] == 120
    assert (d["selected_total_chords"], d["source_chords"], d["per_LP_seconds"],
            d["reserved_replay_seconds"], d["reserved_validation_slots_per_method"]) == (50, 51, 4, 20, 4)
    assert d["original_readouts"] == {"native": 65536, "reference": 702, "fixed_apertures": 216, "new_real_measurements": 0}
    assert not any(d[k] for k in ("new_real_acquisitions", "new_simulated_acquisitions", "new_independent_calibrations", "raw_rasters_rescored"))
    control(d["controls"])
    cert, lines, bank, parents, plan = replay_parent(run, d)
    files = {}
    queue, rows, positions = read_proofs(run, d, lines, bank, parents, files)
    values, passing = replay_comparison(run, d, cert, lines, bank, queue, plan, files)
    bounds, below40, excluded = count_bound(run, d, cert, lines, values, files)
    geometry = {tuple(tuple(t["original_centers"]) for t in row["tracks"]) for row in passing}
    assert len(geometry) == 1 and len(passing) == 3
    query = decode(d["query_exact_nm"])
    best = max(passing, key=lambda r: decode(r["radius_interval_exact_nm"][0]))
    p = run / "verified-count-frontier.json"
    atomic_json(p, {"R120_result_sha256": RESULT_SHA, "query_exact_nm": d["query_exact_nm"], "count_interval": [40, 50],
                    "radius_at_50_exact_nm": encode(bounds), "radius_upper_at_39_exact_nm": encode_step(below40),
                    "passing_50_layout": best, "passing_50_sha256_sources": {
                        t: d["prior_files_sha256"].get(t, files.get(t.rsplit("/", 1)[-1]))
                        for track in best["tracks"] for ev in track["exact_configuration_evidence"]
                        for t in [ev.split("#", 1)[0]]
                    }})
    files[p.name] = digest(p)
    assert read_json(run / "run.log") == {"state": "complete", "new_LPs": 135, "global_50": "attained",
                                         "global_50_interval_nm": d["global_50_interval_nm"]}
    assert set(files) == {p.name for p in run.glob("actual-support-*.json")} | {
        "deletion-plan.json", "single-deletion-intervals.json", "allocation-upper-bounds.json", "verified-count-frontier.json",
    }
    acquisition = verify_acquisition_units(run.parent)
    assert acquisition["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18
    assert acquisition["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status": "completed", "result_sha256": RESULT_SHA, "source_archive_sha256": RAW_SHA,
            "verification_implementation_sha256": digest(Path(__file__)), "proof_files_sha256": files, "proof_artifacts": len(files),
            "original_deletion_cases": len(queue), "replayed_new_support_LPs": 135, "replayed_reused_deletion_keys": 3,
            "replayed_signed_rows": rows, "replayed_positions": positions, "original_allocation_cases": 100,
            "strictly_excluded_allocation_cases_at_50": excluded, "distinct_attaining_layouts": len(geometry),
            "target_count_interval": [40, 50], "radius_upper_at_39_nm": float(below40),
            "margin_over_query_at_50_nm": float(bounds[0] - query), "global_50_interval_nm": list(map(float, bounds)),
            **{k: d[k] for k in ("program_sha256", "protocol_sha256", "theory_sha256", "checkpoint_sha256", "wall_seconds")},
            **acquisition}


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "raw", "output"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    report = verify(a.run.resolve(), a.raw)
    atomic_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "proof_files_sha256"}))


if __name__ == "__main__":
    main()
