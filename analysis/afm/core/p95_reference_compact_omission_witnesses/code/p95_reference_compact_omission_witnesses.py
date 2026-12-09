"""Compare compact two- and three-center omission supports at the fixed 40-chord query."""

import argparse
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_forty_chord_feasibility import (
    BUDGET, QUOTA, TRACK_SEARCH_SECONDS, COVER_SECONDS, evidence, exact, finite_minimum, forty_allocations, insert, masked_points,
)
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_omission_vertex_cover import vertices
from p95_reference_shared_pair_witnesses import R105_SHA
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_cut_compression import RESULT_SHA as R103_SHA
from verify_reference_exact_pair_omissions import RESULT_SHA as R104_SHA
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_forty_chord_feasibility import RESULT_SHA as R121_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_simultaneous_omissions import R106_SHA
from verify_reference_two_exchange_superdesign import support_read


MODES = {"two_omissions": 2, "three_omissions": 3}
AUXILIARY_SLOTS_PER_TRACK = 4
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20


def bits(indices):
    return sum(1 << i for i in indices)


def group_order(chosen, bank, centers):
    members = tuple(vertices(chosen))
    singleton_pairs = [bits(K) for k in (1, 2) for K in combinations(members, k)]
    values = [bank.get(m, (F(0),))[0] for m in singleton_pairs]
    return -max(values), -sum(values), tuple(sorted(centers[i] for i in members))


def next_group(omitted_mask, width, bank, centers, used):
    return min((g for K in combinations(vertices(omitted_mask), width) if (g := bits(K)) not in used),
               key=lambda g: group_order(g, bank, centers), default=None)


def controls():
    t = [F(i, 4) for i in range(5)]
    line = {"ids": list(range(5)), "t": t, "base": [F(0)] * 5, "w": [0, -1, 0, 0, 0], "floor": [F(0)] * 4}
    reference = [F(0), F(7, 10), -F(1, 10), F(3, 10), F(0)]
    c = masked_points(line, reference)
    assert c == [(F(1, 3), 0, F(7, 30)), (F(5, 12), 1, F(7, 24)), (F(5, 7), 3, F(1, 2)), (F(1), 7, F(7, 10))]
    two, three = {}, {}
    insert(two, "two", [(F(1), 3, F(1, 2))])
    insert(three, "three", c)
    v = []
    for catalog, known in ((two, F(0)), (three, F(7, 30))):
        p = finite_minimum(line, 1, catalog, time.monotonic() + TRACK_SEARCH_SECONDS)
        brute = min(max([F(0), *[s for m, (s, _, _) in catalog.items() if not m & (1 << j)]]) for j in range(3))
        assert p["lower_upper_exact"] == exact((known, known)) and brute == known
        equality = next(j for j in p["trace"] if decode(j["cutoff_exact"]) == known)
        assert equality["status"] == "feasible"
        v.append(known)
    assert next_group(7, 2, three, [1, 2, 3], set()) == 3
    assert next_group(7, 2, three, [1, 2, 3], {3}) == 5
    assert next_group(7, 3, three, [1, 2, 3], set()) == 7
    return {"segment_parameters_masks_scores": [[encode_step(a), m, encode_step(s)] for a, m, s in c],
            "minima_exact": exact(v), "toy_layouts_per_catalog": 3, "equality_feasible": True,
            "initial_best_pair": 3, "next_pair_after_skip": 5, "initial_triple": 7}


def read_historical_keys(root, lines, known):
    """Skip exact support geometries already used by the earlier omission experiments."""
    seals = {}
    target = NAMES[0]

    def card(parent, name, checksum):
        p = parent / name
        assert p.name == name and digest(p) == checksum
        seals[f"{parent.name}/{name}"] = checksum
        return read_json(p)

    for j, h in ((102, R102_SHA), (103, R103_SHA), (104, R104_SHA), (106, R106_SHA)):
        p = root / f"round-{j}"
        d = audited_parent(p, h)
        if j == 102:
            for label, q in d["tracks"].items():
                doc = card(p, q["proof"], q["proof_sha256"])
                for trial in doc["iterations"]:
                    known[int(label)].add(tuple(sorted(trial["cover"]["selected_original_centers"])))
        elif j == 103:
            for q in d["methods"].values():
                for trial in q["queries"]:
                    doc = card(p, trial["support"], trial["support_sha256"])
                    known[1].add(tuple(sorted(doc["retained_original_centers"])))
        elif j == 104:
            for trial in d["queries"]:
                doc = card(p, trial["file"], trial["sha256"])
                known[1].add(tuple(sorted(doc["retained_original_centers"])))
        else:
            for trial in d["support_queries"]:
                doc = card(p, trial["file"], trial["sha256"])
                if doc["direction"] == target:
                    known[0].add(tuple(sorted(doc["retained_original_centers"])))
    assert all(set(K) <= set(line["ids"][1:-1]) for line, group in zip(lines, known, strict=True) for K in group)
    return seals


def load(parent, d):
    root = parent.parent
    p120 = root / "round-120"
    old = audited_parent(p120, R120_SHA)
    cert, tracks, _, _, cache = evidence(p120, old)
    n = NAMES[0]
    lines = tracks[n]
    receipt = read_json(parent / "archive_receipt.json")
    verification = read_json(parent / "verification.json")
    f = parent / "verified-forty-chord-frontier.json"
    assert digest(f) == receipt["frontier_sha256"] == verification["proof_files_sha256"][f.name]
    frontier = read_json(f)
    assert frontier["R121_result_sha256"] == R121_SHA and frontier["query_exact_nm"] == d["query_exact_nm"] == old["query_exact_nm"]
    assert frontier["remaining_allocation"] == "open" and frontier["count_interval"] == [40, 50]
    query = decode(d["query_exact_nm"])
    allocation = forty_allocations(cert, tracks, read_json(p120 / "allocation-upper-bounds.json"), query)
    p105, p106 = root / "round-105", root / "round-106"
    r105, r106 = audited_parent(p105, R105_SHA), audited_parent(p106, R106_SHA)
    refs = (r106["graph_proofs"][n]["shared_directions"], r105["certificates"][n]["tracks"]["1"]["proofs"]["segment_breakpoints"])
    banks, seals, imported = [], {}, []
    for t, (line, q, ref, path) in enumerate(zip(lines, QUOTA, refs, (p106, p105), strict=True)):
        old_record = frontier["last_track_evidence"]["segment_breakpoints"][t]
        p = parent / old_record["file"]
        assert digest(p) == old_record["sha256"] == verification["proof_files_sha256"][p.name]
        data = read_json(p)
        assert data["quota"] == q and data["original_centers"] == line["ids"][1:-1]
        table = {r["omission_mask"]: (decode(r["loss_exact"]), r["source"], decode(r["segment_parameter_exact"]))
                 for r in data["catalog"]}
        seals[f"{parent.name}/{p.name}"] = digest(p)
        p = path / ref["file"]
        v = read_json(path / "verification.json")
        assert digest(p) == ref["sha256"] == v["proof_files_sha256"][p.name]
        obj = read_json(p)
        if t == 0:
            assert obj["original_reference_indices"] == line["ids"]
        else:
            assert obj["centers"] == line["ids"][1:-1] and obj["track"] == "1"
        assert obj["certificate"] == n
        place = {i: j for j, i in enumerate(line["ids"][1:-1])}
        label = f"{path.name}/{p.name}"
        seals[label] = ref["sha256"]
        for j, row in enumerate(obj["one_and_two_point_witnesses"]):
            G = row["omission_centers"]
            assert len(set(G)) == len(G) in (1, 2)
            insert(table, f"{label}#record-{j}", [(F(1), bits(place[i] for i in G), decode(row["support_exact"]))])
        imported.append(len(obj["one_and_two_point_witnesses"]))
        banks.append(table)
    for q in d["actual_supports"]:
        p = parent / q["file"]
        assert digest(p) == q["sha256"] == verification["proof_files_sha256"][p.name]
        a = read_json(p)
        t, K = a["track"], a["chosen_original_centers"]
        (S, lo, hi), _, _, _ = support_read(lines[t], K, a["support"])
        cache[n][t].setdefault(S, []).append((q["source"], lo, hi))
        seals[f"{parent.name}/{p.name}"] = q["sha256"]
    indexed = [{tuple(sorted(line["ids"][j] for j in K)) for by_direction in cache.values() for K in by_direction[t]}
               for t, line in enumerate(lines)]
    seals.update(read_historical_keys(root, lines, indexed))
    skipped = [set(), set()]
    for t, line in enumerate(lines):
        center = line["ids"][1:-1]
        for K in indexed[t]:
            if len(center) - len(K) in set(MODES.values()):
                kept = set(K)
                skipped[t].add(bits(i for i, j in enumerate(center) if j not in kept))
    return cert[n], lines, banks, cache[n], skipped, seals, imported, allocation


def run(parent, output):
    now = time.monotonic
    started = now()
    here = Path(__file__).resolve().parent
    old = audited_parent(parent, R121_SHA)
    assert digest(RAW_ARCHIVE) == old["raw_archive_sha256"] == RAW_SHA
    assert old["budget_40_verdict"] == "open"
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {k: old[k] for k in ("original_readouts", "query_exact_nm", "target_P95_exact_nm", "original_reference_indices",
             "registered_R39_acquisitions", "prior_R55_replay_ids", "loss_cap_exact", "raw_archive_sha256",
             "new_real_acquisitions", "new_independent_calibrations", "new_simulated_acquisitions", "raw_rasters_rescored")}
    state.update(R121_result_sha256=R121_SHA, R121_verification_sha256=digest(parent / "verification.json"),
                 R121_count_frontier_sha256=digest(parent / "verified-forty-chord-frontier.json"),
                 target_direction=NAMES[0], original_budget=BUDGET, allocation=list(QUOTA),
                 program_sha256=digest(Path(__file__)), protocol_sha256=digest(here / "protocol.md"),
                 theory_sha256=digest(here / "theory.md"), auxiliary_slots_per_track_per_method=AUXILIARY_SLOTS_PER_TRACK,
                 per_LP_seconds=LP_SECONDS, per_track_search_seconds=TRACK_SEARCH_SECONDS,
                 per_cover_query_seconds=COVER_SECONDS, total_seconds=TOTAL_SECONDS, reserved_replay_seconds=RESERVE_SECONDS)

    def save(stage, **data):
        state.update(data, stage=stage)
        atomic_json(cp, state)

    def write_proof(name, data):
        p = output / f"{name}.json"
        atomic_json(p, data)
        return {"file": p.name, "sha256": digest(p)}

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (now() - started)))
    try:
        cert, lines, initial, cache, skipped, seals, imported, allocations = load(parent, old)
        cap = decode(old["loss_cap_exact"])
        query = decode(old["query_exact_nm"])
        assert tolerance(cert, cap) == query
        other_upper = max(decode(r["upper_exact_nm"]) for r in allocations if r["strictly_excluded"])
        save("plan_frozen", prior_proofs_sha256=seals, matched_starting_catalog_sizes=list(map(len, initial)),
             prior_short_witness_records=imported,
             original_allocation_proof=write_proof("allocation-screen", allocations),
             previously_solved_omission_masks=[sorted(K) for K in skipped], controls=controls())
        trial_files = []
        methods = {}
        slots = {}

        def solve(t, K, mode, kind, omitted=None):
            line = lines[t]
            Q = frozenset(line["ids"].index(i) for i in K)
            if (t, Q) in slots:
                return slots[t, Q], "reused_new"
            if Q in cache[t]:
                a = max(v for _, v, _ in cache[t][Q])
                b = min(v for _, _, v in cache[t][Q])
                assert a <= b
                return {"support_interval_exact": exact((a, b)), "references": [s for s, _, _ in cache[t][Q]]}, "reused_archive"
            before = now()
            _, _, proof = support(line["t"], line["w"], Q, line["base"], line["zero"])
            elapsed = now() - before
            doc = {"method": mode, "kind": kind, "track": t, "original_reference_indices": line["ids"],
                   "retained_original_centers": K, "proof": proof, "elapsed_seconds": elapsed,
                   "queried_omission_mask": omitted, "solver_status": proof["solver_status"]}
            if proof["solver_status"] == 0:
                (K1, lo, hi), u, a, b = support_read(line, K, proof)
                assert Q == K1
                points = masked_points(line, u)
                if omitted is not None:
                    assert all(m & omitted == m for _, m, _ in points)
                doc.update(support_interval_exact=exact((lo, hi)), signed_rows_replayed=a, original_positions_replayed=b,
                           samples=[[encode_step(q), m, encode_step(s)] for q, m, s in points])
            ref = write_proof(f"support-{len(trial_files) + 1:03d}", doc)
            row = {**ref, **{k: v for k, v in doc.items() if k != "proof"}}
            trial_files.append(row)
            slots[t, Q] = row
            return row, "solved" if proof["solver_status"] == 0 else "uncertified"

        matched = max(0., (TOTAL_SECONDS - RESERVE_SECONDS - (now() - started)) / len(MODES))
        for mode, width in MODES.items():
            deadline = min(now() + matched, started + TOTAL_SECONDS - RESERVE_SECONDS)
            bank = [dict(b) for b in initial]
            rejected = [set(x) for x in skipped]
            physical_validators = None
            lower = [line["floor"][q] for line, q in zip(lines, QUOTA, strict=True)]
            sequence = []
            verdict = "open"
            for j in range(AUXILIARY_SLOTS_PER_TRACK + 1):
                forms = [finite_minimum(line, q, bank[t], min(deadline, now() + TRACK_SEARCH_SECONDS))
                         for t, (line, q) in enumerate(zip(lines, QUOTA, strict=True))]
                for t, form in enumerate(forms):
                    lower[t] = max(lower[t], decode(form["lower_upper_exact"][0]))
                phase = {"step": j, "track_proofs": [write_proof(f"{mode}-{j}-track-{t}", p) for t, p in enumerate(forms)],
                         "track_loss_lower_exact": exact(lower), "auxiliary": []}
                sequence.append(phase)
                if sum(lower) > cap:
                    verdict = "excluded"
                    break
                if j == AUXILIARY_SLOTS_PER_TRACK or now() + 4 * LP_SECONDS > deadline:
                    phase["stopped_auxiliary"] = "slots_or_time"
                    break
                for t, form in enumerate(forms):
                    center = form["original_centers"]
                    chosen = next_group(form["omitted_mask"], width, bank[t], center, rejected[t])
                    if chosen is None:
                        phase["auxiliary"].append({"track": t, "status": "no_new_group"})
                        continue
                    rejected[t].add(chosen)
                    score = group_order(chosen, bank[t], center)
                    K = sorted(i for k, i in enumerate(center) if not chosen & (1 << k))
                    fit, match = solve(t, K, mode, "auxiliary", omitted=chosen)
                    phase["auxiliary"].append({"track": t, "status": match, "queried_omission_mask": chosen,
                                               "omitted_original_centers": list(score[2]),
                                               "priority_scores_exact": exact(-v for v in score[:2]), "support": fit})
                    if "samples" in fit:
                        assert match == "solved"
                        points = [(decode(a), m, decode(v)) for a, m, v in fit["samples"]]
                        insert(bank[t], f"{output.name}/{fit['file']}#{t}", points)
                save("auxiliary", partial_method=mode, steps=sequence, prior_methods=methods, support_trials=trial_files)
            if verdict == "open" and now() + 2 * LP_SECONDS <= deadline:
                layout = [p["feasible_selected_original_centers"] for p in forms]
                assert list(map(len, layout)) == list(QUOTA)
                tested = [solve(t, K, mode, "actual") for t, K in enumerate(layout)]
                physical_validators = {"retained_original_centers": layout,
                                       "support": [a for a, _ in tested], "provenance": [s for _, s in tested]}
                if all("support_interval_exact" in r for r, _ in tested):
                    lo, hi = map(sum, zip(*(list(map(decode, r["support_interval_exact"])) for r, _ in tested), strict=True))
                    assert sum(lower) <= hi
                    physical_validators.update(total_support_interval_exact=exact((lo, hi)),
                                               radius_interval_exact_nm=exact((tolerance(cert, hi), tolerance(cert, lo))))
                    if hi <= cap:
                        verdict = "attained"
            methods[mode] = {"steps": sequence, "loss_lower_exact": encode_step(sum(lower)),
                             "global_40_radius_upper_exact_nm": encode_step(max(other_upper, tolerance(cert, sum(lower)))),
                             "actual_candidate": physical_validators, "verdict": verdict, "matched_seconds": matched}
            save("method_complete", prior_methods=methods, support_trials=trial_files, partial_method=None, steps=[])
        outcomes = {m["verdict"] for m in methods.values()}
        assert not {"attained", "excluded"} <= outcomes
        status = "excluded" if "excluded" in outcomes else "attained" if "attained" in outcomes else "open"
        count = [41, 50] if status == "excluded" else [40, 40] if status == "attained" else [40, 50]
        stronger = decode(methods["three_omissions"]["loss_lower_exact"]) > decode(methods["two_omissions"]["loss_lower_exact"])
        save("complete", budget_40_verdict=status, minimum_count_interval=count, support_trials=trial_files,
             three_point_strict_gain=stronger, original_allocations_replayed=82)
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    d = {**state, "wall_seconds": now() - started, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", d)
    print(json.dumps({"stage": d["stage"], "budget_40_verdict": d.get("budget_40_verdict"),
                      "minimum_count_interval": d.get("minimum_count_interval"),
                      "new_support_LPs": len(d.get("support_trials", [])), "three_point_strict_gain": d.get("three_point_strict_gain")}))


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.parent.resolve(), a.output.resolve())


if __name__ == "__main__":
    main()
