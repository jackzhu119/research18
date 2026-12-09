"""Test the remaining 40-chord allocation using exact finite witness covers."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_dual_recombination import R118_SHA, read_archive
from p95_reference_exact_pair_omissions import close_covers
from p95_reference_half_chord_budget import LP_SECONDS, dot, support
from p95_reference_omission_vertex_cover import vertices
from p95_reference_pooled_budget import plane
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_dual_recombination import RESULT_SHA as R119_SHA
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_two_exchange_superdesign import profile, support_read


BUDGET, QUOTA = 40, (15, 25)
METHODS = ("endpoint_witnesses", "segment_breakpoints")
MAX_PAIRS = 2
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20
TRACK_SEARCH_SECONDS, COVER_SECONDS = 3, 1.5


def exact(values):
    return list(map(encode_step, values))


def evidence(parent, recent):
    root = parent.parent
    p118, p119 = root / "round-118", root / "round-119"
    r118 = audited_parent(p118, R118_SHA)
    old = audited_parent(p119, R119_SHA)
    cert, tracks, records, cache, files, _, _, _ = read_archive(p118, r118)
    vectors = [{}, {}]
    for t, entries in enumerate(records):
        for label, _, _, proof in entries:
            vectors[t][label] = list(map(decode, proof["adverse_errors_exact"]))
    for path in (p119, parent):
        seal = read_json(path / "verification.json")
        for filename, checksum in sorted(seal["proof_files_sha256"].items()):
            if not filename.startswith("actual-support-"):
                continue
            p = path / filename
            assert digest(p) == checksum
            doc = read_json(p)
            n, t = doc["certificate"], doc["track"]
            model = tracks[n][t]
            assert doc["original_reference_indices"] == model["ids"]
            (K, a, b), v, _, _ = support_read(model, doc["centers"], doc["support"])
            name = f"{path.name}/{filename}"
            label = f"{name}#{t}"
            assert name not in files and label not in vectors[t]
            files[name] = checksum
            vectors[t][label] = v
            cache[n][t].setdefault(K, []).append((label, a, b))
    assert len(files) == 463 and sum(map(len, vectors)) == 467
    assert all(recent[key] == old[key] for key in ("query_exact_nm", "original_readouts", "target_P95_exact_nm",
                                                   "original_reference_indices"))
    for t in (0, 1):
        assert all(tracks[NAMES[0]][t][k] == tracks[NAMES[1]][t][k] for k in ("ids", "t"))
    return cert, tracks, files, vectors, cache


def masked_points(line, end):
    w = line["w"]
    start = line["base"]
    if -dot(w, end) < 0:
        end = [-v for v in end]
    ids = {i: j for j, i in enumerate(line["ids"][1:-1])}
    splits = plane(line["t"], line["ids"], w, start, end)
    mask, loss = profile(line, end)
    assert splits[-1] == (F(1), tuple(sorted(line["ids"][j] for j in mask)), loss)
    return [(a, sum(1 << ids[j] for j in bad), s) for a, bad, s in splits]


def insert(catalog, label, points):
    updates = 0
    for a, mask, score in points:
        before = catalog.get(mask)
        if before is None or score > before[0]:
            catalog[mask] = score, label, a
            updates += 1
    return updates


def antichain(values):
    kept = []
    for mask in sorted(set(values), key=lambda x: (x.bit_count(), x)):
        if not any(mask & p == p for p in kept):
            kept.append(mask)
    return kept


def cut_trial(catalog, bound, size, quota, deadline):
    masks = antichain(mask for mask, (s, _, _) in catalog.items() if s > bound)
    if masks == [0]:
        return {"status": "infeasible", "cuts": masks, "omitted_mask": None, "constant_witness": True}
    full = (1 << size) - 1
    if not masks:
        return {"status": "feasible", "cuts": [],
                "omitted_mask": (1 << (size - quota)) - 1, "constant_witness": False}
    remaining = min(COVER_SECONDS, deadline - time.monotonic())
    if remaining <= 0:
        return {"status": "time_limit", "cuts": masks, "omitted_mask": None}
    started = time.monotonic()
    old, _ = signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        proof = close_covers(full, [full ^ (1 << j) for j in range(size)], size - quota, masks)
    except TimeoutError:
        return {"status": "time_limit", "cuts": masks, "omitted_mask": None,
                "elapsed_seconds": time.monotonic() - started}
    finally:
        if old:
            signal.setitimer(signal.ITIMER_REAL, max(.001, old - (time.monotonic() - started)))
        else:
            signal.setitimer(signal.ITIMER_REAL, 0)
    chosen = proof["master"]["omitted_mask"]
    return {"status": "feasible" if chosen is not None else "infeasible", "cuts": masks, "omitted_mask": chosen,
            "proof": proof, "elapsed_seconds": time.monotonic() - started}


def finite_minimum(line, quota, catalog, deadline):
    floor = line["floor"][quota]
    size = len(line["ids"]) - 2
    levels = sorted({floor, *(s for s, _, _ in catalog.values() if s > floor)})
    lo, hi = -1, len(levels) - 1
    top = cut_trial(catalog, levels[hi], size, quota, deadline)
    assert top["status"] == "feasible"
    tests = [{"level_index": hi, "cutoff_exact": encode_step(levels[hi]), **top}]
    chosen = top["omitted_mask"]
    while lo + 1 < hi:
        j = (lo + hi) // 2
        test = cut_trial(catalog, levels[j], size, quota, deadline)
        tests.append({"level_index": j, "cutoff_exact": encode_step(levels[j]), **test})
        if test["status"] == "time_limit":
            break
        if test["status"] == "infeasible":
            lo = j
        else:
            hi = j
            chosen = test["omitted_mask"]
    assert chosen.bit_count() == size - quota
    maximum = max([floor, *[s for m, (s, _, _) in catalog.items() if m & chosen == m]])
    assert maximum <= levels[hi] and levels[lo + 1] <= maximum
    train = [{"omission_mask": m, "loss_exact": encode_step(s), "source": label, "segment_parameter_exact": encode_step(a)}
             for m, (s, label, a) in sorted(catalog.items())]
    return {"quota": quota, "original_centers": line["ids"][1:-1],
            "lower_upper_exact": exact((levels[lo + 1], maximum)), "omitted_mask": chosen,
            "levels_exact": exact(levels), "catalog": train, "trace": tests,
            "finite_minimum_resolved": lo + 1 == hi,
            "feasible_selected_original_centers": sorted(j for i, j in enumerate(line["ids"][1:-1]) if not chosen & (1 << i))}


def controls():
    t = [F(i, 4) for i in range(5)]
    u = [F(0), F(7, 10), -F(1, 10), F(3, 10), F(0)]
    line = {"ids": list(range(5)), "t": t, "base": [F(0)] * 5, "w": [F(0), -F(1), F(0), F(0), F(0)],
            "floor": [F(0)] * 4}
    states = masked_points(line, u)
    assert states == [(F(1, 3), 0, F(7, 30)), (F(5, 12), 1, F(7, 24)),
                      (F(5, 7), 3, F(1, 2)), (F(1), 7, F(7, 10))]
    expected = (F(0), F(7, 30))
    for use, answer in zip((states[-1:], states), expected, strict=True):
        bank = {}
        insert(bank, "analytic", use)
        proof = finite_minimum(line, 1, bank, time.monotonic() + TRACK_SEARCH_SECONDS)
        assert proof["lower_upper_exact"] == exact((answer, answer))
        losses = [max([F(0), *[s for _, m, s in use if not m & (1 << j)]]) for j in range(3)]
        assert min(losses) == answer
        assert min(a + 2 * b for a, b in product(losses, repeat=2)) == 3 * answer
    assert 3 * expected[1] == F(7, 10)
    return {"segment_points": [[encode_step(a), m, encode_step(s)] for a, m, s in states],
            "one_track_endpoint_and_segment_exact": exact(expected),
            "joint_endpoint_and_segment_exact": exact(3 * a for a in expected),
            "one_track_layouts": len(list(combinations(range(3), 1))), "two_track_layouts": 9,
            "query_equality_retained": True}


def forty_allocations(cert, tracks, verified, query):
    table = []
    for n in NAMES:
        bounds = [z["floor"] for z in tracks[n]]
        for k in range(BUDGET + 1):
            count = k, BUDGET - k
            losses = [f[kt] for f, kt in zip(bounds, count, strict=True)]
            rho = tolerance(cert[n], sum(losses))
            table.append({"certificate": n, "allocation": list(count), "track_floor_exact": exact(losses),
                          "upper_exact_nm": encode_step(rho), "strictly_excluded": rho < query})
    assert len(table) == 82
    open_cases = [(r["certificate"], tuple(r["allocation"])) for r in table if not r["strictly_excluded"]]
    assert open_cases == [(NAMES[0], QUOTA)]
    archived = list(map(decode, verified["max_upper_by_budget_exact_nm"]))
    assert max(decode(r["upper_exact_nm"]) for r in table) == archived[BUDGET]
    assert max(archived[:BUDGET]) < query <= archived[BUDGET]
    return table


def run(parent, output):
    start = time.monotonic()
    now = time.monotonic
    here = Path(__file__).resolve().parent
    recent = audited_parent(parent, R120_SHA)
    assert digest(RAW_ARCHIVE) == recent["raw_data_sha256"] == RAW_SHA
    query = decode(recent["query_exact_nm"])
    receipt = read_json(parent / "archive_receipt.json")
    prior_files = read_json(parent / "verification.json")["proof_files_sha256"]
    frontier = parent / "verified-count-frontier.json"
    allocation = parent / "allocation-upper-bounds.json"
    assert digest(frontier) == prior_files[frontier.name] == receipt["frontier_sha256"]
    assert digest(allocation) == prior_files[allocation.name] == receipt["allocation_sha256"]
    mark = read_json(frontier)
    assert mark["R120_result_sha256"] == R120_SHA and mark["query_exact_nm"] == recent["query_exact_nm"]
    assert mark["count_interval"] == [40, 50] and mark["passing_50_layout"]["classification"] == "attained"
    assert decode(mark["passing_50_layout"]["radius_interval_exact_nm"][0]) >= query
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {k: recent[k] for k in ("original_readouts", "query_exact_nm", "target_P95_exact_nm",
              "original_reference_indices", "registered_R39_acquisitions", "prior_R55_replay_ids")}
    state.update({"R120_result_sha256": R120_SHA, "R120_verification_sha256": receipt["verification_sha256"],
                  "R120_count_frontier_sha256": receipt["frontier_sha256"], "R120_50_allocations_sha256": receipt["allocation_sha256"],
                  "program_sha256": digest(Path(__file__)), "protocol_sha256": digest(here / "protocol.md"),
                  "theory_sha256": digest(here / "theory.md"), "raw_archive_sha256": RAW_SHA,
                  "original_budget": BUDGET, "open_allocation": list(QUOTA), "target_direction": NAMES[0],
                  "per_LP_seconds": LP_SECONDS, "per_track_search_seconds": TRACK_SEARCH_SECONDS,
                  "per_cover_query_seconds": COVER_SECONDS, "max_actual_pairs_per_method": MAX_PAIRS,
                  "total_seconds": TOTAL_SECONDS, "reserved_replay_seconds": RESERVE_SECONDS,
                  "inherited_minimum_count_interval": mark["count_interval"], "new_real_acquisitions": 0,
                  "new_independent_calibrations": 0, "new_simulated_acquisitions": 0, "raw_rasters_rescored": 0})

    def save(stage, **data):
        state.update(data, stage=stage)
        atomic_json(cp, state)

    def proof_file(name, doc):
        p = output / f"{name}.json"
        atomic_json(p, doc)
        return {"file": p.name, "sha256": digest(p)}

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (now() - start)))
    try:
        cert, tracks, files, vectors, cache = evidence(parent, recent)
        all_allocations = forty_allocations(cert, tracks, read_json(allocation), query)
        other_ub = max(decode(r["upper_exact_nm"]) for r in all_allocations if r["strictly_excluded"])
        n = NAMES[0]
        lines = tracks[n]
        loss_cap = (cert[n]["margin"] / query - cert[n]["extra"]) * cert[n]["norm"]
        initial = sum(z["floor"][k] for z, k in zip(lines, QUOTA, strict=True))
        assert initial < loss_cap
        banks = {m: [{}, {}] for m in METHODS}
        split_total = Counter()
        for t, batch in enumerate(vectors):
            for source, v in batch.items():
                choices = masked_points(lines[t], v)
                split_total[t] += len(choices)
                insert(banks[METHODS[0]][t], source, choices[-1:])
                insert(banks[METHODS[1]][t], source, choices)
        save("plan_frozen", original_40_allocations=proof_file("allocation-screen", all_allocations),
             prior_support_sha256=files, controls=controls(), original_vectors_by_track=list(map(len, vectors)),
             original_segment_points_by_track=[split_total[0], split_total[1]],
             original_distinct_masks={m: list(map(len, b)) for m, b in banks.items()},
             loss_cap_exact=encode_step(loss_cap), initial_loss_lower_exact=encode_step(initial))

        new = {}
        methods = {}
        all_trials = []

        def probe(t, selected, mode):
            line = lines[t]
            K = frozenset(line["ids"].index(i) for i in selected)
            if (t, K) in new:
                return new[t, K], "reused_new"
            previous = cache[n][t].get(K, [])
            if previous:
                loc = max(previous, key=lambda r: r[1])
                lo, hi = loc[1], min(b for _, _, b in previous)
                return {"source": loc[0], "loss_interval_exact": exact((lo, hi)),
                        "archived_evidence": [label for label, _, _ in previous]}, "reused_archive"
            tick = now()
            _, _, proof = support(line["t"], line["w"], K, line["base"], line["zero"])
            elapsed = now() - tick
            if proof["solver_status"] != 0:
                raw = proof_file(f"actual-support-{len(all_trials) + 1:03d}", {
                    "status": "uncertified", "method": mode, "track": t, "chosen_original_centers": selected,
                    "original_reference_indices": line["ids"], "support": proof, "elapsed_seconds": elapsed,
                })
                all_trials.append(raw)
                return raw, "uncertified"
            (actual, lo, hi), v, rows, positions = support_read(line, selected, proof)
            assert actual == K
            tag = proof_file(f"actual-support-{len(all_trials) + 1:03d}", {
                "status": "certified", "method": mode, "track": t, "chosen_original_centers": selected,
                "original_reference_indices": line["ids"], "support": proof, "elapsed_seconds": elapsed,
                "replayed_rows": rows, "replayed_positions": positions,
            })
            loc = f"{output.name}/{tag['file']}#{t}"
            vectors[t][loc] = v
            row = {"source": loc, "loss_interval_exact": exact((lo, hi)), **tag}
            all_trials.append(row)
            new[t, K] = row
            return row, "solved"

        shared_seconds = max(0., (TOTAL_SECONDS - RESERVE_SECONDS - (now() - start)) / len(METHODS))
        for mode, bank in banks.items():
            deadline = min(now() + shared_seconds, start + TOTAL_SECONDS - RESERVE_SECONDS)
            lower = initial
            best_upper = None
            steps = []
            verdict = "open"
            for j in range(MAX_PAIRS + 1):
                row = {"iteration": j, "finite_tracks": []}
                results = []
                for t, (line, quota) in enumerate(zip(lines, QUOTA, strict=True)):
                    finite = finite_minimum(line, quota, bank[t], min(deadline, now() + TRACK_SEARCH_SECONDS))
                    results.append(finite)
                    row["finite_tracks"].append(proof_file(f"{mode}-{j}-track-{t}", finite))
                lower = max(lower, sum(decode(q["lower_upper_exact"][0]) for q in results))
                row["certified_loss_lower_exact"] = encode_step(lower)
                steps.append(row)
                if lower > loss_cap:
                    verdict = "excluded"
                    break
                if j == MAX_PAIRS or now() + 2 * LP_SECONDS > deadline:
                    row["support_status"] = "slot_or_time_limit"
                    break
                config = [x["feasible_selected_original_centers"] for x in results]
                assert list(map(len, config)) == list(QUOTA)
                records = [probe(t, C, mode) for t, C in enumerate(config)]
                row.update(selected_original_centers=config, actual_supports=[a for a, _ in records],
                           provenance=[x for _, x in records])
                if any(label == "uncertified" for _, label in records):
                    break
                actual = [list(map(decode, a["loss_interval_exact"])) for a, _ in records]
                high = sum(h for _, h in actual)
                for t, (a, _) in enumerate(records):
                    details = masked_points(lines[t], vectors[t][a["source"]])
                    eligible = details if mode == METHODS[1] else details[-1:]
                    insert(bank[t], a["source"], eligible)
                row["actual_support_interval_exact"] = exact(map(sum, zip(*actual, strict=True)))
                best_upper = high if best_upper is None else min(best_upper, high)
                save("separating", actual_supports=all_trials, completed_methods=methods, current_method=mode, steps=steps)
                if high <= loss_cap:
                    verdict = "attained"
                    break
            assert best_upper is None or lower <= best_upper
            methods[mode] = {"verdict": verdict, "certified_loss_lower_exact": encode_step(lower),
                             "best_actual_loss_upper_exact": None if best_upper is None else encode_step(best_upper),
                             "global_40_radius_upper_exact_nm": encode_step(max(other_ub, tolerance(cert[n], lower))),
                             "matched_method_seconds": shared_seconds, "steps": steps}
            save("matched_methods", completed_methods=methods, actual_supports=all_trials, current_method=None, steps=[])

        verdicts = {r["verdict"] for r in methods.values()}
        assert not {"attained", "excluded"} <= verdicts
        status = "excluded" if "excluded" in verdicts else "attained" if "attained" in verdicts else "open"
        minimum = [41, 50] if status == "excluded" else [40, 40] if status == "attained" else [40, 50]
        save("complete", budget_40_verdict=status, minimum_count_interval=minimum, actual_supports=all_trials,
             best_global_40_upper_exact_nm=encode_step(min(decode(x["global_40_radius_upper_exact_nm"])
                                                           for x in methods.values())),
             prior_excluded_allocations=81, original_allocation_count=82)
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result = {**state, "wall_seconds": now() - start, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", result)
    print(json.dumps({"stage": result["stage"], "budget_40_verdict": result.get("budget_40_verdict"),
                      "minimum_count_interval": result.get("minimum_count_interval"),
                      "new_support_LPs": len(result.get("actual_supports", []))}))


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.parent.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
