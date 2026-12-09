"""Test 50 original AFM calibration centers under the frozen R119 query."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_dual_recombination import (
    Option, R118_SHA, best_pair, choose_frontier, complete_layout, packaged, read_archive,
)
from p95_reference_half_chord_budget import LP_SECONDS, support
from p95_reference_three_exchange_witness_cuts import RAW_ARCHIVE, tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_dual_recombination import RESULT_SHA as R119_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_two_exchange_superdesign import support_read


BUDGET = 50
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20
VALIDATION_SLOTS = 2 * len(NAMES)
METHODS = ("one_deletion", "cross_track_pairing")


def exact(values):
    return list(map(encode_step, values))


def classify(interval, query):
    lower, upper = interval
    if lower >= query:
        return "attained"
    if upper < query:
        return "excluded"
    return "open"


def controls():
    t = list(map(Fraction, (0, "3/8", "5/8", 1)))
    w = list(map(Fraction, (0, 1, -1, 0)))
    base = list(map(Fraction, (0, "-15/64", "15/64", 0)))
    truth = list(map(Fraction, (1, "3/4", "15/32")))
    choices = ((), (1,), (1, 2))
    for K, target in zip(choices, truth, strict=True):
        lo, hi, _ = support(t, w, K, base, truth[0])
        assert lo <= target <= hi and hi - lo <= Fraction(1, 10**9)
    one_deleted = min(sum((truth[a], 2 * truth[b])) for a, b in ((1, 1), (2, 0)))
    mixed = min((truth[a] + 2 * truth[b], a, b) for a, b in ((0, 2), (1, 1), (2, 0)))
    assert one_deleted == Fraction(9, 4) and mixed == (Fraction(31, 16), 0, 2)
    assert classify((mixed[0], mixed[0]), mixed[0]) == "attained"
    assert classify((mixed[0], mixed[0]), Fraction(2)) == "excluded"
    assert classify((mixed[0], Fraction(2)), Fraction(2)) == "open"
    return {"track_loss_exact": exact(truth), "single_deletion_exact": encode_step(one_deleted),
            "mixed_loss_exact": encode_step(mixed[0]), "mixed_allocation": list(mixed[1:]),
            "equal_radius_is_attained": True}


def original_centers(line, selected):
    return sorted(line["ids"][j] for j in selected)


def local_centers(line, centers):
    assert len(centers) == len(set(centers)) and set(centers) <= set(line["ids"][1:-1])
    return frozenset(line["ids"].index(j) for j in centers)


def load_replayed_inputs(parent, r119):
    r118_path = parent.parent / "round-118"
    r118 = audited_parent(r118_path, R118_SHA)
    cert, lines, _, cache, files, _, counts, _ = read_archive(r118_path, r118)
    assert files == r119["source_file_hashes"] and sum(counts.values()) == 327
    review = read_json(parent / "verification.json")
    receipt = read_json(parent / "archive_receipt.json")
    for name, field in (("verified-actual-layouts.json", "actual_layouts_sha256"),
                        ("pairing-plan.json", "pairing_plan_sha256")):
        assert digest(parent / name) == review["proof_files_sha256"][name] == receipt[field]

    new_parent_files = {}
    for fname, h in sorted(review["proof_files_sha256"].items()):
        if not fname.startswith("actual-support-"):
            continue
        p = parent / fname
        assert digest(p) == h
        d = read_json(p)
        n, t = d["certificate"], d["track"]
        line = lines[n][t]
        assert line["ids"] == d["original_reference_indices"]
        (K, lower, upper), _, _, _ = support_read(line, d["centers"], d["support"])
        key = f"{parent.name}/{fname}#{t}"
        cache[n][t].setdefault(K, []).append((key, lower, upper))
        new_parent_files[f"{parent.name}/{fname}"] = h

    register = read_json(parent / "verified-actual-layouts.json")
    assert (register["R119_result_sha256"], register["query_exact_nm"]) == (R119_SHA, r119["query_exact_nm"])
    assert register["selected_total_chords"] == 51 and len(new_parent_files) == 5
    parents = {n: [] for n in NAMES}
    for c in register["attaining_layouts"]:
        n = c["certificate"]
        tracks = tuple(local_centers(line, K) for line, K in
                       zip(lines[n], c["chosen_original_centers"], strict=True))
        assert list(map(len, tracks)) == c["allocation"] == [19, 32]
        assert all(K in cache[n][t] for t, K in enumerate(tracks))
        assert decode(c["actual_radius_exact_nm"][0]) >= decode(r119["query_exact_nm"])
        parents[n].append(tracks)
    assert all(len(layouts) == len(set(layouts)) == 2 for layouts in parents.values())
    assert set(parents[NAMES[0]]) == set(parents[NAMES[1]])

    transported = {n: [[], []] for n in NAMES}
    for design in read_json(parent / "pairing-plan.json"):
        n = design["certificate"]
        for t, options in enumerate(design["option_by_selected_count"]):
            line = lines[n][t]
            for o in options:
                K = tuple(sorted(local_centers(line, o["required_original_centers"])))
                original = tuple(sorted(local_centers(line, o["source_original_centers"])))
                assert set(K) <= set(original)
                source = f"{parent.name}/{design['method']}/{o['source']}"
                transported[n][t].append(Option(source, o["positive_deletions"], K, original,
                    decode(o["ray_scale_exact"]), decode(o["support_upper_exact"])))
    return cert, lines, cache, parents, transported, {**files, **new_parent_files}, receipt


def freeze_single_deletions(parents, lines):
    plan = []
    for n, starts in parents.items():
        for index, source in enumerate(starts):
            for t, chosen in enumerate(source):
                for j in sorted(chosen, key=lambda i: lines[n][t]["ids"][i]):
                    K = list(source)
                    K[t] = chosen - {j}
                    center = lines[n][t]["ids"][j]
                    plan.append((n, index, t, center, tuple(K)))
    assert len(plan) == len(NAMES) * 2 * 51
    return plan


def layout_record(n, method, K, cert, lines, bank, query, donor=None):
    records = []
    for t, chosen in enumerate(K):
        model = lines[n][t]
        archived = bank[n][t].get(chosen, [])
        lower = max([model["floor"][len(chosen)], *[a for _, a, _ in archived]])
        upper = min([model["zero"], *[b for _, _, b in archived]])
        if donor is not None:
            assert set(donor[t].selected) <= chosen
            upper = min(upper, donor[t].upper)
        assert 0 < lower <= upper
        records.append({"track": t, "original_centers": original_centers(model, chosen),
                        "support_interval_exact": exact((lower, upper)),
                        "exact_configuration_evidence": [source for source, _, _ in archived]})
    assert sum(map(len, K)) == BUDGET
    lo, hi = map(sum, zip(*(list(map(decode, r["support_interval_exact"])) for r in records), strict=True))
    interval = (tolerance(cert[n], hi), tolerance(cert[n], lo))
    return {"certificate": n, "method": method, "allocation": list(map(len, K)), "tracks": records,
            "support_interval_exact": exact((lo, hi)), "radius_interval_exact_nm": exact(interval),
            "radius_interval_nm": list(map(float, interval)), "classification": classify(interval, query)}


def global_budget_bounds(cert, lines, query, old_upper):
    table = []
    maximum_by_budget = []
    for total in range(BUDGET + 1):
        upper = Fraction(0)
        for n in NAMES:
            a, b = [x["floor"] for x in lines[n]]
            for k0 in range(max(0, total - len(b) + 1), min(total + 1, len(a))):
                k1 = total - k0
                bound = min(old_upper, tolerance(cert[n], a[k0] + b[k1]))
                upper = max(upper, bound)
                if total == BUDGET:
                    table.append({"certificate": n, "allocation": [k0, k1], "radius_upper_exact_nm": encode_step(bound),
                                  "strictly_excluded": bound < query})
        maximum_by_budget.append(upper)
    assert all(a <= b for a, b in zip(maximum_by_budget, maximum_by_budget[1:]))
    assert len(table) == 100
    minimum = next((i for i, upper in enumerate(maximum_by_budget) if upper >= query), BUDGET + 1)
    return table, maximum_by_budget, minimum


def run(parent, output):
    started = time.monotonic()
    here = Path(__file__).resolve().parent
    r119 = audited_parent(parent, R119_SHA)
    assert digest(RAW_ARCHIVE) == r119["raw_data_sha256"] == RAW_SHA
    query = decode(r119["query_exact_nm"])
    prior = tuple(map(decode, r119["pooled_interval_exact_nm"]))
    assert prior[1] >= prior[0] >= query
    (output / "protocol.md").write_bytes((here / "protocol.md").read_bytes())
    cp = output / "checkpoint.json"
    state = {"R119_result_sha256": R119_SHA, "raw_data_sha256": RAW_SHA,
             "R119_verification_sha256": digest(parent / "verification.json"),
             "program_sha256": digest(Path(__file__)), "protocol_sha256": digest(here / "protocol.md"),
             "theory_sha256": digest(here / "theory.md"), "query_exact_nm": r119["query_exact_nm"],
             "target_P95_exact_nm": r119["target_P95_exact_nm"],
             "original_readouts": r119["original_readouts"], "original_reference_indices": r119["original_reference_indices"],
             "selected_total_chords": BUDGET, "source_chords": 51, "inherited_51_interval_exact_nm": exact(prior),
             "per_LP_seconds": LP_SECONDS, "total_seconds": TOTAL_SECONDS, "reserved_replay_seconds": RESERVE_SECONDS,
             "reserved_validation_slots_per_method": VALIDATION_SLOTS,
             "registered_R39_acquisitions": r119["registered_R39_acquisitions"],
             "prior_R55_replay_ids": r119["prior_R55_replay_ids"],
             "new_real_acquisitions": 0, "new_simulated_acquisitions": 0, "new_independent_calibrations": 0,
             "raw_rasters_rescored": 0}

    def save(stage, **extra):
        state.update(extra, stage=stage)
        atomic_json(cp, state)

    save("inputs")
    signal.signal(signal.SIGALRM, time_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, TOTAL_SECONDS - (time.monotonic() - started)))
    try:
        cert, lines, bank, parents, transported, files, receipt = load_replayed_inputs(parent, r119)
        plan = freeze_single_deletions(parents, lines)
        requests = list(dict.fromkeys((n, t, K[t]) for n, _, t, _, K in plan))
        filename = output / "deletion-plan.json"
        atomic_json(filename, [
            {"certificate": n, "parent_index": i, "removed_track": t, "removed_original_center": j,
             "original_centers": [original_centers(line, C) for line, C in zip(lines[n], K, strict=True)]}
            for n, i, t, j, K in plan
        ])
        save("plan_frozen", controls=controls(), prior_files_sha256=files,
             R119_actual_layouts_sha256=receipt["actual_layouts_sha256"],
             R119_pairing_plan_sha256=receipt["pairing_plan_sha256"],
             deletion_plan={"file": filename.name, "sha256": digest(filename)},
             original_deletion_cases=len(plan), distinct_deletion_support_keys=len(requests))

        new_supports = []
        status = Counter()

        def probe(n, t, K, phase, slots_left):
            if K in bank[n][t]:
                return "reused"
            if time.monotonic() - started + (slots_left + 1) * LP_SECONDS + RESERVE_SECONDS > TOTAL_SECONDS:
                return "box_and_certified_floor"
            model = lines[n][t]
            centers = original_centers(model, K)
            before = time.monotonic()
            _, _, proof = support(model["t"], model["w"], K, model["base"], model["zero"])
            (_K, lo, hi), _, rows, positions = support_read(model, centers, proof)
            assert _K == K
            f = output / f"actual-support-{len(new_supports) + 1:03d}.json"
            meta = {"certificate": n, "track": t, "centers": centers, "phase": phase,
                    "rows": rows, "positions": positions, "solver_status": proof["solver_status"],
                    "elapsed_seconds": time.monotonic() - before}
            atomic_json(f, {**meta, "original_reference_indices": model["ids"], "support": proof})
            new_supports.append({**meta, "file": f.name, "sha256": digest(f)})
            bank[n][t].setdefault(K, []).append((f"{output.name}/{f.name}#{t}", lo, hi))
            return "solved"

        for index, (n, t, K) in enumerate(requests):
            status[probe(n, t, K, "shared_single_deletion", VALIDATION_SLOTS)] += 1
            if index % 16 == 15:
                save("shared_probes", completed_keys=index + 1, shared_probe_counts=dict(status), actual_supports=new_supports)
        save("shared_probes", completed_keys=len(requests), shared_probe_counts=dict(status), actual_supports=new_supports)

        local = {n: [] for n in NAMES}
        for n, i, t, j, K in plan:
            r = layout_record(n, METHODS[0], K, cert, lines, bank, query)
            local[n].append({**r, "parent_index": i, "removed_track": t, "removed_original_center": j})
        filename = output / "single-deletion-intervals.json"
        atomic_json(filename, local)
        local_file = {"file": filename.name, "sha256": digest(filename)}
        comparison = {}
        for n in NAMES:
            base = max(local[n], key=lambda r: decode(r["radius_interval_exact_nm"][0]))
            neighborhood = (decode(base["radius_interval_exact_nm"][0]),
                            max(decode(r["radius_interval_exact_nm"][1]) for r in local[n]))
            options = []
            for t, model in enumerate(lines[n]):
                pool = [Option("verified_empty_track", 0, (), (), Fraction(0), model["zero"]),
                        *transported[n][t]]
                for K, entries in bank[n][t].items():
                    ordered = tuple(sorted(K))
                    pool.extend(Option(src, 0, ordered, ordered, Fraction(1), hi) for src, _, hi in entries)
                options.append(choose_frontier(pool, model))
            pair = best_pair(options, BUDGET)
            mixed = complete_layout(pair, lines[n], BUDGET)
            used = len(comparison) * 2
            validation = [probe(n, t, K, "mixed_validation", VALIDATION_SLOTS - used - t - 1)
                          for t, K in enumerate(mixed)]
            other = layout_record(n, METHODS[1], mixed, cert, lines, bank, query, donor=pair)
            mixed_lo = decode(other["radius_interval_exact_nm"][0])
            assert mixed_lo >= neighborhood[0]
            comparison[n] = {"one_deletion_best": base, "one_deletion_family_interval_exact_nm": exact(neighborhood),
                             "one_deletion_classification": classify(neighborhood, query),
                             "one_deletion_case_states": dict(Counter(r["classification"] for r in local[n])),
                             "mixed_per_count_options": [[packaged(o, line) for o in tab.values()]
                                                          for line, tab in zip(lines[n], options, strict=True)],
                             "paired_options": [packaged(o, line) for o, line in zip(pair, lines[n], strict=True)],
                             "mixed_validation": validation, "mixed_candidate": other,
                             "strict_certified_radius_gain": mixed_lo > neighborhood[0],
                             "strict_gain_over_entire_deletion_family": mixed_lo > neighborhood[1]}
            save("comparison", comparison=comparison, single_deletion_intervals=local_file, actual_supports=new_supports)

        table, uppers, minimum = global_budget_bounds(cert, lines, query, prior[1])
        f = output / "allocation-upper-bounds.json"
        atomic_json(f, {"budget_50": table, "max_upper_by_budget_exact_nm": exact(uppers)})
        lower = max(decode(r["mixed_candidate"]["radius_interval_exact_nm"][0]) for r in comparison.values())
        upper = uppers[-1]
        assert 0 < lower <= upper
        save("complete", global_50_interval_exact_nm=exact((lower, upper)),
             global_50_interval_nm=[float(lower), float(upper)], global_50_classification=classify((lower, upper), query),
             target_count_lower_bound=minimum, target_count_upper_bound=BUDGET if lower >= query else BUDGET + 1,
             count_scope="two frozen directions, original 102 candidate chord calibrations",
             original_allocation_cases=len(table), allocation_bounds={"file": f.name, "sha256": digest(f)},
             unique_new_support_LPs=len(new_supports), actual_supports=new_supports)
    except TimeoutError:
        save("time_limit", stopped_from_stage=state["stage"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result = {**state, "wall_seconds": time.monotonic() - started, "checkpoint_sha256": digest(cp)}
    atomic_json(output / "results.json", result)
    print(json.dumps({"state": result["stage"], "new_LPs": result.get("unique_new_support_LPs"),
                      "global_50": result.get("global_50_classification"),
                      "global_50_interval_nm": result.get("global_50_interval_nm")}))


def main():
    sys.set_int_max_str_digits(20000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.parent.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
