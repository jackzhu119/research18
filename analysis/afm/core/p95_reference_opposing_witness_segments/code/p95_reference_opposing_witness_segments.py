"""Compare full-chord anchors with signed convex mixing of archived AFM errors."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import digest
from p95_reference_forty_chord_feasibility import COVER_SECONDS, exact, insert
from p95_reference_half_chord_budget import LP_SECONDS, dot
from p95_reference_high_order_count_frontier import ledger
from p95_reference_joint_loss_budget import (
    ALLOCATIONS, BUDGETS, FIELDS, FOCUS, MAX_COVERS, SEARCH_SECONDS, METHODS as SEARCH_MODES,
    finite_score, load as load_r127_inputs, record, search, verify_layout,
)
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_joint_loss_budget import RESULT_SHA as R127_SHA
from verify_reference_pending_additions import NAMES
from verify_reference_shared_boundary_witnesses import RESULT_SHA as R126_SHA
from verify_reference_two_exchange_superdesign import support_read


METHODS = ("signed_anchors", "error_segments")
MAX_SEGMENTS = 24
GENERATION_SECONDS, TOTAL_SECONDS, RESERVE_SECONDS = 30, 120, 20
FRONTIER_SHA = "2f33b186f01a37ea8bf2f52558e6bb7eee0040a5dcf27a0820842cdc63e63b90"
ZERO, ONE = F(0), F(1)


@dataclass(frozen=True)
class Endpoint:
    label: str
    values: tuple
    residual: tuple
    score: F
    recent: bool = False


def endpoint(line, label, values, recent=False):
    t = line["t"]
    u = tuple(values)
    assert len(u) == len(t) and u[0] == u[-1] == 0
    assert all(abs(y) <= 4 * x * (1 - x) for x,y in zip(t,u,strict=True))
    h = [b - a for a,b in zip(t,t[1:])]
    assert all(abs(u[i+1]-u[i]) <= 4 * v for i,v in enumerate(h))
    r = tuple((u[i] - (b*u[i-1] + a*u[i+1])/(a+b))/(4*a*b)
              for i,(a,b) in enumerate(zip(h,h[1:]),1))
    return Endpoint(label,u,r,-dot(line["w"],u),recent)


def flip(a, label=None):
    return Endpoint(label or f"reverse:{a.label}",tuple(-v for v in a.values),tuple(-v for v in a.residual),-a.score,a.recent)


def span(a,b):
    """Enumerate exact changes of the strict original chord violation set."""
    directions = [y-x for x,y in zip(a.residual,b.residual,strict=True)]
    changes = {ZERO,ONE}
    for v,h in zip(a.residual,directions,strict=True):
        if h:
            for limit in (-ONE,ONE):
                u = (limit-v)/h
                if ZERO < u < ONE:
                    changes.add(u)
    dx = b.score-a.score
    return [(u,sum(1<<j for j,(v,h) in enumerate(zip(a.residual,directions,strict=True)) if abs(v+u*h)>ONE),
             a.score+u*dx) for u in sorted(changes)]


def controls():
    z = {"t":[F(i,4) for i in range(5)],"w":[0,-1,-2,-1,0]}
    a = endpoint(z,"toy_left",[ZERO,F(3,4),ZERO,F(3,4),ZERO])
    b = endpoint(z,"toy_right",[ZERO,ZERO,F(3,4),ZERO,ZERO])
    o = endpoint(z,"toy_anchor",[ZERO]*5)
    a_path,b_path,bridge,repeat = [span(x,y) for x,y in ((o,a),(o,b),(a,b),(a,a))]
    anchored = [max(v for _,M,v in p if not M) for p in (a_path,b_path)]
    zero_cuts = [x for x,M,_ in bridge if not M]
    assert anchored == [F(1,2)]*2 and zero_cuts == [F(4,9),F(2,3)]
    assert all(v==F(3,2) for _,_,v in bridge) and repeat==[(ZERO,7,F(3,2)),(ONE,7,F(3,2))]
    assert any(Q<0 and R>0 for Q,R in zip(a.residual,b.residual,strict=True))
    return {"anchor_support_exact":exact(anchored),"bridge_feasible_interval_exact":exact(zero_cuts),
            "bridge_support_exact":encode_step(F(3,2)),
            "segments":[[[encode_step(u),M,encode_step(v)] for u,M,v in p] for p in (a_path,b_path,bridge,repeat)]}


def load(parent):
    prior = parent.parent/"round-126"
    r = audited_parent(parent,R127_SHA)
    old = audited_parent(prior,R126_SHA)
    data = load_r127_inputs(prior)
    assert all(r[k] == old[k] for k in FIELDS)
    fpath = parent/"verified-joint-loss-frontier.json"
    v127 = read_json(parent/"verification.json")["proof_files_sha256"]
    assert digest(fpath) == v127[fpath.name] == read_json(parent/"archive_receipt.json")["frontier_sha256"] == FRONTIER_SHA
    f = read_json(fpath)
    assert f["R127_result_sha256"] == R127_SHA and f["count_interval"] == [45,50]
    assert f["query_exact_nm"] == r["query_exact_nm"] and decode(f["allowed_loss_exact"]) == data["allowed"]
    data["input_hashes"][f"{parent.name}/{fpath.name}"] = FRONTIER_SHA
    data["floors"] = {n:[list(map(decode,X)) for X in f["combined_lower_profiles_exact"][n]] for n in NAMES}
    rows,stats = ledger(data["cert"], data["floors"], BUDGETS, data["query"])
    p = parent/f["combined_ledger"]["file"]
    assert digest(p) == f["combined_ledger"]["sha256"] == v127[p.name] == read_json(parent/"archive_receipt.json")["combined_ledger_sha256"]
    data["input_hashes"][f"{parent.name}/{p.name}"] = v127[p.name]
    assert len(rows) == 480 and stats[0]["original_cases"] == 92 and rows == read_json(p)
    left = [x for x in rows if x["total"]==45 and not x["strictly_excluded"]]
    assert left == f["remaining_at_45"] and [(x["certificate"],tuple(x["allocation"])) for x in left] == [(FOCUS,A) for A in ALLOCATIONS]
    data["initial"] = rows

    lines = data["tracks"][FOCUS]
    v126 = read_json(prior/"verification.json")["proof_files_sha256"]
    by_track = [{},{}]
    incoming = []
    for path,rec,refs,recent in (
        (parent,v127,f["new_support_proofs"],True),
        (prior,v126,[s["proof"] for s in old["support_slots"] if s["status"]=="new_support"],False),
    ):
        for ref in refs:
            p = path/ref["file"]
            d = read_json(p)
            assert digest(p) == ref["sha256"] == rec[p.name]
            t,n = d["track"],d["certificate"]
            line = data["tracks"][n][t]
            K = d["selected_centers"] if recent else d["retained_original_centers"]
            ids = d["reference_indices"] if recent else d["original_reference_indices"]
            assert ids == line["ids"] == lines[t]["ids"] and line["t"] == lines[t]["t"]
            (key,lo,hi),u,_,_ = support_read(line,K,d["support"])
            label = f"{path.name}/{p.name}"
            data["input_hashes"][label] = ref["sha256"]
            if recent:
                data["cache"][n][t].setdefault(key,[]).append((label,lo,hi))
            x = endpoint(lines[t],label,u,recent)
            sign = 1 if x.score >= 0 else -1
            if sign == -1:
                x = flip(x,label)
            unique = x.values not in by_track[t]
            if unique:
                by_track[t][x.values] = x
            incoming.append({"source":label,"sha256":ref["sha256"],"original_direction":n,"track":t,
                             "recent":recent,"R89_sign":sign,"retained":unique,"R89_score_exact":encode_step(x.score)})
    assert len(incoming) == 15 and sum(v["recent"] for v in incoming) == 4
    data["source_endpoints"] = incoming
    df = {}
    for A in ALLOCATIONS:
        base,new = [a for a in r["finite_searches"] if a["allocation"]==list(A)]
        K = []
        for row in (base,new):
            p = parent/row["proof"]["file"]
            assert digest(p) == row["proof"]["sha256"] == v127[p.name]
            q = read_json(p)
            assert q["allocation"] == list(A) and q["decision"] == "finite_cover"
            K.append(q["candidate_centers"])
            data["input_hashes"][f"{parent.name}/{p.name}"] = v127[p.name]
        assert K[0]==K[1]
        df[A]=K[0]
    data["initial_layouts"] = df
    data["endpoints"] = [list(v.values()) for v in by_track]
    return data


def plans(data):
    all_items, common, pairs = [{},{}],[],[]
    for t in (0,1):
        line, alternate = [data["tracks"][n][t] for n in NAMES]
        base = endpoint(line,"R89_anchor",line["base"])
        other = endpoint(line,"R90_anchor",alternate["base"])
        anchors = [other,flip(base),flip(other)]
        assert all(abs(e)<=1 for a in (base,*anchors) for e in a.residual)
        pool = sorted(data["endpoints"][t],key=lambda u:(not u.recent,-u.score,u.label))
        all_items[t] = {a.label:a for a in (base,*anchors,*pool,*(flip(e) for e in pool))}
        common.extend({"track":t,"endpoints":[base.label,p.label]} for p in pool)
        anchored = [(a,v) for v in pool for a in anchors if a.values != base.values]
        bridges = []
        for a,b in combinations(pool,2):
            if a.recent or b.recent:
                bridges.extend((a,y) for y in (b,flip(b)))
        def rank(pair):
            a,b = pair
            canceled = sum((x>1 and y<-1) or (x<-1 and y>1) for x,y in zip(a.residual,b.residual,strict=True))
            return -canceled,-min(a.score,b.score),-max(a.score,b.score),a.label,b.label
        bridges.sort(key=rank)
        limit = min(len(anchored),len(bridges),MAX_SEGMENTS)
        for i,((a,b),(x,y)) in enumerate(zip(anchored[:limit],bridges[:limit],strict=True),1):
            pairs.append({"track":t,"match":i,METHODS[0]:[a.label,b.label],METHODS[1]:[x.label,y.label],
                          "opposite_strict_rows":-rank((x,y))[0]})
    return all_items,common,pairs


def extend(bank, t, group, label, locator):
    a,b = (locator[t][n] for n in group)
    records = span(a,b)
    n = insert(bank[t],label,records)
    return {"source":label,"track":t,"endpoints":group,"strict_updates":n,
            "samples":[[encode_step(u),M,encode_step(v)] for u,M,v in records]}


def initial_for(data, C, A):
    out = []
    for t,(k,line,K) in enumerate(zip(A,data["tracks"][FOCUS],data["initial_layouts"][A],strict=True)):
        ids = line["ids"][1:-1]
        assert len(K)==k and set(K)<=set(ids)
        omitted = sum(1<<i for i,j in enumerate(ids) if j not in K)
        lo = data["floors"][FOCUS][t][k]
        hi = finite_score(omitted,lo,C[t])
        out.append((lo,hi,omitted))
    return out


def run(parent, output):
    start = time.monotonic()
    here = Path(__file__).resolve().parent
    output.mkdir(parents=True,exist_ok=True)
    data = load(parent)
    src = audited_parent(parent,R127_SHA)
    (output/"protocol.md").write_bytes((here/"protocol.md").read_bytes())
    state = {k:src[k] for k in (*FIELDS,"P95_decision_threshold_exact_nm")}
    state.update(R127_result_sha256=R127_SHA,R127_frontier_sha256=FRONTIER_SHA,raw_archive_sha256=RAW_SHA,
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(here/"protocol.md"),theory_sha256=digest(here/"theory.md"),
                 original_budgets=list(BUDGETS),original_count_interval=[45,50],original_allocations=480,
                 input_sha256=data["input_hashes"],source_endpoints=data["source_endpoints"],controls=controls(),
                 max_segments_per_track=MAX_SEGMENTS,max_covers_per_arm_per_allocation=MAX_COVERS,per_cover_seconds=COVER_SECONDS,
                 per_search_seconds=SEARCH_SECONDS,per_LP_seconds=LP_SECONDS,generation_deadline_seconds=GENERATION_SECONDS,
                 total_seconds=TOTAL_SECONDS,reserved_replay_seconds=RESERVE_SECONDS,
                 new_real_acquisitions=0,new_independent_calibrations=0,new_simulated_acquisitions=0,raw_rasters_rescored=0,
                 searches=[],actual_validations=[])
    cp = output/"checkpoint.json"

    def save(stage):
        state["stage"] = stage
        atomic_json(cp,state)

    locator,common,pairs = plans(data)
    state["original_ledger"] = record(output,"original-allocation-ledger.json",data["initial"])
    state["frozen_segment_plan"] = record(output,"frozen-segment-plan.json",{"common":common,"matched":pairs})
    save("frozen")
    base = [dict(v) for v in data["catalogs"]]
    shared = [extend(base,r["track"],r["endpoints"],f"common:{i}",locator) for i,r in enumerate(common,1)]
    state["common_segment_proofs"] = record(output,"common-segments.json",shared)

    libraries = {m:[dict(v) for v in base] for m in METHODS}
    proof = []
    for i,r in enumerate(pairs,1):
        if time.monotonic() >= start+GENERATION_SECONDS:
            break
        t = r["track"]
        order = METHODS if i%2 else METHODS[::-1]
        proof.append({"slot":i,"track":t,"match":r["match"],
                      "segments":{m:extend(libraries[m],t,r[m],f"{m}:{i}",locator) for m in order}})
    state["matched_segment_proofs"] = record(output,"matched-segments.json",proof)
    state["generation_seconds"] = time.monotonic()-start
    state["processed_segments_by_track"] = dict(Counter(p["track"] for p in proof))
    state["catalog_sizes"] = {m:list(map(len,b)) for m,b in libraries.items()}
    state["strict_updates_by_method"] = {m:sum(p["segments"][m]["strict_updates"] for p in proof) for m in METHODS}
    save("line_segments")

    deadline = start+TOTAL_SECONDS-RESERVE_SECONDS
    reserve_lp = 8*(LP_SECONDS+.2)
    state["matched_search_seconds"] = max(0.,min(SEARCH_SECONDS,(deadline-time.monotonic()-reserve_lp-.5)/4))
    outcomes = {}
    for i,A in enumerate(ALLOCATIONS):
        order = METHODS if i==0 else METHODS[::-1]
        for m in order:
            before = time.monotonic()
            B = libraries[m]
            d = search(SEARCH_MODES[0],A,data["allowed"],data["tracks"][FOCUS],B,initial_for(data,B,A),
                       before+state["matched_search_seconds"])
            d["elapsed_seconds"] = time.monotonic()-before
            d["witness_method"] = m
            outcomes[m,A] = d
            ref = record(output,f"{m}-{A[0]}-finite.json",d)
            state["searches"].append({"method":m,"allocation":list(A),"decision":d["decision"],"covers":len(d["checks"]),
                                      "loss_interval_exact":d["loss_interval_exact"],"proof":ref})
            save("finite")
    for (m,A),d in outcomes.items():
        if d["decision"]=="finite_cover":
            state["actual_validations"].append(verify_layout(data,{**d,"method":m},output,deadline))
            save("layout_validation")
    floor = data["floors"]
    new = {m:{n:[list(x) for x in f] for n,f in floor.items()} for m in METHODS}
    for (m,A),d in outcomes.items():
        for t,(k,x) in enumerate(zip(A,d["brackets"],strict=True)):
            lo = decode(x["interval_exact"][0])
            row = new[m][FOCUS][t]
            row[:k+1] = [max(v,lo) for v in row[:k+1]]
    new["combined"] = {n:[list(map(max,zip(*[new[m][n][t] for m in METHODS],strict=True))) for t in (0,1)] for n in NAMES}
    state["ledgers"] = {}
    for m,f in new.items():
        rows,st = ledger(data["cert"],f,BUDGETS,data["query"])
        assert len(rows)==480
        state["ledgers"][m] = {"proof":record(output,f"{m}-allocation-ledger.json",rows),"stats":st,
                               "track_lower_exact":{n:[exact(v) for v in y] for n,y in f.items()}}
        if m=="combined":
            state["remaining_at_45"] = [r for r in rows if r["total"]==45 and not r["strictly_excluded"]]
    ends = [state["ledgers"][m]["stats"][0] for m in METHODS]
    state["primary_prediction_supported"] = (ends[1]["unexcluded"]<ends[0]["unexcluded"] or
                                              decode(ends[1]["upper_exact_nm"])<decode(ends[0]["upper_exact_nm"]))
    lo = next((r["total"] for r in state["ledgers"]["combined"]["stats"] if r["unexcluded"]),50)
    hi = 45 if any(r["classification"]=="attained" for r in state["actual_validations"]) else 50
    assert lo<=hi
    state["certification_count_interval"] = [lo,hi]
    state["wall_seconds"] = time.monotonic()-start
    save("completed")
    atomic_json(output/"results.json",{**state,"checkpoint_sha256":digest(cp)})


def main():
    sys.set_int_max_str_digits(20000)
    signal.signal(signal.SIGALRM,time_limit)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if a.preflight:
        data=load(a.parent.resolve())
        _,c,v=plans(data)
        toy=controls()
        print(json.dumps({"original_allocations":len(data["initial"]),"verified_input_artifacts":len(data["input_hashes"]),
                          "source_slots":len(data["source_endpoints"]),"common_segments":len(c),
                          "endpoint_counts_by_track":list(map(len,data["endpoints"])),
                          "matched_segments_by_track":dict(Counter(s["track"] for s in v)),
                          "max_opposite_rows":max(r["opposite_strict_rows"] for r in v),
                          "control_anchor_support_exact":toy["anchor_support_exact"],
                          "control_bridge_support_exact":toy["bridge_support_exact"]}))
    elif a.output:
        run(a.parent.resolve(),a.output.resolve())
    else:
        p.error("provide an output directory for a research run")


if __name__=="__main__":
    main()
