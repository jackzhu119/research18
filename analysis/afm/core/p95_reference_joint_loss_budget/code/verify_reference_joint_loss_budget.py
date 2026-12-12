"""Independently replay the R127 joint allocation, coverage and support proofs."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import RESULT_SHA as R120_SHA, radius
from verify_reference_forty_chord_feasibility import exact, index_set, registered
from verify_reference_high_order_count_frontier import allocation_rows
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_shared_boundary_witnesses import RESULT_SHA as R126_SHA, verify_gate
from verify_reference_targeted_excess_witnesses import RESULT_SHA as R125_SHA
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "37b652872d0cf7294875fa5b612c05a054fddd0199eecb839dc4a2ba2f849391"
PROGRAM_SHA = "43c21dbd8a87fbf674f1c7412c0791323a57eb6bd9d45b73702fc385e3a5180c"
R126_FRONTIER = "e1245ed5f053a961dc122270eb044b27cec7aab442e32f44a5db887608db755c"
MODES = ("independent_bisection", "complementary_gates")
FOCUS = NAMES[0]
ALLOCATIONS = ((18,27),(19,26))
BUDGETS = range(45,50)


def finite_value(B, floor, omitted):
    return max([floor,*[s for m,(s,_,_) in B.items() if omitted | m == omitted]])


def selection(ids, omitted, quota):
    missing = index_set(omitted,len(ids))
    K = sorted(i for j,i in enumerate(ids) if j not in missing)
    assert len(K) == quota
    return K


def encoded(rows):
    return [{"interval_exact":exact((L,U)),"omitted_mask":Z} for L,U,Z in rows]


def verdict(rows, cap):
    L,U = [sum(x[i] for x in rows) for i in (0,1)]
    if L > cap:
        return "strictly_excluded"
    return "finite_cover" if U <= cap else "unresolved"


def replay_search(doc, bank, brackets, quotas, tracks, cap, stats, method):
    assert doc["method"] == method and doc["allocation"] == list(quotas)
    assert decode(doc["allowed_loss_exact"]) == cap and doc["initial_brackets"] == encoded(brackets)
    levels = [sorted({L,*[x for x,_,_ in p.values() if L <= x <= U]})
              for (L,U,_),p in zip(brackets,bank,strict=True)]
    bounds = list(brackets)
    tried = set()
    for r in doc["checks"]:
        assert verdict(bounds,cap) == "unresolved" and encoded(bounds) == r["before"]
        t = r["track"]
        g = decode(r["cutoff_exact"])
        if method == MODES[0]:
            eligible = [[s for s in lev if b[0] <= s < b[1] and (i,s) not in tried]
                        for i,(lev,b) in enumerate(zip(levels,bounds,strict=True))]
            assert t == min(range(2),key=lambda i:(-len(eligible[i]),i))
            assert g == eligible[t][len(eligible[t])//2] and r["complementary_cutoffs_exact"] is None
        else:
            L0,L1 = [x[0] for x in bounds]
            W0,W1 = [x[1] - x[0] for x in bounds]
            left,right = map(decode,r["complementary_cutoffs_exact"])
            assert left + right == cap and (left-L0)*W1 == (right-L1)*W0
            limits = (left,right)
            viable = [i for i,p in enumerate(bounds) if limits[i] < p[1] and (i,limits[i]) not in tried]
            assert t == min(viable,key=lambda i: (bounds[i][0]-bounds[i][1],i)) and limits[t] == g
        L,U,Z = bounds[t]
        assert L <= g < U and (t,g) not in tried
        tried.add((t,g))
        doc_gate = r["gate"]
        v,K = verify_gate(doc_gate,tracks[t],quotas[t],g,L,bank[t],stats,method)
        if K is not None:
            assert doc_gate["decision"] == "feasible"
            Z = doc_gate["test"]["omitted_mask"]
            assert selection(tracks[t],Z,quotas[t]) == K
            U = finite_value(bank[t],v,Z)
        assert L <= v <= U and U <= bounds[t][1]
        bounds[t] = v,U,Z
        assert encoded(bounds) == r["after"]
    final = verdict(bounds,cap)
    assert doc["decision"] == final and doc["brackets"] == encoded(bounds)
    assert len(doc["checks"]) <= 12 and doc["loss_interval_exact"] == exact(sum(r[j] for r in bounds) for j in (0,1))
    want = [selection(ids,Z,k) for ids,(_,_,Z),k in zip(tracks,bounds,quotas,strict=True)] if final == "finite_cover" else None
    assert doc["candidate_centers"] == want
    return bounds,want


def check_toy(c):
    bank = [{m:(s,"toy",F(1)) for m,s in v} for v in
            (((1,F(3,5)),(2,F(2,5)),(4,F(1,5))),((1,F(4,5)),(2,F(7,10)),(4,F(1,5))))]
    vals = [[finite_value(B,F(0),7^(1<<i)) for i in range(3)] for B in bank]
    assert c["minimum_by_track_exact"] == exact(map(min,vals)) == exact((F(2,5),F(7,10)))
    assert c["layouts_per_cap"] == len(list(product(*vals))) == 9
    assert c["frozen_single_gate_decisions_at_1"] == ["feasible","feasible"]
    assert all(min(v) <= 1 for v in vals)
    start = [(F(0),v[2],3) for v in vals]
    optimum = min(a+b for a,b in product(*vals))
    for row,(cap,m) in zip(c["results"],product((F(1),F(11,10)),MODES),strict=True):
        bounds,K = replay_search(row,bank,start,(1,1),[[1,2,3]]*2,cap,Counter(),m)
        assert sum(b[0] for b in bounds) <= optimum <= sum(b[1] for b in bounds)
        assert (K is not None) == (optimum <= cap)
        if K is not None:
            assert optimum == cap == sum(b[1] for b in bounds)


def load_sources(run,d,files):
    root = run.parent
    p126,p125,p120,p107,p108 = [root/f"round-{j}" for j in (126,125,120,107,108)]
    a126,a125,a120,a107,a108 = [audited_parent(*v) for v in ((p126,R126_SHA),(p125,R125_SHA),(p120,R120_SHA),(p107,R107_SHA),(p108,R108_SHA))]
    c,tracks = provenance(root,a108,a107)
    sha = read_json(p126/"verification.json")["proof_files_sha256"]
    front = p126/"verified-shared-boundary-frontier.json"
    assert digest(front) == d["R126_frontier_sha256"] == R126_FRONTIER == sha[front.name] == read_json(p126/"archive_receipt.json")["frontier_sha256"]
    f = read_json(front)
    assert f["R126_result_sha256"] == d["R126_result_sha256"] == R126_SHA
    assert a126["R125_result_sha256"] == R125_SHA
    assert d["original_count_interval"] == f["count_interval"] == a126["certification_count_interval"] == a125["certification_count_interval"] == [45,50]
    for k in ("query_exact_nm","target_P95_exact_nm","original_readouts","original_reference_indices",
              "registered_R39_acquisitions","prior_R55_replay_ids"):
        assert d[k] == a126[k] == a125[k] == a120[k]
    assert len(d["original_reference_indices"]) == 112
    assert d["original_readouts"] == {"native":65536,"reference":702,"fixed_apertures":216,"new_real_measurements":0}
    assert decode(d["P95_decision_threshold_exact_nm"]) == 0 and decode(d["target_P95_exact_nm"]) < 0
    query = decode(d["query_exact_nm"])
    assert d["R120_result_sha256"] == R120_SHA and a120["global_50_classification"] == "attained"
    assert decode(a120["global_50_interval_exact_nm"][0]) >= query and d["upper_count_from_R120"] == 50
    ac = c[FOCUS]
    cap = ac["margin"] * ac["norm"] / query - ac["extra"]*ac["norm"]
    assert radius(ac,cap) == query and cap > 0

    initial = {n:[list(map(decode,v)) for v in f["combined_lower_profiles_exact"][n]] for n in NAMES}
    rows,_ = allocation_rows(c,initial,BUDGETS,query)
    p = p126/f["combined_ledger"]["file"]
    assert digest(p) == sha[p.name] == f["combined_ledger"]["sha256"] and read_json(p) == rows
    assert rows == registered(run,d["original_ledger"],files) and len(rows) == d["original_allocations"] == 480
    pending = [r for r in rows if r["total"] == 45 and not r["strictly_excluded"]]
    assert pending == f["remaining_at_45"] and [(r["certificate"],tuple(r["allocation"])) for r in pending] == [(FOCUS,A) for A in ALLOCATIONS]

    bank, ids = [], []
    for t,z in enumerate(tracks[FOCUS]):
        s = f["full_catalog_sources"][f"{FOCUS}/{t}"]
        p = p126/s["file"]
        assert digest(p) == s["sha256"] == sha[p.name]
        q = read_json(p)
        assert q["certificate"] == FOCUS and q["track"] == t and q["original_centers"] == z["ids"][1:-1]
        B = {r["omission_mask"]:(decode(r["loss_exact"]),r["source"],decode(r["segment_parameter_exact"])) for r in q["catalog"]}
        assert len(B) == s["masks"] == len(q["catalog"]) and all(0 <= m < 1 << len(q["original_centers"]) for m in B)
        bank.append(B)
        ids.append(q["original_centers"])
    assert list(map(len,bank)) == [2319,1444]
    assert list(map(len,ids)) == [53,49]
    starts = {}
    for A in ALLOCATIONS:
        b = []
        for t,k in enumerate(A):
            e, = [r for r in a126["final_gates"] if r["method"]=="shared_directions" and r["certificate"]==FOCUS
                  and tuple(r["allocation"])==A and r["track"]==t]
            p = p126/e["proof"]["file"]
            assert digest(p) == e["proof"]["sha256"] == sha[p.name]
            q = read_json(p)
            Z = q["test"]["omitted_mask"]
            K = selection(ids[t],Z,k)
            assert K and q["decision"] == e["decision"] == "feasible"
            L = initial[FOCUS][t][k]
            U = finite_value(bank[t],L,Z)
            assert L <= U <= decode(e["gate_exact"])
            b.append((L,U,Z))
        starts[A] = b
    inputs = d["input_sha256"]
    assert len(inputs) == 668 and all(digest(root/n) == h for n,h in inputs.items())
    assert inputs[f"{p126.name}/{front.name}"] == R126_FRONTIER
    return c,tracks,ids,bank,initial,starts,cap,query,f


def supports(run,d,rows,tracks,c,cap,query,files):
    proofs = []
    signed,positions = 0,0
    seen = {}
    classifications = []
    for (m,A),result in rows.items():
        if result["decision"] != "finite_cover":
            continue
        e = next(x for x in d["actual_validations"] if x["method"] == m and tuple(x["allocation"]) == A)
        assert e["certificate"] == FOCUS
        low,high = [],[]
        for t,(z,K,s) in enumerate(zip(tracks[FOCUS],result["candidate_centers"],e["supports"],strict=True)):
            assert len(K) == A[t] and s["selected_centers"] == K and s["track"] == t and s["certificate"] == FOCUS
            key = t,tuple(K)
            if s["status"] == "new_support":
                assert key not in seen
                p = registered(run,s["proof"],files)
                assert p["certificate"] == FOCUS and p["reference_indices"] == z["ids"] and p["selected_centers"] == K
                assert p["track"] == t and s["solver_status"] == p["support"]["solver_status"] == 0
                (_,lo,hi),_,a,b = support_read(z,K,p["support"])
                assert (a,b) == (p["replayed_rows"],p["replayed_positions"]) and 0 < p["elapsed_seconds"] <= 4
                signed += a
                positions += b
                label = f"{run.name}/{s['proof']['file']}"
                seen[key] = lo,hi,label
                proofs.append({**s["proof"],"certificate":FOCUS,"track":t,"selected_centers":K})
            else:
                assert s["status"] == "reused"
                lo,hi,label = seen[key]
                assert s["lower_source"] == s["upper_source"] == label
            assert s["loss_interval_exact"] == exact((lo,hi))
            low.append(lo)
            high.append(hi)
        lo,hi = sum(low),sum(high)
        assert e["loss_interval_exact"] == exact((lo,hi)) and e["radius_interval_exact_nm"] == exact((radius(c,hi),radius(c,lo)))
        assert (hi <= cap) == (radius(c,hi) >= query) and (lo > cap) == (radius(c,lo) < query)
        assert e["classification"] == "excluded_design" and lo > cap
        classifications.append((list(A),m,float(radius(c,lo))))
    assert len(seen) == len(proofs) == len(classifications) == len(d["actual_validations"]) == 4
    return {"new_support_LPs":len(proofs),"reuses":sum(s["status"]=="reused" for r in d["actual_validations"] for s in r["supports"]),
            "new_signed_rows":signed,"new_positions":positions,"actual_layouts":len(seen)//2,
            "actual_radius_upper_nm":classifications},proofs


def verify(run,raw):
    d = checked_result(run,RESULT_SHA)
    here = Path(__file__).resolve().parent
    p = here/"p95_reference_joint_loss_budget.py"
    s,j = [read_json(run/n) for n in ("status.json","job.json")]
    assert (s["state"],s["pid"],s["identity"],s["return_code"]) == ("completed",1755,"737036",0)
    assert s["program"] == j["program"] == str(p) and j["args"] == [str(run.parent/"round-126")]
    assert digest(p) == d["program_sha256"] == PROGRAM_SHA and digest(raw) == d["raw_archive_sha256"] == RAW_SHA
    assert digest(here/"protocol.md") == digest(run/"protocol.md") == d["protocol_sha256"]
    assert digest(here/"theory.md") == d["theory_sha256"] and digest(run/"checkpoint.json") == d["checkpoint_sha256"]
    assert read_json(run/"checkpoint.json") == {k:v for k,v in d.items() if k!="checkpoint_sha256"}
    assert d["stage"] == "completed" and 0 < d["wall_seconds"] < d["total_seconds"] == 120
    assert [d[k] for k in ("per_search_seconds","per_cover_seconds","max_cover_checks","per_LP_seconds","reserved_replay_seconds")] == [14,1.5,12,4,20]
    assert d["original_budgets"] == list(BUDGETS) and d["allocations"] == [list(a) for a in ALLOCATIONS]
    assert not any(d[k] for k in ("new_real_acquisitions","new_simulated_acquisitions","new_independent_calibrations","raw_rasters_rescored"))
    check_toy(d["controls"])
    files = {}
    c,tracks,ids,bank,initial,start,cap,query,f = load_sources(run,d,files)
    plan = [{"certificate":FOCUS,"allocation":list(A),"loss_cap_exact":encode_step(cap),"starting_brackets":encoded(start[A]),
             "matched_search_order":list(MODES if j==0 else MODES[::-1])} for j,A in enumerate(ALLOCATIONS)]
    assert registered(run,d["plan"],files) == plan
    order = [(m,tuple(p["allocation"])) for p in plan for m in p["matched_search_order"]]
    visited,out = Counter(),{}
    updated = {m:{n:[list(p) for p in x] for n,x in initial.items()} for m in MODES}
    for (m,A),row in zip(order,d["finite_searches"],strict=True):
        assert (m,list(A)) == (row["method"],row["allocation"])
        q = registered(run,row["proof"],files)
        assert 0 < q["elapsed_seconds"] <= 14
        brackets,K = replay_search(q,bank,start[A],A,ids,cap,visited,m)
        assert q["decision"] == row["decision"] == "finite_cover" and K is not None
        assert q["loss_interval_exact"] == row["loss_interval_exact"] and 0 <= row["covers"] == len(q["checks"]) <= 12
        for t,(L,U,Z) in enumerate(brackets):
            a = updated[m][FOCUS][t]
            a[:A[t]+1] = [max(L,v) for v in a[:A[t]+1]]
        out[m,A] = q
    comparison = []
    for A in ALLOCATIONS:
        a,b = (out[m,A] for m in MODES)
        ex,ey = (p["decision"]=="strictly_excluded" for p in (a,b))
        comparison.append({"allocation":list(A),"baseline_strict":ex,"complementary_strict":ey,"baseline_covers":len(a["checks"]),
                           "complementary_covers":len(b["checks"]),"prediction_supported":ey and (not ex or len(b["checks"])<len(a["checks"]))})
    assert d["comparison"] == comparison and [(r["baseline_covers"],r["complementary_covers"]) for r in comparison] == [(2,1),(0,0)]
    extra,new = supports(run,d,out,tracks,c[FOCUS],cap,query,files)
    updated["combined"] = {n:[list(map(max,zip(updated[MODES[0]][n][j],updated[MODES[1]][n][j],strict=True))) for j in (0,1)] for n in NAMES}
    for m,x in updated.items():
        table,by_budget = allocation_rows(c,x,BUDGETS,query)
        y = d["ledgers"][m]
        assert registered(run,y["proof"],files) == table and y["budgets"] == by_budget
        assert len(table) == 480 and y["track_lower_exact"] == {n:[exact(v) for v in k] for n,k in x.items()}
        if m=="combined":
            remain = [r for r in table if r["total"]==45 and not r["strictly_excluded"]]
            assert remain == d["remaining_at_45"] and [tuple(r["allocation"]) for r in remain] == list(ALLOCATIONS)
    assert d["certification_count_interval"] == [45,50]
    assert len(files) == 2 + 4 + 4 + 3
    p = run/"verified-joint-loss-frontier.json"
    combined = d["ledgers"]["combined"]
    atomic_json(p,{"R127_result_sha256":RESULT_SHA,"R126_frontier_sha256":R126_FRONTIER,"query_exact_nm":d["query_exact_nm"],
                   "count_interval":d["certification_count_interval"],"remaining_at_45":remain,"combined_ledger":combined["proof"],
                   "combined_lower_profiles_exact":combined["track_lower_exact"],"R126_catalog_sources":f["full_catalog_sources"],
                   "new_support_proofs":new,"finite_candidate_proofs":[r["proof"] for r in d["finite_searches"]],
                   "allowed_loss_exact":encode_step(cap)})
    files[p.name] = digest(p)
    v = verify_acquisition_units(run.parent)
    assert v["registered_R39_acquisitions"] == d["registered_R39_acquisitions"] == 18 and v["prior_R55_replay_ids"] == d["prior_R55_replay_ids"]
    return {"verification_status":"completed","result_sha256":RESULT_SHA,"source_archive_sha256":RAW_SHA,
            "verification_implementation_sha256":digest(Path(__file__)),"proof_files_sha256":files,
            "proof_artifacts":len(files),"input_artifacts":len(d["input_sha256"]),"original_allocations_replayed":480,
            "cover_decisions":{m:visited[m,"cover"] for m in MODES},"branch_nodes":{m:visited[m,"branch"] for m in MODES},
            "count_interval":[45,50],"remaining_45_upper_nm":[float(decode(r["upper_exact_nm"])) for r in remain],
            **{k:d[k] for k in ("program_sha256","protocol_sha256","theory_sha256","checkpoint_sha256","wall_seconds")},
            **extra,**v}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","raw","output"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    d = verify(a.run.resolve(),a.raw)
    atomic_json(a.output,d)
    print(json.dumps({k:v for k,v in d.items() if k!="proof_files_sha256"}))


if __name__ == "__main__":
    main()
