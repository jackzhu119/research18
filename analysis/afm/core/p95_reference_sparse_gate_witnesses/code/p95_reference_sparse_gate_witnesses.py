"""Compare matched full support and sparse counterexamples for the final AFM quota."""

import argparse
from collections import Counter
from fractions import Fraction as F
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from archive_equivalence import digest
from p95_reference_dual_recombination import source_entries
from p95_reference_forty_chord_feasibility import COVER_SECONDS, exact, insert
from p95_reference_half_chord_budget import LP_SECONDS, lp_rows, support
from p95_reference_high_order_count_frontier import ledger
from p95_reference_joint_loss_budget import BUDGETS, FIELDS, FOCUS, record
from p95_reference_opposing_witness_segments import endpoint, load as load_r128_inputs, span
from p95_reference_threshold_quota_frontier import gate_certificate
from p95_reference_three_exchange_witness_cuts import tolerance
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_opposing_witness_segments import RESULT_SHA as R128_SHA
from verify_reference_two_exchange_superdesign import support_read


METHODS = ("maximum_support", "sparse_counterexample")
QUOTA = (19, 26)
TRACK = 1
SLOTS = 6
TOTAL_SECONDS, RESERVE_SECONDS = 120, 20
FRONTIER_SHA = "a3f186c2bbcf71eb1f113e5421130c05a27f75dba609c4b87ace933a026175db"
FRACTIONAL_BUFFER = 1 << 18


def model(line, omitted, target):
    t = line["t"]
    size = len(t)
    missing = sorted(omitted)
    assert set(missing) <= set(range(1,size-1)) and len(missing) == len(set(missing))
    width = {i:F(2)/(t[i+1]-t[i-1])-1 for i in missing}
    assert all(s>=0 for s in width.values())
    cols = {i:size+j for j,i in enumerate(missing)}
    rows = lp_rows(t,range(1,size-1))
    matrix = np.zeros((len(rows)+1,size+len(missing)))
    limit = np.ones(len(rows)+1)
    for row,(kind,i,_,terms,cap) in enumerate(rows):
        for j,c in terms:
            matrix[row,j] = float(c/cap)
        if kind=="chord" and i in cols:
            matrix[row,cols[i]] = -float(width[i])
    scale = max(abs(w) for w in line["w"])
    assert scale>0
    matrix[-1,:size] = [float(w/scale) for w in line["w"]]
    limit[-1] = -float(target/scale)
    y_bound = [float(4*s*(1-s)) for s in t]
    lb = [-s for s in y_bound]+[0]*len(missing)
    ub = y_bound+[1]*len(missing)
    document = {"shape":list(matrix.shape),"omitted_local_indices":missing,
                "big_M_exact":[[i,encode_step(width[i])] for i in missing],
                "objective_gate_exact":encode_step(target),"objective_scale_exact":encode_step(scale)}
    return matrix,limit,Bounds(lb,ub),document


def sparse(line, omitted, target):
    matrix,lim,box,d = model(line,omitted,target)
    n = len(line["t"])
    flags = np.r_[np.zeros(n,dtype=int),np.ones(len(omitted),dtype=int)]
    started = time.monotonic()
    result = milp(flags.astype(float),integrality=flags,bounds=box,constraints=LinearConstraint(matrix,-np.inf,lim),
                  options={"time_limit":LP_SECONDS,"mip_rel_gap":0.0})
    chosen = None
    if result.x is not None and result.status in (0,1):
        z = result.x[n:]
        rounded = np.rint(z)
        if np.all(np.isfinite(z)) and np.max(np.abs(rounded-z),initial=0)<=1e-5 and np.all((rounded==0)|(rounded==1)):
            chosen = [j for j,b in zip(d["omitted_local_indices"],rounded,strict=True) if b]
    return {**d,"solver_status":int(result.status),"proposed_violations":chosen,"elapsed_seconds":time.monotonic()-started}


def controls():
    line = {"t":[F(i,4) for i in range(5)],"w":[0,1,0,-1,0],"base":[F(0)]*5}
    tests = []
    for drop,cap,want in (({1,2,3},F(1,2),0),({1,2,3},F(3,4),1),({2},F(3,4),None)):
        m = sparse(line,drop,cap)
        D = m["proposed_violations"]
        assert (len(D) if D is not None else None)==want
        if D is None:
            assert m["solver_status"]==2
        else:
            assert set(D)<=drop and m["solver_status"]==0
        tests.append(m)
    a = endpoint(line,"control",[0,F(-1,2),0,F(1,4),0])
    assert a.score==F(3,4) and tuple(i for i,s in enumerate(a.residual,1) if abs(s)>1)==(1,)
    return {"tests":tests,"full_chord_upper_exact":encode_step(F(1,2)),
            "one_omission_witness_exact":exact(a.values),"one_omission_score_exact":encode_step(a.score)}


def load(parent):
    d = audited_parent(parent,R128_SHA)
    data = load_r128_inputs(parent.parent/"round-127")
    root = parent.parent
    p = parent/"verified-segment-frontier.json"
    rec = read_json(parent/"archive_receipt.json")
    seals = read_json(parent/"verification.json")["proof_files_sha256"]
    assert digest(p)==rec["frontier_sha256"]==FRONTIER_SHA==seals[p.name]
    f = read_json(p)
    assert f["R128_result_sha256"]==R128_SHA and f["count_interval"]==d["certification_count_interval"]==[45,50]
    assert f["query_exact_nm"]==d["query_exact_nm"] and data["allowed"]==decode(f["allowed_loss_exact"])
    data["input_hashes"][f"{parent.name}/{p.name}"] = FRONTIER_SHA
    floors = {n:[list(map(decode,row)) for row in y] for n,y in f["combined_lower_profiles_exact"].items()}
    table,stats = ledger(data["cert"],floors,BUDGETS,data["query"])
    q = parent/f["combined_ledger"]["file"]
    assert digest(q)==f["combined_ledger"]["sha256"]==rec["combined_ledger_sha256"]==seals[q.name] and table==read_json(q)
    assert len(table)==480 and stats[0]["original_cases"]==92
    left = [r for r in table if r["total"]==45 and not r["strictly_excluded"]]
    assert left==f["remaining_at_45"] and len(left)==1 and left[0]["certificate"]==FOCUS and left[0]["allocation"]==list(QUOTA)
    data["input_hashes"][f"{parent.name}/{q.name}"] = seals[q.name]
    data["floors"] = floors
    data["initial"] = table
    line = data["tracks"][FOCUS][TRACK]
    assert len(line["ids"])==51
    anchor = endpoint(line,"R89_anchor",line["base"])
    p = parent/f["catalogs"][TRACK]["file"]
    assert digest(p)==f["catalogs"][TRACK]["sha256"]==seals[p.name]
    C = read_json(p)
    assert C["track"]==TRACK and C["certificate"]==FOCUS and C["original_centers"]==line["ids"][1:-1]
    bank = {r["mask"]:(decode(r["loss_exact"]),r["source"],decode(r["fraction_exact"])) for r in C["catalog"]}
    assert len(bank)==len(C["catalog"])==f["catalogs"][TRACK]["masks"]==1588
    data["input_hashes"][f"{parent.name}/{p.name}"] = seals[p.name]
    extra = []
    for r in f["new_support_proofs"]:
        p = parent/r["file"]
        assert digest(p)==r["sha256"]==seals[p.name]
        data["input_hashes"][f"{parent.name}/{p.name}"] = r["sha256"]
        if r["track"]!=TRACK:
            continue
        a=read_json(p)
        assert a["reference_indices"]==line["ids"]
        (K,lo,hi),u,_,_ = support_read(line,r["selected_centers"],a["support"])
        tag = f"{parent.name}/{p.name}"
        data["cache"][FOCUS][TRACK].setdefault(K,[]).append((tag,lo,hi))
        e = span(anchor,endpoint(line,tag,u))
        extra.append({"support_source":tag,"added":insert(bank,tag,e),"points":[[encode_step(x),M,encode_step(y)] for x,M,y in e]})
    assert len(extra)==1
    g = data["allowed"]-floors[FOCUS][0][QUOTA[0]]
    assert 0<floors[FOCUS][TRACK][QUOTA[1]]<g
    return data,d,line,anchor,bank,g,extra,root


def support_point(data,line,K,root,output,name,stored):
    old = data["cache"][FOCUS][TRACK].get(K,[])
    kept = sorted(line["ids"][i] for i in K)
    if old:
        source,lo,_ = max(old,key=lambda x:x[1])
        upper_source,_,hi = min(old,key=lambda x:x[2])
        if source in stored:
            u = stored[source]
        else:
            path = root/source.split("#",1)[0]
            assert digest(path)==data["input_hashes"][str(path.relative_to(root))]
            v = read_json(path)
            if int(path.parent.name.rsplit("-",1)[1])<=118:
                proof, = [proof for n,t,nums,ids,proof in source_entries(path,v) if n==FOCUS and t==TRACK and sorted(nums)==kept and ids==line["ids"]]
            else:
                proof = v["support"]
            (k,a,b),u,_,_ = support_read(line,kept,proof)
            assert k==K and a==lo and hi<=b
        return {"status":"reused","retained":kept,"lower_source":source,"upper_source":upper_source,"interval_exact":exact((lo,hi))},u
    if tuple(kept) in data["known"][TRACK]:
        return {"status":"old_missing_full_support_proof","retained":kept},None
    started=time.monotonic()
    lo,hi,p = support(line["t"],line["w"],K,line["base"],line["zero"])
    (k,a,b),u,rows,positions = support_read(line,kept,p)
    assert (k,a,b)==(K,lo,hi)
    ref = record(output,name,{"certificate":FOCUS,"track":TRACK,"selected_centers":kept,"reference_indices":line["ids"],
                              "support":p,"signed_rows":rows,"positions":positions,"elapsed_seconds":time.monotonic()-started})
    tag=f"{output.name}/{ref['file']}"
    data["cache"][FOCUS][TRACK].setdefault(K,[]).append((tag,lo,hi))
    stored[tag]=u
    return {"status":"new_support","proof":ref,"retained":kept,"interval_exact":exact((lo,hi))},u


def run(parent,output):
    start=time.monotonic()
    here=Path(__file__).resolve().parent
    output.mkdir(parents=True,exist_ok=True)
    data,src,line,anchor,library,gate,seed,root=load(parent)
    (output/"protocol.md").write_bytes((here/"protocol.md").read_bytes())
    state={k:src[k] for k in (*FIELDS,"P95_decision_threshold_exact_nm")}
    state.update(R128_result_sha256=R128_SHA,R128_frontier_sha256=FRONTIER_SHA,raw_archive_sha256=RAW_SHA,
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(here/"protocol.md"),theory_sha256=digest(here/"theory.md"),
                 allocation=list(QUOTA),original_allocations=480,initial_count_interval=[45,50],controls=controls(),
                 input_sha256=data["input_hashes"],gate_exact=encode_step(gate),total_loss_cap_exact=encode_step(data["allowed"]),
                 track0_lower_exact=encode_step(data["floors"][FOCUS][0][QUOTA[0]]),original_centers=line["ids"][1:-1],
                 slots_per_mode=SLOTS,per_solver_seconds=LP_SECONDS,per_cover_seconds=COVER_SECONDS,total_seconds=TOTAL_SECONDS,
                 reserved_replay_seconds=RESERVE_SECONDS,proposal_relative_buffer_denominator=FRACTIONAL_BUFFER,
                 new_real_acquisitions=0,new_independent_calibrations=0,new_simulated_acquisitions=0,raw_rasters_rescored=0,
                 attempts=[])
    checkpoint=output/"checkpoint.json"
    def save(stage):
        state["stage"]=stage
        atomic_json(checkpoint,state)
    state["shared_seed"]=record(output,"shared-seed.json",seed)
    state["original_ledger"]=record(output,"original-allocation-ledger.json",data["initial"])
    deadline=start+TOTAL_SECONDS-RESERVE_SECONDS
    z={**line,"floor":data["floors"][FOCUS][TRACK]}
    first=gate_certificate(z,QUOTA[TRACK],library,gate,deadline)
    state["initial_gate"]=record(output,"initial-gate.json",first)
    bank={m:dict(library) for m in METHODS}
    last=dict.fromkeys(METHODS,first)
    used=dict.fromkeys(METHODS,0)
    stopped=set()
    stored={}
    seen={m:set() for m in METHODS}
    save("shared_gate")
    for step in range(SLOTS):
        order=METHODS if step%2==0 else METHODS[::-1]
        for m in order:
            proof=last[m]
            nslots=1 if m==METHODS[0] else 2
            if m in stopped or proof["decision"]!="feasible" or used[m]+nslots>SLOTS:
                continue
            if time.monotonic()+nslots*(LP_SECONDS+.1)+COVER_SECONDS>deadline:
                stopped.add(m)
                continue
            coords=set(range(1,len(line["t"])-1))
            missing={i for i in coords if proof["test"]["omitted_mask"] & (1<<(i-1))}
            assert len(coords)-len(missing)==QUOTA[TRACK]
            omission=tuple(sorted(missing))
            if omission in seen[m]:
                stopped.add(m)
                continue
            seen[m].add(omission)
            step_no=len(state["attempts"])+1
            row={"trial":step_no,"method":m,"original_omitted":[line["ids"][i] for i in omission]}
            draw=missing
            if m==METHODS[1]:
                pick=sparse(line,missing,gate+gate/FRACTIONAL_BUFFER)
                row["sparse_proposal"]=record(output,f"trial-{step_no:02d}-proposal.json",pick)
                if pick["proposed_violations"] is not None:
                    draw=set(pick["proposed_violations"])
                    assert draw <= missing
            used[m]+=nslots
            name=f"trial-{step_no:02d}-support.json"
            trial,u=support_point(data,line,frozenset(coords-draw),root,output,name,stored)
            row["support"]=trial
            row["solver_slots"]=used[m]
            if u is not None:
                pts=span(anchor,endpoint(line,f"trial:{step_no}",u))
                assert all(not any(M&(1<<(k-1)) for k in coords-draw) for _,M,_ in pts)
                changes=insert(bank[m],f"trial:{step_no}",pts)
                critical=[M.bit_count() for _,M,S in pts if S>gate]
                row["witnesses"]=record(output,f"trial-{step_no:02d}-witnesses.json",
                     {"points":[[encode_step(t),M,encode_step(S)] for t,M,S in pts],
                      "strict_at_gate_count":len(critical),"smallest_strict_mask":min(critical,default=None),"bank_updates":changes})
            last[m]=gate_certificate(z,QUOTA[TRACK],bank[m],gate,deadline)
            row["next_gate"]=record(output,f"trial-{step_no:02d}-gate.json",last[m])
            state["attempts"].append(row)
            save("separating")
    state["solver_slots_by_mode"]=used
    state["strictly_excluded_by_mode"]={m:last[m]["decision"] in ("infeasible","inherited_strict") for m in METHODS}
    state["new_support_LPs"]=sum(r["support"]["status"]=="new_support" for r in state["attempts"])
    state["support_reuses"]=sum(r["support"]["status"]=="reused" for r in state["attempts"])
    a,b=(state["strictly_excluded_by_mode"][m] for m in METHODS)
    state["prediction_supported"]=b and (not a or used[METHODS[1]]<used[METHODS[0]])
    n=data["floors"]
    updates={m:decode(last[m]["certified_lower_exact"]) for m in METHODS}
    updates["combined"]=max(updates.values())
    state["ledgers"]={}
    for m,L in updates.items():
        profile={k:[list(v) for v in y] for k,y in n.items()}
        row=profile[FOCUS][TRACK]
        row[:QUOTA[TRACK]+1]=[max(v,L) for v in row[:QUOTA[TRACK]+1]]
        cases,stats=ledger(data["cert"],profile,BUDGETS,data["query"])
        state["ledgers"][m]={"track1_26_lower_exact":encode_step(L),"stats":stats,
                               "proof":record(output,f"{m}-allocation-ledger.json",cases),
                               "per_track_lower_exact":{k:[exact(v) for v in y] for k,y in profile.items()}}
    b=state["ledgers"]["combined"]["stats"]
    state["certification_count_interval"]=[next((r["total"] for r in b if r["unexcluded"]),50),50]
    state["wall_seconds"]=time.monotonic()-start
    save("completed")
    atomic_json(output/"results.json",{**state,"checkpoint_sha256":digest(checkpoint)})


def main():
    sys.set_int_max_str_digits(20000)
    signal.signal(signal.SIGALRM,time_limit)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--preflight",action="store_true")
    a=parser.parse_args()
    if a.preflight:
        data,_,line,_,bank,g,extra,_=load(a.parent.resolve())
        t=controls()
        _,_,_,shape=model(line,set(range(1,24)),g+g/FRACTIONAL_BUFFER)
        print(json.dumps({"input_files":len(data["input_hashes"]),"catalog_size":len(bank),"allocation":list(QUOTA),
                          "track1_gate":float(g),"initial_track1_lower":float(data["floors"][FOCUS][TRACK][QUOTA[1]]),
                          "proposal_shape":shape["shape"],"common_segment_records":len(extra[0]["points"]),
                          "toy_violation_counts":[len(r["proposed_violations"]) if r["proposed_violations"] is not None else None for r in t["tests"]]}))
    elif a.output:
        run(a.parent.resolve(),a.output.resolve())
    else:
        parser.error("provide an output directory for a research run")


if __name__=="__main__":
    main()
