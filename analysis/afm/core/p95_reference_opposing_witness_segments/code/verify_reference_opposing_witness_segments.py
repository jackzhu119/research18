"""Replay R128 from old signed supports through exact segments and all allocations."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import radius
from verify_reference_forty_chord_feasibility import exact, registered
from verify_reference_high_order_count_frontier import allocation_rows
from verify_reference_joint_loss_budget import (
    RESULT_SHA as R127_SHA, ALLOCATIONS, BUDGETS, FOCUS, MODES as SEARCH_MODE,
    encoded, finite_value, replay_search,
)
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_shared_boundary_witnesses import RESULT_SHA as R126_SHA, add, bump
from verify_reference_two_exchange_superdesign import support_read


RESULT_SHA = "9d14935fe26ea831e6d3162598a9fbd6d980adac5a073bf01ab6dcaccde10e38"
PROGRAM_SHA = "d1694f5e146a7f7a9a2a8d2229e786d47a5f4735073a2985e88368a9116dcc59"
FRONTIER_127_SHA = "2f33b186f01a37ea8bf2f52558e6bb7eee0040a5dcf27a0820842cdc63e63b90"
MODES = ("signed_anchors","error_segments")


def score(z,u):
    return -sum(a*b for a,b in zip(z["w"],u,strict=True))


def residual(z,u):
    X=z["t"]
    assert len(X)==len(u) and u[0]==u[-1]==0
    assert all(abs(y)<=4*x*(1-x) for x,y in zip(X,u,strict=True))
    assert all(abs(v-y)<=4*(r-l) for y,v,l,r in zip(u[:-1],u[1:],X[:-1],X[1:],strict=True))
    a=[x-y for x,y in zip(X[1:],X[:-1],strict=True)]
    B=[4*r*l for r,l in zip(a[1:],a[:-1],strict=True)]
    D=[u[i]-(h*u[i-1]+k*u[i+1])/(h+k) for i,(k,h) in enumerate(zip(a[:-1],a[1:],strict=True),1)]
    return D,B


def segment(z,x,y):
    a,B=residual(z,x)
    b,C=residual(z,y)
    assert B==C
    levels={F(0),F(1)}
    for p,q,c in zip(a,b,B,strict=True):
        for v in (-c,c):
            if min(p,q)<v<max(p,q):
                levels.add((v-p)/(q-p))
    out=[]
    for t in sorted(levels):
        u=[p*(1-t)+q*t for p,q in zip(x,y,strict=True)]
        d,e=residual(z,u)
        bits=sum(1<<j for j,(p,q) in enumerate(zip(d,e,strict=True)) if abs(p)>q)
        out.append((t,bits,score(z,u)))
    for u,v in zip(out,out[1:]):
        t=(u[0]+v[0])/2
        q=[p*(1-t)+q*t for p,q in zip(x,y,strict=True)]
        d,e=residual(z,q)
        bits=sum(1<<j for j,(p,q) in enumerate(zip(d,e,strict=True)) if abs(p)>q)
        assert u[1] & bits == u[1] and v[1] & bits == v[1]
        assert min(u[2],v[2])<=score(z,q)<=max(u[2],v[2])
    return out


def encode_points(rows):
    return [[encode_step(a),m,encode_step(s)] for a,m,s in rows]


def toy(d):
    z={"t":[F(i,4) for i in range(5)],"w":[0,-1,-2,-1,0]}
    x=[0,F(3,4),0,F(3,4),0]
    y=[0,0,F(3,4),0,0]
    u=[F(0)]*5
    q=[segment(z,a,b) for a,b in ((u,x),(u,y),(x,y),(x,x))]
    assert d["segments"]==list(map(encode_points,q))
    assert [max(s for _,m,s in v if not m) for v in q[:2]]==[F(1,2)]*2
    assert [a for a,m,_ in q[2] if not m]==[F(4,9),F(2,3)]
    assert all(s==F(3,2) for _,_,s in q[2])
    assert d["anchor_support_exact"]==exact([F(1,2)]*2)
    assert d["bridge_feasible_interval_exact"]==exact((F(4,9),F(2,3)))
    assert decode(d["bridge_support_exact"])==F(3,2) and q[-1]==[(F(0),7,F(3,2)),(F(1),7,F(3,2))]


def frozen(run,d,files):
    root=run.parent
    p127,p126,p107,p108=[root/f"round-{j}" for j in (127,126,107,108)]
    a127,a126,a107,a108=[audited_parent(*p) for p in ((p127,R127_SHA),(p126,R126_SHA),(p107,R107_SHA),(p108,R108_SHA))]
    cert,track=provenance(root,a108,a107)
    v127=read_json(p127/"verification.json")["proof_files_sha256"]
    v126=read_json(p126/"verification.json")["proof_files_sha256"]
    source=p127/"verified-joint-loss-frontier.json"
    assert digest(source)==v127[source.name]==FRONTIER_127_SHA==d["R127_frontier_sha256"]
    f=read_json(source)
    assert d["R127_result_sha256"]==f["R127_result_sha256"]==R127_SHA
    assert d["original_count_interval"]==f["count_interval"]==[45,50]
    for k in ("query_exact_nm","target_P95_exact_nm","original_readouts","original_reference_indices",
              "registered_R39_acquisitions","prior_R55_replay_ids"):
        assert d[k]==a127[k]==a126[k]
    assert d["original_readouts"]=={"native":65536,"reference":702,"fixed_apertures":216,"new_real_measurements":0}
    assert decode(d["P95_decision_threshold_exact_nm"])==0 and len(d["original_reference_indices"])==112
    q=decode(d["query_exact_nm"])
    c=cert[FOCUS]
    cap=c["margin"]*c["norm"]/q-c["extra"]*c["norm"]
    assert cap==decode(f["allowed_loss_exact"]) and radius(c,cap)==q
    floors={n:[list(map(decode,r)) for r in f["combined_lower_profiles_exact"][n]] for n in NAMES}
    rows,_=allocation_rows(cert,floors,BUDGETS,q)
    orig=p127/f["combined_ledger"]["file"]
    assert digest(orig)==f["combined_ledger"]["sha256"]==v127[orig.name] and read_json(orig)==rows
    assert registered(run,d["original_ledger"],files)==rows and len(rows)==d["original_allocations"]==480
    initial=[v for v in rows if v["total"]==45 and not v["strictly_excluded"]]
    assert initial==f["remaining_at_45"] and [tuple(r["allocation"]) for r in initial]==list(ALLOCATIONS)
    old=d["input_sha256"]
    assert len(old)==678 and all(digest(root/n)==s for n,s in old.items())

    base,originals,details=[],[[],[]],[{},{}]
    starts={}
    for t,z in enumerate(track[FOCUS]):
        ref=f["R126_catalog_sources"][f"{FOCUS}/{t}"]
        p=p126/ref["file"]
        assert digest(p)==v126[p.name]==ref["sha256"]
        x=read_json(p)
        assert x["original_centers"]==z["ids"][1:-1]
        bank={r["omission_mask"]:(decode(r["loss_exact"]),r["source"],decode(r["segment_parameter_exact"])) for r in x["catalog"]}
        assert len(bank)==len(x["catalog"])==ref["masks"]
        base.append(bank)
        x,y=[track[n][t]["base"] for n in NAMES]
        for label,u in (("R89_anchor",x),("R90_anchor",y),("reverse:R89_anchor",[-v for v in x]),("reverse:R90_anchor",[-v for v in y])):
            a,b=residual(z,u)
            assert all(abs(v)<=w for v,w in zip(a,b,strict=True))
            details[t][label]=tuple(u)
    assert list(map(len,base))==[2319,1444]
    for Z in ALLOCATIONS:
        S=[]
        for r in (r for r in a127["finite_searches"] if r["allocation"]==list(Z)):
            p=p127/r["proof"]["file"]
            assert digest(p)==r["proof"]["sha256"]==v127[p.name]
            S.append(read_json(p)["candidate_centers"])
        assert len(S)==2 and S[0]==S[1]
        starts[Z]=S[0]

    source_meta=[]
    registry=[set(),set()]
    origins=((p127,v127,f["new_support_proofs"],True),(p126,v126,[p["proof"] for p in a126["support_slots"] if p["status"]=="new_support"],False))
    for p,v,records,recent in origins:
        for r in records:
            a=p/r["file"]
            assert digest(a)==r["sha256"]==v[a.name]
            e=read_json(a)
            t,n=e["track"],e["certificate"]
            z=track[n][t]
            K=e["selected_centers"] if recent else e["retained_original_centers"]
            ids=e["reference_indices"] if recent else e["original_reference_indices"]
            assert ids==z["ids"]==track[FOCUS][t]["ids"] and z["t"]==track[FOCUS][t]["t"]
            _,u,_,_=support_read(z,K,e["support"])
            s=score(track[FOCUS][t],u)
            sign=-1 if s<0 else 1
            u=tuple(a*sign for a in u)
            label=f"{p.name}/{a.name}"
            keep=u not in registry[t]
            if keep:
                registry[t].add(u)
                originals[t].append((label,recent,abs(s)))
                details[t][label]=u
                details[t][f"reverse:{label}"]=tuple(-v for v in u)
            source_meta.append({"source":label,"sha256":r["sha256"],"original_direction":n,"track":t,
                                "recent":recent,"R89_sign":sign,"retained":keep,"R89_score_exact":encode_step(abs(s))})
    assert d["source_endpoints"]==source_meta and len(source_meta)==15 and list(map(len,originals))==[7,7]
    return cert,track,floors,base,details,originals,starts,cap,q


def expected_plan(track,fields,original):
    common,pairs=[],[]
    for t,z in enumerate(track):
        model=fields[t]
        pool=sorted(original[t],key=lambda a:(not a[1],-a[2],a[0]))
        common.extend({"track":t,"endpoints":["R89_anchor",name]} for name,_,_ in pool)
        anchors=[a for a in ("R90_anchor","reverse:R89_anchor","reverse:R90_anchor") if model[a]!=model["R89_anchor"]]
        anch=[(a,name) for name,_,_ in pool for a in anchors]
        bridging=[]
        chords={n:residual(z,u)[0] for n,u in model.items()}
        _,B=residual(z,model["R89_anchor"])
        for u,v in combinations(pool,2):
            if u[1] or v[1]:
                for name, s in ((v[0],v[2]),(f"reverse:{v[0]}",-v[2])):
                    L,R=chords[u[0]],chords[name]
                    count=sum((p>c and q<-c) or (q>c and p<-c) for p,q,c in zip(L,R,B,strict=True))
                    bridging.append((-count,-min(u[2],s),-max(u[2],s),u[0],name))
        max_slots=min(len(anch),len(bridging),24)
        for i,((a,b),(h,_,_,c,d)) in enumerate(zip(anch[:max_slots],sorted(bridging)[:max_slots],strict=True),1):
            pairs.append({"track":t,"match":i,MODES[0]:[a,b],MODES[1]:[c,d],"opposite_strict_rows":-h})
    return common,pairs


def replay_segments(run,d,track,fields,original,B,files):
    c,p=expected_plan(track,fields,original)
    assert registered(run,d["frozen_segment_plan"],files)=={"common":c,"matched":p}
    assert len(c)==14 and len(p)==42 and max(r["opposite_strict_rows"] for r in p)==5
    total,inp=Counter(),Counter()
    def step(row,desc,label,table,mode):
        t=desc["track"]
        X=[fields[t][n] for n in desc["endpoints"]]
        R=segment(track[t],*X)
        C=dict(table[t])
        add(table[t],label,R)
        hits=0
        for a,m,s in R:
            if m not in C or C[m][0]<s:
                C[m]=s,label,a
                hits+=1
        assert C==table[t]
        assert row=={"source":label,"track":t,"endpoints":desc["endpoints"],"strict_updates":hits,"samples":encode_points(R)}
        total[mode]+=hits
        inp[mode]+=len(R)

    for i,(r,e) in enumerate(zip(registered(run,d["common_segment_proofs"],files),c,strict=True),1):
        step(r,e,f"common:{i}",B,"common")
    out={m:[dict(x) for x in B] for m in MODES}
    match=registered(run,d["matched_segment_proofs"],files)
    assert len(match)==len(p)
    for i,(r,e) in enumerate(zip(match,p,strict=True),1):
        assert (r["slot"],r["track"],r["match"])==(i,e["track"],e["match"])
        for m in MODES:
            step(r["segments"][m],{"track":e["track"],"endpoints":e[m]},f"{m}:{i}",out[m],m)
    assert d["processed_segments_by_track"]=={"0":21,"1":21}
    assert d["strict_updates_by_method"]=={m:total[m] for m in MODES}
    assert d["catalog_sizes"]=={m:list(map(len,v)) for m,v in out.items()}
    return out,total,inp


def replay_layout(run,d,results,track,cert,cap,files):
    saved={}
    proofs=[]
    signed,locations,reuses=0,0,0
    combos=[(m,A,v["candidate_centers"]) for (m,A),v in results.items() if v["decision"]=="finite_cover"]
    for r,(m,A,centers) in zip(d["actual_validations"],combos,strict=True):
        assert (r["method"],r["certificate"],r["allocation"])==(m,FOCUS,list(A))
        lo,hi=F(0),F(0)
        for t,(e,K,z) in enumerate(zip(r["supports"],centers,track,strict=True)):
            assert e["track"]==t and e["certificate"]==FOCUS and e["selected_centers"]==K
            key=(t,tuple(K))
            if e["status"]=="new_support":
                assert key not in saved
                q=registered(run,e["proof"],files)
                assert q["track"]==t and q["selected_centers"]==K and q["reference_indices"]==z["ids"]
                (_,s,u),_,rows,pos=support_read(z,K,q["support"])
                assert 0<q["elapsed_seconds"]<=4 and e["solver_status"]==0 and (rows,pos)==(q["replayed_rows"],q["replayed_positions"])
                signed+=rows
                locations+=pos
                saved[key]=(s,u,f"{run.name}/{e['proof']['file']}")
                proofs.append({**e["proof"],"track":t,"certificate":FOCUS,"selected_centers":K})
            else:
                assert e["status"]=="reused"
                reuses+=1
                s,u,label=saved[key]
                assert e["lower_source"]==e["upper_source"]==label
            assert e["loss_interval_exact"]==exact((s,u))
            lo+=s
            hi+=u
        assert cap<lo<=hi and r["classification"]=="excluded_design"
        assert r["loss_interval_exact"]==exact((lo,hi))
        assert r["radius_interval_exact_nm"]==exact((radius(cert,hi),radius(cert,lo)))
    assert len(saved)==len(proofs)==reuses==2 and len(combos)==2
    return proofs,{"new_signed_rows":signed,"new_positions":locations,"new_support_LPs":len(proofs),"support_reuses":reuses,
                   "tested_layouts":1,"tested_layout_upper_nm":float(decode(d["actual_validations"][0]["radius_interval_exact_nm"][1]))}


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    here=Path(__file__).resolve().parent
    p=here/"p95_reference_opposing_witness_segments.py"
    r,j=[read_json(run/n) for n in ("status.json","job.json")]
    assert (r["state"],r["pid"],r["identity"],r["return_code"])==("completed",2360,"1082656",0)
    assert r["program"]==j["program"]==str(p) and j["args"]==[str(run.parent/"round-127")]
    assert digest(raw)==d["raw_archive_sha256"]==RAW_SHA
    assert digest(p)==d["program_sha256"]==PROGRAM_SHA
    assert digest(here/"protocol.md")==digest(run/"protocol.md")==d["protocol_sha256"]
    assert digest(here/"theory.md")==d["theory_sha256"] and digest(run/"checkpoint.json")==d["checkpoint_sha256"]
    assert read_json(run/"checkpoint.json")=={k:v for k,v in d.items() if k!="checkpoint_sha256"}
    assert d["stage"]=="completed" and 0<d["generation_seconds"]<30 and d["wall_seconds"]<d["total_seconds"]==120
    assert [d[k] for k in ("max_segments_per_track","max_covers_per_arm_per_allocation","per_cover_seconds","per_search_seconds","per_LP_seconds","reserved_replay_seconds")]==[24,12,1.5,14,4,20]
    assert not any(d[k] for k in ("new_real_acquisitions","new_independent_calibrations","new_simulated_acquisitions","raw_rasters_rescored"))
    toy(d["controls"])

    files={}
    cert,track,floors,B,P,U,initial,cap,query=frozen(run,d,files)
    track=track[FOCUS]
    bank,updates,samples=replay_segments(run,d,track,P,U,B,files)
    order=[(m,A) for i,A in enumerate(ALLOCATIONS) for m in (MODES if i==0 else MODES[::-1])]
    profiles={m:{n:[list(r) for r in q] for n,q in floors.items()} for m in MODES}
    stats=Counter()
    results={}
    for r,(m,A) in zip(d["searches"],order,strict=True):
        assert r["method"]==m and r["allocation"]==list(A)
        q=registered(run,r["proof"],files)
        assert q["witness_method"]==m and 0<q["elapsed_seconds"]<=d["matched_search_seconds"]==14
        ids=[z["ids"][1:-1] for z in track]
        start=[]
        for t,(k,S,K) in enumerate(zip(A,ids,initial[A],strict=True)):
            Z=sum(1<<i for i,x in enumerate(S) if x not in K)
            L=floors[FOCUS][t][k]
            start.append((L,finite_value(bank[m][t],L,Z),Z))
        b,K=replay_search(q,bank[m],start,A,ids,cap,stats,SEARCH_MODE[0])
        for t,(k,(L,_,_)) in enumerate(zip(A,b,strict=True)):
            bump(profiles[m][FOCUS][t],k,L)
        assert r["loss_interval_exact"]==q["loss_interval_exact"] and r["covers"]==len(q["checks"])
        assert r["decision"]==q["decision"]==("strictly_excluded" if A==(18,27) else "finite_cover")
        results[m,A]=q
    new,extra=replay_layout(run,d,results,track,cert[FOCUS],cap,files)
    combined={n:[list(map(max,zip(profiles[MODES[0]][n][i],profiles[MODES[1]][n][i],strict=True))) for i in (0,1)] for n in NAMES}
    tables={}
    for m,x in (*profiles.items(),("combined",combined)):
        table,s=allocation_rows(cert,x,BUDGETS,query)
        y=d["ledgers"][m]
        assert registered(run,y["proof"],files)==table and y["stats"]==s and len(table)==480
        assert y["track_lower_exact"]=={n:[exact(r) for r in w] for n,w in x.items()}
        tables[m]=table
    assert d["ledgers"][MODES[0]]["stats"]==d["ledgers"][MODES[1]]["stats"]
    assert not d["primary_prediction_supported"] and d["certification_count_interval"]==[45,50]
    left=[r for r in tables["combined"] if r["total"]==45 and not r["strictly_excluded"]]
    assert left==d["remaining_at_45"] and len(left)==1 and left[0]["allocation"]==[19,26]
    assert len(files)==13

    catalogs=[]
    for t in (0,1):
        union=dict(bank[MODES[0]][t])
        for E,(s,source,u) in bank[MODES[1]][t].items():
            add(union,source,[(u,E,s)])
        p=run/f"verified-union-track-{t}.json"
        atomic_json(p,{"certificate":FOCUS,"track":t,"original_centers":track[t]["ids"][1:-1],
                       "catalog":[{"mask":M,"loss_exact":encode_step(s),"source":a,"fraction_exact":encode_step(v)}
                                  for M,(s,a,v) in sorted(union.items())]})
        files[p.name]=digest(p)
        catalogs.append({"file":p.name,"sha256":files[p.name],"masks":len(union)})
    frontier=run/"verified-segment-frontier.json"
    combined_info=d["ledgers"]["combined"]
    atomic_json(frontier,{"R128_result_sha256":RESULT_SHA,"R127_frontier_sha256":FRONTIER_127_SHA,
                          "query_exact_nm":d["query_exact_nm"],"count_interval":[45,50],"remaining_at_45":left,
                          "combined_ledger":combined_info["proof"],"combined_lower_profiles_exact":combined_info["track_lower_exact"],
                          "catalogs":catalogs,"new_support_proofs":new,"allowed_loss_exact":encode_step(cap)})
    files[frontier.name]=digest(frontier)
    data=verify_acquisition_units(run.parent)
    assert data["registered_R39_acquisitions"]==d["registered_R39_acquisitions"]==18 and data["prior_R55_replay_ids"]==d["prior_R55_replay_ids"]
    return {"verification_status":"completed","result_sha256":RESULT_SHA,"source_archive_sha256":RAW_SHA,
            "verification_implementation_sha256":digest(Path(__file__)),"proof_files_sha256":files,"proof_artifacts":len(files),
            "input_artifacts":len(d["input_sha256"]),"original_allocations_replayed":480,"common_segments":14,"matched_segments_per_method":42,
            "total_points_by_method":dict(samples),"updates_by_method":dict(updates),"coverage_decisions":stats[SEARCH_MODE[0],"cover"],
            "branch_nodes":stats[SEARCH_MODE[0],"branch"],"count_interval":[45,50],
            "remaining_45_upper_nm":float(decode(left[0]["upper_exact_nm"])),
            "excluded_18_plus_27_upper_nm":{m:float(decode(next(r for r in tables[m] if r["total"]==45 and r["certificate"]==FOCUS and r["allocation"]==[18,27])["upper_exact_nm"])) for m in MODES},
            **{k:d[k] for k in ("program_sha256","protocol_sha256","theory_sha256","checkpoint_sha256","wall_seconds")},**extra,**data}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","raw","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    d=verify(a.run.resolve(),a.raw)
    atomic_json(a.output,d)
    print(json.dumps({k:v for k,v in d.items() if k!="proof_files_sha256"}))


if __name__=="__main__":
    main()
