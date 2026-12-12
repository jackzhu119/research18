"""Independent arithmetic audit of the actual, common early-stop path in R129."""
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
import json,sys
from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_fifty_chord_budget import radius
from verify_reference_forty_chord_feasibility import exact, registered
from verify_reference_high_order_count_frontier import allocation_rows
from verify_reference_joint_loss_budget import BUDGETS, FOCUS
from verify_reference_pending_additions import NAMES, R107_SHA, R108_SHA
from verify_reference_pooled_design_witness import provenance
from verify_reference_shared_boundary_witnesses import add,verify_gate
from verify_reference_two_exchange_superdesign import support_read
from verify_reference_opposing_witness_segments import RESULT_SHA as R128_SHA,segment,encode_points,residual,score

RESULT_SHA="03f3642e462b61f7fa234501403ff4dc2f67ab0d656bfefc03f60f7556a4501c"
PROGRAM_SHA="9dda829d0e18fd2708d1ed4a2ec1a6cbb1de9dbf2b4c72c2a1861c0e773508b9"
FRONTIER_SHA="a3f186c2bbcf71eb1f113e5421130c05a27f75dba609c4b87ace933a026175db"

def toy(c):
    t=[F(j,4) for j in range(5)]
    z={'t':t,'w':[0,1,0,-1,0]}
    for i,x in enumerate(c['tests']):
        om=[1,2,3] if i<2 else [2]
        assert x['shape']==[2*(4+3)+1,5+len(om)] and x['omitted_local_indices']==om
        assert x['big_M_exact']==[[j,encode_step(F(2)/(t[j+1]-t[j-1])-1)] for j in om]
        assert decode(x['objective_gate_exact'])==[F(1,2),F(3,4),F(3,4)][i]
        assert decode(x['objective_scale_exact'])==1 and 0<x['elapsed_seconds']<4
        assert x['solver_status']==[0,0,2][i]
        assert x['proposed_violations'] in [[[]],[[1],[3]],[None]][i]
    # At both outer centers, subtracting the two chord residuals cancels the shared middle point.
    for k,u in enumerate(([0,F(-1,4),0,F(1,4),0],list(map(decode,c['one_omission_witness_exact'])))):
        a,b=residual(z,u)
        assert b==[F(1,4)]*3 and score(z,u)==a[2]-a[0]
        assert [i+1 for i,(x,y) in enumerate(zip(a,b)) if abs(x)>y]==([1] if k else [])
        assert score(z,u)==[F(1,2),F(3,4)][k]
    assert decode(c['full_chord_upper_exact'])==F(1,2) and decode(c['one_omission_score_exact'])==F(3,4)

def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    p=Path(__file__).resolve().with_name('p95_reference_sparse_gate_witnesses.py')
    root=run.parent
    parent=root/'round-128'
    r,j=[read_json(run/n) for n in ('status.json','job.json')]
    assert (r['pid'],r['identity'],r['return_code'])==(2755,'1838584',0)
    assert r['program']==j['program']==str(p) and j['args']==[str(parent)]
    assert digest(p)==d['program_sha256']==PROGRAM_SHA and digest(raw)==d['raw_archive_sha256']==RAW_SHA
    assert digest(p.with_name('theory.md'))==d['theory_sha256']
    assert digest(p.with_name('protocol.md'))==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(run/'checkpoint.json')==d['checkpoint_sha256']
    assert read_json(run/'checkpoint.json')=={k:v for k,v in d.items() if k!='checkpoint_sha256'}
    assert d['stage']=='completed' and 0<d['wall_seconds']<100
    assert [d[k] for k in ('total_seconds','reserved_replay_seconds','per_solver_seconds','per_cover_seconds','slots_per_mode','proposal_relative_buffer_denominator')]==[120,20,4,1.5,6,262144]
    assert not any(d[k] for k in ('new_real_acquisitions','new_independent_calibrations','new_simulated_acquisitions','raw_rasters_rescored'))
    toy(d['controls'])
    old=d['input_sha256']
    assert len(old)==683 and all(digest(root/k)==v for k,v in old.items())
    src=audited_parent(parent,R128_SHA)
    for k in ('query_exact_nm','target_P95_exact_nm','original_readouts','original_reference_indices','registered_R39_acquisitions','prior_R55_replay_ids','P95_decision_threshold_exact_nm'):
        assert d[k]==src[k]
    assert decode(d['P95_decision_threshold_exact_nm'])==0 and len(d['original_reference_indices'])==112
    seals=read_json(parent/'verification.json')['proof_files_sha256']
    def prior(name,h):
        assert seals[name]==h==old[parent.name+'/'+name]==digest(parent/name)
        return read_json(parent/name)
    f=prior('verified-segment-frontier.json',FRONTIER_SHA)
    assert d['R128_result_sha256']==f['R128_result_sha256']==R128_SHA and d['R128_frontier_sha256']==FRONTIER_SHA
    assert f['count_interval']==d['initial_count_interval']==[45,50]
    cert,tracks=provenance(root,audited_parent(root/'round-108',R108_SHA),audited_parent(root/'round-107',R107_SHA))
    q=decode(d['query_exact_nm'])
    c=cert[FOCUS]
    T=c['norm']*(c['margin']/q-c['extra'])
    assert T==decode(d['total_loss_cap_exact'])==decode(f['allowed_loss_exact']) and radius(c,T)==q
    x={n:[list(map(decode,r)) for r in f['combined_lower_profiles_exact'][n]] for n in NAMES}
    files={}
    before,stats0=allocation_rows(cert,x,BUDGETS,q)
    assert len(before)==d['original_allocations']==480
    assert registered(run,d['original_ledger'],files)==before==prior(f['combined_ledger']['file'],f['combined_ledger']['sha256'])
    candidates=[r for r in before if r['total']==45 and not r['strictly_excluded']]
    assert candidates==f['remaining_at_45'] and len(candidates)==1 and candidates[0]['allocation']==d['allocation']==[19,26]
    assert candidates[0]['certificate']==FOCUS
    g=T-x[FOCUS][0][19]
    assert x[FOCUS][0][19]==decode(d['track0_lower_exact']) and g==decode(d['gate_exact'])
    z=tracks[FOCUS][1]
    E=prior(f['catalogs'][1]['file'],f['catalogs'][1]['sha256'])
    assert E['original_centers']==z['ids'][1:-1]==d['original_centers']
    bank={r['mask']:(decode(r['loss_exact']),r['source'],decode(r['fraction_exact'])) for r in E['catalog']}
    assert len(bank)==len(E['catalog'])==1588 and E['certificate']==FOCUS
    ref,=[r for r in f['new_support_proofs'] if r['track']==1]
    pdoc=prior(ref['file'],ref['sha256'])
    assert pdoc['reference_indices']==z['ids']
    (K,lo,hi),u,nr,np=support_read(z,ref['selected_centers'],pdoc['support'])
    assert len(K)==26 and score(z,u)==lo
    S=segment(z,z['base'],u)
    assert len(S)==6 and not any(M&(1<<(i-1)) for _,M,_ in S for i in K)
    name=parent.name+'/'+ref['file']
    a=add(bank,name,S)
    assert a==4 and len(bank)==1592
    assert registered(run,d['shared_seed'],files)==[dict(support_source=name,added=a,points=encode_points(S))]
    counts=Counter()
    h=registered(run,d['initial_gate'],files)
    L,K=verify_gate(h,z['ids'][1:-1],26,g,x[FOCUS][1][26],bank,counts,'common')
    assert K is None and L>g and h['decision']=='infeasible'
    assert d['attempts']==[] and d['new_support_LPs']==d['support_reuses']==0
    modes=('maximum_support','sparse_counterexample')
    assert d['solver_slots_by_mode']==dict.fromkeys(modes,0) and d['strictly_excluded_by_mode']==dict.fromkeys(modes,True)
    assert not d['prediction_supported']
    x[FOCUS][1]=[max(v,L) if i<=26 else v for i,v in enumerate(x[FOCUS][1])]
    cases,stats=allocation_rows(cert,x,BUDGETS,q)
    for m in (*modes,'combined'):
        v=d['ledgers'][m]
        assert registered(run,v['proof'],files)==cases and v['stats']==stats and decode(v['track1_26_lower_exact'])==L
        assert v['per_track_lower_exact']=={n:[exact(row) for row in X] for n,X in x.items()}
    assert stats[0]['original_cases']==92 and stats[0]['unexcluded']==0 and stats[1]['unexcluded']>0
    assert d['certification_count_interval']==[46,50]
    upper=decode(stats[0]['upper_exact_nm'])
    assert upper<q
    data=verify_acquisition_units(root)
    assert data['registered_R39_acquisitions']==18 and data['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    front=run/'verified-count-frontier.json'
    atomic_json(front,dict(R129_result_sha256=RESULT_SHA,R128_frontier_sha256=FRONTIER_SHA,query_exact_nm=d['query_exact_nm'],
        count_interval=[46,50],combined_ledger=d['ledgers']['combined']['proof'],combined_lower_profiles_exact=d['ledgers']['combined']['per_track_lower_exact'],
        allowed_loss_exact=encode_step(T),upper_45_exact_nm=encode_step(upper),prior_feasibility='round-120',scope='two certificate directions only'))
    files[front.name]=digest(front)
    return dict(verification_status='completed',result_sha256=RESULT_SHA,source_archive_sha256=RAW_SHA,
        verification_implementation_sha256=digest(Path(__file__)),proof_files_sha256=files,proof_artifacts=len(files),
        input_artifacts=len(old),original_allocations_replayed=len(cases),cases_by_count=[a['original_cases'] for a in stats],
        unresolved_by_count=[a['unexcluded'] for a in stats],shared_line_points=len(S),updated_masks=a,bank_size=len(bank),
        reused_rows=nr,reused_positions=np,coverage_decisions=counts['common','cover'],branch_nodes=counts['common','branch'],
        active_cuts=len(h['test']['cuts']),count_interval=[46,50],upper_45_nm=float(upper),gap_nm=float(q-upper),
        gate=float(g),track1_min_floor=float(L),strict_sum=float(L+x[FOCUS][0][19]),cap=float(T),
        new_support_LPs=0,unexercised_efficiency_comparison=True,**{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','wall_seconds')},**data)

if __name__=='__main__':
    sys.set_int_max_str_digits(20000)
    a=verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
    atomic_json(Path(sys.argv[3]),a)
    print(json.dumps(a,ensure_ascii=False))
