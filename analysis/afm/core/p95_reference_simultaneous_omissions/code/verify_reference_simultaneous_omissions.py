"""Replay R107's fixed-cardinality witnesses on the archived rational AFM rows."""

import argparse
from fractions import Fraction
from heapq import nlargest, nsmallest
from itertools import combinations
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_reference_pooled_budget import original_design
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import ANCHORS, RAW_SHA, audited_parent, read_json
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_shared_pair_witnesses import RESULT_SHA as R106_SHA, source_tracks


RESULT_SHA = '175df443d8816245f443b28713fc2ec1a9389b7110a3a6e1ed099ae107a35e46'
MODES = ('positive_row_envelope','fixed_count_signed_envelope')
ZERO, ONE = Fraction(0), Fraction(1)


def values(v):
    return [sg*x for x in (*v,*(b-a for a,b in zip(v[:-1],v[1:],strict=True))) for sg in (1,-1)]


def jumps(v,h):
    d = [(b-a)/s for a,b,s in zip(v[:-1],v[1:],h,strict=True)]
    return [b-a for a,b in zip(d[:-1],d[1:],strict=True)]


def reconstruct_line(t, ids, w, u, archive):
    h = [b-a for a,b in zip(t[:-1], t[1:], strict=True)]
    caps = [4*x*(1-x) for x in t]+[4*x for x in h]
    rhs = [p for c in caps for p in (c,c)]
    z = values(u)
    slack = [b-a for b,a in zip(rhs,z,strict=True)]
    curvature = [4*(a+b) for a,b in zip(h[:-1],h[1:],strict=True)]
    g = [[min(x,s)-x*s for x in t] for s in t[1:-1]]
    k = [sum(a*b for a,b in zip(w,v,strict=True)) for v in g]
    initial = jumps(u,h)
    assert u[0]==u[-1]==0 and all(x>0 for x in h) and min(slack)>=0
    assert initial==[c*((a>0)-(a<0)) for a,c in zip(k,curvature,strict=True)]
    base = -sum(a*b for a,b in zip(w,u,strict=True))
    assert base==sum(abs(a)*c for a,c in zip(k,curvature,strict=True))
    df, gain = [], []
    for j,(center,sign,hvec) in enumerate(zip(ids[1:-1],k,g,strict=True)):
        s = ((sign<0)-(sign>0))
        d = [s*x for x in hvec]
        m = min((a/b for a,b in zip(slack,values(d),strict=True) if b>0),default=ZERO)
        v = [m*x for x in d]
        c = m*abs(sign)
        if archive is not None:
            rec = archive[str(center)]
            assert ids[j:j+3]==rec['adjacent_reference_indices']
            assert [sign,m,c]==[decode(rec[f]) for f in ('kernel_value_exact','release_step_exact','loss_increment_exact')]
        assert v[0]==v[-1]==0 and c==-sum(x*y for x,y in zip(w,v,strict=True))
        assert all(vv==0 or i==j for i,vv in enumerate(jumps(v,h)))
        assert all(a<=b for a,b in zip(values(v),slack,strict=True))
        df.append(v)
        gain.append(c)
    rows = list(zip(zip(*(values(x) for x in df),strict=True),slack,strict=True))
    return {'ids':ids,'caps':rhs,'rows':rows,'gain':gain,'perturbations':df,'u':u,'h':h,'w':w,'base':base,
            'chord_limits':curvature}


def controls(saved):
    c = (1,1,-1,-1)
    maxima = {str(p):encode_step(Fraction(max(sum(c[j] for j in case) for case in combinations(range(4),p)))) for p in (1,2,3)}
    assert maxima==saved['top_sum_exact_by_omitted_count']
    a, b = [Fraction(1,2),Fraction(1,2),ONE,ONE],[ONE]*4
    # Positive envelope limits a0+a1 to 1, so the smallest three sum to at most 2.
    # In the signed envelope all four unit amplitudes meet every three-element row.
    assert sum(a[:2])==sum(nlargest(3,c))==1 and max(a[2:])==1
    assert [sum(nsmallest(3,x)) for x in (a,b)]==list(map(decode,saved['cancellation_gain_exact']))==[2,3]
    assert decode(saved['exact_shrink_for_positive_box'])==Fraction(1,2)
    m = reconstruct_line([ZERO,Fraction(3,8),Fraction(5,8),ONE],list(range(4)),[ZERO,ONE,-ONE,ZERO],
                         [ZERO,-Fraction(15,64),Fraction(15,64),ZERO],None)
    assert m['base']==Fraction(15,32) and m['gain']==[Fraction(9,32)]*2
    assert min(m['gain'])==decode(saved['original_chord_toy_gain_exact'])
    assert m['base']+min(m['gain'])==decode(saved['original_chord_toy_total_exact'])==Fraction(3,4)


def reconstruct_sources(run,d,r106,r105):
    # Restore the original P95 ordering, 112-row mask, angle correction and prior track bounds.
    _, frozen = source_tracks(r106,run.parent/'round-105',run.parent)
    context = {'target_P95_exact_nm':d['target_P95_exact_nm']}
    raw,_,chord,profile = original_design(run.parent/'round-105',context)
    for f in ('source_proof_sha256_93_95_96_97','original_reference_indices'):
        assert d[f]==r106[f]==context[f]
    old = run.parent/'round-97'
    r97 = audited_parent(old,R97_SHA)
    item = next(v for v in r97['cases'] if v['design']=='restricted_dual_support')
    path = old/item['omission_proof']
    h = digest(path)
    assert h==item['omission_proof_sha256'] and d['R97_release_certificate']=={'file':path.name,'sha256':h,'result_sha256':R97_SHA}
    cuts = read_json(path)
    assert cuts['original_reference_indices']==d['original_reference_indices']
    all_tracks = {}
    for name, f in frozen.items():
        c = chord['certificates'][name]
        coordinates = c['adverse_reference_error_per_nm']
        refs = raw['certificates'][name]['reference_rows']
        regions = {0:[],1:[]}
        for original,a,row in zip(d['original_reference_indices'],coordinates,refs,strict=True):
            assert original==a[0]==row['index']
            i,t,cap = profile[original]
            assert i==row['track'] and cap==decode(row['profile'])
            u = decode(a[1:])
            if i in regions:
                regions[i].append((t,original,decode(row['q_plus'])-decode(row['q_minus']),u))
            else:
                assert original in ANCHORS and u==0
        all_tracks[name] = {}
        for i,line in regions.items():
            t,ids,w,u = map(list,zip(*sorted(line),strict=True))
            m = reconstruct_line(t,ids,w,u,cuts['certificates'][name]['single_omissions'])
            assert m['base']==decode(c['tracks'][str(i)]['chord_loss_exact'])
            cases = r106['graph_proofs'][name]['shared_directions']
            if i==0:
                assert (t,ids,w,u)==(f['t'],f['ids'],f['w'],f['base'])
                q = run.parent/'round-106'/cases['file']
                assert digest(q)==cases['sha256']
                m['lower'] = [decode(x['lower_exact']) for x in read_json(q)['profile']]
            else:
                m['lower'] = f['lower1']
            m['upper'] = list(map(decode,r105['certificates'][name]['tracks'][str(i)]['upper_exact']))
            assert all(m['base']<=lo<=hi for lo,hi in zip(m['lower'],m['upper'],strict=True))
            all_tracks[name][i] = m
    return frozen,all_tracks


def original_maximum(row,x,p,signed):
    z = [a*b for a,b in zip(row,x,strict=True)]
    return sum(nlargest(p,z) if signed else [v for v in z if v>0],ZERO)


def verify_amplitudes(meta,m,k,signed):
    gain, rows = m['gain'],m['rows']
    n = len(gain)
    count = n-k
    active = []
    for row,b in rows:
        p = [v if v>0 else ZERO for v in row]
        if sum(nlargest(count,p) if signed else p)>b:
            active.append(row)
    extra_vars = len(active)*(n+1) if signed else 0
    base_nnz = 2*n+sum(g!=0 for g in gain)
    diagnostics = meta['solver']
    assert diagnostics['active_signed_rows']==len(active)
    assert diagnostics['shape']==[n+(extra_vars if signed else len(active)),2*n+1+extra_vars]
    if signed:
        nnz = base_nnz+sum(3*n+1+sum(z!=0 for z in a) for a in active)
    else:
        nnz = base_nnz+sum(sum(z>0 for z in a) for a in active)
    assert diagnostics['nonzeros']==nnz and diagnostics['status'] in (0,1)
    absent = meta['original_trial_exact'] is None
    assert (diagnostics['status']==1)==absent and (diagnostics['numerical_gain'] is None)==absent
    raw = [ZERO]*n if absent else list(map(decode,meta['original_trial_exact']))
    trial = [sorted((ZERO,x,ONE))[1] for x in raw]
    original = [original_maximum(r,trial,count,signed) for r,_ in rows]
    ratios = [cap/impact for (_,cap),impact in zip(rows,original,strict=True) if cap<impact]
    shrink = min([ONE,*ratios])
    clipped = [a*shrink for a in trial]
    info = meta['witness']
    assert info['clipped_trial_exact']==list(map(encode_step,trial))
    assert shrink==decode(info['scale_exact']) and info['feasible_coefficients_exact']==list(map(encode_step,clipped))
    remain = [cap-original_maximum(r,clipped,count,signed) for r,cap in rows]
    assert min(remain)==decode(info['minimum_signed_row_slack_exact'])>=0
    gains = [a*b for a,b in zip(clipped,gain,strict=True)]
    worst = nsmallest(count,range(n),key=lambda j:(gains[j],j))
    assert worst==info['minimum_gain_omitted_local_indices']
    y = [a+sum(clipped[j]*m['perturbations'][j][i] for j in worst) for i,a in enumerate(m['u'])]
    assert y[0]==y[-1]==0 and all(a<=b for a,b in zip(values(y),m['caps'],strict=True))
    changed = jumps(y,m['h'])
    initial = jumps(m['u'],m['h'])
    assert all(a==b and abs(a)<=c for j,(a,b,c) in enumerate(zip(changed,initial,m['chord_limits'],strict=True)) if j not in worst)
    increase = -sum(a*b for a,b in zip(m['w'],y,strict=True))-m['base']
    assert increase==sum(gains[j] for j in worst)==decode(info['minimum_gain_exact'])
    return increase,shrink


def replay_slots(d,run,r106,tracks,proofs):
    query_plan = run/d['query_plan']['file']
    assert query_plan.name=='query-plan.json' and digest(query_plan)==d['query_plan']['sha256']
    proofs[query_plan.name]=digest(query_plan)
    plan = read_json(query_plan)
    mid = decode(d['midpoint_radius_exact_nm'])
    prior = r106['comparison']['shared_directions']['bounds']
    query = sorted((row for row in prior if decode(row['upper_exact_nm'])>mid),
                   key=lambda row:(-decode(row['upper_exact_nm']),row['certificate'],row['allocation'][0]))
    slots = [[q['certificate'],i,k] for q in query for i,k in enumerate(q['allocation'])]
    assert plan=={'R106_result_sha256':R106_SHA,'midpoint_radius_exact_nm':d['midpoint_radius_exact_nm'],
                  'cases':query,'trajectory_slots':slots,'methods':list(MODES)}
    assert len(query)==35 and len(slots)==d['query_plan']['trajectory_slots']==70
    L = {method:{n:{i:list(s['lower']) for i,s in a.items()} for n,a in tracks.items()} for method in MODES}
    stats = {m:{'optimal':0,'limit':0,'rescaled':0,'original_rows_replayed':0} for m in MODES}
    improvement, deficit = [],{m:[] for m in MODES}
    for j,((n,i,k),ref) in enumerate(zip(slots,d['solved_slots'],strict=True),1):
        file = run/ref['file']
        assert digest(file)==ref['sha256'] and file.name==f'bundle-{j:02d}-proof.json'
        proofs[file.name]=ref['sha256']
        z,m = read_json(file),tracks[n][i]
        assert [z['query'],z['certificate'],z['track'],z['quota']]==[ref['query'],ref['certificate'],ref['track'],ref['quota']]==[j,n,i,k]
        assert z['omitted_count']==len(m['gain'])-k and z['original_reference_indices']==m['ids']
        assert decode(z['base_full_support_exact'])==m['base']
        values_at = []
        for t,mode in enumerate(MODES):
            saved=z['methods'][mode]
            v,s=verify_amplitudes(saved,m,k,bool(t))
            status=saved['solver']['status']
            assert status==ref['statuses'][t]
            stats[mode]['limit']+=int(status==1)
            stats[mode]['optimal']+=int(status==0)
            stats[mode]['rescaled']+=int(s<1)
            stats[mode]['original_rows_replayed']+=len(m['rows'])
            values_at.append(m['base']+v)
            adopted=max(values_at)
            assert adopted==decode(saved['floor_candidate_exact'])
            deficit[mode].append(m['lower'][k]-adopted)
            for quota in range(k+1):
                L[mode][n][i][quota]=max(L[mode][n][i][quota],adopted)
                assert L[mode][n][i][quota]<=m['upper'][quota]
        improvement.append(values_at[1]-values_at[0])
    assert d['all_track_lower_profiles_exact']=={method:{n:{str(i):list(map(encode_step,x)) for i,x in a.items()}
                                               for n,a in z.items()} for method,z in L.items()}
    assert set(proofs)-{query_plan.name}=={x.name for x in run.glob('bundle-*-proof.json')}
    return L, stats, {'raw_signed_candidate_gains':sum(x>0 for x in improvement),
                      'largest_raw_signed_candidate_gain':float(max(improvement)),
                      'smallest_floor_deficit_by_method':{mode:float(min(x)) for mode,x in deficit.items()}}


def replay_radii(d,r106,cert,tracks,lower):
    table = r106['comparison']['shared_directions']
    target = decode(d['midpoint_radius_exact_nm'])
    comparison={}
    for m,V in lower.items():
        rows=[]
        for n,a in cert.items():
            for k in range(2,52):
                j=51-k
                L=V[n][0][k]+V[n][1][j]
                H=tracks[n][0]['upper'][k]+tracks[n][1]['upper'][j]
                assert 0<L<=H
                x,y=(a['margin']/(a['extra']+p/a['norm']) for p in (H,L))
                rows.append({'certificate':n,'allocation':[k,j],'lower_exact_nm':encode_step(x),'upper_exact_nm':encode_step(y),
                             'lower_nm':float(x),'upper_nm':float(y)})
        st=d['comparison'][m]
        assert st['bounds']==rows==table['bounds'] and len(rows)==100
        low,top=[decode(r) for r in st['pooled_interval_exact_nm']]
        assert st['pooled_interval_exact_nm']==table['pooled_interval_exact_nm'] and st['pooled_interval_nm']==list(map(float,(low,top)))
        assert low==max(decode(r['lower_exact_nm']) for r in rows)
        p=max(rows,key=lambda r:decode(r['upper_exact_nm']))
        assert top==decode(p['upper_exact_nm']) and st['worst_upper']==p
        pending=[a for a in rows if decode(a['upper_exact_nm'])>target]
        assert st['unexcluded_combinations']==len(pending)==35
        assert st['unexcluded_splits']==len({tuple(r['allocation']) for r in pending})==19
        assert st['midpoint_is_upper']==(top<=target)==False
        comparison[m]={'allocations_checked':50,'strictly_improved_vs_R106':0,'unexcluded_combinations':len(pending),
                       'unexcluded_splits':19,'pooled_interval_exact_nm':st['pooled_interval_exact_nm'],
                       'pooled_interval_nm':st['pooled_interval_nm'],'worst_case':[p['certificate'],p['allocation']]}
    assert not d['strict_global_upper_improvement']
    return comparison


def verify(run,archive):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).resolve().parent
    p106,p105=[run.parent/f'round-{j}' for j in (106,105)]
    r106,r105=audited_parent(p106,R106_SHA),audited_parent(p105,R105_SHA)
    s,job=[read_json(run/n) for n in ('status.json','job.json')]
    assert s['pid']==11083 and s['identity']=='7558097' and s['return_code']==0
    assert s['program']==job['program']==str(core/'p95_reference_simultaneous_omissions.py') and job['args']==[str(p106)]
    assert digest(Path(s['program']))==d['program_sha256'] and digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(run/'protocol.md')==digest(core/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    assert digest(p106/'verification.json')==d['R106_verification_sha256']
    assert d['R106_result_sha256']==R106_SHA and d['analysis_status']=='completed'
    cp=run/'checkpoint.json'
    independent=('wall_seconds','analysis_status','checkpoint_sha256','strict_global_upper_improvement','comparison_LPs_completed')
    assert digest(cp)==d['checkpoint_sha256'] and read_json(cp)=={**{k:v for k,v in d.items() if k not in independent},'stage':'completed_propagation'}
    assert 0<d['wall_seconds']<=d['total_seconds']==120 and d['per_comparison_LP_seconds']==.5 and d['reserved_proof_seconds']==15
    assert len(d['solved_slots'])==70 and d['comparison_LPs_completed']==140 and d['total_chord_budget']==51
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    assert d['original_readouts']==r106['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    for field in ('target_P95_exact_nm','midpoint_radius_exact_nm','first_fold_outer_nm'):
        assert d[field]==r106[field]
    controls(d['controls'])
    cert,tracks=reconstruct_sources(run,d,r106,r105)
    proofs={}
    L,stats,diagnostics=replay_slots(d,run,r106,tracks,proofs)
    comparison=replay_radii(d,r106,cert,tracks,L)
    units=verify_acquisition_units(run.parent)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    shapes={n:{i:[len(x['rows']),len(x['gain'])] for i,x in m.items()} for n,m in tracks.items()}
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_files_replayed':len(proofs),
            'trajectory_slots_replayed':len(d['solved_slots']),'comparison_LPs_replayed':d['comparison_LPs_completed'],
            'matrix_coefficient_shapes':shapes,'slot_diagnostics':stats,'gain_diagnostics':diagnostics,'comparison':comparison,**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    result=verify(a.run.resolve(),a.archive)
    atomic_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
