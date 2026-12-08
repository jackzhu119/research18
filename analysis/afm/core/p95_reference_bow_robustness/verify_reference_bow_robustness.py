"""Replay R93 signatures, uncertainty losses, and threshold crossings from original rows."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_shared_raw_rank_patterns import N, NE, model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot, rank95
from verify_coverage_multiplier_repair import (apply_dual, box_penalty, frozen_curves,
    repair, RESULT_SHA as R92_SHA)
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_nested_coverage_support import RESULT_SHA as R90_SHA, R89_SHA
from verify_reference_necessity import weighted_pixels
from verify_sparse_reference_support import RESULT_SHA as R88_SHA, replay_transport


RESULT_SHA='b5392e426c415182b35426c2a946f6916b28af680b8581e53525440dc4cc2701'
RAW_SHA='0059afb1bb9c61377918903fe5847ce3f4cccf4cfead521de56ad3235899ff88'
TRACKS=(0,1)
ANCHORS=tuple(range(696,702))
PEAK=9
MODELS=('pointwise_envelope','shared_track_bow')


def read_json(path):
    return json.loads(path.read_text())


def audited_parent(path,sha):
    out=checked_result(path,sha)
    v=path/'verification.json'
    seal=read_json(path/'archive_receipt.json')
    assert read_json(v)['result_sha256']==seal['result_sha256']==sha
    assert digest(v)==seal['verification_sha256']
    return out


def exact_profiles(coords):
    profiles={}
    endpoints=[]
    for k in TRACKS:
        line=[(i,y) for i,(_,y,g) in enumerate(coords) if g==k]
        assert len(line)==232
        a,b=line[0][1],line[-1][1]
        assert b>a
        endpoints.extend((line[0][0],line[-1][0]))
        for i,y in line:
            t=(y-a)/(b-a)
            h=1-(2*t-1)**2
            assert 0<=h<=1
            profiles[i]=(k,t,h)
    for i in ANCHORS:
        profiles[i]=(coords[i][2],None,Fraction(0))
    assert sorted(endpoints)==[0,1,693,694]
    assert profiles[PEAK][2]==Fraction(304,5929)
    return profiles,sorted(endpoints)


def support_file(path,stage,m):
    assert digest(path)==stage['certificate_sha256']
    with np.load(path,allow_pickle=False) as z:
        index,weight=z['signed_original_full_row_indices'],z['signed_row_weights']
        assert len(index)==len(weight) and np.all(np.diff(index)>0)
        assert np.all(np.isfinite(weight)) and np.all(weight<0)
        valid=index<m
        q=np.zeros(m)
        q[index[valid]]=weight[valid]
    return q


def stage_support(fast,A,b,target,allow,score,stage,path,q,support):
    terms=stage['rank_free_support']
    with np.load(path,allow_pickle=False) as z:
        replay_transport(fast,A,b,q,z,stage,target,allow,score,support)
    radius=decode(support['certified_full_fast_distance_lower_exact_nm'])
    norm=decode(terms['norm_l1'])
    assert radius>-score and norm>0
    return tuple(map(rat,q)),radius,norm,digest(path)


def load_cover(root,shared,A,b,fast,target,allow,old90,old92):
    from_round=root/'round-90'
    case=next(c for c in old90['cases'] if c['design']=='nested_equal_coverage')
    step=case['stages'][0]
    source=from_round/step['certificate']
    assert step['certificate_sha256']==old92['source_R90_certificate_sha256']
    q0=support_file(source,step,len(b))
    rows=np.flatnonzero(q0)
    q=tuple(map(rat,q0[rows]))
    assert len(q)==1242 and old92['original_direction']==step['rank_free_support']['original_direction']
    bands={j:decode(v) for j,*v in old92['original_direction']}
    w=[bands.get(j,Fraction(0)) for j in range(len(target))]
    norm=sum(map(abs,w))
    base,g=weighted_pixels(shared,w)
    r0,_=apply_dual(A,b,g,rows,q)
    with np.load(source,allow_pickle=False) as z:
        f,shift,off,_,_=frozen_curves(fast,r0,z)
    caps=(NE,)*shared.count+tuple(map(rat,shared.caps[shared.count:]))
    out={}
    for c in old92['cases']:
        proof=root/'round-92'/c['certificate']
        assert digest(proof)==c['certificate_sha256']
        with np.load(proof,allow_pickle=False) as z:
            _,q_new=repair(q,z['solver_normalized_increments'])
        r,v=apply_dual(A,b,g,rows,q_new)
        box=base+v-box_penalty(r,caps)
        curved=base+v+shift+off-box_penalty([x-y for x,y in zip(r,f,strict=True)],caps)
        assert box==decode(c['original_box_direction_lower_exact_nm'])
        assert curved==decode(c['fixed_curvature_direction_lower_exact_nm'])
        L=(max(box,curved)-dot(w,target)-dot(list(map(abs,w)),allow))/norm
        assert L==decode(c['certified_distance_lower_exact_nm'])
        by_row=dict(zip(rows,q_new,strict=True))
        out[c['method']]=(tuple(by_row.get(j,Fraction(0)) for j in range(len(b))),L,norm,digest(proof))
    return out


def validate_certificate(entry,A,shared,refs,profile,margin,source):
    q,L,norm,sha=source
    assert entry['source_certificate_sha256']==sha and entry['nominal_distance_lower_nm']==float(L)
    assert decode(entry['nominal_distance_lower_exact_nm'])==L
    assert decode(entry['direction_l1_exact'])==norm>0 and all(v<=0 for v in q)
    gamma=profile[PEAK][2]
    assert gamma==decode(entry['theta_cap_growth_per_nm_exact'])
    col=A.getcol(shared.raw_width-1).toarray().reshape(-1)
    assert len(col)==len(q) and not np.any(col[2*len(refs):])
    charge=-sum(a*rat(c) for a,c in zip(q,col,strict=True) if a)
    assert charge==decode(entry['theta_residual_exact'])
    eps=Fraction(0)
    weights,lines=[],[]
    assert [r['index'] for r in entry['reference_rows']]==refs.tolist()
    for j,row in enumerate(entry['reference_rows']):
        i=row['index']
        k,_,h=profile[i]
        assert k==row['track'] and decode(row['profile'])==h
        q1,q2=q[2*j:2*j+2]
        assert decode(row['q_plus'])==q1 and decode(row['q_minus'])==q2
        a=rat(col[2*j]); z=rat(col[2*j+1])
        expected=shared.model.theta_signals[i]
        assert a==-z and a==rat(float(expected))
        err=abs(a-expected)
        assert err==decode(row['raw_float_theta_delta'])
        eps+=(abs(q1)+abs(q2))*err
        weights.append((q1-q2)*h)
        lines.append(k)
    moments=[sum(v for k,v in zip(lines,weights,strict=True) if k==line) for line in TRACKS]
    assert [v/norm for v in moments]==[decode(entry['track_bow_influence_exact'][str(k)]) for k in TRACKS]
    corner_loss=-min(dot(v,moments) for v in product((-1,1),repeat=2))
    point_loss=sum(map(abs,weights))
    assert point_loss>=corner_loss
    results={}
    assert list(entry['models'])==list(MODELS)
    for key,load in zip(MODELS,(point_loss,corner_loss),strict=True):
        o=entry['models'][key]
        signs=o['worst_reference_error_signs']
        assert all(a in (-1,0,1) for a in signs) and dot(signs,weights)==-load
        if key==MODELS[1]:
            assert all(len({a for j,a in zip(lines,signs,strict=True) if j==k})==1 for k in TRACKS)
        assert decode(o['reference_influence_loss_exact'])==load/norm
        assert decode(o['extra_theta_box_loss_exact'])==gamma*abs(charge)/norm
        assert decode(o['outward_rounding_loss_exact'])==gamma*eps/norm
        K=(load+gamma*(abs(charge)+eps))/norm
        assert K>0 and K==decode(o['distance_erosion_per_nm_exact']) and float(K)==o['distance_erosion_per_nm']
        x=decode(o['certified_peak_bow_radius_exact_nm'])
        assert L-K*x==margin and x>0 and float(x)==o['certified_peak_bow_radius_nm']
        results[key]={'radius_nm':float(x),'radius_exact_nm':encode_step(x),'erosion_per_nm':float(K),
                      'gauge_loss_per_nm':float(gamma*(abs(charge)+eps)/norm)}
    return results


def verify(run,raw):
    root=run.parent
    d=checked_result(run,RESULT_SHA)
    code=Path(__file__).parent
    assert digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(code/'p95_reference_bow_robustness.py')==d['program_sha256']
    assert digest(code/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(code/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and read_json(ck)['cases']==d['cases']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['main_LP_reoptimizations']==0
    toy=d['controls']
    for k,x in (('opposing',0),('matched',Fraction(3,2))):
        assert decode(toy[k]['shared_loss'])==x and decode(toy[k]['pointwise_loss'])==Fraction(3,2)
    assert decode(toy['theta_cap_plus_outward_rounding_loss'])==Fraction(3,16)
    p90,p92=root/'round-90',root/'round-92'
    d90,d92=audited_parent(p90,R90_SHA),audited_parent(p92,R92_SHA)
    assert d['parent_R92_result_sha256']==R92_SHA and digest(p92/'verification.json')==d['parent_R92_verification_sha256']
    p88,p89=root/'round-88',root/'round-89'
    d89=checked_result(p89,R89_SHA)
    shared,A,b,target,_,_,score,allow,rows,idx,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert score==rank95([rat(x)+v for x,v in zip(shared.center,target,strict=True)])==decode(d['target_P95_exact_nm'])
    assert -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==d92['first_fold_outer_nm']
    assert model_digest(A,b,shared.caps)==d90['parent_224_raw_system_sha256']
    profiles,endpoints=exact_profiles(shared.model.coords)
    assert endpoints==d['pinned_reference_endpoints']==d90['pinned_original_track_endpoints']
    assert d['pinned_theta_readout']==PEAK and abs(shared.model.theta_signals[PEAK])==1
    assert d['anchors_unchanged']==list(ANCHORS) and decode(d['anchored_theta_response_per_nm_exact'])==profiles[PEAK][2]
    table=p90/d90['design_file']
    assert digest(table)==d90['design_sha256']
    with np.load(table,allow_pickle=False) as saved:
        np.testing.assert_array_equal(rows,saved['original_224_reference_indices'])
        np.testing.assert_array_equal(idx,saved['original_constraint_input_indices'])
        layouts={k:saved[k].copy() for k in ('restricted_dual_support','nested_equal_coverage')}
    fast=FastRows(shared)
    verified={}
    assert [c['design'] for c in d['cases']]==list(layouts)
    for c in d['cases']:
        label=c['design']; ref=layouts[label]
        ptr=run/c['proof']
        assert digest(ptr)==c['proof_sha256']
        out=read_json(ptr)
        assert out['original_reference_indices']==ref.tolist()
        assert len(ref)==c['reference_readouts']==d['reference_readouts_per_layout']==112
        assert set((*endpoints,*ANCHORS,PEAK))<=set(ref.tolist())
        assert [sum(profiles[i][0]==k for i in ref) for k in TRACKS]==[55,51]
        mask=np.repeat((idx>=702)|np.isin(idx,ref),2)
        B,r=A[mask].tocsr(),b[mask]
        design=next(v for v in d90['cases'] if v['design']==label)
        assert model_digest(B,r,shared.caps)==design['original_row_mask_sha256']
        if label=='restricted_dual_support':
            a,t=d89['cases'][-1],design['stages'][0]
            q=support_file(p89/a['certificate'],a,len(b))
            assert not np.any(q[~mask])
            v=t['rank_free_support']
            s={**t['moment_adjusted_support'],'transferred_box_lower_exact_nm':v['box_lower_nm'],
               'transferred_R65_lower_exact_nm':v['four_point_lower_nm'],'transferred_R81_lower_exact_nm':v['all_fast_lower_nm']}
            nominal={'R89_transported': stage_support(fast,B,r,target,allow,score,a,p89/a['certificate'],q[mask],design['transported_certificate']),
                     'R90_reoptimized': stage_support(fast,B,r,target,allow,score,t,p90/t['certificate'],support_file(p90/t['certificate'],t,len(r)),s)}
        else:
            nominal=load_cover(root,shared,B,r,fast,target,allow,d90,d92)
        assert set(nominal)==set(out['certificates']) and len(nominal)==c['certificates_evaluated']==2
        checks={k:validate_certificate(out['certificates'][k],B,shared,ref,profiles,-score,v) for k,v in nominal.items()}
        for mode in MODELS:
            winner=max(checks,key=lambda k:decode(checks[k][mode]['radius_exact_nm']))
            verdict=c['robustness_by_error_model'][mode]
            assert verdict['certificate']==winner
            assert verdict['certified_peak_bow_radius_exact_nm']==checks[winner][mode]['radius_exact_nm']
            assert verdict['certified_peak_bow_radius_nm']==checks[winner][mode]['radius_nm']
        assert c['shared_model_improves_certification']==(c['robustness_by_error_model'][MODELS[1]]['certified_peak_bow_radius_nm']>
                                                         c['robustness_by_error_model'][MODELS[0]]['certified_peak_bow_radius_nm'])
        verified[label]={'proof_sha256':c['proof_sha256'],'nominal_replays':len(checks),'sensitivity_replays':2*len(checks),
                         'certificates':checks,'best':c['robustness_by_error_model']}
    group=verify_acquisition_units(root)
    assert d['registered_R39_acquisitions']==group['registered_R39_acquisitions']==18
    assert d['prior_R55_replay_ids']==group['prior_R55_replay_ids'] and d['new_real_acquisitions']==group['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'original_readouts':d['original_readouts'],'target_P95_nm':float(score),'layouts':verified,
            'nominal_dual_replays':4,'exact_fast_axis_rows':4*N,'structural_sensitivity_replays':8,
            'anchor_and_endpoint_indices':sorted((*endpoints,*ANCHORS)), 'theta_growth_per_nm_exact':encode_step(profiles[PEAK][2]),**group}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','raw','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    result=verify(a.run,a.raw)
    atomic_json(a.output,result)
    print(json.dumps({'status':result['verification_status'],'nominal_dual_replays':result['nominal_dual_replays'],
                      'signed_sensitivity_replays':result['structural_sensitivity_replays'],
                      'winning_radii_nm':{k:{m:v['certified_peak_bow_radius_nm'] for m,v in row['best'].items()}
                                          for k,row in result['layouts'].items()}}))


if __name__=='__main__':
    main()
