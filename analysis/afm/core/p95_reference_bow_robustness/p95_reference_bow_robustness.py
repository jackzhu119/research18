"""Certify reference error budgets for the two frozen 112-point layouts."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_global_fast_row_rank_support import FastRows
from p95_shared_raw_rank_patterns import NE, model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import dot
from verify_coverage_multiplier_repair import (R90_SHA, RESULT_SHA as R92_SHA, apply_dual, box_penalty,
    frozen_curves, repair)
from verify_exact_segment import decode, encode_step
from verify_nested_coverage_support import R89_SHA
from verify_reference_necessity import weighted_pixels
from verify_sparse_reference_support import RESULT_SHA as R88_SHA, replay_transport


BUDGET = 120.
TRACKS = (0,1)
ANCHORS = tuple(range(696,702))
PEAK = 9
ERROR_MODELS = ('pointwise_envelope','shared_track_bow')


def sign(x):
    return (x>0)-(x<0)


def response_profile(coords):
    along={}
    end_ids=[]
    for line in TRACKS:
        indices=[j for j,(_,_,k) in enumerate(coords) if k==line]
        assert len(indices)==232
        lo,hi=coords[indices[0]][1],coords[indices[-1]][1]
        assert lo<hi
        end_ids.extend((indices[0],indices[-1]))
        for j in indices:
            t=(coords[j][1]-lo)/(hi-lo)
            assert 0<=t<=1
            along[j]=4*t*(1-t)
    for j in ANCHORS:
        along[j]=Fraction(0)
    assert all(along[j]==0 for j in end_ids) and 0<along[PEAK]<=1
    return along,tuple(sorted(end_ids))


def worst_shifts(loads):
    """Exact influence and an extremizing sign for each original reference row pair."""
    per_track={k:sum(v for line,v in loads if line==k) for k in TRACKS}
    assert all(line in TRACKS or v==0 for line,v in loads)
    independent=tuple(-sign(v) for _,v in loads)
    coupled=tuple(-sign(per_track.get(line,0)) for line,_ in loads)
    signals=[v for _,v in loads]
    pointwise=sum(map(abs,signals))
    shared=sum(abs(v) for v in per_track.values())
    assert shared==-min(dot(corner,list(per_track.values())) for corner in product((-1,1),repeat=len(TRACKS)))
    assert -dot(independent,signals)==pointwise>=shared==-dot(coupled,signals)
    return ((pointwise,independent),(shared,coupled)),per_track


def controls():
    f=4*Fraction(1,4)*Fraction(3,4)
    cases={}
    for label,second in (('opposing',-f),('matched',f)):
        v=(f,second)
        (p,s),_=worst_shifts([(0,x) for x in v])
        assert p[0]==-min(dot(c,v) for c in product((-1,1),repeat=2))
        assert s[0]==-min(dot((c,c),v) for c in (-1,1))
        assert p[0]==Fraction(3,2) and s[0]==(0 if label=='opposing' else Fraction(3,2))
        cases[label]={'pointwise_loss':encode_step(p[0]),'shared_loss':encode_step(s[0])}
    assert Fraction(1,2)*(Fraction(1,4)+Fraction(1,8))==Fraction(3,16)
    cases['theta_cap_plus_outward_rounding_loss']=encode_step(Fraction(3,16))
    return cases


def signed_file(f,length):
    ids, q=f['signed_original_full_row_indices'],f['signed_row_weights']
    assert len(ids)==len(q) and np.all(np.diff(ids)>0) and np.all(q<0.) and np.all(np.isfinite(q))
    keep=ids<length
    out=np.zeros(length)
    out[ids[keep]]=q[keep]
    return out


def stage_support(fast,A,b,score,target,allow,stage,path,record=None,mask=None):
    assert digest(path)==stage['certificate_sha256']
    with np.load(path,allow_pickle=False) as old:
        raw=signed_file(old,len(b) if mask is None else len(mask))
        if mask is not None:
            assert not np.any(raw[~mask])
            raw=raw[mask]
        if record is None:
            d=stage['rank_free_support']
            record={**stage['moment_adjusted_support'],'transferred_box_lower_exact_nm':d['box_lower_nm'],
                    'transferred_R65_lower_exact_nm':d['four_point_lower_nm'],'transferred_R81_lower_exact_nm':d['all_fast_lower_nm']}
        replay_transport(fast,A,b,raw,old,stage,target,allow,score,record)
    q=tuple(map(rat,raw))
    L=decode(record['certified_full_fast_distance_lower_exact_nm'])
    w=sum(abs(decode(p)) for _,*p in stage['rank_free_support']['original_direction'])
    return q,L,w


def repaired_supports(parent,d,shared,A,b,fast,target,allow,case90,p90):
    stage=case90['stages'][0]
    assert d['original_direction']==stage['rank_free_support']['original_direction']
    by_col={j:decode(v) for j,*v in d['original_direction']}
    w=tuple(by_col.get(j,Fraction(0)) for j in range(len(target)))
    pivot,norm=dot(w,target),sum(map(abs,w))
    allowance=dot(list(map(abs,w)),allow)/norm
    center,cost=weighted_pixels(shared,w)
    src=p90/stage['certificate']
    assert digest(src)==stage['certificate_sha256']==d['source_R90_certificate_sha256']
    with np.load(src,allow_pickle=False) as old:
        raw=signed_file(old,len(b))
        rows=np.flatnonzero(raw)
        q0=tuple(map(rat,raw[rows]))
        assert len(q0)==d['cuts_used_original_rows']==1242
        residual,_=apply_dual(A,b,cost,rows,q0)
        F,h,off,_,_=frozen_curves(fast,residual,old)
    caps=(NE,)*shared.count+tuple(map(rat,shared.caps[shared.count:]))
    catalog={}
    for case in d['cases']:
        cert=parent/case['certificate']
        assert digest(cert)==case['certificate_sha256']
        with np.load(cert,allow_pickle=False) as z:
            _,refined=repair(q0,z['solver_normalized_increments'])
        r,c=apply_dual(A,b,cost,rows,refined)
        box=center+c-box_penalty(r,caps)
        both=center+c+h+off-box_penalty([u-v for u,v in zip(r,F,strict=True)],caps)
        assert box==decode(case['original_box_direction_lower_exact_nm'])
        assert both==decode(case['fixed_curvature_direction_lower_exact_nm'])
        L=(max(box,both)-pivot)/norm-allowance
        assert L==decode(case['certified_distance_lower_exact_nm'])
        q=[Fraction(0)]*len(b)
        for j,v in zip(rows,refined,strict=True):
            q[j]=v
        catalog[case['method']]=(q,L,norm,case['certificate_sha256'])
    assert len(catalog)==2
    return catalog


def robustness(A,shared,retained_ids,refs,profile,q,L,norm,margin):
    assert len(A.indptr)==len(q)+1 and len(q)==2*len(retained_ids) and all(v<=0 for v in q)
    assert tuple(int(i) for i in retained_ids if i<702)==tuple(refs)
    assert abs(shared.model.theta_signals[PEAK])==1 and PEAK in refs
    theta_col=shared.raw_width-1
    assert shared.columns[shared.model.tilt_index]==theta_col
    stored=A[:,theta_col].toarray().ravel()
    # Only reference rows use the gauge variable. Neither target nor any fast row contains it.
    assert not np.any(stored[2*len(refs):])
    residual=-dot(q,tuple(map(rat,stored)))
    data=[]
    loads=[]
    rounding=Fraction(0)
    for j,i in enumerate(refs):
        line=shared.model.coords[i][2]
        exact=shared.model.theta_signals[i]
        plus,minus=map(rat,stored[2*j:2*j+2])
        assert plus==-minus==rat(float(exact))
        epsilon=abs(plus-exact)
        a,z=q[2*j:2*j+2]
        f=profile[i]
        weight=(a-z)*f
        loads.append((line,weight))
        rounding += -(a+z)*epsilon
        data.append({'index':int(i),'track':int(line),'profile':encode_step(f),
                     'q_plus':encode_step(a),'q_minus':encode_step(z),'raw_float_theta_delta':encode_step(epsilon)})
    gamma=profile[PEAK]
    gauge=gamma*abs(residual)
    guard=gamma*rounding
    ex,series=worst_shifts(loads)
    assert L>margin>0 and norm>0 and gamma>0
    kinds={}
    for model,(distance,extreme) in zip(ERROR_MODELS,ex,strict=True):
        coefficient=(distance+gauge+guard)/norm
        delta_q=sum((q[2*j]-q[2*j+1])*profile[i]*u for j,(i,u) in enumerate(zip(refs,extreme,strict=True)))
        assert delta_q==-distance
        assert (delta_q-gauge-guard)/norm==-coefficient
        if coefficient:
            radius=(L-margin)/coefficient
            assert L+radius*(delta_q-gauge-guard)/norm==margin
        else:
            radius=None
        kinds[model]={'reference_influence_loss_exact':encode_step(distance/norm),
                      'extra_theta_box_loss_exact':encode_step(gauge/norm),
                      'outward_rounding_loss_exact':encode_step(guard/norm),
                      'distance_erosion_per_nm_exact':encode_step(coefficient),'distance_erosion_per_nm':float(coefficient),
                      'certified_peak_bow_radius_exact_nm':None if radius is None else encode_step(radius),
                      'certified_peak_bow_radius_nm':None if radius is None else float(radius),
                      'worst_reference_error_signs':list(extreme)}
    return {'direction_l1_exact':encode_step(norm),'nominal_distance_lower_exact_nm':encode_step(L),'nominal_distance_lower_nm':float(L),
            'theta_residual_exact':encode_step(residual),'theta_cap_growth_per_nm_exact':encode_step(gamma),
            'track_bow_influence_exact':{str(k):encode_step(v/norm) for k,v in series.items()},'models':kinds,'reference_rows':data}


def best_radius(catalog,model):
    values={k:r['models'][model]['certified_peak_bow_radius_exact_nm'] for k,r in catalog.items()}
    name=max(values,key=lambda k:(values[k] is None,0 if values[k] is None else decode(values[k])))
    room=values[name]
    return {'certificate':name,'certified_peak_bow_radius_exact_nm':room,
            'certified_peak_bow_radius_nm':None if room is None else float(decode(room))}


def run(parent,d,output,head):
    root=parent.parent
    p88,p89,p90=(root/f'round-{j}' for j in (88,89,90))
    old89=checked_result(p89,R89_SHA)
    old90=checked_result(p90,R90_SHA)
    v90=json.loads((p90/'verification.json').read_text())
    note90=json.loads((p90/'archive_receipt.json').read_text())
    assert v90['result_sha256']==note90['result_sha256']==R90_SHA
    assert note90['verification_sha256']==digest(p90/'verification.json')
    shared,A,b,target,_,_,score,allow,refs,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==old90['parent_224_raw_system_sha256']
    margin=-score
    assert margin>0 and score==decode(d['original_target_P95_exact_nm'])
    profile,ends=response_profile(shared.model.coords)
    assert list(ends)==old90['pinned_original_track_endpoints'] and PEAK==old90['pinned_original_peak_index']
    nominal=p90/old90['design_file']
    assert digest(nominal)==old90['design_sha256']
    with np.load(nominal,allow_pickle=False) as masks:
        np.testing.assert_array_equal(refs,masks['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,masks['original_constraint_input_indices'])
        layouts={k:masks[k].copy() for k in ('restricted_dual_support','nested_equal_coverage')}
    fast=FastRows(shared)
    checkpoint=output/'checkpoint.json'
    head.update(pinned_reference_endpoints=list(ends),pinned_theta_readout=PEAK,anchors_unchanged=list(ANCHORS),
                target_P95_exact_nm=encode_step(score),sign_margin_nm=float(margin),reference_readouts_per_layout=112,
                anchored_theta_response_per_nm_exact=encode_step(profile[PEAK]))
    for label,ref in layouts.items():
        assert len(ref)==112 and set((*ends,PEAK,*ANCHORS))<=set(ref.tolist())
        keep=(ids>=702)|np.isin(ids,ref)
        row_mask=np.repeat(keep,2)
        B,r=A[row_mask].tocsr(),b[row_mask]
        design=next(c for c in old90['cases'] if c['design']==label)
        assert model_digest(B,r,shared.caps)==design['original_row_mask_sha256']
        if label=='restricted_dual_support':
            a=old89['cases'][-1]
            t=design['stages'][0]
            prev=stage_support(fast,B,r,score,target,allow,a,p89/a['certificate'],design['transported_certificate'],row_mask)
            fit=stage_support(fast,B,r,score,target,allow,t,p90/t['certificate'])
            candidates={'R89_transported':(*prev,a['certificate_sha256']),'R90_reoptimized':(*fit,t['certificate_sha256'])}
        else:
            assert model_digest(B,r,shared.caps)==d['original_system_sha256']
            candidates=repaired_supports(parent,d,shared,B,r,fast,target,allow,design,p90)
        full={}
        for name,(q,L,norm,digest_) in candidates.items():
            full[name]={**robustness(B,shared,ids[keep],ref,profile,q,L,norm,margin),'source_certificate_sha256':digest_}
        snapshot=output/f'{label}-bow-replay.json'
        atomic_json(snapshot,{'original_reference_indices':ref.tolist(),'certificates':full})
        winning={key:best_radius(full,key) for key in ERROR_MODELS}
        after,before=(winning[x]['certified_peak_bow_radius_exact_nm'] for x in ('shared_track_bow','pointwise_envelope'))
        assert after is None or (before is not None and decode(after)>=decode(before))
        head['cases'].append({'design':label,'reference_readouts':len(ref),'certificates_evaluated':len(full),
                              'proof':snapshot.name,'proof_sha256':digest(snapshot),'robustness_by_error_model':winning,
                              'shared_model_improves_certification':before is not None and (after is None or decode(after)>decode(before))})
        atomic_json(checkpoint,{**head,'stage':'design_complete'})
        print(json.dumps({'design':label,'robustness_by_error_model':winning}),flush=True)


def main():
    start=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    parent,output=args.parent,args.output
    d=checked_result(parent,R92_SHA)
    v=parent/'verification.json'
    proof=json.loads(v.read_text())
    receipt=json.loads((parent/'archive_receipt.json').read_text())
    assert proof['result_sha256']==receipt['result_sha256']==R92_SHA and receipt['verification_sha256']==digest(v)
    assert proof['new_certified_designs']==['nested_equal_coverage'] and d['coverage_excludes_frozen_open_ball']
    src=Path(__file__).with_name('protocol.md')
    (output/'protocol.md').write_bytes(src.read_bytes())
    header={'parent_R92_result_sha256':R92_SHA,'parent_R92_verification_sha256':digest(v),'program_sha256':digest(Path(__file__)),
            'protocol_sha256':digest(src),'theory_sha256':digest(src.with_name('theory.md')),'raw_data_sha256':d['raw_data_sha256'],
            'original_readouts':d['original_readouts'],'first_fold_outer_nm':d['first_fold_outer_nm'],
            'registered_R39_acquisitions':proof['registered_R39_acquisitions'],'prior_R55_replay_ids':proof['prior_R55_replay_ids'],
            'new_real_acquisitions':0,'main_LP_reoptimizations':0,'total_budget_seconds':BUDGET,'controls':controls(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**header,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET-(time.monotonic()-start)))
    try:
        run(parent,d,output,header)
        state='completed'
    except TimeoutError:
        state='budget_exhausted'
        header=json.loads(ck.read_text())
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**header,'certification_status':state,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
