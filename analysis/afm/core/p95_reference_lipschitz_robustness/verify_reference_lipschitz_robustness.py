"""Check R95 with horizontal convex-hull extrusion and exact adverse values."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (ANCHORS, PEAK, R88_SHA, R90_SHA, RAW_SHA, TRACKS,
    audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA)
from verify_reference_curvature_robustness import RESULT_SHA as R94_SHA


RESULT_SHA='488f43d744a8c125688526cec5e3ae91c3ef37f50a5ef57b1e2099d860cbbfaa'
ZERO=Fraction(0)
ONE=Fraction(1)
MODELS=('pointwise_envelope','adjacent_slope_bounded','curvature_bounded','shared_track_bow')


def envelope(poly,d,cap,w):
    points={}
    for x,y in poly:
        for z in (x-d,x+d):
            points[z]=max(points.get(z,y),y)
    hull=[]
    for x,y in sorted(points.items()):
        while len(hull)>=2:
            a,b=hull[-2]
            c,e=hull[-1]
            if (e-b)*(x-c)>(y-e)*(c-a):
                break
            hull.pop()
        hull.append((x,y))
    lo,hi=max(hull[0][0],-cap),min(hull[-1][0],cap)
    assert lo<=hi

    def edge(x):
        for (a,u),(b,v) in zip(hull[:-1],hull[1:],strict=True):
            if a<=x<=b:
                return ((b-x)*u+(x-a)*v)/(b-a)
        assert len(hull)==1 and hull[0][0]==x
        return hull[0][1]

    clipped=[(lo,edge(lo))]+[(x,y) for x,y in hull if lo<x<hi]
    if hi>lo:
        clipped.append((hi,edge(hi)))
    return [(x,y+w*x) for x,y in clipped]


def chain(entries):
    by_time={ZERO:ZERO,ONE:ZERO}
    for t,v in entries:
        by_time[t]=by_time.get(t,ZERO)+v
    points=sorted(by_time)
    states=[[(ZERO,ZERO)]]
    for a,b in zip(points[:-1],points[1:],strict=True):
        states.append(envelope(states[-1],4*(b-a),4*b*(1-b),by_time[b]))
    assert len(states[-1])==1 and states[-1][0][0]==0
    blob=[[[*encode_step(a),*encode_step(b)] for a,b in row] for row in states]
    return states[-1][0][1],[len(row) for row in states],sha256(json.dumps(blob,separators=(',',':')).encode()).hexdigest()


def verify_certificate(A,geometry,profiles,refs,r93,r94,r95,margin):
    assert r95['source_certificate_sha256']==r94['source_certificate_sha256']==r93['source_certificate_sha256']
    norm=decode(r93['direction_l1_exact'])
    assert norm==decode(r94['l1_direction_exact'])==decode(r95['l1_direction_exact'])>0
    L=decode(r93['nominal_distance_lower_exact_nm'])
    assert L==decode(r95['nominal_distance_lower_exact_nm']) and float(L)==r94['nominal_distance_lower_nm']
    assert L>margin>0
    col=A.getcol(A.shape[1]-1).toarray().ravel()
    assert not np.any(col[2*len(refs):])
    assert refs==[row['index'] for row in r93['reference_rows']]
    assert refs==[row[0] for row in r95['adverse_reference_error_per_nm']]
    q=[(decode(rr['q_plus']),decode(rr['q_minus'])) for rr in r93['reference_rows']]
    u=[decode(rr[1:]) for rr in r95['adverse_reference_error_per_nm']]
    inside={k:[] for k in TRACKS}
    h0=rho=rounding=ZERO
    for j,(i,(a,b),y) in enumerate(zip(refs,q,u,strict=True)):
        line,t,pointcap=profiles[i]
        theta=rat(col[2*j])
        assert theta==-rat(col[2*j+1])==rat(float(geometry.theta_signals[i]))
        eps=abs(theta-geometry.theta_signals[i])
        assert eps==decode(r93['reference_rows'][j]['raw_float_theta_delta'])
        assert abs(y)<=pointcap and a<=0 and b<=0
        rho+=(a-b)*theta
        rounding-=(a+b)*eps
        h0+=abs(a-b)*pointcap
        if line in TRACKS:
            inside[line].append((t,a-b,y))
        else:
            assert i in ANCHORS and y==0
    assert -rho==decode(r93['theta_residual_exact'])
    gamma=profiles[PEAK][2]
    assert gamma==decode(r93['theta_cap_growth_per_nm_exact']) and abs(geometry.theta_signals[PEAK])==1
    g,h=gamma*abs(rho)/norm,gamma*rounding/norm
    assert g==decode(r95['theta_box_extra_exact'])==decode(r94['additional_theta_loss_exact'])
    assert h==decode(r95['outward_rounding_extra_exact'])==decode(r94['additional_outward_rounding_exact'])
    opt=edges=0
    for line,z in inside.items():
        order=sorted(z)
        assert order[0][0]==0 and order[-1][0]==1 and order[0][2]==order[-1][2]==0
        assert all(a<b and abs(v-u0)<=4*(b-a) for (a,_,u0),(b,_,v) in zip(order[:-1],order[1:],strict=True))
        edges+=len(order)-1
        mag,sizes,dag=chain((t,v) for t,v,_ in order)
        stored=r95['tracks'][str(line)]
        assert len(sizes)==len(order)==stored['original_timepoints']
        assert sizes==stored['frontier_points'] and dag==stored['exact_frontier_sha256']
        assert -sum(a*y for _,a,y in order)==mag==decode(stored['optimal_loss_exact'])
        opt+=mag
    assert opt==-sum((a-b)*y for (a,b),y in zip(q,u,strict=True))
    checks={'pointwise_envelope':h0/norm,'adjacent_slope_bounded':opt/norm,
            **{key:decode(r94['models'][key]['reference_loss_per_nm_exact']) for key in MODELS[2:]}}
    assert list(checks.values())==sorted(checks.values(),reverse=True)
    out={}
    for model,loss in checks.items():
        z=r95['models'][model]
        K=g+h+loss
        assert K>0 and K==decode(z['total_erosion_per_nm_exact']) and decode(z['loss_per_nm_exact'])==loss
        beta=decode(z['radius_exact_nm'])
        assert L-beta*K==margin and float(beta)==z['radius_nm']
        if model!='adjacent_slope_bounded':
            assert beta==decode(r94['models'][model]['radius_exact_nm'])
        out[model]={'radius_nm':float(beta),'radius_exact_nm':encode_step(beta),'erosion_per_nm':float(K)}
    return {'models':out,'witness_positions':len(refs),'edges_replayed':edges}


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).parent
    assert digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_reference_lipschitz_robustness.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and read_json(ck)['cases']==d['cases']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['main_LP_reoptimizations']==0 and d['adjacent_slope_multiplier_per_nm']==4
    t=Fraction(3,8)
    for sign,label in ((-1,'opposing'),(1,'matched')):
        v0=15*ONE/8
        value,*_=chain([(t,ONE),(1-t,sign*ONE)])
        assert value==(1 if sign==-1 else v0)
        expected=[v0,value,4*t*(1-2*t) if sign==-1 else v0,ZERO if sign==-1 else v0]
        assert list(map(decode,d['controls'][label].values()))==expected
    root=run.parent
    p94,p93,p90,p88=(root/f'round-{i}' for i in (94,93,90,88))
    r94,r93=audited_parent(p94,R94_SHA),audited_parent(p93,R93_SHA)
    assert d['parent_R94_result_sha256']==R94_SHA and digest(p94/'verification.json')==d['parent_R94_verification_sha256']
    r90=checked_result(p90,R90_SHA)
    shared,A,b,target,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    assert rank95([rat(c)+z for c,z in zip(shared.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])
    assert score<0 and -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==r94['first_fold_outer_nm']
    profile,ends=exact_profiles(shared.model.coords)
    file=p90/r90['design_file']
    assert digest(file)==r90['design_sha256']
    with np.load(file,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['original_224_reference_indices'],pool)
        np.testing.assert_array_equal(z['original_constraint_input_indices'],ids)
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    out={}
    assert [c['design'] for c in d['cases']]==list(layouts)
    for case in d['cases']:
        label=case['design']
        x,y=(next(c for c in old['cases'] if c['design']==label) for old in (r93,r94))
        a,b0,c=p93/x['proof'],p94/y['kernel_proof'],run/case['chain_proof']
        assert (digest(a),digest(b0),digest(c))==(x['proof_sha256'],y['kernel_proof_sha256'],case['chain_proof_sha256'])
        q,k,chain_proof=map(read_json,(a,b0,c))
        refs=layouts[label]
        assert all(j['original_reference_indices']==refs for j in (q,k,chain_proof))
        assert chain_proof['R94_kernel_proof_sha256']==y['kernel_proof_sha256']
        assert len(refs)==case['reference_readouts']==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
        keep=np.repeat((ids>=702)|np.isin(ids,refs),2)
        assert [int(i) for i in ids[keep[::2]] if i<702]==refs
        raw_rows=A[keep].tocsr()
        model=next(c0 for c0 in r90['cases'] if c0['design']==label)
        assert model_digest(raw_rows,b[keep],shared.caps)==model['original_row_mask_sha256']
        q,k,chain_proof=(j['certificates'] for j in (q,k,chain_proof))
        assert set(q)==set(k)==set(chain_proof) and len(q)==case['fixed_certificates']==2
        certs={j:verify_certificate(raw_rows,shared.model,profile,refs,q[j],k[j],chain_proof[j],-score) for j in q}
        betas=[]
        for key in MODELS:
            name=max(certs,key=lambda j:decode(certs[j]['models'][key]['radius_exact_nm']))
            r=certs[name]['models'][key]
            current=case['robustness_by_model'][key]
            assert current=={'certificate':name,'radius_nm':r['radius_nm'],'radius_exact_nm':r['radius_exact_nm']}
            if key!='adjacent_slope_bounded':
                assert current==y['robustness_by_model'][key]
            betas.append(decode(current['radius_exact_nm']))
        low,mid,high,_=betas
        assert low<mid<high and case['strictly_between_point_and_curvature']
        gain=(mid-low)/(high-low)
        assert gain==decode(case['fraction_of_curvature_gain_retained_exact']) and float(gain)==case['fraction_of_curvature_gain_retained']
        out[label]={'chain_proof_sha256':case['chain_proof_sha256'],'certificates':certs,'best':case['robustness_by_model'],
                    'fraction_of_curvature_gain_retained':float(gain)}
    units=verify_acquisition_units(root)
    assert d['registered_R39_acquisitions']==units['registered_R39_acquisitions']==18
    assert d['prior_R55_replay_ids']==units['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    proofs=[p for v in out.values() for p in v['certificates'].values()]
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed',
            'layouts':out,'target_P95_nm':float(score),'original_readouts':d['original_readouts'],'verified_certificates':len(proofs),
            'verified_track_frontiers':len(proofs)*len(TRACKS),'verified_positions':sum(p['witness_positions'] for p in proofs),
            'verified_adjacent_edges':sum(p['edges_replayed'] for p in proofs),**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    out=verify(a.run,a.raw)
    atomic_json(a.output,out)
    print(json.dumps({'status':out['verification_status'],'frontiers':out['verified_track_frontiers'],
                      'positions':out['verified_positions'],'edges':out['verified_adjacent_edges'],
                      'radii_nm':{k:{n:p['radius_nm'] for n,p in v['best'].items()} for k,v in out['layouts'].items()}}))


if __name__=='__main__':
    main()
