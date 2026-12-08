"""Verify R94 by integrating unsplit linear intervals and replaying double primitives."""

import argparse
from fractions import Fraction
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


RESULT_SHA='c5ab3dd87e9b823863bfb0bc60f03b1cf4d6e40cb7d990880ef350dc0a1daf95'
ZERO=Fraction(0)
ONE=Fraction(1)
MODELS=('pointwise_envelope','curvature_bounded','shared_track_bow')


def integral(samples,track):
    knots=sorted({ZERO,ONE,*(t for t,_ in samples)})

    def kernel(s):
        return (1-s)*sum(a*t for t,a in samples if t<=s)+s*sum(a*(1-t) for t,a in samples if t>s)

    h=[kernel(t) for t in knots]
    stored=track['kernel_knots']
    assert [(decode(v[:2]),decode(v[2:])) for v in stored]==list(zip(knots,h,strict=True))
    roots=[]
    area=signed=ZERO
    for i,(u,v) in enumerate(zip(h[:-1],h[1:],strict=True)):
        l,r=knots[i:i+2]
        d=r-l
        signed += d*(u+v)/2
        if u*v<0:
            p,q=abs(u),abs(v)
            area += d*(p*p+q*q)/(2*(p+q))
            roots.append(l+d*p/(p+q))
        else:
            area += d*abs(u+v)/2
    assert roots==[decode(v) for v in track['interpolated_zero_crossings']]
    points=sorted(knots+roots)
    segments=[]
    for l,r in zip(points[:-1],points[1:],strict=True):
        v=kernel((l+r)/2)
        segments.append((l,r,1 if v>0 else -1 if v<0 else 0))
    assert [(decode(v[:2]),decode(v[2:4]),v[4]) for v in track['witness_curvature_segments']]==segments

    def double_primitive(t):
        return 4*sum((k*(max(t-a,0)**2-max(t-b,0)**2) for a,b,k in segments),ZERO)

    last=double_primitive(ONE)
    values={t:double_primitive(t)-t*last for t in knots}
    assert values[ZERO]==values[ONE]==0 and all(abs(y)<=4*t*(1-t) for t,y in values.items())
    assert 8*area==-sum(a*values[t] for t,a in samples)
    assert 8*signed==sum(a*4*t*(1-t) for t,a in samples)
    checks={'pointwise_loss_exact':sum(abs(a)*4*t*(1-t) for t,a in samples),
            'curvature_loss_exact':8*area,'quadratic_loss_exact':8*abs(signed),'signed_moment_exact':8*signed}
    assert all(decode(track[k])==v for k,v in checks.items())
    return checks,values,len(roots)


def verify_certificate(A,shared,profile,old,new,refs,threshold):
    assert new['source_certificate_sha256']==old['source_certificate_sha256']
    L=decode(old['nominal_distance_lower_exact_nm'])
    norm=decode(old['direction_l1_exact'])
    assert norm==decode(new['l1_direction_exact']) and L>threshold>0 and norm>0
    assert float(L)==new['nominal_distance_lower_nm']
    col=A.getcol(shared.raw_width-1).toarray().ravel()
    assert not np.any(col[2*len(refs):])
    q=[(decode(r['q_plus']),decode(r['q_minus'])) for r in old['reference_rows']]
    assert all(x<=0 and y<=0 for x,y in q)
    assert refs==[r['index'] for r in old['reference_rows']]
    samples={line:[] for line in TRACKS}
    rho=error=ZERO
    for j,(i,(u,v)) in enumerate(zip(refs,q,strict=True)):
        line,t,f=profile[i]
        a,b=map(rat,col[2*j:2*j+2])
        exact=shared.model.theta_signals[i]
        assert a==-b==rat(float(exact)) and f==decode(old['reference_rows'][j]['profile'])
        e=abs(a-exact)
        assert e==decode(old['reference_rows'][j]['raw_float_theta_delta'])
        rho+=u*a+v*b
        error+=(abs(u)+abs(v))*e
        if line in TRACKS:
            samples[line].append((t,u-v))
    assert decode(old['theta_residual_exact'])==-rho and abs(shared.model.theta_signals[PEAK])==1
    gamma=profile[PEAK][2]
    g,o=gamma*abs(rho)/norm,gamma*error/norm
    assert g==decode(new['additional_theta_loss_exact']) and o==decode(new['additional_outward_rounding_exact'])
    tracks={i:integral(s,new['tracks'][str(i)]) for i,s in samples.items()}
    response=[]
    for i in refs:
        k,t,_=profile[i]
        response.append([i,*encode_step(tracks[k][1][t] if k in TRACKS else ZERO)])
    assert response==new['curvature_witness_per_unit_at_references']
    totals=[sum(rec[0][f'{field}_loss_exact'] for rec in tracks.values())/norm
            for field in ('pointwise','curvature','quadratic')]
    witness=-sum((u-v)*decode(r[1:]) for (u,v),r in zip(q,response,strict=True))/norm
    assert witness==totals[1] and totals[0]>=totals[1]>=totals[2]
    m={}
    for key,c in zip(MODELS,totals,strict=True):
        d=new['models'][key]
        K=c+g+o
        b=decode(d['radius_exact_nm'])
        assert K>0 and L-K*b==threshold and d['radius_nm']==float(b)
        assert c==decode(d['reference_loss_per_nm_exact']) and K==decode(d['total_erosion_per_nm_exact'])
        assert float(K)==d['total_erosion_per_nm']
        if key!='curvature_bounded':
            before=old['models'][key]
            assert K==decode(before['distance_erosion_per_nm_exact']) and b==decode(before['certified_peak_bow_radius_exact_nm'])
        m[key]={'radius_nm':float(b),'radius_exact_nm':encode_step(b),'erosion_per_nm':float(K)}
    return {'models':m,'n_reference_witnesses':len(response),'n_verified_kernel_roots':sum(x[2] for x in tracks.values())}


def verify(run,raw):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).parent
    assert digest(raw)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_reference_curvature_robustness.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and read_json(ck)['cases']==d['cases']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['main_LP_reoptimizations']==0 and d['curvature_multiplier_per_nm']==8
    toy=d['controls']
    a=Fraction(1,4)
    assert decode(toy['opposing']['curvature'])==4*a*(1-2*a)==Fraction(1,2)
    assert decode(toy['opposing']['pointwise'])==8*a*(1-a) and decode(toy['opposing']['quadratic'])==0
    assert all(decode(k)==8*a*(1-a) for k in toy['matched'].values())
    root=run.parent
    p93,p90,p88=(root/f'round-{i}' for i in (93,90,88))
    old=audited_parent(p93,R93_SHA)
    assert d['parent_R93_result_sha256']==R93_SHA and digest(p93/'verification.json')==d['parent_R93_verification_sha256']
    r90=checked_result(p90,R90_SHA)
    shared,A,b,target,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    assert rank95([rat(c)+z for c,z in zip(shared.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])
    assert score<0 and -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==old['first_fold_outer_nm']
    profile,ends=exact_profiles(shared.model.coords)
    path=p90/r90['design_file']
    assert digest(path)==r90['design_sha256']
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    cases={}
    assert [c['design'] for c in d['cases']]==list(layouts)
    for case in d['cases']:
        label=case['design']
        ancestor=next(c for c in old['cases'] if c['design']==label)
        src,p=p93/ancestor['proof'],run/case['kernel_proof']
        assert digest(src)==ancestor['proof_sha256'] and digest(p)==case['kernel_proof_sha256']
        before,now=read_json(src),read_json(p)
        refs=before['original_reference_indices']
        assert refs==layouts[label]==now['original_reference_indices']
        assert len(refs)==case['reference_readouts']==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
        assert now['R93_reference_proof_sha256']==ancestor['proof_sha256']
        keep=np.repeat((ids>=702)|np.isin(ids,refs),2)
        assert [int(i) for i in ids[keep[::2]] if i<702]==refs
        B=A[keep].tocsr()
        nominal=next(c for c in r90['cases'] if c['design']==label)
        assert model_digest(B,b[keep],shared.caps)==nominal['original_row_mask_sha256']
        w0,w1=before['certificates'],now['certificates']
        assert set(w0)==set(w1) and len(w0)==case['fixed_certificates']==2
        metrics={k:verify_certificate(B,shared,profile,w0[k],w1[k],refs,-score) for k in w0}
        radii=[]
        for mode in MODELS:
            win=max(metrics,key=lambda k:decode(metrics[k]['models'][mode]['radius_exact_nm']))
            best=case['robustness_by_model'][mode]
            m=metrics[win]['models'][mode]
            assert best=={'certificate':win,'radius_nm':m['radius_nm'],'radius_exact_nm':m['radius_exact_nm']}
            radii.append(decode(best['radius_exact_nm']))
        lo,mid,hi=radii
        assert lo<mid<hi and case['strictly_between_baselines']
        gain=(mid-lo)/(hi-lo)
        assert gain==decode(case['fraction_of_radius_gain_retained_exact']) and float(gain)==case['fraction_of_radius_gain_retained']
        cases[label]={'kernel_proof_sha256':case['kernel_proof_sha256'],'certificate_checks':metrics,
                      'best':case['robustness_by_model'],'fraction_of_radius_gain_retained':float(gain)}
    units=verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    rows=[w for x in cases.values() for w in x['certificate_checks'].values()]
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','layouts':cases,
            'original_readouts':d['original_readouts'],'target_P95_nm':float(score),'verified_certificates':len(rows),
            'verified_track_kernels':len(rows)*len(TRACKS),'verified_reference_witness_positions':sum(x['n_reference_witnesses'] for x in rows),
            'verified_exact_interior_roots':sum(x['n_verified_kernel_roots'] for x in rows),**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','raw','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    data=verify(a.run,a.raw)
    atomic_json(a.output,data)
    print(json.dumps({'status':data['verification_status'],'witness_positions':data['verified_reference_witness_positions'],
                      'exact_interior_roots':data['verified_exact_interior_roots'],
                      'radii_nm':{k:{n:p['radius_nm'] for n,p in x['best'].items()} for k,x in data['layouts'].items()}}))


if __name__=='__main__':
    main()
