"""Verify R96 through signed slope recurrences and unsplit absolute areas."""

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
from verify_reference_curvature_robustness import RESULT_SHA as R94_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


RESULT_SHA='37f13cef0835d03cd0cd0cc71a18283f1900303b4ba8a755150893962c39a909'
ZERO=Fraction(0)
ONE=Fraction(1)
MODELS=('pointwise_envelope','adjacent_slope_bounded','chord_bounded','curvature_bounded','shared_track_bow')


def verify_track(observations,stored,continuous):
    rows=sorted(observations)
    t,w,y=map(list,zip(*rows,strict=True))
    assert t[0]==0 and t[-1]==1 and y[0]==y[-1]==0
    h=[b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(x>0 for x in h)
    assert all(abs(v)<=4*s*(1-s) for s,v in zip(t,y,strict=True))
    centroid=sum((a*(1-s) for s,a in zip(t,w,strict=True)),ZERO)
    K=[centroid*x-sum((a*max(x-s,0) for s,a in zip(t,w,strict=True)),ZERO) for x in t]
    assert K[0]==K[-1]==0
    knot_receipt=[[*encode_step(s),*encode_step(k)] for s,k in zip(t,K,strict=True)]
    assert knot_receipt==stored['original_kernel_knots']==continuous['kernel_knots']
    slope=[(b-a)/d for a,b,d in zip(y[:-1],y[1:],h,strict=True)]
    assert all(abs(v)<=4 for v in slope)
    jumps=[b-a for a,b in zip(slope[:-1],slope[1:],strict=True)]
    for i,q in enumerate(jumps,1):
        a,b=h[i-1:i+1]
        assert abs(y[i]-(b*y[i-1]+a*y[i+1])/(a+b))<=4*a*b
        k=K[i]
        s=(1 if k>0 else -1 if k<0 else 0)
        assert q==4*(a+b)*s
    shift=-sum((q*(1-t[i]) for i,q in enumerate(jumps,1)),ZERO)
    assert [shift*x+sum((q*max(x-t[i],0) for i,q in enumerate(jumps,1)),ZERO) for x in t]==y
    assert [[*encode_step(t[i]),*encode_step(q)] for i,q in enumerate(jumps,1)]==stored['witness_slope_jumps']
    assert len(jumps)==stored['triples']
    chord=area=moment=ZERO
    gaps=[]
    for j,(a,b) in enumerate(zip(K[:-1],K[1:],strict=True)):
        d=h[j]
        T=4*d*(abs(a)+abs(b))
        if a*b<0:
            p,q=abs(a),abs(b)
            I=4*d*(p*p+q*q)/(p+q)
            assert T-I==8*d*p*q/(p+q)
            gaps.append({'a_exact':encode_step(t[j]),'b_exact':encode_step(t[j+1]),'excess_exact':encode_step(T-I)})
        else:
            I=T
        chord+=T
        area+=I
        moment+=4*d*(a+b)
    assert gaps==stored['strict_interior_crossings']
    assert len(gaps)==len(continuous['interpolated_zero_crossings'])
    assert chord==-sum((a*v for a,v in zip(w,y,strict=True)),ZERO)
    assert chord==sum((K[i]*q for i,q in enumerate(jumps,1)),ZERO)
    assert chord-area==sum(decode(x['excess_exact']) for x in gaps)
    expected={'chord_loss_exact':chord,'continuous_curvature_loss_exact':area,'constant_curvature_loss_exact':abs(moment),
              'signed_quadratic_moment_exact':moment,'excess_loss_exact':chord-area}
    assert all(decode(stored[k])==v for k,v in expected.items())
    assert area==decode(continuous['curvature_loss_exact']) and abs(moment)==decode(continuous['quadratic_loss_exact'])
    return chord,area,abs(moment),len(jumps),len(slope),len(gaps)


def replay(A,geometry,profile,refs,raw,old94,old95,result,tau):
    assert result['source_certificate_sha256']==raw['source_certificate_sha256']==old95['source_certificate_sha256']
    norm=decode(raw['direction_l1_exact'])
    L=decode(raw['nominal_distance_lower_exact_nm'])
    assert norm==decode(result['l1_direction_exact'])==decode(old95['l1_direction_exact'])>0
    assert L==decode(result['nominal_distance_lower_exact_nm'])==decode(old95['nominal_distance_lower_exact_nm'])>tau>0
    assert len(refs)==112 and refs==[r['index'] for r in raw['reference_rows']]==[r[0] for r in result['adverse_reference_error_per_nm']]
    y=[decode(r[1:]) for r in result['adverse_reference_error_per_nm']]
    theta=A.getcol(A.shape[1]-1).toarray().reshape(-1)
    assert not np.any(theta[2*len(refs):])
    by_track={k:[] for k in TRACKS}
    rho=rounding=point=ZERO
    for j,(i,r,v) in enumerate(zip(refs,raw['reference_rows'],y,strict=True)):
        line,t,f=profile[i]
        p,m=decode(r['q_plus']),decode(r['q_minus'])
        assert p<=0 and m<=0 and abs(v)<=f and f==decode(r['profile']) and line==r['track']
        exact=geometry.theta_signals[i]
        a,b=map(rat,theta[2*j:2*j+2])
        assert a==-b==rat(float(exact))
        e=abs(a-exact)
        assert e==decode(r['raw_float_theta_delta'])
        rho+=(p-m)*a
        rounding+=(abs(p)+abs(m))*e
        point+=abs(p-m)*f
        if line in TRACKS:
            by_track[line].append((t,p-m,v))
        else:
            assert i in ANCHORS and v==0
    assert -rho==decode(raw['theta_residual_exact']) and abs(geometry.theta_signals[PEAK])==1
    gamma=profile[PEAK][2]
    g,h=gamma*abs(rho)/norm,gamma*rounding/norm
    assert g==decode(result['theta_expansion_loss_exact'])==decode(old95['theta_box_extra_exact'])
    assert h==decode(result['outward_rounding_loss_exact'])==decode(old95['outward_rounding_extra_exact'])
    rows=[verify_track(v,result['tracks'][str(k)],old94['tracks'][str(k)]) for k,v in by_track.items()]
    C,D,B,n,edges,roots=map(sum,zip(*rows,strict=True))
    excess=(C-D)/norm
    assert excess==decode(result['chord_excess_erosion_per_nm_exact']) and float(excess)==result['chord_excess_erosion_per_nm']
    adj=decode(old95['models']['adjacent_slope_bounded']['loss_per_nm_exact'])
    losses=(point/norm,adj,C/norm,D/norm,B/norm)
    assert list(losses)==sorted(losses,reverse=True)
    checked={}
    for name,loss in zip(MODELS,losses,strict=True):
        r=result['models'][name]
        K=loss+g+h
        beta=decode(r['radius_exact_nm'])
        assert loss==decode(r['loss_per_nm_exact']) and K==decode(r['total_erosion_per_nm_exact'])>0
        assert L-beta*K==tau and float(beta)==r['radius_nm']
        if name!='chord_bounded':
            assert r==old95['models'][name]
        checked[name]={'radius_exact_nm':encode_step(beta),'radius_nm':float(beta),'erosion_per_nm':float(K)}
    return {'models':checked,'triples_checked':n,'edges_checked':edges,'crossings_checked':roots,
            'positions_checked':len(y),'erosion_excess_per_nm':float(excess)}


def verify(run,archive):
    r=checked_result(run,RESULT_SHA)
    program=Path(__file__).parent
    assert digest(archive)==r['raw_data_sha256']==RAW_SHA
    assert digest(program/'p95_reference_chord_robustness.py')==r['program_sha256']
    assert digest(program/'protocol.md')==digest(run/'protocol.md')==r['protocol_sha256']
    assert digest(program/'theory.md')==r['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==r['checkpoint_sha256'] and read_json(ck)['cases']==r['cases']
    assert r['certification_status']=='completed' and 0<r['elapsed_seconds']<=r['total_budget_seconds']==120.
    assert r['main_LP_reoptimizations']==0 and r['chord_bound_factor']==4
    small=[Fraction(15,8),ONE,Fraction(15,32),Fraction(3,8),ZERO]
    assert list(map(decode,r['controls']['opposing'].values()))==small
    assert list(map(decode,r['controls']['matched'].values()))==[small[0]]*5
    assert small[2]==2*4*Fraction(3,8)*Fraction(1,4)/(1+Fraction(3,5))
    root=run.parent
    p95,p94,p93,p90,p88=(root/f'round-{i}' for i in (95,94,93,90,88))
    d95,d94,d93=(audited_parent(p,sha) for p,sha in zip((p95,p94,p93),(R95_SHA,R94_SHA,R93_SHA),strict=True))
    assert r['parent_R95_result_sha256']==R95_SHA and r['parent_R95_verification_sha256']==digest(p95/'verification.json')
    d90=checked_result(p90,R90_SHA)
    shared,A,b,target,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==d90['parent_224_raw_system_sha256']
    assert rank95([rat(v)+z for v,z in zip(shared.center,target,strict=True)])==score==decode(r['target_P95_exact_nm'])
    assert -float(score)==r['sign_margin_nm'] and r['first_fold_outer_nm']==d95['first_fold_outer_nm']
    profile,ends=exact_profiles(shared.model.coords)
    table=p90/d90['design_file']
    assert digest(table)==d90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        designs={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    assert [x['design'] for x in r['cases']]==list(designs)
    out={}
    for x in r['cases']:
        label=x['design']
        h95,h94,h93,h90=(next(j for j in d['cases'] if j['design']==label) for d in (d95,d94,d93,d90))
        paths=(p93/h93['proof'],p94/h94['kernel_proof'],p95/h95['chain_proof'],run/x['chord_proof'])
        seals=(h93['proof_sha256'],h94['kernel_proof_sha256'],h95['chain_proof_sha256'],x['chord_proof_sha256'])
        assert tuple(map(digest,paths))==seals
        a,c,s,o=map(read_json,paths)
        refs=designs[label]
        assert all(z['original_reference_indices']==refs for z in (a,c,s,o)) and len(refs)==x['reference_readouts']==112
        assert set((*ends,*ANCHORS,PEAK))<=set(refs)
        keep=np.repeat((ids>=702)|np.isin(ids,refs),2)
        assert [int(i) for i in ids[keep[::2]] if i<702]==refs
        B=A[keep].tocsr()
        assert model_digest(B,b[keep],shared.caps)==h90['original_row_mask_sha256']
        assert o['source_R95_chain_proof_sha256']==h95['chain_proof_sha256']
        raw,curved,slope,chord=(k['certificates'] for k in (a,c,s,o))
        assert set(raw)==set(curved)==set(slope)==set(chord) and len(raw)==x['fixed_certificates']==2
        verified={k:replay(B,shared.model,profile,refs,raw[k],curved[k],slope[k],chord[k],-score) for k in raw}
        for key in MODELS:
            winner=max(verified,key=lambda q:decode(verified[q]['models'][key]['radius_exact_nm']))
            w=verified[winner]['models'][key]
            record=x['robustness_by_model'][key]
            assert record=={'certificate':winner,'radius_exact_nm':w['radius_exact_nm'],'radius_nm':w['radius_nm']}
            if key!='chord_bounded':
                assert record==h95['robustness_by_model'][key]
        a,d,c=(decode(x['robustness_by_model'][k]['radius_exact_nm']) for k in MODELS[1:4])
        assert a<d<c and x['strictly_between_slope_and_curvature']
        gain=(d-a)/(c-a)
        assert gain==decode(x['fraction_of_curvature_gain_over_slope_recovered_exact'])
        assert float(gain)==x['fraction_of_curvature_gain_over_slope_recovered']
        out[label]={'chord_proof_sha256':x['chord_proof_sha256'],'certificates':verified,'best':x['robustness_by_model'],
                    'gain_over_slope_recovered':float(gain)}
    units=verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==r['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==r['prior_R55_replay_ids'] and units['new_real_acquisitions']==r['new_real_acquisitions']==0
    assert r['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    rows=[c for v in out.values() for c in v['certificates'].values()]
    return {'result_sha256':RESULT_SHA,'program_sha256':r['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':r['protocol_sha256'],'theory_sha256':r['theory_sha256'],'checkpoint_sha256':r['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','layouts':out,
            'target_P95_nm':float(score),'original_readouts':r['original_readouts'],'verified_certificates':len(rows),
            **{k:sum(c[k] for c in rows) for k in ('positions_checked','triples_checked','edges_checked','crossings_checked')},**units}


def main():
    sys.set_int_max_str_digits(20000)
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    data=verify(a.run,a.archive)
    atomic_json(a.output,data)
    print(json.dumps({'status':data['verification_status'],'positions':data['positions_checked'],'triples':data['triples_checked'],
                      'edges':data['edges_checked'],'crossings':data['crossings_checked'],
                      'layouts':{k:{'chord_radius_nm':v['best']['chord_bounded']['radius_nm'],
                                    'gain_recovered':v['gain_over_slope_recovered']} for k,v in data['layouts'].items()}}))


if __name__=='__main__':
    main()
