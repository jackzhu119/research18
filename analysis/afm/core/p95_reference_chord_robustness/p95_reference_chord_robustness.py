"""Certify AFM reference tolerance when only original three-point chords are bounded."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_curvature_robustness import green
from p95_shared_raw_rank_patterns import model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (ANCHORS, PEAK, R88_SHA, R90_SHA, TRACKS, audited_parent,
    exact_profiles, read_json, RESULT_SHA as R93_SHA)
from verify_reference_curvature_robustness import RESULT_SHA as R94_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


ZERO=Fraction(0)
ONE=Fraction(1)
TOTAL_BUDGET=120.
MODELS=('pointwise_envelope','adjacent_slope_bounded','chord_bounded','curvature_bounded','shared_track_bow')


def three_point_support(entries):
    weights={ZERO:ZERO,ONE:ZERO}
    for t,w in entries:
        assert 0<=t<=1
        weights[t]=weights.get(t,ZERO)+w
    t=sorted(weights)
    K=[sum((w*green(x,y) for y,w in weights.items()),ZERO) for x in t]
    assert K[0]==K[-1]==0
    jump={}
    for i in range(1,len(t)-1):
        q=K[i]
        jump[t[i]]=4*(t[i+1]-t[i-1])*(int(q>0)-int(q<0))
    u={x:-sum((q*green(x,y) for y,q in jump.items()),ZERO) for x in t}
    loss=sum((jump[t[i]]*K[i] for i in range(1,len(t)-1)),ZERO)
    assert loss==-sum(w*u[x] for x,w in weights.items()) and loss>=0
    assert u[ZERO]==u[ONE]==0 and all(abs(u[x])<=4*x*(1-x) for x in t)
    slopes=[(u[b]-u[a])/(b-a) for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(abs(s)<=4 for s in slopes)
    for i,(a,b,c) in enumerate(zip(t[:-2],t[1:-1],t[2:],strict=True)):
        h,k=b-a,c-b
        assert slopes[i+1]-slopes[i]==jump[b]
        assert abs(u[b]-(k*u[a]+h*u[c])/(h+k))<=4*h*k
    trap=signed=excess=ZERO
    crossings=[]
    for (a,b),(p,q) in zip(zip(t[:-1],t[1:],strict=True),zip(K[:-1],K[1:],strict=True),strict=True):
        h=b-a
        trap+=4*h*(abs(p)+abs(q))
        signed+=4*h*(p+q)
        if p*q<0:
            term=8*h*abs(p*q)/(abs(p)+abs(q))
            crossings.append({'a_exact':encode_step(a),'b_exact':encode_step(b),'excess_exact':encode_step(term)})
            excess+=term
    assert trap==loss and loss>=excess>=0 and loss-excess>=abs(signed)
    return u,{'chord_loss_exact':encode_step(loss),'continuous_curvature_loss_exact':encode_step(loss-excess),
              'constant_curvature_loss_exact':encode_step(abs(signed)),'signed_quadratic_moment_exact':encode_step(signed),
              'excess_loss_exact':encode_step(excess),'triples':len(jump),
              'original_kernel_knots':[[*encode_step(x),*encode_step(k)] for x,k in zip(t,K,strict=True)],
              'witness_slope_jumps':[[*encode_step(x),*encode_step(k)] for x,k in jump.items()],
              'strict_interior_crossings':crossings}


def controls():
    a,b=Fraction(3,8),Fraction(5,8)
    out={}
    for name,sign,slope in (('opposing',-ONE,ONE),('matched',ONE,Fraction(15,8))):
        w=[(a,ONE),(b,sign)]
        u,r=three_point_support(w)
        maximum=Fraction(15,32) if sign<0 else Fraction(15,8)
        assert decode(r['chord_loss_exact'])==maximum
        assert u[a]==(-Fraction(15,64) if sign<0 else -Fraction(15,16))
        assert -sum(v*u[t] for t,v in w)==maximum
        values=(Fraction(15,8),slope,maximum,decode(r['continuous_curvature_loss_exact']),
                decode(r['constant_curvature_loss_exact']))
        assert values[-2:]==((Fraction(3,8),ZERO) if sign<0 else (Fraction(15,8),)*2)
        out[name]={k:encode_step(v) for k,v in zip(MODELS,values,strict=True)}
    return out


def evaluate(A,shared,profile,refs,origin,curves,slopes,threshold):
    L=decode(origin['nominal_distance_lower_exact_nm'])
    norm=decode(origin['direction_l1_exact'])
    assert L==decode(slopes['nominal_distance_lower_exact_nm']) and L>threshold>0
    assert norm==decode(curves['l1_direction_exact'])==decode(slopes['l1_direction_exact'])>0
    assert refs==[r['index'] for r in origin['reference_rows']]
    theta=A.getcol(shared.raw_width-1).toarray().ravel()
    assert not np.any(theta[2*len(refs):])
    groups={k:[] for k in TRACKS}
    rho=error=pointwise=ZERO
    weights=[]
    for j,row in enumerate(origin['reference_rows']):
        i=row['index']
        line,t,f=profile[i]
        q1,q2=decode(row['q_plus']),decode(row['q_minus'])
        assert q1<=0 and q2<=0 and line==row['track'] and f==decode(row['profile'])
        p=shared.model.theta_signals[i]
        s=rat(theta[2*j])
        assert s==-rat(theta[2*j+1])==rat(float(p))
        e=abs(s-p)
        assert e==decode(row['raw_float_theta_delta'])
        w=q1-q2
        rho+=w*s
        error-=(q1+q2)*e
        pointwise+=abs(w)*f
        weights.append(w)
        if line in TRACKS:
            groups[line].append((t,w))
        else:
            assert i in ANCHORS and f==0
    gamma=profile[PEAK][2]
    assert gamma==decode(origin['theta_cap_growth_per_nm_exact'])
    assert -rho==decode(origin['theta_residual_exact']) and abs(shared.model.theta_signals[PEAK])==1
    g,h=gamma*abs(rho)/norm,gamma*error/norm
    assert g==decode(slopes['theta_box_extra_exact']) and h==decode(slopes['outward_rounding_extra_exact'])
    by_track={line:three_point_support(values) for line,values in groups.items()}
    for k,(_,r) in by_track.items():
        inherited=curves['tracks'][str(k)]
        assert r['original_kernel_knots']==inherited['kernel_knots']
        assert len(r['strict_interior_crossings'])==len(inherited['interpolated_zero_crossings'])
        assert r['continuous_curvature_loss_exact']==inherited['curvature_loss_exact']
        assert r['constant_curvature_loss_exact']==inherited['quadratic_loss_exact']
    continuous=sum(decode(r['continuous_curvature_loss_exact']) for _,r in by_track.values())/norm
    quadratic=sum(decode(r['constant_curvature_loss_exact']) for _,r in by_track.values())/norm
    chord=sum(decode(r['chord_loss_exact']) for _,r in by_track.values())/norm
    excess=sum(decode(r['excess_loss_exact']) for _,r in by_track.values())/norm
    assert chord-continuous==excess
    y=[]
    for i in refs:
        line,t,f=profile[i]
        v=by_track[line][0][t] if line in TRACKS else ZERO
        assert abs(v)<=f
        y.append(v)
    assert chord==-sum(a*b for a,b in zip(weights,y,strict=True))/norm
    slope=decode(slopes['models']['adjacent_slope_bounded']['loss_per_nm_exact'])
    erosions=(pointwise/norm,slope,chord,continuous,quadratic)
    assert list(erosions)==sorted(erosions,reverse=True)
    out={}
    for label,loss in zip(MODELS,erosions,strict=True):
        K=loss+g+h
        assert K>0
        beta=(L-threshold)/K
        assert L-K*beta==threshold
        if label!='chord_bounded':
            prev=slopes['models'][label]
            assert loss==decode(prev['loss_per_nm_exact']) and K==decode(prev['total_erosion_per_nm_exact'])
            assert beta==decode(prev['radius_exact_nm'])
        out[label]={'loss_per_nm_exact':encode_step(loss),'total_erosion_per_nm_exact':encode_step(K),
                    'radius_exact_nm':encode_step(beta),'radius_nm':float(beta)}
    return {'source_certificate_sha256':origin['source_certificate_sha256'],'l1_direction_exact':encode_step(norm),
            'nominal_distance_lower_exact_nm':encode_step(L),'theta_expansion_loss_exact':encode_step(g),
            'outward_rounding_loss_exact':encode_step(h),'chord_excess_erosion_per_nm_exact':encode_step(excess),
            'chord_excess_erosion_per_nm':float(excess),'models':out,
            'adverse_reference_error_per_nm':[[i,*encode_step(v)] for i,v in zip(refs,y,strict=True)],
            'tracks':{str(k):r for k,(_,r) in by_track.items()}}


def run(parent,data,output,header):
    root=parent.parent
    p88,p90,p93,p94=(root/f'round-{i}' for i in (88,90,93,94))
    r90=checked_result(p90,R90_SHA)
    r93,r94=audited_parent(p93,R93_SHA),audited_parent(p94,R94_SHA)
    shared,A,b,_,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    profile,ends=exact_profiles(shared.model.coords)
    assert ends==r93['pinned_reference_endpoints'] and score==decode(data['target_P95_exact_nm'])<0
    table=p90/r90['design_file']
    assert digest(table)==r90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        designs={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    proof95=read_json(parent/'verification.json')
    for c in data['cases']:
        name=c['design']
        a,b0=(next(r for r in v['cases'] if r['design']==name) for v in (r93,r94))
        files=(p93/a['proof'],p94/b0['kernel_proof'],parent/c['chain_proof'])
        assert tuple(map(digest,files))==(a['proof_sha256'],b0['kernel_proof_sha256'],c['chain_proof_sha256'])
        assert c['chain_proof_sha256']==proof95['layouts'][name]['chain_proof_sha256']
        old,curved,sloped=map(read_json,files)
        refs=designs[name]
        assert all(w['original_reference_indices']==refs for w in (old,curved,sloped))
        assert len(refs)==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
        keep=np.repeat((ids>=702)|np.isin(ids,refs),2)
        assert [int(i) for i in ids[keep[::2]] if i<702]==refs
        raw=A[keep].tocsr()
        model=next(q for q in r90['cases'] if q['design']==name)
        assert model_digest(raw,b[keep],shared.caps)==model['original_row_mask_sha256']
        q,u,v=(q['certificates'] for q in (old,curved,sloped))
        assert set(q)==set(u)==set(v) and len(q)==2
        results={k:evaluate(raw,shared,profile,refs,q[k],u[k],v[k],-score) for k in q}
        best={}
        for key in MODELS:
            win=max(results,key=lambda k:decode(results[k]['models'][key]['radius_exact_nm']))
            z=results[win]['models'][key]
            best[key]={'certificate':win,'radius_exact_nm':z['radius_exact_nm'],'radius_nm':z['radius_nm']}
            if key!='chord_bounded':
                assert best[key]==c['robustness_by_model'][key]
        left,beta,right=(decode(best[k]['radius_exact_nm']) for k in MODELS[1:4])
        assert left<=beta<=right
        gain=None if left==right else (beta-left)/(right-left)
        path=output/f'{name}-chord-proof.json'
        atomic_json(path,{'original_reference_indices':refs,'source_R95_chain_proof_sha256':c['chain_proof_sha256'],
                          'certificates':results})
        header['cases'].append({'design':name,'reference_readouts':len(refs),'fixed_certificates':len(results),
                                'robustness_by_model':best,'strictly_between_slope_and_curvature':left<beta<right,
                                'fraction_of_curvature_gain_over_slope_recovered':None if gain is None else float(gain),
                                'fraction_of_curvature_gain_over_slope_recovered_exact':None if gain is None else encode_step(gain),
                                'chord_proof':path.name,'chord_proof_sha256':digest(path)})
        atomic_json(output/'checkpoint.json',{**header,'stage':'layout_complete'})
        print(json.dumps({'design':name,'radii_nm':{k:v['radius_nm'] for k,v in best.items()}}),flush=True)


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    arg=parser.parse_args()
    parent,output=arg.parent,arg.output
    prior=audited_parent(parent,R95_SHA)
    v=read_json(parent/'verification.json')
    assert v['verification_status']=='completed' and v['verified_certificates']==4
    program=Path(__file__)
    src=program.with_name('protocol.md')
    (output/'protocol.md').write_bytes(src.read_bytes())
    fields={'parent_R95_result_sha256':R95_SHA,'parent_R95_verification_sha256':digest(parent/'verification.json'),
            'program_sha256':digest(program),'protocol_sha256':digest(src),'theory_sha256':digest(src.with_name('theory.md')),
            'raw_data_sha256':prior['raw_data_sha256'],'original_readouts':prior['original_readouts'],
            'target_P95_exact_nm':prior['target_P95_exact_nm'],'sign_margin_nm':prior['sign_margin_nm'],
            'first_fold_outer_nm':prior['first_fold_outer_nm'],'registered_R39_acquisitions':prior['registered_R39_acquisitions'],
            'prior_R55_replay_ids':prior['prior_R55_replay_ids'],'new_real_acquisitions':0,'main_LP_reoptimizations':0,
            'chord_bound_factor':4,'total_budget_seconds':TOTAL_BUDGET,'controls':controls(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**fields,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        run(parent,prior,output,fields)
        status='completed'
    except TimeoutError:
        status='budget_exhausted'
        fields=read_json(ck)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**fields,'certification_status':status,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
