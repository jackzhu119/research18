"""Evaluate the sharp loss from a bounded-curvature reference error in R93's designs."""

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
from p95_shared_raw_rank_patterns import model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (ANCHORS, PEAK, R88_SHA, R90_SHA, TRACKS, audited_parent,
    exact_profiles, read_json, RESULT_SHA as R93_SHA)


ZERO = Fraction(0)
ONE = Fraction(1)
BUDGET_SECONDS = 120.
MODELS = ('pointwise_envelope','curvature_bounded','shared_track_bow')


def green(t,s):
    return min(t,s)*(1-max(t,s))


def primitive(t,a,b):
    """Integral of G(t,s) over a segment contained in one branch."""
    squares=(b*b-a*a)/2
    if b<=t:
        return (1-t)*squares
    if a>=t:
        return t*(b-a-squares)
    return primitive(t,a,t)+primitive(t,t,b)


def kernel(samples):
    """Integrate the weighted Green function and evaluate a sign-curvature witness."""
    knots=sorted({ZERO,ONE,*(t for t,_ in samples)})
    ordinates=[sum((a*green(t,s) for t,a in samples),ZERO) for s in knots]
    assert ordinates[0]==ordinates[-1]==0
    intervals=[]
    I=J=ZERO
    roots=[]
    for i,(l,r) in enumerate(zip(knots[:-1],knots[1:],strict=True)):
        u,v=ordinates[i:i+2]
        if u*v<0:
            z=(l*v-r*u)/(v-u)
            assert l<z<r and (r-z)*u+(z-l)*v==0
            x=((l,z,u,ZERO),(z,r,ZERO,v))
            roots.append(z)
        else:
            x=((l,r,u,v),)
        for a,b,c,d in x:
            total=(b-a)*(c+d)/2
            I+=total
            J+=abs(total)
            intervals.append((a,b,int(total>0)-int(total<0)))
    value={t:-8*sum((k*primitive(t,a,b) for a,b,k in intervals if k),ZERO) for t in knots}
    assert value[ZERO]==value[ONE]==0
    assert all(abs(v)<=4*t*(1-t) for t,v in value.items())
    assert 8*I==sum((a*4*t*(1-t) for t,a in samples),ZERO)
    assert -sum((a*value[t] for t,a in samples),ZERO)==8*J
    E=sum((abs(a)*4*t*(1-t) for t,a in samples),ZERO)
    assert E>=8*J>=8*abs(I)
    return {'pointwise':E,'curvature':8*J,'quadratic':8*abs(I),'signed_moment':8*I,
            'values':value,'intervals':intervals,'knots':knots,'ordinates':ordinates,'new_roots':roots}


def control():
    t=Fraction(1,4)
    a=kernel(((t,ONE),(1-t,-ONE)))
    b=kernel(((t,ONE),(1-t,ONE)))
    fields=('pointwise','curvature','quadratic')
    assert tuple(a[k] for k in fields)==(Fraction(3,2),Fraction(1,2),ZERO)
    assert tuple(b[k] for k in fields)==(Fraction(3,2),)*3
    assert a['values'][t]==-t and a['values'][1-t]==t
    assert b['values'][t]==b['values'][1-t]==-Fraction(3,4)
    return {'opposing':{k:encode_step(a[k]) for k in fields},'matched':{k:encode_step(b[k]) for k in fields}}


def packed_kernel(k):
    return {'signed_moment_exact':encode_step(k['signed_moment']),
            'pointwise_loss_exact':encode_step(k['pointwise']),'curvature_loss_exact':encode_step(k['curvature']),
            'quadratic_loss_exact':encode_step(k['quadratic']),
            'kernel_knots':[[*encode_step(t),*encode_step(w)] for t,w in zip(k['knots'],k['ordinates'],strict=True)],
            'interpolated_zero_crossings':[encode_step(t) for t in k['new_roots']],
            'witness_curvature_segments':[[*encode_step(a),*encode_step(b),s] for a,b,s in k['intervals']]}


def evaluate(old,profiles,geometry,refs,threshold):
    norm=decode(old['direction_l1_exact'])
    nominal=decode(old['nominal_distance_lower_exact_nm'])
    gamma=profiles[PEAK][2]
    assert nominal>threshold>0 and norm>0 and decode(old['theta_cap_growth_per_nm_exact'])==gamma
    rtheta=outward=ZERO
    groups={k:[] for k in TRACKS}
    witness_samples=[]
    assert [v['index'] for v in old['reference_rows']]==refs
    for row in old['reference_rows']:
        i=row['index']
        line,t,f=profiles[i]
        assert line==row['track'] and f==decode(row['profile'])
        q1,q2=decode(row['q_plus']),decode(row['q_minus'])
        assert q1<=0 and q2<=0
        a=q1-q2
        exact=geometry.theta_signals[i]
        stored=rat(float(exact))
        err=abs(stored-exact)
        assert err==decode(row['raw_float_theta_delta'])
        rtheta-=a*stored
        outward-=(q1+q2)*err
        if line in TRACKS:
            groups[line].append((t,a))
        else:
            assert i in ANCHORS and t is None and f==0
        witness_samples.append((i,line,t,a))
    assert decode(old['theta_residual_exact'])==rtheta
    gauge_margin=gamma*abs(rtheta)/norm
    round_margin=gamma*outward/norm
    terms={k:kernel(v) for k,v in groups.items()}
    supports=tuple(sum((p[n] for p in terms.values()),ZERO)/norm for n in ('pointwise','curvature','quadratic'))
    assert supports[0]>=supports[1]>=supports[2]
    for label,rec in terms.items():
        assert rec['signed_moment']/norm==decode(old['track_bow_influence_exact'][str(label)])
    responses=[]
    exact_loss=ZERO
    for i,g,t,a in witness_samples:
        value=terms[g]['values'][t] if g in TRACKS else ZERO
        assert abs(value)<=profiles[i][2]
        exact_loss-=a*value
        responses.append([i,*encode_step(value)])
    assert exact_loss==norm*supports[1]
    models={}
    for key,support in zip(MODELS,supports,strict=True):
        K=support+gauge_margin+round_margin
        assert K>0
        b=(nominal-threshold)/K
        assert nominal-K*b==threshold
        if key!='curvature_bounded':
            baseline=old['models'][key]
            assert K==decode(baseline['distance_erosion_per_nm_exact']) and float(K)==baseline['distance_erosion_per_nm']
            assert b==decode(baseline['certified_peak_bow_radius_exact_nm'])
            assert gauge_margin==decode(baseline['extra_theta_box_loss_exact'])
            assert round_margin==decode(baseline['outward_rounding_loss_exact'])
        models[key]={'reference_loss_per_nm_exact':encode_step(support),'total_erosion_per_nm_exact':encode_step(K),
                     'total_erosion_per_nm':float(K),'radius_exact_nm':encode_step(b),'radius_nm':float(b)}
    return {'source_certificate_sha256':old['source_certificate_sha256'],'nominal_distance_lower_nm':float(nominal),
            'l1_direction_exact':encode_step(norm),'additional_theta_loss_exact':encode_step(gauge_margin),
            'additional_outward_rounding_exact':encode_step(round_margin),'models':models,
            'tracks':{str(k):packed_kernel(v) for k,v in terms.items()},'curvature_witness_per_unit_at_references':responses}


def calculate(parent,data,output,header):
    p88,p90=(parent.parent/f'round-{j}' for j in (88,90))
    r90=checked_result(p90,R90_SHA)
    shared,A,b,_,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    artifact=p90/r90['design_file']
    assert digest(artifact)==r90['design_sha256']
    with np.load(artifact,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    profiles,ends=exact_profiles(shared.model.coords)
    assert ends==data['pinned_reference_endpoints']
    assert data['pinned_theta_readout']==PEAK and list(ANCHORS)==data['anchors_unchanged']
    assert abs(shared.model.theta_signals[PEAK])==1 and profiles[PEAK][2]==decode(data['anchored_theta_response_per_nm_exact'])
    threshold=-decode(data['target_P95_exact_nm'])
    verified=read_json(parent/'verification.json')
    assert threshold==-score>0 and float(threshold)==data['sign_margin_nm']
    for case in data['cases']:
        label=case['design']
        snapshot=parent/case['proof']
        assert digest(snapshot)==case['proof_sha256']==verified['layouts'][label]['proof_sha256']
        stored=read_json(snapshot)
        refs=stored['original_reference_indices']
        assert len(refs)==case['reference_readouts']==112 and set((*ends,PEAK,*ANCHORS))<=set(refs)
        assert refs==layouts[label]
        selected={k:evaluate(v,profiles,shared.model,refs,threshold) for k,v in stored['certificates'].items()}
        assert len(selected)==2
        bounds={}
        for key in MODELS:
            name=max(selected,key=lambda k:decode(selected[k]['models'][key]['radius_exact_nm']))
            status=selected[name]['models'][key]
            bounds[key]={'certificate':name,'radius_nm':status['radius_nm'],'radius_exact_nm':status['radius_exact_nm']}
            if key!='curvature_bounded':
                original=case['robustness_by_error_model'][key]
                assert name==original['certificate'] and status['radius_exact_nm']==original['certified_peak_bow_radius_exact_nm']
        lo,mid,hi=(decode(bounds[n]['radius_exact_nm']) for n in MODELS)
        assert lo<=mid<=hi
        gain=None if hi==lo else (mid-lo)/(hi-lo)
        kernel_proof=output/f'{label}-curvature-kernel.json'
        atomic_json(kernel_proof,{'original_reference_indices':refs,'R93_reference_proof_sha256':case['proof_sha256'],
                                 'certificates':selected})
        header['cases'].append({'design':label,'reference_readouts':len(refs),'fixed_certificates':len(selected),
                                'robustness_by_model':bounds,'strictly_between_baselines':lo<mid<hi,
                                'fraction_of_radius_gain_retained_exact':None if gain is None else encode_step(gain),
                                'fraction_of_radius_gain_retained':None if gain is None else float(gain),
                                'kernel_proof':kernel_proof.name,'kernel_proof_sha256':digest(kernel_proof)})
        atomic_json(output/'checkpoint.json',{**header,'stage':'design_complete'})
        print(json.dumps({'design':label,'radii_nm':{k:v['radius_nm'] for k,v in bounds.items()}}),flush=True)


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,output=a.parent,a.output
    data=audited_parent(parent,R93_SHA)
    verify=read_json(parent/'verification.json')
    assert verify['verification_status']=='completed' and verify['nominal_dual_replays']==4
    src=Path(__file__).with_name('protocol.md')
    (output/'protocol.md').write_bytes(src.read_bytes())
    header={'parent_R93_result_sha256':R93_SHA,'parent_R93_verification_sha256':digest(parent/'verification.json'),
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(src),'theory_sha256':digest(src.with_name('theory.md')),
            'raw_data_sha256':data['raw_data_sha256'],'original_readouts':data['original_readouts'],
            'target_P95_exact_nm':data['target_P95_exact_nm'],'sign_margin_nm':data['sign_margin_nm'],
            'first_fold_outer_nm':data['first_fold_outer_nm'],'registered_R39_acquisitions':data['registered_R39_acquisitions'],
            'prior_R55_replay_ids':data['prior_R55_replay_ids'],'new_real_acquisitions':0,'main_LP_reoptimizations':0,
            'curvature_multiplier_per_nm':8,'total_budget_seconds':BUDGET_SECONDS,'controls':control(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**header,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        calculate(parent,data,output,header)
        state='completed'
    except TimeoutError:
        state='budget_exhausted'
        header=read_json(ck)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**header,'certification_status':state,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
