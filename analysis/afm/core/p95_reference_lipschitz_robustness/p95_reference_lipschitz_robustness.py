"""Find certified reference error tolerances using adjacent-sample differences."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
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
from verify_reference_curvature_robustness import RESULT_SHA as R94_SHA


ZERO=Fraction(0)
ONE=Fraction(1)
SLOPE=4
TOTAL_BUDGET=120.
MODELS=('pointwise_envelope','adjacent_slope_bounded','curvature_bounded','shared_track_bow')


def value_at(nodes,x):
    i=bisect_left(nodes,x,key=lambda row:row[0])
    assert 0<=i<len(nodes)
    b,d=nodes[i]
    if b==x:
        return d
    assert i>0
    a,c=nodes[i-1]
    assert a<x<b
    return c+(d-c)*(x-a)/(b-a)


def peak_interval(frontier):
    best=max(v for _,v in frontier)
    ends=[x for x,v in frontier if v==best]
    return ends[0],ends[-1]


def predecessor(frontier,x,d,peaks):
    lo=max(frontier[0][0],x-d)
    hi=min(frontier[-1][0],x+d)
    a,b=peaks
    assert lo<=hi
    return min(max(a,lo),hi) if lo<=b else lo


def advance(frontier,d,cap,weight):
    lo=max(-cap,frontier[0][0]-d)
    hi=min(cap,frontier[-1][0]+d)
    assert lo<=hi
    a,b=peak_interval(frontier)
    knots={lo,hi}
    for x,_ in frontier:
        if x<=a and lo<x-d<hi:
            knots.add(x-d)
        if x>=b and lo<x+d<hi:
            knots.add(x+d)
    out=[]
    for x in sorted(knots):
        y=predecessor(frontier,x,d,(a,b))
        v=weight*x+value_at(frontier,y)
        if len(out)>=2:
            u,h=out[-2]
            w,k=out[-1]
            left=(k-h)*(x-w)
            right=(v-k)*(w-u)
            assert left>=right
            if left==right:
                out.pop()
        out.append((x,v))
    return out


def chain_loss(samples):
    weights={ZERO:ZERO,ONE:ZERO}
    for t,a in samples:
        assert 0<=t<=1
        weights[t]=weights.get(t,ZERO)+a
    timepoints=sorted(weights)
    frontiers=[[(ZERO,ZERO)]]
    for left,right in zip(timepoints[:-1],timepoints[1:],strict=True):
        frontiers.append(advance(frontiers[-1],SLOPE*(right-left),4*right*(1-right),weights[right]))
    assert len(frontiers[-1])==1 and frontiers[-1][0][0]==ZERO
    objective=frontiers[-1][0][1]
    x=[ZERO]*len(timepoints)
    for i in range(len(timepoints)-1,0,-1):
        previous=frontiers[i-1]
        d=SLOPE*(timepoints[i]-timepoints[i-1])
        x[i-1]=predecessor(previous,x[i],d,peak_interval(previous))
        assert value_at(frontiers[i],x[i])==value_at(previous,x[i-1])+weights[timepoints[i]]*x[i]
    adverse={t:-v for t,v in zip(timepoints,x,strict=True)}
    assert adverse[ZERO]==adverse[ONE]==0 and objective>=0
    assert all(abs(v)<=4*t*(1-t) for t,v in adverse.items())
    assert all(abs(u-v)<=SLOPE*(b-a) for a,b,u,v in zip(timepoints[:-1],timepoints[1:],x[:-1],x[1:],strict=True))
    assert -sum((a*adverse[t] for t,a in samples),ZERO)==objective
    raw=[[[*encode_step(x),*encode_step(y)] for x,y in row] for row in frontiers]
    seal=sha256(json.dumps(raw,separators=(',',':')).encode()).hexdigest()
    return objective,adverse,{'original_timepoints':len(timepoints),'frontier_points':[len(row) for row in frontiers],
                             'exact_frontier_sha256':seal}


def controls():
    a,b=Fraction(3,8),Fraction(5,8)
    out={}
    for label,sgn,bounds in (('opposing',-ONE,(Fraction(15,8),ONE,Fraction(3,8),ZERO)),
                             ('matched',ONE,(Fraction(15,8),)*4)):
        sample=[(a,ONE),(b,sgn)]
        mag,y,_=chain_loss(sample)
        assert sum(abs(w)*4*t*(1-t) for t,w in sample)==bounds[0]
        assert mag==bounds[1]
        assert -sum(w*y[t] for t,w in sample)==mag
        assert abs(sum(w*4*t*(1-t) for t,w in sample))==bounds[-1]
        out[label]={key:encode_step(value) for key,value in zip(MODELS,bounds,strict=True)}
    assert out['opposing']['curvature_bounded']==encode_step(4*a*(1-2*a))
    return out


def evaluate(r93,r94,profile,geometry,refs,threshold):
    norm=decode(r93['direction_l1_exact'])
    lower=decode(r93['nominal_distance_lower_exact_nm'])
    assert norm==decode(r94['l1_direction_exact']) and float(lower)==r94['nominal_distance_lower_nm']
    assert lower>threshold>0 and norm>0
    samples={i:[] for i in TRACKS}
    data=[]
    rho=error=ZERO
    assert refs==[v['index'] for v in r93['reference_rows']]
    for row in r93['reference_rows']:
        i=row['index']
        line,t,h=profile[i]
        assert line==row['track'] and h==decode(row['profile'])
        p,m=decode(row['q_plus']),decode(row['q_minus'])
        assert p<=0 and m<=0
        exact=geometry.theta_signals[i]
        rounded=rat(float(exact))
        eps=abs(rounded-exact)
        assert eps==decode(row['raw_float_theta_delta'])
        rho+=(p-m)*rounded
        error-=(p+m)*eps
        if line in TRACKS:
            samples[line].append((t,p-m))
        else:
            assert h==0 and i in ANCHORS
        data.append((i,line,t,p-m))
    gamma=profile[PEAK][2]
    assert decode(r93['theta_residual_exact'])==-rho and gamma==decode(r93['theta_cap_growth_per_nm_exact'])
    g,h=gamma*abs(rho)/norm,gamma*error/norm
    assert g==decode(r94['additional_theta_loss_exact']) and h==decode(r94['additional_outward_rounding_exact'])
    saturated=sum((abs(a)*profile[i][2] for i,_,_,a in data),ZERO)/norm
    outputs={k:chain_loss(v) for k,v in samples.items()}
    loss=sum(v[0] for v in outputs.values())/norm
    response=[]
    check=ZERO
    for i,line,t,w in data:
        y=outputs[line][1][t] if line in TRACKS else ZERO
        check-=w*y
        response.append([i,*encode_step(y)])
    assert check==loss*norm
    kernels=r94['models']
    assert saturated==decode(kernels['pointwise_envelope']['reference_loss_per_nm_exact'])
    curvature=decode(kernels['curvature_bounded']['reference_loss_per_nm_exact'])
    quadratic=decode(kernels['shared_track_bow']['reference_loss_per_nm_exact'])
    assert saturated>=loss>=curvature>=quadratic
    out={}
    for k,v in zip(MODELS,(saturated,loss,curvature,quadratic),strict=True):
        K=v+g+h
        assert K>0
        radius=(lower-threshold)/K
        assert lower-K*radius==threshold
        if k!='adjacent_slope_bounded':
            assert K==decode(kernels[k]['total_erosion_per_nm_exact']) and radius==decode(kernels[k]['radius_exact_nm'])
        out[k]={'loss_per_nm_exact':encode_step(v),'total_erosion_per_nm_exact':encode_step(K),
                'radius_exact_nm':encode_step(radius),'radius_nm':float(radius)}
    return {'source_certificate_sha256':r93['source_certificate_sha256'],'nominal_distance_lower_exact_nm':encode_step(lower),
            'l1_direction_exact':encode_step(norm),'theta_box_extra_exact':encode_step(g),'outward_rounding_extra_exact':encode_step(h),
            'tracks':{str(k):{'optimal_loss_exact':encode_step(v[0]),**v[2]} for k,v in outputs.items()},
            'adverse_reference_error_per_nm':response,'models':out}


def run(parent,data,output,head):
    root=parent.parent
    p88,p90,p93=(root/f'round-{i}' for i in (88,90,93))
    r93=audited_parent(p93,R93_SHA)
    r90=checked_result(p90,R90_SHA)
    shared,A,b,_,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    profile,ends=exact_profiles(shared.model.coords)
    assert ends==r93['pinned_reference_endpoints'] and abs(shared.model.theta_signals[PEAK])==1
    table=p90/r90['design_file']
    assert digest(table)==r90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    verify=read_json(parent/'verification.json')
    assert score==decode(data['target_P95_exact_nm'])<0
    for c in data['cases']:
        label=c['design']
        prev=next(k for k in r93['cases'] if k['design']==label)
        s,p=p93/prev['proof'],parent/c['kernel_proof']
        assert digest(s)==prev['proof_sha256']
        assert digest(p)==c['kernel_proof_sha256']==verify['layouts'][label]['kernel_proof_sha256']
        x,y=read_json(s),read_json(p)
        refs=layouts[label]
        assert refs==x['original_reference_indices']==y['original_reference_indices']
        assert len(refs)==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
        a,z=x['certificates'],y['certificates']
        assert set(a)==set(z) and len(a)==2
        checked={k:evaluate(v,z[k],profile,shared.model,refs,-score) for k,v in a.items()}
        bounds={}
        for model in MODELS:
            winner=max(checked,key=lambda k:decode(checked[k]['models'][model]['radius_exact_nm']))
            best=checked[winner]['models'][model]
            bounds[model]={'certificate':winner,'radius_exact_nm':best['radius_exact_nm'],'radius_nm':best['radius_nm']}
            if model!='adjacent_slope_bounded':
                assert bounds[model]==c['robustness_by_model'][model]
        lo,mid,hi,bow=(decode(bounds[k]['radius_exact_nm']) for k in MODELS)
        assert lo<=mid<=hi<=bow
        f=None if hi==lo else (mid-lo)/(hi-lo)
        artifact=output/f'{label}-adjacent-slope.json'
        atomic_json(artifact,{'original_reference_indices':refs,'R94_kernel_proof_sha256':c['kernel_proof_sha256'],
                              'certificates':checked})
        head['cases'].append({'design':label,'reference_readouts':len(refs),'fixed_certificates':len(checked),
                              'robustness_by_model':bounds,'strictly_between_point_and_curvature':lo<mid<hi,
                              'fraction_of_curvature_gain_retained':None if f is None else float(f),
                              'fraction_of_curvature_gain_retained_exact':None if f is None else encode_step(f),
                              'chain_proof':artifact.name,'chain_proof_sha256':digest(artifact)})
        atomic_json(output/'checkpoint.json',{**head,'stage':'layout_complete'})
        print(json.dumps({'design':label,'radii_nm':{k:v['radius_nm'] for k,v in bounds.items()}}),flush=True)


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    parent,output=a.parent,a.output
    data=audited_parent(parent,R94_SHA)
    v=read_json(parent/'verification.json')
    assert v['verification_status']=='completed' and v['verified_certificates']==4
    program=Path(__file__)
    src=program.with_name('protocol.md')
    (output/'protocol.md').write_bytes(src.read_bytes())
    base={'parent_R94_result_sha256':R94_SHA,'parent_R94_verification_sha256':digest(parent/'verification.json'),
          'program_sha256':digest(program),'protocol_sha256':digest(src),'theory_sha256':digest(src.with_name('theory.md')),
          'raw_data_sha256':data['raw_data_sha256'],'original_readouts':data['original_readouts'],
          'target_P95_exact_nm':data['target_P95_exact_nm'],'sign_margin_nm':data['sign_margin_nm'],
          'first_fold_outer_nm':data['first_fold_outer_nm'],'registered_R39_acquisitions':data['registered_R39_acquisitions'],
          'prior_R55_replay_ids':data['prior_R55_replay_ids'],'new_real_acquisitions':0,'main_LP_reoptimizations':0,
          'adjacent_slope_multiplier_per_nm':SLOPE,'total_budget_seconds':TOTAL_BUDGET,'controls':controls(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**base,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        run(parent,data,output,base)
        state='completed'
    except TimeoutError:
        state='budget_exhausted'
        base=read_json(ck)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**base,'certification_status':state,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
