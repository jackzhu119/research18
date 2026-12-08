"""Count the original chord constraints needed to preserve the exact R96 certificate radius."""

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
from p95_reference_chord_robustness import three_point_support
from p95_reference_curvature_robustness import green
from p95_shared_raw_rank_patterns import model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import (ANCHORS, PEAK, R88_SHA, R90_SHA, TRACKS, audited_parent,
    exact_profiles, read_json, RESULT_SHA as R93_SHA)
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA


ZERO=Fraction(0)
ONE=Fraction(1)
TOTAL_BUDGET=120.


def second_difference(t,y):
    slope=[(b-a)/(r-l) for a,b,l,r in zip(y[:-1],y[1:],t[:-1],t[1:],strict=True)]
    return [b-a for a,b in zip(slope[:-1],slope[1:],strict=True)]


def sign(x):
    return int(x>0)-int(x<0)


def release(t,y,K,p):
    """Release one interior slope jump along a fixed, exactly feasible line."""
    assert 0<p<len(t)-1 and K[p]!=0
    direction=-sign(K[p])
    v=[direction*green(z,t[p]) for z in t]
    moves=[]
    for j,(z,u,g) in enumerate(zip(t,y,v,strict=True)):
        if g:
            moves.append(((4*z*(1-z)-sign(g)*u)/abs(g),'point',j))
    for j,(a,b,l,r,d,e) in enumerate(zip(y[:-1],y[1:],t[:-1],t[1:],v[:-1],v[1:],strict=True)):
        g=e-d
        if g:
            moves.append(((4*(r-l)-sign(g)*(b-a))/abs(g),'edge',j))
    step,kind,pos=min(moves)
    assert step>=0
    u=[a+step*b for a,b in zip(y,v,strict=True)]
    assert u[0]==u[-1]==0 and all(abs(a)<=4*x*(1-x) for a,x in zip(u,t,strict=True))
    assert all(abs(v-a)<=4*(r-l) for a,v,l,r in zip(u[:-1],u[1:],t[:-1],t[1:],strict=True))
    before,after=second_difference(t,y),second_difference(t,u)
    for j,(a,b) in enumerate(zip(before,after,strict=True),1):
        cap=4*(t[j+1]-t[j-1])
        assert abs(a)<=cap
        if j==p:
            assert b-a==-direction*step and abs(b)==cap+step
        else:
            assert a==b and abs(b)<=cap
    if kind=='point':
        assert abs(u[pos])==4*t[pos]*(1-t[pos])
    else:
        assert abs(u[pos+1]-u[pos])==4*(t[pos+1]-t[pos])
    return step,kind,pos,u


def controls():
    a,b=Fraction(3,8),Fraction(5,8)
    out={}
    for name,s in (('opposing',-ONE),('matched',ONE)):
        points=[(a,ONE),(b,s)]
        values,cert=three_point_support(points)
        t=sorted(values)
        K=[sum(w*green(z,x) for x,w in points) for z in t]
        y=[values[z] for z in t]
        L=decode(cert['chord_loss_exact'])
        values_after=[]
        for j in (1,2):
            step,_,_,u=release(t,y,K,j)
            loss=-u[1]-s*u[2]
            assert loss==L+step*abs(K[j])
            assert loss==(Fraction(3,4) if s<0 else Fraction(15,8))
            assert step==(3 if s<0 else 0)
            values_after.append(encode_step(loss))
        assert L==(Fraction(15,32) if s<0 else Fraction(15,8))
        out[name]={'all_chords_loss_exact':encode_step(L),'one_chord_released_loss_exact':values_after,
                   'minimum_exact_count':2 if s<0 else 0}
    test=[(Fraction(1,4),ONE),(Fraction(1,2),ZERO),(Fraction(3,4),-ONE)]
    _,p=three_point_support(test)
    knots=p['original_kernel_knots']
    assert [decode(a[2:]) for a in knots]==[ZERO,Fraction(1,8),ZERO,-Fraction(1,8),ZERO]
    assert decode(p['chord_loss_exact'])==Fraction(1,2)
    out['null_middle']={'all_chords_loss_exact':p['chord_loss_exact'],'sufficient_chord_centers_exact':
                        [encode_step(Fraction(1,4)),encode_step(Fraction(3,4))]}
    return out


def analyze_track(rows,certificate,values):
    t=[r[0] for r in rows]
    refs=[r[1] for r in rows]
    w=[r[2] for r in rows]
    assert t[0]==0 and t[-1]==1 and all(a<b for a,b in zip(t[:-1],t[1:],strict=True))
    y=[values[i] for i in refs]
    K=[sum((v*green(l,r) for r,v in zip(t,w,strict=True)),ZERO) for l in t]
    assert [[*encode_step(z),*encode_step(k)] for z,k in zip(t,K,strict=True)]==certificate['original_kernel_knots']
    full=decode(certificate['chord_loss_exact'])
    assert full==-sum(a*b for a,b in zip(w,y,strict=True))
    assert full==sum((4*(b-a)*abs(K[j]) for j,(a,b) in enumerate(zip(t[:-2],t[2:],strict=True),1)),ZERO)
    assert certificate['triples']==len(t)-2
    output={}
    for p in range(1,len(t)-1):
        k=K[p]
        if k:
            s,family,j,u=release(t,y,K,p)
            delta=s*abs(k)
            assert -sum(a*b for a,b in zip(w,u,strict=True))==full+delta
            limit_ids=[refs[j]] if family=='point' else refs[j:j+2]
        else:
            s=delta=ZERO
            family,limit_ids='zero_kernel',[]
        output[refs[p]]={'adjacent_reference_indices':refs[p-1:p+2],
                         'kernel_value_exact':encode_step(k),'release_step_exact':encode_step(s),
                         'loss_increment_exact':encode_step(delta),'limiting_constraint':family,
                         'limiting_reference_indices':limit_ids}
    return output


def evaluate(old,chord,refs,profile,tau):
    assert chord['source_certificate_sha256']==old['source_certificate_sha256']
    L=decode(chord['nominal_distance_lower_exact_nm'])
    norm=decode(chord['l1_direction_exact'])
    assert L==decode(old['nominal_distance_lower_exact_nm'])>tau>0 and norm==decode(old['direction_l1_exact'])>0
    Q=decode(chord['models']['chord_bounded']['total_erosion_per_nm_exact'])
    radius=decode(chord['models']['chord_bounded']['radius_exact_nm'])
    slope=decode(chord['models']['adjacent_slope_bounded']['radius_exact_nm'])
    assert (L-tau)/Q==radius>=slope>0
    values={int(i):decode(x) for i,*x in chord['adverse_reference_error_per_nm']}
    assert list(values)==refs==[p['index'] for p in old['reference_rows']]
    rows={k:[] for k in TRACKS}
    for item in old['reference_rows']:
        i=item['index']
        k,t,f=profile[i]
        assert k==item['track'] and decode(item['profile'])==f and abs(values[i])<=f
        u,v=decode(item['q_plus']),decode(item['q_minus'])
        assert u<=0 and v<=0
        if k in rows:
            rows[k].append((t,i,u-v))
        else:
            assert i in ANCHORS and values[i]==0
    all_chords={}
    for k,z in rows.items():
        all_chords.update(analyze_track(sorted(z),chord['tracks'][str(k)],values))
    assert len(all_chords)==102
    necessary=sorted(i for i,v in all_chords.items() if decode(v['release_step_exact'])>0)
    enough=sorted(i for i,v in all_chords.items() if decode(v['kernel_value_exact'])!=0)
    assert set(necessary)<=set(enough)
    if slope==radius:
        assert not necessary
        enough=[]
    for v in all_chords.values():
        E=decode(v['loss_increment_exact'])/norm
        v['omission_radius_upper_exact_nm']=encode_step((L-tau)/(Q+E))
    return {'source_certificate_sha256':chord['source_certificate_sha256'],'all_chords_radius_exact_nm':encode_step(radius),
            'no_chords_radius_exact_nm':encode_step(slope),'required_chord_centers':necessary,
            'sufficient_chord_centers':enough,'single_omissions':{str(k):v for k,v in all_chords.items()}}


def run(parent,data,output,header):
    root=parent.parent
    p88,p90,p93=(root/f'round-{i}' for i in (88,90,93))
    d90=checked_result(p90,R90_SHA)
    r93=audited_parent(p93,R93_SHA)
    shared,A,b,_,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==d90['parent_224_raw_system_sha256']
    assert score==decode(data['target_P95_exact_nm'])<0
    rows,ends=exact_profiles(shared.model.coords)
    table=p90/d90['design_file']
    assert digest(table)==d90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    verified=read_json(parent/'verification.json')
    for case in data['cases']:
        name=case['design']
        c0=next(c for c in r93['cases'] if c['design']==name)
        p0,p1=p93/c0['proof'],parent/case['chord_proof']
        assert digest(p0)==c0['proof_sha256'] and digest(p1)==case['chord_proof_sha256']==verified['layouts'][name]['chord_proof_sha256']
        old,new=map(read_json,(p0,p1))
        refs=layouts[name]
        assert len(refs)==112 and refs==new['original_reference_indices']==old['original_reference_indices']
        assert set((*ends,*ANCHORS,PEAK))<=set(refs)
        keys=list(old['certificates'])
        assert set(keys)==set(new['certificates']) and len(keys)==2
        replay={k:evaluate(old['certificates'][k],new['certificates'][k],refs,rows,-score) for k in keys}
        values={k:decode(v['all_chords_radius_exact_nm']) for k,v in replay.items()}
        best=max(values.values())
        assert best==decode(case['robustness_by_model']['chord_bounded']['radius_exact_nm'])
        winners=[k for k,v in values.items() if v==best]
        lower=min(len(replay[k]['required_chord_centers']) for k in winners)
        upper=min(len(replay[k]['sufficient_chord_centers']) for k in winners)
        assert 0<=lower<=upper<=102
        centers=list(replay[winners[0]]['single_omissions'])
        assert all(set(centers)==set(z['single_omissions']) for z in replay.values())
        gaps={i:best-max(decode(z['single_omissions'][i]['omission_radius_upper_exact_nm']) for z in replay.values())
              for i in centers}
        positive=[x for x in gaps.values() if x>0]
        assert all(x>=0 for x in gaps.values())
        old_slope=max(decode(z['no_chords_radius_exact_nm']) for z in replay.values())
        assert old_slope==decode(case['robustness_by_model']['adjacent_slope_bounded']['radius_exact_nm'])
        artifact=output/f'{name}-omission-proof.json'
        atomic_json(artifact,{'original_reference_indices':refs,'source_R96_chord_proof_sha256':case['chord_proof_sha256'],
                              'certificates':replay,'layout_radius_drop_lower_exact_nm':{i:encode_step(x) for i,x in gaps.items()}})
        decision={'design':name,'reference_readouts':len(refs),'chord_constraints':len(centers),'winning_certificates':winners,
                  'full_chord_radius_nm':float(best),'no_chord_radius_nm':float(old_slope),
                  'minimum_chords_to_preserve_exact_radius_bounds':[lower,upper],
                  'single_omissions_with_strict_layout_loss':len(positive),
                  'strict_radius_drop_lower_bounds_range_nm':[float(min(positive)),float(max(positive))] if positive else None,
                  'omission_proof':artifact.name,'omission_proof_sha256':digest(artifact)}
        header['cases'].append(decision)
        atomic_json(output/'checkpoint.json',{**header,'stage':'layout_complete'})
        print(json.dumps(decision),flush=True)


def main():
    start=time.monotonic()
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    parent,output=args.parent,args.output
    prior=audited_parent(parent,R96_SHA)
    proof=read_json(parent/'verification.json')
    assert proof['verification_status']=='completed' and proof['verified_certificates']==4
    script=Path(__file__)
    src=script.with_name('protocol.md')
    (output/'protocol.md').write_bytes(src.read_bytes())
    header={'parent_R96_result_sha256':R96_SHA,'parent_R96_verification_sha256':digest(parent/'verification.json'),
            'program_sha256':digest(script),'protocol_sha256':digest(src),'theory_sha256':digest(src.with_name('theory.md')),
            'raw_data_sha256':prior['raw_data_sha256'],'original_readouts':prior['original_readouts'],
            'target_P95_exact_nm':prior['target_P95_exact_nm'],'sign_margin_nm':prior['sign_margin_nm'],
            'first_fold_outer_nm':prior['first_fold_outer_nm'],'registered_R39_acquisitions':prior['registered_R39_acquisitions'],
            'prior_R55_replay_ids':prior['prior_R55_replay_ids'],'new_real_acquisitions':0,'main_LP_reoptimizations':0,
            'total_budget_seconds':TOTAL_BUDGET,'controls':controls(),'cases':[]}
    ck=output/'checkpoint.json'
    atomic_json(ck,{**header,'stage':'controls'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        run(parent,prior,output,header)
        status='completed'
    except TimeoutError:
        status='budget_exhausted'
        header=read_json(ck)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(output/'results.json',{**header,'certification_status':status,'elapsed_seconds':time.monotonic()-start,
                                      'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
