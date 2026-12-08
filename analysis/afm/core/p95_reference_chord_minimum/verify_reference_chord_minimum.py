"""Replay R97 with hinge responses, signed rows, and all original chord residuals."""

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
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA


RESULT_SHA='40cfbfe93b56ed2235114a7fe1005e7afca31b6aa3a14fa25e3b3af43fc67c42'
ZERO=Fraction(0)


def basis(t,s):
    return t*(1-s)-max(t-s,0)


def replay_track(items,declared,stored,denom,scale,total):
    t,idx,w,u=map(list,zip(*sorted(items),strict=True))
    assert t[0]==0 and t[-1]==1 and u[0]==u[-1]==0
    h=[b-a for a,b in zip(t[:-1],t[1:],strict=True)]
    assert all(d>0 for d in h)
    f=[4*z*(1-z) for z in t]
    K=[sum((a*basis(x,z) for a,z in zip(w,t,strict=True)),ZERO) for x in t]
    assert declared['original_kernel_knots']==[[*encode_step(x),*encode_step(q)] for x,q in zip(t,K,strict=True)]
    assert set(stored)==set(idx[1:-1]) and declared['triples']==len(idx)-2
    initial=-sum(a*b for a,b in zip(w,u,strict=True))
    assert initial==decode(declared['chord_loss_exact'])
    held=[u[j]-(h[j]*u[j-1]+h[j-1]*u[j+1])/(h[j-1]+h[j]) for j in range(1,len(t)-1)]
    assert all(abs(q)<=4*h[i]*h[i+1] for i,q in enumerate(held))
    du=[b-a for a,b in zip(u[:-1],u[1:],strict=True)]
    assert all(abs(q)<=4*dt for q,dt in zip(du,h,strict=True)) and all(abs(q)<=cap for q,cap in zip(u,f,strict=True))
    touched=retained=0
    result={}
    for j,i in enumerate(idx[1:-1],1):
        s=stored[i]
        assert s['adjacent_reference_indices']==idx[j-1:j+2]
        assert decode(s['kernel_value_exact'])==K[j]
        alpha=decode(s['release_step_exact'])
        if K[j]==0:
            assert alpha==0 and s['limiting_constraint']=='zero_kernel' and not s['limiting_reference_indices']
            drop=ZERO
        else:
            v=[(-1 if K[j]>0 else 1)*basis(z,t[j]) for z in t]
            dv=[b-a for a,b in zip(v[:-1],v[1:],strict=True)]
            sides=[('point',[i0],y,z,cap) for i0,y,z,cap in zip(idx,u,v,f,strict=True)]
            sides.extend(('edge',idx[k:k+2],a,b,4*d) for k,(a,b,d) in enumerate(zip(du,dv,h,strict=True)))
            steps=[]
            for family,indices,base,change,bound in sides:
                for side in (-1,1):
                    if side*change>0:
                        steps.append(((bound-side*base)/(side*change),family,indices))
            assert alpha==min(x[0] for x in steps)>=0
            assert (alpha,s['limiting_constraint'],s['limiting_reference_indices']) in steps
            u1=[x+alpha*z for x,z in zip(u,v,strict=True)]
            assert u1[0]==u1[-1]==0 and all(abs(x)<=cap for x,cap in zip(u1,f,strict=True))
            assert all(abs(b-a)<=4*d for a,b,d in zip(u1[:-1],u1[1:],h,strict=True))
            for k in range(1,len(t)-1):
                cap=4*h[k-1]*h[k]
                q=u1[k]-(h[k]*u1[k-1]+h[k-1]*u1[k+1])/(h[k-1]+h[k])
                if k==j:
                    assert abs(q)==cap+alpha*h[k-1]*h[k]/(h[k-1]+h[k])
                else:
                    assert q==held[k-1] and abs(q)<=cap
                    retained+=1
            drop=-sum(a*b for a,b in zip(w,u1,strict=True))-initial
            assert drop==alpha*abs(K[j])
            touched+=len(u1)
        assert drop==decode(s['loss_increment_exact'])>=0
        high=decode(s['omission_radius_upper_exact_nm'])
        assert high*(total+drop/denom)==scale
        result[i]=(K[j],drop,high)
    return result,touched,retained


def check_certificate(refs,profile,source,chord,out,gate):
    assert source['source_certificate_sha256']==chord['source_certificate_sha256']==out['source_certificate_sha256']
    L=decode(source['nominal_distance_lower_exact_nm'])
    norm=decode(source['direction_l1_exact'])
    assert L==decode(chord['nominal_distance_lower_exact_nm']) and norm==decode(chord['l1_direction_exact'])
    full=decode(chord['models']['chord_bounded']['radius_exact_nm'])
    slope=decode(chord['models']['adjacent_slope_bounded']['radius_exact_nm'])
    Q=decode(chord['models']['chord_bounded']['total_erosion_per_nm_exact'])
    assert full==decode(out['all_chords_radius_exact_nm']) and slope==decode(out['no_chords_radius_exact_nm'])
    assert full*Q==L-gate>0 and 0<slope<=full
    storage={int(i):x for i,x in out['single_omissions'].items()}
    assert refs==[s['index'] for s in source['reference_rows']]==[x[0] for x in chord['adverse_reference_error_per_nm']]
    grouped={k:[] for k in TRACKS}
    for row,v in zip(source['reference_rows'],chord['adverse_reference_error_per_nm'],strict=True):
        i=row['index']
        line,t,f=profile[i]
        y=decode(v[1:])
        a,b=decode(row['q_plus']),decode(row['q_minus'])
        assert a<=0 and b<=0 and abs(y)<=f and line==row['track']
        if line in TRACKS:
            grouped[line].append((t,i,a-b,y))
        else:
            assert i in ANCHORS and y==0
    decision={}
    touched=retained=0
    for line,items in grouped.items():
        sub={i:z for i,z in storage.items() if profile[i][0]==line}
        values,np_,nr_=replay_track(items,chord['tracks'][str(line)],sub,norm,L-gate,Q)
        decision.update(values)
        touched+=np_
        retained+=nr_
    assert set(decision)==set(storage) and len(decision)==102
    need=sorted(i for i,(_,loss,_) in decision.items() if loss>0)
    enough=sorted(i for i,(k,_,_) in decision.items() if k)
    if full==slope:
        enough=[]
    assert need==out['required_chord_centers'] and enough==out['sufficient_chord_centers'] and set(need)<=set(enough)
    return {'nominal_radius':full,'no_chords_radius':slope,'omission_upper':{i:q[2] for i,q in decision.items()},
            'required':need,'sufficient':enough,'trials':len(decision),'positions_replayed':touched,'retained_chords_replayed':retained}


def verify(run,archive):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).parent
    assert digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_reference_chord_minimum.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and read_json(ck)['cases']==d['cases']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['main_LP_reoptimizations']==0
    demo=d['controls']
    assert decode(demo['opposing']['all_chords_loss_exact'])==Fraction(15,32)
    assert list(map(decode,demo['opposing']['one_chord_released_loss_exact']))==[Fraction(3,4)]*2
    assert demo['opposing']['minimum_exact_count']==2
    assert decode(demo['matched']['all_chords_loss_exact'])==Fraction(15,8)
    assert list(map(decode,demo['matched']['one_chord_released_loss_exact']))==[Fraction(15,8)]*2
    assert demo['matched']['minimum_exact_count']==0
    assert decode(demo['null_middle']['all_chords_loss_exact'])==Fraction(1,2)
    assert list(map(decode,demo['null_middle']['sufficient_chord_centers_exact']))==[Fraction(1,4),Fraction(3,4)]
    root=run.parent
    p96,p93,p90,p88=(root/f'round-{i}' for i in (96,93,90,88))
    r96,r93=audited_parent(p96,R96_SHA),audited_parent(p93,R93_SHA)
    assert d['parent_R96_result_sha256']==R96_SHA and d['parent_R96_verification_sha256']==digest(p96/'verification.json')
    d90=checked_result(p90,R90_SHA)
    shared,A,b,target,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==d90['parent_224_raw_system_sha256']
    assert rank95([rat(v)+z for v,z in zip(shared.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==r96['first_fold_outer_nm']
    profiles,ends=exact_profiles(shared.model.coords)
    table=p90/d90['design_file']
    assert digest(table)==d90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    assert [a['design'] for a in d['cases']]==list(layouts)
    summary={}
    trials=points=retained=0
    for v in d['cases']:
        name=v['design']
        a,b0=(next(c for c in r['cases'] if c['design']==name) for r in (r93,r96))
        paths=(p93/a['proof'],p96/b0['chord_proof'],run/v['omission_proof'])
        assert tuple(map(digest,paths))==(a['proof_sha256'],b0['chord_proof_sha256'],v['omission_proof_sha256'])
        raw,chord,proof=map(read_json,paths)
        refs=layouts[name]
        assert len(refs)==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
        assert all(x['original_reference_indices']==refs for x in (raw,chord,proof))
        assert proof['source_R96_chord_proof_sha256']==b0['chord_proof_sha256']
        x,y,z=(t['certificates'] for t in (raw,chord,proof))
        assert set(x)==set(y)==set(z) and len(x)==2
        certs={k:check_certificate(refs,profiles,x[k],y[k],z[k],-score) for k in x}
        R=max(c['nominal_radius'] for c in certs.values())
        winners=[k for k,c in certs.items() if c['nominal_radius']==R]
        n=min(len(certs[k]['required']) for k in winners)
        m=min(len(certs[k]['sufficient']) for k in winners)
        assert winners==v['winning_certificates']==[b0['robustness_by_model']['chord_bounded']['certificate']]
        assert [n,m]==v['minimum_chords_to_preserve_exact_radius_bounds']==[102,102]
        assert R==decode(b0['robustness_by_model']['chord_bounded']['radius_exact_nm'])
        assert float(R)==v['full_chord_radius_nm']
        assert float(max(c['no_chords_radius'] for c in certs.values()))==v['no_chord_radius_nm']
        row={i:R-max(c['omission_upper'][int(i)] for c in certs.values()) for i in proof['layout_radius_drop_lower_exact_nm']}
        assert len(row)==v['chord_constraints']==len(certs[winners[0]]['required'])
        assert {i:encode_step(y0) for i,y0 in row.items()}==proof['layout_radius_drop_lower_exact_nm']
        strict=[y0 for y0 in row.values() if y0>0]
        assert len(strict)==v['single_omissions_with_strict_layout_loss']==102
        assert list(map(float,(min(strict),max(strict))))==v['strict_radius_drop_lower_bounds_range_nm']
        trials+=sum(c['trials'] for c in certs.values())
        points+=sum(c['positions_replayed'] for c in certs.values())
        retained+=sum(c['retained_chords_replayed'] for c in certs.values())
        summary[name]={'omission_proof_sha256':v['omission_proof_sha256'],'minimum_chords_bounds':[n,m],
                       'full_radius_nm':float(R),'single_omission_strict_loss':len(strict),
                       'radius_drop_lower_range_nm':list(map(float,(min(strict),max(strict))))}
    units=verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','layouts':summary,
            'verified_certificates':4,'omissions_checked':trials,'released_track_positions_replayed':points,
            'retained_chords_replayed':retained,'target_P95_nm':float(score),'original_readouts':d['original_readouts'],**units}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    v=verify(args.run,args.archive)
    atomic_json(args.output,v)
    print(json.dumps({'status':v['verification_status'],'omissions':v['omissions_checked'],
                      'released_track_positions':v['released_track_positions_replayed'],'retained_chords':v['retained_chords_replayed'],
                      'layouts':v['layouts']}))


if __name__=='__main__':
    main()
