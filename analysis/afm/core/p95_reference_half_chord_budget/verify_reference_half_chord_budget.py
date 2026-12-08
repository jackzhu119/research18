"""Verify R98 without re-solving: recover exact rows, support bounds, and ordering."""

import argparse
from fractions import Fraction
from itertools import combinations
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
from verify_reference_bow_robustness import (ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS,
    audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA


RESULT_SHA='3c3ebfdb52ea1784f8a7917841a3348c3f701b08f5de6067174ab911bb98a4c2'
ZERO=Fraction(0)
ONE=Fraction(1)
QUOTAS=(27,24)
METHODS=('ranked_omission_loss','minimax_coverage')


def covering_distance(t,selected):
    anchors=[t[i] for i in (0,*selected,len(t)-1)]
    return max(min(abs(x-y) for y in anchors) for x in t)


def verify_selection(line,indices,impact,cover,ranked,r):
    n=len(line)
    location={i:j for j,i in enumerate(indices)}
    a,b=sorted(location[i] for i in cover),sorted(location[i] for i in ranked)
    assert len(set(a))==len(set(b))==len(cover)==len(ranked)
    assert all(0<i<n-1 for i in a+b)
    assert set(ranked)==set(sorted(indices[1:-1],key=lambda i:(-impact[i],i))[:len(a)])
    actual=covering_distance(line,a)
    assert actual==decode(r['minimax_coverage'])<=decode(r['ranked_omission_loss'])==covering_distance(line,b)
    # With a strict radius, compute the fewest consecutive segments from left to right.
    if actual:
        hops=[0]+[n+1]*(n-1)
        for j in range(1,n):
            for i in range(j):
                valid=all(min(line[k]-line[i],line[j]-line[k])<actual for k in range(i+1,j))
                if valid:
                    hops[j]=min(hops[j],hops[i]+1)
        assert hops[-1]>len(a)+1


def verify_track(t,idx,a,selected,base,no_chord,out):
    h=[r-l for l,r in zip(t[:-1],t[1:],strict=True)]
    assert t[0]==0 and t[-1]==1 and all(d>0 for d in h)
    f=[4*x*(1-x) for x in t]
    assert idx==out['reference_indices'] and sorted(selected)==out['chosen_chord_centers']
    raw_rows=[]
    for j,d in enumerate(h):
        raw_rows.append(('adjacent',j,((j,-ONE),(j+1,ONE)),4*d))
    for j,i in enumerate(idx):
        if i in selected:
            left,right=h[j-1:j+1]
            raw_rows.append(('chord',j,((j-1,right/(left+right)),(j,-ONE),(j+1,left/(left+right))),4*left*right))
    rows=[((name,j,s),tuple((k,s*p) for k,p in terms),b)
          for name,j,terms,b in raw_rows for s in (1,-1)]
    assert [list(tag) for tag,_,_ in rows]==out['signed_row_order']
    assert out['solver_status']==0

    def prod(c,u):
        return sum((v*u[j] for j,v in c),ZERO)

    def objective(u):
        return -sum((w*v for w,v in zip(a,u,strict=True)),ZERO)

    trial=list(map(decode,out['primal_at_unit_endpoints_exact']))
    assert len(trial)==len(idx) and trial[0]==trial[-1]==0
    probes=[(b,prod(v,trial)) for _,v,b in rows]+list(zip(f,map(abs,trial),strict=True))
    alpha=min([ONE]+[cap/x for cap,x in probes if x>cap])
    assert 0<alpha<=1 and alpha==decode(out['primal_shrink_exact'])
    valid=[alpha*x for x in trial]
    assert objective(base)>=0 and all(abs(v)<=b for v,b in zip(base,f,strict=True))
    assert all(prod(c,base)<=b for _,c,b in rows)
    u=list(map(decode,out['adverse_errors_exact']))
    assert u==(valid if out['witness_source']=='rational_primal' else base)
    assert len(u)==len(idx) and u[0]==u[-1]==0
    assert all(abs(v)<=b for v,b in zip(u,f,strict=True)) and all(prod(c,u)<=b for _,c,b in rows)
    L=objective(u)
    assert L==max(objective(base),objective(valid))
    lam=list(map(decode,out['dual_inequality_multipliers_exact']))
    assert len(lam)==len(rows) and all(x>=0 for x in lam)
    coeff=[-v for v in a]
    cost=ZERO
    for x,(_,terms,b) in zip(lam,rows,strict=True):
        cost+=x*b
        for j,v in terms:
            coeff[j]-=x*v
    D=cost+sum((cap*abs(c) for cap,c in zip(f,coeff,strict=True)),ZERO)
    assert D==decode(out['dual_support_upper_exact'])
    U=min(no_chord,D)
    assert 0<=L<=U and [L,U]==list(map(decode,out['max_loss_interval_exact']))
    assert [float(L),float(U)]==out['max_loss_interval']
    return L,U,len(rows),len(u)


def verify_cert(B,g,profile,refs,selection,origin,old95,old96,result,tau):
    assert origin['source_certificate_sha256']==result['certificate_sha256']==old96['source_certificate_sha256']
    norm=decode(origin['direction_l1_exact'])
    L=decode(origin['nominal_distance_lower_exact_nm'])
    assert L==decode(old96['nominal_distance_lower_exact_nm'])>tau>0
    assert norm==decode(old96['l1_direction_exact'])==decode(old95['l1_direction_exact'])>0
    refrows=origin['reference_rows']
    assert refs==[r['index'] for r in refrows]==[r[0] for r in old96['adverse_reference_error_per_nm']]
    theta=B.getcol(B.shape[1]-1).toarray().ravel()
    assert not np.any(theta[2*len(refs):])
    groups={k:[] for k in TRACKS}
    rho=eps=ZERO
    for j,(row,old) in enumerate(zip(refrows,old96['adverse_reference_error_per_nm'],strict=True)):
        i=row['index']
        line,t,f=profile[i]
        a,b=decode(row['q_plus']),decode(row['q_minus'])
        v=decode(old[1:])
        assert a<=0 and b<=0 and abs(v)<=f and f==decode(row['profile'])
        ng=g.theta_signals[i]
        p,q=map(rat,theta[2*j:2*j+2])
        assert p==-q==rat(float(ng)) and abs(p-ng)==decode(row['raw_float_theta_delta'])
        rho+=(a-b)*p
        eps-=abs(p-ng)*(a+b)
        if line in groups:
            groups[line].append((t,i,a-b,v))
        else:
            assert i in ANCHORS and v==0
    gamma=profile[PEAK][2]
    G=gamma*abs(rho)/norm
    H=gamma*eps/norm
    assert -rho==decode(origin['theta_residual_exact']) and gamma==decode(origin['theta_cap_growth_per_nm_exact'])
    assert G==decode(old96['theta_expansion_loss_exact']) and H==decode(old96['outward_rounding_loss_exact'])
    h=[]
    for k,rows in groups.items():
        t,i,a,u=map(list,zip(*sorted(rows),strict=True))
        assert -sum(x*y for x,y in zip(a,u,strict=True))==decode(old96['tracks'][str(k)]['chord_loss_exact'])
        h.append(verify_track(t,i,a,selection[str(k)],u,decode(old95['tracks'][str(k)]['optimal_loss_exact']),result['tracks'][str(k)]))
    lo,hi,rows,pts=map(sum,zip(*h,strict=True))
    radii=[(L-tau)/(G+H+s/norm) for s in (hi,lo)]
    assert radii==list(map(decode,result['radius_interval_exact_nm']))
    assert result['radius_interval_nm']==list(map(float,radii))
    assert decode(old95['models']['adjacent_slope_bounded']['radius_exact_nm'])<=radii[0]<=radii[1]
    assert radii[1]<=decode(old96['models']['chord_bounded']['radius_exact_nm'])
    return radii,rows,pts


def verify(run,archive):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).parent
    assert digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'p95_reference_half_chord_budget.py')==d['program_sha256']
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core/'theory.md')==d['theory_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and read_json(ck)['cases']==d['cases']
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120.
    assert d['main_LP_reoptimizations']==0 and d['small_support_LP_seconds']==4.
    for name,x in zip(('zero','one','full'),(ONE,Fraction(3,4),Fraction(15,32)),strict=True):
        a,b=map(decode,d['controls']['adverse_loss_intervals_exact'][name])
        assert a<=x<=b and b-a<=Fraction(1,10**9)
    t=[ZERO,Fraction(1,7),Fraction(3,8),Fraction(5,8),Fraction(6,7),ONE]
    assert covering_distance(t,d['controls']['coverage_indices'])==decode(d['controls']['cover_radius_exact'])
    assert decode(d['controls']['cover_radius_exact'])==min(covering_distance(t,x) for x in combinations(range(1,5),2))
    root=run.parent
    parent=root/'round-97'
    p93,p95,p96,p97=(audited_parent(root/f'round-{n}',sha) for n,sha in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True))
    assert d['parent_R97_result_sha256']==R97_SHA and d['parent_R97_verification_sha256']==digest(parent/'verification.json')
    r90=checked_result(root/'round-90',R90_SHA)
    p88=root/'round-88'
    shared,A,b,target,_,_,score,_,pool,ids,*_=stock_coverage(p88,checked_result(p88,R88_SHA))
    assert model_digest(A,b,shared.caps)==r90['parent_224_raw_system_sha256']
    assert rank95([rat(v)+z for v,z in zip(shared.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert -float(score)==d['sign_margin_nm'] and d['first_fold_outer_nm']==p97['first_fold_outer_nm']
    profile,ends=exact_profiles(shared.model.coords)
    table=root/'round-90'/r90['design_file']
    assert digest(table)==r90['design_sha256']
    with np.load(table,allow_pickle=False) as z:
        np.testing.assert_array_equal(pool,z['original_224_reference_indices'])
        np.testing.assert_array_equal(ids,z['original_constraint_input_indices'])
        layouts={k:z[k].tolist() for k in ('restricted_dual_support','nested_equal_coverage')}
    result={}
    count_rows=count_pts=count_lp=0
    assert [v['design'] for v in d['cases']]==list(layouts)
    for lay in d['cases']:
        name=lay['design']
        p=run/lay['half_chord_proof']
        assert digest(p)==lay['half_chord_proof_sha256']
        q=read_json(p)
        refs=layouts[name]
        assert refs==q['original_reference_indices'] and len(refs)==lay['reference_readouts']==112
        assert set((*ends,*ANCHORS,PEAK))<=set(refs)
        assert lay['chords_by_track']==list(QUOTAS) and lay['chords_per_rule']==sum(QUOTAS)
        data=[]
        digests=[]
        for r,n,field in zip((p93,p95,p96,p97),(93,95,96,97),('proof','chain_proof','chord_proof','omission_proof'),strict=True):
            row=next(i for i in r['cases'] if i['design']==name)
            source=root/f'round-{n}'/row[field]
            assert digest(source)==row[field+'_sha256']
            z=read_json(source)
            assert z['original_reference_indices']==refs
            data.append(z)
            digests.append(row[field+'_sha256'])
        assert digests==q['source_proof_sha256_93_95_96_97']
        raw,slope,chord,omission=data
        atom={int(i):decode(v) for i,v in omission['layout_radius_drop_lower_exact_nm'].items()}
        for k,n in zip(TRACKS,QUOTAS,strict=True):
            order=sorted((profile[i][1],i) for i in refs if profile[i][0]==k)
            t,i=map(list,zip(*order,strict=True))
            a,b0=(q['selection_rules'][m]['selected_chord_centers'][str(k)] for m in METHODS)
            assert len(a)==len(b0)==n
            verify_selection(t,i,atom,b0,a,q['coverage_distance_exact_by_track'][str(k)])
        assert len(atom)==102
        keep=np.repeat((ids>=702)|np.isin(ids,refs),2)
        B=A[keep].tocsr()
        r=next(v for v in r90['cases'] if v['design']==name)
        assert model_digest(B,b[keep],shared.caps)==r['original_row_mask_sha256']
        R0=max(decode(v['no_chords_radius_exact_nm']) for v in omission['certificates'].values())
        Rn=max(decode(v['all_chords_radius_exact_nm']) for v in omission['certificates'].values())
        assert float(R0)==lay['no_chords_radius_nm'] and float(Rn)==lay['all_chords_radius_nm']
        out={}
        for method in METHODS:
            rule=q['selection_rules'][method]
            assert set(rule['certificates'])==set(raw['certificates']) and len(rule['certificates'])==2
            certs=[]
            for k,z in rule['certificates'].items():
                beta,rows,points=verify_cert(B,shared.model,profile,refs,rule['selected_chord_centers'],raw['certificates'][k],
                                             slope['certificates'][k],chord['certificates'][k],z,-score)
                certs.append(beta)
                count_rows+=rows
                count_pts+=points
                count_lp+=2
            low,high=map(max,zip(*certs,strict=True))
            assert R0<=low<=high<=Rn
            gains=[(x-R0)/(Rn-R0) for x in (low,high)]
            entry=lay['methods'][method]
            assert entry['radius_interval_exact_nm']==[encode_step(low),encode_step(high)]
            assert entry['radius_interval_nm']==[float(low),float(high)]
            assert entry['gain_fraction_interval_exact']==list(map(encode_step,gains))
            assert entry['gain_fraction_interval']==list(map(float,gains))
            out[method]=(low,high)
        a,c=(out[k] for k in METHODS)
        seen=METHODS[0] if a[0]>c[1] else METHODS[1] if c[0]>a[1] else 'unresolved'
        assert seen==lay['larger_certified_interval']
        result[name]={'half_chord_proof_sha256':lay['half_chord_proof_sha256'],'methods':lay['methods'],
                      'larger_certified_interval':seen}
    group=verify_acquisition_units(root)
    assert group['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert group['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and group['new_real_acquisitions']==d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','layouts':result,
            'support_LPs_replayed':count_lp,'signed_rows_replayed':count_rows,'witness_positions_replayed':count_pts,
            'target_P95_nm':float(score),'original_readouts':d['original_readouts'],**group}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    v=verify(a.run,a.archive)
    atomic_json(a.output,v)
    print(json.dumps({'status':v['verification_status'],'support_lp':v['support_LPs_replayed'],'rows':v['signed_rows_replayed'],
                      'positions':v['witness_positions_replayed'],'intervals_nm':{k:{n:x['radius_interval_nm'] for n,x in c['methods'].items()}
                                                                                 for k,c in v['layouts'].items()}}))


if __name__=='__main__':
    main()
