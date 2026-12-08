"""Search fixed and pooled 51-row calibration designs, then certify their attainable radii."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from archive_equivalence import digest
from p95_reference_half_chord_budget import LP_SECONDS, lp_rows, support
from p95_reference_joint_chord_selection import finite_field
from p95_reference_pooled_budget import original_design, splits
from p95_shared_raw_rank_patterns import time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import ANCHORS, RAW_SHA, audited_parent, read_json
from verify_reference_pooled_budget import RESULT_SHA as R105_SHA
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA


R107_VERIFICATION_SHA = '1b40bbf4d7fadb68cc63c2a728d8163e4daaf4487e887bb4b0d5de01084ddacb'
R107_METHOD = 'fixed_count_signed_envelope'
METHODS = ('fixed_allocation','pooled_allocation')
ZERO, ONE = Fraction(0), Fraction(1)
FIXED = (27,24)
MIP_LIMIT, TOTAL_LIMIT, RESERVE = 18., 120., 16.


def number_list(values):
    return [encode_step(v) for v in values]


def dot(a,b):
    return sum((x*y for x,y in zip(a,b,strict=True)),ZERO)


def build_model(track, allocations, fixed):
    """Expose the common signed support dual and the linked count indicators."""
    scale = sum(z['zero'] for z in track)
    assert len(track)==2 and scale>0 and all(z['zero']>0 for z in track)
    col_lo, col_hi, col_type, objective = [], [], [], []
    ii, jj, vv, row_lo, row_hi = [], [], [], [], []

    def variables(number,lo,hi,integer,cost):
        start = len(col_hi)
        col_lo.extend([lo]*number)
        col_hi.extend([hi]*number)
        col_type.extend([int(integer)]*number)
        objective.extend([cost]*number)
        return range(start,start+number)

    def constrain(terms,lower=-np.inf,upper=np.inf):
        for j,v in terms:
            if v:
                ii.append(len(row_hi))
                jj.append(j)
                vv.append(float(v))
        row_lo.append(float(lower))
        row_hi.append(float(upper))

    select = variables(len(allocations),0.,1.,True,0.)
    if fixed is not None:
        assert fixed in allocations
        for j,k in enumerate(allocations):
            col_lo[select[j]]=col_hi[select[j]]=float(k==fixed)
    constrain(((j,1) for j in select),1,1)
    columns = []
    for line,z in enumerate(track):
        t,w = z['t'],z['w']
        n = len(t)
        k0 = n-2
        assert len(z['floor'])==k0+1 and all(0<=x<=z['zero'] for x in z['floor'])
        caps = [4*x*(1-x) for x in t]
        rows = lp_rows(t,range(1,n-1))
        cap = z['zero']/scale
        lam = variables(len(rows),0.,float(cap),False,1.)
        residue = variables(n,0.,float(cap),False,1.)
        kept = variables(k0,0.,1.,True,0.)
        coords = [[] for _ in t]
        chord = [[] for _ in range(k0)]
        for j,(kind,site,_,vector,rhs) in zip(lam,rows,strict=True):
            assert rhs>0
            for l,a in vector:
                coords[l].append((j,caps[l]*a/rhs))
            if kind=='chord':
                chord[site-1].append(j)
        for l,r in enumerate(residue):
            c = -w[l]*caps[l]/scale
            constrain(((r,-1),*((j,-a) for j,a in coords[l])),upper=-c)
            constrain(((r,-1),*coords[l]),upper=c)
        for site, linked in enumerate(chord):
            assert len(linked)==2
            constrain([*( (j,1) for j in linked), (kept[site],-cap)],upper=0)
        costs = [*((j,1) for j in lam),*((j,1) for j in residue)]
        constrain(costs,upper=cap)
        constrain((*costs,*((j,-z['floor'][pair[line]]/scale) for j,pair in zip(select,allocations,strict=True))),lower=0)
        constrain([*((j,1) for j in kept),*((j,-a[line]) for j,a in zip(select,allocations,strict=True))],0,0)
        columns.append({'kept':kept,'support':lam})
    A = coo_matrix((vv,(ii,jj)),shape=(len(row_hi),len(col_hi))).tocsr()
    L,H,xL,xH,c,integrality = map(np.asarray,(row_lo,row_hi,col_lo,col_hi,objective,col_type))
    matrix_hash = sha256()
    for block in (A.shape,A.indptr,A.indices,A.data,L,H,c,integrality):
        data = np.asarray(block,dtype='<i8' if np.issubdtype(np.asarray(block).dtype,np.integer) else '<f8')
        matrix_hash.update(data.tobytes())
    bounds_hash = sha256(np.vstack((xL,xH)).astype('<f8').tobytes()).hexdigest()
    return {'matrix':A,'lhs':L,'rhs':H,'bounds':Bounds(xL,xH),'objective':c,'integrality':integrality,
            'selectors':select,'columns':columns,'normalizer':scale,'matrix_sha256':matrix_hash.hexdigest(),
            'variable_bounds_sha256':bounds_hash}


def solve(model, allocations, fixed, seconds):
    A = model['matrix']
    start = time.monotonic()
    fit = milp(model['objective'],integrality=model['integrality'],bounds=model['bounds'],
               constraints=LinearConstraint(A,model['lhs'],model['rhs']),
               options={'time_limit':seconds,'mip_rel_gap':1.e-6})
    elapsed = time.monotonic()-start
    out = {'status':int(fit.status),'message':str(fit.message),'elapsed_seconds':elapsed,'time_limit':seconds,
           'shape':list(A.shape),'nonzeros':int(A.nnz),'matrix_sha256':model['matrix_sha256'],
           'variable_bounds_sha256':model['variable_bounds_sha256'],'normalizer_exact':encode_step(model['normalizer']),
           'normalized_incumbent':finite_field(fit,'fun'),'normalized_mip_dual_bound':finite_field(fit,'mip_dual_bound'),
           'mip_gap':finite_field(fit,'mip_gap'),'mip_node_count':finite_field(fit,'mip_node_count')}
    cand = None
    if fit.x is not None and np.all(np.isfinite(fit.x)):
        paths = [model['selectors'],*(line['kept'] for line in model['columns'])]
        binary = [fit.x[list(p)] for p in paths]
        values = [np.rint(v).astype(int) for v in binary]
        if all(np.all((r==0)|(r==1)) and np.max(np.abs(r-v),initial=0)<=1.e-6
               for v,r in zip(binary,values,strict=True)):
            marks = np.flatnonzero(values[0]).tolist()
            choices = [tuple(int(x)+1 for x in np.flatnonzero(v)) for v in values[1:]]
            pair = tuple(map(len,choices))
            if len(marks)==1 and pair==allocations[marks[0]] and (fixed is None or pair==fixed):
                cand = {'allocated_chords':list(pair),'kept_local':choices,'selected_selector':marks[0]}
    return cand,out


def bounds_for_design(track, selection):
    diagnostics = []
    lower,upper = ZERO,ZERO
    for z,K in zip(track,selection['kept_local'],strict=True):
        l,u,proof = support(z['t'],z['w'],K,z['base'],z['zero'])
        n = len(K)
        assert all(1<=j<len(z['ids'])-1 for j in K) and n==len(set(K))
        assert z['floor'][n]<=u and l<=u
        lower+=max(l,z['floor'][n])
        upper+=u
        diagnostics.append({'chosen_original_centers':[z['ids'][j] for j in K],
                            'original_reference_indices':z['ids'],'support_LP_limit_seconds':LP_SECONDS,
                            'inherited_support_lower_exact':encode_step(z['floor'][n]),'support':proof})
    assert 0<lower<=upper
    return lower,upper,diagnostics


def controls():
    t = [ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w = [ZERO,ONE,-ONE,ZERO]
    u = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    known = [ONE,Fraction(3,4),Fraction(15,32)]
    all_cases = splits(2,2,2)
    lines = [dict(t=t,ids=[4*i+j for j in range(4)],w=[q*weight for q in w],base=u,
                  zero=weight,floor=[weight*q for q in known]) for i,weight in enumerate((ONE,2*ONE))]
    exact = {a:known[a[0]]+2*known[a[1]] for a in all_cases}
    assert exact[(1,1)]==Fraction(9,4) and min(exact.values())==Fraction(31,16)
    output={}
    for method, fixed in zip(METHODS,((1,1),None),strict=True):
        model=build_model(lines,all_cases,fixed)
        pick,diag=solve(model,all_cases,fixed,2.)
        assert pick is not None and diag['status']==0
        lo,hi,proof=bounds_for_design(lines,pick)
        pair=tuple(pick['allocated_chords'])
        answer=exact[fixed] if fixed is not None else min(exact.values())
        assert exact[pair]==answer and lo<=answer<=hi and hi-lo<Fraction(1,10**9)
        assert pair==((1,1) if fixed is not None else (0,2))
        output[method]={'known_loss_exact':encode_step(answer),'chosen_allocation':list(pair),
                        'support_interval_exact':number_list((lo,hi)),
                        'chosen_original_centers':[q['chosen_original_centers'] for q in proof],
                        'matrix_sha256':diag['matrix_sha256'],'trial_bounds_sha256':diag['variable_bounds_sha256']}
    assert len({v['matrix_sha256'] for v in output.values()})==1
    return {'all_budget_losses_exact':[{'allocation':list(a),'loss_exact':encode_step(exact[a])} for a in all_cases],
            'controls':output}


def load_tracks(parent,prior,state):
    start = {'target_P95_exact_nm':prior['target_P95_exact_nm']}
    raw,slope,chord,profiles=original_design(parent.parent/'round-105',start)
    for f in ('original_reference_indices','source_proof_sha256_93_95_96_97'):
        assert start[f]==prior[f]
        state[f]=start[f]
    assert len(state['original_reference_indices'])==112
    tracks={}
    for name,row in raw['certificates'].items():
        c=chord['certificates'][name]
        u={i:decode(q) for i,*q in c['adverse_reference_error_per_nm']}
        sets={0:[],1:[]}
        for a in row['reference_rows']:
            i=a['index']
            k,t,h=profiles[i]
            assert k==a['track'] and h==decode(a['profile'])
            if k in sets:
                sets[k].append((t,i,decode(a['q_plus'])-decode(a['q_minus']),u[i]))
            else:
                assert i in ANCHORS and u[i]==0
        work=[]
        for k,v in sets.items():
            t,ids,a,b=map(list,zip(*sorted(v),strict=True))
            S0=decode(slope['certificates'][name]['tracks'][str(k)]['optimal_loss_exact'])
            f=list(map(decode,prior['all_track_lower_profiles_exact'][R107_METHOD][name][str(k)]))
            s=-dot(a,b)
            assert len(ids)-2==(53,49)[k] and len(f)==len(ids)-1
            assert s==decode(c['tracks'][str(k)]['chord_loss_exact']) and all(0<s<=l<=S0 for l in f)
            work.append({'t':t,'ids':ids,'w':a,'base':b,'zero':S0,'floor':f})
        tracks[name]=work
    return tracks


def radius_for(loss, certificate):
    h,n,d = (decode(certificate[x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact'))
    return h/(d+loss/n)


def summaries(state, original):
    old=original['comparison'][R107_METHOD]
    test=decode(original['midpoint_radius_exact_nm'])
    fixed=[r for r in old['bounds'] if r['allocation']==list(FIXED)]
    fixed_upper=max(decode(row['upper_exact_nm']) for row in fixed)
    fixed_lower=max(decode(row['lower_exact_nm']) for row in fixed)
    old_entire=list(map(decode,old['pooled_interval_exact_nm']))
    proved={m:[] for m in METHODS}
    for result in state['candidate_solves']:
        if result['attainable_lower_exact_nm'] is not None:
            proved[result['method']].append(decode(result['attainable_lower_exact_nm']))
    new_fixed=max([fixed_lower,*proved[METHODS[0]]])
    new_pool=max([new_fixed,old_entire[0],*proved[METHODS[1]]])
    assert new_fixed<=fixed_upper and new_pool<=old_entire[1]
    return {'fixed_interval_exact_nm':number_list((new_fixed,fixed_upper)),
            'fixed_interval_nm':list(map(float,(new_fixed,fixed_upper))),
            'pooled_interval_exact_nm':number_list((new_pool,old_entire[1])),
            'pooled_interval_nm':list(map(float,(new_pool,old_entire[1]))),
            'strict_reallocation_gain':new_pool>fixed_upper,
            'attains_original_query':new_pool>=test,'strict_original_query_counterexample':new_pool>test,
            'old_pooled_lower_exact_nm':encode_step(old_entire[0]),
            'valid_designs':{m:len(x) for m,x in proved.items()}}


def run(parent,out,started,prior,r105,state):
    tracks=load_tracks(parent,prior,state)
    allocations=splits(53,49,51)
    assert len(allocations)==50 and FIXED in allocations
    plans=[]
    for name,lines in tracks.items():
        a=build_model(lines,allocations,FIXED)
        b=build_model(lines,allocations,None)
        assert a['matrix_sha256']==b['matrix_sha256'] and a['variable_bounds_sha256']!=b['variable_bounds_sha256']
        plans.extend((n,name,s) for n,s in zip(METHODS,(a,b),strict=True))
    plan=out/'query-plan.json'
    plan_rows=[{'method':m,'certificate':n,'matrix_sha256':x['matrix_sha256'],
                'variable_bounds_sha256':x['variable_bounds_sha256'],'matrix_shape':list(x['matrix'].shape)}
               for m,n,x in plans]
    atomic_json(plan,{'plans':plan_rows,'allowed_allocations':allocations,'fixed_allocation':FIXED,
                      'midpoint_radius_exact_nm':prior['midpoint_radius_exact_nm']})
    state['query_plan']={'file':plan.name,'sha256':digest(plan),'solves':len(plans)}
    state['endpoints']=summaries(state,prior)
    ck=out/'checkpoint.json'
    atomic_json(ck,{**state,'stage':'plan_frozen'})
    prior_table={(r['certificate'],tuple(r['allocation'])):r for r in prior['comparison'][R107_METHOD]['bounds']}
    for j,(method,name,model) in enumerate(plans,1):
        if j%2==1 and TOTAL_LIMIT-(time.monotonic()-started)<2*(MIP_LIMIT+2*LP_SECONDS)+RESERVE:
            break
        fixed=FIXED if method==METHODS[0] else None
        candidate,fit=solve(model,allocations,fixed,MIP_LIMIT)
        p=None
        reachable=None
        if candidate is not None:
            L,U,proof=bounds_for_design(tracks[name],candidate)
            certificate=r105['certificates'][name]
            x,y=(radius_for(a,certificate) for a in (U,L))
            bounds=prior_table[name,tuple(candidate['allocated_chords'])]
            assert 0<x<=y and x<=decode(bounds['upper_exact_nm'])
            p={**candidate,'combined_support_exact':number_list((L,U)),'radius_interval_exact_nm':number_list((x,y)),
               'radius_interval_nm':list(map(float,(x,y))),'tracks':proof}
            reachable=encode_step(x)
        artifact=out/f'design-{j}-proof.json'
        atomic_json(artifact,{'query':j,'method':method,'certificate':name,'MIP_diagnostic':fit,'candidate':p})
        state['candidate_solves'].append({'query':j,'method':method,'certificate':name,'file':artifact.name,
            'sha256':digest(artifact),'mip_status':fit['status'],'attainable_lower_exact_nm':reachable,
            'allocation':None if p is None else p['allocated_chords']})
        state['endpoints']=summaries(state,prior)
        atomic_json(ck,{**state,'stage':'candidate_verified'})
    atomic_json(ck,{**state,'stage':'completed'})


def main():
    sys.set_int_max_str_digits(20000)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    started=time.monotonic()
    parent,out=args.parent,args.output
    prior=audited_parent(parent,R107_SHA)
    r105=audited_parent(parent.parent/'round-105',R105_SHA)
    assert digest(parent/'verification.json')==R107_VERIFICATION_SHA
    assert prior['raw_data_sha256']==r105['raw_data_sha256']==RAW_SHA and prior['new_real_acquisitions']==0
    core=Path(__file__).resolve().parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keep=('raw_data_sha256','target_P95_exact_nm','midpoint_radius_exact_nm','original_readouts','first_fold_outer_nm',
          'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state={k:prior[k] for k in keep}
    state.update(R107_result_sha256=R107_SHA,R107_verification_sha256=R107_VERIFICATION_SHA,R105_result_sha256=R105_SHA,
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 selected_total_chords=51,per_MIP_limit_seconds=MIP_LIMIT,per_support_LP_seconds=LP_SECONDS,
                 total_seconds=TOTAL_LIMIT,reserve_seconds=RESERVE,candidate_solves=[],new_independent_calibrations=0,raw_rasters_rescored=0)
    ck=out/'checkpoint.json'
    atomic_json(ck,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_LIMIT-(time.monotonic()-started)))
    try:
        state['controls']=controls()
        run(parent,out,started,prior,r105,state)
        outcome='completed' if len(state['candidate_solves'])==4 else 'paired_slot_budget_exhausted'
    except TimeoutError:
        state=read_json(ck)
        outcome='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    result={**state,'analysis_status':outcome,'checkpoint_sha256':digest(ck),'wall_seconds':time.monotonic()-started}
    atomic_json(out/'results.json',result)
    endpoint=state.get('endpoints',{})
    print(json.dumps({'analysis_status':outcome,'completed_MIPs':len(state['candidate_solves']),
                      'fixed_interval_nm':endpoint.get('fixed_interval_nm'),
                      'pooled_interval_nm':endpoint.get('pooled_interval_nm'),
                      'strict_original_query_counterexample':endpoint.get('strict_original_query_counterexample')}),flush=True)


if __name__=='__main__':
    main()
