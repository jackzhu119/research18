"""Replay R112's original-coordinate witness transfers and cached support bounds."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_bow_robustness import RAW_SHA, audited_parent, read_json
from verify_reference_pooled_design_witness import RESULT_SHA as R108_SHA, provenance, signed_rows
from verify_reference_query_cartesian_closure import RESULT_SHA as R110_SHA
from verify_reference_simultaneous_omissions import RESULT_SHA as R107_SHA
from verify_reference_single_exchange import RESULT_SHA as R109_SHA
from verify_reference_two_exchange_superdesign import RESULT_SHA as R111_SHA, profile, read_ancestors, support_read


RESULT_SHA = 'c6ec862615d60d856c1c19a13b2bf505bd9ce614952432b846aea8e34afda172'
MODES = ('feasible_witness_replay','line_segment_repair')
NAMES = ('R89_transported','R90_reoptimized')
ZERO,ONE = Fraction(0),Fraction(1)


def packed(v):
    return list(map(encode_step,v))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def label(a,b,cap):
    assert 0<a<=b
    if b<=cap:
        return 'attained'
    return 'excluded' if a>cap else 'unresolved'


def proof_templates(line,v,source):
    raw=signed_rows(line['t'])
    invalid,magnitude=profile(line,v)
    score=-dot(line['w'],v)
    assert magnitude==abs(score)
    clips=[]
    for name,a in (('zero',[ZERO]*len(v)),('all_constraints',line['base'])):
        U=-dot(line['w'],a)
        failure,_=profile(line,a)
        assert not failure
        for sign in (1,-1):
            adjustments={}
            for P,b,j in raw:
                if j is None:
                    continue
                goal=sign*sum(coeff*v[k] for k,coeff in P.items())
                if goal>b:
                    orig=sum(coeff*a[k] for k,coeff in P.items())
                    assert orig<=b<goal and j+1 not in adjustments
                    adjustments[j+1]=(b-orig)/(goal-orig)
            assert set(adjustments)==set(invalid)
            clips.append((name,sign,U,sign*score,adjustments))
    return (source,score,invalid,clips)


def apply_proof(state,kept,template,line,pool,allow_repair):
    k,v,bad,clipped=template
    intersection=bad&kept
    if not intersection:
        α,share,a,sign=ONE,abs(v),None,1 if v>=0 else -1
    elif not allow_repair:
        return 0
    else:
        options=[]
        for anchor,s,p,q,c in clipped:
            α=min(c[j] for j in intersection)
            options.append((p+(q-p)*α,α,anchor,s))
        share,α,a,sign=max(options)
    if share<=state['L']:
        return 0
    assert ZERO<=α<=ONE and share<=state['U']
    original=pool[k]
    if a is None:
        cast=[sign*x for x in original]
    else:
        anchor=line['base'] if a=='all_constraints' else [ZERO]*len(original)
        cast=[(1-α)*x+α*sign*y for x,y in zip(anchor,original,strict=True)]
    invalid,_=profile(line,cast)
    assert not invalid&kept and -dot(line['w'],cast)==share
    state['L']=share
    state['lower_witness']={'anchor':a,'sign':sign,'alpha_exact':encode_step(α),
                           'source':list(k) if isinstance(k,tuple) else k,'support_exact':encode_step(share)}
    return 1


def controls(v):
    t=[ZERO,Fraction(3,8),Fraction(5,8),ONE]
    base=[ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    y=[ZERO,-Fraction(1,2),Fraction(1,2),ZERO]
    line={'t':t,'w':[ZERO,ONE,-ONE,ZERO],'base':base}
    key='test'
    w=proof_templates(line,y,key)
    zero_pos=next(x for x in w[3] if x[0]=='zero' and x[1]==1)
    a=min(zero_pos[4].values())
    assert a==Fraction(15,32)==decode(v['zero_anchor_step_exact'])
    state={'L':Fraction(1,4),'U':ONE}
    assert not apply_proof(state,{1,2},w,line,{key:y},False)
    assert state['L']==decode(v['unrepaired_lower_exact'])
    assert apply_proof(state,{1,2},w,line,{key:y},True)
    assert state['L']==decode(v['restored_support_exact'])==a
    assert v['boundary_cases']==[label(a,a,t) for t in (a,Fraction(7,16))]==['attained','excluded']


def archived_inputs(root,old,head,r108,r109,r110,track):
    registry,points,seeds,sha,nrows,npos=read_ancestors(root,r108,r109,r110,track)
    assert old['original_ancestor_support_artifacts']==sha
    clips=[{(f'R108-R110:{j}',i):p for i,p in enumerate(P)} for j,P in enumerate(points)]
    seen={n:[{K for K,*_ in pack} for pack in registry[n]] for n in NAMES}
    prev=root/'round-111'
    verify=read_json(prev/'verification.json')
    attest={}
    for z in head['queries']:
        p=prev/z['file']
        h=digest(p)
        assert h==z['sha256']==verify['proof_files_sha256'][p.name]
        row=read_json(p)
        n,t=row['certificate'],row['track']
        w=track[n][t]
        assert row['original_reference_indices']==w['ids']
        a,y,L,R=support_read(w,row['retained_original_centers'],row['support'])
        nrows+=L
        npos+=R
        clips[t][p.name,0]=y
        seen[n][t].add(a[0])
        attest[p.name]=h
    assert attest==old['R111_support_artifacts'] and len(attest)==24
    assert old['archived_LPs']==94==sum(map(len,clips))
    return clips,seeds,seen,nrows,npos


def frontier(root,d,track,cert,seeds,known):
    p=root/'round-111'
    v=read_json(p/'verification.json')
    final=p/'verified-pending-additions.json'
    h=digest(final)
    assert h==v['proof_files_sha256'][final.name]
    assert d['original_frontier']=={'file':final.name,'sha256':h,'unresolved':35}
    z=read_json(final)
    assert z['original_R111_result_sha256']==R111_SHA
    q=decode(z['query_exact_nm'])
    assert z['query_exact_nm']==d['midpoint_radius_exact_nm']
    rows=[]
    threshold={}
    past={}
    for n in NAMES:
        model=cert[n]
        threshold[n]=model['norm']*(model['margin']/q-model['extra'])
        Q=z['certificates'][n]
        assert decode(Q['threshold_support_exact'])==threshold[n]
        seed=[{track[n][t]['ids'][i] for i in y} for t,y in enumerate(seeds[n])]
        assert seed==list(map(set,z['seed_designs'][n]))
        m,l=Q['counts']['excluded'],decode(Q['excluded_support_lower_exact'])
        past[n]=(m,l)
        assert Q['counts']['attained']==0 and l>threshold[n] and m+len(Q['unresolved'])==1275
        for u in Q['unresolved']:
            t=u['modified_track']
            P=u['added_original_centers']
            assert len(P)==2 and all(a==t and j not in seed[a] for a,j in P)
            selected=u['chosen_original_centers'][t]
            W=frozenset(i for i,j in enumerate(track[n][t]['ids']) if j in selected)
            assert len(W)==len(selected) and W not in known[n][t]
            assert set(selected)==seed[t]|{j for _,j in P}
            assert set(u['chosen_original_centers'][1-t])==seed[1-t]
            a,b=[tuple(map(decode,x)) for x in u['track_support_intervals_exact']]
            left,right=a if t==0 else b,b if t==0 else a
            totals=[x+y for x,y in zip(left,right,strict=True)]
            assert packed(totals)==u['combined_support_interval_exact'] and label(*totals,threshold[n])=='unresolved'
            upper=model['margin']/(model['extra']+totals[0]/model['norm'])
            rows.append({'name':n,'id':u['id'],'track':t,'local':W,'original':selected,'adds':P,'initial':left,
                         'unchanged':right,'upper':upper})
    assert len(rows)==35 and Counter((q['name'],q['track']) for q in rows)=={
        (NAMES[0],0):6,(NAMES[1],0):23,(NAMES[1],1):6}
    return sorted(rows,key=lambda x:(-x['upper'],x['name'],x['id'])),threshold,past


def interval(q,s,T):
    L,U=(a+b for a,b in zip((s['L'],s['U']),q['unchanged'],strict=True))
    return L,U,label(L,U,T)


def report(cases,states,cert,T,past):
    out={}
    for method,state in states.items():
        out[method]={}
        for n in NAMES:
            rows=[]
            for q in cases:
                if q['name']!=n:
                    continue
                s=state[n,q['id']]
                a,b,k=interval(q,s,T[n])
                rows.append({'id':q['id'],'modified_support_exact':packed((s['L'],s['U'])),
                             'support_interval_exact':packed((a,b)),'classification':k,
                             'lower_witness':s['lower_witness'],'source_LP':s['source_LP']})
            labels=Counter(q['classification'] for q in rows)
            old,lower=past[n]
            obj=min(lower,*[decode(row['support_interval_exact'][0]) for row in rows])
            z=cert[n]
            upper=z['margin']/(z['extra']+obj/z['norm'])
            out[method][n]={'counts':{'excluded':old+labels['excluded'],'attained':labels['attained'],
                                     'unresolved':labels['unresolved']},
                           'all_augmented_layouts_radius_upper_exact_nm':encode_step(upper),
                           'confirmed_two_exchange_designs_excluded':(old+labels['excluded'])*1275,'frontier':rows}
    return out


def verify(run,archive):
    d=checked_result(run,RESULT_SHA)
    root=run.parent
    core=Path(__file__).resolve().parent
    r108,r109,r110,r107,r111=[audited_parent(root/f'round-{n}',h) for n,h in (
        (108,R108_SHA),(109,R109_SHA),(110,R110_SHA),(107,R107_SHA),(111,R111_SHA))]
    s,j=[read_json(run/n) for n in ('status.json','job.json')]
    assert (s['pid'],s['identity'],s['return_code'])==(13014,'9346493',0)
    assert s['program']==j['program']==str(core/'p95_reference_pending_additions.py') and j['args']==[str(root/'round-111')]
    assert digest(Path(s['program']))==d['program_sha256'] and digest(archive)==d['raw_data_sha256']==RAW_SHA
    assert digest(core/'protocol.md')==digest(run/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    assert d['R111_result_sha256']==R111_SHA and d['R111_verification_sha256']==digest(root/'round-111'/'verification.json')
    cp=run/'checkpoint.json'
    assert digest(cp)==d['checkpoint_sha256'] and read_json(cp)=={**{k:v for k,v in d.items()
      if k not in ('analysis_status','wall_seconds','checkpoint_sha256')},'stage':'completed'}
    assert d['analysis_status']=='completed' and 0<d['wall_seconds']<=d['total_seconds']==120
    assert len(d['queries'])==d['distinct_support_solves']==21 and not d['stopped_for_time_budget']
    assert (d['selected_total_chords'],d['augmented_constraint_count'],d['per_LP_seconds'],d['reserve_seconds'])==(51,53,4,16)
    for k in ('original_readouts','first_fold_outer_nm','target_P95_exact_nm','midpoint_radius_exact_nm','original_reference_indices'):
        assert d[k]==r111[k]
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert len(set(d['original_reference_indices']))==112
    assert d['new_real_acquisitions']==d['new_independent_calibrations']==d['raw_rasters_rescored']==0
    controls(d['controls'])
    cert,track=provenance(root,r108,r107)
    points,seeds,seen,archive_rows,archive_positions=archived_inputs(root,d,r111,r108,r109,r110,track)
    cases,T,past=frontier(root,d,track,cert,seeds,seen)
    plan=run/d['query_plan']['file']
    assert plan.name=='query-plan.json' and digest(plan)==d['query_plan']['sha256']
    assert read_json(plan)=={'frontier':d['original_frontier'],'query_exact_nm':d['midpoint_radius_exact_nm'],
        'max_slots_per_arm':35,'methods':list(MODES),'cases':[
        {'certificate':q['name'],'id':q['id'],'track':q['track'],'added_original_centers':q['adds'],
         'radius_upper_exact_nm':encode_step(q['upper'])} for q in cases]}
    proofs={plan.name:d['query_plan']['sha256']}
    states={m:{(q['name'],q['id']):{'L':q['initial'][0],'U':q['initial'][1],'lower_witness':None,'source_LP':None}
               for q in cases} for m in MODES}
    cached={n:[[proof_templates(track[n][j],u,k) for k,u in points[j].items()] for j in (0,1)] for n in NAMES}
    accepted=0
    for q in cases:
        n,t,k=q['name'],q['track'],q['id']
        for arm in MODES:
            for w in cached[n][t]:
                accepted+=apply_proof(states[arm][n,k],q['local'],w,track[n][t],points[t],arm==MODES[1])
    init=report(cases,states,cert,T,past)
    assert init==d['initial_arms']
    query=iter(d['queries'])
    nrows,npos,real=0,0,0
    paid=Counter()
    for i,q in enumerate(cases,1):
        n,k,t=q['name'],q['id'],q['track']
        active=[m for m in MODES if interval(q,states[m][n,k],T[n])[2]=='unresolved']
        if not active:
            continue
        r=next(query)
        assert (r['plan_index'],r['certificate'],r['original_design_id'],r['track'],r['charged_methods'])==(i,n,k,t,active)
        f=run/r['file']
        h=digest(f)
        assert f.name==f'support-{n}-{k:04d}.json' and h==r['sha256']
        z=read_json(f)
        assert (z['certificate'],z['original_design_id'],z['track'],z['chosen_original_centers'],z['added_original_centers'])==(
            n,k,t,q['original'],q['adds'])
        model=track[n][t]
        assert z['original_readout_indices']==model['ids'] and r['solver_status']==z['support']['solver_status']==0
        (kept,L,U),p,nr,np=support_read(model,q['original'],z['support'])
        assert kept==q['local']
        proofs[f.name]=h
        points[t][f.name]=p
        nrows+=nr
        npos+=np
        real+=1
        peers={b:proof_templates(track[b][t],p,f.name) for b in NAMES}
        for arm in active:
            paid[arm]+=1
            left=states[arm][n,k]
            if L>left['L']:
                left['lower_witness']={'anchor':None,'sign':1,'alpha_exact':encode_step(ONE),'source':f.name,'support_exact':encode_step(L)}
                invalid,loss=profile(model,p)
                assert not invalid&kept and -dot(model['w'],p)==L==loss
            left['L']=max(left['L'],L)
            left['U']=min(left['U'],U)
            left['source_LP']=f.name
            assert left['L']<=left['U']
            for v in cases:
                if v['track']==t:
                    b,i=v['name'],v['id']
                    accepted+=apply_proof(states[arm][b,i],v['local'],peers[b],track[b][t],points[t],arm==MODES[1])
    assert next(query,None) is None and real==21 and set(proofs)=={plan.name,*[p.name for p in run.glob('support-*.json')]}
    assert dict(paid)==d['charged_support_slots']==dict(zip(MODES,(21,18),strict=True))
    z=report(cases,states,cert,T,past)
    assert z==d['comparison']
    counts={m:{n:e['counts'] for n,e in t.items()} for m,t in z.items()}
    closes={m:all(n['excluded']==1275 and n['attained']==n['unresolved']==0 for n in a.values()) for m,a in counts.items()}
    assert all(closes.values()) and closes==d['safe_required_exchanges_at_least_three']
    assert r110['one_exchange_excluded'] and d['inherited_pooled_interval_exact_nm']==r111['inherited_pooled_interval_exact_nm']
    assert d['inherited_pooled_interval_nm']==r111['inherited_pooled_interval_nm']
    assert read_json(run/'run.log')=={'analysis_status':'completed','query_count':21,
        'three_exchange_necessity':closes,'counts':counts}
    u=verify_acquisition_units(root)
    assert u['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert u['prior_R55_replay_ids']==d['prior_R55_replay_ids']
    upper={m:{n:float(decode(p['all_augmented_layouts_radius_upper_exact_nm'])) for n,p in q.items()} for m,q in z.items()}
    start={m:{n:r['counts'] for n,r in A.items()} for m,A in init.items()}
    return {'result_sha256':RESULT_SHA,'source_archive_sha256':RAW_SHA,'verification_status':'completed',
            **{k:d[k] for k in ('program_sha256','protocol_sha256','theory_sha256','checkpoint_sha256','original_readouts','wall_seconds')},
            'verification_implementation_sha256':digest(Path(__file__)),'proof_files_sha256':proofs,'proof_artifacts':len(proofs),
            'archive_LPs_replayed':94,'archive_original_rows':archive_rows,'archive_original_positions':archive_positions,
            'new_support_LPs_replayed':real,'new_support_rows_replayed':nrows,'new_support_positions_replayed':npos,
            'improving_witness_updates_replayed':accepted,'charged_slots':dict(paid),'initial_counts':start,'counts':counts,
            'optimistic_upper_nm':upper,'all_two_exchange_layouts_excluded':2*1275**2,
            'inherited_pooled_interval_nm':d['inherited_pooled_interval_nm'],**u}


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    v=verify(a.run.resolve(),a.archive)
    atomic_json(a.output,v)
    print(json.dumps({k:r for k,r in v.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
