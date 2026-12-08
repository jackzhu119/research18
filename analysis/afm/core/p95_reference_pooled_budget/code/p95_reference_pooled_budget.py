"""Reuse validated reference-error witnesses to bound all splits of 51 chords."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import ONE, QUOTAS, TOTAL_BUDGET, ZERO, dot, lp_rows, read_sources
from p95_reference_omission_vertex_cover import clique_decision, replay
from p95_shared_raw_rank_patterns import model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, TRACKS, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_cut_compression import RESULT_SHA as R103_SHA
from verify_reference_exact_pair_omissions import RESULT_SHA as R104_SHA
from verify_reference_half_chord_budget import RESULT_SHA as R98_SHA
from verify_reference_joint_chord_selection import RESULT_SHA as R99_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_omission_vertex_cover import RESULT_SHA as R101_SHA
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


LABEL = 'restricted_dual_support'
METHODS = ('archived_thresholds','segment_breakpoints')
TOTAL_CHORDS = sum(QUOTAS)


def plane(t,ids,w,origin,end):
    assert len(t)==len(ids)==len(w)==len(origin)==len(end) and t[0]==0 and t[-1]==1
    for y in (origin,end):
        assert y[0]==y[-1]==0 and all(abs(v)<=4*x*(1-x) for x,v in zip(t,y,strict=True))
    delta = [v-u for u,v in zip(origin,end,strict=True)]
    hits = {}
    for kind,j,_,terms,cap in lp_rows(t,range(1,len(t)-1)):
        u = sum(c*origin[k] for k,c in terms)
        v = sum(c*end[k] for k,c in terms)
        assert u<=cap
        if v>cap:
            assert kind=='chord' and u<v and j not in hits
            hits[j] = (cap-u)/(v-u)
    actual = []
    cuts = sorted({ONE,*hits.values()})
    for s in cuts:
        E = tuple(sorted(ids[j] for j,q in hits.items() if q<s))
        loss = -dot(w,origin)-s*dot(w,delta)
        actual.append((s,E,loss))
    return actual


def add_witness(library,group,lower,source):
    c = tuple(sorted(group))
    assert len(c) in (1,2) and len(c)==len(set(c))
    if c not in library or lower>decode(library[c]['support_exact']):
        library[c] = {'omission_centers':list(c),'support_exact':encode_step(lower),'source':source}


def complement(ids,library,goal):
    lookup = {i:j for j,i in enumerate(ids)}
    free = (1<<len(ids))-1
    blocked = []
    for group,lower in library.items():
        if lower<goal:
            continue
        if len(group)==1:
            free &= ~(1<<lookup[group[0]])
        else:
            blocked.append(tuple(lookup[i] for i in group))
    adjacency = [free^(1<<j) if free&(1<<j) else 0 for j in range(len(ids))]
    for i,j in blocked:
        adjacency[i] &= ~(1<<j)
        adjacency[j] &= ~(1<<i)
    return free,adjacency


def support_floors(ids,bank,fallback):
    value = {p:decode(v['support_exact']) for p,v in bank.items()}
    levels = sorted(set(value.values()))
    geom = {}
    profile = []
    for k,initial in enumerate(fallback):
        need = len(ids)-k
        low,high = bisect_right(levels,initial)-1,len(levels)
        bad = good = None
        while low+1<high:
            j = (low+high)//2
            if j not in geom:
                geom[j] = complement(ids,value,levels[j])
            free,adj = geom[j]
            p = clique_decision(adj,free,need)
            if p['omitted_mask'] is None:
                low,bad = j,{'level_exact':encode_step(levels[j]),'proof':p}
            else:
                high,good = j,{'level_exact':encode_step(levels[j]),'proof':p}
        floor = initial if bad is None else decode(bad['level_exact'])
        assert floor>=initial
        for c in (bad,good):
            if c is not None:
                free,adj = complement(ids,value,decode(c['level_exact']))
                replay(adj,free,need,c['proof'])
        profile.append({'quota':k,'fallback_exact':encode_step(initial),'lower_exact':encode_step(floor),
                        'exclusion':bad,'next_cover':good})
    assert all(decode(a['lower_exact'])>=decode(b['lower_exact']) for a,b in zip(profile[:-1],profile[1:],strict=True))
    return profile


def splits(n0,n1,budget):
    return [(j,budget-j) for j in range(max(0,budget-n1),min(n0,budget)+1)]


def controls():
    t = [Fraction(i,4) for i in range(5)]
    p = [ZERO,Fraction(7,10),Fraction(-1,10),Fraction(3,10),ZERO]
    s = plane(t,list(range(5)),[ZERO,-ONE,ZERO,ZERO,ZERO],[ZERO]*5,p)
    assert s==[(Fraction(1,3),(),Fraction(7,30)),(Fraction(5,12),(1,),Fraction(7,24)),
               (Fraction(5,7),(1,2),Fraction(1,2)),(ONE,(1,2,3),Fraction(7,10))]
    ids = [10,20,30,40]
    e = {(10,):1,(20,):3,(10,30):4,(20,40):2,(30,40):5}
    bank = {k:{'support_exact':encode_step(Fraction(v))} for k,v in e.items()}
    rows = support_floors(ids,bank,[ZERO]*5)
    exact = [min(max([0]+[x for S,x in e.items() if not set(S).intersection(K)]) for K in combinations(ids,k)) for k in range(5)]
    assert exact==[decode(a['lower_exact']) for a in rows]
    u,v = [6,4,1],[8,5,1]
    combined = min(u[i]+v[j] for i,j in splits(2,2,2))
    assert combined==7 and u[1]+v[1]==9
    return {'strict_breakpoints':[[encode_step(q),list(E),encode_step(loss)] for q,E,loss in s],
            'four_center_profiles':exact,'toy_fixed_support':9,'toy_pooled_support':combined}


def source_record(run,filename,seal,metadata=None):
    f = run/filename
    assert digest(f)==seal
    return read_json(f),{'file':f.name,'sha256':seal,**(metadata or {})}


def original_design(run,state):
    p = run.parent
    s88 = p/'round-88'
    stock,A,b,_,_,_,score,*_ = stock_coverage(s88,checked_result(s88,R88_SHA))
    r90 = checked_result(p/'round-90',R90_SHA)
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    assert state['target_P95_exact_nm']==encode_step(score) and score<0
    early = [audited_parent(p/f'round-{k}',h) for k,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,zero,chord,omit),seals = read_sources(early,p,LABEL)
    prof,ends = exact_profiles(stock.model.coords)
    refs = raw['original_reference_indices']
    assert len(refs)==112 and set((*ends,*ANCHORS,PEAK))<=set(refs)
    assert all(x['original_reference_indices']==refs for x in (zero,chord,omit))
    state['source_proof_sha256_93_95_96_97'] = seals
    state['original_reference_indices'] = refs
    return raw,zero,chord,prof


def load_historical(run):
    tags = (98,99,100,101,102,103)
    keys = (R98_SHA,R99_SHA,R100_SHA,R101_SHA,R102_SHA,R103_SHA)
    dirs = {k:run.parent/f'round-{k}' for k in tags}
    data = {k:audited_parent(dirs[k],h) for k,h in zip(tags,keys,strict=True)}
    proof = {}
    for n,x in ((98,'half_chord_proof'),(99,'joint_chord_proof')):
        v = next(z for z in data[n]['cases'] if z['design']==LABEL)
        proof[n] = source_record(dirs[n],v[x],v[x+'_sha256'],{'round':n})
    return dirs,data,proof


def add_support(L,item,selected,source,known_cut=None):
    lo,hi = map(decode,item['max_loss_interval_exact'])
    assert lo<=hi
    L.append({'selected':sorted(selected),'proof':item,'source':source,'cut':known_cut})


def historical_supports(run,dirs,data,proof,old,name,k,ids):
    gathered = []
    tag = str(k)
    for label in sorted(proof[98][0]['selection_rules']):
        node = proof[98][0]['selection_rules'][label]
        p = node['certificates'][name]['tracks'][tag]
        chosen = node['selected_chord_centers'][tag]
        assert p['chosen_chord_centers']==chosen and p['reference_indices']==ids
        add_support(gathered,p,chosen,{**proof[98][1],'strategy':label})
    t99 = proof[99][0]['certificates'][name]['tracks'][tag]
    assert t99['reference_indices']==ids
    candidate = t99['candidate']
    if candidate is not None and not candidate['reused_R98_rule']:
        add_support(gathered,candidate['certificate'],candidate['selected_chord_centers'],proof[99][1])
    if name=='R89_transported':
        meta = data[102]['tracks'][tag]
        node,src = source_record(dirs[102],meta['proof'],meta['proof_sha256'],{'round':102})
        assert node['reference_indices']==ids
        for j,item in enumerate(node['iterations'],1):
            add_support(gathered,item['support_proof'],item['cover']['selected_original_centers'],{**src,'iteration':j},item.get('new_cut'))
        if k==1:
            for method,v in data[103]['methods'].items():
                for q in v['queries']:
                    item,src = source_record(dirs[103],q['support'],q['support_sha256'],{'round':103,'strategy':method})
                    add_support(gathered,item['support_proof'],item['retained_original_centers'],src,item.get('new_cut'))
            for q in old['queries']:
                item,src = source_record(run,q['file'],q['sha256'],{'round':104})
                add_support(gathered,item['support_proof'],item['retained_original_centers'],src,item.get('new_cut'))
    return gathered


def retained_support(ids,record,full,none,options):
    refs = set(ids[1:-1])
    choices = [(none,[],{'round':95}),(full,sorted(refs),{'round':96})]
    baseline = {}
    upper = []
    for i,x in record['single_release_gains_exact'].items():
        add_witness(baseline,[int(i)],full+decode(x),{'round':100})
    for x in record['pairs']:
        add_witness(baseline,x['original_centers'],full+decode(x['joint_gain_exact']),{'round':100})
    for item in options:
        kept = item['selected']
        hi = decode(item['proof']['max_loss_interval_exact'][1])
        assert set(kept)<=refs and full<=hi<=none
        choices.append((hi,kept,item['source']))
        c = item['cut']
        if c and len(c['violated_original_centers'])<=2:
            add_witness(baseline,c['violated_original_centers'],decode(c['support_exact']),item['source'])
    for k in range(len(refs)+1):
        val,selected,src = min((x for x in choices if len(x[1])<=k),key=lambda x:(x[0],len(x[1]),x[1]))
        filled = sorted([*selected,*sorted(refs-set(selected))[:k-len(selected)]])
        upper.append({'upper_exact':encode_step(val),'retained_original_centers':filled,
                      'proof_original_centers':selected,'source':src})
    return baseline,upper


def track_libraries(t,ids,w,base,none,atlas,options,legacy,k):
    full = -dot(w,base)
    assert ids==atlas['original_reference_indices'] and full==decode(atlas['base_loss_exact'])>0
    baseline,upper = retained_support(ids,atlas,full,none,options)
    extension = dict(baseline)
    for a in options:
        p = a['proof']
        y = list(map(decode,p['adverse_errors_exact']))
        assert -dot(w,y)==decode(p['max_loss_interval_exact'][0])>=full
        for s,E,q in plane(t,ids,w,base,y):
            if len(E) in (1,2):
                add_witness(extension,E,q,{**a['source'],'line_parameter_exact':encode_step(s)})
            elif not E:
                assert q<=full
    inherited = [max(full,legacy) if j<=QUOTAS[k] else full for j in range(len(ids)-1)]
    assert all(x<=decode(y['upper_exact']) for x,y in zip(inherited,upper,strict=True))
    return {'full_exact':encode_step(full),'zero_chord_exact':encode_step(none),'centers':ids[1:-1],
            'inherited_lower_exact':list(map(encode_step,inherited)),'upper_witnesses':upper,
            'archived_primal_vectors':len(options),'strict_new_scores':sum(p not in baseline or
                    decode(z['support_exact'])>decode(baseline[p]['support_exact']) for p,z in extension.items())},baseline,extension


def combine(out,state,phase):
    test = decode(state['midpoint_radius_exact_nm'])
    inherited = decode(state['R104_fixed_interval_exact_nm'][0])
    sizes = state['internal_centers_per_track']
    allowed = splits(*sizes,TOTAL_CHORDS)
    assert len(allowed)==50 and tuple(QUOTAS) in allowed
    result = {}
    for method in METHODS:
        rows = []
        for name,c in state['certificates'].items():
            M,N,d = (decode(c[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact'))
            x,y = (c['tracks'][k] for k in ('0','1'))
            for a,b in allowed:
                yl = decode(x['lower_profiles'][method][a])+decode(y['lower_profiles'][method][b])
                yu = decode(x['upper_exact'][a])+decode(y['upper_exact'][b])
                assert 0<yl<=yu
                lo,hi = M/(d+yu/N),M/(d+yl/N)
                rows.append({'certificate':name,'allocation':[a,b],'lower_exact_nm':encode_step(lo),
                             'upper_exact_nm':encode_step(hi),'lower_nm':float(lo),'upper_nm':float(hi)})
        prior = max(rows,key=lambda w:decode(w['lower_exact_nm']))
        upper = max(rows,key=lambda w:decode(w['upper_exact_nm']))
        low,hi = max(inherited,decode(prior['lower_exact_nm'])),decode(upper['upper_exact_nm'])
        fixed = [x for x in rows if x['allocation']==list(QUOTAS)]
        fixed_hi = max(decode(q['upper_exact_nm']) for q in fixed)
        assert low<=hi and fixed_hi<=decode(state['R104_fixed_interval_exact_nm'][1])
        residual = [x for x in rows if decode(x['upper_exact_nm'])>test]
        result[method] = {'pooled_interval_exact_nm':list(map(encode_step,(low,hi))),'pooled_interval_nm':list(map(float,(low,hi))),
                          'all_certificate_allocation_bounds':rows,'eligible_allocations':len(allowed),'largest_lower':prior,
                          'worst_upper':upper,'fixed_split_upper_nm':float(fixed_hi),'certificate_allocations_unexcluded':len(residual),
                          'distinct_allocations_unexcluded':len({tuple(x['allocation']) for x in residual}),
                          'midpoint_upper_survives':hi<=test,'midpoint_counterexample':low>test}
    old,new = (result[k] for k in METHODS)
    assert decode(old['pooled_interval_exact_nm'][0])==decode(new['pooled_interval_exact_nm'][0])
    assert decode(new['pooled_interval_exact_nm'][1])<=decode(old['pooled_interval_exact_nm'][1])
    state['comparison'] = result
    atomic_json(out/'checkpoint.json',{**state,'stage':phase})


def run(parent,out,state,old):
    ver = read_json(parent/'verification.json')
    assert ver['pair_support_proofs']==57 and ver['pair_only_DAG_nodes']==11 and old['pair_only_exclusion']
    dirs,hist,proof = load_historical(parent)
    raw,nos,chord,prof = original_design(parent,state)
    references = state['original_reference_indices']
    state.update(original_split=list(QUOTAS),R104_fixed_interval_exact_nm=old['global_interval_exact_nm'],
                 midpoint_radius_exact_nm=old['midpoint_radius_exact_nm'],midpoint_radius_nm=old['midpoint_radius_nm'],
                 internal_centers_per_track=[53,49],selected_total_chords=TOTAL_CHORDS,certificates={})
    libraries = {}
    for name,source in raw['certificates'].items():
        v = hist[101]['certificates'][name]
        full = chord['certificates'][name]
        slopes = nos['certificates'][name]
        M,N,d = (decode(v[x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact'))
        assert M==decode(source['nominal_distance_lower_exact_nm'])+decode(state['target_P95_exact_nm'])>0
        assert N==decode(source['direction_l1_exact'])>0
        assert d==decode(full['theta_expansion_loss_exact'])+decode(full['outward_rounding_loss_exact'])
        fields = {p:v[p] for p in ('margin_exact_nm','norm_exact','drift_loss_exact')}
        fields['tracks'] = {}
        u = {i:decode(q) for i,*q in full['adverse_reference_error_per_nm']}
        assert list(u)==references==[r['index'] for r in source['reference_rows']]
        segments = {k:[] for k in TRACKS}
        for r in source['reference_rows']:
            i = r['index']
            track,t,f = prof[i]
            a,b = decode(r['q_plus']),decode(r['q_minus'])
            assert track==r['track'] and f==decode(r['profile']) and a<=0 and b<=0
            if track in segments:
                segments[track].append((t,i,a-b,u[i]))
            else:
                assert i in ANCHORS and u[i]==0
        for k in TRACKS:
            tag = str(k)
            t,ids,w,base = map(list,zip(*sorted(segments[k]),strict=True))
            assert len(ids)-2==state['internal_centers_per_track'][k]
            assert -dot(w,base)==decode(full['tracks'][tag]['chord_loss_exact'])
            meta = hist[100]['certificates'][name]['tracks'][tag]
            atlas,seal = source_record(dirs[100],meta['pair_proof'],meta['pair_proof_sha256'],{'round':100})
            legacy = decode(v['tracks'][tag]['support_lower_exact'])
            if name=='R89_transported':
                legacy = decode(hist[102]['tracks']['0']['support_lower_exact'] if k==0 else old['track1_support_interval_exact'][0])
            assert legacy>=decode(v['tracks'][tag]['support_lower_exact'])
            options = historical_supports(parent,dirs,hist,proof,old,name,k,ids)
            zero = decode(slopes['tracks'][tag]['optimal_loss_exact'])
            common,bank,new = track_libraries(t,ids,w,base,zero,atlas,options,legacy,k)
            common['R100_atlas'] = seal
            libraries[name,tag] = (common,bank,new)
            lower = common['inherited_lower_exact']
            fields['tracks'][tag] = {'upper_exact':[z['upper_exact'] for z in common['upper_witnesses']],
                                     'lower_profiles':{m:lower for m in METHODS},'proofs':{},
                                     'strict_new_scores':common['strict_new_scores']}
        state['certificates'][name] = fields
    combine(out,state,'validated_inherited_bounds')
    for name,track in libraries:
        common,oldbank,newbank = libraries[name,track]
        progress = state['certificates'][name]['tracks'][track]
        for method,bank in zip(METHODS,(oldbank,newbank),strict=True):
            if method==METHODS[1] and common['strict_new_scores']==0:
                progress['proofs'][method] = progress['proofs'][METHODS[0]]
                progress['lower_profiles'][method] = progress['lower_profiles'][METHODS[0]]
            else:
                rows = support_floors(common['centers'],bank,list(map(decode,common['inherited_lower_exact'])))
                assert all(decode(r['lower_exact'])<=decode(u) for r,u in zip(rows,progress['upper_exact'],strict=True))
                path = out/f'{name}-track-{track}-{method}.json'
                atomic_json(path,{**common,'certificate':name,'track':track,'method':method,
                                  'one_and_two_point_witnesses':[bank[k] for k in sorted(bank)],'profile':rows})
                progress['lower_profiles'][method] = [q['lower_exact'] for q in rows]
                progress['proofs'][method] = {'file':path.name,'sha256':digest(path)}
            # The old library is contained in the new one, including during a partial run.
            if method==METHODS[0]:
                progress['lower_profiles'][METHODS[1]] = progress['lower_profiles'][METHODS[0]]
            combine(out,state,'profiles')


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    parent,out = a.parent,a.output
    old = audited_parent(parent,R104_SHA)
    assert old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    keys = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
            'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in keys}
    state.update(parent_R104_result_sha256=R104_SHA,parent_R104_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,new_support_solves=0,main_LP_reoptimizations=0)
    ck = out/'checkpoint.json'
    atomic_json(ck,{**state,'stage':'inputs'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,TOTAL_BUDGET-(time.monotonic()-start)))
    try:
        state['controls'] = controls()
        atomic_json(ck,{**state,'stage':'controls'})
        run(parent,out,state,old)
        status = 'completed'
    except TimeoutError:
        state = read_json(ck)
        status = 'budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    basics = {k:v['pooled_interval_nm'] for k,v in state.get('comparison',{}).items()}
    print(json.dumps({'status':status,'pooled_intervals_nm':basics}),flush=True)
    atomic_json(out/'results.json',{**state,'certification_status':status,
                                    'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
