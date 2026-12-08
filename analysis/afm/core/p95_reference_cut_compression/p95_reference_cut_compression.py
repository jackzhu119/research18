"""Compare direct separation and backed omission-set compression at R102's midpoint."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import sys
import time

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_adversarial_cover import check_master, cover_master, separation
from p95_reference_half_chord_budget import LP_SECONDS, ONE, QUOTAS, TOTAL_BUDGET, ZERO, dot, read_sources, support
from p95_reference_omission_vertex_cover import check_cover, graph, vertices
from p95_shared_raw_rank_patterns import model_digest, time_limit
from p95_support_cuts import atomic_json
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


QUERIES = 12
METHODS = ('direct','compression')


def probe_for(omitted,cuts,denied,tried,ids):
    choices = []
    for i,E in enumerate(cuts):
        small = omitted&E
        assert small!=E
        if small and small not in tried and not any(small&w==small for w in denied):
            choices.append((-small.bit_count(),tuple(sorted(ids[j] for j in vertices(small))),i,small))
    return min(choices)[2:] if choices else None


def controls():
    t = [ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w = [ZERO,ONE,-ONE,ZERO]
    base = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    keep = {2}
    lo,hi,fit = support(t,w,keep,base,ONE)
    weak,strong = Fraction(5,8),Fraction(9,10)
    assert weak<lo<=Fraction(3,4)<=hi<strong
    primal = list(map(decode,fit['adverse_errors_exact']))
    witness = separation(t,[0,1,2,3],w,base,keep,weak,primal)
    assert witness['violated_original_centers']==[1]
    assert support(t,w,(1,2),base,ONE)[1]<weak
    test = probe_for(1,[3],[],set(),[1,2])
    assert test==(0,1) and probe_for(1,[3],[1],set(),[1,2]) is None
    assert probe_for(1,[3],[],{1},[1,2]) is None
    return {'lower_gate_exact':encode_step(weak),'higher_gate_exact':encode_step(strong),
            'support_interval_exact':list(map(encode_step,(lo,hi))),'stronger_omission_set':[1],
            'scaled_adverse_error':witness,'subsets_of_certified_negative_gate_skipped':True}


def radius(state,bounds):
    m,n,d = [decode(state[x]) for x in ('margin_exact_nm','norm_exact','drift_loss_exact')]
    l0,u0 = map(decode,state['R102_track0_support_interval_exact'])
    l1,u1 = map(decode,bounds)
    assert l0<=u0 and l1<=u1
    low,high = map(decode,state['R102_global_interval_exact_nm'])
    other = max(map(decode,state['other_certificate_upper_exact_nm'].values()))
    lo = max(low,m/(d+(u0+u1)/n))
    hi = max(other,m/(d+(l0+l1)/n))
    assert low<=lo<=hi<=high
    return [lo,hi]


def retain(out,state):
    track_bounds = []
    for v in state['methods'].values():
        S = v['track1_support_interval_exact']
        bracket = radius(state,S)
        v['global_interval_exact_nm'] = list(map(encode_step,bracket))
        v['global_interval_nm'] = list(map(float,bracket))
        track_bounds.append(list(map(decode,S)))
    bracket = radius(state,list(map(encode_step,(max(t[0] for t in track_bounds),min(t[1] for t in track_bounds)))))
    state['new_global_interval_exact_nm'] = list(map(encode_step,bracket))
    state['new_global_interval_nm'] = list(map(float,bracket))
    query = decode(state['midpoint_radius_exact_nm'])
    state['midpoint_certified_upper'] = bracket[1]<=query
    state['midpoint_certified_attainable'] = bracket[0]>=query
    atomic_json(out/'checkpoint.json',{**state,'stage':'comparison'})


def compare(out,state,method,inputs,cache):
    t,track,w,base,zero,atlas,source = inputs
    ids = track[1:-1]
    index = {i:j for j,i in enumerate(ids)}
    quota = QUOTAS[1]
    need = len(ids)-quota
    q = decode(state['target_track1_support_exact'])
    level = q+dot(w,base)
    single = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
    pairs = {tuple(p['original_centers']):decode(p['joint_gain_exact']) for p in atlas['pairs']}
    free,adj = graph(ids,single,pairs,level)
    assert free==source['available_mask'] and adj==source['adjacency_masks']
    cuts = list(source['cut_masks'])
    candidate = source['iterations'][-1]['master']['omitted_mask']
    assert candidate is not None
    denied,tried = [],set()
    direct_due = False
    row = state['methods'][method]
    for j in range(1,QUERIES+1):
        assert candidate.bit_count()==need and all(candidate&E!=E for E in cuts)
        cover = check_cover(ids,single,pairs,level,candidate,quota)
        # A failed compression probe is followed by the same candidate's direct query.
        probe = probe_for(candidate,cuts,denied,tried,ids) if method=='compression' and not direct_due else None
        if probe is None:
            keep = tuple(cover['selected_original_centers'])
            assert len(keep)==quota
        else:
            source_index,small = probe
            tried.add(small)
            keep = tuple(sorted(set(ids)-{ids[i] for i in vertices(small)}))
            assert len(keep)>quota and small&candidate==small and small!=cuts[source_index]
        positions = {1+index[i] for i in keep}
        if keep in cache:
            lo,hi,fit,source_tag = cache[keep]
        else:
            lo,hi,fit = support(t,w,positions,base,zero)
            source_tag = None
            cache[keep] = (lo,hi,fit,f'{method}-{j:02d}')
        report = {'method':method,'query_number':j,'cover':cover,'omitted_mask':candidate,'retained_original_centers':list(keep),
                  'cached_support_source':source_tag,'support_proof':fit,'kind':'direct' if probe is None else 'compression'}
        if probe is not None:
            parent_cut,small = probe
            report.update(parent_cut_index=parent_cut,probe_omission_mask=small)
        oldlo,oldhi = map(decode,row['track1_support_interval_exact'])
        if probe is None:
            oldhi = min(oldhi,hi)
            assert oldlo<=oldhi
            row['track1_support_interval_exact'] = list(map(encode_step,(oldlo,oldhi)))
        eliminated = False
        if probe is None and hi<=q:
            ending = 'track1_attained'
        elif lo<q:
            if probe is None:
                ending = 'direct_interval_straddles_target'
            else:
                direct_due = True
                if hi<q:
                    denied.append(small)
                    ending = 'compression_certified_below_target'
                else:
                    ending = 'compression_interval_straddles_target'
        else:
            proof = separation(t,track,w,base,positions,q,list(map(decode,fit['adverse_errors_exact'])))
            mask = sum(1<<index[i] for i in proof['violated_original_centers'])
            assert mask&candidate==mask and mask not in cuts
            if probe is not None:
                assert mask&small==mask and mask!=cuts[parent_cut]
            report.update(new_cut=proof,new_cut_mask=mask)
            cuts.append(mask)
            eliminated = True
            direct_due = False
            ending = 'witness_added'
        report['decision'] = ending
        place = out/f'{method}-query-{j:02d}-support.json'
        atomic_json(place,report)
        line = {'support':place.name,'support_sha256':digest(place),'kind':report['kind'],'status':ending}
        row['queries'].append(line)
        row['status'] = ending
        retain(out,state)
        if ending in ('direct_interval_straddles_target','track1_attained'):
            return
        if eliminated:
            sol = cover_master(adj,free,need,cuts)
            check_master(adj,free,need,cuts,sol)
            place = out/f'{method}-query-{j:02d}-cover.json'
            atomic_json(place,{'all_cut_masks':cuts,'master':sol})
            line.update(cover_proof=place.name,cover_proof_sha256=digest(place))
            candidate = sol['omitted_mask']
            if candidate is None:
                assert q<=oldhi
                row['track1_support_interval_exact'] = list(map(encode_step,(q,oldhi)))
                row['status'] = 'excluded'
                retain(out,state)
                return
            retain(out,state)
    row['status'] = 'query_budget_exhausted'
    retain(out,state)


def run(parent,out,state,old):
    root = parent.parent
    ver = read_json(parent/'verification.json')
    assert ver['verification_status']=='completed' and ver['support_calls_replayed']==ver['cuts_replayed']==14
    track0,track1 = [old['tracks'][j] for j in ('0','1')]
    assert track0['status']=='excluded' and track1['status']=='query_budget_exhausted' and track1['new_cuts']==12
    f = parent/track1['proof']
    assert digest(f)==track1['proof_sha256']==ver['snapshots_sha256'][f.name]
    source = read_json(f)
    assert len(source['iterations'])==len(source['cut_masks'])==12 and source['quota']==QUOTAS[1]
    r100 = audited_parent(root/'round-100',R100_SHA)
    a0 = r100['certificates']['R89_transported']['tracks']['1']
    f100 = root/'round-100'/a0['pair_proof']
    assert digest(f100)==a0['pair_proof_sha256']==source['input_sha256']['R100_atlas']
    atlas = read_json(f100)
    p88 = root/'round-88'
    stock,A,b,_,_,_,score,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert score==decode(old['target_P95_exact_nm'])<0
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    prof,ends = exact_profiles(stock.model.coords)
    earlier = [audited_parent(root/f'round-{k}',x) for k,x in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,omission),seals = read_sources(earlier,root,'restricted_dual_support')
    refs = old['original_reference_indices']
    assert old['source_proof_sha256_93_95_96_97']==seals and len(refs)==112
    assert all(y['original_reference_indices']==refs for y in (raw,slope,chord,omission)) and set((*ends,*ANCHORS,PEAK))<=set(refs)
    name = old['limiting_certificate']
    assert name=='R89_transported'
    h0 = chord['certificates'][name]
    expected = raw['certificates'][name]
    vals = {i:decode(v) for i,*v in h0['adverse_reference_error_per_nm']}
    items = []
    for p in expected['reference_rows']:
        i = p['index']
        line,t,cap = prof[i]
        a,b = decode(p['q_plus']),decode(p['q_minus'])
        assert line==p['track'] and cap==decode(p['profile']) and a<=0 and b<=0
        if line==1:
            items.append((t,i,a-b,vals[i]))
    t,ids,w,base = map(list,zip(*sorted(items),strict=True))
    assert len(ids)==51 and ids==source['reference_indices']==atlas['original_reference_indices']
    assert -dot(w,base)==decode(h0['tracks']['1']['chord_loss_exact'])==decode(atlas['base_loss_exact'])
    zero_upper = decode(slope['certificates'][name]['tracks']['1']['optimal_loss_exact'])
    lower,upper = decode(track1['support_lower_exact']),decode(track1['support_upper_exact'])
    query = decode(track1['target_support_exact'])
    assert lower<query<upper and query+dot(w,base)==decode(source['target_gain_exact'])
    state.update(R102_global_interval_exact_nm=old['new_global_interval_exact_nm'],
                 R102_track0_support_interval_exact=[track0['support_lower_exact'],track0['support_upper_exact']],
                 R102_track1_support_interval_exact=list(map(encode_step,(lower,upper))),
                 target_track1_support_exact=track1['target_support_exact'],
                 midpoint_radius_exact_nm=old['midpoint_radius_exact_nm'],midpoint_radius_nm=old['midpoint_radius_nm'],
                 margin_exact_nm=old['margin_exact_nm'],norm_exact=old['norm_exact'],drift_loss_exact=old['drift_loss_exact'],
                 other_certificate_upper_exact_nm=old['other_certificate_upper_exact_nm'],
                 unchanged_equal_coverage_radius_interval_nm=old['unchanged_equal_coverage_radius_interval_nm'],
                 source_proof_sha256_93_95_96_97=seals,R100_atlas_sha256=digest(f100),R102_track1_proof_sha256=digest(f),
                 original_reference_indices=refs,track1_indices=ids,initial_cut_masks=source['cut_masks'],
                 first_omitted_mask=source['iterations'][-1]['master']['omitted_mask'])
    state['methods'] = {s:{'track1_support_interval_exact':list(map(encode_step,(lower,upper))),
                             'status':'unqueried','queries':[]} for s in METHODS}
    cache = {}
    for j,q in enumerate(source['iterations'],1):
        p = q['support_proof']
        a,b = map(decode,p['max_loss_interval_exact'])
        cache[tuple(q['cover']['selected_original_centers'])] = a,b,p,f'R102-track-1-{j:02d}'
    retain(out,state)
    for method in METHODS:
        compare(out,state,method,(t,ids,w,base,zero_upper,atlas,source),cache)
    print(json.dumps({'midpoint_nm':state['midpoint_radius_nm'],'global_interval_nm':state['new_global_interval_nm'],
                      'methods':{k:r['status'] for k,r in state['methods'].items()}}),flush=True)


def main():
    sys.set_int_max_str_digits(20000)
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    parent,out = a.parent,a.output
    old = audited_parent(parent,R102_SHA)
    assert old['raw_data_sha256']==RAW_SHA and old['new_real_acquisitions']==0
    core = Path(__file__).parent
    (out/'protocol.md').write_bytes((core/'protocol.md').read_bytes())
    inherited = ('raw_data_sha256','original_readouts','first_fold_outer_nm','target_P95_exact_nm','sign_margin_nm',
                 'registered_R39_acquisitions','prior_R55_replay_ids','new_real_acquisitions')
    state = {k:old[k] for k in inherited}
    state.update(parent_R102_result_sha256=R102_SHA,parent_R102_verification_sha256=digest(parent/'verification.json'),
                 program_sha256=digest(Path(__file__)),protocol_sha256=digest(core/'protocol.md'),theory_sha256=digest(core/'theory.md'),
                 total_budget_seconds=TOTAL_BUDGET,small_support_time_limit_seconds=LP_SECONDS,
                 max_support_query_slots_per_method=QUERIES,main_LP_reoptimizations=0)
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
    atomic_json(out/'results.json',{**state,'certification_status':status,
                                    'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(ck)})


if __name__=='__main__':
    main()
