"""Replay R103's matched query slots, signed LP proofs, and cover decisions."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from archive_equivalence import checked_result, digest
from p95_coverage_lazy_projection import stock_coverage
from p95_reference_half_chord_budget import ONE, QUOTAS, ZERO, read_sources, support
from p95_shared_raw_rank_patterns import model_digest, rat
from p95_support_cuts import atomic_json
from verify_adverse_depth_projection import rank95
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode, encode_step
from verify_reference_adversarial_cover import check_separation, cover_result, mask_of, RESULT_SHA as R102_SHA
from verify_reference_bow_robustness import (
    ANCHORS, PEAK, RAW_SHA, R88_SHA, R90_SHA, audited_parent, exact_profiles, read_json, RESULT_SHA as R93_SHA,
)
from verify_reference_chord_minimum import RESULT_SHA as R97_SHA
from verify_reference_chord_robustness import RESULT_SHA as R96_SHA
from verify_reference_half_chord_budget import verify_track
from verify_reference_lipschitz_robustness import RESULT_SHA as R95_SHA
from verify_reference_omission_vertex_cover import slots, unpack
from verify_reference_pair_omission_bound import RESULT_SHA as R100_SHA


RESULT_SHA = '7f9f7b742864f1278d3016656fa4464c957f6e09a752a6f72d0bfa37efb189bf'


def check_controls(z):
    t = [ZERO,Fraction(3,8),Fraction(5,8),ONE]
    w = [ZERO,ONE,-ONE,ZERO]
    baseline = [ZERO,-Fraction(15,64),Fraction(15,64),ZERO]
    q,r = [decode(z[k]) for k in ('lower_gate_exact','higher_gate_exact')]
    assert (q,r)==(Fraction(5,8),Fraction(9,10))
    lo,hi,u = support(t,w,(2,),baseline,ONE)
    assert lo==hi==Fraction(3,4) and q<lo<=hi<r
    assert [lo,hi]==list(map(decode,z['support_interval_exact']))
    primal = list(map(decode,u['adverse_errors_exact']))
    e = check_separation(t,[0,1,2,3],w,baseline,{2},q,primal,z['scaled_adverse_error'])
    assert e=={1} and z['stronger_omission_set']==[1]
    assert z['subsets_of_certified_negative_gate_skipped'] and support(t,w,(1,2),baseline,ONE)[1]<q


def reconstruct(d,root):
    p88 = root/'round-88'
    stock,A,b,target,_,_,score,*_ = stock_coverage(p88,checked_result(p88,R88_SHA))
    r90 = checked_result(root/'round-90',R90_SHA)
    assert rank95([rat(a)+z for a,z in zip(stock.center,target,strict=True)])==score==decode(d['target_P95_exact_nm'])<0
    assert model_digest(A,b,stock.caps)==r90['parent_224_raw_system_sha256']
    prof,ends = exact_profiles(stock.model.coords)
    sources = [audited_parent(root/f'round-{n}',h) for n,h in zip((93,95,96,97),(R93_SHA,R95_SHA,R96_SHA,R97_SHA),strict=True)]
    (raw,slope,chord,releases),seals = read_sources(sources,root,'restricted_dual_support')
    ids = d['original_reference_indices']
    assert len(ids)==112 and set((*ends,*ANCHORS,PEAK))<=set(ids)
    assert d['source_proof_sha256_93_95_96_97']==seals and all(s['original_reference_indices']==ids for s in (raw,slope,chord,releases))
    name = 'R89_transported'
    raw,slope,chord = [x['certificates'][name] for x in (raw,slope,chord)]
    vals = {i:decode(v) for i,*v in chord['adverse_reference_error_per_nm']}
    rows = []
    assert list(vals)==ids==[r['index'] for r in raw['reference_rows']]
    for r in raw['reference_rows']:
        i = r['index']
        k,t,f = prof[i]
        u,v = decode(r['q_plus']),decode(r['q_minus'])
        assert k==r['track'] and f==decode(r['profile']) and u<=0 and v<=0
        if k==1:
            rows.append((t,i,u-v,vals[i]))
        elif i in ANCHORS:
            assert vals[i]==0
    t,orig,w,u = map(list,zip(*sorted(rows),strict=True))
    assert orig==d['track1_indices'] and len(orig)==51
    assert -sum(x*y for x,y in zip(w,u,strict=True))==decode(chord['tracks']['1']['chord_loss_exact'])
    return t,orig,w,u,decode(slope['tracks']['1']['optimal_loss_exact'])


def bounds(d,b1):
    M,N,h = [decode(d[k]) for k in ('margin_exact_nm','norm_exact','drift_loss_exact')]
    l0,u0 = map(decode,d['R102_track0_support_interval_exact'])
    old_low,old_hi = map(decode,d['R102_global_interval_exact_nm'])
    l1,u1 = b1
    a,b = max(old_low,M/(h+(u0+u1)/N)),max(M/(h+(l0+l1)/N),*(decode(a) for a in d['other_certificate_upper_exact_nm'].values()))
    assert old_low<=a<=b<=old_hi
    return [a,b]


def replay_method(run,method,row,data,atlas,source,target,initial,cache,manifest):
    t,ids,w,u,zero = data
    active = ids[1:-1]
    place = {i:j for j,i in enumerate(active)}
    k = QUOTAS[1]
    need = len(active)-k
    q = target+sum(x*y for x,y in zip(w,u,strict=True))
    assert q==decode(source['target_gain_exact'])
    a = {int(i):decode(v) for i,v in atlas['single_release_gains_exact'].items()}
    b = {tuple(x['original_centers']):decode(x['joint_gain_exact']) for x in atlas['pairs']}
    free,neighbors = slots(active,q,a,b)
    assert source['available_mask']==mask_of(free) and source['adjacency_masks']==list(map(mask_of,neighbors))
    old_cuts = [unpack(x,len(active)) for x in source['cut_masks']]
    cuts = list(old_cuts)
    start = source['iterations'][-1]['master']
    candidate,_,_ = cover_result(start,active,free,neighbors,need,cuts)
    denied,tried = [],set()
    force_direct = False
    floor,ceil = initial
    stats = {'queries':0,'reused':0,'new_solves':0,'direct_cuts':0,'compressed_cuts':0,'compression_negative':0,
             'master_nodes':0,'leaf_nodes':0,'max_support_width':0.0,'signed_LP_rows':0}
    learned = []
    for j,record in enumerate(row['queries'],1):
        assert candidate is not None and len(candidate)==need and candidate<=free and all(not c<=candidate for c in cuts)
        omitted = {active[i] for i in candidate}
        chosen = set(active)-omitted
        assert len(chosen)==k and all((candidate-{i})<=neighbors[i] for i in candidate)
        qpath = run/record['support']
        assert digest(qpath)==record['support_sha256'] and qpath.name not in manifest
        manifest[qpath.name] = record['support_sha256']
        item = read_json(qpath)
        assert item['method']==method and item['query_number']==j and item['omitted_mask']==mask_of(candidate)
        assert item['cover']=={'selected_original_centers':sorted(chosen),'omitted_original_centers':sorted(omitted)}
        ranked = []
        if method=='compression' and not force_direct:
            for h,E in enumerate(cuts):
                part = candidate&E
                assert part!=E
                if part and frozenset(part) not in tried and not any(part<=D for D in denied):
                    ranked.append((-len(part),tuple(sorted(active[i] for i in part)),h,part))
        probe = min(ranked) if ranked else None
        if probe:
            _,key,h,part = probe
            tried.add(frozenset(part))
            assert part<cuts[h] and item['parent_cut_index']==h and item['probe_omission_mask']==mask_of(part)
            retained = set(active)-set(key)
            assert item['kind']==record['kind']=='compression' and len(retained)>k
        else:
            retained = chosen
            assert item['kind']==record['kind']=='direct' and 'probe_omission_mask' not in item
        key = tuple(sorted(retained))
        assert list(key)==item['retained_original_centers']
        cert = item['support_proof']
        source_label = item['cached_support_source']
        if key in cache:
            assert (source_label,cert)==cache[key]
            stats['reused'] += 1
        else:
            assert source_label is None
            cache[key] = (f'{method}-{j:02d}',cert)
            stats['new_solves'] += 1
        lo,hi,ns,_ = verify_track(t,ids,w,retained,u,zero,{**cert,'reference_indices':ids,'chosen_chord_centers':list(key)})
        stats['signed_LP_rows'] += ns
        stats['max_support_width'] = max(stats['max_support_width'],float(hi-lo))
        stats['queries'] += 1
        if probe is None:
            ceil = min(ceil,hi)
            assert target<hi
        if lo<target:
            assert probe is not None and hi<target and 'new_cut' not in item and 'cover_proof' not in record
            assert item['decision']==record['status']=='compression_certified_below_target'
            stats['compression_negative'] += 1
            denied.append(part)
            force_direct = True
            continue
        assert item['decision']==record['status']=='witness_added'
        E = check_separation(t,ids,w,u,retained,target,list(map(decode,cert['adverse_errors_exact'])),item['new_cut'])
        bit = {place[i] for i in E}
        assert bit<=candidate and bit not in cuts and mask_of(bit)==item['new_cut_mask']
        if probe:
            assert bit<=part and bit<cuts[h]
            stats['compressed_cuts'] += 1
        else:
            stats['direct_cuts'] += 1
        cuts.append(bit)
        learned.append(sorted(E))
        cpath = run/record['cover_proof']
        assert digest(cpath)==record['cover_proof_sha256'] and cpath.name not in manifest
        manifest[cpath.name] = record['cover_proof_sha256']
        p = read_json(cpath)
        assert p['all_cut_masks']==list(map(mask_of,cuts))
        candidate,n,n2 = cover_result(p['master'],active,free,neighbors,need,cuts)
        assert candidate is not None
        stats['master_nodes'] += n
        stats['leaf_nodes'] += n2
        force_direct = False
    assert row['status']=='query_budget_exhausted' and stats['queries']==12
    assert floor<target<ceil and [floor,ceil]==list(map(decode,row['track1_support_interval_exact']))
    return (floor,ceil),{**stats,'known_cut_count':len(cuts),'new_omission_sets':learned,'last_omitted_centers':sorted(active[i] for i in candidate)}


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    core,root = Path(__file__).parent,run.parent
    p102,p100 = root/'round-102',root/'round-100'
    old = audited_parent(p102,R102_SHA)
    r100 = audited_parent(p100,R100_SHA)
    assert d['raw_data_sha256']==old['raw_data_sha256']==digest(archive)==RAW_SHA
    assert d['parent_R102_result_sha256']==R102_SHA and d['parent_R102_verification_sha256']==digest(p102/'verification.json')
    assert digest(core/'p95_reference_cut_compression.py')==d['program_sha256']
    assert digest(run/'protocol.md')==digest(core/'protocol.md')==d['protocol_sha256'] and digest(core/'theory.md')==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256']
    assert read_json(ck)=={**{k:v for k,v in d.items() if k not in ('elapsed_seconds','certification_status','checkpoint_sha256')},'stage':'comparison'}
    state = read_json(run/'status.json')
    assert state['pid']==9265 and state['return_code']==0 and Path(state['program'])==core/'p95_reference_cut_compression.py'
    assert read_json(run/'job.json')['args']==[str(p102)]
    assert d['certification_status']=='completed' and 0<d['elapsed_seconds']<=d['total_budget_seconds']==120
    assert d['max_support_query_slots_per_method']==12 and d['small_support_time_limit_seconds']==4 and d['main_LP_reoptimizations']==0
    check_controls(d['controls'])
    assert old['tracks']['0']['status']=='excluded' and old['limiting_certificate']=='R89_transported'
    assert d['R102_global_interval_exact_nm']==old['new_global_interval_exact_nm']
    assert d['R102_track0_support_interval_exact']==[old['tracks']['0'][k] for k in ('support_lower_exact','support_upper_exact')]
    assert d['R102_track1_support_interval_exact']==[old['tracks']['1'][k] for k in ('support_lower_exact','support_upper_exact')]
    assert all(d[k]==old[k] for k in ('target_P95_exact_nm','first_fold_outer_nm','midpoint_radius_exact_nm','midpoint_radius_nm','margin_exact_nm','norm_exact',
                                     'drift_loss_exact','other_certificate_upper_exact_nm','unchanged_equal_coverage_radius_interval_nm','original_reference_indices'))
    src = p102/old['tracks']['1']['proof']
    a = r100['certificates']['R89_transported']['tracks']['1']
    atlas = p100/a['pair_proof']
    assert digest(src)==old['tracks']['1']['proof_sha256']==d['R102_track1_proof_sha256']
    source = read_json(src)
    assert digest(atlas)==a['pair_proof_sha256']==d['R100_atlas_sha256']==source['input_sha256']['R100_atlas']
    assert d['initial_cut_masks']==source['cut_masks'] and len(d['initial_cut_masks'])==12
    assert d['first_omitted_mask']==source['iterations'][-1]['master']['omitted_mask']
    q = decode(d['target_track1_support_exact'])
    assert q==decode(old['tracks']['1']['target_support_exact'])
    initial = list(map(decode,d['R102_track1_support_interval_exact']))
    assert initial[0]<q<initial[1]
    data = reconstruct(d,root)
    cache = {tuple(x['cover']['selected_original_centers']):(f'R102-track-1-{j:02d}',x['support_proof'])
             for j,x in enumerate(source['iterations'],1)}
    manifest,stats = {},{}
    support_bounds = []
    assert list(d['methods'])==['direct','compression']
    for method,row in d['methods'].items():
        vals,stats[method] = replay_method(run,method,row,data,read_json(atlas),source,q,initial,cache,manifest)
        assert list(map(encode_step,bounds(d,vals)))==row['global_interval_exact_nm']
        assert list(map(float,bounds(d,vals)))==row['global_interval_nm']
        support_bounds.append(vals)
    assert set(manifest)=={p.name for p in run.glob('*-query-*.json')}
    intervals = bounds(d,(max(s[0] for s in support_bounds),min(s[1] for s in support_bounds)))
    assert list(map(encode_step,intervals))==d['new_global_interval_exact_nm'] and list(map(float,intervals))==d['new_global_interval_nm']
    mid = decode(d['midpoint_radius_exact_nm'])
    assert (intervals[0]>=mid)==d['midpoint_certified_attainable'] and (intervals[1]<=mid)==d['midpoint_certified_upper']
    assert intervals[0]<mid<intervals[1] and intervals==list(map(decode,old['new_global_interval_exact_nm']))
    groups = {tuple(a) for v in stats.values() for a in v['new_omission_sets']}
    units = verify_acquisition_units(root)
    assert units['registered_R39_acquisitions']==d['registered_R39_acquisitions']==18
    assert units['prior_R55_replay_ids']==d['prior_R55_replay_ids'] and d['new_real_acquisitions']==0
    assert d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    return {'result_sha256':RESULT_SHA,'program_sha256':d['program_sha256'],'source_archive_sha256':RAW_SHA,
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'verification_implementation_sha256':digest(Path(__file__)),'verification_status':'completed','proof_files_sha256':manifest,
            'proof_files_replayed':len(manifest),'methods':stats,'distinct_new_omission_sets':len(groups),
            'query_slots_replayed':sum(v['queries'] for v in stats.values()),'unique_new_support_solves_replayed':sum(v['new_solves'] for v in stats.values()),
            'midpoint_nm':float(mid),'global_interval_nm':list(map(float,intervals)),
            'target_P95_nm':float(decode(d['target_P95_exact_nm'])),'original_readouts':d['original_readouts'],**units}


def main():
    sys.set_int_max_str_digits(20000)
    p = argparse.ArgumentParser(description=__doc__)
    for v in ('run','archive','output'):
        p.add_argument(v,type=Path)
    a = p.parse_args()
    d = verify(a.run.resolve(),a.archive)
    atomic_json(a.output,d)
    print(json.dumps({k:v for k,v in d.items() if k!='proof_files_sha256'}))


if __name__=='__main__':
    main()
