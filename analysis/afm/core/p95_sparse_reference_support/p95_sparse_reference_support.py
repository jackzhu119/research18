"""Reduce a certified two-track reference layout by exact dual support."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_PROJECTION_SECONDS, PER_ROW_SECONDS, box_support, distance
from p95_global_fast_row_rank_support import FastRows, box_min, certified_row, disjoint_bound
from p95_old_reference_joint_projection import R84_SHA, solve, stock
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_reference_necessity import compose, dot, dual_residual
from p95_reference_track_ablation import old_subset
from p95_shared_raw_rank_patterns import ceil_float, model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from p95_two_track_joint_projection import R86_SHA, adjusted_support
from verify_exact_segment import decode, encode_step
from verify_two_track_joint_projection import RESULT_SHA as R87_SHA


TRACKS = (0, 1)
ANCHORS = tuple(range(696, 702))


def controls():
    # For x in [-1,1], the inactive x <= 1 may be dropped at no cost.
    x = Fraction(-1, 4)
    old_bound = -Fraction(1)*Fraction(1,4)
    kept = x
    removed_active = Fraction(-1)
    assert old_bound == kept > removed_active
    return {'original_and_zero_row_removed_lower_nm':float(kept),
            'nonzero_row_removed_lower_nm':float(removed_active)}


def coverage(nodes, mandatory, count, coords):
    chosen = set(mandatory)
    pending = set(nodes)-chosen
    assert 0 < len(chosen) <= count <= len(nodes)
    gaps = {j:min(abs(coords[j][1]-coords[k][1]) for k in chosen) for j in pending}
    while len(chosen) < count:
        j = max(gaps,key=lambda key:(gaps[key],-key))
        chosen.add(j)
        del gaps[j]
        for k in gaps:
            gaps[k] = min(gaps[k],abs(coords[k][1]-coords[j][1]))
    return chosen


def designs(shared, refs, original_q):
    coords = shared.model.coords
    levels = {track:[int(i) for i in refs if coords[i][2] == track] for track in TRACKS}
    assert all(len(s)==232 for s in levels.values()) and len(refs)==470
    ends = {i for group in levels.values() for i in (group[0],group[-1])}
    response = shared.model.theta_signals
    peak = min(int(i) for i in refs if abs(response[i]) == 1)
    structural = set(ANCHORS)|ends|{peak}
    weighted = set(refs[np.unique(np.flatnonzero(original_q[:2*len(refs)])//2)].tolist())
    sparse = weighted|structural
    uniform = set(ANCHORS)
    counts = []
    for nodes in levels.values():
        forced = structural.intersection(nodes)
        n = len(sparse.intersection(nodes))
        uniform.update(coverage(nodes,forced,n,coords))
        counts.append(n)
    assert structural <= sparse and structural <= uniform
    assert len(refs) > len(sparse) == len(uniform) == sum(counts)+len(ANCHORS)
    metadata = {'pinned_endpoints':sorted(ends),'pinned_peak_reference_index':peak,
                'pinned_reference_indices':sorted(structural),'source_nonzero_reference_count':len(weighted),
                'reference_readouts':len(sparse),'per_track_reference_count':counts}
    return {'dual_support':np.array(sorted(sparse)), 'equal_count_coverage':np.array(sorted(uniform))},metadata


def transported_support(fast,A,b,q,archive,source,target,allowances,score):
    dom = source['rank_free_support']
    nz = {j:decode(x) for j,*x in dom['original_direction']}
    w = [nz.get(j,0) for j in range(len(target))]
    norm = sum(map(abs,w))
    assert norm == decode(dom['norm_l1']) > 0
    begin, residual = compose(fast.shared,w)
    offset,c = dual_residual(A,b,residual,q)
    box = begin+offset+box_support(c,-fast.shared.caps,fast.shared.caps)
    costs,caps = fast.rows_of_residual(c)
    extra, disjoint = Fraction(0),Fraction(0)
    q3, q4 = archive['R65_multipliers'],archive['row_multipliers']
    for i,(cost,cap) in enumerate(zip(costs,caps,strict=True)):
        v0 = box_min(cost,cap)
        v3 = disjoint_bound(cost,cap,fast.cap3,fast.center_third[i],q3[i])
        v4 = certified_row(fast.W,fast.rhs[i],cost,cap,q4[i])
        disjoint += max(v0,v3)-v0
        extra += max(v0,v3,v4)-v0
    pivot = dot(w,target)
    assert pivot == decode(dom['target_linear_value_nm'])
    box_gap = max(Fraction(0),(box-pivot)/norm)
    final_gap = max(Fraction(0),(box+extra-pivot)/norm)
    r = {'rank_free_support':dom,'box_distance_lower_exact_nm':encode_step(box_gap),
         'full_fast_distance_lower_exact_nm':encode_step(final_gap)}
    scaled = adjusted_support(r,allowances,-score)
    return {'transferred_box_lower_exact_nm':encode_step(box),'transferred_R65_lower_exact_nm':encode_step(box+disjoint),
            'transferred_R81_lower_exact_nm':encode_step(box+extra),**scaled}


def run(parent, old, output, base):
    root=parent.parent
    p84=root/'round-84'
    r86=checked_result(root/'round-86',R86_SHA)
    assert old['parent_R86_result_sha256'] == R86_SHA
    shared,_,_,target,seed,physical,score,_,target_sha=stock(p84,checked_result(p84,R84_SHA))
    assert score == decode(old['original_target_P95_exact_nm']) < 0
    assert target_sha == old['target_R82_certificate_sha256']
    allowances=tuple(map(decode,r86['aperture_precision']['aperture_margin_allowances_exact_nm']))
    possible_upper=min(distance(seed,target),distance(physical,target))+max(allowances)
    pair=next(c for c in old['cases'] if c['kept_long_track_ids']==list(TRACKS))
    p=pair['joint_projection']
    assert p['solver_status']==0 and pair['moment_adjusted_support']['excludes_sign_margin_ball']
    assert digest(parent/p['certificate'])==p['certificate_sha256']
    A,b,full_ids,refs,peak,_=old_subset(shared,TRACKS)
    assert peak==1 and model_digest(A,b,shared.caps)==pair['raw_system_sha256']
    assert digest(parent/pair['indices_file'])==pair['indices_sha256']
    with np.load(parent/pair['indices_file'],allow_pickle=False) as stored:
        np.testing.assert_array_equal(refs,stored['reference_input_indices'])
        np.testing.assert_array_equal(full_ids,stored['original_constraint_input_indices'])
    fast=FastRows(shared)
    cases=[]
    record={}
    checkpoint=output/'checkpoint.json'
    with np.load(parent/p['certificate'],allow_pickle=False) as signed:
        lamps=signed['signed_row_indices']
        dual=signed['signed_row_weights']
        assert np.all(np.diff(lamps)>0) and np.all(np.isfinite(dual)) and np.all(dual<0)
        orig=lamps<len(b)
        q=np.zeros(len(b))
        q[lamps[orig]]=dual[orig]
        layout,details=designs(shared,refs,q)
        design_file=output/'sample-designs.npz'
        np.savez_compressed(design_file,source_reference_indices=refs,**layout)
        record={'original_target_P95_exact_nm':encode_step(score),'frozen_target_certificate_sha256':target_sha,
                'original_470_reference_matrix_sha256':pair['raw_system_sha256'],'R87_stored_joint_proof_sha256':p['certificate_sha256'],
                'R87_470_baseline_distance_lower_nm':pair['moment_adjusted_support']['certified_full_fast_distance_lower_nm'],
                'physical_upper_nm':ceil_float(possible_upper),'design_file':design_file.name,'design_sha256':digest(design_file),
                **details}
        atomic_json(checkpoint,{**base,**record,'stage':'reference_masks_frozen','cases':cases})
        for name, indices in layout.items():
            mask=(full_ids>=702)|np.isin(full_ids,indices)
            interleaved=np.repeat(mask,2)
            assert np.count_nonzero(interleaved)==len(b)-2*(len(refs)-len(indices))
            mat,lim=A[interleaved].tocsr(),b[interleaved]
            assert min(slacks(rational_rows(mat,lim),tuple(map(rat,shared.base))))>=0
            residual_labels=shared.model.theta_signals
            assert max(abs(residual_labels[j]) for j in indices)==1
            assert set(details['pinned_reference_indices']) <= set(indices.tolist())
            removed=int(np.count_nonzero(q[~interleaved]))
            transported=transported_support(fast,mat,lim,q[interleaved],signed,p,target,allowances,score)
            if name=='dual_support':
                assert removed==0
                expected=pair['moment_adjusted_support']['certified_full_fast_distance_lower_exact_nm']
                assert transported['certified_full_fast_distance_lower_exact_nm']==expected
                assert transported['transferred_R81_lower_exact_nm']==p['rank_free_support']['all_fast_lower_nm']
            result=solve(mat,lim,fast,target,seed,physical,score,True,output/f'{name}-joint.npz')
            current=adjusted_support(result,allowances,-score)
            best=max(decode(m['certified_full_fast_distance_lower_exact_nm']) for m in (transported,current))
            assert best<=possible_upper
            cases.append({'design':name,'reference_readouts':len(indices),'raw_system_sha256':model_digest(mat,lim,shared.caps),
                          'removed_nonzero_original_dual_rows':removed,'transported_joint_certificate':transported,
                          'joint_projection':result,'reoptimized_moment_adjusted_certificate':current,
                          'best_distance_lower_exact_nm':encode_step(best),'best_distance_lower_nm':float(best),
                          'open_sign_margin_excluded':best>=-score})
            atomic_json(checkpoint,{**base,**record,'stage':'design_complete','cases':cases})
            print(json.dumps({'design':name,'reference_readouts':len(indices),'solver_status':result['solver_status'],
                              'certified_distance_lower_nm':float(best),'open_sign_margin_excluded':best>=-score}),flush=True)
    return {**record,'cases':cases}


def main():
    start=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    arg=p.parse_args()
    old=checked_result(arg.parent,R87_SHA)
    check=arg.parent/'verification.json'
    receipt=json.loads((arg.parent/'archive_receipt.json').read_text())
    assert receipt['result_sha256']==R87_SHA and receipt['verification_sha256']==digest(check)
    assert json.loads(check.read_text())['certified_pairs']==[list(TRACKS)]
    protocol=Path(__file__).with_name('protocol.md')
    (arg.output/'protocol.md').write_bytes(protocol.read_bytes())
    base={'parent_R87_result_sha256':R87_SHA,'parent_R87_verification_sha256':digest(check),
          'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
          'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['raw_data_sha256'],
          'original_readouts':old['original_readouts'],'first_fold_outer_nm':old['first_fold_outer_nm'],
          'per_projection_seconds':PER_PROJECTION_SECONDS,'per_fast_row_seconds':PER_ROW_SECONDS,
          'total_budget_seconds':BUDGET_SECONDS,'new_real_acquisitions':0,'controls':controls()}
    checkpoint=arg.output/'checkpoint.json'
    atomic_json(checkpoint,{**base,'stage':'controls','cases':[]})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-start)))
    try:
        result=run(arg.parent,old,arg.output,base)
        status='completed'
    except TimeoutError:
        result=json.loads(checkpoint.read_text())
        status='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(arg.output/'results.json',{**base,**result,'certification_status':status,
                'elapsed_seconds':time.monotonic()-start,'checkpoint_sha256':digest(checkpoint)})


if __name__=='__main__':
    main()
