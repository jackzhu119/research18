"""Replay the R65 raw-readout duals and the frozen second-fold rank problem."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_curvature_support import (
    EPS, N, PITCH_NM, ROW_OUTWARD_NM, W, FixedReadings, actual_readings,
    concatenate, controls, propagate_scores, replay_support, scan_influences,
    transferred_directions,
)
from p95_support_cuts import atomic_json
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, p95
from verify_global import R61_SHA
from verify_line_circuits import RESULT_SHA as R64_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = '37564373b9c930f4bb9a986316eb58338841adb4713d36d57f33b9e0d3068a31'


def direct_third_difference(surface):
    return surface[:,3:] - 3*surface[:,2:-1] + 3*surface[:,1:-2] - surface[:,:-3]


def build_readouts(run):
    r61 = checked_result(run.parent/'round-61',R61_SHA)
    r62 = checked_result(run.parent/'round-62',R62_SHA)
    assert r62['parent_result_sha256']==R61_SHA
    r60 = run.parent/'round-60'
    checked_result(r60,r61['parent_result_sha256'])
    upstream_certificate = r60/'certificates.json'
    assert digest(upstream_certificate)==r61['parent_certificates_sha256']
    old_directions = transferred_directions(json.loads(upstream_certificate.read_text())[1],108)
    fixed = FixedReadings(r62)
    clean,eta,truth = actual_readings(fixed.geometry)
    observed = concatenate(clean)+fixed.error
    ref_cap = fixed.raw_caps[N*N:] + fixed.transfer_caps
    influence,identity = scan_influences(fixed,observed)
    np.testing.assert_allclose(fixed.center[108:]-truth[1].ravel(),influence@(fixed.error+eta),rtol=0,atol=TOL)
    return r61,fixed,influence,identity,observed,ref_cap,old_directions


def verify(run,raw_zip):
    report=checked_result(run,RESULT_SHA)
    source=Path(__file__).with_name('p95_curvature_support.py')
    assert digest(source)==report['program_sha256']
    assert digest(source.with_name('protocol.md'))==digest(run/'protocol.md')==report['protocol_sha256']
    assert digest(source.with_name('theory.md'))==report['theory_sha256']
    source_archive_sha=digest(raw_zip)
    assert source_archive_sha==report['inherited_source_archive_sha256']
    r64=run.parent/'round-64'
    parent=checked_result(r64,R64_SHA)
    receipt=json.loads((r64/'archive_receipt.json').read_text())
    assert parent['new_real_measurements']==0 and receipt['results_sha256']==report['parent_result_sha256']==R64_SHA
    assert report['joint_R61_result_sha256']==R61_SHA
    r39=run.parent/'round-39'
    checked_result(r39,R39_SHA)
    checked_result(run.parent/'round-55',R55_SHA)
    original_table=r39/'nested_curvature_sources.csv'
    assert digest(original_table)==R39_SOURCES_SHA
    with original_table.open(newline='') as f:
        existing=list(csv.DictReader(f))
    with (run.parent/'round-55'/'archive_replay.csv').open(newline='') as f:
        replayed=list(csv.DictReader(f))
    assert len(existing)==len({r['scan'] for r in existing})==18
    assert len(replayed)==4 and {r['original_acquisition']:r['sensor_forward'] for r in replayed}==SOURCES
    assert {r['scan']:r['sensor_forward_id'] for r in existing if float(r['size_um'])==1}==SOURCES

    checkpoint=run/'checkpoint.json'
    assert digest(checkpoint)==report['support_checkpoint_sha256']
    archive=json.loads(checkpoint.read_text())
    assert archive['certificate']==report['certificate']
    binary=run/archive['certificate']['file']
    assert digest(binary)==archive['certificate']['sha256']
    with np.load(binary,allow_pickle=False) as saved:
        directions,offsets=saved['directions'],saved['offsets']
        flat_index,dual=saved['flat_index'],saved['signed_multiplier']
    assert len(archive['support'])==len(directions)==archive['certificate']['directions']==120
    assert len(offsets)==241 and offsets[0]==0 and offsets[-1]==len(flat_index)==len(dual)==100644
    assert np.all(np.diff(offsets)>=0) and np.all(np.isfinite(dual)) and np.all(dual!=0)
    assert np.all((flat_index>=0)&(flat_index<N*(N-3)))
    assert report['observations']=={'original_error_box_nm':EPS.tolist(),'switched_error_box':False,
                                   'fixed_reference_reads':702,'fixed_apertures':216,'new_real_measurements':0}
    r61,fixed,a,identity,observed,ref_cap,old=build_readouts(run)
    np.testing.assert_array_equal(directions,np.vstack([np.eye(108),old]))
    for key in identity:
        np.testing.assert_allclose(identity[key],report['native_aperture_identity'][key],atol=TOL,rtol=0)
    assert report['controls']==controls()
    # The tents of the affine Peano kernel have areas h²/2, h²/4, h²/4, h²/2.
    exact_kernel_area=(.5+.25+.25+.5)*PITCH_NM**2
    cap=exact_kernel_area*fixed.caps[0]
    np.testing.assert_allclose(cap,report['four_point_curvature_cap_nm'],atol=TOL,rtol=0)
    dy=direct_third_difference(observed[:N*N].reshape(N,N))
    analytic=direct_third_difference(fixed.base.reshape(N,N))
    assert np.max(abs(analytic))<cap
    np.testing.assert_allclose(np.max(abs(analytic)),report['analytic_max_four_point_difference_nm'],atol=TOL,rtol=0)
    cap+=ROW_OUTWARD_NM
    delta_truth=fixed.truth[108:]-fixed.center[108:]
    maximum_difference=0.
    max_group_usage=0
    for j,direction in enumerate(directions):
        record=archive['support'][j]
        assert record['direction_index']==j
        v=direction@a
        ref_support=float(abs(v[N*N:])@ref_cap)
        for adj,sign in enumerate((1.,-1.)):
            start,end=offsets[2*j+adj:2*j+adj+2]
            ids,m=flat_index[start:end],dual[start:end]
            assert np.all(np.diff(ids)>0)
            rows,columns=np.divmod(ids,N-3)
            assert np.all(np.diff(columns)[rows[1:]==rows[:-1]]>=4)
            recorded=record['support'][adj]
            assert recorded['sense']==sign and len(ids)==recorded['disjoint_groups']
            max_group_usage=max(max_group_usage,len(ids))
            native=(sign*v[:N*N]).reshape(N,N)
            q=np.zeros_like(dy)
            q[rows,columns]=m
            raw,pad=replay_support(native,dy,cap,EPS[0],q)
            independent=native.copy()
            np.add.at(independent,(rows[:,None],columns[:,None]+np.arange(4)),
                      -m[:,None]*W[None,:])
            terms=EPS[0]*abs(independent).sum()+cap*abs(m).sum()+m@dy[rows,columns]
            baseline=EPS[0]*abs(native).sum()
            combined=min(baseline,terms+pad)+ref_support
            assert sign*(direction@delta_truth) >= -combined-TOL
            np.testing.assert_allclose([raw,pad,baseline+ref_support,combined],
                                       [terms,recorded['outward_roundoff_nm'],
                                        recorded['readout_box_support_nm'],recorded['certified_support_nm']],
                                       atol=TOL,rtol=0)
            maximum_difference=max(maximum_difference,abs(combined-recorded['certified_support_nm']))

    expected=report['second_fold']
    replayed_ranks=propagate_scores(fixed,a,ref_cap,old,archive['support'],r61['fold_results'][1])
    assert len(r61['fold_results'][1]['candidate_rows'])==108
    ranks,weights=order_rank(108)
    np.testing.assert_allclose(weights,[.35,.65],atol=TOL,rtol=0)
    assert ranks.tolist()==[7,6]
    for key in ('old_independent_nm','new_independent_nm','old_effective_cover_nm','new_outer_cover_nm',
                'covered_intersection_nm','lower_array_nm','upper_array_nm','improvement_nm_by_endpoint'):
        np.testing.assert_allclose(expected[key],replayed_ranks[key],atol=1e-8,rtol=0)
    assert not expected['second_fold_positive_certified'] and not replayed_ranks['second_fold_positive_certified']
    np.testing.assert_allclose(report['analytic_truth_p95_nm'],p95(fixed.truth.reshape(2,4,27)),atol=TOL,rtol=0)
    return {'result_sha256':RESULT_SHA,'original_archive_sha256':source_archive_sha,
            'program_sha256':digest(source),'protocol_sha256':report['protocol_sha256'],
            'theory_sha256':report['theory_sha256'],'verifier_sha256':digest(Path(__file__)),
            'parent_result_sha256':R64_SHA,'R61_result_sha256':R61_SHA,'certificate_sha256':digest(binary),
            'checkpoint_sha256':digest(checkpoint),'original_acquisitions_previously_registered':len(existing),
            'original_acquisitions_previously_replayed_R55':len(replayed),'new_real_measurements':0,
            'native_readouts':65536,'reference_readouts':702,'fixed_apertures':216,
            'dual_senses_replayed':240,'dual_nonzeros_replayed':len(dual),'largest_group_count':max_group_usage,
            'maximum_support_replay_difference_nm':maximum_difference,'all_groups_disjoint_per_sense':True,
            'replayed_second_fold_rank_cover_nm':replayed_ranks['covered_intersection_nm'],
            'replayed_rank_statuses':[x['status'] for x in replayed_ranks['rank_solver']]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
