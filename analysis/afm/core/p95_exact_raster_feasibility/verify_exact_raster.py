"""Rebuild the R68 first master and replay its preserved feasible surface."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from archive_equivalence import checked_result, digest
from p95_exact_raster_feasibility import Exchange, PhysicalModel, FixedReadings, small_controls
from p95_global_curvature import NATIVE_NM
from p95_support_cuts import atomic_json
from quadratic_references import EPS
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL
from verify_spline_witness import RESULT_SHA as R67_SHA, R62_SHA, R66_SHA, replay_surface
from verify_witness import R39_SHA, R55_SHA


RESULT_SHA = '0a17c3cdda3d2b08ef1c7af169e47d4d7b4bba253d704ccb09c3871ecea6c4d3'


def verify(run,raw_zip):
    report=checked_result(run,RESULT_SHA)
    program=Path(__file__).with_name('p95_exact_raster_feasibility.py')
    assert digest(program)==report['program_sha256']
    assert digest(program.with_name('protocol.md'))==digest(run/'protocol.md')==report['protocol_sha256']
    assert digest(program.with_name('theory.md'))==report['theory_sha256']
    raw_sha=digest(raw_zip)
    assert raw_sha==report['inherited_source_archive_sha256']
    checkpoint=run/'checkpoint.json'
    assert digest(checkpoint)==report['checkpoint_sha256']
    assert json.loads(checkpoint.read_text())=={k:report[k] for k in ('history','best','dual')}
    assert report['dual'] is None and not (run/'fixed-group-dual.npz').exists()
    [master]=report['history']
    assert master['iteration']==1 and master['solver_status']==1 and master['solver_objective_nm'] is None
    assert report['controls']==small_controls()

    history=run.parent
    run67=history/'round-67'
    r67=checked_result(run67,R67_SHA)
    receipt=json.loads((run67/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==report['parent_result_sha256']==R67_SHA
    assert report['original_reads']==r67['original_reads'] and report['original_reads']['new_real_measurements']==0
    assert report['fixed_rank_groups']==r67['fixed_rank_groups']
    r66=checked_result(history/'round-66',R66_SHA)
    assert report['inherited_second_fold_outer_nm']==r66['inherited_second_fold_outer_nm']
    assert report['r66_required_shift_lower_nm']==r66['methods'][1]['certified_native_shift_lower_nm']
    assert report['readout_error_box_nm']==EPS.tolist()
    r39=history/'round-39'
    checked_result(r39,R39_SHA)
    archive_index=r39/'nested_curvature_sources.csv'
    assert digest(archive_index)==R39_SOURCES_SHA
    with archive_index.open(newline='') as stream:
        records=list(csv.DictReader(stream))
    checked_result(history/'round-55',R55_SHA)
    with (history/'round-55'/'archive_replay.csv').open(newline='') as stream:
        reused=list(csv.DictReader(stream))
    assert len(records)==len({p['scan'] for p in records})==18
    assert len(reused)==4 and {p['original_acquisition']:p['sensor_forward'] for p in reused}==SOURCES
    assert {p['scan']:p['sensor_forward_id'] for p in records if float(p['size_um'])==1}==SOURCES

    model=PhysicalModel(FixedReadings(checked_result(history/'round-62',R62_SHA)))
    assert model.readings.caps.tolist()==report['curvature_bounds_nm_inverse']
    groups=[np.asarray(g) for g in report['fixed_rank_groups']]
    exchange=Exchange(model,groups)
    d=exchange.collocation
    knots=model.spline.knots
    sites=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    indices=np.abs(sites[:,None]-NATIVE_NM).argmin(axis=1)
    E=BSpline(knots,np.eye(model.spline.count),3)(NATIVE_NM[indices])
    assert len(indices)==len(np.unique(indices))==53
    assert len(exchange.picks)==53**2
    assert indices.tolist()==d['one_axis_indices']==report['collocation']['one_axis_indices']
    inv=np.linalg.solve(E,np.eye(len(indices)))
    residual=float(np.linalg.norm(np.eye(len(indices))-inv@E,ord=np.inf))
    assert residual<1e-12
    np.testing.assert_allclose(d['inverse_infinity_norm_bound'],np.linalg.norm(inv,ord=np.inf)/(1-residual),
                               atol=TOL,rtol=0)
    assert d==report['collocation']
    previous=run67/r67['coefficient_witness_file']
    proposed=run/report['best_witness_file']
    assert digest(previous)==r67['coefficient_witness_sha256']
    assert digest(proposed)==report['best_witness_sha256']
    with np.load(previous,allow_pickle=False) as before, np.load(proposed,allow_pickle=False) as after:
        for key in ('knots_nm','readout_coefficients_nm','row_polynomial_coefficients_nm','reference_baseline'):
            np.testing.assert_array_equal(before[key],after[key])
        np.testing.assert_allclose(before['p95_nm'],after['p95_nm'],atol=TOL,rtol=0)
        state=np.r_[after['readout_coefficients_nm'],after['row_polynomial_coefficients_nm'],after['reference_baseline']]
    direct,_=replay_surface(previous,model.readings,model.spline)
    same=exchange.physical(state)
    for p in ('p95_nm','native_shift_nm','readout_error_max_nm','curvature_bound_nm_inverse'):
        np.testing.assert_allclose(same[p],report['best'][p],atol=TOL,rtol=0)
        np.testing.assert_allclose(report['best'][p],report['old_feasible_surface'][p],atol=TOL,rtol=0)
    np.testing.assert_allclose(direct['verified_p95_nm'],same['p95_nm'],atol=TOL,rtol=0)
    assert not same['negative_with_readout_margin'] and not same['negative_needs_boundary_check']

    samples=exchange.native@state[:model.width]
    upper=exchange.high-samples<=TOL
    lower=samples-exchange.low<=TOL
    upper[exchange.picks]=True
    lower[exchange.picks]=True
    A,b=exchange.matrix(np.flatnonzero(upper),np.flatnonzero(lower))
    full=np.r_[state,[exchange.scores(state)[108+g].max() for g in groups]]
    assert np.all(full>=exchange.box_lo-TOL) and np.all(full<=exchange.box_hi+TOL)
    assert list(A.shape)==master['lp_shape'] and int(A.nnz)==master['lp_nonzeros']
    seeded_error=float(np.max(A@full-b))
    assert seeded_error<2e-9
    return {'result_sha256':RESULT_SHA,'program_sha256':digest(program),'verifier_sha256':digest(Path(__file__)),
            'original_archive_sha256':raw_sha,'checkpoint_sha256':digest(checkpoint),'best_witness_sha256':digest(proposed),
            'parent_result_sha256':R67_SHA,'parent_curve_sha256':digest(previous),'protocol_sha256':report['protocol_sha256'],
            'theory_sha256':report['theory_sha256'],'previously_registered_original_acquisitions':len(records),
            'previously_replayed_original_acquisitions_R55':len(reused),'readout_counts':report['original_reads'],
            'collocation_grid_points':len(exchange.picks),'collocation_inverse_residual':residual,
            'master_shape_rebuilt':list(A.shape),'master_nnz_rebuilt':int(A.nnz),
            'seeded_upper_native_constraints':int(upper.sum()),'seeded_lower_native_constraints':int(lower.sum()),
            'seeded_numerical_residual_nm':seeded_error,'initial_master_timed_out':True,'new_solver_vector_available':False,
            'new_rank_dual_available':False,'best_is_R67_surface':True,'original_readouts_replayed':direct,
            'controls_replayed':report['controls']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
