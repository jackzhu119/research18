"""Rebuild the archived R67 surface and replay each original measurement."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_global_curvature import FixedReadings, NATIVE_NM, SplineDesign
from p95_spline_readout_box import small_controls
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_error_distance import RESULT_SHA as R66_SHA
from verify_global import RESULT_SHA as R63_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = '84e7c81ee17c8ad1656e757761427cdcee1b58d4960d9a68e361f0d493ae6bce'


def replay_surface(path, fixed, design):
    g=fixed.geometry
    with np.load(path,allow_pickle=False) as data:
        knots=data['knots_nm']
        readout=data['readout_coefficients_nm'].reshape(design.count,design.count)
        row_terms=data['row_polynomial_coefficients_nm'].reshape(design.count,3)
        baseline=data['raster_baseline']
        reference_baseline=data['reference_baseline']
        archived_target=data['p95_nm']
    np.testing.assert_array_equal(knots,design.knots)
    basis=BSpline(knots,np.eye(design.count),3)
    native=basis(NATIVE_NM)
    assert not np.any(native<0.)
    np.testing.assert_allclose(native.sum(axis=1),1.,atol=TOL,rtol=0)
    native_row_polynomial=native@row_terms
    np.testing.assert_allclose(-native_row_polynomial.ravel(),baseline,atol=TOL,rtol=0)
    b=np.polynomial.polynomial.polyvander(NORMAL,2)
    readout_delta=native@readout@native.T
    surface_delta=readout_delta+native_row_polynomial@b.T
    gauge=surface_delta.ravel()+fixed.raster_drift@baseline
    np.testing.assert_allclose(gauge,readout_delta.ravel(),atol=TOL,rtol=0)
    row_nnz=np.repeat(np.arange(N*N),np.diff(design.native.indptr))
    keep=design.native.data>0.
    logical_coeff=readout.ravel()[design.native.indices[keep]]
    stresses=fixed.error[row_nnz[keep]]
    assert np.all((stresses-EPS[0]<=logical_coeff)&(logical_coeff<=stresses+EPS[0]))

    y=np.r_[g.ty.ravel(),g.zy.ravel()]
    x=np.r_[g.tx.ravel(),g.zx.ravel()]
    y_basis=basis(SCALE_NM*y)
    x_basis=basis(SCALE_NM*x)
    reference_polynomial=np.sum((y_basis@row_terms)*np.polynomial.polynomial.polyvander(x,2),axis=1)
    reference_delta=np.sum((y_basis@readout)*x_basis,axis=1)+reference_polynomial
    residual=fixed.error-np.r_[gauge,reference_delta+fixed.reference_drift@reference_baseline]
    max_errors=[float(np.max(abs(e))) for e in np.split(residual,[N*N,N*N+696])]
    assert max_errors[0]<=EPS[0]+TOL and np.all(np.asarray(max_errors[1:])<EPS[1:])

    # Reconstruct the same tensor coefficient field through independent
    # collocation of each monomial, then differentiate the SciPy spline basis.
    t=knots/SCALE_NM
    sites=(t[1:-3]+t[2:-2]+t[3:-1])/3
    monomials=np.linalg.solve(basis(SCALE_NM*sites),np.polynomial.polynomial.polyvander(sites,2))
    surface=readout+row_terms@monomials.T
    b2=basis.derivative(2).c[:design.count-2]
    curvature=np.r_[(surface@b2.T).ravel(),(b2@surface).ravel()]
    np.testing.assert_allclose(curvature,design.curvature@surface.ravel(),atol=TOL,rtol=0)
    envelope=abs(curvature)+design.base_envelope
    assert np.all(envelope<design.cap)
    maximum_curv=[float(z.max()) for z in np.split(envelope,[design.divider])]
    targets=endpoints(fixed.base.reshape(N,N)+surface_delta)[0]
    actual=p95(targets)
    rank=np.sort(targets.reshape(2,108),axis=1)[:,-7:-5]@[.35,.65]
    np.testing.assert_allclose(actual,archived_target,atol=TOL,rtol=0)
    np.testing.assert_allclose(rank,actual,atol=TOL,rtol=0)
    return {'verified_p95_nm':actual.tolist(),
            'verified_native_error_shift_nm':float(np.max(abs(readout_delta))),
            'native_row_cancellation_residual_nm':float(np.max(abs(gauge-readout_delta.ravel()))),
            'readout_max_nm':max_errors,'curvature_bound_nm_inverse':maximum_curv,
            'native_lower_bound_active_pixels':int(np.count_nonzero(residual[:N*N] <= -EPS[0]+TOL)),
            'native_upper_bound_active_pixels':int(np.count_nonzero(residual[:N*N] >= EPS[0]-TOL))},targets


def verify(run,raw_zip):
    report=checked_result(run,RESULT_SHA)
    program=Path(__file__).with_name('p95_spline_readout_box.py')
    assert digest(program)==report['program_sha256']
    assert digest(program.with_name('protocol.md'))==digest(run/'protocol.md')==report['protocol_sha256']
    assert digest(program.with_name('theory.md'))==report['theory_sha256']
    raw_sha=digest(raw_zip)
    assert raw_sha==report['inherited_source_archive_sha256']
    checkpoint=run/'checkpoint.json'
    assert digest(checkpoint)==report['checkpoint_sha256']
    assert json.loads(checkpoint.read_text())=={
        'stage':'verified','candidate':report['candidate'],'solver':report['solver'],
        'coefficient_witness_sha256':report['coefficient_witness_sha256']}
    r66=checked_result(run.parent/'round-66',R66_SHA)
    seal=json.loads((run.parent/'round-66'/'archive_receipt.json').read_text())
    assert report['parent_result_sha256']==seal['results_sha256']==R66_SHA
    assert report['original_reads']==r66['original_reads'] and r66['original_reads']['new_real_measurements']==0
    r63=checked_result(run.parent/'round-63',R63_SHA)
    assert report['fixed_rank_groups']==r63['inner']['fixed_groups']
    assert report['identical_budget_R63_inner']['lp_shape']==r63['inner']['lp_shape']
    assert report['identical_budget_R63_inner']['analytic_fallback']==r63['inner']['analytic_fallback']
    assert report['r66_required_shift_lower_nm']==r66['methods'][1]['certified_native_shift_lower_nm']
    assert report['reference_only_r66_p95_lower_nm']==r66['methods'][1]['oracle_native_error_fixed_p95_lower_nm']
    assert report['small_controls']==small_controls()

    r39=run.parent/'round-39'
    checked_result(r39,R39_SHA)
    r55=run.parent/'round-55'
    checked_result(r55,R55_SHA)
    index=r39/'nested_curvature_sources.csv'
    assert digest(index)==R39_SOURCES_SHA
    with index.open(newline='') as stream:
        records=list(csv.DictReader(stream))
    with (r55/'archive_replay.csv').open(newline='') as stream:
        reused=list(csv.DictReader(stream))
    assert len(records)==len({row['scan'] for row in records})==18
    assert len(reused)==4 and {row['original_acquisition']:row['sensor_forward'] for row in reused}==SOURCES
    assert {row['scan']:row['sensor_forward_id'] for row in records if float(row['size_um'])==1}==SOURCES
    fixed=FixedReadings(checked_result(run.parent/'round-62',R62_SHA))
    design=SplineDesign(fixed)
    assert report['curvature_limits_nm_inverse']==fixed.caps.tolist()
    path=run/report['coefficient_witness_file']
    assert digest(path)==report['coefficient_witness_sha256']
    direct,depths=replay_surface(path,fixed,design)
    verify_keys={'verified_p95_nm':'p95_nm','verified_native_error_shift_nm':'native_shift_nm',
                 'readout_max_nm':'maximum_readout_error_nm','curvature_bound_nm_inverse':'continuous_curvature_bounds_nm_inverse'}
    for key,saved in verify_keys.items():
        np.testing.assert_allclose(direct[key],report['candidate'][saved],atol=TOL,rtol=0)
    ranks,weights=order_rank(108)
    groups=[np.asarray(x) for x in report['fixed_rank_groups']]
    assert [len(x) for x in groups]==(108-ranks+1).tolist()
    exact_envelope=float(np.array([np.max(depths[1].ravel()[g]) for g in groups])@weights)
    signed_difference=exact_envelope-report['solver']['fixed_group_upper_nm']
    assert exact_envelope>=direct['verified_p95_nm'][1]-TOL
    assert report['decision']=='unresolved_full_model' and direct['verified_p95_nm'][1]>0.
    assert report['solver']['solver_status']==0 and not report['analytic_fallback']
    np.testing.assert_allclose(report['analytic_control']['p95_nm'],r66['analytic_p95_nm'],atol=TOL,rtol=0)
    return {'result_sha256':RESULT_SHA,'original_archive_sha256':raw_sha,
            'program_sha256':digest(program),'verifier_sha256':digest(Path(__file__)),
            'protocol_sha256':report['protocol_sha256'],'theory_sha256':report['theory_sha256'],
            'parent_result_sha256':R66_SHA,'checkpoint_sha256':digest(checkpoint),'witness_npz_sha256':digest(path),
            'original_acquisitions_previously_registered':len(records),
            'original_acquisitions_previously_replayed_R55':len(reused),'new_real_measurements':0,
            'verified_readout_counts':report['original_reads'],'replay':direct,
            'recomputed_fixed_group_upper_nm':exact_envelope,
            'recomputed_minus_reported_solver_epigraph_nm':signed_difference,
            'p95_change_from_analytic_control_nm':(np.array(direct['verified_p95_nm'])-r66['analytic_p95_nm']).tolist()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ('run','archive','output'):
        parser.add_argument(label,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
