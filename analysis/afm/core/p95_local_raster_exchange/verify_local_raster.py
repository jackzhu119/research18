"""Rebuild the R69 endpoint and check the recorded block search."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import BSpline

from archive_equivalence import checked_result, digest
from p95_global_curvature import NATIVE_NM
from p95_local_raster_exchange import (
    BLOCK_SECONDS, BLOCK_STRIDE, BLOCK_WIDTH, Exchange, FixedReadings, PhysicalModel,
    R62_SHA, R67_SHA, R68_SHA, affected_samples, block_order, controls, make_block_problem,
)
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_witness import R39_SHA, R55_SHA


RESULT_SHA = '9f2f6fc7a7faeee539c1faa560ab391ff57d4e2d5df744e5a32910330360c509'


def exact_axis(knots,position):
    rational=Fraction(float(position))
    if rational==knots[-1]:
        return {len(knots)-5:Fraction(1)}
    values={i:Fraction(1) for i in range(len(knots)-1) if knots[i]<=rational<knots[i+1]}
    for degree in range(1,4):
        derived={}
        for j in range(len(knots)-degree-1):
            val=Fraction(0)
            if j in values and knots[j+degree]!=knots[j]:
                val+=(rational-knots[j])*values[j]/(knots[j+degree]-knots[j])
            if j+1 in values and knots[j+degree+1]!=knots[j+1]:
                val+=(knots[j+degree+1]-rational)*values[j+1]/(knots[j+degree+1]-knots[j+1])
            if val:
                derived[j]=val
        values=derived
    assert sum(values.values())==1 and min(values.values())>0
    return values


def exact_pixel(knots,coeff,row,col):
    yl=exact_axis(knots,NATIVE_NM[row])
    xl=exact_axis(knots,NATIVE_NM[col])
    return sum(a*b*Fraction(float(coeff[i,j])) for i,a in yl.items() for j,b in xl.items())


def endpoint(path,exchange,initial):
    m=exchange.model
    r=m.readings
    with np.load(path,allow_pickle=False) as data:
        knots=data['knots_nm']
        u=data['readout_coefficients_nm']
        q=data['row_polynomial_coefficients_nm']
        ref=data['reference_baseline']
        archive_p95=data['p95_nm']
    np.testing.assert_array_equal(knots,m.spline.knots)
    l=m.spline.count
    coeff=u.reshape(l,l)
    yterms=q.reshape(l,3)
    basis=BSpline(knots,np.eye(l),3)
    vals=basis(NATIVE_NM)
    np.testing.assert_allclose(vals.sum(axis=1),1.,atol=TOL,rtol=0)
    readout=vals@coeff@vals.T
    polynomial=vals@yterms@np.polynomial.polynomial.polyvander(NORMAL,2).T
    z=r.base+readout.ravel()+polynomial.ravel()
    g=r.geometry
    y=np.r_[g.ty.ravel(),g.zy.ravel()]
    x=np.r_[g.tx.ravel(),g.zx.ravel()]
    repl=np.sum((basis(SCALE_NM*y)@coeff)*basis(SCALE_NM*x),axis=1)
    repl+=np.sum((basis(SCALE_NM*y)@yterms)*np.polynomial.polynomial.polyvander(x,2),axis=1)
    raw=r.error-np.r_[readout.ravel(),repl+r.reference_drift@ref]
    maxerr=np.array([abs(k).max() for k in np.split(raw,[N*N,N*N+696])])
    assert maxerr[0]<=EPS[0]+TOL and np.all(maxerr[1:]<EPS[1:])

    t=knots/SCALE_NM
    xg=(t[1:-3]+t[2:-2]+t[3:-1])/3
    poly_coefficient=np.linalg.solve(basis(SCALE_NM*xg),np.polynomial.polynomial.polyvander(xg,2))
    surface=coeff+yterms@poly_coefficient.T
    d=basis.derivative(2).c[:l-2]
    c=abs(np.r_[(surface@d.T).ravel(),(d@surface).ravel()])+m.spline.base_envelope
    assert np.all(c<m.spline.cap)
    ar=endpoints(z.reshape(N,N))[0]
    true_p95=p95(ar)
    ranks=np.sort(ar.reshape(2,108),axis=1)[:,-7:-5]@[.35,.65]
    np.testing.assert_allclose(true_p95,ranks,atol=TOL,rtol=0)
    np.testing.assert_allclose(true_p95,archive_p95,atol=TOL,rtol=0)

    anchor=initial[:m.width].reshape(l,l)
    affected,_=affected_samples(exchange.native,np.flatnonzero(u!=anchor.ravel()))
    unchanged=np.setdiff1d(np.arange(N*N),affected)
    old=vals@anchor@vals.T
    np.testing.assert_allclose(readout.ravel()[unchanged],old.ravel()[unchanged],atol=TOL,rtol=0)
    assert np.all(anchor.ravel()>=m.lo) and np.all(anchor.ravel()<=m.hi)
    fault=abs(raw[:N*N])-EPS[0]
    stressed=r.error[:N*N]
    suspects=np.flatnonzero(fault>1e-13)
    candidates=suspects[np.argsort(-fault[suspects],kind='stable')[:8]]
    old_block=abs(EPS[0]-abs(stressed-old.ravel()))<1e-15
    inspect=np.union1d(candidates,suspects[old_block[suspects]])
    rational_knots=[Fraction(float(v)) for v in knots]
    eps=Fraction(float(EPS[0]))
    rational=[]
    for k in inspect:
        row,col=divmod(int(k),N)
        seed=Fraction(float(stressed[k]))
        initial_error=seed-exact_pixel(rational_knots,anchor,row,col)
        final_error=seed-exact_pixel(rational_knots,coeff,row,col)
        excess=abs(final_error)-eps
        rational.append({'pixel_index':int(k),'excess_nm':float(excess),
                         'R67_at_same_boundary':bool(initial_error==eps and final_error>eps or
                                                    initial_error==-eps and final_error < -eps)})
    counter=max((p['excess_nm'] for p in rational),default=0.)
    assert counter>0. and any(p['R67_at_same_boundary'] for p in rational)
    return {'p95_nm':true_p95.tolist(),'readout_error_max_nm':maxerr.tolist(),
            'curvature_bound_nm_inverse':[float(k.max()) for k in np.split(c,[m.spline.divider])],
            'native_shift_nm':float(abs(readout).max()),
            'native_affected':len(affected),'native_unchanged_certified':len(unchanged),
            'native_over_limit_by_more_than_1e_13_nm_count':len(suspects),
            'rational_replay_uses_stored_binary_values':True,'rational_boundary_audit':rational,
            'max_proved_original_box_excess_nm':counter,
            'positive_straight_line_repair_from_R67_excluded':True,
            'strict_original_native_box_passed':False}


def verify(run, raw_zip):
    report=checked_result(run,RESULT_SHA)
    program=Path(__file__).with_name('p95_local_raster_exchange.py')
    assert digest(program)==report['program_sha256']
    assert digest(program.with_name('protocol.md'))==digest(run/'protocol.md')==report['protocol_sha256']
    assert digest(program.with_name('theory.md'))==report['theory_sha256']
    raw=digest(raw_zip)
    assert raw==report['inherited_source_archive_sha256']
    check=run/'checkpoint.json'
    assert digest(check)==report['checkpoint_sha256']
    assert json.loads(check.read_text())=={name:report[name] for name in ('history','best','boundary')}
    assert report['controls']==controls()
    assert [report['block_width'],report['block_stride'],report['per_block_budget_seconds']]==[
        BLOCK_WIDTH,BLOCK_STRIDE,BLOCK_SECONDS]
    assert report['total_budget_seconds']==120.
    assert report['original_reads']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert report['original_error_box_nm']==EPS.tolist()
    parent=run.parent/'round-68'
    r68=checked_result(parent,R68_SHA)
    receipt=json.loads((parent/'archive_receipt.json').read_text())
    assert report['parent_result_sha256']==receipt['results_sha256']==R68_SHA
    assert report['inherited_global_second_fold_outer_nm']==r68['inherited_second_fold_outer_nm']
    assert report['R66_required_shift_lower_nm']==r68['r66_required_shift_lower_nm']
    assert report['fixed_rank_groups']==r68['fixed_rank_groups']
    source=parent/r68['best_witness_file']
    assert digest(source)==r68['best_witness_sha256']==report['initial_surface_sha256']
    r67=checked_result(run.parent/'round-67',R67_SHA)
    original=run.parent/'round-67'/r67['coefficient_witness_file']
    assert digest(original)==r67['coefficient_witness_sha256']
    assert report['R67_result_sha256']==R67_SHA

    r39=run.parent/'round-39'
    checked_result(r39,R39_SHA)
    checked_result(run.parent/'round-55',R55_SHA)
    table=r39/'nested_curvature_sources.csv'
    assert digest(table)==R39_SOURCES_SHA
    with table.open(newline='') as f:
        sources=list(csv.DictReader(f))
    with (run.parent/'round-55'/'archive_replay.csv').open(newline='') as f:
        reused=list(csv.DictReader(f))
    assert len(sources)==len({x['scan'] for x in sources})==18
    assert len(reused)==4 and {r['original_acquisition']:r['sensor_forward'] for r in reused}==SOURCES
    assert {r['scan']:r['sensor_forward_id'] for r in sources if float(r['size_um'])==1}==SOURCES

    m=PhysicalModel(FixedReadings(checked_result(run.parent/'round-62',R62_SHA)))
    assert report['full_curvature_bounds_nm_inverse']==m.readings.caps.tolist()
    ex=Exchange(m,[np.asarray(g) for g in report['fixed_rank_groups']])
    with np.load(source,allow_pickle=False) as a,np.load(original,allow_pickle=False) as b:
        for name in ('knots_nm','readout_coefficients_nm','row_polynomial_coefficients_nm','reference_baseline'):
            np.testing.assert_array_equal(a[name],b[name])
        initial=np.r_[a['readout_coefficients_nm'],a['row_polynomial_coefficients_nm'],a['reference_baseline']]
    verified_initial=ex.physical(initial)
    np.testing.assert_allclose(verified_initial['p95_nm'],report['initial_verified_surface']['p95_nm'],atol=TOL,rtol=0)
    queue,active=block_order(ex,initial)
    assert len(queue)==report['search_summary']['available_blocks']==169
    assert active==report['search_summary']['R67_epigraph_active_apertures']
    previous=verified_initial['p95_nm'][1]
    kept=[]
    states={}
    for i,row in enumerate(report['history']):
        score,y,x,block=queue[i]
        assert row['priority']==i+1 and (row['y_start'],row['x_start'])==(y,x)
        np.testing.assert_allclose(row['R67_sensitivity_weight'],-score,atol=TOL,rtol=0)
        _,affected,A,_=make_block_problem(ex,initial,block)
        assert list(A.shape)==row['lp_shape'] and A.nnz==row['lp_nonzeros']
        assert len(affected)==row['affected_pixel_count']
        states[str(row['status'])]=states.get(str(row['status']),0)+1
        if row['accepted']:
            v=row['accepted_p95_nm'][1]
            assert row['whole_observation_replay_passed'] and v<previous-TOL
            assert abs(v-row['segment_predicted_p95_nm'])<TOL
            assert 0.<=row['segment_selected_step']<=row['maximum_raster_safe_step']<=1.
            kept.append((i+1,v))
            previous=v
    logs=[(int(i),float(s)) for i,s in re.findall(r'^Block (\d+) accepted, second-fold P95 ([0-9.-]+) nm$',
                                                (run/'run.log').read_text(),re.M)]
    np.testing.assert_allclose(logs,kept,atol=TOL,rtol=0)
    path=run/report['best_witness_file']
    assert digest(path)==report['best_witness_sha256']
    direct=endpoint(path,ex,initial)
    for key in ('p95_nm','readout_error_max_nm','curvature_bound_nm_inverse','native_shift_nm'):
        np.testing.assert_allclose(direct[key],report['best'][key],atol=TOL,rtol=0)
    assert direct['native_affected']==report['boundary']['native_affected_pixels']
    assert direct['native_unchanged_certified']==report['boundary']['native_unchanged_pixels_bound_by_R67']
    assert direct['p95_nm'][1]>0. and not report['boundary']['certified_negative']
    return {'result_sha256':RESULT_SHA,'program_sha256':digest(program),'verifier_sha256':digest(Path(__file__)),
            'original_archive_sha256':raw,'protocol_sha256':report['protocol_sha256'],'theory_sha256':report['theory_sha256'],
            'checkpoint_sha256':digest(check),'best_witness_sha256':digest(path),'parent_result_sha256':R68_SHA,
            'prior_registered_original_acquisitions':len(sources),'prior_R55_original_replays':len(reused),
            'original_reads':report['original_reads'],'visited_blocks':len(report['history']),
            'accepted_blocks':len(kept),'status_counts':states,'accepted_history_matches_log':True,
            'initial_and_final_coefficients_replayed':True,'intermediate_accepted_coefficients_saved':False,
            'independent_endpoint':direct,'retain_strict_upper_from_R67_nm':verified_initial['p95_nm'][1]}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
