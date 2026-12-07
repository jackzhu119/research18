"""Compare one relative-drift calibration with one mean-drift calibration."""

import argparse
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import time_limit
from p95_full_cross_compatibility import (Readouts, compatible_rows, encode_rows, lift, minimum,
                                         project, ref_coordinates)
from p95_global_curvature import FixedReadings, INNER_SECONDS, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL
from reference_lines import TOL, p95
from verify_exact_segment import decode, encode_step, rat
from verify_full_cross import RESULT_SHA as R74_SHA
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_witness import RESULT_SHA as R62_SHA


CALIBRATION_NM = rat(EPS[1])


def split_slopes(slope0,slope2,span):
    return span*(slope2-slope0),span*(slope2+slope0)/2


def at(coefficients,point,tau):
    a,b,g = coefficients
    return a*point[0]+b*point[1]+g*tau


def interval_distance(values):
    lo,hi = sorted(values)
    minimum_abs = max(Fraction(0),lo,-hi)
    return lo,hi,minimum_abs


def controls():
    f = Fraction
    relative,average = split_slopes(f(1),f(3),f(2))
    tilt = average/2
    relative_after,mean_after = split_slopes(1-tilt,3-tilt,2)
    assert relative_after==relative==4 and mean_after==0
    test = interval_distance([f(4),f(6)])
    assert test == (4,6,4) and interval_distance([f(-1),f(1)])[2]==0
    critical = test[2]/2
    assert 2*critical==test[0] and 2*(critical-f(1,10))<test[0]
    return {'relative_before_after_plane_nm':[float(relative),float(relative_after)],
            'mean_after_plane_nm':float(mean_after),'synthetic_critical_per_calibration_nm':float(critical),
            'inclusive_boundary_test_passed':True}


class Calibration:
    def __init__(self, read):
        coords = ref_coordinates(read.fixed.geometry)
        k = [(x,y) for x,y,i in coords if i==0]
        l = [(x,y) for x,y,i in coords if i==2]
        assert [y for x,y in k]==[y for x,y in l]
        self.span = k[-1][1]-k[0][1]
        outer = [(seg[-1][0]-seg[0][0])/self.span for seg in (k,l)]
        assert outer[0]==outer[1]
        self.outer_x_secant_slope = outer[0]
        pairs = [split_slopes(ref[1],ref[5],self.span) for _,_,ref in read.anchors]
        pairs.append(split_slopes(-read.g_lines[0][1],-read.g_lines[2][1],self.span))
        self.relative,self.mean = list(zip(*pairs,strict=True))
        y_fits = []
        for i in range(5):
            line = [(x,y) for x,y,j in coords if j==i]
            t = [y if i<3 else x for x,y in line]
            y = [value for _,value in line]
            slope = (y[-1]-y[0])/(t[-1]-t[0])
            offset = y[0]-slope*t[0]
            assert all(v == offset+slope*u for u,v in zip(t,y,strict=True))
            y_fits.append((offset,slope))
        assert all(y_fits[i]==(0,1) for i in range(3))
        self.plane_secants = y_fits
        y = np.broadcast_to(NORMAL[:,None],(N,N)).ravel()
        self.depth_response = read.fixed.aperture@y
        assert np.max(abs(self.depth_response))<TOL

    def mean_control(self, point,tau,depths):
        before = at(self.mean,point,tau)
        plane = before/self.span
        old_readout_drift_change = [-plane*r[1] for r in self.plane_secants]
        rel,avg = split_slopes(old_readout_drift_change[0],old_readout_drift_change[2],self.span)
        assert rel==0 and before+avg==0
        scores = depths+float(plane)*self.depth_response.reshape(2,4,27)
        np.testing.assert_allclose(scores,depths,atol=TOL,rtol=0)
        return scores,{'mean_drift_before_plane_nm':float(before),'mean_drift_after_plane_nm':0.,
                       'relative_drift_at_same_witness_nm':float(at(self.relative,point,tau)),
                       'plane_y_coefficient_nm':encode_step(plane),
                       'maximum_aperture_shift_numeric_nm':float(np.max(abs(scores-depths))),
                       'p95_nm':p95(scores).tolist()}


def choose_lift(point,rows):
    answer = lift(point,rows)
    assert answer is not None
    tau,lo,hi = answer
    return tau,[encode_step(lo),encode_step(hi)]


def evaluate_case(read,calibration,forms,record,verified,local,geometry,multiplicity,w):
    old = record['compared_methods']['all_five']
    original_rows = [tuple(map(decode,row)) for row in old['full_3_variable_rows']]
    assert original_rows == compatible_rows(read.physical_rows(),geometry,w,True)
    original_point = tuple(map(decode,old['point_weights_H0_R67_R72'][1:]))
    original_tau = decode(old['harmonic_parameter_nm'])
    assert sum(map(decode,old['point_weights_H0_R67_R72']))==1
    original_score = decode(old['rank_minimum_exact_from_binary_scores'])
    base = verified['rank_minimum_nm']
    np.testing.assert_allclose(float(original_score),base,atol=TOL,rtol=0)
    original_depths,readback = read.validate(original_point,original_tau,local,w,True)
    np.testing.assert_allclose(readback['p95_nm'],old['p95_nm'],atol=TOL,rtol=0)
    average_depth,baseline = calibration.mean_control(original_point,original_tau,original_depths)
    baseline['old_family_minimum_nm'] = float(original_score)
    baseline['all_702_old_reference_plane_residuals_exactly_zero'] = True

    tau0,tau1 = map(decode,old['harmonic_interval_nm'])
    margin_lo,margin_hi,critical = interval_distance([at(calibration.relative,original_point,t) for t in (tau0,tau1)])
    critical_per_measurement = critical/multiplicity
    relative_rows = original_rows+[(*tuple(sign*v for v in calibration.relative),CALIBRATION_NM*multiplicity)
                                   for sign in (-1,1)]
    projected = project(relative_rows)
    point,minimum_score,counts = minimum(projected,forms)
    tau,span = choose_lift(point,relative_rows)
    optimized,metrics = read.validate(point,tau,local,w,True)
    discrepancy = at(calibration.relative,point,tau)
    assert abs(discrepancy)<=CALIBRATION_NM*multiplicity
    assert minimum_score>=original_score
    np.testing.assert_allclose(metrics['p95_nm'][1],float(minimum_score),atol=TOL,rtol=0)
    old_unique = verified['tie_vertices_at_minimum']==1
    if old_unique:
        assert (minimum_score==original_score)==(CALIBRATION_NM>=critical_per_measurement)
    effect = minimum_score-original_score
    return {'calibration_factor':multiplicity,'relative_allowed_difference_nm':float(CALIBRATION_NM*multiplicity),
            'mean_calibration':baseline,'old_optimum_point_unique':old_unique,
            'old_optimum_relative_drift_interval_nm':[float(margin_lo),float(margin_hi)],
            'critical_scalar_halfwidth_nm':float(critical_per_measurement) if old_unique else None,
            'critical_scalar_halfwidth_exact_nm':encode_step(critical_per_measurement) if old_unique else None,
            'critical_equality_compatible':old_unique,
            'relative_calibrated_family_minimum_nm':float(minimum_score),'relative_minus_mean_family_minimum_nm':float(effect),
            'relative_calibration':{'point_weights_H0_R67_R72':[encode_step(1-sum(point)),*map(encode_step,point)],
                                    'harmonic_parameter_nm':encode_step(tau),'harmonic_interval_nm':span,
                                    'relative_drift_difference_nm':float(discrepancy),
                                    'relative_drift_difference_exact_nm':encode_step(discrepancy),
                                    'rank_minimum_exact_from_binary_scores':encode_step(minimum_score),
                                    'rank_details':counts,'projected_halfspaces':encode_rows(projected),
                                    'full_3_variable_rows':encode_rows(relative_rows),**metrics}},average_depth,optimized


def run(parent,saved,verified,output,base):
    root = parent.parent
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    read = Readouts(root,fixed,SplineDesign(fixed))
    cal = Calibration(read)
    previous = parent/saved['endpoint_archive']
    assert digest(previous)==saved['endpoint_archive_sha256']
    with np.load(previous,allow_pickle=False) as z:
        prior_depths=z['anchor_depths_nm']
    np.testing.assert_allclose(prior_depths,read.depths,atol=TOL,rtol=0)
    columns = [list(map(rat,row[108:])) for row in prior_depths]
    forms = [(a,b-a,c-a) for a,b,c in zip(*columns,strict=True)]
    details = {'common_calibration_span_normalized':float(cal.span),
               'outer_lines_exact_common_x_secant_slope':encode_step(cal.outer_x_secant_slope),
               'exact_drift_functionals_R67_R72_harmonic_nm':{'mean':[encode_step(v) for v in cal.mean],
                                                            'relative':[encode_step(v) for v in cal.relative]},
               'common_plane_old_reference_secants':encode_rows(cal.plane_secants),
               'reference_readout_noise_per_one_scalar_nm':float(CALIBRATION_NM),
               'source_witnesses_R67_R69_R72_sha256':read.hashes}
    history = {}
    arrays = {'anchor_depths_nm':prior_depths}
    for layout,v in saved['methods'].items():
        sites=v['native_sites_yx']
        local,geometry=read.local(sites)
        history[layout]={'native_sites_yx':sites}
        for condition,n in (('nominal',1),('any_allowed_new_error',2)):
            old = verified['verified_methods'][layout][condition]['all_five']
            row,mean,relative = evaluate_case(read,cal,forms,v[condition],old,local,geometry,n,rat(EPS[1])*n)
            lower = v[condition]['full_model_minimum_bracket_by_verified_five_point_witness_nm'][0]
            score = row['relative_calibration']['p95_nm'][1]
            assert score>=lower-TOL
            if score+TOL<0:
                r69=checked_result(root/'round-69',R69_SHA)
                assert row['relative_calibration']['maximum_native_error_shift_nm']>=r69['R66_required_shift_lower_nm']-TOL
            row['full_model_minimum_bracket_nm']=[lower,nextafter(score+TOL,inf)]
            label=f'{layout}_{condition}'
            arrays[label+'_mean_depths_nm']=mean
            arrays[label+'_relative_depths_nm']=relative
            history[layout][condition]=row
            print(json.dumps({'layout':layout,'mode':condition,'critical_calibration_nm':row['critical_scalar_halfwidth_nm'],
                              'delta_minimum_nm':row['relative_minus_mean_family_minimum_nm'],'new_p95_nm':score}),flush=True)
            atomic_json(output/'checkpoint.json',{**base,**details,'stage':'compatible_surfaces_replayed','methods':history})
    dest=output/'relative-drift-witnesses.npz'
    np.savez_compressed(dest,**arrays)
    return {**details,'methods':history,'postrepair_witness_file':dest.name,'postrepair_witness_sha256':digest(dest),
            'original_p95_first_fold_outer_nm':saved['original_first_fold_outer_nm'],
            'number_of_new_simulated_drift_scalars_per_method':1,'new_real_measurements':0,
            'scientific_scope':'certified_R74_family_with_one_hypothetical_scalar_calibration'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    saved=checked_result(args.parent,R74_SHA)
    receipt=json.loads((args.parent/'archive_receipt.json').read_text())
    vf=args.parent/'verification.json'
    assert receipt['results_sha256']==R74_SHA and receipt['verification_sha256']==digest(vf)
    verified=json.loads(vf.read_text())
    assert verified['result_sha256']==R74_SHA and saved['new_real_measurements']==0
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base={'parent_result_sha256':R74_SHA,'parent_verification_sha256':digest(vf),'program_sha256':digest(Path(__file__)),
          'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
          'source_archive_sha256':saved['source_archive_sha256'],'original_readouts':saved['original_readouts'],
          'fixed_budget_seconds':INNER_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,INNER_SECONDS)
    try:
        fresh=run(args.parent,saved,verified,args.output,base)
        fresh['certification_status']='completed'
    except TimeoutError:
        fresh={'certification_status':'budget_exhausted','new_real_measurements':0}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
    atomic_json(args.output/'results.json',{**base,**fresh,'elapsed_seconds':time.monotonic()-start,
                'checkpoint_sha256':digest(args.output/'checkpoint.json')})
    print(json.dumps({'certification_status':fresh['certification_status']}),flush=True)


if __name__=='__main__':
    main()
