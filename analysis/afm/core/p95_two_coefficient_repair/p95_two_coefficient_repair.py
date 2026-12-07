"""Repair saturated AFM readouts using exact one- and two-coefficient directions."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time
from typing import NamedTuple

import numpy as np

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import (axis_basis, binary, coefficients, curve_envelopes,
                                      curvature_certificate, encode, integer_rasters, physical_scores,
                                      read_surface, reference_certificate, step_limit, time_limit)
from p95_global_curvature import FixedReadings, INNER_SECONDS
from p95_spline_readout_box import PhysicalModel
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import SCALE_NM
from reference_lines import TOL
from verify_exact_segment import RESULT_SHA as R71_SHA
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_witness import RESULT_SHA as R62_SHA


class Direction(NamedTuple):
    lead: int
    counter: int | None
    ratio: Fraction
    response: Fraction


def interval(first, second, signs, desired):
    opposed = [i for i in first if signs[i] != desired]
    if any(i not in second for i in opposed):
        return None
    lo = max((Fraction(first[i], second[i]) for i in opposed), default=Fraction(0))
    hi = min((Fraction(first.get(i,0), w) for i,w in second.items() if signs[i] == desired), default=None)
    return None if hi is not None and lo > hi else (lo, hi)


class Sampling:
    def __init__(self, knots, input_error):
        self.axis, denominator = axis_basis(knots)
        self.basis_denominator = denominator**2
        self.width = len(knots)-4
        self.transpose = [[] for _ in range(self.width)]
        for pixel, row in enumerate(self.axis):
            for column, w in row.items():
                self.transpose[column].append((pixel,w))
        self.cap = binary(EPS[0])
        self.error = list(map(binary,input_error))
        self.low = [e-self.cap for e in self.error]
        self.high = [e+self.cap for e in self.error]
        self.saturation = {i:1 if e > 0 else -1 for i,e in enumerate(self.error) if abs(e)==self.cap}
        self.rows = {i:self.numerators(i) for i in self.saturation}
        self.columns = [dict() for _ in range(self.width**2)]
        for i,row in self.rows.items():
            for a,w in row.items():
                self.columns[a][i]=w

    def numerators(self, pixel):
        y,x = divmod(pixel,N)
        return {a*self.width+b:w*v for a,w in self.axis[y].items() for b,v in self.axis[x].items()}

    def full_column(self, atom):
        y,x = divmod(atom,self.width)
        for row,wy in self.transpose[y]:
            for col,wx in self.transpose[x]:
                yield N*row+col, Fraction(wx*wy,self.basis_denominator)

    def templates(self, i, allow_pairs):
        sign = self.saturation[i]
        for a, response in sorted(self.rows[i].items()):
            cover = self.columns[a]
            opposite = [p for p in cover if self.saturation[p] != sign]
            if not opposite:
                yield Direction(a,None,Fraction(0),Fraction(response,self.basis_denominator))
            elif allow_pairs:
                counters = set(self.rows[opposite[0]])
                for p in opposite[1:]:
                    counters.intersection_update(self.rows[p])
                for b in sorted(counters-{a}):
                    admissible = interval(cover,self.columns[b],self.saturation,sign)
                    if admissible is None:
                        continue
                    ratio = admissible[0]
                    gain = (response - ratio*self.rows[i].get(b,0)) / self.basis_denominator
                    if gain > 0:
                        yield Direction(a,b,ratio,gain)

    def adjust(self, i, template, readings, corrections):
        a,b,ratio,response = template
        sign = self.saturation[i]
        size = -readings[i]/response
        changes = {a:size}
        if b is not None:
            changes[b] = -ratio*size
        signed_rows = set().union(*(self.columns[k] for k in changes))
        for pix in signed_rows:
            weighted = sum(self.columns[k].get(pix,0)*v for k,v in changes.items())
            assert self.saturation[pix]*weighted >= 0
        needed = readings[i]
        for atom,change in changes.items():
            corrections[atom] += change
            for pix,w in self.full_column(atom):
                readings[pix] += w*change
        assert readings[i] == 0
        return {'original_index':i,'saturation_sign':sign,'coefficient_indices':list(changes),
                'ratio':encode(ratio),'gain':encode(response),'old_readout_nm':encode(needed),
                'applied_coefficient_changes_nm':[encode(v) for v in changes.values()],
                'all_touched_saturated_rows_weakly_improved':len(signed_rows)}


def exact_native(readings, sampling, t):
    peak_shift, peak_error, minimum_slack = Fraction(0),Fraction(0),sampling.cap
    for value, error in zip(readings,sampling.error,strict=True):
        displacement = t*value
        peak_shift = max(peak_shift,abs(displacement))
        peak_error = max(peak_error,abs(error-displacement))
        minimum_slack = min(minimum_slack,sampling.cap-abs(error-displacement))
    assert minimum_slack >= 0
    return {'original_native_readouts_replayed':len(readings),'native_maximum_shift_nm':float(peak_shift),
            'native_maximum_error_nm':float(peak_error),'native_minimum_slack_nm':encode(minimum_slack)}


def repair(method, sampling, original_readings):
    response = original_readings.copy()
    changes = defaultdict(Fraction)
    reports, missing = [], []
    needs = [i for i,sign in sampling.saturation.items() if sign*response[i] < 0]
    for i in needs:
        if sampling.saturation[i]*response[i] >= 0:
            continue
        options = list(sampling.templates(i, method == 'two_coefficients'))
        best = max(options,key=lambda d:d.response/max(Fraction(1),d.ratio),default=None)
        if best is None:
            missing.append(i)
            continue
        reports.append({**sampling.adjust(i,best,response,changes),'eligible_templates':len(options)})
    unresolved = [i for i,sign in sampling.saturation.items() if sign*response[i] < 0]
    assert set(unresolved) <= set(missing)
    assert all(s*(response[i]-original_readings[i]) >= 0 for i,s in sampling.saturation.items())
    return response,dict(changes),{'original_saturated_violations':needs,'unresolved_saturated_violations':unresolved,
                                  'repair_history':reports,'applied_steps':len(reports),
                                  'nonzero_corrected_coefficients':sum(bool(v) for v in changes.values())}


def controls():
    first, second, signs = {0:2,1:1},{0:2,1:2},{0:1,1:-1}
    equal = {0:1,1:1}
    low,high = interval(first,second,signs,1)
    positive = first[0]-low*second[0]
    assert low == Fraction(1,2) and high == 1 and positive == 1
    assert interval(first,{},signs,1) is None
    low2,high2 = interval(equal,equal,signs,1)
    assert low2 == high2 == 1 and equal[0]-low2*equal[0] == 0
    assert first[1]-low*second[1] == 0
    return {'pair_only_compensation_ratio':encode(low),'paired_positive_response':encode(positive),
            'single_lead_incompatible':True,'coincident_opposite_signs_positive_gain':False}


def evaluate_method(method, sampling, readings, model, knots, original_coeff, original_p95, envelope, references,
                    output):
    before = time.monotonic()
    repaired, changes, history = repair(method,sampling,readings)
    t,box = step_limit([Fraction(0)]*len(repaired),repaired,sampling.low,sampling.high)
    assert (t == 0) == bool(history['unresolved_saturated_violations'])
    report = {**history,'maximum_raster_fraction':encode(t),'maximum_raster_fraction_decimal':float(t),
              'remaining_unscaled_raster_violations':len(box['candidate_violating_pixels']),
              'limiting_original_indices':box['limiting_pixels'],
              'unscaled_coefficient_perturbation_max_nm':float(max(map(abs,changes.values()),default=0))}
    if t == 0:
        return {**report,'state':'saturated_geometry_blocks_all_positive_steps',
                'qualified':False,'elapsed_seconds':time.monotonic()-before}
    corrected = original_coeff.copy()
    for col,value in changes.items():
        corrected.flat[col] += value
    new_coeff = t*corrected
    new_baseline = [t*r for r in references]
    native = exact_native(repaired,sampling,t)
    ref_check = reference_certificate(knots,new_coeff,new_baseline,model.readings)
    curvature = curvature_certificate(knots,new_coeff,envelope,model.readings)
    depth,result = physical_scores(model,new_coeff)
    movement = 2*(t*max(map(abs,changes.values()),default=0)+(1-t)*max(map(abs,original_coeff.ravel())))
    assert max(abs(result-original_p95)) <= float(movement) + TOL
    verified = ref_check['all_references_pass'] and curvature['full_continuous_curvature_pass']
    changed = [(i,v) for i,v in sorted(changes.items()) if v]
    witness = output/f'{method}-certificate.npz'
    np.savez_compressed(witness,knots_nm=model.spline.knots,change_index=np.array([i for i,_ in changed],dtype=np.int64),
                        changes_nm=np.array([encode(v) for _,v in changed],dtype=str).reshape(-1,2),
                        exact_radial_multiplier=np.array(encode(t)),depths_nm=depth,p95_nm=result)
    return {**report,'exact_postrepair_native':native,'reference':ref_check,'curvature':curvature,
            'state':'physically_verified' if verified else 'other_physical_constraint_failed',
            'qualified':verified,'new_aperture_P95_nm':result.tolist(),'P95_movement_upper_nm':float(movement),
            'certificate_npz':witness.name,'certificate_npz_sha256':digest(witness),
            'elapsed_seconds':time.monotonic()-before}


def run(parent, old, output, report):
    root = parent.parent
    r67 = checked_result(root/'round-67', R67_SHA)
    r69 = checked_result(root/'round-69', R69_SHA)
    p67,p69 = (root/'round-67'/r67['coefficient_witness_file'],root/'round-69'/r69['best_witness_file'])
    assert digest(p67) == old['R67_source_npz_sha256'] and digest(p69) == old['R69_source_npz_sha256']
    model = PhysicalModel(FixedReadings(checked_result(root/'round-62',R62_SHA)))
    assert model.readings.caps.tolist() == old['original_global_curvature_nm_inverse']
    knots = [binary(k)/binary(SCALE_NM) for k in model.spline.knots]
    base_u,_,_ = read_surface(p67,model)
    u,q,r = read_surface(p69,model)
    raster = model.readings.error[:N*N]
    (_,original),lo,hi,denominator = integer_rasters(knots,base_u,u,raster)
    exact = [Fraction(v,denominator) for v in original]
    bad = [i for i,(v,a,b) in enumerate(zip(original,lo,hi,strict=True)) if not a <= v <= b]
    assert bad == old['analytic_to_R69']['candidate_violating_pixels']
    sampling = Sampling(knots,raster)
    counts = [list(sampling.saturation.values()).count(sign) for sign in (-1,1)]
    assert counts == [1525,7492]
    blocked_zero = [i for i,sign in sampling.saturation.items() if sign*exact[i] < 0]
    assert blocked_zero == old['analytic_to_R69']['same_side_blocked_pixels']
    original_c = coefficients(knots,u,q)
    _,original_p95 = physical_scores(model,original_c)
    np.testing.assert_allclose(original_p95,old['R69_tolerance_only_p95_nm'],atol=TOL,rtol=0)
    envelope = curve_envelopes(knots)
    methods = {}
    for label in ('single_coefficient','two_coefficients'):
        methods[label] = evaluate_method(label,sampling,exact,model,knots,original_c,original_p95,envelope,
                                         list(map(binary,r)),output)
        atomic_json(output/'checkpoint.json',{**report,'stage':'checking_methods','methods':methods})
        print(json.dumps({'method':label,'state':methods[label]['state'],
                          'remaining_saturated':len(methods[label]['unresolved_saturated_violations']),
                          'P95_nm':methods[label].get('new_aperture_P95_nm')}),flush=True)

    interval_before = old['full_model_second_fold_minimum_bracket_nm']
    primary = methods['two_coefficients']
    value = primary.get('new_aperture_P95_nm',[float('inf'),float('inf')])[1]
    adopted = primary['qualified'] and value + TOL < interval_before[1]
    negative = adopted and value + TOL < 0
    if negative:
        assert primary['exact_postrepair_native']['native_maximum_shift_nm'] + TOL >= old['R66_conditional_required_native_shift_nm']
    return {'negative_positive_saturation_counts':counts,'methods':methods,'original_R69_p95_nm':original_p95.tolist(),
            'P95_reporting_outward_nm':TOL,'same_observation_improved_upper_adopted':adopted,
            'negative_witness_certified':negative,'R67_source_npz_sha256':digest(p67),'R69_source_npz_sha256':digest(p69),
            'full_model_second_fold_minimum_bracket_nm':[interval_before[0],
                        nextafter(value+TOL,inf) if adopted else interval_before[1]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    old = checked_result(args.parent,R71_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256'] == R71_SHA
    assert old['original_readouts']['new_real_measurements'] == 0
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    report = {'program_sha256':digest(Path(__file__)),'parent_result_sha256':R71_SHA,
              'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
              'source_archive_sha256':old['inherited_source_archive_sha256'],'original_readouts':old['original_readouts'],
              'original_error_box_nm':old['original_error_box_nm'],'R71_baseline_second_fold_bracket_nm':
                  old['full_model_second_fold_minimum_bracket_nm'],'fixed_budget_seconds':INNER_SECONDS,
              'small_controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**report,'stage':'exact_controls_passed'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,INNER_SECONDS)
    try:
        data = run(args.parent,old,args.output,report)
        report.update(data,certification_status='completed')
        atomic_json(args.output/'checkpoint.json',{**report,'stage':'physical_replay_completed'})
    except TimeoutError:
        report.update(certification_status='budget_exhausted',same_observation_improved_upper_adopted=False)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**report,'elapsed_seconds':time.monotonic()-started,
                'checkpoint_sha256':digest(args.output/'checkpoint.json')})
    print(json.dumps({k:report.get(k) for k in ('certification_status','same_observation_improved_upper_adopted',
                                                'full_model_second_fold_minimum_bracket_nm')}),flush=True)


if __name__ == '__main__':
    main()
