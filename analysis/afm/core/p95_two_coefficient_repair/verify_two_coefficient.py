"""Replay R72 from the archived R69 surface and the original observations."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_curvature import FixedReadings, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_exact_segment import (RESULT_SHA as R71_SHA, basis_at, check_curvature, check_reference,
                                  decode, encode_step, raster, rat, surface_coefficients, to_matrix)
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = 'c928e442607fdb00f5259701bac53c9dee6f3f074bab7a558483b1b943919aab'


class DirectWeights:
    def __init__(self, knots, stress):
        self.native = [basis_at(knots, x) for x in NORMAL]
        self.width = len(knots)-4
        self.reverse = [[] for _ in range(self.width)]
        for i,row in enumerate(self.native):
            for c,w in row:
                self.reverse[c].append((i,w))
        self.eps = rat(EPS[0])
        self.errors = list(map(rat,stress))
        self.sign = {i:(1 if e > 0 else -1) for i,e in enumerate(self.errors) if abs(e) == self.eps}
        self.rows = {}
        self.columns = defaultdict(dict)
        for i in self.sign:
            row,col = divmod(i,N)
            self.rows[i] = {a*self.width+b:w*v for a,w in self.native[row] for b,v in self.native[col]}
            for c,v in self.rows[i].items():
                self.columns[c][i] = v

    def all_reads(self, i):
        a,b = divmod(i,self.width)
        return ((r*N+c,wx*wy) for r,wy in self.reverse[a] for c,wx in self.reverse[b])

    def possible_dirs(self, pix, pairs):
        needed_sign = self.sign[pix]
        dirs = []
        for a,w in self.rows[pix].items():
            opposing = [i for i in self.columns[a] if self.sign[i] != needed_sign]
            if not opposing:
                dirs.append((a,None,Fraction(0),None,w))
            elif pairs:
                for b in self.rows[opposing[0]]:
                    if b == a or any(b not in self.rows[j] for j in opposing):
                        continue
                    lower = max(self.rows[j][a]/self.rows[j][b] for j in opposing)
                    upper = min((self.rows[i].get(a,0)/v for i,v in self.columns[b].items()
                                 if self.sign[i] == needed_sign),default=None)
                    response = w-lower*self.rows[pix].get(b,0)
                    if response > 0 and (upper is None or lower <= upper):
                        dirs.append((a,b,lower,upper,response))
        return sorted(dirs,key=lambda d:(d[0],d[1] if d[1] is not None else -1))


def replay_path(label, data, field, w):
    responses = field.copy()
    all_changes = defaultdict(Fraction)
    initially_bad = [i for i,s in w.sign.items() if s*field[i] < 0]
    assert initially_bad == data['original_saturated_violations']
    j = 0
    pairs = []
    for pix in initially_bad:
        if w.sign[pix]*responses[pix] >= 0:
            continue
        choices = w.possible_dirs(pix,pairs=label=='two_coefficients')
        if not choices:
            continue
        a,b,lower,upper,gain = max(choices,key=lambda item:item[4]/max(1,item[2]))
        rec = data['repair_history'][j]
        j += 1
        assert rec['original_index'] == pix and rec['saturation_sign'] == w.sign[pix]
        assert rec['eligible_templates'] == len(choices) and decode(rec['ratio']) == lower
        assert decode(rec['gain']) == gain and decode(rec['old_readout_nm']) == responses[pix]
        shift = -responses[pix]/gain
        change = {a:shift}
        if b is not None:
            change[b] = -shift*lower
            pairs.append({'readout_index':pix,'selected':[a,b],
                          'ratio_lower':encode_step(lower),'ratio_upper':encode_step(upper) if upper is not None else None})
        assert list(change) == rec['coefficient_indices']
        assert list(change.values()) == [decode(x) for x in rec['applied_coefficient_changes_nm']]
        touched = {i for c in change for i in w.columns[c]}
        assert len(touched) == rec['all_touched_saturated_rows_weakly_improved']
        assert all(w.sign[i]*sum(w.rows[i].get(c,0)*x for c,x in change.items()) >= 0 for i in touched)
        for c,shift in change.items():
            all_changes[c] += shift
            for i,weight in w.all_reads(c):
                responses[i] += weight*shift
        assert responses[pix] == 0
    assert j == len(data['repair_history']) == data['applied_steps']
    assert all(s*(responses[i]-field[i]) >= 0 for i,s in w.sign.items())
    blocked = [i for i,s in w.sign.items() if s*responses[i] < 0]
    assert blocked == data['unresolved_saturated_violations']
    changed = {i:v for i,v in all_changes.items() if v}
    assert len(changed) == data['nonzero_corrected_coefficients']
    assert float(max(map(abs,changed.values()),default=0)) == data['unscaled_coefficient_perturbation_max_nm']
    bounds = []
    for i,(value,error) in enumerate(zip(responses,w.errors,strict=True)):
        high,low = error+w.eps,error-w.eps
        if value > high:
            bounds.append((high/value,i))
        if value < low:
            bounds.append((low/value,i))
    alpha = min([Fraction(1)] + [t for t,_ in bounds])
    assert alpha == decode(data['maximum_raster_fraction']) and float(alpha) == data['maximum_raster_fraction_decimal']
    assert [i for t,i in bounds if t == alpha] == data['limiting_original_indices']
    assert len(bounds) == data['remaining_unscaled_raster_violations']
    assert (alpha == 0) == bool(blocked)
    return responses,changed,alpha,pairs


def verify(run, archive):
    result = checked_result(run,RESULT_SHA)
    main = Path(__file__).with_name('p95_two_coefficient_repair.py')
    assert digest(main) == result['program_sha256']
    assert digest(main.with_name('protocol.md')) == digest(run/'protocol.md') == result['protocol_sha256']
    assert digest(main.with_name('theory.md')) == result['theory_sha256']
    raw_sha = digest(archive)
    assert raw_sha == result['source_archive_sha256']
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint) == result['checkpoint_sha256']
    ck = json.loads(checkpoint.read_text())
    assert ck.pop('stage') == 'physical_replay_completed'
    assert ck == {k:v for k,v in result.items() if k not in ('elapsed_seconds','checkpoint_sha256')}
    root = run.parent
    r71 = checked_result(root/'round-71',R71_SHA)
    r69 = checked_result(root/'round-69',R69_SHA)
    r67 = checked_result(root/'round-67',R67_SHA)
    assert result['parent_result_sha256'] == R71_SHA
    for n,d in ((71,R71_SHA),(69,R69_SHA),(67,R67_SHA)):
        assert json.loads((root/f'round-{n}'/'archive_receipt.json').read_text())['results_sha256'] == d
    assert digest(root/'round-67'/r67['coefficient_witness_file']) == result['R67_source_npz_sha256']
    path = root/'round-69'/r69['best_witness_file']
    assert digest(path) == result['R69_source_npz_sha256'] == r69['best_witness_sha256']
    assert result['original_error_box_nm'] == EPS.tolist()
    assert result['original_readouts'] == r71['original_readouts'] == {
        'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    registered = root/'round-39'/'nested_curvature_sources.csv'
    checked_result(root/'round-39',R39_SHA)
    checked_result(root/'round-55',R55_SHA)
    assert digest(registered) == R39_SOURCES_SHA
    with registered.open(newline='') as f:
        real = list(csv.DictReader(f))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as f:
        same = list(csv.DictReader(f))
    assert len(real) == len({r['scan'] for r in real}) == 18
    assert {r['scan']:r['sensor_forward_id'] for r in real if float(r['size_um']) == 1} == SOURCES
    assert len(same) == 4 and {r['original_acquisition']:r['sensor_forward'] for r in same} == SOURCES

    known = FixedReadings(checked_result(root/'round-62',R62_SHA))
    spline = SplineDesign(known)
    knots = [rat(k)/rat(SCALE_NM) for k in spline.knots]
    weights = DirectWeights(knots,known.error[:N*N])
    signed = [list(weights.sign.values()).count(s) for s in (-1,1)]
    assert signed == result['negative_positive_saturation_counts'] == [1525,7492]
    with np.load(path,allow_pickle=False) as r:
        np.testing.assert_array_equal(r['knots_nm'],spline.knots)
        total = spline.count
        u = to_matrix(r['readout_coefficients_nm'],(total,total))
        q = to_matrix(r['row_polynomial_coefficients_nm'],(total,3))
        refs = to_matrix(r['reference_baseline'],(10,))
    full_original = raster(u,weights.native)
    assert [i for i,s in weights.sign.items() if s*full_original[i] < 0] == r71['analytic_to_R69']['same_side_blocked_pixels']
    methods = result['methods']
    one = methods['single_coefficient']
    two = methods['two_coefficients']
    _,_,t1,_ = replay_path('single_coefficient',one,full_original,weights)
    reconstructed,delta,t2,paired = replay_path('two_coefficients',two,full_original,weights)
    assert t1 == 0 and t2 > 0 and not one['qualified']
    assert one['unresolved_saturated_violations'] == [26752] and not two['unresolved_saturated_violations']
    assert any(x['readout_index']==26752 for x in paired)
    cert = run/two['certificate_npz']
    assert digest(cert) == two['certificate_npz_sha256']
    with np.load(cert,allow_pickle=False) as qz:
        np.testing.assert_array_equal(qz['knots_nm'],spline.knots)
        index = qz['change_index'].tolist()
        assert index == sorted(delta)
        saved = {k:decode(x) for k,x in zip(index,qz['changes_nm'].tolist(),strict=True)}
        assert saved == delta and decode(qz['exact_radial_multiplier'].tolist()) == t2
        depths, scores_saved = qz['depths_nm'],qz['p95_nm']
    corrected = u.copy()
    for i,v in saved.items():
        corrected.flat[i] += v
    sampled = raster(corrected,weights.native)
    assert sampled == reconstructed
    native = [t2*v for v in sampled]
    errors = [abs(e-v) for e,v in zip(weights.errors,native,strict=True)]
    assert all(e <= weights.eps for e in errors)
    native_check = two['exact_postrepair_native']
    assert native_check['original_native_readouts_replayed'] == len(native)
    assert max(errors) == rat(native_check['native_maximum_error_nm'])
    assert weights.eps-max(errors) == decode(native_check['native_minimum_slack_nm']) == 0
    assert float(max(map(abs,native))) == native_check['native_maximum_shift_nm']
    exact_u,exact_q,exact_r = t2*corrected,t2*q,t2*refs
    reference = check_reference(knots,exact_u,exact_q,exact_r,known)
    np.testing.assert_allclose(reference,two['reference']['maximum_reference_error_nm'],atol=1e-14,rtol=0)
    assert np.all(np.asarray(reference) < EPS[1:])
    curv = check_curvature(knots,surface_coefficients(knots,exact_u,exact_q),known.caps)
    np.testing.assert_array_equal(curv,two['curvature']['continuous_curvature_upper_nm_inverse'])

    base_image_coeff = surface_coefficients(knots,u,q)
    bound = 2*(t2*max(map(abs,delta.values()))+(1-t2)*max(map(abs,base_image_coeff.ravel())))
    assert float(bound) == two['P95_movement_upper_nm']
    evaluated_q = np.array([[float(sum(w*exact_q[i,j] for i,w in row)) for j in range(3)] for row in weights.native])
    final_height = known.base+np.array(native,dtype=float)+(evaluated_q@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()
    calculated,_ = endpoints(final_height.reshape(N,N))
    final_p95 = np.sort(calculated.reshape(2,108),axis=1)[:,-7:-5] @ [.35,.65]
    np.testing.assert_allclose(final_p95,p95(calculated),atol=TOL,rtol=0)
    np.testing.assert_allclose(calculated,depths,atol=TOL,rtol=0)
    np.testing.assert_allclose(final_p95,scores_saved,atol=TOL,rtol=0)
    np.testing.assert_allclose(final_p95,two['new_aperture_P95_nm'],atol=TOL,rtol=0)
    assert two['qualified'] and result['same_observation_improved_upper_adopted']
    assert not result['negative_witness_certified'] and final_p95[1] > 0
    bracket = r71['full_model_second_fold_minimum_bracket_nm']
    assert result['R71_baseline_second_fold_bracket_nm'] == bracket
    exact_bracket = [bracket[0],nextafter(two['new_aperture_P95_nm'][1]+TOL,inf)]
    assert exact_bracket == result['full_model_second_fold_minimum_bracket_nm'] and exact_bracket[1] < bracket[1]
    toy = result['small_controls']
    ratio = decode(toy['pair_only_compensation_ratio'])
    assert 1-2*ratio==0 and 2-2*ratio==decode(toy['paired_positive_response'])==1
    assert toy['single_lead_incompatible'] and not toy['coincident_opposite_signs_positive_gain']
    return {'result_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':digest(main),
            'protocol_sha256':result['protocol_sha256'],'theory_sha256':result['theory_sha256'],
            'source_archive_sha256':raw_sha,'checkpoint_sha256':digest(checkpoint),'certificate_npz_sha256':digest(cert),
            'checked_original_native':len(native),'independent_reference_replays':len(known.error)-N*N,
            'saturated_sign_rows':[1525,7492],'single_blocked_index':26752,'paired_ratio_intervals':paired,
            'single_raster_step':encode_step(t1),'paired_raster_step':encode_step(t2),
            'exact_full_native_raster_matches_path_replay':True,'readout_maxima_nm':[float(max(errors)),*reference],
            'directional_curvature_upper_nm_inverse':curv,'replayed_p95_nm':final_p95.tolist(),
            'reported_minimum_bracket_nm':exact_bracket,'prior_registered_R39_acquisitions':len(real),
            'prior_exposed_R55_replays':len(same),'new_real_measurements':0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
