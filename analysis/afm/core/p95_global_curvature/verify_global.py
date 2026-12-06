"""Replay the sealed R63 outcome and distinguish timeouts from new bounds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_curvature import FixedReadings, NATIVE_NM, SplineDesign
from p95_robust_transfer import actual_readings
from p95_support_cuts import atomic_json
from quadratic_references import EPS
from reference_angle import NORMAL
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = 'c474027c00e88917d3d06b2aeaa3968de94484d2bb5238d962572ff1ce1f1d4a'
R61_SHA = '90f78ccfc00efa38d6dd3248244cc372fba75e56ef46023dcab1402d87417518'
CHECKPOINT_SHA = 'f1110aa7c70e2a720b3e2188987fd4e6dcfa329dff5a6a902df47849d7a1b7e8'


def verify(run, raw_zip):
    report = checked_result(run, RESULT_SHA)
    source = Path(__file__).with_name('p95_global_curvature.py')
    assert digest(source) == report['program_sha256']
    assert digest(source.with_name('theory.md')) == report['theory_sha256']
    assert digest(source.with_name('protocol.md')) == digest(run/'protocol.md') == report['protocol_sha256']
    source_archive_sha = digest(raw_zip)
    assert source_archive_sha == report['inherited_source_archive_sha256']
    parent_dir = run.parent/'round-62'
    parent = checked_result(parent_dir, R62_SHA)
    parent_archive = json.loads((parent_dir/'archive_receipt.json').read_text())
    negative = parent['folds'][1]
    assert report['parent_result_sha256'] == parent_archive['results_sha256'] == R62_SHA
    assert digest(parent_dir/negative['witness_file']) == report['parent_witness_sha256'] == negative['witness_sha256']
    r61 = checked_result(run.parent/'round-61', R61_SHA)
    prior_covers = [entry['covered_intersection_nm'] for entry in r61['fold_results']]
    assert report['fold_1_inherited_cover_nm'] == prior_covers[0]
    assert report['fold_2_inherited_cover_nm'] == prior_covers[1]
    assert digest(run/'checkpoint.json') == CHECKPOINT_SHA
    checkpoint = json.loads((run/'checkpoint.json').read_text())
    assert checkpoint['activity'] == 'global_outer_lower'
    assert checkpoint['apertures'] == report['outer']['apertures']

    old = run.parent/'round-39'
    checked_result(old, R39_SHA)
    original_sources = old/'nested_curvature_sources.csv'
    assert digest(original_sources) == R39_SOURCES_SHA
    with original_sources.open(newline='') as f:
        original = list(csv.DictReader(f))
    replayed = run.parent/'round-55'
    checked_result(replayed, R55_SHA)
    with (replayed/'archive_replay.csv').open(newline='') as f:
        reused = list(csv.DictReader(f))
    assert len(original) == len({x['scan'] for x in original}) == 18
    assert len(reused) == 4 and {x['original_acquisition']: x['sensor_forward'] for x in reused} == SOURCES
    assert {x['scan']: x['sensor_forward_id'] for x in original if float(x['size_um']) == 1} == SOURCES
    assert report['new_real_measurements'] == 0

    fixed = FixedReadings(parent)
    assert fixed.aperture.shape == (216, 65536) and report['additional_height_reads'] == 702
    np.testing.assert_array_equal(fixed.caps, report['global_curvature_cap_nm_inverse'])
    geometry = fixed.geometry
    steps = np.arange(3) * ((len(geometry.active)-1)//2)
    trace_y = geometry.ty[steps, 0]
    trace_x = geometry.tx[steps, 0]
    np.testing.assert_allclose(np.diff(trace_y, n=2), 0., rtol=0, atol=TOL)
    mixing = float(np.diff(trace_x * trace_y, n=2)[0])
    m = float(np.sum(fixed.caps + fixed.base_caps) * np.ptp(NATIVE_NM)**2 / 8.)
    gamma = (4*m + 8*EPS[1]) / abs(mixing)
    cap = m + gamma * np.max(abs(NORMAL))**2
    gauge = report['outer']['gauge']
    np.testing.assert_allclose(
        [mixing, m, gamma, cap],
        [gauge['skew_line_bilinear_response'], gauge['interpolation_cap_nm'],
         gauge['mixed_term_cap_nm'], gauge['height_change_cap_nm_after_plane_gauge']],
        rtol=1e-12, atol=TOL)
    with np.load(parent_dir/negative['witness_file'], allow_pickle=False) as arrays:
        witness_grid = fixed.base.reshape(256, 256) + arrays['delta_grid_nm']
    old_depth = endpoints(witness_grid)[0]
    np.testing.assert_allclose(p95(old_depth), report['local_R62_witness_nm_by_fold'], atol=TOL, rtol=0)
    old_rank = np.argsort(-old_depth[1].ravel(), kind='stable')
    assert report['inner']['fixed_groups'] == [old_rank[6:].tolist(), old_rank[5:].tolist()]
    native_curvature = [float(np.max(abs(np.diff(witness_grid, n=2, axis=axis))) / (1000./256)**2)
                        for axis in (1, 0)]
    assert np.any(np.array(native_curvature) > fixed.caps)
    inner = report['inner']
    path = run/inner['witness_file']
    assert digest(path) == inner['witness_sha256']
    spline = SplineDesign(fixed)
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['knots_nm'], spline.knots)
        coeff = arrays['coefficients_nm']
        image_baseline = arrays['raster_baseline']
        ref_baseline = arrays['reference_baseline']
        saved_p95 = arrays['p95_nm']
    assert inner['solver_status'] == 1 and inner['analytic_fallback'] and not inner['verified_nonpositive_second_fold']
    assert not np.any(coeff) and not np.any(image_baseline) and not np.any(ref_baseline)
    analytical, _, truth = actual_readings(fixed.geometry)
    errors = fixed.error - np.r_[spline.native@coeff + fixed.raster_drift@image_baseline,
                                 spline.reference@coeff + fixed.reference_drift@ref_baseline]
    block_edges = np.cumsum([analytical[0].size, analytical[1].size])
    maxima = np.array([float(np.max(abs(block))) for block in np.split(errors, block_edges)])
    np.testing.assert_allclose(maxima, EPS, rtol=0, atol=TOL)
    curve = np.abs(spline.curvature@coeff) + spline.base_envelope
    curve_peaks = [float(values.max()) for values in np.split(curve, [spline.divider])]
    assert np.all(curve <= spline.cap)
    np.testing.assert_allclose(curve_peaks, inner['max_curvature_bound_nm_inverse'], rtol=0, atol=TOL)
    targets = endpoints((fixed.base+spline.native@coeff).reshape(256, 256))[0]
    direct = np.sort(targets.reshape(2, 108))[:, -7:-5] @ [.35, .65]
    for value in (p95(targets), p95(truth), saved_p95, inner['p95_nm'], report['analytic_truth_p95_nm']):
        np.testing.assert_allclose(direct, value, rtol=0, atol=TOL)

    outer = report['outer']
    rows = np.argsort(-fixed.box_lower[108:], kind='stable')[:7]
    np.testing.assert_array_equal(rows, [x['aperture_index'] for x in outer['apertures']])
    assert all(x['solver_status'] == 1 and x['proof'] is None for x in outer['apertures'])
    box_lower = fixed.box_lower[108+rows]
    for key in ('old_lower_nm', 'lower_nm'):
        np.testing.assert_allclose(box_lower, [x[key] for x in outer['apertures']], atol=TOL, rtol=0)
    min_two = np.sort(box_lower)[:2]
    seven_bound = float(min_two @ [.35, .65])
    np.testing.assert_allclose(seven_bound, outer['seven_aperture_bound_nm'], atol=TOL, rtol=0)
    assert seven_bound < prior_covers[1][0] and outer['covered_intersection_nm'] == prior_covers[1]
    assert report['decision'] == 'unresolved'
    return {'result_sha256': RESULT_SHA, 'program_sha256': digest(source),
            'protocol_sha256': report['protocol_sha256'], 'theory_sha256': report['theory_sha256'],
            'verifier_sha256': digest(Path(__file__)), 'checkpoint_sha256': CHECKPOINT_SHA,
            'analytic_fallback_npz_sha256': digest(path), 'original_archive_sha256': source_archive_sha,
            'parent_result_sha256': R62_SHA, 'original_acquisitions_previously_registered': len(original),
            'original_acquisitions_previously_replayed_R55': len(reused),
            'raw_rasters_scored_here': 0, 'new_real_measurements': 0, 'inherited_covers_nm': prior_covers,
            'replayed_analytic_p95_nm': direct.tolist(), 'replayed_max_readout_error_nm': maxima.tolist(),
            'replayed_analytic_curvature_bounds_nm_inverse': curve_peaks,
            'replayed_seven_aperture_fallback_nm': seven_bound, 'outer_duals_returned': 0,
            'skew_line_gauge': gauge, 'R62_witness_necessary_native_curvature_nm_inverse': native_curvature,
            'outer_timeouts': len(rows), 'inner_timeouts': 1}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('raw_zip', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    atomic_json(args.output, verify(args.run, args.raw_zip))
