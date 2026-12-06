"""Replay the sealed R62 surfaces and readouts without solving an optimization problem."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from offgrid_curvature import Transfers, analytical_height
from p95_robust_transfer import actual_readings
from p95_support_cuts import atomic_json
from quadratic_references import EPS, FAST, TRANSVERSE, Design
from reference_angle import Geometry, K, NORMAL, SCALE_NM, X, Y
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, aperture_weights, endpoints, exact_row_support, p95


RESULT_SHA = '34268ff4cb0038a275b1c5dd5d19739e5111107f0a81389fd3e8821cf221a741'
R39_SHA = 'bc91b2ca981acec55a712bebcdd9b128d30da19169cda6a938b64b9aa94e0f5f'
R55_SHA = '34548ba73d366ee471e0defa3e7b93fc566ce219149878374f0e276f8eccd8a0'
PITCH = SCALE_NM * (NORMAL[1] - NORMAL[0])


def analytic_caps():
    # The pure second derivative of each Gaussian is bounded by its peak
    # derivative at the centre times the exponential in the other axis.
    x_peaks = np.array([16 / .20**2, 4 / .11**2])
    y_peaks = np.array([16 / .12**2, 4 / .14**2])
    return np.array([
        max(x_peaks[0] + x_peaks[1] * np.exp(-(.48 / .14)**2),
            x_peaks[1] + x_peaks[0] * np.exp(-(.47 / .12)**2)) + 2.2 * 4**2,
        max(y_peaks[0] + y_peaks[1] * np.exp(-(.16 / .11)**2),
            y_peaks[1] + y_peaks[0] * np.exp(-(.19 / .20)**2)) + 2.2 * 2**2,
    ]) / SCALE_NM**2


def replay_lines(query, segments, grid_indices, grid, degree):
    values = np.empty(query.shape)
    maximum = 0.
    for index in np.ndindex(query.shape):
        pixels = grid_indices(index)
        samples = grid[pixels]
        coordinates = segments[index].nodes
        shift = coordinates[0]
        local = (coordinates - shift) / PITCH
        fit = Polynomial.fit(local, samples, degree).convert()
        values[index] = fit((query[index] * SCALE_NM - shift) / PITCH)
        np.testing.assert_allclose(fit(local), samples, atol=TOL, rtol=0)
        if segments[index].exact_nm2:
            bound = np.max(abs(fit.deriv(2)(local[[0, -1]]))) / PITCH**2
            maximum = max(maximum, float(bound))
    return values, maximum


def verify(run, raw):
    result = checked_result(run, RESULT_SHA)
    program = Path(__file__).with_name('p95_surface_witness.py')
    assert result['program_sha256'] == digest(program)
    assert result['protocol_sha256'] == digest(run / 'protocol.md') == digest(program.with_name('protocol.md'))
    assert result['inherited_source_archive_sha256'] == digest(raw)
    parent = checked_result(run.parent / 'round-61', result['parent_result_sha256'])
    directions = run.parent / 'round-60'
    checked_result(directions, result['direction_result_sha256'])
    assert digest(directions / 'certificates.json') == parent['parent_certificates_sha256']
    checkpoint = json.loads((run / 'checkpoint.json').read_text())
    assert checkpoint == result['folds']
    r39 = run.parent / 'round-39'
    checked_result(r39, R39_SHA)
    source_table = r39 / 'nested_curvature_sources.csv'
    assert digest(source_table) == R39_SOURCES_SHA
    checked_result(run.parent / 'round-55', R55_SHA)
    with source_table.open(newline='') as f:
        original = list(csv.DictReader(f))
    replay_table = run.parent / 'round-55' / 'archive_replay.csv'
    with replay_table.open(newline='') as f:
        reused = list(csv.DictReader(f))
    assert len(original) == len({record['scan'] for record in original}) == 18
    assert {r['scan']: r['sensor_forward_id'] for r in original if float(r['size_um']) == 1} == SOURCES
    assert {r['original_acquisition']: r['sensor_forward'] for r in reused} == SOURCES
    assert len(reused) == 4 and result['new_real_measurements'] == 0

    rows = np.concatenate([np.arange(sl.start, sl.stop) for sl in TEST])
    assert len(rows) * (COLS.stop - COLS.start) == result['fixed_apertures'] == 216
    active = np.flatnonzero(exact_row_support(rows).any(axis=0))
    g = Geometry(active, -K)
    transfers = Transfers(g)
    assert transfers.distinct_physical_segments == result['disjoint_transfer_segments'] == 700
    assert g.ty.size + g.zy.size == result['additional_height_reads'] == 702
    original_layout = Design(TRANSVERSE, (active[0], active[-1]), FAST, active)
    _, _, first_aperture = next(aperture_weights(rows[:1], np.array([COLS.start])))
    initial = [cap * np.sign(weight) for cap, weight in zip(EPS, original_layout.weights(first_aperture), strict=True)]
    clean, _, true = actual_readings(g)
    observations = [x + error for x, error in zip(clean, initial, strict=True)]
    base = analytical_height(X, Y)
    caps = analytic_caps()
    limits = np.asarray(result['curvature_limit_nm_inverse'])
    np.testing.assert_allclose(caps, result['analytic_base_bound_nm_inverse'], atol=TOL, rtol=0)
    assert np.all(caps < limits)
    proof = []
    for j, entry in enumerate(result['folds']):
        assert entry['r61_cover_nm'] == parent['fold_results'][j]['covered_intersection_nm']
        weight_file = run / entry['witness_file']
        assert digest(weight_file) == entry['witness_sha256']
        with np.load(weight_file, allow_pickle=False) as arrays:
            delta = arrays['delta_grid_nm']
            image_drift = arrays['native_baseline'].reshape(len(NORMAL), 3)
            ref_drift = arrays['reference_baseline'].reshape(5, 2)
            quantiles = arrays['p95_nm']
        read_t, cap_x = replay_lines(
            g.tx, transfers.horizontal, lambda ij: (g.active[ij[0]], g.transverse.ix[ij]), delta, 2)
        read_z, cap_y = replay_lines(
            g.zy, transfers.vertical,
            lambda ij: (g.anchors.iy[ij], g.anchors.ix[ij][np.argmax(g.anchors.wx[ij])]), delta, 3)
        delta_reading = (
            delta + image_drift @ np.polynomial.polynomial.polyvander(NORMAL, 2).T,
            read_t + ref_drift[:3, 0] + g.ty * ref_drift[:3, 1],
            read_z + ref_drift[3:, 0, None] + g.zx * ref_drift[3:, 1, None],
        )
        max_error = np.array([np.max(abs(observed - (before + diff))) for observed, before, diff in
                              zip(observations, clean, delta_reading, strict=True)])
        directional = caps + [cap_x, cap_y]
        assert np.all(max_error < EPS)
        assert np.all(directional < limits)
        np.testing.assert_allclose(max_error, entry['max_readout_error_nm'], atol=TOL, rtol=0)
        np.testing.assert_allclose(directional, entry['max_certified_directional_curvature_nm_inverse'], atol=TOL, rtol=0)
        full = endpoints(base + delta)[0]
        replayed = p95(full)
        direct_rank = np.sort(full.reshape(2, 108), axis=1)[:, -7:-5] @ [0.35, 0.65]
        np.testing.assert_allclose(replayed, direct_rank, atol=TOL, rtol=0)
        np.testing.assert_allclose(replayed, quantiles, atol=TOL, rtol=0)
        np.testing.assert_allclose(replayed[j], entry['physical_p95_checked_nm'], atol=TOL, rtol=0)
        lo, hi = np.array([f['r61_cover_nm'] for f in result['folds']]).T
        assert (lo <= replayed).all() and (replayed <= hi).all()
        global_necessary = np.array([np.max(abs(np.diff(base + delta, n=2, axis=axis))) / PITCH**2
                                     for axis in (1, 0)])
        proof.append({
            'witness_for_fold': j + 1,
            'sha256': entry['witness_sha256'],
            'p95_nm': replayed.tolist(),
            'max_readout_error_nm': max_error.tolist(),
            'certified_local_curvature_nm_inverse': directional.tolist(),
            'native_grid_global_curvature_necessary_nm_inverse': global_necessary.tolist(),
            'excluded_by_global_curvature_condition': bool(np.any(global_necessary > limits)),
        })
    return {
        'results_sha256': RESULT_SHA, 'program_sha256': result['program_sha256'],
        'verifier_sha256': digest(Path(__file__)), 'protocol_sha256': result['protocol_sha256'],
        'theory_sha256': digest(program.with_name('theory.md')),
        'original_archive_sha256': result['inherited_source_archive_sha256'],
        'parent_result_sha256': result['parent_result_sha256'], 'direction_result_sha256': result['direction_result_sha256'],
        'checkpoint_sha256': digest(run / 'checkpoint.json'), 'source_table_sha256': digest(source_table),
        'original_acquisitions_previously_registered': len(original),
        'original_acquisitions_previously_replayed_R55': len(reused),
        'new_real_measurements': 0, 'native_readouts': len(NORMAL)**2, 'reference_readouts': 702,
        'fixed_depths': len(rows) * (COLS.stop - COLS.start), 'analytic_base_p95_nm': p95(true).tolist(),
        'witnesses': proof,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('raw_zip', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    atomic_json(args.output, verify(args.run, args.raw_zip))
