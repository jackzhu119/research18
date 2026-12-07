"""Independently replay the sealed R70 multipliers and the original P95 ranks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_curvature_support import EPS, N, PITCH_NM, ROW_OUTWARD_NM, propagate_scores
from p95_global_curvature import SplineDesign
from p95_support_cuts import atomic_json
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, p95
from verify_curvature_support import RESULT_SHA as R65_SHA, build_readouts
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA, replay_surface
from verify_witness import R39_SHA, R55_SHA


RESULT_SHA = '8ac9bacd4de8960a3c189df555ada2f2e92833f9ffa7621951b2f4d21a0df77f'
X_WEIGHT = np.array([-1, 3, -3, 1])
Y_WEIGHT = np.array([1, -2, 1])


def read_multipliers(path, directions, count):
    with np.load(path, allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz['directions'], directions)
        offsets, indices, weights = (npz[key] for key in ('offsets', 'flat_index', 'signed_multiplier'))
    assert len(offsets) == 2 * len(directions) + 1 and offsets[0] == 0
    assert offsets[-1] == len(indices) == len(weights) == count
    assert np.all(np.diff(offsets) >= 0) and np.all(np.isfinite(weights)) and np.all(weights != 0.)
    return [(indices[lo:hi], weights[lo:hi]) for lo, hi in zip(offsets[:-1], offsets[1:], strict=True)]


def support_check(run, result, fixed, influence, observed, ref_cap, old_directions, old_result):
    previous = run.parent / 'round-65'
    fast_path = previous / old_result['certificate']['file']
    assert digest(fast_path) == result['fast_npz_sha256'] == old_result['certificate']['sha256']
    old_checkpoint = previous / 'checkpoint.json'
    assert digest(old_checkpoint) == old_result['support_checkpoint_sha256']
    old_support = json.loads(old_checkpoint.read_text())['support']
    checkpoint = run / 'checkpoint.json'
    assert digest(checkpoint) == result['checkpoint_sha256']
    archive = json.loads(checkpoint.read_text())
    certificate = archive['certificate']
    assert certificate == result['certificate']
    slow_path = run / certificate['file']
    assert digest(slow_path) == certificate['sha256']

    directions = np.vstack([np.eye(108), old_directions])
    assert len(directions) == certificate['directions'] == 120
    fast = read_multipliers(fast_path, directions, old_result['certificate']['nonzero_dual_multipliers'])
    slow = read_multipliers(slow_path, directions, certificate['nonzero_slow_multipliers'])
    stride = result['stencil_x_stride']
    assert stride == 2 and result['stencil_y_stride'] == 1
    columns = np.arange(4)
    for degree in range(3):
        assert X_WEIGHT @ ((stride * columns) ** degree) == 0
    bx, by = fixed.caps
    h = PITCH_NM
    cap_x = 1.5 * bx * h ** 2
    cap_y = 8 * by * h ** 2
    fast_mixed = 6 * bx * (stride * h) ** 2
    assert 6 * bx * ((stride - 1) * h) ** 2 <= cap_y < fast_mixed
    np.testing.assert_allclose([cap_x, cap_y, fast_mixed],
                               [old_result['four_point_curvature_cap_nm'],
                                result['slow_mixed_physical_halfwidth_nm'],
                                result['same_stencil_fast_only_halfwidth_nm']], atol=TOL, rtol=0)
    raster = observed[:N*N].reshape(N, N)
    stencil_width = N - 3 * stride
    assert certificate['stencil_grid_shape'] == [N - 2, stencil_width]
    mixed_weights = np.outer(Y_WEIGHT, X_WEIGHT).ravel()
    dy, dx = np.repeat(np.arange(3), 4), np.tile(stride * columns, 3)
    cap_x += ROW_OUTWARD_NM
    cap_y += ROW_OUTWARD_NM
    truth_change = fixed.truth[108:] - fixed.center[108:]
    worst_error = 0.
    reductions = []
    replayed = []
    for j, direction in enumerate(directions):
        v = direction @ influence
        reference = float(abs(v[N*N:]) @ ref_cap)
        signed = []
        assert archive['support'][j]['direction_index'] == old_support[j]['direction_index'] == j
        for slot, sign in enumerate((1, -1)):
            i = 2 * j + slot
            ids_x, wx = fast[i]
            ids_y, wy = slow[i]
            for ids, size in ((ids_x, N * (N - 3)), (ids_y, (N - 2) * stencil_width)):
                assert np.all((0 <= ids) & (ids < size)) and np.all(np.diff(ids) > 0)
            rx, cx = np.divmod(ids_x, N - 3)
            ry, cy = np.divmod(ids_y, stencil_width)
            assert np.all(np.diff(cx)[rx[1:] == rx[:-1]] >= 4)
            assert np.all(np.diff(np.unique(ry)) >= 3)
            assert np.all(np.diff(cy)[ry[1:] == ry[:-1]] >= 3 * stride + 1)
            assert len(ids_x) == old_support[j]['support'][slot]['disjoint_groups']
            observed_x = raster[rx[:, None], cx[:, None] + columns] @ X_WEIGHT
            observed_y = raster[ry[:, None] + dy, cy[:, None] + dx] @ mixed_weights
            original = (sign * v[:N*N]).reshape(N, N)
            residual = original.copy()
            np.add.at(residual, (rx[:, None], cx[:, None] + columns), -wx[:, None] * X_WEIGHT)
            x_term = cap_x * abs(wx).sum() + wx @ observed_x
            y_term = cap_y * abs(wy).sum() + wy @ observed_y
            previous_item = old_support[j]['support'][slot]
            original_box = float(EPS[0] * abs(original).sum())
            fast_total = min(original_box, EPS[0] * abs(residual).sum() + x_term
                             + previous_item['outward_roundoff_nm']) + reference
            np.testing.assert_allclose(fast_total, previous_item['certified_support_nm'], atol=TOL, rtol=0)
            np.add.at(residual, (ry[:, None] + dy, cy[:, None] + dx), -wy[:, None] * mixed_weights)
            item = archive['support'][j]['support'][slot]
            assert item['sense'] == sign and item['new_disjoint_rectangles'] == len(ids_y)
            assert item['joint_dual_used'] == bool(len(ids_y))
            scale = (EPS[0] * (abs(original).sum() + abs(X_WEIGHT).sum() * abs(wx).sum()
                               + abs(mixed_weights).sum() * abs(wy).sum())
                     + cap_x * abs(wx).sum() + cap_y * abs(wy).sum()
                     + abs(wx * observed_x).sum() + abs(wy * observed_y).sum())
            pad = (8 * np.finfo(float).eps * (original.size + N * (N - 3)
                   + (N - 2) * stencil_width + 20) * scale + 2 * ROW_OUTWARD_NM)
            joint = float(min(fast_total, EPS[0] * abs(residual).sum() + x_term + y_term + pad + reference))
            assert -sign * (direction @ truth_change) <= joint + TOL
            np.testing.assert_allclose([fast_total, joint, original_box + reference],
                                       [item['R65_certified_support_nm'], item['certified_support_nm'],
                                        item['readout_box_support_nm']], atol=TOL, rtol=0)
            if len(ids_y):
                np.testing.assert_allclose(pad, item['joint_outward_roundoff_nm'], atol=TOL, rtol=0)
            worst_error = max(worst_error, abs(joint - item['certified_support_nm']))
            reductions.append(float(fast_total - joint))
            signed.append({**item, 'certified_support_nm': joint})
        replayed.append({'direction_index': j, 'support': signed})
    np.testing.assert_allclose([max(reductions), np.median(reductions)],
                               [result['additional_slow_support_reduction_nm'][k] for k in ('maximum', 'median')],
                               atol=TOL, rtol=0)
    assert sum(z > TOL for z in reductions) == result['additional_slow_support_reduction_nm']['nonzero_orientations']
    return replayed, {'all_slow_rectangles_disjoint_within_each_sense': True,
                      'maximum_support_replay_difference_nm': worst_error,
                      'slow_nonzero_multipliers_replayed': sum(len(x[0]) for x in slow),
                      'oriented_supports_replayed': len(slow)}


def verify(run, raw_zip):
    result = checked_result(run, RESULT_SHA)
    root = run.parent
    source = Path(__file__).with_name('p95_slow_curvature_support.py')
    assert digest(source) == result['program_sha256']
    assert digest(source.with_name('protocol.md')) == digest(run / 'protocol.md') == result['protocol_sha256']
    assert digest(source.with_name('theory.md')) == result['theory_sha256']
    raw_sha = digest(raw_zip)
    assert raw_sha == result['inherited_source_archive_sha256']
    r69 = checked_result(root / 'round-69', R69_SHA)
    receipt = json.loads((root / 'round-69' / 'archive_receipt.json').read_text())
    assert receipt['results_sha256'] == result['parent_result_sha256'] == R69_SHA
    assert not receipt['strict_original_native_box_passed']
    assert result['original_readouts'] == r69['original_reads'] == {
        'native': 65536, 'reference': 702, 'fixed_apertures': 216, 'new_real_measurements': 0}
    assert result['original_error_box_nm'] == EPS.tolist()
    r39 = root / 'round-39'
    checked_result(r39, R39_SHA)
    checked_result(root / 'round-55', R55_SHA)
    table = r39 / 'nested_curvature_sources.csv'
    assert digest(table) == R39_SOURCES_SHA
    with table.open(newline='') as f:
        acquisitions = list(csv.DictReader(f))
    with (root / 'round-55' / 'archive_replay.csv').open(newline='') as f:
        reuse = list(csv.DictReader(f))
    assert len(acquisitions) == len({r['scan'] for r in acquisitions}) == 18
    assert len(reuse) == 4 and {r['original_acquisition']: r['sensor_forward'] for r in reuse} == SOURCES
    assert {r['scan']: r['sensor_forward_id'] for r in acquisitions if float(r['size_um']) == 1} == SOURCES

    r65_path = root / 'round-65'
    r65 = checked_result(r65_path, R65_SHA)
    assert result['fast_R65_result_sha256'] == R65_SHA
    r61, fixed, a, identity, observed, ref_cap, directions = build_readouts(r65_path)
    assert fixed.caps.tolist() == result['physical_curvature_bounds_nm_inverse']
    for key in identity:
        np.testing.assert_allclose(identity[key], result['observed_linear_response'][key], atol=TOL, rtol=0)
    records, verified = support_check(run, result, fixed, a, observed, ref_cap, directions, r65)
    ranks, weights = order_rank(108)
    assert ranks.tolist() == [7, 6]
    np.testing.assert_allclose(weights, [.35, .65], atol=TOL, rtol=0)
    scores = propagate_scores(fixed, a, ref_cap, directions, records, r61['fold_results'][1])
    logged_scores = result['second_fold_mixed_ranking']
    for key in ('new_independent_nm', 'lower_array_nm', 'upper_array_nm', 'covered_intersection_nm'):
        np.testing.assert_allclose(scores[key], logged_scores[key], atol=1e-8, rtol=0)
    statuses = [x['status'] for x in scores['rank_solver']]
    assert statuses == [x['status'] for x in logged_scores['rank_solver']] == [0, 0]
    original = r65['second_fold']['covered_intersection_nm']
    assert original == result['R65_fast_only_second_fold_outer_nm']
    combined = [max(original[0], scores['covered_intersection_nm'][0]),
                min(original[1], scores['covered_intersection_nm'][1])]
    np.testing.assert_allclose(combined, result['second_fold_combined_outer_nm'], atol=1e-8, rtol=0)
    assert combined[0] <= 0 <= combined[1] and not result['second_fold_certified_positive']

    r67 = checked_result(root / 'round-67', R67_SHA)
    witness = root / 'round-67' / r67['coefficient_witness_file']
    assert digest(witness) == r67['coefficient_witness_sha256']
    replay, _ = replay_surface(witness, fixed, SplineDesign(fixed))
    truth = p95(fixed.truth.reshape(2, 4, 27))
    first = result['first_fold_inherited_outer_nm']
    assert first == r65['first_fold_cover_inherited_nm']
    for values in (truth, replay['verified_p95_nm']):
        assert first[0] <= values[0] <= first[1] and combined[0] <= values[1] <= combined[1]
    np.testing.assert_allclose(replay['verified_p95_nm'], result['R67_preserved_feasible_p95_nm'], atol=TOL, rtol=0)
    x = np.array([0, 2, 4, 6])
    y = PITCH_NM * np.arange(3.)
    sample = .5 * .04 * y[:, None] ** 2 * np.sign(X_WEIGHT)
    assert X_WEIGHT @ (x ** 2) == 0
    np.testing.assert_allclose(Y_WEIGHT @ sample @ X_WEIGHT,
                               result['controls']['known_slow_curvature_halfwidth_nm'], atol=TOL, rtol=0)
    return {'result_sha256': RESULT_SHA, 'original_archive_sha256': raw_sha,
            'program_sha256': digest(source), 'verifier_sha256': digest(Path(__file__)),
            'protocol_sha256': result['protocol_sha256'], 'theory_sha256': result['theory_sha256'],
            'checkpoint_sha256': result['checkpoint_sha256'], 'certificate_sha256': result['certificate']['sha256'],
            'parent_result_sha256': R69_SHA, 'R65_result_sha256': R65_SHA,
            'R67_witness_sha256': digest(witness), 'original_R39_acquisitions': len(acquisitions),
            'original_R55_replays': len(reuse), 'new_real_measurements': 0, 'original_readouts': result['original_readouts'],
            **verified, 'replayed_second_fold_nm': combined, 'replayed_rank_statuses': statuses,
            'analytic_p95_nm': truth.tolist(), 'R67_replay': replay}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'archive', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    atomic_json(args.output, verify(args.run, args.archive))
