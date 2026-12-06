"""Evaluate mixed reference paths for the fixed R39 physical readout."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from archive_equivalence import R39_SHA, R41_SHA, checked_result, digest, write_csv
from feedback_annular_relief import KERNEL
from height_channel_transfer import DIRECTIONS, calibrated_map
from height_nested_curvature import COLS, TEST
from height_separate_acquisitions import PITCH_NM
from prepare import ARCHIVE_SHA256
from reference_lines import (
    COORD, R39_SOURCES_SHA, SOURCES, TOL, aperture_weights, endpoints,
    exact_row_support, interpolation, max_abs, p95,
)


SCALE_NM = 500.0
NORMAL = COORD / SCALE_NM
MU = float(np.sum(KERNEL * ((np.arange(len(KERNEL)) - len(KERNEL) // 2) * PITCH_NM / SCALE_NM) ** 2))
TRANSVERSE = (62, 128, 193)
FAST = (0, 127, 255)
CLOSE_ROWS = (104, 151)
OLD_RESULTS_SHA = "6839d8302f3733d64e0d3f6a585a1f9af0aa747654f91d4ea267def6f925574e"
EPS = np.array([0.2, 0.1, 0.1])


class Design:
    def __init__(self, columns, anchor_rows, anchor_cols, active_rows):
        self.columns = columns
        self.anchor_rows = anchor_rows
        self.anchor_cols = anchor_cols
        self.active_rows = active_rows
        self.degree = len(columns) - 1
        self.powers = np.polynomial.polynomial.polyvander(NORMAL, self.degree)
        self.extension = np.linalg.solve(self.powers[list(columns)].T, self.powers.T).T
        self.along_y = interpolation(anchor_rows, COORD)
        self.contrasts = np.linalg.inv(self.powers[list(anchor_cols)])[2:]

    def sample(self, height):
        return height[np.ix_(self.active_rows, self.columns)], height[np.ix_(self.anchor_rows, self.anchor_cols)]

    def scans(self, height, cubic=False):
        y, x = NORMAL[:, None], NORMAL[None, :]
        raster = height + 4 * np.sin(3 * y) + x * (2 * np.cos(5 * y)) + x ** 2 * (9 * np.cos(8 * y))
        if cubic:
            raster += x ** 3 * (6 * np.sin(9 * y))
        transverse, anchors = self.sample(height)
        channels = np.arange(len(self.columns))
        transverse += 2 - channels + y[self.active_rows] * (channels - 1.75)
        anchors += np.array([1.0, -2.0])[:, None] + np.array([[.8], [-.4]]) * NORMAL[list(self.anchor_cols)]
        return raster, transverse, anchors

    def representative(self, raster, transverse):
        restored = raster.copy()
        difference = raster[np.ix_(self.active_rows, self.columns)] - transverse
        restored[self.active_rows] -= difference @ self.extension.T
        return restored

    def estimate(self, raster, transverse, anchors):
        surface = self.representative(raster, transverse)
        residual = anchors - surface[np.ix_(self.anchor_rows, self.anchor_cols)]
        corrections = residual @ self.contrasts.T
        return surface + self.along_y @ corrections @ self.powers[:, 2:].T

    def joint_least_squares(self, raster, transverse, anchors):
        surface = self.representative(raster, transverse)
        residual = anchors - surface[np.ix_(self.anchor_rows, self.anchor_cols)]
        terms = self.powers[list(self.anchor_cols), 2:]
        plane = self.powers[list(self.anchor_cols), :2]
        zeros = np.zeros_like(plane)
        first, second = NORMAL[list(self.anchor_rows)]
        model = np.block([[terms, first * terms, plane, zeros], [terms, second * terms, zeros, plane]])
        theta, _, rank, _ = np.linalg.lstsq(model, residual.ravel(), rcond=None)
        assert rank == model.shape[1]
        constant, slope = theta[:2 * (self.degree - 1)].reshape(2, -1)
        return surface + (constant + NORMAL[:, None] * slope) @ self.powers[:, 2:].T

    def weights(self, aperture):
        anchor = (self.along_y.T @ (aperture @ self.powers[:, 2:])) @ self.contrasts
        raster = aperture.copy()
        raster[np.ix_(self.anchor_rows, self.anchor_cols)] -= anchor
        transverse = raster[self.active_rows] @ self.extension
        raster[np.ix_(self.active_rows, self.columns)] -= transverse
        return raster, transverse, anchor


def error_scores(estimate, expected):
    error = estimate - expected
    return {"mae_nm": float(np.mean(abs(error))), "rmse_nm": float(np.sqrt(np.mean(error ** 2))),
            "max_abs_error_nm": max_abs(error), "p95_error_nm_by_fold": (p95(estimate) - p95(expected)).tolist()}


def quantitative_validation(label, design, height, center_rows, center_cols):
    raster, transverse, anchors = design.scans(height)
    expected, _ = endpoints(height)
    image_only, projected = endpoints(raster)
    representative, _ = endpoints(design.representative(raster, transverse))
    estimate, _ = endpoints(design.estimate(raster, transverse, anchors))
    joint, _ = endpoints(design.joint_least_squares(raster, transverse, anchors))
    np.testing.assert_allclose(estimate, expected, rtol=0, atol=TOL)
    np.testing.assert_allclose(joint, estimate, rtol=0, atol=TOL)
    multipliers = np.empty((len(center_rows), len(center_cols), 3))
    direct = np.empty(multipliers.shape[:2])
    active = set(design.active_rows)
    omitted = [i for i in range(len(COORD)) if i not in active]
    for row, col, aperture in aperture_weights(center_rows, center_cols):
        assert max_abs(aperture[omitted]) < TOL
        weights = design.weights(aperture)
        arrays = (raster, transverse, anchors)
        multipliers[row, col] = [float(np.sum(abs(w))) for w in weights]
        direct[row, col] = sum(float(np.sum(w * data)) for w, data in zip(weights, arrays, strict=True))
        if (row, col) == (0, 0):
            stressed = [data + eps * np.sign(w) for data, eps, w in zip(arrays, EPS, weights, strict=True)]
            adversarial, _ = endpoints(design.estimate(*stressed))
    np.testing.assert_allclose(direct.reshape(expected.shape), expected, rtol=0, atol=TOL)
    radius = (multipliers @ EPS).reshape(expected.shape)
    achieved = float(adversarial[0, 0, 0] - expected[0, 0, 0])
    np.testing.assert_allclose(achieved, radius[0, 0, 0], rtol=0, atol=TOL)
    assert np.max(abs(adversarial - expected) - radius) < TOL
    interval = np.stack((p95(adversarial - radius), p95(adversarial + radius)), axis=1)
    assert np.all(interval[:, 0] <= p95(expected)) and np.all(interval[:, 1] >= p95(expected))
    return {"design": label, "transverse_columns": design.columns, "fast_reference_columns": design.anchor_cols,
            "fast_reference_rows": design.anchor_rows, "additional_point_reads": len(active) * len(design.columns) + 6,
            "noiseless_error": error_scores(estimate, expected), "raster_only": error_scores(image_only, expected),
            "legacy_projected_against_full": error_scores(projected, expected),
            "transverse_only_representative": error_scores(representative, expected),
            "joint_least_squares_max_difference_nm": max_abs(joint - estimate),
            "direct_readout_weight_max_difference_nm": max_abs(direct.reshape(expected.shape) - estimate),
            "example_bound_nm_min_max": [float(radius.min()), float(radius.max())],
            "weight_multiplier_min_max": np.stack((multipliers.min((0, 1)), multipliers.max((0, 1))), axis=1).tolist(),
            "max_fast_reference_extrapolation_factor": float(np.max(np.abs(interpolation(design.anchor_rows, (center_rows - 25) * PITCH_NM)).sum(axis=1))),
            "corner_witness_attained_nm": achieved, "corner_witness_bound_nm": float(radius[0, 0, 0]),
            "adversarial_errors": error_scores(adversarial, expected), "true_p95_nm": p95(expected).tolist(),
            "conservative_p95_intervals_nm": interval.tolist(), "radii_nm": radius.tolist()}


def fixed_counterexamples(height, design, center_rows, support):
    u, v = NORMAL[None, :], NORMAL[:, None]
    diagonal = u * (u - v) / MU
    six = (12, 58, 104, 151, 197, 243)
    assert max_abs(diagonal[six, six]) < TOL
    diagonal_depth, _ = endpoints(diagonal)
    np.testing.assert_allclose(diagonal_depth, 1, rtol=0, atol=TOL)
    assert max_abs(diagonal[:, design.columns] - np.c_[np.ones(len(v)), v] @ np.linalg.lstsq(
        np.c_[np.ones(len(v)), v], diagonal[:, design.columns], rcond=None)[0]) < TOL

    # All transverse readings and both fast readings can hide u² if the fast
    # lines are also allowed independently unknown quadratic terms.
    quadratic = np.broadcast_to(u ** 2 / MU, height.shape)
    quadratic_depth, _ = endpoints(quadratic)
    np.testing.assert_allclose(quadratic_depth, 1, rtol=0, atol=TOL)

    missing_row = 63
    assert support[np.where(center_rows == 12)[0][0], missing_row]
    missing = np.zeros_like(height)
    left, _, right = NORMAL[list(design.columns)]
    missing[missing_row] = 5 * (NORMAL - left) * (NORMAL - right)
    assert np.count_nonzero(missing[np.ix_(design.active_rows, design.columns)]) == 1
    depths, _ = endpoints(missing)
    if p95(depths)[0] <= TOL:
        depths = -depths
    assert p95(depths)[0] > TOL

    u_anchors = NORMAL[list(design.anchor_cols)]
    cubic_null = np.broadcast_to((u ** 3 - u_anchors.sum() * u ** 2) / MU, height.shape)
    nuisance = cubic_null[np.ix_(design.anchor_rows, design.anchor_cols)] @ design.contrasts.T
    assert max_abs(nuisance) < TOL
    cubic_failure, _ = endpoints(cubic_null)
    cubic = Design((62, 103, 152, 193), design.anchor_rows, (0, 85, 170, 255), design.active_rows)
    estimated, _ = endpoints(cubic.estimate(*cubic.scans(height, cubic=True)))
    expected, _ = endpoints(height)
    np.testing.assert_allclose(estimated, expected, rtol=0, atol=TOL)
    return {"one_oblique_straight_line": {"point_indices": six, "max_reference_difference_nm": max_abs(diagonal[six, six]),
                                          "p95_difference_nm_by_fold": p95(diagonal_depth).tolist()},
            "quadratic_fast_reference_failure_p95_nm_by_fold": p95(quadratic_depth).tolist(),
            "one_missing_middle_point": {"row": missing_row, "p95_difference_nm_by_fold": p95(depths).tolist()},
            "cubic_misspecification": {"p95_difference_nm_by_fold": p95(cubic_failure).tolist(),
                                       "max_invisible_depth_difference_nm": max_abs(cubic_failure),
                                       "correct_model_noiseless_error": error_scores(estimated, expected)}}


def replay_archive(archive, manifest, runs, design):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("The original AFM archive does not match")
    checked_result(runs / 'round-39', R39_SHA)
    checked_result(runs / 'round-41', R41_SHA)
    sources = runs / 'round-39' / 'nested_curvature_sources.csv'
    previous = Path(__file__).resolve().parents[1] / 'reference_lines' / 'results.json'
    assert digest(sources) == R39_SOURCES_SHA and digest(previous) == OLD_RESULTS_SHA
    with sources.open(newline='') as f:
        recorded = list(csv.DictReader(f))
    cohort = [x for x in recorded if float(x['size_um']) == 1]
    assert len(recorded) == 18 and {r['scan']: r['sensor_forward_id'] for r in cohort} == SOURCES
    archive_manifest = json.loads(manifest.read_text())
    assert archive_manifest['archive_sha256'] == ARCHIVE_SHA256
    members = {m['id']: m for m in archive_manifest['entries'] if m['kind'] == 'map'}
    y_lo, y_hi = NORMAL[list(design.anchor_rows)]
    perturbation = (NORMAL[:, None] - y_lo) / (y_hi - y_lo) * NORMAL[None, :] ** 2 / MU
    q_transverse, q_fast = design.sample(perturbation)
    assert max_abs(q_fast[0]) < TOL
    output = []
    with ZipFile(archive) as source:
        for row in cohort:
            member = members[row['sensor_forward_id']]
            assert (member['channel'], member['direction'], member['date'], member['x_um']) == ('Height Sensor', DIRECTIONS[0], row['day'], 1)
            image = calibrated_map(source, member)
            unperturbed, _ = design.sample(image)
            expected, reconstructed, common_rasters, common_traces, fast = [], [], [], [], []
            for sign in (-1, 1):
                surface = image + sign * perturbation
                height_along, height_fast = design.sample(surface)
                raster = surface - sign * perturbation
                trans = height_along - sign * q_transverse
                expected.append(endpoints(surface)[0])
                reconstructed.append(endpoints(design.estimate(raster, trans, height_fast))[0])
                common_rasters.append(raster)
                common_traces.append(trans)
                fast.append(height_fast)
            np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=TOL)
            max_raster = max_abs(common_rasters[1] - common_rasters[0])
            max_trans = max(max_abs(trace - unperturbed) for trace in common_traces)
            max_first_fast = max_abs(fast[1][0] - fast[0][0])
            assert max(max_raster, max_trans, max_first_fast) < TOL
            delta = expected[1] - expected[0]
            p95_change = p95(expected[1]) - p95(expected[0])
            output.append({'original_acquisition': row['scan'], 'sensor_forward': member['id'], 'date': row['day'],
                           'leveling_label': row['leveling'], 'member_sha256': member['sha256'],
                           'max_raster_difference_nm': max_raster, 'max_transverse_difference_nm': max_trans,
                           'max_first_fast_difference_nm': max_first_fast,
                           'max_second_fast_difference_nm': max_abs(fast[1][1] - fast[0][1]),
                           'min_depth_difference_nm': float(delta.min()), 'max_depth_difference_nm': float(delta.max()),
                           'fold1_p95_difference_nm': float(p95_change[0]), 'fold2_p95_difference_nm': float(p95_change[1]),
                           'two_fast_reconstruction_max_error_nm': max_abs(np.asarray(reconstructed) - expected)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'manifest', 'runs', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    center_rows = np.concatenate([np.arange(held.start, held.stop) for held in TEST])
    center_cols = np.arange(COLS.start, COLS.stop)
    support = exact_row_support(center_rows)
    active = np.flatnonzero(support.any(0))
    assert np.array_equal(active, np.arange(12, 244))
    bracketed = Design(TRANSVERSE, (int(active[0]), int(active[-1])), FAST, active)
    close = Design(TRANSVERSE, CLOSE_ROWS, FAST, active)
    y, x = NORMAL[:, None], NORMAL[None, :]
    surface = (2.2 * np.sin(4 * x - 2 * y) + 3.1 * x * y + 1.5 * y
               - 8 * np.exp(-((x + .19) / .20) ** 2 - ((y + .47) / .12) ** 2)
               + 2 * np.exp(-((x - .16) / .11) ** 2 - ((y - .48) / .14) ** 2))
    known = [quantitative_validation(label, design, surface, center_rows, center_cols)
             for label, design in (('bracketed', bracketed), ('close', close))]
    counterexamples = fixed_counterexamples(surface, bracketed, center_rows, support)
    replay = replay_archive(args.archive, args.manifest, args.runs, bracketed)
    protocol = Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'protocol.md').write_bytes(protocol.read_bytes())
    table_sha = write_csv(args.output / 'archive_replay.csv', replay)
    result = {
        'protocol_sha256': digest(protocol), 'program_sha256': digest(Path(__file__)),
        'archive_sha256': ARCHIVE_SHA256, 'r39_sha256': R39_SHA, 'r41_sha256': R41_SHA,
        'parent_reference_lines_result_sha256': OLD_RESULTS_SHA,
        'objective': 'R39 full annular depth at 216 fixed positions and original two fold P95 values',
        'aperture_second_moment_nm2': MU * SCALE_NM ** 2,
        'active_native_rows': [int(active[0]), int(active[-1])], 'active_row_count': len(active),
        'coarse_center_y_nm': ((center_rows - 25) * PITCH_NM).tolist(),
        'lower_and_constructive_upper_samples_by_degree': {str(p): [(p + 1) * len(active), (p + 1) * len(active) + (2 * (p + 1) if p >= 2 else 0)] for p in range(4)},
        'sharp_additional_samples_after_three_transverse_profiles': 6,
        'absolute_error_box_nm_raster_transverse_fast': EPS.tolist(),
        'known_truth': known, 'counterexamples': counterexamples,
        'archive_replay': {'original_denominator': 18, 'original_used_acquisitions': len(replay),
                           'new_acquisitions_and_independent_references': 0,
                           'table_sha256': table_sha, 'scope': 'Measured raster replay with synthetic gauges and reference scans'},
    }
    temporary = args.output / '.results.tmp'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output / 'results.json')


if __name__ == '__main__':
    main()
