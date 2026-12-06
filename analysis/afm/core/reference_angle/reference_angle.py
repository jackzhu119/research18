"""Check a same-budget mixed reference design after a calibrated common skew."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from height_separate_acquisitions import PITCH_NM
from quadratic_references import MU, NORMAL, SCALE_NM, TRANSVERSE, error_scores
from reference_lines import TOL, endpoints, exact_row_support, max_abs, p95


PARENT_SHA = '34548ba73d366ee471e0defa3e7b93fc566ce219149878374f0e276f8eccd8a0'
ANGLE_DEG = 0.5
K = np.tan(np.deg2rad(ANGLE_DEG))
ANCHOR_ROWS = (16, 239)
ANCHOR_COLS = (0, 127, 254)
Y, X = NORMAL[:, None], NORMAL[None, :]
S = X - K * Y
PITCH = NORMAL[1] - NORMAL[0]
SPAN_DIFFERENTIAL_NM = 1.0


def interpolate_weights(coordinate, degree):
    pixel = (coordinate - NORMAL[0]) / PITCH
    if np.any((pixel < -1e-10) | (pixel > len(NORMAL) - 1 + 1e-10)):
        raise ValueError('Reference point is outside the calibrated grid')
    start = np.clip(np.floor(pixel).astype(int) - (degree - 1) // 2, 0, len(NORMAL) - 1 - degree)
    indexes = start[..., None] + np.arange(degree + 1)
    weights = []
    for j in range(degree + 1):
        other = np.delete(np.arange(degree + 1), j)
        weights.append(np.prod((pixel[..., None] - indexes[..., other]) /
                               (indexes[..., [j]] - indexes[..., other]), axis=-1))
    return indexes, np.stack(weights, axis=-1)


class FixedSamples:
    def __init__(self, x, y, x_order, y_order):
        self.ix, self.wx = interpolate_weights(x, x_order)
        self.iy, self.wy = interpolate_weights(y, y_order)

    def read(self, grid):
        return np.sum(grid[self.iy[..., :, None], self.ix[..., None, :]] *
                      self.wy[..., :, None] * self.wx[..., None, :], axis=(-2, -1))


class Geometry:
    def __init__(self, active, slope, orders=(2, 3)):
        self.active = active
        self.slope = slope
        self.ratio = slope / (1 - K * slope)
        self.transverse_s = NORMAL[list(TRANSVERSE)]
        self.ty = np.broadcast_to(Y[active], (len(active), len(TRANSVERSE)))
        self.tx = self.transverse_s + K * self.ty
        self.zx = np.broadcast_to(NORMAL[list(ANCHOR_COLS)], (len(ANCHOR_ROWS), len(ANCHOR_COLS)))
        self.zy = NORMAL[list(ANCHOR_ROWS), None] + slope * (self.zx - self.zx[:, [1]])
        self.transverse = FixedSamples(self.tx, self.ty, *orders)
        self.anchors = FixedSamples(self.zx, self.zy, *orders)
        assert self.anchors.iy.min() >= active[0] and self.anchors.iy.max() <= active[-1]
        powers = np.polynomial.polynomial.polyvander
        self.extension = powers(S[active], 2) @ np.linalg.inv(powers(self.transverse_s, 2))
        self.tau = self.zy[:, 1] + 2 * self.ratio * (self.zx[:, 1] - K * self.zy[:, 1])
        ds = (1 - K * slope) * (self.zx[0, 1] - self.zx[0, 0])
        self.difference = np.array([1, -2, 1]) / (2 * ds ** 2)

    def estimate(self, raster, transverse, anchors):
        representative = raster.copy()
        difference = self.transverse.read(raster) - transverse
        representative[self.active] -= np.einsum('yxj,yj->yx', self.extension, difference)
        anchor_values = (anchors - self.anchors.read(representative)) @ self.difference
        c, f = np.linalg.solve(np.c_[np.ones(2), self.tau], anchor_values)
        return representative + (c + f * Y) * S ** 2


def observed(height, design):
    artifact = 4 * np.sin(3 * Y) + X * (2 * np.cos(5 * Y)) + X ** 2 * (9 * np.cos(8 * Y))
    raster = height + artifact
    transverse_baseline = np.array([2., -1., 3.]) + design.ty * np.array([-.8, 1.1, .9])
    fast_baseline = np.array([1., -2.])[:, None] + design.zx * np.array([.8, -.4])[:, None]
    return raster, design.transverse.read(height) + transverse_baseline, design.anchors.read(height) + fast_baseline


def verify_moments():
    rows = np.array([y for sl in TEST for y in range(sl.start, sl.stop)])
    cols = np.arange(COLS.start, COLS.stop)
    cy = ((rows - 25) * PITCH_NM / SCALE_NM).reshape(2, 4, 1)
    cx = (cols - 25) * PITCH_NM / SCALE_NM
    constant = np.ones((2, 4, len(cols)))
    fields = (S * Y, S ** 2, S ** 2 * Y)
    formulas = (-K * MU * constant, (1 + K ** 2) * MU * constant,
                MU * ((1 + 3 * K ** 2) * cy - 2 * K * cx))
    errors = [max_abs(endpoints(plane)[0] - truth) for plane, truth in zip(fields, formulas, strict=True)]
    assert max(errors) < TOL
    return errors, np.flatnonzero(exact_row_support(rows).any(0))


def attain_bound(height, design):
    width = float(np.ptp(design.ty))
    spacing = float(np.ptp(design.transverse_s))
    slope_difference = SPAN_DIFFERENTIAL_NM / width
    coefficient = slope_difference / spacing
    gauge = coefficient * (S * Y - design.ratio * S ** 2)
    delta_deg = np.rad2deg(np.arctan(design.slope)) + ANGLE_DEG
    signed_prediction = -MU * coefficient * np.tan(np.deg2rad(delta_deg))
    q_at_transverse = coefficient * (design.transverse_s * design.ty - design.ratio * design.transverse_s ** 2)
    q_at_anchor = design.anchors.read(gauge)
    assert max_abs(q_at_transverse - design.transverse.read(gauge)) < TOL
    affine_anchor = q_at_anchor.copy()
    affine_anchor[:, 1] = (q_at_anchor[:, 0] + q_at_anchor[:, 2]) / 2
    assert max_abs(affine_anchor - q_at_anchor) < TOL

    base = (height, design.transverse.read(height), design.anchors.read(height))
    nominal = endpoints(height)[0]
    extremes = []
    for sign in (-1, 1):
        candidate = height + sign * gauge
        readings = (candidate - sign * gauge,
                    design.transverse.read(candidate) - sign * q_at_transverse,
                    design.anchors.read(candidate) - sign * affine_anchor)
        delta_observation = max(max_abs(a - b) for a, b in zip(readings, base, strict=True))
        assert delta_observation < TOL
        target, _ = endpoints(candidate)
        np.testing.assert_allclose(target - nominal, sign * signed_prediction, atol=TOL, rtol=0)
        extremes.append({'sign':sign, 'max_observation_delta_nm':delta_observation,
                         'p95_delta_nm_by_fold':(p95(target) - p95(nominal)).tolist()})
    return {'residual_angle_deg':float(delta_deg), 'slope_bound_nm_per_normalized_y':slope_difference,
            'span_differential_nm':SPAN_DIFFERENTIAL_NM, 'active_span_nm':width * SCALE_NM,
            'outer_separation_nm':spacing * SCALE_NM, 'sharp_radius_nm':float(abs(signed_prediction)),
            'extremes':extremes}


def free_offgrid_witness(design):
    points = np.c_[np.r_[design.tx.ravel(), design.zx.ravel()], np.r_[design.ty.ravel(), design.zy.ravel()]]
    nearest_grid = NORMAL[np.clip(np.rint((points - NORMAL[0]) / PITCH).astype(int), 0, len(NORMAL) - 1)]
    grid_distance = np.linalg.norm(points - nearest_grid, axis=1)
    coincident = grid_distance < 1e-12
    x_center = NORMAL[ANCHOR_COLS[1]]
    assert np.count_nonzero(coincident) == 2 and np.all(points[coincident, 0] == x_center)
    neighbor_distance = cKDTree(points).query(points, k=2)[0][:, 1]
    radii = np.minimum(neighbor_distance[~coincident], grid_distance[~coincident]) / 3
    assert len(points) == 702 and min(radii) > 0
    # Center each smooth bump on one off-grid point. These radii keep every
    # bump disjoint from all other sampled points and the full native raster.
    gauge_at_queries = (points[:, 0] - x_center) ** 2 / MU
    compensation = np.zeros_like(gauge_at_queries)
    compensation[~coincident] = gauge_at_queries[~coincident]
    assert max_abs(gauge_at_queries - compensation) == 0
    native_gauge = np.broadcast_to((X - x_center) ** 2 / MU, S.shape)
    delta, _ = endpoints(native_gauge)
    np.testing.assert_allclose(delta, 1, atol=TOL, rtol=0)
    return {'coincident_points':int(coincident.sum()), 'offgrid_points':len(radii),
            'certified_bump_support_radius_nm_min_max':(np.array([radii.min(), radii.max()]) * SCALE_NM).tolist(),
            'max_observed_difference_nm':max_abs(gauge_at_queries - compensation),
            'unobservable_full_depth_nm_min_max':[float(delta.min()), float(delta.max())],
            'p95_difference_nm_by_fold':p95(delta).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prior = checked_result(args.parent_run, PARENT_SHA)
    assert (args.parent_run / 'review.md').is_file() and (args.parent_run / 'archive_receipt.json').is_file()
    assert prior['active_row_count'] == 232 and prior['lower_and_constructive_upper_samples_by_degree']['2'] == [696,702]
    error, active = verify_moments()
    assert np.array_equal(active, np.arange(12,244))
    height = (2.2 * np.sin(4 * X - 2 * Y) + 3.1 * X * Y + 1.5 * Y
              - 8 * np.exp(-((X + .19) / .20) ** 2 - ((Y + .47) / .12) ** 2)
              + 2 * np.exp(-((X - .16) / .11) ** 2 - ((Y - .48) / .14) ** 2))
    nominal = Geometry(active, 0.)
    orthogonal = Geometry(active, -K)
    bilinear = Geometry(active, -K, orders=(1, 1))
    expected = endpoints(height)[0]
    design_outputs = {}
    for label, design in [('actual_orthogonal', orthogonal), ('original_fast_direction', nominal)]:
        observations = observed(height, design)
        estimate, _ = endpoints(design.estimate(*observations))
        if label == 'actual_orthogonal':
            np.testing.assert_allclose(estimate, expected, atol=TOL, rtol=0)
            baseline, _ = endpoints(bilinear.estimate(*observations))
        theory_bound = attain_bound(height, design)
        design_outputs[label] = {'native_transverse_rows':len(active), 'n_additional_height_reads':3 * len(active) + 6,
                                 'anchor_slope':design.slope, 'conditional_slope_error_bound':theory_bound,
                                 'known_truth_error':error_scores(estimate, expected)}
    assert design_outputs['original_fast_direction']['conditional_slope_error_bound']['sharp_radius_nm'] > TOL
    source = Path(__file__).resolve()
    protocol = source.with_name('protocol.md')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'protocol.md').write_bytes(protocol.read_bytes())
    result = {'parent_result_sha256':PARENT_SHA, 'protocol_sha256':digest(protocol), 'program_sha256':digest(source),
              'inherited_source_archive_sha256':prior['archive_sha256'], 'nominal_reference_skew_degrees':ANGLE_DEG,
              'fixed_apertures':int(expected.size), 'true_p95_nm_by_fold':p95(expected).tolist(),
              'moment_formula_max_errors_nm':error, 'anchor_center_rows_original_grid':ANCHOR_ROWS,
              'anchor_column_indices_original_grid':ANCHOR_COLS, 'comparisons':design_outputs,
              'bilinear_on_same_actual_orthogonal_observations':error_scores(baseline, expected),
              'free_offgrid_counterexample':free_offgrid_witness(orthogonal), 'new_real_measurements':0}
    temporary = args.output / '.results.tmp'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output / 'results.json')


if __name__ == '__main__':
    main()
