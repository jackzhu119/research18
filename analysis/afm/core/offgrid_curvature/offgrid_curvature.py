"""Certify the fixed R56 reference transfer under directional curvature bounds."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from quadratic_references import error_scores
from reference_angle import ANGLE_DEG, Geometry, K, MU, NORMAL, S, SCALE_NM, X, Y
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, max_abs, p95


PARENT_SHA = '18d9732ded6881a13f7661063b97019a5da75a264a9cac7019a5b2552b110c35'
CURVATURE_EXAMPLE = np.array([.001, .001])
DIFFERENTIAL_EXAMPLE_NM = 1.0
NATIVE_NM = SCALE_NM * NORMAL


@dataclass
class Peano:
    nodes: np.ndarray
    query: float
    splits: np.ndarray
    signs: np.ndarray
    exact_nm2: float
    taylor_nm2: float

    @classmethod
    def from_stencil(cls, nodes, query, weights):
        points = nodes - query
        assert abs(weights.sum() - 1) < TOL and abs(weights @ points) < TOL
        if np.any(points == 0):
            assert max_abs(weights - (points == 0)) < TOL
            return cls(nodes, query, np.zeros(1), np.empty(0), 0., 0.)
        cuts = np.unique(np.r_[points, 0.])
        heights = np.maximum(-cuts, 0.) - np.maximum(points - cuts[:, None], 0.) @ weights
        splits = [cuts[0]]
        signs = []
        area = 0.
        for left, right, lower, upper in zip(cuts[:-1], cuts[1:], heights[:-1], heights[1:], strict=True):
            if lower * upper < 0:
                zero = left + (right - left) * abs(lower) / (abs(lower) + abs(upper))
                splits.append(zero)
                signs.append(np.sign(lower))
                area += (zero - left) * abs(lower) / 2 + (right - zero) * abs(upper) / 2
                signs.append(np.sign(upper))
            else:
                area += (right - left) * (abs(lower) + abs(upper)) / 2
                signs.append(np.sign(lower + upper))
            splits.append(right)
        taylor = float(.5 * (abs(weights) @ points ** 2))
        assert area <= taylor + TOL
        return cls(nodes, query, np.asarray(splits), np.asarray(signs), float(area), taylor)

    def extreme(self, curvature):
        coords = np.r_[self.nodes - self.query, 0.]
        primitives = np.maximum(coords[:, None] - self.splits, 0.) ** 2
        values = curvature * .5 * ((primitives[:, :-1] - primitives[:, 1:]) @ self.signs)
        return values[:-1], values[-1]


class Transfers:
    def __init__(self, design):
        self.design = design
        self.horizontal = self.build(design.transverse.ix, design.transverse.wx, design.tx)
        self.vertical = self.build(design.anchors.iy, design.anchors.wy, design.zy)
        self.distinct_physical_segments = self.check_separation()

    @staticmethod
    def build(indices, weights, points):
        result = np.empty(points.shape, dtype=object)
        for j in np.ndindex(points.shape):
            result[j] = Peano.from_stencil(NATIVE_NM[indices[j]], SCALE_NM * points[j], weights[j])
        return result

    def check_separation(self):
        g = self.design
        vertical_segments = []
        for j in np.ndindex(g.zy.shape):
            t = self.vertical[j]
            if t.exact_nm2 > 0:
                vertical_segments.append((SCALE_NM * g.zx[j], min(t.nodes.min(), t.query), max(t.nodes.max(), t.query)))
        for i, a in enumerate(vertical_segments):
            for b in vertical_segments[i + 1:]:
                assert a[0] != b[0] or a[2] < b[1] or b[2] < a[1]
        count = len(vertical_segments)
        for row, entries in zip(g.active, self.horizontal, strict=True):
            previous_right = -np.inf
            for t in entries:
                if t.exact_nm2 == 0:
                    continue
                left, right = min(t.nodes.min(), t.query), max(t.nodes.max(), t.query)
                assert previous_right < left
                previous_right = right
                for x, bottom, top in vertical_segments:
                    assert not (left <= x <= right and bottom <= NATIVE_NM[row] <= top)
                count += 1
        return count

    def coefficients(self, method):
        return [np.array([getattr(t, method) for t in group.flat]).reshape(group.shape)
                for group in (self.horizontal, self.vertical)]

    def saturating_surface(self, signs, curvature):
        g = self.design
        native = np.zeros_like(S)
        t, z = np.zeros_like(g.tx), np.zeros_like(g.zy)
        for j in np.ndindex(t.shape):
            segment = self.horizontal[j]
            if segment.exact_nm2 == 0:
                continue
            nodes, t[j] = segment.extreme(curvature[0] * np.sign(signs[0][j]))
            native[g.active[j[0]], g.transverse.ix[j]] = nodes
        for j in np.ndindex(z.shape):
            segment = self.vertical[j]
            if segment.exact_nm2 == 0:
                continue
            nodes, z[j] = segment.extreme(curvature[1] * np.sign(signs[1][j]))
            col = g.anchors.ix[j][np.argmax(g.anchors.wx[j])]
            native[g.anchors.iy[j], col] = nodes
        predicted = (g.transverse.read(native), g.anchors.read(native))
        for actual, estimate, factor, cap, weight in zip(
            (t, z), predicted, self.coefficients('exact_nm2'), curvature, signs, strict=True
        ):
            collocated = factor == 0
            actual[collocated] = estimate[collocated]
            np.testing.assert_allclose(actual - estimate, cap * factor * np.sign(weight), atol=TOL, rtol=0)
        return native, t, z


def reference_weights(design, aperture):
    curve_targets = np.array([np.sum(aperture * S ** 2), np.sum(aperture * (Y * S ** 2))])
    beta = np.linalg.solve(np.c_[np.ones(2), design.tau].T, curve_targets)
    z = beta[:, None] * design.difference[None, :]
    reduced = aperture.copy()
    stencil = design.anchors
    ys, xs = np.broadcast_arrays(stencil.iy[..., :, None], stencil.ix[..., None, :])
    weights = z[..., None, None] * stencil.wy[..., :, None] * stencil.wx[..., None, :]
    np.add.at(reduced, (ys.ravel(), xs.ravel()), -weights.ravel())
    t = np.einsum('yx,yxj->yj', reduced[design.active], design.extension)
    return t, z


def analytical_height(x, y):
    return (2.2 * np.sin(4 * x - 2 * y) + 3.1 * x * y + 1.5 * y
            - 8 * np.exp(-((x + .19) / .20) ** 2 - ((y + .47) / .12) ** 2)
            + 2 * np.exp(-((x - .16) / .11) ** 2 - ((y - .48) / .14) ** 2))


def evaluate(design, centers, expected):
    check = Transfers(design)
    peano = check.coefficients('exact_nm2')
    taylor = check.coefficients('taylor_nm2')
    angle = np.arctan(design.slope) + np.deg2rad(ANGLE_DEG)
    slope_cap = DIFFERENTIAL_EXAMPLE_NM / np.ptp(design.ty)
    angular = float(-MU * (slope_cap / np.ptp(design.transverse_s)) * np.tan(angle))
    shape = (len(centers[0]), len(centers[1]))
    sharp = np.empty((*shape, 2))
    conservative = np.empty_like(sharp)
    prediction = np.empty(shape)
    height = analytical_height(X, Y)
    y = height + 4 * np.sin(3 * Y) + 2 * X * np.cos(5 * Y) + 9 * X ** 2 * np.cos(8 * Y)
    transverse = analytical_height(design.tx, design.ty)
    anchors = analytical_height(design.zx, design.zy)
    baseline = design.ty * slope_cap * np.array([-.5, .21, .5])
    test_readings = (y, transverse + baseline + np.array([2., -1., 3.]), anchors + 1. - .4 * design.zx)
    offsets = (transverse - design.transverse.read(height), anchors - design.anchors.read(height))
    for row, col, aperture in aperture_weights(*centers):
        b = reference_weights(design, aperture)
        sharp[row, col] = [np.sum(abs(w) * local) for w, local in zip(b, peano, strict=True)]
        conservative[row, col] = [np.sum(abs(w) * local) for w, local in zip(b, taylor, strict=True)]
        prediction[row, col] = sum(np.sum(w * eta) for w, eta in zip(b, offsets, strict=True)) + angular
        if (row,col) == (0,0):
            raster, t, z = check.saturating_surface(b, CURVATURE_EXAMPLE)
            extreme, _ = endpoints(design.estimate(raster,t + np.sign(angular) * baseline,z))
            attained = float((extreme - endpoints(raster)[0])[0,0,0])
    assert np.min(conservative - sharp) >= -TOL
    scenario = (sharp @ CURVATURE_EXAMPLE).reshape(expected.shape) + abs(angular)
    np.testing.assert_allclose(attained, scenario[0,0,0], rtol=0, atol=TOL)
    estimate, _ = endpoints(design.estimate(*test_readings))
    np.testing.assert_allclose(estimate - expected, prediction.reshape(expected.shape), rtol=0, atol=TOL)

    # Maximizing the Gaussian second derivative globally bounds each physical
    # coordinate derivative of the fixed analytic control, independent of scores.
    surface_bounds = np.array([2.2 * 4 ** 2 + 16 / .20 ** 2 + 4 / .11 ** 2,
                               2.2 * 2 ** 2 + 16 / .12 ** 2 + 4 / .14 ** 2]) / SCALE_NM ** 2
    radius = (sharp @ surface_bounds).reshape(expected.shape) + abs(angular)
    assert np.max(abs(estimate - expected) - radius) < TOL
    p95_intervals = np.stack((p95(estimate - radius), p95(estimate + radius)), axis=-1)
    assert np.all(p95_intervals[:,0] <= p95(expected)) and np.all(p95_intervals[:,1] >= p95(expected))
    return {'n_additional_samples':702, 'disjoint_nonzero_transfer_segments':check.distinct_physical_segments,
            'residual_angle_deg':float(np.rad2deg(angle)), 'angular_radius_at_1nm_span_nm':abs(angular),
            'sharp_transfer_constants_nm2_by_aperture':sharp.tolist(),
            'peak_transfer_radius_without_angle_nm':float(np.max(sharp @ CURVATURE_EXAMPLE)),
            'peak_sharp_example_radius_nm':float(scenario.max()),
            'peak_taylor_example_radius_nm':float(np.max(conservative @ CURVATURE_EXAMPLE) + abs(angular)),
            'corner_sharp_radius_nm':float(scenario[0,0,0]), 'corner_attained_nm':attained,
            'known_surface_directional_bounds_nm_inverse':surface_bounds.tolist(),
            'known_surface_error':error_scores(estimate, expected), 'known_surface_max_certified_bias_nm':float(radius.max()),
            'known_surface_conservative_p95_intervals_nm':p95_intervals.tolist(),
            'max_error_of_bias_decomposition_nm':max_abs(estimate - expected - prediction.reshape(expected.shape))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prior = checked_result(args.parent_run, PARENT_SHA)
    assert (args.parent_run/'review.md').is_file() and (args.parent_run/'archive_receipt.json').is_file()
    assert prior['fixed_apertures'] == 216 and prior['nominal_reference_skew_degrees'] == ANGLE_DEG
    centers = (np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST]), np.arange(COLS.start,COLS.stop))
    active = np.flatnonzero(exact_row_support(centers[0]).any(0))
    assert len(active)==232
    expected, _ = endpoints(analytical_height(X,Y))
    names = ('actual_orthogonal','original_fast_direction')
    outputs = {name:evaluate(Geometry(active,slope),centers,expected) for name,slope in zip(names,(-K,0.),strict=True)}
    orthogonal, nominal = [outputs[name] for name in names]
    crossing = (orthogonal['peak_transfer_radius_without_angle_nm'] - nominal['peak_transfer_radius_without_angle_nm']) / nominal['angular_radius_at_1nm_span_nm']
    assert abs(nominal['angular_radius_at_1nm_span_nm'] - prior['comparisons']['original_fast_direction']['conditional_slope_error_bound']['sharp_radius_nm']) < TOL
    protocol = Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    report = {'parent_result_sha256':PARENT_SHA, 'program_sha256':digest(Path(__file__)), 'protocol_sha256':digest(protocol),
              'inherited_source_archive_sha256':prior['inherited_source_archive_sha256'], 'fixed_apertures':216,
              'curvature_example_nm_inverse':CURVATURE_EXAMPLE.tolist(), 'contrast_example_height_nm':DIFFERENTIAL_EXAMPLE_NM,
              'crossing_differential_nm_signed':float(crossing), 'known_true_p95_nm':p95(expected).tolist(),
              'comparisons':outputs, 'new_real_measurements':0}
    temporary = args.output/'.results.tmp'
    temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.output/'results.json')


if __name__ == '__main__':
    main()
