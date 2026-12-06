"""Test the R62 sign ambiguity with curvature bounds over the whole raster."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linprog
from scipy.sparse import diags, csr_matrix, eye, hstack, kron, vstack

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import order_rank
from offgrid_curvature import Transfers, analytical_height
from p95_robust_transfer import actual_readings, concatenate, raw_influence
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM, affine_reference_baseline, raster_baseline, sampling_matrix
from quadratic_references import EPS, FAST, TRANSVERSE, Design
from reference_angle import Geometry, K, NORMAL, SCALE_NM, X, Y
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, p95
from verify_witness import RESULT_SHA as R62_SHA, analytic_caps


NATIVE_NM = NORMAL * SCALE_NM
SECOND_FOLD = slice(108, 216)
CURVE_SPAN_NM = 20.
OUTER_SECONDS = 40.
INNER_SECONDS = 120.
READ_MARGIN_NM = 2e-6
CERTIFICATION_PAD_NM = 1e-6


class FixedReadings:
    def __init__(self, parent):
        rows = np.concatenate([np.arange(sl.start, sl.stop) for sl in TEST])
        columns = np.arange(COLS.start, COLS.stop)
        active = np.flatnonzero(exact_row_support(rows).any(axis=0))
        self.geometry = g = Geometry(active, -K)
        origin = Design(TRANSVERSE, (active[0], active[-1]), FAST, active)
        self.base = analytical_height(X, Y).ravel()
        self.caps = np.array(parent['curvature_limit_nm_inverse'])
        self.base_caps = analytic_caps()
        clean, self.base_transfer_error, truth = actual_readings(g)
        self.truth = truth.ravel()
        _, _, first = next(aperture_weights(rows[:1], columns[:1]))
        stress = tuple(EPS[j] * np.sign(w) for j, w in enumerate(origin.weights(first)))
        self.error = concatenate(stress)
        self.raw_caps = np.repeat(EPS, [N*N, g.ty.size, g.zy.size])
        offsets = [value + error for value, error in zip(clean, stress, strict=True)]
        self.center = endpoints(g.estimate(*offsets))[0].ravel()
        peano = Transfers(g).coefficients('exact_nm2')
        self.transfer_caps = np.r_[self.caps[0] * peano[0].ravel(), self.caps[1] * peano[1].ravel()]
        read_radius = self.raw_caps + np.r_[np.zeros(N*N), self.transfer_caps]
        weights, box_bounds = [], []
        for _, _, weight in aperture_weights(rows, columns):
            weights.append(csr_matrix(weight.ravel()))
            box_bounds.append(np.abs(raw_influence(g, weight)) @ read_radius)
        self.aperture = vstack(weights, format='csr')
        self.box_lower = self.center - box_bounds - CERTIFICATION_PAD_NM
        self.reference = vstack([sampling_matrix(g.transverse), sampling_matrix(g.anchors)], format='csr')
        self.raster_drift = raster_baseline()
        self.reference_drift = affine_reference_baseline(g)
        assert g.ty.size + g.zy.size == parent['additional_height_reads'] == 702
        assert self.aperture.shape == (216, N*N)
        np.testing.assert_allclose(self.aperture @ self.base, self.truth, atol=TOL, rtol=0)
        for plane in (np.ones((N, N)), np.broadcast_to(X, (N, N)), np.broadcast_to(Y, (N, N))):
            assert np.max(abs(self.aperture @ plane.ravel())) < TOL


def variable_caps(readings):
    """Safe bounds for error and calibration variables after removing one plane."""
    g = readings.geometry
    span = np.ptp(NATIVE_NM)
    interpolation_cap = float((readings.caps + readings.base_caps).sum() * span**2 / 8.)
    step = (len(g.active) - 1) // 2
    separation = g.ty[step, 0] - g.ty[0, 0]
    assert g.ty[2*step, 0] - g.ty[step, 0] == separation
    mixed_response = 2 * K * separation**2
    xy = g.tx[[0, step, 2*step], 0] * g.ty[[0, step, 2*step], 0]
    np.testing.assert_allclose(np.diff(xy, n=2), [mixed_response], atol=TOL, rtol=0)
    mixed_cap = (4 * interpolation_cap + 8 * EPS[1]) / abs(mixed_response)
    height_cap = interpolation_cap + mixed_cap * max(abs(NORMAL))**2
    image = np.polynomial.polynomial.polyvander(NORMAL[[0, N//2, -1]], 2)
    image_caps = np.abs(np.linalg.inv(image)).sum(axis=1) * (height_cap + 2 * EPS[0])
    reference_caps = []
    for coordinates, cap in [(v, EPS[1]) for v in g.ty.T] + [(v, EPS[2]) for v in g.zx]:
        endpoints = coordinates[[0, -1]]
        design = np.c_[np.ones(2), endpoints]
        reference_caps.extend(np.abs(np.linalg.inv(design)).sum(axis=1) * (height_cap + 2 * cap))
    caps = np.r_[np.full(N*N, EPS[0]), np.tile(image_caps, N), reference_caps]
    return caps, {'interpolation_cap_nm': interpolation_cap, 'mixed_term_cap_nm': float(mixed_cap),
                  'height_change_cap_nm_after_plane_gauge': float(height_cap),
                  'skew_line_bilinear_response': float(mixed_response)}


def second_difference(n):
    return diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n), format='csr')


def outer_constraints(readings):
    d = second_difference(N)
    finite = vstack([kron(eye(N), d), kron(d, eye(N))], format='csr')
    alignment = -hstack([eye(N*N), readings.raster_drift, csr_matrix((N*N, 10))], format='csr')
    height_offset = readings.base + readings.error[:N*N]
    curvature_rows = finite @ alignment
    curvature_offset = finite @ height_offset
    curvature_rhs = np.repeat(readings.caps * PITCH_NM**2, N*(N-2))
    reference_map = readings.reference @ alignment + hstack([
        csr_matrix((readings.reference.shape[0], N*N + 3*N)), readings.reference_drift], format='csr')
    reference_offset = (readings.reference @ readings.error[:N*N]
                        - readings.error[N*N:] - readings.base_transfer_error[N*N:])
    reference_rhs = readings.raw_caps[N*N:] + readings.transfer_caps
    A = vstack([reference_map, -reference_map, curvature_rows, -curvature_rows], format='csr')
    b = np.r_[reference_rhs - reference_offset, reference_rhs + reference_offset,
              curvature_rhs - curvature_offset, curvature_rhs + curvature_offset]
    b += 1e-10
    caps, gauge = variable_caps(readings)
    known = np.r_[readings.error[:N*N], np.zeros(3*N+10)]
    assert np.max(A @ known - b) < TOL
    return alignment, height_offset, A, b, caps, gauge


class DualReplay:
    def __init__(self, A, b, caps):
        self.transpose = A.T.tocsr()
        self.absolute = abs(self.transpose)
        self.row_lengths = np.diff(self.transpose.indptr)
        self.b = b
        self.caps = caps

    def lower(self, c, multipliers):
        slopes = np.minimum(multipliers, 0.)
        r = c - self.transpose @ slopes
        remainder = float(np.abs(r) @ self.caps)
        dual_value = float(self.b @ slopes)
        eps = np.finfo(float).eps
        # A dot product takes at most two operations per term plus subtraction.
        roundoff = (eps * (2 * self.row_lengths + 4)
                    * (np.abs(c) + self.absolute @ abs(slopes))) @ self.caps
        dual_roundoff = eps * (2 * len(slopes) + 4) * (abs(self.b) @ abs(slopes))
        subtract_roundoff = eps * (2 * len(r) + 4) * remainder
        penalty = float(roundoff + dual_roundoff + subtract_roundoff + CERTIFICATION_PAD_NM)
        return dual_value - remainder - penalty, {
            'dual_rhs_nm': dual_value, 'stationarity_residual_box_loss_nm': remainder,
            'outward_rounding_and_pad_nm': penalty,
        }


def save_progress(output, activity, detail):
    atomic_json(output / 'checkpoint.json', {'activity': activity, **detail})


def evaluate_outer(readings, inherited, output):
    alignment, offset, A, b, caps, gauge = outer_constraints(readings)
    replayer = DualReplay(A, b, caps)
    limits = np.c_[-caps, caps]
    ranks, weights = order_rank(108)
    chosen = np.argsort(-readings.box_lower[SECOND_FOLD], kind='stable')[:max(ranks)]
    records = []
    for row in chosen:
        w = readings.aperture[108+row]
        c = (w @ alignment).toarray().ravel()
        constant = float((w @ offset)[0])
        old_lower = float(readings.box_lower[108+row])
        result = linprog(c, A_ub=A, b_ub=b, bounds=limits, method='highs-ipm',
                         options={'time_limit': OUTER_SECONDS})
        proof = None
        new_lower = old_lower
        dual = result.ineqlin.marginals
        if dual is not None and np.all(np.isfinite(dual)):
            value, quality = replayer.lower(c, dual)
            valid_lower = constant + value
            assert valid_lower <= readings.truth[108+row] + TOL
            if valid_lower > new_lower:
                new_lower = valid_lower
                used = np.flatnonzero(dual < 0.)
                certificate = output / f'outer-aperture-{row:03d}.npz'
                np.savez_compressed(certificate, inequalities=used, dual=dual[used])
                proof = {'name': certificate.name, 'sha256': digest(certificate), **quality}
        records.append({'aperture_index': int(row), 'old_lower_nm': old_lower, 'lower_nm': new_lower,
                        'solver_status': int(result.status), 'solver_message': result.message, 'proof': proof})
        print(f'Outer aperture {row}: {new_lower:.9f} nm (solver {result.status})', flush=True)
        save_progress(output, 'global_outer_lower', {'apertures': records})
    sorted_lowers = np.sort([x['lower_nm'] for x in records])[::-1]
    lower = float(sorted_lowers[ranks-1] @ weights)
    return {'curvature_inequalities': int(4*N*(N-2)), 'lp_shape': list(A.shape),
            'gauge': gauge, 'apertures': records, 'seven_aperture_bound_nm': lower,
            'covered_intersection_nm': [max(inherited[0], lower), inherited[1]]}


def derivative_step(knots, degree):
    scales = degree / (knots[degree+1:-1] - knots[1:-degree-1])
    matrix = diags([-scales, scales], [0, 1], shape=(len(scales), len(scales)+1), format='csr')
    return matrix, knots[1:-1]


def paired_basis(x, y, knots):
    nx = csr_matrix(BSpline.design_matrix(x, knots, 3))
    ny = csr_matrix(BSpline.design_matrix(y, knots, 3))
    ix, iy = nx.indices.reshape(-1, 4), ny.indices.reshape(-1, 4)
    bx, by = nx.data.reshape(-1, 4), ny.data.reshape(-1, 4)
    indices = ny.shape[1] * iy[..., :, None] + ix[..., None, :]
    values = by[..., :, None] * bx[..., None, :]
    return csr_matrix((values.ravel(), (np.repeat(np.arange(len(x)), 16), indices.ravel())),
                      shape=(len(x), nx.shape[1] * ny.shape[1]))


def gaussian_peak(interval, location, width, derivative):
    left, right = (interval - location) / width
    if derivative == 0:
        return np.exp(-np.maximum(np.maximum(left, -right), 0.)**2)
    def magnitude(u):
        return np.abs(4*u**2-2) * np.exp(-u**2) / width**2
    peak = np.maximum(magnitude(left), magnitude(right))
    critical = np.array([-np.sqrt(1.5), 0., np.sqrt(1.5)])[:, None]
    contained = (left <= critical) & (critical <= right)
    return np.maximum(peak, np.max(np.where(contained, magnitude(critical), 0.), axis=0))


def base_envelope(x_support, y_support, axis, overall_cap):
    envelope = np.full((y_support.shape[1], x_support.shape[1]), 2.2 * [16, 4][axis])
    for mass, x, y, dx, dy in ((8., -.19, -.47, .20, .12), (2., .16, .48, .11, .14)):
        left = gaussian_peak(x_support, x, dx, 2 if axis == 0 else 0)
        right = gaussian_peak(y_support, y, dy, 2 if axis == 1 else 0)
        envelope += mass * np.outer(right, left)
    return np.minimum(envelope.ravel() / SCALE_NM**2, overall_cap)


class SplineDesign:
    def __init__(self, readings):
        n_spans = int(np.ceil(np.ptp(NATIVE_NM) / CURVE_SPAN_NM))
        self.knots = knots = np.r_[np.repeat(NATIVE_NM[0], 3),
                                   np.linspace(*NATIVE_NM[[0, -1]], n_spans+1),
                                   np.repeat(NATIVE_NM[-1], 3)]
        d1, t1 = derivative_step(knots, 3)
        d2, t2 = derivative_step(t1, 2)
        d2 = d2 @ d1
        self.count = d2.shape[1]
        base_matrix = csr_matrix(BSpline.design_matrix(NATIVE_NM, knots, 3))
        self.native = kron(base_matrix, base_matrix, format='csr')
        g = readings.geometry
        self.reference = paired_basis(SCALE_NM * concatenate((g.tx, g.zx)),
                                      SCALE_NM * concatenate((g.ty, g.zy)), knots)
        self.curvature = vstack([kron(eye(self.count), d2), kron(d2, eye(self.count))], format='csr')
        support3 = np.stack([knots[:-4], knots[4:]]) / SCALE_NM
        support1 = np.stack([t2[:-2], t2[2:]]) / SCALE_NM
        env_x = base_envelope(support1, support3, 0, readings.base_caps[0])
        env_y = base_envelope(support3, support1, 1, readings.base_caps[1])
        self.base_envelope = np.r_[env_x, env_y]
        self.cap = np.repeat(readings.caps, [len(env_x), len(env_y)])
        assert np.all(self.base_envelope < self.cap)
        self.divider = len(env_x)
        coefficients = np.sin(np.arange(self.count))
        compared = np.linspace(*NATIVE_NM[[0, -1]], 11)
        by_formula = BSpline(t2, d2 @ coefficients, 1)(compared)
        by_scipy = BSpline(knots, coefficients, 3).derivative(2)(compared)
        self.derivative_check = float(np.max(abs(by_formula - by_scipy)))
        assert self.derivative_check < TOL


def evaluate_inner(readings, spline, local_witness, output):
    with np.load(local_witness, allow_pickle=False) as saved:
        previous_full = endpoints((readings.base + saved['delta_grid_nm'].ravel()).reshape(N, N))[0]
        np.testing.assert_allclose(p95(previous_full), saved['p95_nm'], atol=TOL, rtol=0)
    ranks, weights = order_rank(108)
    order = np.argsort(-previous_full[1].ravel(), kind='stable')
    groups = [order[rank-1:] for rank in ranks]
    membership = np.concatenate(groups)
    selector = np.repeat(np.arange(2), [len(gr) for gr in groups])
    q_rows = csr_matrix((-np.ones(len(membership)), (np.arange(len(membership)), selector)),
                        shape=(len(membership), 2))
    targets = hstack([readings.aperture[108+membership] @ spline.native,
                      csr_matrix((len(membership), 3*N+10)), q_rows], format='csr')
    native = hstack([spline.native, readings.raster_drift, csr_matrix((N*N, 10))], format='csr')
    ref = hstack([spline.reference, csr_matrix((702, 3*N)), readings.reference_drift], format='csr')
    raw = vstack([native, ref], format='csr')
    derivatives = hstack([spline.curvature, csr_matrix((spline.curvature.shape[0], 3*N+10))], format='csr')
    constraints = vstack([raw, -raw, derivatives, -derivatives], format='csr')
    A = vstack([hstack([constraints, csr_matrix((constraints.shape[0], 2))]), targets], format='csr')
    d_cap = spline.cap - spline.base_envelope - READ_MARGIN_NM / PITCH_NM**2
    e_cap = readings.raw_caps - READ_MARGIN_NM
    b = np.r_[e_cap + readings.error, e_cap - readings.error, d_cap, d_cap,
              -readings.truth[108+membership]]
    begin = time.monotonic()
    result = linprog(np.r_[np.zeros(raw.shape[1]), weights], A_ub=A, b_ub=b,
                     bounds=(None, None), method='highs', options={'time_limit': INNER_SECONDS})
    candidate = np.zeros(raw.shape[1]) if result.x is None else result.x[:-2]
    coefficients = candidate[:spline.count**2]
    error = np.abs(readings.error - raw @ candidate)
    curvature = np.abs(spline.curvature @ coefficients) + spline.base_envelope
    assert np.all(error <= readings.raw_caps + TOL) and np.all(curvature <= spline.cap + TOL)
    height = readings.base + spline.native @ coefficients
    full = endpoints(height.reshape(N, N))[0]
    np.testing.assert_allclose(full.ravel(), readings.aperture @ height, atol=TOL, rtol=0)
    quantiles = p95(full)
    negative = bool(quantiles[1] < -TOL and np.all(error <= readings.raw_caps) and np.all(curvature <= spline.cap))
    quality = {'p95_nm': quantiles.tolist(), 'analytic_fallback': result.x is None,
               'verified_nonpositive_second_fold': negative, 'solver_status': int(result.status),
               'solver_message': result.message, 'seconds': time.monotonic() - begin,
               'spline_basis_width': spline.count, 'lp_shape': list(A.shape),
               'derivative_basis_replay_nm_inverse': spline.derivative_check,
               'max_readout_error_nm': [float(v.max()) for v in np.split(error, [N*N, N*N+696])],
               'max_curvature_bound_nm_inverse': [float(v.max()) for v in np.split(curvature, [spline.divider])],
               'fixed_groups': [grp.tolist() for grp in groups],
               'epigraph_value_nm': None if result.x is None else float(result.fun)}
    path = output / 'global-surface.npz'
    np.savez_compressed(path, knots_nm=spline.knots, coefficients_nm=coefficients,
                        raster_baseline=candidate[spline.count**2:-10], reference_baseline=candidate[-10:],
                        p95_nm=quantiles)
    return {**quality, 'witness_file': path.name, 'witness_sha256': digest(path)}


def small_controls():
    line = np.arange(4.) * 2.
    cap = .04
    saturated = second_difference(4) @ (cap * line**2 / 2.)
    np.testing.assert_allclose(saturated, np.full(2, cap * 2.**2), atol=TOL, rtol=0)
    replay = DualReplay(csr_matrix([[1.], [-1.]]), np.array([1., -.2]), np.array([2.]))
    lower, _ = replay.lower(np.array([1.]), np.array([0., -1.]))
    assert 0.19999 < lower < .2
    return {'quadratic_second_difference_nm': saturated.tolist(), 'one_variable_lp_lower': lower}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    parent = checked_result(args.parent, R62_SHA)
    archive = json.loads((args.parent / 'archive_receipt.json').read_text())
    assert archive['results_sha256'] == R62_SHA and archive['new_real_measurements'] == 0
    second = parent['folds'][1]
    witness_file = args.parent / second['witness_file']
    assert digest(witness_file) == second['witness_sha256'] and second['nonpositive_physical_witness']
    protocol = Path(__file__).with_name('protocol.md')
    (args.output / 'protocol.md').write_bytes(protocol.read_bytes())
    controls = small_controls()
    readings = FixedReadings(parent)
    spline = SplineDesign(readings)
    save_progress(args.output, 'global_spline', {'controls': controls})
    inner = evaluate_inner(readings, spline, witness_file, args.output)
    print(f"Global spline P95 by fold: {inner['p95_nm']}", flush=True)
    save_progress(args.output, 'global_outer', {'inner': inner})
    outer = evaluate_outer(readings, second['r61_cover_nm'], args.output)
    positive = outer['covered_intersection_nm'][0] > TOL
    opposite = inner['verified_nonpositive_second_fold']
    if positive and opposite:
        raise ArithmeticError('Independent global certificates disagree')
    decision = 'opposite_sign_global_witness' if opposite else 'second_fold_positive_globally' if positive else 'unresolved'
    report = {'parent_result_sha256': R62_SHA, 'parent_witness_sha256': second['witness_sha256'],
              'inherited_source_archive_sha256': parent['inherited_source_archive_sha256'],
              'program_sha256': digest(Path(__file__)), 'protocol_sha256': digest(protocol),
              'theory_sha256': digest(protocol.with_name('theory.md')), 'new_real_measurements': 0,
              'original_error_box_nm': EPS.tolist(), 'global_curvature_cap_nm_inverse': readings.caps.tolist(),
              'additional_height_reads': 702, 'fixed_apertures': 216,
              'local_R62_witness_nm_by_fold': [second['same_surface_other_fold_nm'], second['physical_p95_checked_nm']],
              'analytic_truth_p95_nm': p95(readings.truth.reshape(2, 4, -1)).tolist(),
              'fold_1_inherited_cover_nm': parent['folds'][0]['r61_cover_nm'],
              'fold_2_inherited_cover_nm': second['r61_cover_nm'], 'numerical_controls': controls,
              'inner': inner, 'outer': outer, 'decision': decision, 'seconds': time.monotonic() - start}
    atomic_json(args.output / 'results.json', report)


if __name__ == '__main__':
    main()
