"""Check the angular ambiguity and three-point observation on known AFM surfaces."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import map_coordinates


PITCH_NM = 5000 / 256
RADII_NM = (60, 90, 140)
CURVATURE_PER_NM = 0.001


def grid(size, angle_deg):
    alpha = np.deg2rad(angle_deg)
    cosine = 0.0 if angle_deg == 90 else np.cos(alpha)
    sine = np.sin(alpha)
    transform = np.array([[1, cosine], [0, sine]])
    centers = (np.arange(size) - size // 2) * PITCH_NM
    t, s = np.meshgrid(centers, centers, indexing="ij")
    x = s + cosine * t
    y = sine * t
    # The rotations of the two unit scan vectors are (0, 1) and (-sin, cos).
    q = y * (-sine * x + cosine * y)
    return transform, x, y, q


def aperture(x, y, remove_diagonal_pair=False):
    a, b, d = RADII_NM
    distance = np.hypot(x, y)
    disk = distance <= a
    ring = (distance >= b) & (distance <= d)
    if remove_diagonal_pair:
        mid = x.shape[0] // 2
        ring[mid - 5, mid - 5] = ring[mid + 5, mid + 5] = False
    weights = ring / ring.sum() - disk / disk.sum()
    return weights, int(disk.sum()), int(ring.sum())


def line_residual(values, axis):
    scans = np.moveaxis(values, axis, -1)
    positions = np.arange(scans.shape[-1]) - (scans.shape[-1] - 1) / 2
    slopes = (scans @ positions) / (positions @ positions)
    detrended = scans - scans.mean(axis=-1, keepdims=True) - slopes[..., None] * positions
    return np.moveaxis(detrended, -1, axis)


def visible_surface(scan1, scan2, sigmas=(1.0, 1.0)):
    both1 = line_residual(scan1, 0)
    both2 = line_residual(scan2, 1)
    var1, var2 = np.square(sigmas)
    shared = (var2 * both1 + var1 * both2) / (var1 + var2)
    return (scan1 - both1) + (scan2 - both2) + shared


def three_points(values, diagonal=True):
    n = values.shape[0] // 2
    k = 4
    dk = -k if diagonal else 0
    return float(values[n + dk, n + k] + values[n - dk, n - k] - 2 * values[n, n])


def radius_moment():
    a, b, d = RADII_NM
    return (b**2 + d**2 - a**2) / 4


def ring_integral(sample):
    """Use uniform area in each region via Gauss-Legendre integration of radius squared."""
    a, b, d = RADII_NM
    radial, weight = leggauss(40)
    angles = 2 * np.pi * np.arange(160) / 160
    means = []
    for low, high in ((0, a), (b, d)):
        radius = np.sqrt((high**2 + low**2 + radial * (high**2 - low**2)) / 2)
        x = radius[:, None] * np.cos(angles)[None, :]
        y = radius[:, None] * np.sin(angles)[None, :]
        means.append(float((weight / 2) @ np.mean(sample(x, y), axis=1)))
    return means[1] - means[0]


def interpolate_ring(nodal, transform):
    inverse = np.linalg.inv(transform)
    center = nodal.shape[0] // 2

    def sample(x, y):
        s = inverse[0, 0] * x + inverse[0, 1] * y
        t = inverse[1, 0] * x + inverse[1, 1] * y
        return map_coordinates(nodal, (t / PITCH_NM + center, s / PITCH_NM + center), order=1)

    return sample


def first_membership_boundary():
    coordinates = np.arange(-32, 33) * PITCH_NM
    s, t = np.meshgrid(coordinates, coordinates)
    cross = 2*s*t
    mask = cross != 0
    radial = s*s + t*t
    candidates = np.stack([(edge**2 - radial[mask]) / cross[mask] for edge in RADII_NM])
    which, entry = np.unravel_index(abs(candidates).argmin(), candidates.shape)
    return {
        "radius_boundary_nm": RADII_NM[which],
        "smallest_abs_cosine_at_mask_boundary": float(abs(candidates[which, entry])),
        "deviation_from_90_deg_at_first_mask_boundary": float(np.rad2deg(np.arcsin(abs(candidates[which, entry])))),
        "one_crossing_pixel_index": [float(s[mask][entry] / PITCH_NM), float(t[mask][entry] / PITCH_NM)],
    }


def projected_scans(z, x, y):
    first = z + 5 * np.cos(y / 170) + (x / 440) * np.sin(y / 180)
    # x and y are physical affine forms along the second scan direction.
    # A separately varying strip is keyed to the oblique grid's column instead.
    columns = np.arange(z.shape[1])[None, :]
    rows = np.arange(z.shape[0])[:, None]
    second = z - 3 * np.sin(columns / 8) + (rows / 90) * np.cos(columns / 9)
    return line_residual(first, 1), line_residual(second, 0)


def known_case(angle, removed=False):
    transform, x, y, q = grid(65, angle)
    cosine = transform[0, 1]
    n2 = np.array([-transform[1, 1], cosine])
    weight, disk, ring = aperture(x, y, removed)
    z = -11 * np.exp(-((x - 34) / 90)**2 - ((y + 26) / 58)**2) + x / 180 - y / 110
    lam = CURVATURE_PER_NM / (1 + abs(cosine))
    shifted = z + lam * q
    obs = projected_scans(z, x, y)
    alt = projected_scans(shifted, x, y)
    diff_obs = max(float(np.max(abs(a - b))) for a, b in zip(obs, alt, strict=True))
    representative = visible_surface(*alt)
    truth = float(np.sum(weight * shifted))
    zero_gauge = float(np.sum(weight * representative))
    q_moment = float(np.sum(weight * q))
    moment = np.array([[np.sum(weight * x * x), np.sum(weight * x * y)],
                       [np.sum(weight * x * y), np.sum(weight * y * y)]])
    anchor_response = three_points(q)
    rho = q_moment / anchor_response
    anchored = zero_gauge + rho * (three_points(shifted) - three_points(representative))
    noisy_anchor_error = 0.25
    known_continuous_moment = radius_moment() * cosine
    measured_continuous_moment = ring_integral(lambda u, v: v * (n2[0] * u + n2[1] * v))
    same_axis = three_points(q, diagonal=False)
    physical_hessian = np.outer([0, 1], n2) + np.outer(n2, [0, 1])
    assert abs(np.linalg.norm(lam * physical_hessian, ord=2) - CURVATURE_PER_NM) < 1e-12
    extremes = projected_scans(lam*q, x, y), projected_scans(-lam*q, x, y)
    assert all(np.max(abs(a-b)) < 1e-11 for a, b in zip(*extremes, strict=True))
    assert diff_obs < 1e-11 and abs(anchored - truth) < 1e-11 and abs(same_axis) < 1e-9
    assert abs(float(np.sum(weight * (shifted - z))) - lam * q_moment) < 1e-11
    assert abs(measured_continuous_moment - known_continuous_moment) < 1e-9
    assert abs(q_moment - np.array([0, 1]) @ moment @ n2) < 1e-9
    mid = len(x) // 2
    r = np.hypot(x[mid-4, mid+4], y[mid-4, mid+4])
    expected_anchor = r**2 * (1 + abs(cosine))
    assert abs(abs(anchor_response) - expected_anchor) < 1e-9
    original_integral = ring_integral(interpolate_ring(z, transform))
    shifted_integral = ring_integral(interpolate_ring(shifted, transform))
    assert abs(shifted_integral - original_integral - lam*known_continuous_moment) < 1e-9
    return {
        "angle_deg": angle, "missing_antipodal_pixels": removed, "disk_pixels": disk, "annulus_pixels": ring,
        "pixel_moments_nm_nm2": {
            "first": [float(np.sum(weight * x)), float(np.sum(weight * y))], "second": moment.tolist(),
        },
        "continuous_quadratic_moment_nm2": known_continuous_moment, "discrete_quadratic_moment_nm2": q_moment,
        "max_two_scan_difference_nm": diff_obs, "discrete_depth_change_nm": lam * q_moment,
        "bilinear_continuous_ring_depth_change_nm": shifted_integral - original_integral,
        "nominal_gauge_omitted_depth_error_nm": zero_gauge - truth, "anchored_depth_error_nm": anchored - truth,
        "axis_anchor_response_nm2": same_axis,
        "optimal_anchor_abs_response_nm2": abs(anchor_response), "anchor_effect_on_depth": rho,
        "declared_anchor_error_nm": noisy_anchor_error, "propagated_anchor_error_nm": rho * noisy_anchor_error,
        "sharp_continuous_diameter_nm": 2 * lam * abs(known_continuous_moment),
    }


def known_sampling():
    transform, x, y, _ = grid(65, 85)
    quadratic = lambda a, b: CURVATURE_PER_NM * (a*a + b*b) / 2
    nodal = quadratic(x, y)
    interpolate = interpolate_ring(nodal, transform)

    mesh = np.linspace(-145, 145, 271)
    a, b = np.meshgrid(mesh, mesh, indexing="ij")
    point_max = float(np.max(abs(interpolate(a, b) - quadratic(a, b))))
    point_bound = CURVATURE_PER_NM * (2 * PITCH_NM**2) / 8
    target_error = ring_integral(interpolate) - ring_integral(quadratic)
    assert point_max <= point_bound + 1e-10 and abs(target_error) <= 2 * point_bound + 1e-10
    bump_center = transform @ np.array([PITCH_NM / 2, PITCH_NM / 2])
    radius = PITCH_NM / 8
    node_distance = np.hypot(x - bump_center[0], y - bump_center[1]).min()
    assert node_distance > radius and np.linalg.norm(bump_center) + radius < RADII_NM[0]
    # The C2 bump is (1-r^2/radius^2)^3 nm inside its support and zero outside.
    return {
        "maximum_point_error_nm": point_max, "point_interpolation_bound_nm": point_bound,
        "continuous_depth_interpolation_error_nm": target_error, "target_interpolation_bound_nm": 2 * point_bound,
        "unseen_bump_sample_max_nm": 0.0, "unseen_bump_analytic_depth_nm": -radius**2/(4*RADII_NM[0]**2),
    }


def bow_removal_counterexamples():
    _, x, y, _ = grid(65, 90)
    depth_scale = CURVATURE_PER_NM / (1 + np.sqrt(2))
    mixed = x*y + y*y
    candidate = depth_scale * mixed
    first = line_residual(candidate, 1)
    columns = np.linspace(-1, 1, len(x))
    basis, _ = np.linalg.qr(np.vander(columns, 3, increasing=True))
    second = candidate - basis @ (basis.T @ candidate)
    assert max(np.max(abs(first)), np.max(abs(second)), abs(three_points(candidate))) < 1e-10
    expected_mixed = depth_scale * radius_moment()
    numerical = ring_integral(lambda u, v: depth_scale * (u*v + v*v))
    assert abs(numerical - expected_mixed) < 1e-10
    # In the mixed case an independent, affine-only y-line anchor sees t^2.
    r0 = 4 * PITCH_NM
    shifted_y_reading = depth_scale * 2 * r0**2
    recovered = radius_moment() / (2*r0**2) * shifted_y_reading
    assert abs(recovered - numerical) < 1e-10

    a, b, d = RADII_NM
    mixed_fourth = (d**4 + d**2 * b**2 + b**4 - a**4) / 24
    anchor_radius = np.sqrt(2 * mixed_fourth / radius_moment())
    u = anchor_radius / np.sqrt(2)
    errors = []
    for i in range(3):
        for j in range(3):
            poly = lambda s, t: (s/d)**i * (t/d)**j
            data_constraint = (poly(u, u) + poly(-u, -u) + poly(u, -u) + poly(-u, u) - 4*poly(0, 0))
            recovered_target = radius_moment() / (2*anchor_radius**2) * data_constraint
            errors.append(abs(recovered_target - ring_integral(poly)))
    assert max(errors) < 1e-10
    return {
        "modelled_bow_order_is_not_verified_from_flt_label": True,
        "affine_quadratic_null_dimension": 6, "two_quadratic_null_dimension": 9,
        "mixed_orthogonal_max_projected_readout_nm": float(max(np.max(abs(first)), np.max(abs(second)))),
        "mixed_orthogonal_hidden_continuous_depth_nm": numerical,
        "diagonal_anchor_response_to_mixed_witness_nm": three_points(candidate),
        "raw_affine_y_anchor_recovered_depth_nm": float(recovered),
        "two_diagonal_affine_anchor_radius_nm": float(anchor_radius),
        "two_diagonal_max_nondimensional_polynomial_moment_error": max(errors),
    }


def same_budget_least_squares():
    size = 17
    _, x, y, q = grid(size, 85)
    weight, _, _ = aperture(x, y)
    z = np.cos(x / 62) * np.sin(y / 100) + q * CURVATURE_PER_NM / 2
    scan1, scan2 = projected_scans(z, x, y)
    sigmas = (.2, .25)
    a_sigma = .3
    scan1 += line_residual(.16 * np.sin((2 * x - y) / 41), 1)
    scan2 += line_residual(.21 * np.cos((x + 3 * y) / 61), 0)
    reading = three_points(z) + .25
    h0 = visible_surface(scan1, scan2, sigmas)
    rho = float(np.sum(weight * q)) / three_points(q)
    target = float(np.sum(weight * h0) + rho * (reading - three_points(h0)))
    basis = np.eye(size**2).reshape(size**2, size, size)
    design = np.vstack([
        line_residual(basis, -1).reshape(size**2, size**2).T / sigmas[0],
        line_residual(basis, -2).reshape(size**2, size**2).T / sigmas[1],
        np.array([three_points(g) for g in basis])[None, :] / a_sigma,
    ])
    read = np.r_[scan1.ravel()/sigmas[0], scan2.ravel()/sigmas[1], reading/a_sigma]
    surface, _, rank, _ = np.linalg.lstsq(design, read, rcond=None)
    full_target = float(weight.ravel() @ surface)
    assert int(rank) == size**2 - 3 and abs(target - full_target) < 1e-10
    return {"direct_target_nm": target, "full_least_squares_target_nm": full_target,
            "absolute_difference_nm": abs(target-full_target), "remaining_nuisance_dimension": size**2-int(rank)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    output = p.parse_args().result
    cases = [known_case(alpha) for alpha in (90, 89.5, 85, 75)]
    cases.append(known_case(90, removed=True))
    first_change = first_membership_boundary()
    nominal = aperture(*grid(65, 90)[1:3])[0]
    almost = aperture(*grid(65, 89.5)[1:3])[0]
    assert first_change["deviation_from_90_deg_at_first_mask_boundary"] > .5
    assert np.array_equal(nominal, almost)
    assert abs(cases[1]["discrete_quadratic_moment_nm2"]) < 1e-10
    assert abs(cases[1]["bilinear_continuous_ring_depth_change_nm"]) > 0
    assert abs(cases[-1]["discrete_quadratic_moment_nm2"]) > 1
    result = {
        "angle_examples_are_synthetic": True, "continuous_aperture_moment_nm2": radius_moment(),
        "grid_pitch_nm": PITCH_NM, "curvature_bound_scenario_per_nm": CURVATURE_PER_NM,
        "geometry": cases, "first_membership_boundary": first_change,
        "sampling": known_sampling(), "same_budget_check": same_budget_least_squares(),
        "conditional_bow_removal_model": bow_removal_counterexamples(),
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
