"""Combine certified off-grid transfer and readout errors for the fixed R39 P95."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import (CUTOFF, RANK_PADDING, SIDE_SECONDS, SOLVER_MARGIN, order_rank,
                       pair_constraints, rank_values, shift_observations, solve_rank)
from offgrid_curvature import Transfers, X, Y, analytical_height, reference_weights
from p95_support_cuts import atomic_json
from quadratic_references import EPS, FAST, TRANSVERSE, Design
from reference_angle import ANGLE_DEG, Geometry, K, SCALE_NM
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, max_abs, p95


PARENT_SHA = '7f88f913d6bd80da9d00e5b0f21e8c2d849813e8f6ecc0cfb51513fedf0c8b96'
CURVATURE_SHA = 'a2a8d9ed710519cb0ae55dd05ad9a9d5fa6ed8b0191b2c0e5e09aba627b63f07'


def concatenate(parts):
    return np.concatenate([r.ravel() for r in parts])


def subtract_sampling_adjoint(native, stencil, weights):
    y, x = np.broadcast_arrays(stencil.iy[..., :, None], stencil.ix[..., None, :])
    height = weights[..., None, None] * stencil.wy[..., :, None] * stencil.wx[..., None, :]
    np.add.at(native, (y.ravel(), x.ravel()), -height.ravel())


def raw_influence(geometry, aperture):
    transverse, anchors = reference_weights(geometry, aperture)
    image = aperture.copy()
    subtract_sampling_adjoint(image, geometry.transverse, transverse)
    subtract_sampling_adjoint(image, geometry.anchors, anchors)
    return concatenate((image, transverse, anchors))


def known_directional_bounds():
    return np.array([2.2 * 4**2 + 16 / .20**2 + 4 / .11**2,
                     2.2 * 2**2 + 16 / .12**2 + 4 / .14**2]) / SCALE_NM**2


def actual_readings(geometry):
    surface = analytical_height(X, Y)
    raster = surface + 4 * np.sin(3 * Y) + 2 * X * np.cos(5 * Y) + 9 * X**2 * np.cos(8 * Y)
    t = analytical_height(geometry.tx, geometry.ty)
    z = analytical_height(geometry.zx, geometry.zy)
    slope = np.array([-.5, .21, .5]) / np.ptp(geometry.ty)
    observations = (raster, t + np.array([2., -1., 3.]) + geometry.ty * slope, z + 1. - .4 * geometry.zx)
    eta = concatenate((np.zeros_like(surface), t - geometry.transverse.read(surface), z - geometry.anchors.read(surface)))
    return observations, eta, endpoints(surface)[0]


def combine_control():
    response = np.array([[1., 1.], [1., -1.]])
    noise = np.array([2., 1.]); transfer = np.array([0., 3.]); direction = np.ones(2)
    linear = response.T @ direction
    merged = np.abs(linear) @ (noise + transfer)
    split = np.abs(linear) @ noise + np.sum(abs(direction)) * np.max(np.abs(response) @ transfer)
    assert merged == 4 and split == 10
    actual = (response * (noise + transfer)) @ np.sign(linear)
    assert direction @ actual == merged
    return {'shared_cancellation_support':float(merged),'separate_linf_support':float(split)}


def transferred_directions(certificate, n):
    old_keep = np.asarray(certificate['retained_aperture_indices'])
    directions = np.zeros((len(certificate['supports']), n))
    for row, support in zip(directions, certificate['supports'], strict=True):
        for j, weight in support['direction']:
            row[old_keep[j]] = weight
    return directions


def optimize_interval(center, matrix, kept, all_directions):
    radii = np.abs(matrix).sum(axis=1)
    ranks, weights = order_rank(len(center))
    lower, upper = center - radii, center + radii
    bounds = (lower[kept] - RANK_PADDING, upper[kept] + RANK_PADDING,
              rank_values(lower, ranks) - RANK_PADDING, rank_values(upper, ranks) + RANK_PADDING)
    independent = (float(np.quantile(lower, CUTOFF)), float(np.quantile(upper, CUTOFF)))
    response = matrix[kept]
    pair, lo, hi = pair_constraints(response)
    directions = all_directions[:, kept]
    directions = directions[np.any(directions != 0, axis=1)]
    supports = [float(np.abs(response.T @ u).sum()) for u in directions]
    if len(supports):
        padded = np.asarray(supports) + RANK_PADDING
        side = (np.vstack((pair, directions)), np.r_[lo, -padded], np.r_[hi, padded])
    else:
        side = (pair, lo, hi)
    report, interval = {}, []
    for end, sense in enumerate(('min', 'max')):
        _, result = solve_rank(center[kept], np.eye(len(kept)), (-radii[kept]-RANK_PADDING, radii[kept]+RANK_PADDING),
                               bounds, ranks, weights, sense, side)
        value = result['dual_signed_objective_nm']
        if value is None:
            endpoint = independent[end]
        elif sense == 'min':
            endpoint = max(independent[0], value - SOLVER_MARGIN)
        else:
            endpoint = min(independent[1], -value + SOLVER_MARGIN)
        interval.append(float(endpoint))
        report[sense] = result
    return {'covered_interval_nm':interval,'independent_interval_nm':list(independent),'solver':report,
            'pair_rows':len(pair),'retained_transferred_directions':len(supports),'support_values_nm':supports}


def compare_fold(center, truth, influence, noise, peano, certificate):
    noise_matrix = influence * noise
    joint_matrix = influence * (noise + peano)
    joint_radius = np.abs(joint_matrix).sum(axis=1)
    ranks, _ = order_rank(len(center))
    cutoff = rank_values(center - joint_radius, ranks)[0] - RANK_PADDING
    kept = np.flatnonzero(center + joint_radius >= cutoff)
    directions = transferred_directions(certificate, len(center))
    raw_only = optimize_interval(center, noise_matrix, kept, directions)
    extra = float(np.max(np.abs(influence) @ peano))
    low, high = raw_only['covered_interval_nm']
    separate = [low - extra, high + extra]
    joint = optimize_interval(center, joint_matrix, kept, directions)
    overlap = [max(separate[0], joint['covered_interval_nm'][0]), min(separate[1], joint['covered_interval_nm'][1])]
    for interval in (separate, joint['covered_interval_nm'], overlap):
        assert interval[0] <= truth + TOL and interval[1] >= truth - TOL
    diagnose = []
    for source, direction in zip(certificate['supports'], directions, strict=True):
        coefficients = joint_matrix.T @ direction
        support = float(np.abs(coefficients).sum())
        example = joint_matrix @ np.sign(coefficients)
        assert abs(float(direction @ example) - support) < TOL
        diagnose.append(support - source['value_nm'])
    return {'analytic_p95_nm':float(truth),'covered_intersection_nm':overlap,'separate_linf_interval_nm':separate,
            'separate_offgrid_radius_nm':extra,'joint_box':joint,'readout_only_box_for_separate_method':raw_only,
            'candidate_rows':kept.tolist(),'positive_lower_bound':bool(overlap[0] > 0),
            'old_direction_count':len(diagnose),'old_radii_invalid_for_combined_box_count':sum(v>TOL for v in diagnose),
            'largest_new_minus_old_support_nm':float(max(diagnose)),
            'joint_width_reduction_vs_separate_nm':float((separate[1]-separate[0]) -
                (joint['covered_interval_nm'][1] - joint['covered_interval_nm'][0]))}


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('parent_run','curvature_run','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    ranking = checked_result(args.parent_run,PARENT_SHA)
    curvature = checked_result(args.curvature_run,CURVATURE_SHA)
    assert (args.parent_run/'archive_receipt.json').is_file() and (args.curvature_run/'archive_receipt.json').is_file()
    certified = args.parent_run/'certificates.json'
    assert digest(certified) == ranking['certificates_sha256'] and ranking['error_box_nm'] == EPS.tolist()
    certificates = json.loads(certified.read_text())
    old = curvature['comparisons']['actual_orthogonal']
    physics = known_directional_bounds()
    np.testing.assert_allclose(physics,old['known_surface_directional_bounds_nm_inverse'],atol=TOL,rtol=0)
    rows = np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST]); cols = np.arange(COLS.start,COLS.stop)
    active = np.flatnonzero(exact_row_support(rows).any(0))
    assert len(active)==232 and ranking['fixed_apertures']==216 and ranking['additional_heights']==702
    geometry = Geometry(active,-K)
    raster_layout = Design(TRANSVERSE,(int(active[0]),int(active[-1])),FAST,active)
    readings, eta, truth = actual_readings(geometry)
    noise = concatenate([np.full(a.shape,e) for a,e in zip(readings,EPS,strict=True)])
    transfer = Transfers(geometry)
    t, z = transfer.coefficients('exact_nm2')
    peano = concatenate((np.zeros_like(readings[0]),t*physics[0],z*physics[1]))
    influence = np.empty((216,len(noise)))
    for r,c,aperture in aperture_weights(rows,cols):
        influence[r*len(cols)+c] = raw_influence(geometry,aperture)
        if (r,c)==(0,0):
            stress = np.sign(concatenate(raster_layout.weights(aperture)))
    observed = shift_observations(readings,stress)
    center = endpoints(geometry.estimate(*observed))[0]
    corrected = eta + noise * stress
    assert np.max(abs(eta) - peano) < TOL and np.max(abs(corrected) - noise - peano) < TOL
    np.testing.assert_allclose(center.ravel() - truth.ravel(),influence@corrected,atol=TOL,rtol=0)
    reference = float(np.max(np.abs(influence)@peano))
    assert abs(old['known_surface_max_certified_bias_nm']-reference)<TOL
    protocol = Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    results = []
    for i, certificate in enumerate(certificates):
        block = influence[108*i:108*(i+1)]
        results.append({'fold':i+1,**compare_fold(center[i].ravel(),p95(truth)[i],block,noise,peano,certificate)})
        atomic_json(args.output/'checkpoint.json',results)
        print(f'Fold {i+1}: {results[-1]["covered_intersection_nm"]}',flush=True)
    report = {'parent_result_sha256':PARENT_SHA,'curvature_result_sha256':CURVATURE_SHA,'parent_certificates_sha256':digest(certified),
              'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
              'inherited_source_archive_sha256':ranking['inherited_source_archive_sha256'],
              'common_skew_deg':ANGLE_DEG,'additional_height_reads':702,'fixed_apertures':216,'error_box_nm':EPS.tolist(),
              'curvature_nm_inverse':physics.tolist(),'new_real_measurements':0,'solver_seconds_per_end':SIDE_SECONDS,
              'fixed_solver_outward_slack_nm':SOLVER_MARGIN,'small_shared_reference_control':combine_control(),
              'max_truth_propagation_error_nm':max_abs(center.ravel()-truth.ravel()-influence@corrected),
              'global_offgrid_radius_nm':reference,'fold_results':results,'elapsed_seconds':time.monotonic()-started}
    atomic_json(args.output/'results.json',report)


if __name__=='__main__':
    main()
