"""Bound fixed-fold P95 with shared errors in the R55 observation box."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from offgrid_curvature import analytical_height, X, Y
from quadratic_references import Design, EPS, FAST, TRANSVERSE
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, max_abs, p95


PARENT_SHA = 'a2a8d9ed710519cb0ae55dd05ad9a9d5fa6ed8b0191b2c0e5e09aba627b63f07'
R55_SHA = '34548ba73d366ee471e0defa3e7b93fc566ce219149878374f0e276f8eccd8a0'
CUTOFF = .95
SIDE_SECONDS = 25.
SOLVER_MARGIN = 1e-6
RANK_PADDING = 1e-10
PRACTICAL_REDUCTION_NM = .10


def order_rank(count):
    location = CUTOFF * (count - 1)
    index = int(np.floor(location))
    fraction = location - index
    assert 0 < fraction < 1
    return np.array([count - index, count - index - 1]), np.array([1 - fraction, fraction])


def rank_values(value, ranks):
    return np.sort(value, axis=0)[-ranks]


def solve_rank(center, response, variable_bounds, limits, ranks, coefficients, sense, side=None):
    rows, width = response.shape
    lower, upper, rank_lower, rank_upper = limits
    size = width + 2 + 2 * rows
    integrality = np.r_[np.zeros(width + 2), np.ones(2 * rows)]
    bounds = Bounds(np.r_[variable_bounds[0], rank_lower, np.zeros(2 * rows)],
                    np.r_[variable_bounds[1], rank_upper, np.ones(2 * rows)])
    objective = np.zeros(size)
    objective[width:width + 2] = coefficients if sense == 'min' else -coefficients
    restrictions = []
    for j, rank in enumerate(ranks):
        matrix = np.zeros((rows + 1, size))
        indicator = width + 2 + j * rows + np.arange(rows)
        matrix[-1, indicator] = 1.
        if sense == 'min':
            big = np.maximum(0., upper - rank_lower[j])
            matrix[:-1, :width] = response
            matrix[:-1, width + j] = -1.
            matrix[np.arange(rows), indicator] = -big
            restrictions.append(LinearConstraint(csr_matrix(matrix), -np.inf, np.r_[-center, rank - 1]))
        else:
            big = np.maximum(0., rank_upper[j] - lower)
            matrix[:-1, :width] = -response
            matrix[:-1, width + j] = 1.
            matrix[np.arange(rows), indicator] = big
            restrictions.append(LinearConstraint(csr_matrix(matrix), np.r_[np.full(rows,-np.inf),rank],
                                                 np.r_[center + big, np.inf]))
    order = np.zeros((1, size))
    order[0, width:width + 2] = [1., -1.]
    restrictions.append(LinearConstraint(csr_matrix(order), -np.inf, 0.))
    if side is not None:
        left, lo, hi = side
        padding = csr_matrix((left.shape[0], size - width))
        restrictions.append(LinearConstraint(hstack((csr_matrix(left), padding), format='csr'), lo, hi))
    start = time.monotonic()
    solve = milp(objective, integrality=integrality, bounds=bounds, constraints=restrictions,
                 options={'time_limit':SIDE_SECONDS,'mip_rel_gap':1e-8})
    dual = getattr(solve, 'mip_dual_bound', None)
    finite_dual = float(dual) if dual is not None and np.isfinite(dual) else None
    return solve, {'status':int(solve.status), 'message':solve.message,
                   'seconds':time.monotonic() - start, 'dual_signed_objective_nm':finite_dual}


def pair_constraints(matrix):
    count = len(matrix)
    first, second = np.triu_indices(count, k=1)
    pairs = len(first)
    row = np.arange(pairs)
    left = np.zeros((2 * pairs, count))
    left[row, first] = left[row, second] = left[row + pairs, first] = 1.
    left[row + pairs, second] = -1.
    widths = np.array([np.sum(abs(matrix[i] + matrix[j])) for i, j in zip(first, second, strict=True)] +
                      [np.sum(abs(matrix[i] - matrix[j])) for i, j in zip(first, second, strict=True)])
    widths += RANK_PADDING
    return left, -widths, widths


def shift_observations(observations, standardized):
    breaks = np.cumsum([data.size for data in observations])[:-1]
    return tuple(data + limit * error.reshape(data.shape) for data, limit, error in
                 zip(observations, EPS, np.split(standardized, breaks), strict=True))


def exact_small_control():
    center = np.array([-.4,.8,1.2,1.1,.7,-.2,1.3,0.])
    response = np.array([[1.,-.1],[-.6,.8],[.9,.1],[-.55,-.6],[.2,.7],[.7,-.8],[-.85,.15],[.1,.5]])
    ranks, mix = order_rank(len(center))
    lines = [(np.array(axis), value) for axis in ((1.,0.),(0.,1.)) for value in (-1.,1.)]
    lines.extend((response[i] - response[j], center[j] - center[i]) for i,j in combinations(range(len(center)),2))
    vertices = []
    for (row_a, v_a), (row_b, v_b) in combinations(lines,2):
        constraints = np.stack((row_a,row_b))
        if abs(np.linalg.det(constraints)) < TOL:
            continue
        intersection = np.linalg.solve(constraints, [v_a,v_b])
        if np.max(abs(intersection)) <= 1 + TOL:
            vertices.append(np.clip(intersection,-1,1))
    values = np.quantile(center[:,None] + response @ np.asarray(vertices).T,CUTOFF,axis=0)
    lower, upper = center - abs(response).sum(axis=1), center + abs(response).sum(axis=1)
    limits = (lower, upper, rank_values(lower,ranks), rank_values(upper,ranks))
    expected = [float(values.min()),float(values.max())]
    found = []
    for sense, factor in (('min',1.),('max',-1.)):
        solver, _ = solve_rank(center,response,(-np.ones(2),np.ones(2)),limits,ranks,mix,sense)
        assert solver.success
        found.append(factor * solver.fun)
    np.testing.assert_allclose(found,expected,rtol=0,atol=1e-8)
    return {'synthetic_value_count':len(center), 'arrangement_vertices_checked':len(vertices),
            'explicit_min_max':expected, 'milp_min_max':found}


def compare_fold(index, center, matrix, truth, scans, design):
    ranks, coefficients = order_rank(len(center))
    radius = np.abs(matrix).sum(axis=1)
    observed_lower, observed_upper = center - radius, center + radius
    baseline = [float(np.quantile(observed_lower,CUTOFF)),float(np.quantile(observed_upper,CUTOFF))]
    lower_rank = rank_values(observed_lower,ranks) - RANK_PADDING
    upper_rank = rank_values(observed_upper,ranks) + RANK_PADDING
    keep = np.flatnonzero(observed_upper >= lower_rank[0])
    active_matrix, active_center = matrix[keep], center[keep]
    limits = (observed_lower[keep] - RANK_PADDING, observed_upper[keep] + RANK_PADDING, lower_rank, upper_rank)
    start = time.monotonic()
    joint_sides = pair_constraints(active_matrix)
    pairs_elapsed = time.monotonic() - start
    n = len(keep)
    order = np.argsort(-active_center,kind='stable')[:ranks[0]]
    directions = np.sign(np.vstack((active_matrix,active_matrix[order].sum(axis=0)))).astype(np.int8)
    directions = np.vstack((np.zeros((1,matrix.shape[1]),dtype=np.int8),directions,-directions))
    vertices = active_matrix @ directions.T
    n_vertices = vertices.shape[1]
    assert max_abs(np.maximum(abs(joint_sides[0] @ vertices) - joint_sides[2][:,None],0.)) < TOL
    vals = coefficients @ rank_values(active_center[:,None] + vertices,ranks)
    outer, inner, diagnostics = [], [], {}
    for sense, side in (('min',0),('max',1)):
        optimize = min if sense == 'min' else max
        _, o = solve_rank(active_center,np.eye(n),(-radius[keep] - RANK_PADDING,radius[keep] + RANK_PADDING),
                          limits,ranks,coefficients,sense,joint_sides)
        dual = o['dual_signed_objective_nm']
        if dual is None:
            safe = baseline[side]
        elif sense == 'min':
            safe = max(baseline[side],dual - SOLVER_MARGIN)
        else:
            safe = min(baseline[side],-dual + SOLVER_MARGIN)
        outer.append(float(safe))
        s, i = solve_rank(active_center,vertices,(np.zeros(n_vertices),np.ones(n_vertices)),limits,ranks,coefficients,sense,
                          (np.ones((1,n_vertices)),1.,1.))
        choice = int(np.argmin(vals) if sense == 'min' else np.argmax(vals))
        weights = np.zeros(n_vertices)
        weights[choice] = 1.
        if s.x is not None:
            candidate = np.clip(s.x[:n_vertices],0.,1.)
            if candidate.sum() > 0:
                candidate /= candidate.sum()
                value = float(coefficients @ rank_values(active_center + vertices @ candidate,ranks))
                if optimize(value, float(vals[choice])) == value:
                    weights = candidate
        witness = weights @ directions
        assert np.max(abs(witness)) <= 1 + TOL
        predicted = center + matrix @ witness
        result = float(np.quantile(predicted,CUTOFF))
        direct, _ = endpoints(design.estimate(*shift_observations(scans,witness)))
        np.testing.assert_allclose(predicted,direct[index].ravel(),rtol=0,atol=TOL)
        np.testing.assert_allclose(result, coefficients @ rank_values(predicted[keep], ranks),rtol=0,atol=TOL)
        inner.append(result)
        diagnostics[sense] = {'outer':o, 'inner':i,
                              'nonzero_witness_weights':[[int(j),float(weights[j])] for j in np.flatnonzero(weights)],
                              'witness_input_linf':float(np.max(abs(witness)))}
    assert outer[0] <= truth + TOL and outer[1] >= truth - TOL
    assert outer[0] <= inner[0] + TOL and outer[1] >= inner[1] - TOL
    assert inner[0] <= inner[1] + TOL
    outer_width, inner_width, baseline_width = (right-left for left,right in (outer,inner,baseline))
    return {'fold':index + 1,'observed_p95_nm':float(np.quantile(center,CUTOFF)),'truth_nm':float(truth),
            'original_count':len(center),'retained_rank_candidates':keep.tolist(),'pair_rows':int(joint_sides[0].shape[0]),
            'pair_build_seconds':pairs_elapsed,'independent_aperture_interval_nm':baseline,'shared_outer_interval_nm':outer,
            'attained_inner_endpoints_nm':inner,'gap_at_min_nm':inner[0]-outer[0],'gap_at_max_nm':outer[1]-inner[1],
            'certified_width_reduction_nm':baseline_width-outer_width,'maximum_possible_width_reduction_nm':baseline_width-inner_width,
            'diagnostics':diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent_run','r55_run','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    parent = checked_result(args.parent_run,PARENT_SHA)
    r55 = checked_result(args.r55_run,R55_SHA)
    assert (args.parent_run/'archive_receipt.json').is_file()
    assert parent['fixed_apertures'] == 216 and r55['absolute_error_box_nm_raster_transverse_fast'] == EPS.tolist()
    rows = np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST])
    cols = np.arange(COLS.start,COLS.stop)
    active = np.flatnonzero(exact_row_support(rows).any(0))
    assert len(active) == 232
    design = Design(TRANSVERSE,(int(active[0]),int(active[-1])),FAST,active)
    surface = analytical_height(X,Y)
    common = design.scans(surface)
    weights = np.empty((len(rows)*len(cols),sum(section.size for section in common)))
    for r,c,aperture in aperture_weights(rows,cols):
        weights[r*len(cols)+c] = np.concatenate([(w*scale).ravel() for w,scale in zip(design.weights(aperture),EPS,strict=True)])
    observed = shift_observations(common,np.sign(weights[0]))
    centers, _ = endpoints(design.estimate(*observed))
    truth, _ = endpoints(surface)
    assert centers.shape == (2,4,27)
    summary = [compare_fold(index, centers[index].ravel(), weights[108*index:108*(index+1)], p95(truth)[index], observed, design)
               for index in range(2)]
    baseline = [row['independent_aperture_interval_nm'] for row in summary]
    np.testing.assert_allclose(baseline,r55['known_truth'][0]['conservative_p95_intervals_nm'],rtol=0,atol=TOL)
    small = exact_small_control()
    protocol = Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    report = {'parent_result_sha256':PARENT_SHA,'r55_result_sha256':R55_SHA,'program_sha256':digest(Path(__file__)),
              'protocol_sha256':digest(protocol),'inherited_source_archive_sha256':parent['inherited_source_archive_sha256'],
              'additional_heights':702,'fixed_apertures':216,'error_box_nm':EPS.tolist(),'solver_seconds_per_side':SIDE_SECONDS,
              'solver_outward_margin_nm':SOLVER_MARGIN,'example_practical_reduction_nm':PRACTICAL_REDUCTION_NM,
              'new_real_measurements':0,'small_exact_control':small,'fold_results':summary}
    temp = args.output/'.results.tmp'
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(args.output/'results.json')


if __name__ == '__main__':
    main()
