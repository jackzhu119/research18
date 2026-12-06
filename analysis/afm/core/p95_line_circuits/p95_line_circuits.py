"""Separate the fixed R63 spline LP with exact polynomial-annihilating circuits."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_global_curvature import (
    DualReplay, FixedReadings, INNER_SECONDS, NATIVE_NM, READ_MARGIN_NM,
    SplineDesign, variable_caps,
)
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import NORMAL
from reference_lines import TOL, endpoints, p95
from verify_global import RESULT_SHA as R63_SHA
from verify_witness import RESULT_SHA as R62_SHA


EXCHANGE_LIMIT = 20
SEPARATION_TOL_NM = 2e-8


def integer_weights(coordinates):
    weights = []
    for drop in range(len(coordinates)):
        other = np.delete(coordinates, drop)
        minor = np.prod([int(b-a) for a,b in combinations(other, 2)], dtype=np.int64)
        weights.append(int((-1)**drop * minor))
    weights = np.asarray(weights, dtype=np.int64)
    for exponent in range(len(weights)-1):
        assert weights @ (coordinates**exponent) == 0
    return weights


def moments(coordinates):
    weights = integer_weights(coordinates)
    return weights / np.abs(weights).sum()


class ReadoutLine:
    def __init__(self, pixels, rows, degree, error_halfwidth):
        self.pixels = pixels
        self.rows = rows
        self.degree = degree
        self.cap = error_halfwidth - READ_MARGIN_NM
        self.V = np.polynomial.polynomial.polyvander(NORMAL[pixels], degree)
        self.inverse = np.linalg.pinv(self.V)
        self.design = np.vstack([np.c_[self.V, -np.ones(len(pixels))],
                                 np.c_[-self.V, -np.ones(len(pixels))]])
        self.fit_objective = np.r_[np.zeros(degree+1), 1.]
        self.initial_group = tuple(np.rint(np.linspace(0, len(pixels)-1, degree+2)).astype(int))

    def weights(self, group):
        return moments(self.pixels[np.asarray(group)])

    def separation(self, residual, remaining):
        fit = self.inverse @ residual
        error = residual - self.V @ fit
        if np.max(abs(error)) <= self.cap + SEPARATION_TOL_NM:
            return fit, error, None, False
        result = linprog(self.fit_objective, A_ub=self.design, b_ub=np.r_[residual, -residual],
                         bounds=[(None,None)]*(self.degree+1)+[(0.,None)], method='highs-ds',
                         options={'time_limit': remaining, 'primal_feasibility_tolerance': 1e-9,
                                  'dual_feasibility_tolerance': 1e-9})
        if result.x is None:
            return fit, error, None, True
        fit = result.x[:-1]
        error = residual - self.V @ fit
        radius = float(np.max(abs(error)))
        if radius <= self.cap + SEPARATION_TOL_NM:
            return fit, error, None, False
        multipliers = result.ineqlin.marginals
        n = len(residual)
        if multipliers is not None:
            support = np.flatnonzero(abs(multipliers[:n] - multipliers[n:]) > 1e-9)
            if len(support) == self.degree+2 and abs(self.weights(support) @ residual[support]) > self.cap + SEPARATION_TOL_NM:
                return fit, error, tuple(support), False
        extremes = np.flatnonzero(abs(error) >= radius - SEPARATION_TOL_NM)
        run = []
        for j in extremes:
            if not run or np.sign(error[j]) != np.sign(error[run[-1]]):
                run.append(j)
            if len(run) == self.degree+2:
                break
        if len(run) == self.degree+2 and abs(self.weights(run) @ residual[run]) > self.cap + SEPARATION_TOL_NM:
            return fit, error, tuple(run), False
        return fit, error, None, True


def readout_lines(readings):
    g = readings.geometry
    rows = np.arange(N*N).reshape(N,N)
    ref_rows = N*N + np.arange(g.ty.size).reshape(g.ty.shape)
    anchors = N*N + g.ty.size + np.arange(g.zx.size).reshape(g.zx.shape)
    pixels_x = np.rint((g.zx-NORMAL[0])/(NORMAL[1]-NORMAL[0])).astype(int)
    lines = [ReadoutLine(np.arange(N), row, 2, EPS[0]) for row in rows]
    lines.extend(ReadoutLine(g.active, row, 1, EPS[1]) for row in ref_rows.T)
    lines.extend(ReadoutLine(pixel, row, 1, EPS[2]) for pixel,row in zip(pixels_x,anchors,strict=True))
    observed = np.concatenate([line.rows for line in lines])
    np.testing.assert_array_equal(np.sort(observed), np.arange(N*N+702))
    return lines


class CircuitSystem:
    def __init__(self, readings, spline, groups):
        self.readings = readings
        self.spline = spline
        self.samples = vstack([spline.native, spline.reference], format='csr')
        self.lines = readout_lines(readings)
        self.keys = set()
        self.cut_list = []
        self.cut_rows = []
        self.cut_rhs = []

        members = np.concatenate(groups)
        depths = readings.aperture[108+members] @ spline.native
        idx = np.repeat(np.arange(2), [len(g) for g in groups])
        marks = csr_matrix((-np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx),2))
        target = hstack([depths, marks], format='csr')
        curv = hstack([spline.curvature, csr_matrix((spline.curvature.shape[0],2))], format='csr')
        curve_rhs = spline.cap - spline.base_envelope - READ_MARGIN_NM / PITCH_NM**2
        n = spline.count
        anchor_index = np.array([0,n-1,n*(n-1), n*n-1])
        gauged = csr_matrix((np.array([1.,1.,1.,1.,1.,-1.]),
                            (np.repeat(np.arange(3),2), anchor_index[[0,1,0,2,0,3]])),
                           shape=(3,n*n+2))
        self.fixed_matrix = vstack([curv,-curv,target,gauged,-gauged], format='csr')
        self.fixed_rhs = np.r_[curve_rhs,curve_rhs,-readings.truth[108+members],np.zeros(6)]
        self.objective = np.r_[np.zeros(n*n), order_rank(108)[1]]

        t = spline.knots
        greville = (t[1:-3] + t[2:-2] + t[3:-1]) / 3.
        matrix = BSpline.design_matrix(greville, t, 3).toarray()
        inverse_norm = np.linalg.norm(np.linalg.inv(matrix), ord=np.inf)
        gauge = variable_caps(readings)[1]
        field_cap = gauge['height_change_cap_nm_after_plane_gauge']
        coefficient_cap = (field_cap * inverse_norm**2) * (1+1e-10)
        rank_cap = np.max(abs(readings.center) + (readings.center - readings.box_lower)) + 1e-6
        self.caps = np.r_[np.full(n*n,coefficient_cap), np.full(2,rank_cap)]
        self.bound_metadata = {'spline_coefficient_cap_nm':float(coefficient_cap),
                               'greville_inverse_norm':float(inverse_norm),
                               'rank_maximum_cap_nm':float(rank_cap)}
        for i,line in enumerate(self.lines):
            self.add(i, line.initial_group)

    def add(self, line_id, group):
        key = (line_id, *map(int,group))
        if key in self.keys:
            return False
        line = self.lines[line_id]
        idx = line.rows[np.asarray(group)]
        w = line.weights(group)
        measurement = float(w @ self.readings.error[idx])
        projected = csr_matrix(w.reshape(1,-1)) @ self.samples[idx]
        row = hstack([projected, csr_matrix((1,2))], format='csr')
        self.keys.add(key)
        self.cut_list.append(key)
        self.cut_rows.extend([-row,row])
        self.cut_rhs.extend([line.cap-measurement,line.cap+measurement])
        return True

    def master(self):
        matrix = vstack([self.fixed_matrix, *self.cut_rows], format='csr')
        return matrix, np.r_[self.fixed_rhs,self.cut_rhs]

    def separate(self, coefficients, deadline):
        residual = self.readings.error - self.samples @ coefficients
        errors = np.zeros_like(residual)
        fits = []
        additions, unresolved = 0, 0
        for i,line in enumerate(self.lines):
            if time.monotonic() >= deadline:
                return None, None, additions, unresolved+1
            fit, error, group, failed = line.separation(residual[line.rows], deadline-time.monotonic())
            errors[line.rows] = error
            fits.extend(fit)
            unresolved += int(failed)
            if group is not None:
                added = self.add(i, group)
                additions += int(added)
                unresolved += int(not added)
        return np.asarray(fits), errors, additions, unresolved

    def write_circuits(self, output):
        parts = [(*index, *([-1]*(5-len(index)))) for index in self.cut_list]
        data = np.asarray(parts, dtype=np.int64)
        path = output/'circuits.npz'
        np.savez_compressed(path, line_id=data[:,0], local_indices=data[:,1:])
        return {'file':path.name, 'sha256':digest(path), 'count':len(data)}


def small_controls():
    tests = []
    for z,degree,halfwidth in [(np.array([.22,-.22,.22,-.22]),2,EPS[0]),
                               (np.array([.13,-.13,.13]),1,EPS[1])]:
        n=len(z)
        line=ReadoutLine(np.arange(n),np.arange(n),degree,halfwidth)
        _,error,group,failed=line.separation(z,10.)
        assert not failed and group==tuple(range(n))
        sharp=abs(line.weights(group) @ z)
        np.testing.assert_allclose(np.max(abs(error)),sharp,atol=TOL,rtol=0)
        exact=line.V@np.arange(degree+1)
        a,e,group,failed=line.separation(exact,10.)
        assert not failed and group is None and np.max(abs(e))<TOL
        tests.append({'degree':degree,'minimum_incompatible_error_nm':float(sharp),
                      'normalised_circuit':line.weights(tuple(range(n))).tolist(),
                      'compatible_polynomial_error_nm':float(np.max(abs(exact-line.V@a)))})
    nonuniform=np.array([0,7,17,255])
    return {'alternating_controls':tests,'nonuniform_integer_moment_weights':integer_weights(nonuniform).tolist()}


def checked_surface(system, coeff, fit, errors):
    readings, spline = system.readings, system.spline
    raw = readings.error - np.r_[spline.native@coeff + readings.raster_drift@fit[:3*N],
                                spline.reference@coeff + readings.reference_drift@fit[3*N:]]
    np.testing.assert_allclose(raw,errors,rtol=0,atol=TOL)
    curve = np.abs(spline.curvature@coeff) + spline.base_envelope
    if np.any(abs(raw)>readings.raw_caps) or np.any(curve>spline.cap):
        return None
    height = readings.base + spline.native@coeff
    parts = endpoints(height.reshape(N,N))[0]
    np.testing.assert_allclose(parts.ravel(),readings.aperture@height,atol=TOL,rtol=0)
    return {'p95_nm':p95(parts).tolist(),
            'maximum_original_errors_nm':[float(abs(e).max()) for e in np.split(raw,[N*N,N*N+696])],
            'maximum_continuous_curvature_bounds_nm_inverse':[float(c.max()) for c in np.split(curve,[spline.divider])]}


def run_exchange(system, output):
    trace, best_proof = [], None
    accepted = None
    limits = np.c_[-system.caps,system.caps]
    start = time.monotonic()
    deadline = start + INNER_SECONDS
    stop = 'iteration_limit'
    for j in range(EXCHANGE_LIMIT):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            stop = 'time_limit'
            break
        A,b = system.master()
        size_before = len(system.cut_list)
        sol = linprog(system.objective, A_ub=A,b_ub=b,bounds=limits,method='highs-ds',
                      options={'time_limit':remaining,'primal_feasibility_tolerance':1e-9,
                               'dual_feasibility_tolerance':1e-9})
        row = {'iteration':j+1,'master_shape':list(A.shape),'master_status':int(sol.status),
               'master_message':sol.message,'circuit_count':size_before}
        if sol.ineqlin.marginals is not None and np.all(np.isfinite(sol.ineqlin.marginals)):
            dual = sol.ineqlin.marginals
            lower,loss = DualReplay(A,b,system.caps).lower(system.objective,dual)
            row.update(fixed_group_lower_nm=lower)
            if best_proof is None or lower > best_proof['fixed_group_lower_nm']:
                active = np.flatnonzero(dual<0.)
                proof = output/'fixed_group_dual.npz'
                np.savez_compressed(proof, inequalities=active, multipliers=dual[active],
                                    used_circuits=np.array(size_before))
                best_proof = {'file':proof.name,'sha256':digest(proof),'fixed_group_lower_nm':lower,
                              'circuit_count':size_before,**loss}
        if sol.x is None:
            trace.append(row)
            stop = 'master_unresolved'
            break
        coeff = sol.x[:-2]
        fit,error,added,unresolved = system.separate(coeff,deadline)
        row.update(master_group_value_nm=float(sol.fun), added_circuits=added, unresolved_lines=unresolved)
        if error is not None:
            row['largest_separated_error_nm'] = float(np.max(abs(error)))
            if added==0 and unresolved==0:
                verified = checked_surface(system,coeff,fit,error)
                if verified is not None:
                    accepted = (coeff,fit,verified)
                    stop = 'complete_raw_readout_replay'
        trace.append(row)
        if accepted is None and added==0:
            stop = 'separation_unresolved'
        atomic_json(output/'checkpoint.json',
                    {'iterations':trace,'stop':stop,'circuits':system.write_circuits(output),
                     'best_fixed_group_lower':best_proof})
        print(f"Iteration {j+1}: status {sol.status}, added {added}, unresolved lines {unresolved}",flush=True)
        if accepted is not None or added == 0:
            break
    return trace,stop,accepted,best_proof,time.monotonic()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    parent = checked_result(args.parent,R63_SHA)
    archived = json.loads((args.parent/'archive_receipt.json').read_text())
    assert archived['results_sha256']==R63_SHA
    upstream = checked_result(args.parent.parent/'round-62',R62_SHA)
    assert parent['parent_result_sha256']==R62_SHA and parent['new_real_measurements']==0
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    controls = small_controls()
    readings = FixedReadings(upstream)
    spline = SplineDesign(readings)
    groups = [np.asarray(g) for g in parent['inner']['fixed_groups']]
    system = CircuitSystem(readings,spline,groups)
    trace,stop,accepted,dual,elapsed = run_exchange(system,args.output)
    if accepted is None:
        coeff,fit = np.zeros(spline.count**2),np.zeros(3*N+10)
        verified = checked_surface(system,coeff,fit,readings.error)
    else:
        coeff,fit,verified = accepted
    assert verified is not None
    final = args.output/'global-surface.npz'
    np.savez_compressed(final,knots_nm=spline.knots,coefficients_nm=coeff,
                        raster_baseline=fit[:3*N],reference_baseline=fit[3*N:],p95_nm=verified['p95_nm'])
    circuits = system.write_circuits(args.output)
    end_state = {'iterations':trace,'stop':stop,'circuits':circuits,'best_fixed_group_lower':dual}
    atomic_json(args.output/'checkpoint.json',end_state)
    negative = accepted is not None and verified['p95_nm'][1]<-TOL
    atomic_json(args.output/'results.json',{
        **end_state,'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
        'theory_sha256':digest(protocol.with_name('theory.md')),'parent_result_sha256':R63_SHA,
        'inherited_source_archive_sha256':parent['inherited_source_archive_sha256'],
        'additional_height_reads':702,'fixed_apertures':216,'new_real_measurements':0,
        'fixed_groups':parent['inner']['fixed_groups'],'outer_cover_inherited_nm':[
            parent['fold_1_inherited_cover_nm'],parent['fold_2_inherited_cover_nm']],
        'baseline_R63_inner_solver_status':parent['inner']['solver_status'],
        'baseline_R63_inner_shape':parent['inner']['lp_shape'],
        'baseline_R63_control_p95_nm':parent['analytic_truth_p95_nm'],
        'original_error_box_nm':EPS.tolist(),
        'global_curvature_cap_nm_inverse':readings.caps.tolist(),
        'degree_specific_controls':controls,'finite_master_bounds':system.bound_metadata,
        'candidate':{**verified,'analytic_fallback':accepted is None,'file':final.name,'sha256':digest(final)},
        'decision':'global_opposite_sign_witness' if negative else 'unresolved_global_sign',
        'total_exchange_seconds':elapsed,
    })


if __name__=='__main__':
    main()
