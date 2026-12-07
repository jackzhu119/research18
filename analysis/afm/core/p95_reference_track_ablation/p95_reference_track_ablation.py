"""Certify a frozen adverse neighborhood using subsets of old reference tracks."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from archive_equivalence import checked_result, digest
from p95_adverse_depth_projection import BUDGET_SECONDS, PER_ROW_SECONDS, box_support, curvature_replay, distance
from p95_drift_full_model_bound import RE, SCALE_NM
from p95_global_fast_row_rank_support import FastRows
from p95_old_reference_joint_projection import R84_SHA, stock
from p95_pair_cut_full_rank import rational_rows, slacks
from p95_reference_necessity import compose, dot, dual_residual
from p95_shared_raw_rank_patterns import N, model_digest, rat, time_limit
from p95_support_cuts import atomic_json
from reference_lines import COARSE_PIXELS, COLS, FOOTPRINT, SMOOTH_RADIUS, SMOOTH_SIGMA, TEST
from verify_exact_segment import decode, encode_step
from verify_old_reference_joint_projection import RESULT_SHA as R85_SHA


TRACKS = (0, 1, 2)
ANCHORS = (3, 4)
SUPPORT_SECONDS = 5.
ANCHORED_POINTS = 6
TRACK_POINTS = 232


def controls():
    theta_max, scale = Fraction(1), Fraction(1, 4)
    old_slope = Fraction(4)
    assert old_slope > theta_max and old_slope*scale == theta_max
    # A half-pixel transfer can change the positions of the stencil while
    # maintaining its exact zero affine moment.
    c = np.convolve(np.array([1, -2, 1]), np.array([1, 1]))
    assert (int(sum(c)), int(c@np.arange(4)), int(c@(np.arange(4)**2))) == (0, 0, 4)
    return {'unscaled_tilt_box_false_rejection': True, 'retained_peak_control': .25,
            'normalized_tilt_at_boundary': 1., 'half_pixel_stencil_affine_moments': [0, 0],
            'half_pixel_stencil_quadratic_moment': 4}


def exact_aperture_tile():
    radius = SMOOTH_RADIUS
    impulse = np.zeros(2*radius+1)
    impulse[radius] = 1.
    ratios = [float(v).as_integer_ratio() for v in gaussian_filter1d(impulse, SMOOTH_SIGMA, mode='constant', truncate=3)]
    denom = max(b for _, b in ratios)
    gaussian = np.array([a*(denom//b) for a, b in ratios], dtype=object)
    assert all(v > 0 for v in gaussian) and np.array_equal(gaussian, gaussian[::-1])
    transfer = np.convolve(gaussian, np.array([1, 1], dtype=object))
    step = int(COARSE_PIXELS[1]-COARSE_PIXELS[0])
    assert step > 0 and np.all(np.diff(COARSE_PIXELS) == step) and np.all(COARSE_PIXELS%1 == .5)
    ring, core = FOOTPRINT.annulus, FOOTPRINT.center
    nr, nc = int(ring.sum()), int(core.sum())
    square = np.zeros(((ring.shape[0]-1)*step+1, (ring.shape[1]-1)*step+1), dtype=object)
    square[::step, ::step] = ring.astype(int)*nc-core.astype(int)*nr
    smoothed_y = np.stack([np.convolve(square[:, j], transfer) for j in range(square.shape[1])], axis=1)
    grid = np.stack([np.convolve(row, transfer) for row in smoothed_y])
    denominator = (2*int(sum(gaussian)))**2*nr*nc
    assert np.array_equal(grid, grid[::-1]) and np.array_equal(grid, grid[:, ::-1])
    nz = [(int(y), int(x), Fraction(int(grid[y, x]), denominator)) for y, x in zip(*np.nonzero(grid), strict=True)]
    for basis in (lambda y,x:1, lambda y,x:y, lambda y,x:x):
        assert sum(basis(y,x)*v for y, x, v in nz) == 0
    assert sum(x*x*v for y,x,v in nz) != 0
    return nz, grid.shape


def surface_cap(model):
    """R76's affine-free difference height cap using anchors kept in every subset."""
    width = (model.x[-1]-model.x[0])*rat(SCALE_NM)
    bend = sum(map(rat, model.fixed.caps))*width*width/4
    p = model.coords[696:699]
    assert len(p) == 3 and {int(v[2]) for v in p} == {3}
    assert all(p[0][k]-2*p[1][k]+p[2][k] == 0 for k in (0, 1))
    mix = abs(p[0][0]*p[0][1]-2*p[1][0]*p[1][1]+p[2][0]*p[2][1])
    assert mix > 0
    cap = bend+(4*bend+8*RE)/mix*max(map(abs, model.x))**2
    assert float(cap) == model.geometric_caps['bounded_part_of_height_nm']
    assert model.exact_caps[model.tilt_index] == 2*cap+4*RE
    return cap


def aperture_precision(shared, w):
    nz, shape = exact_aperture_tile()
    model = shared.model
    cap = surface_cap(model)
    basis_error, center_error, allowances = [], [], []
    held = TEST[1]
    sites = [(r, c) for r in range(held.start, held.stop) for c in range(COLS.start, COLS.stop)]
    assert len(sites) == len(w) == 108
    for j, (row, col) in enumerate(sites):
        y = int(COARSE_PIXELS[row-FOOTPRINT.margin])-SMOOTH_RADIUS
        x = int(COARSE_PIXELS[col-FOOTPRINT.margin])-SMOOTH_RADIUS
        assert 0 <= y <= N-shape[0] and 0 <= x <= N-shape[1]
        positive = {((y+a)*N+x+b): v for a, b, v in nz}
        p, q = shared.weights.indptr[j:j+2]
        old = {int(shared.image_indices[k]): rat(v) for k, v in
               zip(shared.weights.indices[p:q], shared.weights.data[p:q], strict=True)}
        gap = sum(abs(positive.get(i, 0)-old.get(i, 0)) for i in positive.keys() | old.keys())
        ref = abs(sum(v*model.analytic[i] for i, v in positive.items())-rat(shared.truth[j]))
        basis_error.append(gap)
        center_error.append(ref)
        allowances.append(ref+cap*gap)
    pad = dot(list(map(abs, w)), allowances)
    return pad, {'ideal_tile_shape': list(shape), 'ideal_nonzero_pixel_weights': len(nz),
                 'aperture_moment_orders_zero_exact': [0, 1, 1],
                 'affine_free_surface_difference_cap_exact_nm': encode_step(cap),
                 'max_original_weight_L1_difference': float(max(basis_error)),
                 'max_analytic_depth_difference_nm': float(max(center_error)),
                 'aperture_margin_allowances_exact_nm': [encode_step(v) for v in allowances],
                 'maximum_aperture_allowance_nm': float(max(allowances)),
                 'weighted_support_allowance_exact_nm': encode_step(pad),
                 'weighted_support_allowance_nm': float(pad)}


def subsets():
    return [tracks for n in range(len(TRACKS)+1) for tracks in combinations(TRACKS, n)]


def old_subset(shared, tracks):
    model = shared.model
    keep = {i for i, (_, _, label) in enumerate(model.coords) if label in (*tracks, *ANCHORS)}
    assert len(keep) == TRACK_POINTS*len(tracks)+ANCHORED_POINTS
    assert all(i in keep for i in range(696, 702))
    scale = max((abs(model.theta_signals[i]) for i in keep), default=Fraction(0))
    ids = []

    def rows():
        for i, (terms, center, cap) in enumerate(model.original_constraints()):
            if i < len(model.coords):
                if i not in keep:
                    continue
                if scale:
                    terms[model.tilt_index] /= scale
                else:
                    assert terms[model.tilt_index] == 0
            ids.append(i)
            yield terms, center, cap

    raw, b, outward = model.encode(rows())
    assert len(b) == 2*len(ids)
    A = csr_matrix((raw.data, shared.columns[raw.indices], raw.indptr), shape=(raw.shape[0], shared.raw_width))
    return A, b, np.asarray(ids), np.array(sorted(keep)), scale, outward


def support(A, b, fast, const, cost, w, cutoff, score, pad, seed, physical, path, ids, references):
    shared = fast.shared
    act = np.unique(A.indices)
    small = A[:, act].tocsr()
    cap = shared.caps[act]
    assert min(slacks(rational_rows(A, b), tuple(map(rat, shared.base)))) >= 0
    started = time.monotonic()
    fit = linprog([float(cost[i]) for i in act], A_ub=small, b_ub=b, bounds=np.c_[-cap, cap],
                  method='highs-ds', options={'time_limit': SUPPORT_SECONDS,
                      'primal_feasibility_tolerance': 1.e-8, 'dual_feasibility_tolerance': 1.e-8})
    seconds = time.monotonic()-started
    raw = getattr(getattr(fit, 'ineqlin', None), 'marginals', None)
    available = raw is not None and np.all(np.isfinite(raw))
    q = np.minimum(raw, 0.) if available else np.zeros(len(b))
    begin, residual = dual_residual(A, b, cost, q)
    low = const+begin+box_support(residual, -shared.caps, shared.caps)
    d4, df, archive = curvature_replay(fast, residual)
    ceiling = min(dot(w, seed), dot(w, physical))
    assert low <= low+d4 <= low+df <= ceiling
    gap = max(Fraction(0), low+df-cutoff-pad)
    np.savez_compressed(path, retained_original_reference_indices=references, retained_original_constraint_ids=ids,
                       active_columns=act, retained_raster_pixels=shared.image_indices,
                       original_row_indices=np.flatnonzero(q), original_signed_multipliers=q[q!=0.], **archive)
    return {'raw_system_sha256': model_digest(A, b, shared.caps), 'full_matrix_shape': list(A.shape),
            'active_matrix_shape': list(small.shape), 'solver_status': int(fit.status), 'solver_seconds': seconds,
            'certificate': path.name, 'certificate_sha256': digest(path), 'dual_available': bool(available),
            'signed_original_row_count': int(np.count_nonzero(q)), 'box_support_exact_nm': encode_step(low),
            'R65_support_exact_nm': encode_step(low+d4), 'full_fast_support_exact_nm': encode_step(low+df),
            'archived_directional_upper_exact_nm': encode_step(ceiling),
            'rounding_adjusted_box_distance_nm': float(max(Fraction(0), low-cutoff-pad)),
            'rounding_adjusted_full_distance_exact_nm': encode_step(gap),
            'rounding_adjusted_full_distance_nm': float(gap), 'excludes_fixed_sign_margin_ball': gap >= -score,
            'fast_row_statuses': {str(n): int(np.count_nonzero(archive['solver_row_statuses']==n))
                                  for n in np.unique(archive['solver_row_statuses'])}}


def run(parent, r85, output, header):
    r84 = parent.parent/'round-84'
    shared, original, original_b, target, seed, physical, score, _, _ = stock(r84, checked_result(r84, R84_SHA))
    old = r85['cases']['direct']
    assert digest(parent/old['certificate']) == old['certificate_sha256']
    source = old['rank_free_support']
    raw_direction = {i: decode(v) for i, *v in source['original_direction']}
    norm = sum(map(abs, raw_direction.values()))
    assert len(raw_direction)==17 and norm==decode(source['norm_l1'])
    w = tuple(raw_direction.get(i, 0)/norm for i in range(len(target)))
    assert sum(map(abs,w)) == 1 and dot(w, target)*norm==decode(source['target_linear_value_nm'])
    cutoff = dot(w, target)
    padding, details = aperture_precision(shared, w)
    constant, cost = compose(shared, w)
    assert constant+dot(cost,map(rat,shared.base)) == dot(w, seed)
    fast = FastRows(shared)
    cases = []
    fields = {'original_target_P95_exact_nm': encode_step(score), 'fixed_normalized_direction': [[i,*encode_step(q)] for i,q in enumerate(w) if q],
              'fixed_direction_target_exact_nm': encode_step(cutoff), 'R85_direction_source_certificate_sha256': old['certificate_sha256'],
              'R85_archived_full_distance_nm': old['full_fast_distance_lower_nm'],
              'aperture_precision': details,
              'original_R75_or_analytic_distance_upper_nm': float(min(distance(seed,target),distance(physical,target)))}
    ck = output/'checkpoint.json'
    atomic_json(ck,{**header, **fields, 'stage':'fixed_aperture_ready', 'cases':cases})
    for t in subsets():
        A,b,ids,refs,scale,outward = old_subset(shared,t)
        if t == TRACKS:
            assert scale == 1 and (A != original).nnz == 0 and np.array_equal(b, original_b)
            assert model_digest(A,b,shared.caps)==r85['old_raw_matrix_sha256']
        tag = 'anchors' if not t else 'plus-'+''.join(map(str,t))
        rec = support(A,b,fast,constant,cost,w,cutoff,score,padding,seed,physical,output/f'{tag}-support.npz',ids,refs)
        rec.update(kept_long_track_ids=list(t), retained_reference_readouts=len(refs),
                   original_peak_normalization_exact=encode_step(scale), maximum_outward_row_adjustment_nm=outward)
        cases.append(rec)
        atomic_json(ck,{**header, **fields, 'stage':'subset_complete', 'cases':cases})
        print(json.dumps({'tracks':list(t),'reference_readouts':len(refs),'status':rec['solver_status'],
                          'distance_lower_nm':rec['rounding_adjusted_full_distance_nm'],
                          'qualifies':rec['excludes_fixed_sign_margin_ball']}),flush=True)
    return {**fields,'cases':cases,'minimum_successful_long_tracks':min(
        (len(row['kept_long_track_ids']) for row in cases if row['excludes_fixed_sign_margin_ball']), default=None)}


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    r85 = checked_result(args.parent, R85_SHA)
    proof = args.parent/'verification.json'
    previous = json.loads((args.parent/'archive_receipt.json').read_text())
    assert previous['result_sha256']==R85_SHA and previous['verification_sha256']==digest(proof)
    assert json.loads(proof.read_text())['verified_sign_margin_exclusions']==2
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    first={'parent_R85_result_sha256':R85_SHA,'parent_R85_verification_sha256':digest(proof),
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
           'raw_data_sha256':r85['raw_data_sha256'],'original_readouts':r85['original_readouts'],
           'first_fold_outer_nm':r85['first_fold_outer_nm'],'new_real_acquisitions':0,'per_LP_seconds':SUPPORT_SECONDS,
           'per_fast_row_seconds':PER_ROW_SECONDS,'overall_seconds':BUDGET_SECONDS,'controls':controls()}
    checkpoint=args.output/'checkpoint.json'
    atomic_json(checkpoint,{**first,'stage':'controls','cases':[]})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,max(.001,BUDGET_SECONDS-(time.monotonic()-started)))
    try:
        results=run(args.parent,r85,args.output,first)
        state='completed'
    except TimeoutError:
        results=json.loads(checkpoint.read_text())
        state='budget_exhausted'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**first,**results,'certification_status':state,
                'elapsed_seconds':time.monotonic()-started,'checkpoint_sha256':digest(checkpoint)})


if __name__ == '__main__':
    main()
