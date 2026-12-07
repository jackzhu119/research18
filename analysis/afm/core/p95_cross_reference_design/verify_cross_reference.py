"""Replay the R73 placement, signed supports, and lower-end rank certificates."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import RANK_PADDING, SOLVER_MARGIN, order_rank, pair_constraints, rank_values, solve_rank
from p95_curvature_support import ROW_OUTWARD_NM
from p95_robust_transfer import raw_influence
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import K, NORMAL, SCALE_NM
from reference_lines import COARSE_PIXELS, R39_SOURCES_SHA, SOURCES, TOL, p95
from verify_curvature_support import RESULT_SHA as R65_SHA, build_readouts
from verify_exact_segment import basis_at, decode, rat, to_matrix
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_two_coefficient import RESULT_SHA as R72_SHA
from verify_witness import R39_SHA, R55_SHA


RESULT_SHA = '16c3d585d8e42602e6c637453929a344ad2791e6d78ecbc76efc40c656486e7e'
ARMS = {'original_axes': ((0,25),(25,0)), 'rotated_axes': ((15,20),(20,-15))}
W = np.array([-1.,.25,.25,.25,.25])
X = np.array([-1.,3.,-3.,1.])
Y = np.array([1.,-2.,1.])
PAD = 4*ROW_OUTWARD_NM


def scalar_value(v,b,r,center,width,lam):
    vx = r @ (abs(v-lam*b)-abs(v))
    cost = float(vx + lam*center + width*abs(lam))
    size = r @ (abs(v-lam*b)+abs(v)+abs(lam*b)) + abs(lam)*(abs(center)+width)
    return cost+16*np.finfo(float).eps*(len(v)+8)*size+PAD


def exact_piecewise_choice(v,b,r,center,width):
    turns = np.r_[0.,v/b]
    # The optimum is at a breakpoint. Use batched explicit costs without the run's weighted sort.
    cost = np.abs(v[None,:]-turns[:,None]*b[None,:])@r + center*turns + width*abs(turns)
    t = turns[np.argmin(cost)]
    return min(0.,scalar_value(v,b,r,center,width,t))


def response(fixed, sites):
    yy,xx = np.asarray(sites).T
    mask = np.zeros((N,N))
    mask[yy,xx] = W
    b = raw_influence(fixed.geometry,mask)
    x,y = NORMAL[xx],NORMAL[yy]
    s = x-K*y
    harmonic = s*y+K/(1+K*K)*s*s
    np.testing.assert_allclose(np.c_[np.ones(5),x,y,harmonic].T@W,0.,atol=TOL,rtol=0)
    np.testing.assert_allclose(fixed.raster_drift.T@b[:N*N],0.,atol=TOL,rtol=0)
    np.testing.assert_allclose(fixed.reference_drift.T@b[N*N:],0.,atol=TOL,rtol=0)
    ind = np.flatnonzero(b)
    return ind,b[ind]


def placement_check(sweep,fixed,a,radii,r70):
    r = np.asarray(r70['second_fold_mixed_ranking']['lower_array_nm'])
    top = sorted(range(108),key=lambda j:(-r[j],j))[:7]
    assert top == sweep['old_frozen_seven_indices']
    before = abs(a[top])@radii
    np.testing.assert_allclose(before,sweep['old_halfwidths_nm'],atol=TOL,rtol=0)
    records = iter(sweep['candidates'])
    centers = {}
    for name,arms in ARMS.items():
        tally = []
        for row in range(TEST[1].start,TEST[1].stop):
            for col in range(COLS.start,COLS.stop):
                record = next(records)
                cy,cx = np.floor(COARSE_PIXELS[[row,col]]).astype(int)
                points = [[cy,cx]]+[[cy+sign*y,cx+sign*x] for y,x in arms for sign in (1,-1)]
                assert record['layout']==name and record['coarse_center']==[row,col]
                assert record['native_sites_yx']==points
                ind,b = response(fixed,points)
                q = before + [exact_piecewise_choice(a[j,ind],b,radii[ind],0.,.2) for j in top]
                np.testing.assert_allclose(q,record['frozen_seven_halfwidths_nm'],atol=TOL,rtol=0)
                np.testing.assert_allclose(q.mean(),record['mean_frozen_seven_halfwidth_nm'],atol=TOL,rtol=0)
                tally.append((record,ind,b))
        chosen = min(tally,key=lambda t:t[0]['mean_frozen_seven_halfwidth_nm'])
        assert chosen[0] == sweep['selected'][name]
        centers[name] = chosen
    assert next(records,None) is None
    return centers


def source_arrays(root,old,fast):
    result = []
    for n,r in ((65,fast),(70,old)):
        p = root/f'round-{n}'/r['certificate']['file']
        assert digest(p)==r['certificate']['sha256']
        with np.load(p,allow_pickle=False) as saved:
            result.append({k:saved[k] for k in ('offsets','flat_index','directions','signed_multiplier')})
    return result


def old_component(w, observed, templates, caps, stride, k):
    residual = w.copy()
    costs,magnitude,sizes,sumq,normq,sign_products = [],[],[],[],[],[]
    for files,tups,degree,period,width in zip(templates,(X,np.outer(Y,X).ravel()),(1,3),(1,stride),caps,strict=True):
        lo,hi = files['offsets'][k:k+2]
        flat,mul = files['flat_index'][lo:hi],files['signed_multiplier'][lo:hi]
        rows,cols = divmod(flat,N-3*period)
        idx = ((rows[:,None]+np.repeat(np.arange(degree),4))*N+(cols[:,None]+np.tile(period*np.arange(4),degree)))
        raw = observed[idx]@tups
        np.add.at(residual,idx.ravel(),(-mul[:,None]*tups).ravel())
        estimates = raw*mul
        costs.append(float(width*abs(mul).sum()+estimates.sum()))
        magnitude.append(float(width*abs(mul).sum()))
        sign_products.append(float(abs(estimates).sum()))
        sizes.append((N-degree+1)*(N-3*period))
        sumq.append(float(abs(mul).sum()))
        normq.append(float(abs(tups).sum()))
    scale = EPS[0]*(abs(w[:N*N]).sum()+sum(a*b for a,b in zip(sumq,normq,strict=True)))+sum(magnitude)+sum(sign_products)
    pad = 8*np.finfo(float).eps*(N*N+sum(sizes)+20)*scale+2*ROW_OUTWARD_NM
    return residual,float(sum(costs)+pad)


def read_r72_shape(root,r72):
    r69 = checked_result(root/'round-69', R69_SHA)
    base = root/'round-69'/r69['best_witness_file']
    assert digest(base) == r72['R69_source_npz_sha256']
    record = r72['methods']['two_coefficients']
    p = root/'round-72'/record['certificate_npz']
    assert digest(p)==record['certificate_npz_sha256']
    with np.load(base,allow_pickle=False) as a,np.load(p,allow_pickle=False) as b:
        knots = [rat(x)/rat(SCALE_NM) for x in a['knots_nm']]
        np.testing.assert_array_equal(a['knots_nm'],b['knots_nm'])
        n = len(knots)-4
        u = to_matrix(a['readout_coefficients_nm'],(n,n))
        q = to_matrix(a['row_polynomial_coefficients_nm'],(n,3))
        for i,txt in zip(b['change_index'],b['changes_nm'],strict=True):
            u.flat[i] += decode(txt)
        t = decode(b['exact_radial_multiplier'])
    return knots,t*u,t*q


def cross_r72(shape,sites):
    knots,u,q=shape
    local = []
    for y,x in sites:
        ry,rx = basis_at(knots,NORMAL[y]),basis_at(knots,NORMAL[x])
        p = rat(NORMAL[x])
        total = sum(w*v*u[i,j] for i,w in ry for j,v in rx)
        local.append(total+sum(w*sum(q[i,k]*p**k for k in range(3)) for i,w in ry))
    return sum(rat(w)*v for w,v in zip(W,local,strict=True))


def replay_rank(record,fixed,a,radii,old,fold,support):
    center = fixed.center[108:]
    lower,upper = center[:,None]-support[:108,0,:]-PAD,center[:,None]+support[:108,1,:]+PAD
    assert np.all(lower <= fixed.truth[108:,None]+TOL) and np.all(upper >= fixed.truth[108:,None]-TOL)
    np.testing.assert_allclose(lower,record['individual_lower_nm_by_original_aperture'],atol=TOL,rtol=0)
    ranks,mix = order_rank(108)
    keep = np.asarray(fold['candidate_rows'])
    np.testing.assert_array_equal(keep,record['retained_rank_indices'])
    pair,lo,hi = pair_constraints(a[keep]*radii)
    side = (np.vstack([pair,old[:,keep]]),np.r_[lo,-support[108:,0,1]-RANK_PADDING],
            np.r_[hi,support[108:,1,1]+RANK_PADDING])
    bounds = (-support[keep,0,1]-PAD,support[keep,1,1]+PAD)
    levels = (lower[keep,1]-RANK_PADDING,upper[keep,1]+RANK_PADDING,
              rank_values(lower[:,1],ranks)-RANK_PADDING,rank_values(upper[:,1],ranks)+RANK_PADDING)
    _,rank = solve_rank(center[keep],np.eye(len(keep)),bounds,levels,ranks,mix,'min',side)
    assert rank['status']==record['rank_solver']['status']==0
    q = np.quantile(lower,.95,axis=0)
    expected = max(record['prior_second_fold_lower_nm'],q[1],rank['dual_signed_objective_nm']-SOLVER_MARGIN)
    np.testing.assert_allclose([q[0],q[1],expected],[record['nominal_individual_lower_nm'],record['robust_individual_lower_nm'],
                                                     record['robust_joint_lower_nm']],atol=3e-9,rtol=0)
    assert expected < 0. and not record['robust_positive_certified']
    return float(expected),rank['status']


def verify(run, archive):
    result = checked_result(run,RESULT_SHA)
    raw = digest(archive)
    own = Path(__file__).with_name('p95_cross_reference_design.py')
    assert raw == result['source_archive_sha256'] and digest(own)==result['program_sha256']
    assert digest(own.with_name('protocol.md'))==digest(run/'protocol.md')==result['protocol_sha256']
    assert digest(own.with_name('theory.md'))==result['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==result['checkpoint_sha256']
    stage = json.loads(ck.read_text())
    assert stage['stage']=='rank_replayed' and stage['methods']==result['methods']
    sweep = run/result['design_sweep_file']
    certificate = run/result['conditional_support_file']
    assert digest(sweep)==result['design_sweep_sha256']==stage['all_layouts_sha256']
    assert digest(certificate)==result['conditional_support_sha256']==stage['support_sha256']
    root = run.parent
    r72 = checked_result(root/'round-72',R72_SHA)
    r70 = checked_result(root/'round-70',R70_SHA)
    r65 = checked_result(root/'round-65',R65_SHA)
    assert json.loads((root/'round-72'/'archive_receipt.json').read_text())['results_sha256']==result['parent_result_sha256']==R72_SHA
    assert result['conditional_support_parent_R70_sha256']==R70_SHA
    assert result['original_readouts']==r72['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert result['actual_new_measurements']==0 and result['new_simulated_reference_count_per_design']==5
    assert result['first_fold_inherited_outer_nm']==r70['first_fold_inherited_outer_nm']
    assert result['fixed_cross_radius_nm']==25*PITCH_NM
    assert result['new_per_point_error_nm']==EPS[1] and result['nominal_contrast_halfwidth_nm']==.2 and result['robust_union_halfwidth_nm']==.4
    table = root/'round-39'/'nested_curvature_sources.csv'
    checked_result(root/'round-39',R39_SHA)
    checked_result(root/'round-55',R55_SHA)
    assert digest(table)==R39_SOURCES_SHA
    with table.open(newline='') as f:
        acquisitions = list(csv.DictReader(f))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as f:
        reused = list(csv.DictReader(f))
    assert len(acquisitions)==len({r['scan'] for r in acquisitions})==18
    assert {r['scan']:r['sensor_forward_id'] for r in acquisitions if float(r['size_um'])==1}==SOURCES
    assert len(reused)==4 and {r['original_acquisition']:r['sensor_forward'] for r in reused}==SOURCES

    r61,fixed,a,_,observed,ref,old = build_readouts(root/'round-65')
    radii = np.r_[np.full(N*N,EPS[0]),ref]
    layouts = placement_check(json.loads(sweep.read_text()),fixed,a,radii,r70)
    by_method = {}
    shape = read_r72_shape(root,r72)
    earlier = json.loads((root/'round-70'/'checkpoint.json').read_text())
    assert digest(root/'round-70'/'checkpoint.json')==r70['checkpoint_sha256']
    templates = source_arrays(root,r70,r65)
    caps = [r65['four_point_curvature_cap_nm']+ROW_OUTWARD_NM,r70['slow_mixed_physical_halfwidth_nm']+ROW_OUTWARD_NM]
    prior = np.array([[v['certified_support_nm'] for v in d['support']] for d in earlier['support']])
    with np.load(certificate,allow_pickle=False) as saved:
        directions = saved['ordered_direction_weights']
        np.testing.assert_array_equal(directions,np.vstack([np.eye(108),old]))
        for q in templates:
            np.testing.assert_array_equal(q['directions'],directions)
        for name,(selected,idx,b) in layouts.items():
            expected = result['methods'][name]
            assert expected['native_sites_yx']==selected['native_sites_yx']
            np.testing.assert_array_equal(idx,saved[f'{name}_old_weight_indices'])
            np.testing.assert_array_equal(b,saved[f'{name}_old_weights'])
            support = saved[f'{name}_supports_nm']
            multipliers = saved[f'{name}_multipliers']
            source = saved[f'{name}_origin']
            assert support.shape == multipliers.shape == source.shape == (120,2,2)
            points = np.asarray(selected['native_sites_yx'])
            y,x = points.T
            q0 = W@fixed.base[y*N+x]
            np.testing.assert_allclose(q0,expected['analytic_new_cross_nm'],atol=TOL,rtol=0)
            cond = float(b@observed[idx]-q0)
            np.testing.assert_allclose(cond,expected['old_minus_new_cross_nm'],atol=TOL,rtol=0)
            diff = cross_r72(shape,points)
            assert float(diff)==expected['R72_minus_analytic_new_cross_nm']
            assert abs(diff)>rat(.4) and not expected['R72_compatible_some_allowed_new_errors_cross_only']
            worst = 0.
            for k,d in enumerate(directions):
                for side,sign in enumerate((1.,-1.)):
                    raw_weights = sign*(d@a)
                    residual,cost = old_component(raw_weights,observed,templates,caps,2,k*2+side)
                    outer = [prior[k,side],float(abs(raw_weights)@radii),float(abs(residual)@radii+cost)]
                    np.testing.assert_allclose(min(outer[1:]),outer[0],atol=TOL,rtol=0)
                    for mode,halfwidth in enumerate((.2,.4)):
                        j = source[k,side,mode]
                        lam = multipliers[k,side,mode]
                        assert j in (0,1,2)
                        candidates = (raw_weights,residual)
                        if j==0:
                            assert lam==0.
                            rebuilt = outer[0]
                        else:
                            v = candidates[j-1][idx]
                            rebuilt = outer[j]+(min(0.,scalar_value(v,b,radii[idx],cond,halfwidth,lam)) if lam else 0.)
                        errors = [exact_piecewise_choice(c[idx],b,radii[idx],cond,halfwidth) for c in candidates]
                        optimal = min(outer[0],outer[1]+errors[0],outer[2]+errors[1])
                        np.testing.assert_allclose([rebuilt,optimal],support[k,side,mode],atol=2e-9,rtol=0)
                        worst = max(worst,abs(rebuilt-support[k,side,mode]))
            low,status = replay_rank(expected,fixed,a,radii,old,r61['fold_results'][1],support)
            updates = prior[:,:,None] - support
            by_method[name] = {'verified_robust_joint_lower_nm':low,'rank_status':status,
                               'support_replay_max_difference_nm':worst,
                               'changed_directions_nominal_robust':np.count_nonzero(updates>1e-8,axis=(0,1)).tolist(),
                               'largest_support_reduction_nominal_robust_nm':np.max(updates,axis=(0,1)).tolist(),
                               'R72_cross_distance_excess_over_robust_nm':float(abs(diff)-rat(.4))}
    toy = linprog([-1.,-2.],A_ub=[[1.,1.],[-1.,-1.]],b_ub=[.3,.1],bounds=[(-1,1)]*2,method='highs')
    assert toy.success and abs(-toy.fun-result['controls']['known_conditioned_box_support_nm'])<TOL
    assert not result['robust_certified_layouts'] and all(v['verified_robust_joint_lower_nm']<0 for v in by_method.values())
    return {'results_sha256':RESULT_SHA,'source_archive_sha256':raw,'verifier_sha256':digest(Path(__file__)),
            'program_sha256':digest(own),'protocol_sha256':result['protocol_sha256'],'theory_sha256':result['theory_sha256'],
            'checkpoint_sha256':digest(ck),'layout_sweep_sha256':digest(sweep),'support_sha256':digest(certificate),
            'original_acquisitions':len(acquisitions),'prior_R55_replays':len(reused),'new_real_acquisitions':0,
            'centers_replayed':216,'oriented_supports_per_layout_and_width':240,
            'old_original_second_fold_analytic_p95_nm':float(p95(fixed.truth.reshape(2,4,27))[1]),'methods':by_method}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
