"""Test two equal-budget five-point AFM reference layouts for robust P95 sign."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import (CUTOFF, RANK_PADDING, SIDE_SECONDS, SOLVER_MARGIN, order_rank,
                       pair_constraints, rank_values, solve_rank)
from p95_curvature_support import ROW_OUTWARD_NM
from p95_exact_segment_repair import time_limit
from p95_global_curvature import INNER_SECONDS, NATIVE_NM
from p95_robust_transfer import raw_influence
from p95_slow_curvature_support import explicit_joint_upper, mixed_difference, subtract_fast, subtract_slow
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import K, NORMAL, SCALE_NM, X, Y
from reference_lines import COARSE_PIXELS, TOL, p95
from verify_curvature_support import RESULT_SHA as R65_SHA, build_readouts, direct_third_difference
from verify_exact_segment import basis_at, decode, rat, to_matrix
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_two_coefficient import RESULT_SHA as R72_SHA


COEFFICIENTS = np.array([-1.,.25,.25,.25,.25])
LAYOUTS = {'original_axes':((0,25),(25,0)), 'rotated_axes':((15,20),(20,-15))}
HALFWIDTH_NM = float(abs(COEFFICIENTS).sum()*EPS[1])
SAFE_PAD = 4*ROW_OUTWARD_NM


def conditional_cut(a, b, radii, offset, halfwidth):
    """Best scalar dual multiplier and its update on the nonzero support of b."""
    roots = np.r_[a/b,0.]
    weights = np.r_[radii*abs(b),halfwidth]
    need = (weights.sum()-offset)*.5
    assert -TOL <= need <= weights.sum()+TOL
    indices = np.argsort(roots,kind='stable')
    choice = int(np.searchsorted(weights[indices].cumsum(),need,side='left'))
    lam = float(roots[indices[min(choice,len(indices)-1)]])
    changed = np.abs(a-lam*b)
    update = float(radii@(changed-abs(a)) + lam*offset + abs(lam)*halfwidth)
    magnitude = (radii@(changed+abs(a)+abs(lam*b)) + abs(lam)*(abs(offset)+halfwidth))
    padding = 16*np.finfo(float).eps*(len(a)+8)*magnitude+SAFE_PAD
    return min(0.,update+padding),lam if update+padding < 0 else 0.


def small_controls():
    a,b,r = np.array([1.,2.]),np.ones(2),np.ones(2)
    c,w = .1,.2
    step,lam = conditional_cut(a,b,r,c,w)
    result = linprog(-a,A_ub=[b,-b],b_ub=[c+w,w-c],bounds=[(-1,1)]*2,method='highs')
    assert result.success and lam == 1.
    np.testing.assert_allclose(abs(a)@r+step,-result.fun,atol=2e-9,rtol=0)
    # These integer-coordinate arms give zero response to any harmonic quadratic.
    for vectors in LAYOUTS.values():
        xy = np.array([(0,0),vectors[0],tuple(-i for i in vectors[0]),vectors[1],tuple(-i for i in vectors[1])])
        y,x = xy.T
        assert COEFFICIENTS@(x*x-y*y) == COEFFICIENTS@(x*y) == 0.
    return {'known_conditioned_box_support_nm':-float(result.fun),'scalar_multiplier':lam,
            'both_layouts_cancel_harmonic_quadratics':True,'nominal_halfwidth_nm':HALFWIDTH_NM}


def native_site(coarse):
    site = COARSE_PIXELS[coarse]
    return int(np.ceil(site-.5))


def cross_positions(y, x, placement):
    a,b = map(np.asarray,LAYOUTS[placement])
    points = np.array([y,x])+np.vstack([np.zeros(2,dtype=int),a,-a,b,-b])
    assert points.min() >= 0 and points.max() < N
    return points


def cross_weights(fixed, sites):
    yy,xx = sites.T
    assert np.all(np.isin(yy,fixed.geometry.active))
    density = np.zeros((N,N))
    density[yy,xx] = COEFFICIENTS
    normalized = NORMAL[yy], NORMAL[xx]
    y,x = normalized
    s = x-K*y
    gauge = s*y+K/(1+K**2)*s**2
    np.testing.assert_allclose(COEFFICIENTS@np.array([np.ones(5),x,y,gauge]).T,0.,atol=TOL,rtol=0)
    b = raw_influence(fixed.geometry,density)
    original_gauge = fixed.raster_drift.T@b[:N*N]
    reference_gauge = fixed.reference_drift.T@b[N*N:]
    cancel = float(max(np.max(abs(original_gauge)),np.max(abs(reference_gauge))))
    assert cancel < TOL
    support = np.flatnonzero(b)
    return support,b[support],cancel


def select_designs(fixed, a, radii, old_lower):
    focus = np.argsort(-old_lower,kind='stable')[:7]
    radii_before = abs(a[focus])@radii
    selected = {}
    table = []
    for placement in LAYOUTS:
        for row in range(TEST[1].start,TEST[1].stop):
            for col in range(COLS.start,COLS.stop):
                s = cross_positions(native_site(row),native_site(col),placement)
                active,b,cancel = cross_weights(fixed,s)
                after = radii_before + np.array([conditional_cut(a[i,active],b,radii[active],0.,HALFWIDTH_NM)[0]
                                                for i in focus])
                info = {'layout':placement,'coarse_center':[row,col],'native_sites_yx':s.tolist(),
                        'mean_frozen_seven_halfwidth_nm':float(after.mean()),
                        'frozen_seven_halfwidths_nm':after.tolist(),'gauge_residual':cancel}
                table.append(info)
                if placement not in selected or info['mean_frozen_seven_halfwidth_nm'] < selected[placement][0]['mean_frozen_seven_halfwidth_nm']:
                    selected[placement] = info,active,b
    assert len(table) == 216
    return selected,table,focus.tolist(),radii_before.tolist()


class ArchiveSupport:
    def __init__(self, root, r70, observed):
        r65 = checked_result(root/'round-65',R65_SHA)
        p1 = root/'round-65'/r65['certificate']['file']
        assert digest(p1) == r65['certificate']['sha256'] == r70['fast_npz_sha256']
        p2 = root/'round-70'/r70['certificate']['file']
        assert digest(p2) == r70['certificate']['sha256']
        self.fast_data,self.slow_data = [self.arrays(p) for p in (p1,p2)]
        self.directions = self.fast_data.pop('directions')
        np.testing.assert_array_equal(self.directions,self.slow_data.pop('directions'))
        ck = root/'round-70'/'checkpoint.json'
        assert digest(ck) == r70['checkpoint_sha256']
        self.previous = json.loads(ck.read_text())['support']
        self.fast = r65['four_point_curvature_cap_nm']+ROW_OUTWARD_NM
        self.slow = r70['slow_mixed_physical_halfwidth_nm']+ROW_OUTWARD_NM
        self.stride = r70['stencil_x_stride']
        raster = observed[:N*N].reshape(N,N)
        self.dx = direct_third_difference(raster)
        self.dy = mixed_difference(raster,self.stride)

    @staticmethod
    def arrays(path):
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in ('directions','offsets','flat_index','signed_multiplier')}

    @staticmethod
    def multipliers(source, row, shape):
        lo,hi = source['offsets'][row:row+2]
        matrix = np.zeros(shape)
        matrix.ravel()[source['flat_index'][lo:hi]] = source['signed_multiplier'][lo:hi]
        return matrix

    def get(self, index, a, radii):
        qx = self.multipliers(self.fast_data,index,self.dx.shape)
        qy = self.multipliers(self.slow_data,index,self.dy.shape)
        native = a[:N*N].reshape(N,N)
        updated = a.copy()
        updated[:N*N] = subtract_slow(subtract_fast(native,qx),qy,self.stride).ravel()
        cost,pad = explicit_joint_upper(native,self.dx,self.dy,qx,qy,self.fast,self.slow,self.stride)
        archived = self.previous[index//2]['support'][index%2]['certified_support_nm']
        total = cost+pad+abs(a[N*N:])@radii[N*N:]
        np.testing.assert_allclose(min(total,abs(a)@radii),archived,atol=TOL,rtol=0)
        return updated,float(total),archived


def support_bounds(a, radii, archive, designs):
    proof = {label:{'supports_nm':[],'multipliers':[],'origin':[]} for label in designs}
    for k,d in enumerate(archive.directions):
        weights = d@a
        for slot,sign in enumerate((1.,-1.)):
            original = sign*weights
            raw_base = float(abs(original)@radii)
            residual,after_curvature,previous = archive.get(2*k+slot,original,radii)
            for label,data in designs.items():
                active,b,shift = data
                values,coefficients,origins = [],[],[]
                for h in (HALFWIDTH_NM,2*HALFWIDTH_NM):
                    v0,lam0 = conditional_cut(original[active],b,radii[active],shift,h)
                    v1,lam1 = conditional_cut(residual[active],b,radii[active],shift,h)
                    bound,lam,source = min(((previous,0.,0),(raw_base+v0,lam0,1),
                                            (after_curvature+v1,lam1,2)),key=lambda z:z[0])
                    values.append(bound)
                    coefficients.append(lam)
                    origins.append(source)
                proof[label]['supports_nm'].append(values)
                proof[label]['multipliers'].append(coefficients)
                proof[label]['origin'].append(origins)
    return {label:{k:np.asarray(v).reshape(120,2,2) for k,v in table.items()} for label,table in proof.items()}


def ranked_lower(fixed,a,radii,old_directions,supports,fold,r70):
    center = fixed.center[108:]
    lower = center[:,None]-supports[:108,0,:]-SAFE_PAD
    upper = center[:,None]+supports[:108,1,:]+SAFE_PAD
    truth = fixed.truth[108:]
    assert np.all(lower<=truth[:,None]+TOL) and np.all(upper>=truth[:,None]-TOL)
    signed = old_directions@(center-truth)
    assert np.all(signed[:,None]<=supports[108:,0,:]+TOL) and np.all(-signed[:,None]<=supports[108:,1,:]+TOL)
    r70_lower = r70['second_fold_combined_outer_nm'][0]
    independent = np.quantile(lower,CUTOFF,axis=0)
    rank,mix = order_rank(len(center))
    keep = np.asarray(fold['candidate_rows'])
    pairs,pair_low,pair_high = pair_constraints(a[keep]*radii)
    shifted = supports[:108,:,1]
    rank_limits = (lower[keep,1]-RANK_PADDING,upper[keep,1]+RANK_PADDING,
                   rank_values(lower[:,1],rank)-RANK_PADDING,rank_values(upper[:,1],rank)+RANK_PADDING)
    sides = (np.vstack([pairs,old_directions[:,keep]]),np.r_[pair_low,-supports[108:,0,1]-RANK_PADDING],
             np.r_[pair_high,supports[108:,1,1]+RANK_PADDING])
    var = (-shifted[keep,0]-SAFE_PAD,shifted[keep,1]+SAFE_PAD)
    _,state = solve_rank(center[keep],np.eye(len(keep)),var,rank_limits,rank,mix,'min',sides)
    dual = state['dual_signed_objective_nm']
    safe = float(max(r70_lower,independent[1],dual-SOLVER_MARGIN if dual is not None else r70_lower))
    true_p95 = float(p95(fixed.truth.reshape(2,4,27))[1])
    assert safe <= true_p95+TOL
    return {'prior_second_fold_lower_nm':r70_lower,'nominal_individual_lower_nm':float(independent[0]),
            'nominal_lower_with_prior_nm':float(max(independent[0],r70_lower)),
            'robust_individual_lower_nm':float(independent[1]),'robust_joint_lower_nm':safe,
            'robust_positive_certified':safe>0,'retained_rank_indices':keep.tolist(),
            'rank_solver':state,'analytic_truth_p95_nm':true_p95,
            'individual_lower_nm_by_original_aperture':lower.tolist()}


def r72_contrast(root,parent,sites):
    candidate = parent['methods']['two_coefficients']
    cert = root/'round-72'/candidate['certificate_npz']
    assert digest(cert) == candidate['certificate_npz_sha256']
    r69 = checked_result(root/'round-69',R69_SHA)
    wav = root/'round-69'/r69['best_witness_file']
    assert digest(wav) == parent['R69_source_npz_sha256']
    with np.load(wav,allow_pickle=False) as data, np.load(cert,allow_pickle=False) as correction:
        knots = [rat(v)/rat(SCALE_NM) for v in data['knots_nm']]
        np.testing.assert_array_equal(data['knots_nm'],correction['knots_nm'])
        n = len(knots)-4
        u = to_matrix(data['readout_coefficients_nm'],(n,n))
        q = to_matrix(data['row_polynomial_coefficients_nm'],(n,3))
        for i,change in zip(correction['change_index'].tolist(),correction['changes_nm'].tolist(),strict=True):
            u.flat[i] += decode(change)
        t = decode(correction['exact_radial_multiplier'].tolist())
    values = []
    for y,x in sites:
        ry,rx = basis_at(knots,NORMAL[y]),basis_at(knots,NORMAL[x])
        code_x = rat(NORMAL[x])
        z = sum(w*v*u[i,j] for i,w in ry for j,v in rx)
        z += sum(w*sum(q[i,j]*code_x**j for j in range(3)) for i,w in ry)
        values.append(t*z)
    diff = sum(rat(w)*v for w,v in zip(COEFFICIENTS,values,strict=True))
    return {'R72_minus_analytic_new_cross_nm':float(diff),
            'R72_compatible_nominal_cross_only':abs(diff)<=rat(HALFWIDTH_NM),
            'R72_compatible_some_allowed_new_errors_cross_only':abs(diff)<=rat(2*HALFWIDTH_NM)}


def run(parent,r72,output,base):
    root = parent.parent
    r70 = checked_result(root/'round-70',R70_SHA)
    r61,fixed,a,identity,observed,ref_cap,old_directions = build_readouts(root/'round-65')
    assert r70['second_fold_combined_outer_nm'][0] == r72['full_model_second_fold_minimum_bracket_nm'][0]
    assert r70['original_readouts'] == r72['original_readouts']
    radii = np.r_[np.full(N*N,EPS[0]),ref_cap]
    old_lower = np.asarray(r70['second_fold_mixed_ranking']['lower_array_nm'])
    selected,table,focus,original_radii = select_designs(fixed,a,radii,old_lower)
    designed = output/'layout-sweep.json'
    atomic_json(designed,{'old_frozen_seven_indices':focus,'old_halfwidths_nm':original_radii,'candidates':table,
                          'selected':{k:v[0] for k,v in selected.items()}})
    atomic_json(output/'checkpoint.json',{**base,'stage':'layouts_locked','all_layouts_sha256':digest(designed)})

    conditioned,new_data = {},{}
    for label,(info,index,b) in selected.items():
        sites = np.asarray(info['native_sites_yx'])
        ys,xs = sites.T
        flat = ys*N+xs
        g = fixed.geometry
        existing_reference = np.c_[np.r_[g.ty.ravel(),g.zy.ravel()],np.r_[g.tx.ravel(),g.zx.ravel()]]
        assert not any(np.any(np.all(existing_reference==[NORMAL[y],NORMAL[x]],axis=1)) for y,x in sites)
        true = float(COEFFICIENTS@fixed.base[flat])
        old = float(b@observed[index])
        shift = old-true
        expected = float(b@(fixed.error+fixed.base_transfer_error)[index])
        np.testing.assert_allclose(shift,expected,atol=TOL,rtol=0)
        assert abs(shift) <= abs(b)@radii[index]+TOL
        physical_sites = np.c_[NATIVE_NM[ys],NATIVE_NM[xs]]
        conditioned[label] = index,b,shift
        new_data[label] = {**info,'physical_sites_yx_nm':physical_sites.tolist(),
                           'simulated_nominal_five_heights_nm':fixed.base[flat].tolist(),
                           'observed_old_cross_nm':old,'analytic_new_cross_nm':true,
                           'old_minus_new_cross_nm':shift,'number_of_old_linear_influence_terms':len(index),
                           **r72_contrast(root,r72,sites)}

    archived = ArchiveSupport(root,r70,observed)
    np.testing.assert_array_equal(archived.directions,np.vstack([np.eye(108),old_directions]))
    support = support_bounds(a,radii,archived,conditioned)
    path = output/'cross-reference-supports.npz'
    arrays = {}
    for label,table in support.items():
        for name,v in table.items():
            arrays[f'{label}_{name}'] = v
        indices,b,_ = conditioned[label]
        arrays[f'{label}_old_weight_indices'] = indices
        arrays[f'{label}_old_weights'] = b
    np.savez_compressed(path,ordered_direction_weights=archived.directions,**arrays)
    r72_certificate = r72['methods']['two_coefficients']
    with np.load(parent/r72_certificate['certificate_npz'],allow_pickle=False) as compatible:
        r72_shift = archived.directions@(fixed.center[108:]-compatible['depths_nm'].reshape(2,108)[1])
    methods = {}
    for label in LAYOUTS:
        for mode,key in enumerate(('R72_compatible_nominal_cross_only','R72_compatible_some_allowed_new_errors_cross_only')):
            if new_data[label][key]:
                h = support[label]['supports_nm'][:,:,mode]
                assert np.all(r72_shift<=h[:,0]+TOL) and np.all(-r72_shift<=h[:,1]+TOL)
        ranked = ranked_lower(fixed,a,radii,old_directions,support[label]['supports_nm'],r61['fold_results'][1],r70)
        methods[label] = {**new_data[label],**ranked}
        print(json.dumps({'layout':label,'robust_joint_lower_nm':ranked['robust_joint_lower_nm'],
                          'status':ranked['rank_solver']['status']}),flush=True)
        atomic_json(output/'checkpoint.json',{**base,'stage':'rank_replayed','methods':methods,
                                             'all_layouts_sha256':digest(designed),'support_sha256':digest(path)})
    return {'new_simulated_reference_count_per_design':5,'old_reference_count':702,
            'one_cross_contrast_per_design':True,'actual_new_measurements':0,'fixed_cross_radius_nm':25*PITCH_NM,
            'new_per_point_error_nm':float(EPS[1]),'nominal_contrast_halfwidth_nm':HALFWIDTH_NM,
            'robust_union_halfwidth_nm':2*HALFWIDTH_NM,'budget_per_layout_rank_seconds':SIDE_SECONDS,
            'first_fold_inherited_outer_nm':r70['first_fold_inherited_outer_nm'],'methods':methods,
            'design_sweep_file':designed.name,'design_sweep_sha256':digest(designed),
            'conditional_support_file':path.name,'conditional_support_sha256':digest(path),
            'conditional_support_parent_R70_sha256':R70_SHA,'prior_linear_readout_identity':identity,
            'robust_certified_layouts':[k for k in methods if methods[k]['robust_positive_certified']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    parent = checked_result(args.parent,R72_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256'] == R72_SHA and parent['same_observation_improved_upper_adopted']
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R72_SHA,'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'source_archive_sha256':parent['source_archive_sha256'],
            'fixed_budget_seconds':INNER_SECONDS,'original_readouts':parent['original_readouts'],'controls':small_controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_passed'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,INNER_SECONDS)
    try:
        report = run(args.parent,parent,args.output,base)
        report['certification_status'] = 'completed'
    except TimeoutError:
        report = {'certification_status':'budget_exhausted','robust_certified_layouts':[]}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**report,'elapsed_seconds':time.monotonic()-started,
                'checkpoint_sha256':digest(args.output/'checkpoint.json')})
    print(json.dumps({'certification_status':report['certification_status'],
                      'robust_certified_layouts':report['robust_certified_layouts']}),flush=True)


if __name__ == '__main__':
    main()
