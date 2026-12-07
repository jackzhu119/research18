"""Certify seven aperture lower supports outside the R74 witness family."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from math import inf, nextafter
from pathlib import Path
import signal
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import time_limit
from p95_full_cross_compatibility import ref_coordinates
from p95_global_curvature import DualReplay, FixedReadings, INNER_SECONDS
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import TOL
from verify_cross_reference import RESULT_SHA as R73_SHA
from verify_exact_segment import encode_step, rat
from verify_relative_drift import RESULT_SHA as R75_SHA
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_witness import RESULT_SHA as R62_SHA


PER_APERTURE_SECONDS = 2.5
ROWS = N*N
NE = rat(EPS[0])
RE = rat(EPS[1])
PHYSICAL_PAD = Fraction(1,10**10)


def ceil_float(value):
    return nextafter(float(value),inf)


def plane_x_residue(coords):
    """Unremoved x-plane response after fitting one secant per reference."""
    lines = [[i for i,(_,_,j) in enumerate(coords) if i_line==j] for i_line in range(5)]
    along = [y if j<3 else x for x,y,j in coords]
    residual = [Fraction(0)]*len(coords)
    fits = []
    for indices in lines:
        a,b = indices[0],indices[-1]
        t0,t1 = along[a],along[b]
        slopes = [(coords[b][k]-coords[a][k])/(t1-t0) for k in range(2)]
        offsets = [coords[a][k]-slopes[k]*t0 for k in range(2)]
        fits.append((t0,t1,slopes[0]))
        for i in indices:
            residual[i] = coords[i][0]-offsets[0]-slopes[0]*along[i]
            assert coords[i][1]==offsets[1]+slopes[1]*along[i]
    assert fits[0]==fits[2] and all(v==0 for v in residual[696:])
    rho = max(map(abs,residual))
    assert rho>0
    return [v/rho for v in residual],rho,fits


def lagrange(nodes,coordinate):
    answer = {}
    for i,x in enumerate(nodes):
        w = Fraction(1)
        for j,y in enumerate(nodes):
            if i!=j:
                w *= (coordinate-y)/(x-y)
        if w:
            answer[i] = w
    assert sum(answer.values())==1
    return answer


def reference_interpolation(g,coords,x):
    footprints = []
    for stencil in (g.transverse,g.anchors):
        xi = stencil.ix.reshape(-1,stencil.ix.shape[-1])
        yi = stencil.iy.reshape(-1,stencil.iy.shape[-1])
        for ix,iy in zip(xi,yi,strict=True):
            xx,yy,_ = coords[len(footprints)]
            wx = lagrange([x[i] for i in ix],xx)
            wy = lagrange([x[i] for i in iy],yy)
            footprints.append({int(iy[j])*N+int(ix[i]):a*b for i,a in wx.items() for j,b in wy.items()})
    assert len(footprints)==702
    return footprints


def physical_caps(fixed,coords,x,fits):
    """Caps after subtracting the affine part of the corner interpolant."""
    side = (x[-1]-x[0])*rat(SCALE_NM)
    bend = 2*sum(map(rat,fixed.caps))*side**2/8
    triple = coords[696:699]
    weights = [1,-2,1]
    for k in (0,1):
        assert sum(w*p[k] for w,p in zip(weights,triple,strict=True))==0
    mixed = abs(sum(w*p[0]*p[1] for w,p in zip(weights,triple,strict=True)))
    bilinear = (4*bend+8*RE)/mixed
    height = bend+bilinear*max(map(abs,x))**2
    samples = [x[0],x[N//2],x[-1]]
    poly = [Fraction(0)]*3
    for j,a in enumerate(samples):
        b,c = [v for i,v in enumerate(samples) if i!=j]
        denominator = (a-b)*(a-c)
        for i,v in enumerate((b*c,-b-c,Fraction(1))):
            poly[i] += (height+2*NE)*abs(v/denominator)
    ref = []
    for a,b,_ in fits:
        ref.extend([(height+2*RE)*(abs(a)+abs(b))/(b-a),2*(height+2*RE)/(b-a)])
    return poly,ref,2*height+4*RE,{'corner_interpolation_error_nm':float(bend),
                                   'fast_reference_mixed_moment':float(mixed),
                                   'mixed_coefficient_bound_nm':float(bilinear),
                                   'bounded_part_of_height_nm':float(height)}


class ReadoutOuter:
    def __init__(self,fixed,layouts):
        self.fixed = fixed
        self.x = list(map(rat,NORMAL))
        self.coords = ref_coordinates(fixed.geometry)
        self.ref_maps = reference_interpolation(fixed.geometry,self.coords,self.x)
        direct = {int(y)*N+int(x) for v in layouts.values() for y,x in v['native_sites_yx']}
        self.pixels = sorted(direct.union(*(v.keys() for v in self.ref_maps)))
        self.pixel_index = {v:j for j,v in enumerate(self.pixels)}
        self.ref_start = len(self.pixels)+3*N
        self.tilt_index = self.ref_start+10
        self.width = self.tilt_index+1
        self.theta_signals,self.rho,fits = plane_x_residue(self.coords)
        self.span = fits[0][1]-fits[0][0]
        self.stress = list(map(rat,fixed.error))
        self.analytic = list(map(rat,fixed.base))
        poly,ref,tilt,self.geometric_caps = physical_caps(fixed,self.coords,self.x,fits)
        self.exact_caps = [NE]*len(self.pixels)+poly*N+ref+[tilt]
        self.bounds = np.array(list(map(ceil_float,self.exact_caps)))
        self.gauge_test = np.zeros(self.width)
        self.gauge_test[:len(self.pixels)] = fixed.error[self.pixels]
        self.x_basis = [(1,x,x*x) for x in self.x]

    def height(self,footprint,project_pixel_errors=False):
        """Return a constant and sparse coefficients for the sampled difference surface."""
        constant = Fraction(0)
        terms = defaultdict(Fraction)
        for pixel,w in footprint.items():
            yy,xx = divmod(pixel,N)
            start = len(self.pixels)+3*yy
            constant += w*self.stress[pixel]
            if pixel in self.pixel_index:
                terms[self.pixel_index[pixel]] -= w
            else:
                assert project_pixel_errors
                constant -= NE*abs(w)
            for k,v in enumerate(self.x_basis[xx]):
                terms[start+k] -= w*v
        return constant,terms

    def original_constraints(self):
        for i,((x,y,j),footprint) in enumerate(zip(self.coords,self.ref_maps,strict=True)):
            center,weights = self.height(footprint)
            weights[self.ref_start+2*j] += 1
            weights[self.ref_start+2*j+1] += y if j<3 else x
            weights[self.tilt_index] += self.theta_signals[i]
            offset = self.stress[ROWS+i]+rat(self.fixed.base_transfer_error[ROWS+i])-center
            room = RE+rat(self.fixed.transfer_caps[i])+PHYSICAL_PAD
            yield weights,offset,room
        for row in self.pixels:
            for axis,step in enumerate((1,N)):
                if axis==0 and row%N+2>=N:
                    continue
                footprint = {row:1,row+step:-2,row+2*step:1}
                if not all(i in self.pixel_index for i in footprint):
                    continue
                center,weights = self.height(footprint)
                center += sum(w*self.analytic[i] for i,w in footprint.items())
                yield weights,-center,rat(self.fixed.caps[axis])*rat(PITCH_NM)**2+PHYSICAL_PAD

    def added_constraints(self,sites,relative):
        indices = [int(y)*N+int(x) for y,x in sites]
        arms = [
            {indices[0]:-1,indices[1]:Fraction(1,2),indices[2]:Fraction(1,2)},
            {indices[0]:-1,indices[3]:Fraction(1,2),indices[4]:Fraction(1,2)},
            {i:Fraction(1,2) if j<3 else Fraction(-1,2) for j,i in enumerate(indices) if j},
        ]
        for a in arms:
            center,weights = self.height(a)
            yield weights,-center,4*RE
        if relative:
            yield {self.ref_start+1:-self.span,self.ref_start+5:self.span},Fraction(0),2*RE

    def encode(self, rows):
        indices,values,indptr,rhs = [],[],[0],[]
        max_enlargement = 0.
        for vector,offset,halfwidth in rows:
            compact = [(j,v) for j,v in sorted(vector.items()) if v]
            coefficients = [(j,float(v)) for j,v in compact]
            error = sum(abs(rat(f)-v)*rat(self.bounds[j]) for (j,v),(_,f) in zip(compact,coefficients,strict=True))
            for s in (1,-1):
                exact = halfwidth+s*offset
                end = ceil_float(exact+error)
                max_enlargement = max(max_enlargement,float(rat(end)-exact))
                rhs.append(end)
                indices.extend(j for j,_ in coefficients)
                values.extend(s*v for _,v in coefficients)
                indptr.append(len(indices))
        matrix = csr_matrix((values,indices,indptr),shape=(len(rhs),self.width))
        return matrix,np.array(rhs),max_enlargement

    def objective(self, aperture):
        weights = self.fixed.aperture[108+aperture]
        raw,coef = self.height({int(i):rat(v) for i,v in zip(weights.indices,weights.data,strict=True)},
                               project_pixel_errors=True)
        c = np.zeros(self.width)
        error = Fraction(0)
        for i,v in coef.items():
            c[i] = float(v)
            error += abs(rat(c[i])-v)*rat(self.bounds[i])
        raw += rat(self.fixed.truth[108+aperture])
        return c,-ceil_float(-raw+error)


def model_digest(A,b,limits):
    h = hashlib.sha256()
    for item in (np.asarray(A.shape,dtype=np.int64),A.indptr,A.indices,A.data,b,limits):
        h.update(item.tobytes())
    return h.hexdigest()


def save_duals(output,pixels,certificates):
    path = output/'full-model-support-duals.npz'
    temporary = path.with_name('.full-model-support-duals.npz')
    np.savez_compressed(temporary,retained_native_pixels=np.asarray(pixels),**certificates)
    temporary.replace(path)
    return {'dual_npz':path.name,'dual_sha256':digest(path)}


def controls():
    # Omit one genuinely independent coordinate and replay the remaining dual.
    matrix = csr_matrix([[1.]])
    b = np.array([.25])
    dual = DualReplay(matrix,b,np.array([1.]))
    retained,terms = dual.lower(np.array([-1.]),np.array([-1.]))
    projected = retained-.2
    assert -.450002<projected<=-.45
    return {'exact_small_lower_nm':-.45,'computed_safe_small_lower_nm':float(projected),
            'eliminated_coordinate_cost_nm':.2,'dual_box_loss_nm':terms['stationarity_residual_box_loss_nm']}


def execute(parent,previous,output,base):
    root = parent.parent
    r70 = checked_result(root/'round-70',R70_SHA)
    r73 = checked_result(root/'round-73',R73_SHA)
    r62 = checked_result(root/'round-62',R62_SHA)
    sites = root/'round-73'/r73['design_sweep_file']
    assert digest(sites)==r73['design_sweep_sha256']
    focus = json.loads(sites.read_text())['old_frozen_seven_indices']
    assert len(focus)==len(set(focus))==7
    old = np.asarray(r70['second_fold_mixed_ranking']['lower_array_nm'])
    fix = FixedReadings(r62)
    model = ReadoutOuter(fix,previous['methods'])
    assert float(model.span)==previous['common_calibration_span_normalized']
    common,limits,rounding = model.encode(model.original_constraints())
    c = {i:model.objective(i) for i in focus}
    setup = {'retained_pixel_error_count':len(model.pixels),'original_rows_in_relaxation':common.shape[0],
             'projected_pixel_error_count':ROWS-len(model.pixels),'active_variable_count':model.width,
             'selected_second_fold_indices':focus,'max_outward_row_conversion_nm':rounding,
             'unrounded_x_plane_reference_residue_max':encode_step(model.rho),
             'common_system_sha256':model_digest(common,limits,model.bounds),**model.geometric_caps}
    records,certificates = {},{}
    atomic_json(output/'checkpoint.json',{**base,'stage':'matrix_built',**setup,'methods':records})
    for layout,prior in previous['methods'].items():
        assert prior['native_sites_yx']==r73['methods'][layout]['native_sites_yx']
        records[layout] = {}
        for key,relative in (('mean',False),('relative',True)):
            more,b_more,pad = model.encode(model.added_constraints(prior['native_sites_yx'],relative))
            A = vstack((common,more),format='csr')
            rhs = np.r_[limits,b_more]
            assert np.max(A@model.gauge_test-rhs)<TOL
            replay = DualReplay(A,rhs,model.bounds)
            fitting = []
            old_lower = prior['any_allowed_new_error']['full_model_minimum_bracket_nm'][0]
            for i in focus:
                co,constant = c[i]
                fit = linprog(co,A_ub=A,b_ub=rhs,bounds=np.c_[-model.bounds,model.bounds],method='highs-ipm',
                              options={'time_limit':PER_APERTURE_SECONDS})
                q = getattr(getattr(fit,'ineqlin',None),'marginals',None)
                row = {'index':i,'solver_status':int(fit.status),'solver_message':fit.message,
                       'old_individual_lower_nm':float(old[i]),'individual_lower_nm':float(old[i])}
                if q is not None and np.all(np.isfinite(q)):
                    raw,terms = replay.lower(co,q)
                    certified = constant+raw
                    assert certified<=fix.truth[108+i]+TOL
                    idx = np.flatnonzero(q)
                    name = f'{layout}_{key}_{i}'
                    certificates[name+'_indices'] = idx
                    certificates[name+'_weights'] = q[idx]
                    row.update({'linear_dual_lower_nm':float(certified),'dual_key':name,
                                'individual_lower_nm':float(max(old[i],certified)),**terms})
                fitting.append(row)
                records[layout][key] = {'rows':fitting,'system_sha256':model_digest(A,rhs,model.bounds),
                                        'added_rows':more.shape[0],'max_added_outward_rounding_nm':pad}
                atomic_json(output/'checkpoint.json',{**base,'stage':'seven_supports',**setup,'methods':records})
            low = sorted(v['individual_lower_nm'] for v in fitting)
            seven = nextafter(float((7*rat(low[0])+13*rat(low[1]))/20),-inf)
            bound = float(max(old_lower,seven))
            witness = (prior['any_allowed_new_error']['relative_calibration']['p95_nm'][1] if relative else
                       prior['any_allowed_new_error']['mean_calibration']['p95_nm'][1])
            assert bound<=witness+TOL
            records[layout][key].update({'p95_seven_apertures_lower_nm':seven,'certified_p95_lower_nm':bound,
                                         'prior_lower_nm':old_lower,'known_attainable_upper_nm':witness,
                                         'strictly_positive_certified':bound>0})
            dual_archive = save_duals(output,model.pixels,certificates)
            atomic_json(output/'checkpoint.json',{**base,'stage':'method_completed',**setup,
                                                 **dual_archive,'methods':records})
            print(json.dumps({'layout':layout,'calibration':key,'dual_count':sum('dual_key' in v for v in fitting),
                              'lower_nm':bound}),flush=True)
    return {**setup,'methods':records,**dual_archive,
            'first_fold_outer_nm':previous['original_p95_first_fold_outer_nm'],'new_real_acquisitions':0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    old = checked_result(args.parent,R75_SHA)
    receipt = json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R75_SHA and receipt['verification_sha256']==digest(args.parent/'verification.json')
    protocol = Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    base = {'parent_result_sha256':R75_SHA,'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'raw_data_sha256':old['source_archive_sha256'],
            'original_readouts':old['original_readouts'],'fixed_budget_seconds':INNER_SECONDS,
            'aperture_budget_seconds':PER_APERTURE_SECONDS,'controls':controls()}
    atomic_json(args.output/'checkpoint.json',{**base,'stage':'controls_checked'})
    signal.signal(signal.SIGALRM,time_limit)
    signal.setitimer(signal.ITIMER_REAL,INNER_SECONDS)
    try:
        result = execute(args.parent,old,args.output,base)
        result['certification_status'] = 'completed'
    except TimeoutError:
        result = {'certification_status':'budget_exhausted','new_real_acquisitions':0}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    atomic_json(args.output/'results.json',{**base,**result,'checkpoint_sha256':digest(args.output/'checkpoint.json'),
                'elapsed_seconds':time.monotonic()-started})


if __name__=='__main__':
    main()
