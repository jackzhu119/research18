"""Search for a continuous whole-field witness with a certified native error box."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, kron, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import order_rank
from p95_global_curvature import FixedReadings, INNER_SECONDS, NATIVE_NM, READ_MARGIN_NM, SplineDesign
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import NORMAL, SCALE_NM
from reference_lines import TOL, endpoints, p95
from verify_error_distance import RESULT_SHA as R66_SHA
from verify_global import RESULT_SHA as R63_SHA
from verify_witness import RESULT_SHA as R62_SHA


def coefficient_boxes(basis, initial, epsilon):
    columns=basis.tocsc()
    columns.eliminate_zeros()
    assert np.all(columns.data>=0.)
    assert np.max(abs(np.asarray(basis.sum(axis=1)).ravel()-1.)) < TOL
    lower,upper=[],[]
    for start,end in zip(columns.indptr[:-1],columns.indptr[1:],strict=True):
        assert end>start
        block=initial[columns.indices[start:end]]
        lower.append(float(np.max(block-epsilon)))
        upper.append(float(np.min(block+epsilon)))
    assert min(upper)>=0. and max(lower)<=0.
    return np.array(lower),np.array(upper)


def x_polynomial_coefficients(knots):
    left,middle,right=knots[1:-3],knots[2:-2],knots[3:-1]
    t=(left+middle+right)/3.
    t2=(left*middle+left*right+middle*right)/3.
    return np.c_[np.ones_like(t),t,t2]


class PhysicalModel:
    def __init__(self, readings):
        self.readings=readings
        self.spline=s=SplineDesign(readings)
        self.width=s.count**2
        self.nuisance_columns=3*s.count
        self.ys=csr_matrix(BSpline.design_matrix(NATIVE_NM,s.knots,3))
        cp=x_polynomial_coefficients(s.knots/SCALE_NM)
        sample=np.polynomial.polynomial.polyvander(NORMAL,2)
        np.testing.assert_allclose(self.ys@cp,sample,rtol=0,atol=TOL)
        self.polynomial_to_surface=kron(eye(s.count),csr_matrix(cp),format='csr')
        self.surface=hstack([eye(self.width,format='csr'),self.polynomial_to_surface],format='csr')
        self.lo,self.hi=coefficient_boxes(s.native,readings.error[:N*N],EPS[0])
        g=readings.geometry
        y=np.r_[g.ty.ravel(),g.zy.ravel()]
        x=np.r_[g.tx.ravel(),g.zx.ravel()]
        yn=BSpline.design_matrix(SCALE_NM*y,s.knots,3)
        patterns=np.vstack([np.ones(s.count),np.linspace(-1.,1.,s.count),np.cos(np.arange(s.count))]).T
        on_reference=np.sum((yn@patterns)*np.polynomial.polynomial.polyvander(x,2),axis=1)
        check=s.reference@(self.polynomial_to_surface@patterns.ravel())
        self.reference_polynomial_replay_nm=float(np.max(abs(on_reference-check)))
        np.testing.assert_allclose(on_reference,check,rtol=0,atol=TOL)

    def solve(self, groups):
        read=self.readings
        s=self.spline
        ref=hstack([s.reference@self.surface,read.reference_drift],format='csr')
        curve=hstack([s.curvature@self.surface,csr_matrix((s.curvature.shape[0],10))],format='csr')
        measured=vstack([ref,-ref,curve,-curve],format='csr')
        cap=read.raw_caps[N*N:]-READ_MARGIN_NM
        ref_signal=read.error[N*N:]
        margin=s.cap-s.base_envelope-READ_MARGIN_NM/PITCH_NM**2
        measured_rhs=np.r_[cap+ref_signal,cap-ref_signal,margin,margin]
        sel=np.concatenate(groups)
        flags=np.repeat(np.arange(2),[len(q) for q in groups])
        epigraph=csr_matrix((-np.ones(len(sel)),(np.arange(len(sel)),flags)),shape=(len(sel),2))
        response=read.aperture[108+sel] @ s.native @ self.surface
        target=hstack([response,csr_matrix((len(sel),10)),epigraph],format='csr')
        A=vstack([hstack([measured,csr_matrix((measured.shape[0],2))]),target],format='csr')
        b=np.r_[measured_rhs,-read.truth[108+sel]]
        bounds=list(zip(self.lo,self.hi,strict=True))+[(None,None)]*(self.nuisance_columns+12)
        for gauge in (0,1,3*(s.count-1)):
            bounds[self.width+gauge]=(0.,0.)
        objective=np.r_[np.zeros(A.shape[1]-2),order_rank(108)[1]]
        started=time.monotonic()
        fit=linprog(objective,A_ub=A,b_ub=b,bounds=bounds,method='highs',
                    options={'time_limit':INNER_SECONDS,'primal_feasibility_tolerance':1e-9,
                             'dual_feasibility_tolerance':1e-9})
        return fit,{'solver_status':int(fit.status),'solver_message':fit.message,'seconds':time.monotonic()-started,
                    'lp_shape':list(A.shape),'lp_nonzeros':int(A.nnz),'solver_budget_seconds':INNER_SECONDS,
                    'fixed_group_upper_nm':None if fit.fun is None else float(fit.fun)}

    def replay(self, u, q, reference_baseline):
        read=self.readings
        s=self.spline
        assert np.all(u>=self.lo) and np.all(u<=self.hi)
        coeff=u+self.polynomial_to_surface@q
        native_delta=s.native@u
        adjusted_baseline=-(self.ys@q.reshape(s.count,3)).ravel()
        cancelled=s.native@coeff + read.raster_drift@adjusted_baseline
        residual_cancel=float(np.max(abs(cancelled-native_delta)))
        assert residual_cancel<TOL
        residual=read.error-np.r_[native_delta,s.reference@coeff+read.reference_drift@reference_baseline]
        cm=np.abs(s.curvature@coeff)+s.base_envelope
        read_excess=float(np.max(abs(residual)-read.raw_caps))
        if read_excess>TOL or np.any(cm>s.cap+TOL):
            raise ArithmeticError('Candidate fails the original observation or curvature bounds')
        height=read.base+s.native@coeff
        depths=endpoints(height.reshape(N,N))[0]
        np.testing.assert_allclose(depths.ravel(),read.aperture@height,rtol=0,atol=TOL)
        qt=p95(depths)
        details={'p95_nm':qt.tolist(),'native_shift_nm':float(np.max(abs(native_delta))),
                 'native_row_cancellation_residual_nm':residual_cancel,
                 'maximum_readout_error_nm':[float(abs(e).max()) for e in np.split(residual,[N*N,N*N+696])],
                 'continuous_curvature_bounds_nm_inverse':[float(c.max()) for c in np.split(cm,[s.divider])],
                 'readout_margin_nm_by_kind':[float(cap-np.max(abs(e))) for cap,e in
                                             zip(EPS,np.split(residual,[N*N,N*N+696]),strict=True)],
                 'curvature_margin_nm_inverse_by_axis':[float(np.min(c)) for c in np.split(s.cap-cm,[s.divider])],
                 'strictly_negative_verified':bool(qt[1]<-TOL and np.all(abs(residual[N*N:])<read.raw_caps[N*N:])
                                                    and np.all(cm<s.cap))}
        return details,adjusted_baseline


def small_controls():
    sampling=csr_matrix([[.75,.25],[.25,.75]])
    zero=np.zeros(2)
    lo,hi=coefficient_boxes(sampling,zero,.2)
    np.testing.assert_allclose(lo,-.2,atol=TOL,rtol=0)
    np.testing.assert_allclose(hi,.2,atol=TOL,rtol=0)
    beyond=np.array([.4,-.4])
    delta=sampling@beyond
    np.testing.assert_allclose(abs(delta),.2,atol=TOL,rtol=0)
    assert np.any(beyond<lo) and np.any(beyond>hi)
    stresses=np.array([.2,-.2])
    opposite=coefficient_boxes(sampling,stresses,.2)
    for values in opposite:
        np.testing.assert_array_equal(values,zero)
    return {'box_collapse_with_opposite_saturation':opposite[1].tolist(),
            'exact_readout_outside_coefficient_box_nm':delta.tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    t=time.monotonic()
    r66=checked_result(args.parent,R66_SHA)
    receipt=json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R66_SHA and r66['original_reads']['new_real_measurements']==0
    older=args.parent.parent
    r62=checked_result(older/'round-62',R62_SHA)
    r63=checked_result(older/'round-63',R63_SHA)
    fixed=FixedReadings(r62)
    model=PhysicalModel(fixed)
    baseline,_=model.replay(np.zeros(model.width),np.zeros(model.nuisance_columns),np.zeros(10))
    assert baseline['p95_nm']==r66['analytic_p95_nm']
    groups=[np.array(g) for g in r63['inner']['fixed_groups']]
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    checks=small_controls()
    atomic_json(args.output/'checkpoint.json',{'stage':'basis_certified','control':baseline,'small_controls':checks})
    fit,solver=model.solve(groups)
    fallback=fit.x is None
    if fallback:
        u=np.zeros(model.width)
        q=np.zeros(model.nuisance_columns)
        base_ref=np.zeros(10)
        clip=0.
    else:
        raw=fit.x[:model.width]
        u=np.clip(raw,model.lo,model.hi)
        clip=float(np.max(abs(raw-u)))
        assert clip<TOL
        q=fit.x[model.width:model.width+model.nuisance_columns]
        base_ref=fit.x[-12:-2]
    candidate,native_baseline=model.replay(u,q,base_ref)
    lower=r66['methods'][1]['certified_native_shift_lower_nm']
    if candidate['strictly_negative_verified']:
        assert candidate['native_shift_nm']+TOL>=lower
    for value,bound in zip(candidate['p95_nm'],(r66['inherited_first_fold_outer_nm'],
                                                r66['inherited_second_fold_outer_nm']),strict=True):
        assert bound[0]-TOL<=value<=bound[1]+TOL
    name=args.output/'global-spline-witness.npz'
    np.savez_compressed(name,knots_nm=model.spline.knots,readout_coefficients_nm=u,
                        row_polynomial_coefficients_nm=q,raster_baseline=native_baseline,
                        reference_baseline=base_ref,p95_nm=np.array(candidate['p95_nm']))
    stage={'stage':'verified','candidate':candidate,'solver':solver,'coefficient_witness_sha256':digest(name)}
    atomic_json(args.output/'checkpoint.json',stage)
    stats={'parent_result_sha256':R66_SHA,'inherited_source_archive_sha256':r66['inherited_source_archive_sha256'],
           'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
           'theory_sha256':digest(protocol.with_name('theory.md')),'checkpoint_sha256':digest(args.output/'checkpoint.json'),
           'original_reads':r66['original_reads'],'error_box_nm':EPS.tolist(),
           'curvature_limits_nm_inverse':fixed.caps.tolist(),'small_controls':checks,
           'fixed_rank_groups':r63['inner']['fixed_groups'],'reference_polynomial_replay_nm':model.reference_polynomial_replay_nm,
           'coefficient_count':model.width,'zero_width_coefficients':int(np.count_nonzero(model.lo==model.hi)),
           'coefficient_clip_max_nm':clip,'identical_budget_R63_inner':{
               'lp_shape':r63['inner']['lp_shape'],'solver_status':r63['inner']['solver_status'],
               'analytic_fallback':r63['inner']['analytic_fallback']},
           'solver':solver,'analytic_control':baseline,'analytic_fallback':fallback,'candidate':candidate,
           'reference_only_r66_p95_lower_nm':r66['methods'][1]['oracle_native_error_fixed_p95_lower_nm'],
           'r66_required_shift_lower_nm':lower,
           'coefficient_witness_file':name.name,'coefficient_witness_sha256':digest(name),
           'decision':'whole_field_sign_ambiguity' if candidate['strictly_negative_verified'] else 'unresolved_full_model',
           'seconds':time.monotonic()-t}
    print(f"Second-fold P95 {candidate['p95_nm'][1]:.9f} nm, native displacement {candidate['native_shift_nm']:.9f} nm",
          flush=True)
    atomic_json(args.output/'results.json',stats)


if __name__=='__main__':
    main()
