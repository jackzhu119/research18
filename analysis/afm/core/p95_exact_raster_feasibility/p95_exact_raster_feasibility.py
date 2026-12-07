"""Release the coefficient intersection while preserving native pixel inequalities."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import CUTOFF, order_rank
from p95_global_curvature import DualReplay, FixedReadings, INNER_SECONDS, NATIVE_NM, READ_MARGIN_NM, variable_caps
from p95_spline_readout_box import PhysicalModel
from p95_support_cuts import atomic_json
from p95_surface_witness import N, PITCH_NM
from quadratic_references import EPS
from reference_angle import NORMAL
from reference_lines import TOL, endpoints, p95
from verify_error_distance import RESULT_SHA as R66_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA
from verify_witness import RESULT_SHA as R62_SHA


MAX_MASTERS = 8
REPLAY_GUARD_NM = 1e-11


def collocation_limits(model):
    knots=model.spline.knots
    greville=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    nearest=abs(greville[:,None]-NATIVE_NM[None,:]).argmin(axis=1)
    assert len(np.unique(nearest))==model.spline.count and np.all(np.diff(nearest)>0)
    E=model.ys[nearest].toarray()
    inv=np.linalg.inv(E)
    residual=float(np.linalg.norm(np.eye(len(nearest))-inv@E,ord=np.inf))
    propagation=2*residual+residual**2
    assert propagation<1e-6
    samples=(N*nearest[:,None]+nearest[None,:]).ravel()
    initial=model.readings.error[samples].reshape(len(nearest),-1)
    center=inv@initial@inv.T
    inverse_norm=float(np.linalg.norm(inv,ord=np.inf)/(1-residual))
    halfwidth=EPS[0]*np.outer(abs(inv).sum(axis=1),abs(inv).sum(axis=1))
    largest=float(np.max(abs(center)+halfwidth)/(1-propagation))
    halfwidth+=propagation*largest+TOL
    return samples,center.ravel()-halfwidth.ravel(),center.ravel()+halfwidth.ravel(),{
        'one_axis_indices':nearest.tolist(),'inverse_residual':residual,
        'inverse_infinity_norm_bound':inverse_norm,'coefficients_max_halfwidth_nm':float(halfwidth.max())}


def finite_bounds(model, groups, lo, hi, inverse_norm):
    read=model.readings
    _,height=variable_caps(read)
    core_height=height['height_change_cap_nm_after_plane_gauge']
    x=NORMAL[[0,N//2,-1]]
    inverse=np.linalg.inv(np.polynomial.polynomial.polyvander(x,2))
    # The extra factor two covers moving the bounded plane gauge to R67's
    # endpoint gauge for the constant and linear row terms.
    q=(2*inverse_norm)*(abs(inverse).sum(axis=1))*(core_height+2*EPS[0])+TOL
    strong_height=np.max(np.maximum(abs(lo),abs(hi)))+q.sum()
    g=read.geometry
    r=[]
    for coordinates in [*g.ty.T,*g.zx]:
        ends=coordinates[[0,-1]]
        B=np.c_[np.ones(2),ends]
        r.extend(abs(np.linalg.inv(B)).sum(axis=1)*(strong_height+2*max(EPS[1:]))+TOL)
    low=read.box_lower[108:]
    high=2*read.center[108:]-low
    lower=np.r_[lo,-np.tile(q,model.spline.count),-np.array(r),[low[g].max() for g in groups]]
    upper=np.r_[hi,np.tile(q,model.spline.count),r,[high[g].max() for g in groups]]
    gauge=model.width+np.array([0,1,3*(model.spline.count-1)])
    lower[gauge]=0.
    upper[gauge]=0.
    return lower,upper


def maximal_step(previous,proposed,lo,hi):
    step=1.
    above=(proposed>hi+REPLAY_GUARD_NM)&(proposed>previous)
    below=(proposed<lo-REPLAY_GUARD_NM)&(proposed<previous)
    assert np.all(previous>=lo-TOL) and np.all(previous<=hi+TOL)
    if np.any(above):
        step=min(step,float(np.min(np.maximum(0.,hi[above]-previous[above])/(proposed[above]-previous[above]))))
    if np.any(below):
        step=min(step,float(np.min(np.maximum(0.,previous[below]-lo[below])/(previous[below]-proposed[below]))))
    return float(max(0.,min(1.,step)))


def minimum_rank_segment(left,right,last):
    i,j=np.triu_indices(len(left),k=1)
    slope=right-left
    diff=slope[i]-slope[j]
    changing=diff!=0.
    cross=(left[j[changing]]-left[i[changing]])/diff[changing]
    points=np.r_[0.,np.unique(cross[(cross>0.)&(cross<last)]),last]
    levels=np.quantile(left[:,None]+slope[:,None]*points[None,:],CUTOFF,axis=0)
    best=int(np.argmin(levels))
    return float(points[best]),float(levels[best]),int(len(points))


class Exchange:
    def __init__(self, model, groups):
        self.model=model
        self.groups=groups
        self.picks,self.u_lo,self.u_hi,self.collocation=collocation_limits(model)
        self.box_lo,self.box_hi=finite_bounds(model,groups,self.u_lo,self.u_hi,
                                              self.collocation['inverse_infinity_norm_bound'])
        read=model.readings
        s=model.spline
        self.score_matrix=(read.aperture@s.native@model.surface).tocsr()
        ref=hstack([s.reference@model.surface,read.reference_drift],format='csr')
        curve=hstack([s.curvature@model.surface,csr_matrix((s.curvature.shape[0],10))],format='csr')
        max_curve=s.cap-s.base_envelope-READ_MARGIN_NM/PITCH_NM**2
        ref_error=read.error[N*N:]
        ref_cap=read.raw_caps[N*N:]-READ_MARGIN_NM
        top=hstack([vstack([ref,-ref,curve,-curve],format='csr'),csr_matrix((2*(702+len(max_curve)),2))])
        members=np.concatenate(groups)
        side=np.repeat(np.arange(2),[len(g) for g in groups])
        epigraph=csr_matrix((-np.ones(len(members)),(np.arange(len(members)),side)),shape=(len(members),2))
        score=hstack([self.score_matrix[108+members],csr_matrix((len(members),10)),epigraph])
        self.static=vstack([top,score],format='csr')
        self.static_rhs=np.r_[ref_cap+ref_error,ref_cap-ref_error,max_curve,max_curve,-read.truth[108+members]]
        self.native=s.native
        self.low,self.high=read.error[:N*N]-EPS[0],read.error[:N*N]+EPS[0]
        self.objective=np.r_[np.zeros(self.static.shape[1]-2),order_rank(108)[1]]

    def scores(self,state):
        return self.model.readings.truth+self.score_matrix@state[:-10]

    def physical(self,state):
        model=self.model
        read=model.readings
        s=model.spline
        u=state[:model.width]
        q=state[model.width:-10]
        coeff=model.surface@state[:-10]
        u_samples=s.native@u
        drift=-(model.ys@q.reshape(s.count,3)).ravel()
        independent=s.native@coeff+read.raster_drift@drift
        np.testing.assert_allclose(independent,u_samples,atol=TOL,rtol=0)
        err=read.error-np.r_[u_samples,s.reference@coeff+read.reference_drift@state[-10:]]
        curv=abs(s.curvature@coeff)+s.base_envelope
        excess=float(np.max(abs(err)-read.raw_caps))
        if excess>TOL or np.max(curv-s.cap)>TOL:
            return None
        h=read.base+s.native@coeff
        depth=endpoints(h.reshape(N,N))[0]
        np.testing.assert_allclose(depth.ravel(),self.scores(state),atol=TOL,rtol=0)
        qt=p95(depth)
        maxima=[float(abs(a).max()) for a in np.split(err,[N*N,N*N+696])]
        margins=EPS-np.array(maxima)
        negative=bool(qt[1]<-TOL and np.min(margins)>REPLAY_GUARD_NM and np.all(curv<s.cap))
        return {'p95_nm':qt.tolist(),'native_shift_nm':float(abs(u_samples).max()),
                'readout_error_max_nm':maxima,'readout_margin_nm':margins.tolist(),
                'native_cancellation_replay_nm':float(abs(independent-u_samples).max()),
                'curvature_bound_nm_inverse':[float(z.max()) for z in np.split(curv,[s.divider])],
                'negative_with_readout_margin':negative,
                'negative_needs_boundary_check':bool(qt[1]<-TOL and not negative)}

    def matrix(self,upper_ids,lower_ids):
        add=vstack([self.native[upper_ids],-self.native[lower_ids]],format='csr')
        sparse=hstack([add,csr_matrix((len(upper_ids)+len(lower_ids),self.static.shape[1]-self.model.width))])
        return (vstack([self.static,sparse],format='csr'),
                np.r_[self.static_rhs,self.high[upper_ids],-self.low[lower_ids]])


def run_search(ex, initial, saved):
    u=ex.native@initial[:ex.model.width]
    pick_high=ex.high-u<=TOL
    pick_low=u-ex.low<=TOL
    pick_high[ex.picks]=True
    pick_low[ex.picks]=True
    winner=initial.copy()
    witness=ex.physical(winner)
    assert witness is not None
    history=[]
    proof=None
    midpoint=(ex.box_lo+ex.box_hi)/2.
    radius=(ex.box_hi-ex.box_lo)/2.
    end=time.monotonic()+INNER_SECONDS
    for index in range(MAX_MASTERS):
        upper_ids,lower_ids=np.flatnonzero(pick_high),np.flatnonzero(pick_low)
        A,b=ex.matrix(upper_ids,lower_ids)
        remaining=end-time.monotonic()
        if remaining<=0.:
            break
        opt=linprog(ex.objective,A_ub=A,b_ub=b,bounds=np.c_[ex.box_lo,ex.box_hi],method='highs',
                    options={'time_limit':remaining,'primal_feasibility_tolerance':1e-9,
                             'dual_feasibility_tolerance':1e-9})
        row={'iteration':index+1,'lp_shape':list(A.shape),'lp_nonzeros':int(A.nnz),'solver_status':int(opt.status),
             'message':opt.message,'solver_objective_nm':None if opt.fun is None else float(opt.fun)}
        dual=opt.ineqlin.marginals
        if dual is not None and np.all(np.isfinite(dual)):
            cert=DualReplay(A,b-A@midpoint,radius)
            bound,diag=cert.lower(ex.objective,dual)
            bound+=float(ex.objective@midpoint)
            row['certified_fixed_group_lower_nm']=bound
            if proof is None or bound>proof['lower_nm']:
                path=saved/'fixed-group-dual.npz'
                active=np.flatnonzero(dual<0.)
                np.savez_compressed(path,dual_indices=active,dual_weights=dual[active],
                                    native_upper_indices=upper_ids,native_lower_indices=lower_ids)
                proof={'file':path.name,'sha256':digest(path),'iteration':index+1,'lower_nm':bound,**diag}
        history.append(row)
        if opt.x is None:
            atomic_json(saved/'checkpoint.json',{'history':history,'best':witness,'dual':proof})
            break
        state=opt.x[:-2]
        trial=ex.native@state[:ex.model.width]
        current=ex.native@winner[:ex.model.width]
        allowed=maximal_step(current,trial,ex.low,ex.high)
        path_t,value,breaks=minimum_rank_segment(ex.scores(winner)[108:],ex.scores(state)[108:],allowed)
        along=winner+path_t*(state-winner)
        improved=ex.physical(along)
        if improved is not None and improved['p95_nm'][1] < witness['p95_nm'][1]-TOL:
            winner,witness=along,improved
        high=trial>ex.high+REPLAY_GUARD_NM
        low=trial<ex.low-REPLAY_GUARD_NM
        add=int(np.count_nonzero(high&~pick_high)+np.count_nonzero(low&~pick_low))
        pick_high|=high
        pick_low|=low
        row.update({'added_native_constraints':add,'violating_native_pixels':int(np.count_nonzero(high|low)),
                    'max_native_excess_nm':float(max(np.max(trial-ex.high),np.max(ex.low-trial))),
                    'full_admissible_segment_end':allowed,'linear_rank_segment_min_nm':value,
                    'segment_breakpoints':breaks,'selected_segment_step':path_t})
        atomic_json(saved/'checkpoint.json',{'history':history,'best':witness,'dual':proof})
        print(f"Exchange {index+1}: added {add} raster bounds, second-fold feasible P95 {witness['p95_nm'][1]:.9f} nm",flush=True)
        if add==0 or witness['negative_with_readout_margin']:
            break
    return winner,witness,history,proof


def small_controls():
    t,v,k=minimum_rank_segment(np.array([1.,0.]),np.array([0.,1.]),1.)
    np.testing.assert_allclose([t,v],[.5,.5],atol=TOL,rtol=0)
    pair=maximal_step(np.zeros(2),np.array([.4,-.2]),np.full(2,-.1),np.full(2,.1))
    np.testing.assert_allclose(pair,.25,atol=TOL,rtol=0)
    return {'rank_kink_step':t,'rank_kink_p95_nm':v,'rank_breaks':k,'known_box_maximal_step':pair}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    started=time.monotonic()
    r67=checked_result(args.parent,R67_SHA)
    archived=json.loads((args.parent/'archive_receipt.json').read_text())
    assert r67['original_reads']['new_real_measurements']==0 and archived['results_sha256']==R67_SHA
    r66=checked_result(args.parent.parent/'round-66',R66_SHA)
    r62=checked_result(args.parent.parent/'round-62',R62_SHA)
    model=PhysicalModel(FixedReadings(r62))
    old=args.parent/r67['coefficient_witness_file']
    assert digest(old)==r67['coefficient_witness_sha256']
    with np.load(old,allow_pickle=False) as state:
        np.testing.assert_array_equal(state['knots_nm'],model.spline.knots)
        previous=np.r_[state['readout_coefficients_nm'],state['row_polynomial_coefficients_nm'],state['reference_baseline']]
    groups=[np.asarray(g) for g in r67['fixed_rank_groups']]
    ex=Exchange(model,groups)
    before=ex.physical(previous)
    assert before is not None
    np.testing.assert_allclose(before['p95_nm'],r67['candidate']['p95_nm'],atol=TOL,rtol=0)
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    checks=small_controls()
    winner,witness,history,proof=run_search(ex,previous,args.output)
    if witness['negative_with_readout_margin']:
        assert witness['native_shift_nm']+TOL>=r66['methods'][1]['certified_native_shift_lower_nm']
    shape=args.output/'best-global-spline.npz'
    np.savez_compressed(shape,knots_nm=model.spline.knots,
                        readout_coefficients_nm=winner[:model.width],
                        row_polynomial_coefficients_nm=winner[model.width:-10],
                        reference_baseline=winner[-10:],p95_nm=np.array(witness['p95_nm']))
    phase={'history':history,'best':witness,'dual':proof}
    atomic_json(args.output/'checkpoint.json',phase)
    result={**phase,'parent_result_sha256':R67_SHA,'program_sha256':digest(Path(__file__)),
            'protocol_sha256':digest(protocol),'theory_sha256':digest(protocol.with_name('theory.md')),
            'inherited_source_archive_sha256':r67['inherited_source_archive_sha256'],'original_reads':r67['original_reads'],
            'old_feasible_surface':before,'checkpoint_sha256':digest(args.output/'checkpoint.json'),
            'searched_seconds':time.monotonic()-started,'controls':checks,'collocation':ex.collocation,
            'fixed_rank_groups':r67['fixed_rank_groups'],'readout_error_box_nm':EPS.tolist(),
            'curvature_bounds_nm_inverse':model.readings.caps.tolist(),
            'inherited_second_fold_outer_nm':r66['inherited_second_fold_outer_nm'],
            'r66_required_shift_lower_nm':r66['methods'][1]['certified_native_shift_lower_nm'],
            'best_witness_file':shape.name,'best_witness_sha256':digest(shape)}
    atomic_json(args.output/'results.json',result)


if __name__=='__main__':
    main()
