"""Find continuous-surface witnesses inside the fixed R61 observation model."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from archive_equivalence import checked_result, digest
from height_nested_curvature import COLS, TEST
from joint_p95 import EPS, RANK_PADDING, order_rank, pair_constraints, rank_values, shift_observations, solve_rank
from offgrid_curvature import Transfers, analytical_height
from p95_rank_patterns import fixed_pattern
from p95_robust_transfer import actual_readings, raw_influence, concatenate, transferred_directions
from p95_support_cuts import SupportPool, atomic_json
from quadratic_references import Design, FAST, TRANSVERSE
from reference_angle import Geometry, K, NORMAL, SCALE_NM, X, Y
from reference_lines import TOL, aperture_weights, endpoints, exact_row_support, p95


PARENT_SHA = '90f78ccfc00efa38d6dd3248244cc372fba75e56ef46023dcab1402d87417518'
R60_SHA = '7f88f913d6bd80da9d00e5b0f21e8c2d849813e8f6ecc0cfb51513fedf0c8b96'
MARGIN_NM = 2e-6
LP_SECONDS = 120.
N = len(NORMAL)
PITCH_NM = (NORMAL[1]-NORMAL[0]) * SCALE_NM
QUADRATIC = np.array([[1, -2, 1]])
CUBIC = np.array([[2, -5, 4, -1], [-1, 4, -5, 2]])


def baseline_caps():
    a,b = 16/.20**2,4/.11**2
    x=max(a + b*np.exp(-(.48/.14)**2),b + a*np.exp(-(.47/.12)**2)) + 2.2*4**2
    a,b=16/.12**2,4/.14**2
    y=max(a + b*np.exp(-(.16/.11)**2),b + a*np.exp(-(.19/.20)**2)) + 2.2*2**2
    return np.array([x,y])/SCALE_NM**2


def sampling_matrix(stencil):
    y,x=np.broadcast_arrays(stencil.iy[..., :, None],stencil.ix[..., None, :])
    val=stencil.wy[..., :, None]*stencil.wx[..., None, :]
    pixels=y*N+x
    members=pixels.shape[-1]*pixels.shape[-2]
    queries=pixels.size//members
    table=csr_matrix((val.ravel(),(np.repeat(np.arange(queries),members),pixels.ravel())),shape=(queries,N*N))
    table.eliminate_zeros()
    return table


def raster_baseline():
    x=np.tile(NORMAL,N)
    rows=np.repeat(np.arange(N*N),3)
    cols=(3*np.repeat(np.arange(N),N)[:,None]+np.arange(3)).ravel()
    values=np.c_[np.ones_like(x),x,x**2].ravel()
    return csr_matrix((values,(rows,cols)),shape=(N*N,3*N))


def affine_reference_baseline(g):
    lines=np.r_[np.tile(np.arange(3),len(g.active)),3+np.repeat(np.arange(2),3)]
    positions=concatenate((g.ty,g.zx))
    rows=np.repeat(np.arange(len(lines)),2)
    cols=(2*lines[:,None]+np.arange(2)).ravel()
    return csr_matrix((np.c_[np.ones(len(lines)),positions].ravel(),(rows,cols)),shape=(len(lines),10))


def derivative_matrix(g, checked_transfers):
    rows, columns, values, axis=[],[],[],[]
    for (i,j), local in np.ndenumerate(checked_transfers.horizontal):
        if not local.exact_nm2:
            continue
        sites=g.active[i]*N+g.transverse.ix[i,j]
        rows.extend([len(axis)]*len(sites)); columns.extend(sites); values.extend(QUADRATIC[0]); axis.append(0)
    for (i,j), local in np.ndenumerate(checked_transfers.vertical):
        if not local.exact_nm2:
            continue
        col=g.anchors.ix[i,j][np.argmax(g.anchors.wx[i,j])]
        sites=N*g.anchors.iy[i,j]+col
        for row in CUBIC:
            rows.extend([len(axis)]*len(sites)); columns.extend(sites); values.extend(row); axis.append(1)
    matrix=csr_matrix((np.array(values,float),(rows,columns)),shape=(len(axis),N*N))
    return matrix,np.array(axis)


def small_control():
    x=np.arange(4.)
    np.testing.assert_allclose(QUADRATIC @ (x[:3]**2),[2.],atol=TOL)
    np.testing.assert_allclose(CUBIC @ (x**3),[0.,18.],atol=TOL)
    exact=.5*.04*x[:3]**2
    altered=exact+np.array([0.,-.01,0.])
    assert (QUADRATIC@exact)[0] <= .04+TOL and (QUADRATIC@altered)[0] > .04
    return {'cubic_end_second_derivatives':(CUBIC@(x**3)).tolist(),
            'saturated_curvature_nm_inverse':.04,'incompatible_second_difference_nm':float((QUADRATIC@altered)[0])}


def fixed_groups(scores, mat, coverage, inherited):
    kept=np.asarray(coverage['candidate_rows']); radius=np.abs(mat).sum(axis=1)
    low,high=scores-radius,scores+radius; ranks,qweights=order_rank(len(scores))
    left,lo,hi=pair_constraints(mat[kept])
    directions=transferred_directions(inherited,len(scores))[:,kept]
    directions=directions[np.any(directions!=0,axis=1)]
    supports=np.array([np.abs(mat[kept].T @ u).sum() for u in directions])+RANK_PADDING
    if len(directions):
        left,lo,hi=np.vstack((left,directions)),np.r_[lo,-supports],np.r_[hi,supports]
    intervals=(low[kept]-RANK_PADDING,high[kept]+RANK_PADDING,rank_values(low,ranks)-RANK_PADDING,rank_values(high,ranks)+RANK_PADDING)
    sol,status=solve_rank(scores[kept],np.eye(len(kept)),(-radius[kept]-RANK_PADDING,radius[kept]+RANK_PADDING),
                          intervals,ranks,qweights,'min',(left,lo,hi))
    if sol.x is None:
        order=np.argsort(-scores[kept],kind='stable')
        selected=tuple(np.sort(order[r-1:]) for r in ranks)
        source='observed_rank_fallback'
    else:
        selected=tuple(np.flatnonzero(flag<.5) for flag in sol.x[len(kept)+2:].reshape(2,-1))
        source='fixed_R61_outer_candidate'
    assert all(len(s)>=len(kept)-r+1 for s,r in zip(selected,ranks,strict=True))
    status['rank_group_source']=source
    return kept,selected,qweights,status


def physical_minimum(weight, groups, qweights, truth, initial, native, reference, ref_base, finite, limits):
    members=np.concatenate(groups)
    which=np.repeat(np.arange(len(groups)),[len(gr) for gr in groups])
    selected=weight[members].tocsr()
    used=np.unique(np.concatenate((selected.indices, reference.indices, finite.indices)))
    count=len(used)
    mapping=hstack((-eye(count,format='csr'),-native[used],csr_matrix((count,10))),format='csr')
    offset=initial[:N*N][used]
    transfer=reference[:,used]
    r_matrix=transfer@mapping + hstack((csr_matrix((reference.shape[0],count+3*N)),ref_base),format='csr')
    ref_error=initial[N*N:] - transfer@offset
    ref_limits=np.r_[np.full(696,EPS[1]),np.full(6,EPS[2])]-MARGIN_NM
    curvature=finite[:,used]
    curved=curvature@mapping; c_offset=curvature@offset
    target=selected[:,used]
    objective_base=truth[members]+target@offset
    terms=csr_matrix((-np.ones(len(members)),(np.arange(len(members)),which)),shape=(len(members),2))
    first=vstack((r_matrix,-r_matrix,curved,-curved),format='csr')
    inequalities=vstack((hstack((first,csr_matrix((first.shape[0],2))),format='csr'),
                         hstack((target@mapping,terms),format='csr')),format='csr')
    allowed=np.r_[ref_limits+ref_error,ref_limits-ref_error,limits-c_offset,limits+c_offset,-objective_base]
    caps=EPS[0]-MARGIN_NM
    bounds=np.column_stack((np.r_[np.full(count,-caps),np.full(3*N+12,-np.inf)],
                            np.r_[np.full(count,caps),np.full(3*N+12,np.inf)]))
    begin=time.monotonic()
    opt=linprog(np.r_[np.zeros(count+3*N+10),qweights],A_ub=inequalities,b_ub=allowed,bounds=bounds,
                method='highs',options={'time_limit':LP_SECONDS,'primal_feasibility_tolerance':1e-8})
    stats={'status':int(opt.status),'message':opt.message,'elapsed_seconds':time.monotonic()-begin,'native_variables':count,
           'lp_nnz':int(inequalities.nnz),'group_objective_nm':None}
    if opt.x is None:
        return np.zeros(N*N),np.zeros(3*N),np.zeros(10),{**stats,'analytic_fallback':True}
    vector=opt.x
    drift=vector[count:count+3*N]; ref_shift=vector[count+3*N:count+3*N+10]
    pixel_error=np.zeros(N*N); pixel_error[used]=vector[:count]
    delta=initial[:N*N]-pixel_error-native@drift
    stats['group_objective_nm']=float(opt.fun)
    return delta,drift,ref_shift,{**stats,'analytic_fallback':False}


def main():
    start=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('parent_run','directions_run','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    prior=checked_result(args.parent_run,PARENT_SHA); old=checked_result(args.directions_run,R60_SHA)
    cert_file=args.directions_run/'certificates.json'
    assert (args.parent_run/'archive_receipt.json').is_file() and prior['parent_result_sha256']==R60_SHA
    assert old['certificates_sha256']==digest(cert_file)==prior['parent_certificates_sha256']
    cert=json.loads(cert_file.read_text())
    rows=np.concatenate([np.arange(sl.start,sl.stop) for sl in TEST]); cols=np.arange(COLS.start,COLS.stop)
    active=np.flatnonzero(exact_row_support(rows).any(0)); assert len(active)==232 and prior['additional_height_reads']==702
    layout=Geometry(active,-K); origin=Design(TRANSVERSE,(int(active[0]),int(active[-1])),FAST,active)
    clean,eta,true=actual_readings(layout); transfers=Transfers(layout)
    native=raster_baseline(); ref_base=affine_reference_baseline(layout)
    reference=vstack((sampling_matrix(layout.transverse),sampling_matrix(layout.anchors)),format='csr')
    f,axis=derivative_matrix(layout,transfers); assert f.shape[0]==704 and transfers.distinct_physical_segments==700
    allowance=np.asarray(prior['curvature_nm_inverse']); base=baseline_caps(); headroom=allowance-base
    limits=headroom[axis]*PITCH_NM**2-MARGIN_NM; assert min(limits)>0
    noise=concatenate([np.full(v.shape,x) for v,x in zip(clean,EPS,strict=True)])
    v_t,v_z=transfers.coefficients('exact_nm2')
    transfer=concatenate((np.zeros_like(clean[0]),allowance[0]*v_t,allowance[1]*v_z))
    operator=np.empty((216,len(noise))); aperture=np.empty((216,N*N))
    for r,c,w in aperture_weights(rows,cols):
        i=r*len(cols)+c
        aperture[i]=w.ravel(); operator[i]=raw_influence(layout,w)*(noise+transfer)
        if i==0:
            stress=np.sign(concatenate(origin.weights(w)))
    initial=noise*stress
    data=shift_observations(clean,stress); center=endpoints(layout.estimate(*data))[0]
    assert np.max(abs(eta)-transfer)<TOL
    protocol=Path(__file__).with_name('protocol.md')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    output=[]
    for j,parent in enumerate(prior['fold_results']):
        block=slice(108*j,108*(j+1)); scores=center[j].ravel(); mat=operator[block]
        kept,groups,qweights,outer=fixed_groups(scores,mat,parent,cert[j]); ix_groups=tuple(kept[g] for g in groups)
        pool=SupportPool(mat[kept],scores[kept],7)
        mix,relaxed,_=fixed_pattern(scores[kept],groups,qweights,1,pool)
        relaxed_q=float(np.quantile(scores+mat@pool.noise(mix),.95))
        W=csr_matrix(aperture[block]); expected=true[j].ravel()
        delta,x_drift,ref_shift,physical=physical_minimum(W,ix_groups,qweights,expected,initial,native,reference,ref_base,f,limits)
        error=initial-np.r_[delta+native@x_drift,reference@delta+ref_base@ref_shift]
        assert np.max(abs(error)-noise)<TOL
        delta_acceleration=abs(f@delta)/PITCH_NM**2
        witnessed_curvature=np.array([delta_acceleration[axis==i].max()+base[i] for i in range(2)])
        assert np.max(witnessed_curvature-allowance)<TOL
        attained=endpoints(analytical_height(X,Y)+delta.reshape(N,N))[0]
        np.testing.assert_allclose(attained[j].ravel(),expected+W@delta,atol=TOL,rtol=0)
        quantiles=p95(attained)
        lo,hi=parent['covered_intersection_nm']; assert lo-TOL<=quantiles[j]<=hi+TOL
        verified_group_value=sum(weight*np.max(attained[j].ravel()[indices]) for weight,indices in zip(qweights,ix_groups,strict=True))
        if physical['group_objective_nm'] is not None:
            assert abs(verified_group_value-physical['group_objective_nm'])<2e-7
        path=args.output/f'witness-fold-{j+1}.npz'
        np.savez_compressed(path,delta_grid_nm=delta.reshape(N,N),native_baseline=x_drift,reference_baseline=ref_shift,
                            p95_nm=quantiles)
        output.append({'fold':j+1,'r61_cover_nm':[lo,hi],'original_analytic_p95_nm':float(p95(true)[j]),
            'fixed_relaxed_group':relaxed,'relaxed_witness_p95_nm':relaxed_q,'physical_lp':physical,'outer_selector':outer,
            'physical_p95_checked_nm':float(quantiles[j]),'same_surface_other_fold_nm':float(quantiles[1-j]),
            'nonpositive_physical_witness':bool(quantiles[j]<=0),'max_readout_error_nm':[float(np.max(abs(x))) for x in
                np.split(error,[N*N,N*N+696])],'max_certified_directional_curvature_nm_inverse':witnessed_curvature.tolist(),
            'fixed_rank_group_sizes':[len(q) for q in groups],'witness_file':path.name,'witness_sha256':digest(path)})
        atomic_json(args.output/'checkpoint.json',output)
        print(f'Fold {j+1}: physical P95 {quantiles[j]:.9f} nm',flush=True)
    solution={'parent_result_sha256':PARENT_SHA,'direction_result_sha256':R60_SHA,'program_sha256':digest(Path(__file__)),
              'protocol_sha256':digest(protocol),'inherited_source_archive_sha256':prior['inherited_source_archive_sha256'],
              'new_real_measurements':0,'fixed_apertures':216,'additional_height_reads':702,'original_error_box_nm':EPS.tolist(),
              'curvature_limit_nm_inverse':allowance.tolist(),'analytic_base_bound_nm_inverse':base.tolist(),
              'disjoint_transfer_segments':transfers.distinct_physical_segments,'witness_search_margin_nm':MARGIN_NM,
              'solver_seconds_per_fold':LP_SECONDS,'numerical_control':small_control(),'folds':output,
              'elapsed_seconds':time.monotonic()-start}
    atomic_json(args.output/'results.json',solution)


if __name__=='__main__':
    main()
