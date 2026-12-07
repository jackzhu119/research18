"""Add gauge-free slow-axis curvature to the archived R65 support directions."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from archive_equivalence import checked_result, digest
from p95_curvature_support import EPS, N, PITCH_NM, ROW_OUTWARD_NM, W, propagate_scores, replay_support
from p95_spline_readout_box import PhysicalModel
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_curvature_support import RESULT_SHA as R65_SHA, build_readouts, direct_third_difference
from verify_local_raster import RESULT_SHA as R69_SHA
from verify_spline_witness import RESULT_SHA as R67_SHA


SLOW=np.array([1.,-2.,1.])
VERTICAL_SIZE=len(SLOW)
MIXED_WEIGHTS=np.outer(SLOW,W).ravel()


def compare_caps(curvature):
    bx,by=curvature
    h=PITCH_NM
    slow=float(abs(W).sum()*by*h*h)
    fast_one=float(abs(SLOW).sum()*1.5*bx*h*h)
    stride=int(np.floor(np.sqrt(slow/fast_one)))+1
    assert stride>=1 and slow<fast_one*stride**2
    assert stride==1 or slow>=fast_one*(stride-1)**2
    return stride,slow,fast_one*stride**2


def mixed_difference(data,stride):
    d2=data[:-2]-2*data[1:-1]+data[2:]
    n=d2.shape[1]-3*stride
    return sum(w*d2[:,j*stride:j*stride+n] for j,w in enumerate(W))


def interval_pack(gain,length):
    rows,starts=gain.shape
    size=starts+length-1
    best=np.zeros((rows,size+1))
    took=np.zeros(best.shape,dtype=bool)
    for end in range(length,size+1):
        use=best[:,end-length]+gain[:,end-length]
        keep=best[:,end-1]
        took[:,end]=use>keep
        best[:,end]=np.maximum(use,keep)
    chosen=np.zeros_like(gain,dtype=bool)
    for y in range(rows):
        end=size
        while end>=length:
            if took[y,end]:
                chosen[y,end-length]=True
                end-=length
            else:
                end-=1
    return chosen,best[:,-1]


def pack_bands(gain,width):
    x,bands=interval_pack(gain,width)
    y,total=interval_pack(bands[None,:],VERTICAL_SIZE)
    return x&y[0,:,None],float(total[0])


def slow_candidates(a,observed_difference,halfwidth,stride):
    width=3*stride+1
    draft=sliding_window_view(a,(VERTICAL_SIZE,width))[...,::stride]
    weights=draft.reshape(*observed_difference.shape,len(MIXED_WEIGHTS))
    extreme=EPS[0]*np.sign(weights)
    discrepancy=extreme@MIXED_WEIGHTS-observed_difference
    orient=np.sign(discrepancy)*(abs(discrepancy)>halfwidth)
    demand=np.maximum(abs(discrepancy)-halfwidth,0.)
    slopes=abs(weights/MIXED_WEIGHTS)
    order=np.argsort(slopes,axis=2,kind='stable')
    signed=orient[...,None]*MIXED_WEIGHTS
    available=signed*extreme+EPS[0]*abs(signed)
    capacity=np.cumsum(np.take_along_axis(available,order,axis=2),axis=2)
    assert np.all(demand<=capacity[...,-1]+TOL)
    last=np.minimum((capacity<demand[...,None]).sum(axis=2),len(MIXED_WEIGHTS)-1)
    which=np.take_along_axis(order,last[...,None],axis=2)[...,0]
    multiplier=orient*np.take_along_axis(slopes,which[...,None],axis=2)[...,0]
    cost=(EPS[0]*abs(weights-multiplier[...,None]*MIXED_WEIGHTS).sum(axis=2)
          +halfwidth*abs(multiplier)+multiplier*observed_difference)
    gain=np.maximum(0.,EPS[0]*abs(weights).sum(axis=2)-cost)
    selected,value=pack_bands(gain,width)
    return np.where(selected,multiplier,0.),value


def subtract_fast(a,q):
    residual=a.copy()
    for x,weight in enumerate(W):
        residual[:,x:x+q.shape[1]]-=weight*q
    return residual


def subtract_slow(a,q,stride):
    residual=a.copy()
    for y,h in enumerate(SLOW):
        for col,k in enumerate(W):
            x=col*stride
            residual[y:y+q.shape[0],x:x+q.shape[1]]-=h*k*q
    return residual


def explicit_joint_upper(original,dx,dy,qx,qy,fast,slow,stride):
    remaining=subtract_slow(subtract_fast(original,qx),qy,stride)
    fixed=fast*abs(qx).sum()+slow*abs(qy).sum()
    signed_x=qx*dx
    signed_y=qy*dy
    bound=EPS[0]*abs(remaining).sum()+fixed+signed_x.sum()+signed_y.sum()
    scale=(EPS[0]*(abs(original).sum()+abs(W).sum()*abs(qx).sum()+abs(MIXED_WEIGHTS).sum()*abs(qy).sum())
           +fixed+abs(signed_x).sum()+abs(signed_y).sum())
    pad=8*np.finfo(float).eps*(original.size+qx.size+qy.size+20)*scale+2*ROW_OUTWARD_NM
    return float(bound),float(pad)


def controls():
    y=PITCH_NM*np.arange(3.)
    sample_height=np.zeros((3,7))
    sample_height[:,::2]=.5*.04*y[:,None]**2*np.sign(W)[None,:]
    truth=float(mixed_difference(sample_height,2)[0,0])
    np.testing.assert_allclose(truth,abs(W).sum()*.04*PITCH_NM**2,atol=TOL,rtol=0)
    for degree in range(3):
        assert W @ ((2*np.arange(4))**degree)==0.
    support=np.zeros((3,7))
    support[:,::2]=MIXED_WEIGHTS.reshape(3,4)
    width=.6
    q,loss=slow_candidates(support,np.zeros((1,1)),width,2)
    np.testing.assert_allclose([q[0,0],EPS[0]*abs(support).sum()-loss],[1.,width],atol=TOL,rtol=0)

    matrix=(np.arange(32).reshape(4,8)**2%23).astype(float)
    ix=range(matrix.shape[1])
    xsets=[s for nn in range(3) for s in combinations(ix,nn) if all(b-a>=7 for a,b in zip(s,s[1:]))]
    iy=range(matrix.shape[0])
    ysets=[s for nn in range(3) for s in combinations(iy,nn) if all(b-a>=3 for a,b in zip(s,s[1:]))]
    totals=[max(matrix[r,list(s)].sum() for s in xsets) for r in iy]
    exact=max(sum(totals[r] for r in s) for s in ysets)
    packed,value=pack_bands(matrix,7)
    assert value==exact==matrix[packed].sum()
    return {'known_slow_curvature_halfwidth_nm':truth,'single_group_box_support_nm':float(EPS[0]*abs(support).sum()),
            'single_group_curvature_support_nm':float(EPS[0]*abs(support).sum()-loss),
            'checked_packing_options':[len(xsets),len(ysets)],'known_packing_gain':value}


def build_certificates(a,directions,dx,dy,fast,slow,stride,ref_radius,old_support,fast_npz,output):
    records=[]
    pointers=[0]
    indices,weights=[],[]
    offsets,old_index,old_value=fast_npz['offsets'],fast_npz['flat_index'],fast_npz['signed_multiplier']
    for k,u in enumerate(directions):
        influence=u@a
        ref=float(abs(influence[N*N:])@ref_radius)
        reduced=[]
        for sense,sign in enumerate((1.,-1.)):
            original=(sign*influence[:N*N]).reshape(N,N)
            old=old_support[k]['support'][sense]
            start,stop=offsets[2*k+sense:2*k+sense+2]
            qx=np.zeros_like(dx)
            qx.ravel()[old_index[start:stop]]=old_value[start:stop]
            old_bound,old_pad=replay_support(original,dx,fast,EPS[0],qx)
            old_possible=float(min(EPS[0]*abs(original).sum(),old_bound+old_pad)+ref)
            np.testing.assert_allclose(old_possible,old['certified_support_nm'],atol=TOL,rtol=0)
            residual=subtract_fast(original,qx)
            qy,gain=slow_candidates(residual,dy,slow,stride)
            bound,pad=explicit_joint_upper(original,dx,dy,qx,qy,fast,slow,stride)
            np.testing.assert_allclose(bound,old_bound-gain,atol=TOL,rtol=0)
            accepted=bound+pad+ref < old_possible
            support=bound+pad+ref if accepted else old_possible
            nz=np.flatnonzero(qy) if accepted else np.empty(0,dtype=int)
            indices.extend(nz)
            weights.extend(qy.ravel()[nz])
            pointers.append(len(indices))
            reduced.append({'sense':int(sign),'readout_box_support_nm':old['readout_box_support_nm'],
                            'R65_certified_support_nm':old_possible,'certified_support_nm':support,
                            'new_slow_shrink_nm':old_possible-support,'new_disjoint_rectangles':len(nz),
                            'joint_outward_roundoff_nm':pad,'joint_dual_used':bool(accepted)})
        records.append({'direction_index':k,'support':reduced})
        if (k+1)%30==0:
            print(f'Checked {k+1} fixed bidirectional supports',flush=True)
    path=output/'slow-curvature-duals.npz'
    np.savez_compressed(path,directions=directions,offsets=np.asarray(pointers,dtype=np.int64),
                        flat_index=np.asarray(indices,dtype=np.int32),signed_multiplier=np.asarray(weights,dtype=np.float64))
    return records,{'file':path.name,'sha256':digest(path),'directions':len(records),
                    'nonzero_slow_multipliers':len(indices),'stencil_grid_shape':list(dy.shape)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    r69=checked_result(args.parent,R69_SHA)
    receipt=json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R69_SHA and not receipt['strict_original_native_box_passed']
    root=args.parent.parent
    run65=root/'round-65'
    r65=checked_result(run65,R65_SHA)
    assert r69['inherited_global_second_fold_outer_nm']==r65['second_fold']['covered_intersection_nm']
    assert digest(run65/'checkpoint.json')==r65['support_checkpoint_sha256']
    old_support=json.loads((run65/'checkpoint.json').read_text())['support']
    archived_fast=run65/r65['certificate']['file']
    assert digest(archived_fast)==r65['certificate']['sha256']
    r61,fixed,a,identity,observed,ref_radius,old_directions=build_readouts(run65)
    stride,slow,fast_mixed=compare_caps(fixed.caps)
    assert stride==2
    raster=observed[:N*N].reshape(N,N)
    dx=direct_third_difference(raster)
    dy=mixed_difference(raster,stride)
    analytic=float(abs(mixed_difference(fixed.base.reshape(N,N),stride)).max())
    assert analytic<slow

    r67=checked_result(root/'round-67',R67_SHA)
    curve=root/'round-67'/r67['coefficient_witness_file']
    assert digest(curve)==r67['coefficient_witness_sha256']
    model=PhysicalModel(fixed)
    with np.load(curve,allow_pickle=False) as saved:
        u,q,r=saved['readout_coefficients_nm'],saved['row_polynomial_coefficients_nm'],saved['reference_baseline']
        exact,_=model.replay(u,q,r)
        shape=fixed.base+model.spline.native@(u+model.polynomial_to_surface@q)
        witnessed=float(abs(mixed_difference(shape.reshape(N,N),stride)).max())
    assert witnessed<slow

    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    control=controls()
    started=time.monotonic()
    with np.load(archived_fast,allow_pickle=False) as fast_proof:
        directions=fast_proof['directions']
        np.testing.assert_array_equal(directions,np.vstack([np.eye(108),old_directions]))
        records,certificate=build_certificates(
            a,directions,dx,dy,r65['four_point_curvature_cap_nm']+ROW_OUTWARD_NM,
            slow+ROW_OUTWARD_NM,stride,ref_radius,old_support,fast_proof,args.output)
    support_seconds=time.monotonic()-started
    atomic_json(args.output/'checkpoint.json',{'certificate':certificate,'support':records})
    folded=propagate_scores(fixed,a,ref_radius,old_directions,records,r61['fold_results'][1])
    original=r65['second_fold']['covered_intersection_nm']
    center=folded['covered_intersection_nm']
    bounded=[max(original[0],center[0]),min(original[1],center[1])]
    assert bounded[0]-TOL<=exact['p95_nm'][1]<=bounded[1]+TOL
    shrink=[x['new_slow_shrink_nm'] for group in records for x in group['support']]
    summary={'parent_result_sha256':R69_SHA,'fast_R65_result_sha256':R65_SHA,'fast_npz_sha256':digest(archived_fast),
             'inherited_source_archive_sha256':r69['inherited_source_archive_sha256'],
             'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
             'theory_sha256':digest(protocol.with_name('theory.md')),'checkpoint_sha256':digest(args.output/'checkpoint.json'),
             'original_readouts':r69['original_reads'],'original_error_box_nm':EPS.tolist(),
             'certificate':certificate,'controls':control,'observed_linear_response':identity,
             'stencil_x_stride':stride,'stencil_y_stride':1,'physical_curvature_bounds_nm_inverse':fixed.caps.tolist(),
             'slow_mixed_physical_halfwidth_nm':slow,'same_stencil_fast_only_halfwidth_nm':fast_mixed,
             'analytic_max_mixed_difference_nm':analytic,'R67_max_mixed_difference_nm':witnessed,
             'R67_preserved_feasible_p95_nm':exact['p95_nm'],'R65_fast_only_second_fold_outer_nm':original,
             'first_fold_inherited_outer_nm':r65['first_fold_cover_inherited_nm'],'second_fold_mixed_ranking':folded,
             'second_fold_combined_outer_nm':bounded,'second_fold_certified_positive':bounded[0]>0.,
             'incremental_R65_bound_gain_nm':[bounded[0]-original[0],original[1]-bounded[1]],
             'additional_slow_support_reduction_nm':{'nonzero_orientations':sum(x>TOL for x in shrink),
                                                     'maximum':float(max(shrink)),'median':float(np.median(shrink))},
             'support_seconds':support_seconds,'elapsed_seconds':time.monotonic()-start}
    atomic_json(args.output/'results.json',summary)
    print(json.dumps({'second_fold_combined_outer_nm':bounded,'positive':summary['second_fold_certified_positive']}),
          flush=True)


if __name__=='__main__':
    main()
