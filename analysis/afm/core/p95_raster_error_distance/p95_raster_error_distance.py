"""Bound the native error displacement necessary for a second-fold P95 reversal."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, vstack

from archive_equivalence import checked_result, digest
from joint_p95 import CUTOFF, RANK_PADDING, SIDE_SECONDS, SOLVER_MARGIN, order_rank, pair_constraints, rank_values
from p95_curvature_support import EPS, N, ROW_OUTWARD_NM, W
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_curvature_support import RESULT_SHA as R65_SHA, build_readouts, direct_third_difference
from verify_witness import RESULT_SHA as R62_SHA


RASTER_RADIUS = float(2*EPS[0])
RADIUS_SEARCH_STEPS = 40


def piecewise_support(v, initial, epsilon, constant=0.):
    assert np.all(np.isin(initial,[-epsilon,0.,epsilon]))
    zero = float(abs(v[initial==0.]).sum())
    opposite = float(abs(v[np.sign(v)*initial<0.]).sum())
    intercept = float(constant + v@initial)
    return np.array([[intercept,zero+opposite],[intercept+epsilon*zero,opposite]])


def support_at(table,rho):
    return np.min(table[...,0] + rho*table[...,1],axis=(0,-1))


def independent_radius(center,table):
    def lower(r):
        per_aperture = center-support_at(table,r)[:len(center),0]
        return float(np.quantile(per_aperture,CUTOFF))

    left,right = 0.,RASTER_RADIUS
    fixed_native = lower(left)
    if fixed_native > SOLVER_MARGIN:
        for _ in range(RADIUS_SEARCH_STEPS):
            mid = (left+right)/2.
            if lower(mid) > SOLVER_MARGIN:
                left = mid
            else:
                right = mid
    else:
        right=left
    return {'oracle_native_error_fixed_p95_lower_nm':fixed_native,'independent_rho_lower_nm':left,
            'independent_rho_bracket_nm':[left,right],'p95_lower_at_bracket_nm':[lower(left),lower(right)]}


def solve_minimum_radius(center, raw_radii, directions, families, pair=None):
    n=len(center)
    ranks,weights=order_rank(n)
    raw_radii=np.asarray(raw_radii)+RANK_PADDING
    score_lower,score_upper=center-raw_radii,center+raw_radii
    rank_lower,rank_upper=rank_values(score_lower,ranks),rank_values(score_upper,ranks)
    m=n+3+2*n
    objective=np.zeros(m)
    objective[n+2]=1.
    bounds=Bounds(np.r_[-raw_radii,rank_lower,0.,np.zeros(2*n)],
                  np.r_[raw_radii,rank_upper,RASTER_RADIUS,np.ones(2*n)])
    integrality=np.r_[np.zeros(n+3),np.ones(2*n)]
    constraints=[]
    for k,rank in enumerate(ranks):
        column=n+3+k*n+np.arange(n)
        A=np.zeros((n+1,m))
        A[np.arange(n),np.arange(n)]=1.
        A[:n,n+k]=-1.
        A[np.arange(n),column]=-np.maximum(0.,score_upper-rank_lower[k])
        A[-1,column]=1.
        constraints.append(LinearConstraint(csr_matrix(A),-np.inf,np.r_[-center,rank-1]))
    guards=np.zeros((2,m))
    guards[0,n:n+2]=[1.,-1.]
    guards[1,n:n+2]=weights
    constraints.append(LinearConstraint(guards,-np.inf,[0.,SOLVER_MARGIN]))
    if pair is not None:
        left,lo,hi=pair
        constraints.append(LinearConstraint(hstack([csr_matrix(left),csr_matrix((len(left),m-n))]),lo,hi))
    cuts,upper=[],[]
    for family in families:
        for j,sign in enumerate((1.,-1.)):
            coefficients=family[:,j].reshape(-1,2)
            rows=csr_matrix(np.repeat(-sign*directions,2,axis=0))
            cuts.append(hstack([rows,csr_matrix((len(coefficients),2)),
                                csr_matrix(-coefficients[:,1:]),csr_matrix((len(coefficients),2*n))]))
            upper.extend(coefficients[:,0]+RANK_PADDING)
    constraints.append(LinearConstraint(vstack(cuts,format='csr'),-np.inf,upper))
    started=time.monotonic()
    solution=milp(objective,integrality=integrality,bounds=bounds,constraints=constraints,
                  options={'time_limit':SIDE_SECONDS,'mip_rel_gap':1e-8})
    dual=getattr(solution,'mip_dual_bound',None)
    gap=getattr(solution,'mip_gap',None)
    row={'status':int(solution.status),'message':solution.message,'seconds':time.monotonic()-started,
         'dual_rho_nm':float(dual) if dual is not None and np.isfinite(dual) else None,
         'relative_gap':float(gap) if gap is not None and np.isfinite(gap) else None,'score_candidate':None}
    if solution.x is not None:
        d=center+solution.x[:n]
        rho=float(solution.x[n+2])
        actual=float(np.quantile(d,CUTOFF))
        assert actual<=SOLVER_MARGIN+1e-7
        row['score_candidate']={'rho_nm':rho,'p95_nm':actual,'scores_nm':d.tolist()}
    return row


def construct_profiles(directions,a,reference_radius,observed_difference,cap,initial,offsets,ids,multipliers):
    profiles=np.empty((2,len(directions),2,2,2))
    shape=observed_difference.shape
    for j,direction in enumerate(directions):
        v=direction@a
        r=float(abs(v[N*N:])@reference_radius)
        for s,sign in enumerate((1.,-1.)):
            z=sign*v[:N*N]
            start,end=offsets[2*j+s:2*j+s+2]
            pairs,dual=ids[start:end],multipliers[start:end]
            rows,cols=np.divmod(pairs,N-3)
            reduced=z.reshape(N,N).copy()
            np.add.at(reduced,(rows[:,None],cols[:,None]+np.arange(4)),-dual[:,None]*W[None,:])
            q_const=cap*abs(dual).sum()+dual@observed_difference[rows,cols]
            magnitude=EPS[0]*(abs(z).sum()+abs(W).sum()*abs(dual).sum())+r+cap*abs(dual).sum()+abs(dual)@abs(observed_difference[rows,cols])
            outward=ROW_OUTWARD_NM+8*np.finfo(float).eps*(z.size+shape[0]*shape[1]+8)*magnitude
            profiles[0,j,s]=piecewise_support(z,initial,EPS[0],r+outward)
            profiles[1,j,s]=piecewise_support(reduced.ravel(),initial,EPS[0],r+q_const+outward)
    return profiles


def controls():
    v=np.array([-.7,1.,.3,-.6])
    initial=np.array([-.2,0.,-.2,.2])
    f=piecewise_support(v,initial,.2)
    deviations=np.linspace(0.,.4,9)
    differences=[]
    for rho in deviations:
        lo,hi=np.maximum(-.2,initial-rho),np.minimum(.2,initial+rho)
        plain=max(v@e for e in product(*np.c_[lo,hi]))
        differences.append(abs(plain-np.min(f[:,0]+rho*f[:,1])))
    assert max(differences)<TOL
    c=np.full(8,.15)
    arcs=np.zeros((1,8,2,2,2))
    arcs[...,1]=1.
    toy=solve_minimum_radius(c,np.full(8,RASTER_RADIUS),np.eye(8),arcs)
    want=.15-SOLVER_MARGIN
    assert toy['status']==0 and abs(toy['dual_rho_nm']-want)<1e-8
    return {'box_vertices_maximum_discrepancy_nm':max(differences),'toy_unpadded_rho_nm':.15,
            'toy_padded_rho_nm':toy['dual_rho_nm']}


def local_witness_distance(parent,readings):
    older=parent.parent/'round-62'
    r62=checked_result(older,R62_SHA)
    entry=r62['folds'][1]
    path=older/entry['witness_file']
    assert entry['nonpositive_physical_witness'] and digest(path)==entry['witness_sha256']
    with np.load(path,allow_pickle=False) as data:
        displacement=data['delta_grid_nm'].ravel()+readings.raster_drift@data['native_baseline']
        alternate=readings.error[:N*N]-displacement
        assert np.max(abs(alternate))<=EPS[0]+TOL and data['p95_nm'][1]<0.
        return {'raster_shift_nm':float(np.max(abs(displacement))),
                'native_alternate_error_max_nm':float(np.max(abs(alternate))),
                'witness_second_fold_p95_nm':float(data['p95_nm'][1]),'witness_sha256':digest(path),
                'scope':'local curvature witness from R62 only'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    previous=checked_result(args.parent,R65_SHA)
    receipt=json.loads((args.parent/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==R65_SHA and previous['observations']['new_real_measurements']==0
    sealed=args.parent/previous['certificate']['file']
    assert digest(sealed)==previous['certificate']['sha256']
    checkpoint=args.parent/'checkpoint.json'
    assert digest(checkpoint)==previous['support_checkpoint_sha256']
    old_support=json.loads(checkpoint.read_text())['support']
    r61,fixed,a,identity,y,ref_cap,earlier=build_readouts(args.parent)
    with np.load(sealed,allow_pickle=False) as info:
        directions=info['directions']
        np.testing.assert_array_equal(directions,np.vstack([np.eye(108),earlier]))
        trials=construct_profiles(directions,a,ref_cap,direct_third_difference(y[:N*N].reshape(N,N)),
                                  previous['four_point_curvature_cap_nm']+ROW_OUTWARD_NM,fixed.error[:N*N],
                                  info['offsets'],info['flat_index'],info['signed_multiplier'])
    old_box=np.array([[s['readout_box_support_nm'] for s in r['support']] for r in old_support])
    old_curved=np.array([[s['certified_support_nm'] for s in r['support']] for r in old_support])
    replay=[float(np.max(abs(support_at(trials[:1],RASTER_RADIUS)-old_box))),
            float(np.max(abs(support_at(trials,RASTER_RADIUS)-old_curved)))]
    assert max(replay)<TOL
    np.testing.assert_allclose(support_at(trials[:1],0.),support_at(trials,0.),atol=TOL,rtol=0)
    protocol=Path(__file__).with_name('protocol.md')
    (args.output/'protocol.md').write_bytes(protocol.read_bytes())
    standard=controls()
    file=args.output/'error-distance-supports.npz'
    np.savez_compressed(file,directions=directions,lines=trials)
    file_info={'file':file.name,'sha256':digest(file),'affine_array_shape':list(trials.shape)}
    centers=fixed.center[108:]
    radius=np.r_[np.full(N*N,EPS[0]),ref_cap]
    pairs=pair_constraints(a*radius)
    methods=[]
    for tag,profile in [('readout_box',trials[:1]),('curvature_supports',trials)]:
        base=independent_radius(centers,profile)
        status=solve_minimum_radius(centers,abs(a)@radius,directions,profile,pairs)
        dual=status['dual_rho_nm']
        lower=max(base['independent_rho_lower_nm'],dual-SOLVER_MARGIN if dual is not None else 0.)
        methods.append({'method':tag,**base,'mixed_integer':status,'certified_native_shift_lower_nm':lower})
        atomic_json(args.output/'checkpoint.json',{'methods':methods,'support':file_info})
        print(f'{tag}: certified native displacement at least {lower:.9f} nm',flush=True)
    first,second=methods
    local=local_witness_distance(args.parent,fixed)
    assert first['certified_native_shift_lower_nm'] <= local['raster_shift_nm'] + TOL
    report={'parent_result_sha256':R65_SHA,'inherited_source_archive_sha256':previous['inherited_source_archive_sha256'],
            'program_sha256':digest(Path(__file__)),'protocol_sha256':digest(protocol),
            'theory_sha256':digest(protocol.with_name('theory.md')),'parent_dual_sha256':digest(sealed),
            'original_reads':{'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0},
            'native_error_distance_variable_max_nm':RASTER_RADIUS,'original_readout_error_box_nm':EPS.tolist(),
            'full_box_replay_deviation_nm':replay,'observed_linear_response':identity,'controls':standard,
            'inherited_first_fold_outer_nm':previous['first_fold_cover_inherited_nm'],
            'inherited_second_fold_outer_nm':previous['second_fold']['covered_intersection_nm'],
            'analytic_p95_nm':previous['analytic_truth_p95_nm'],'methods':methods,'local_R62_comparator':local,
            'reference_only_reversal_ruled_out_in_simulation':second['certified_native_shift_lower_nm']>0.,
            'feasible_global_negative_surface_found':False,'support':file_info,
            'checkpoint_sha256':digest(args.output/'checkpoint.json'),'seconds':time.monotonic()-start}
    atomic_json(args.output/'results.json',report)


if __name__=='__main__':
    main()
