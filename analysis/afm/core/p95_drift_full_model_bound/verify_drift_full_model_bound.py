"""Verify the archived R76 lower certificates without rerunning the optimizers."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.sparse import vstack

from archive_equivalence import checked_result, digest
from p95_drift_full_model_bound import N, ROWS, FixedReadings, ReadoutOuter, model_digest
from p95_support_cuts import atomic_json
from reference_angle import SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL
from verify_cross_reference import RESULT_SHA as R73_SHA
from verify_exact_segment import basis_at, decode, rat
from verify_full_cross import (RESULT_SHA as R74_SHA, harmonic, old_reference_geometry,
                               replay_curve_sources)
from verify_relative_drift import RESULT_SHA as R75_SHA
from verify_slow_curvature import RESULT_SHA as R70_SHA
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = 'ff170f0ce634a4e2bb7227d578cb0f7ef8e37a743eebe4f1f52cf38ecfb72a57'


def absolute_affine_integral(left, right, a, b):
    if a*b >= 0:
        return (right-left)*(abs(a)+abs(b))/2
    return (right-left)*(a*a+b*b)/(2*(abs(a)+abs(b)))


def exact_peano(sites, query, cap):
    sites = {x*rat(SCALE_NM):w for x,w in sites.items()}
    query *= rat(SCALE_NM)
    assert sum(sites.values()) == 1 and sum(x*w for x,w in sites.items()) == query
    grid = sorted(set(sites) | {query})
    envelope = [max(query-t, 0)-sum(w*max(x-t, 0) for x,w in sites.items()) for t in grid]
    assert envelope[0] == envelope[-1] == 0
    area = sum(absolute_affine_integral(l,r,a,b) for l,r,a,b in zip(grid[:-1],grid[1:],envelope[:-1],envelope[1:],strict=True))
    return cap*area


def verify_transfers(model):
    upper_residue = 0.
    for i,((x,y,j),nodes) in enumerate(zip(model.coords,model.ref_maps,strict=True)):
        dy,dx = zip(*(divmod(k,N) for k in nodes))
        if j < 3:
            assert {model.x[k] for k in dy} == {y}
            sites = {model.x[xi]:w for xi,w in zip(dx,nodes.values(),strict=True)}
            cap = exact_peano(sites,x,rat(model.fixed.caps[0]))
        else:
            assert {model.x[k] for k in dx} == {x}
            sites = {model.x[yi]:w for yi,w in zip(dy,nodes.values(),strict=True)}
            cap = exact_peano(sites,y,rat(model.fixed.caps[1]))
        upper_residue = max(upper_residue,abs(float(cap)-model.fixed.transfer_caps[i]))
        assert cap <= rat(model.fixed.transfer_caps[i])+Fraction(1,10**10)
    return upper_residue


def exact_dual(A, rhs, caps, co, constant, indices, weights):
    residual = list(map(rat,co))
    shift = rat(constant)
    assert len(indices) == len(weights) == len(set(indices)) and np.all(np.diff(indices)>0)
    assert np.all((indices>=0)&(indices<A.shape[0])) and np.all(weights<=0)
    for i,multiplier in zip(indices,weights,strict=True):
        m = rat(multiplier)
        shift += rat(rhs[i])*m
        lo,hi = A.indptr[i:i+2]
        for j,v in zip(A.indices[lo:hi],A.data[lo:hi],strict=True):
            residual[j] -= rat(v)*m
    return shift-sum(abs(r)*rat(c) for r,c in zip(residual,caps,strict=True))


def verify_acquisition_units(root):
    checked_result(root/'round-39',R39_SHA)
    checked_result(root/'round-55',R55_SHA)
    source = root/'round-39'/'nested_curvature_sources.csv'
    assert digest(source)==R39_SOURCES_SHA
    with source.open(newline='') as f:
        scans = list(csv.DictReader(f))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as f:
        replays = list(csv.DictReader(f))
    assert len({r['scan'] for r in scans})==len(scans)==18
    assert {r['scan']:r['sensor_forward_id'] for r in scans if float(r['size_um'])==1}==SOURCES
    assert len(replays)==4 and {r['original_acquisition']:r['sensor_forward'] for r in replays}==SOURCES
    return {'registered_R39_acquisitions':len(scans),'prior_R55_replays':len(replays),
            'prior_R55_replay_ids':list(SOURCES),'new_real_acquisitions':0,'raw_rasters_rescored':0}


class KnownSurfaces:
    def __init__(self,root,model):
        self.model = model
        knots,self.anchors,self.source_hashes = replay_curve_sources(root,model.fixed)
        basis = [basis_at(knots,float(x)) for x in model.x]
        self.native = [[sum(a*b*u[i,j] for i,a in basis[p//N] for j,b in basis[p%N])
                        for p in model.pixels] for u,_,_ in self.anchors]
        self.row_polynomial = [[tuple(sum(a*q[i,k] for i,a in v) for k in range(3)) for v in basis]
                               for _,q,_ in self.anchors]
        pts,self.harmonic_secants,_ = old_reference_geometry(model.fixed)
        assert pts==model.coords
        self.y_secants = [(0,1)]*3
        for line in (3,4):
            a,b,c = ((x,y) for x,y,j in pts if j==line)
            slope = (c[1]-a[1])/(c[0]-a[0])
            offset = a[1]-slope*a[0]
            assert b[1]==offset+slope*b[0]
            self.y_secants.append((offset,slope))

    def variables(self,record,plane):
        w = list(map(decode,record['point_weights_H0_R67_R72']))[1:]
        tau = decode(record['harmonic_parameter_nm'])
        def mix(a,b):
            return w[0]*a+w[1]*b
        shape = self.model
        native = [shape.stress[p]-mix(a,b) for p,a,b in zip(shape.pixels,*self.native,strict=True)]
        rows = []
        for y,a,b in zip(shape.x,*self.row_polynomial,strict=True):
            l,m,r = [harmonic(t,y) for t in (Fraction(-1),Fraction(0),Fraction(1))]
            tilt = (m,(r-l)/2,(l+r)/2-m)
            rows.extend(-mix(v,z)-tau*h+(-plane*y if k==0 else 0)
                        for k,(v,z,h) in enumerate(zip(a,b,tilt,strict=True)))
        ref = [mix(a,b)-tau*h-plane*y for a,b,h,y in zip(self.anchors[0][2],self.anchors[1][2],
               (n for v in self.harmonic_secants for n in v),(n for v in self.y_secants for n in v),strict=True)]
        return np.array([float(v) for v in native+rows+ref+[Fraction(0)]])


def verify(run,archive):
    root = run.parent
    result = checked_result(run,RESULT_SHA)
    status = json.loads((run/'status.json').read_text())
    program = Path(__file__).with_name('p95_drift_full_model_bound.py')
    assert status['state']=='completed' and status['return_code']==0 and status['result_sha256']==RESULT_SHA
    assert digest(archive)==result['raw_data_sha256'] and digest(program)==result['program_sha256']
    assert digest(program.with_name('protocol.md'))==digest(run/'protocol.md')==result['protocol_sha256']
    assert digest(program.with_name('theory.md'))==result['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==result['checkpoint_sha256']
    state = json.loads(ck.read_text())
    assert state['stage']=='method_completed' and state['methods']==result['methods']
    proof = run/result['dual_npz']
    assert digest(proof)==state['dual_sha256']==result['dual_sha256']
    assert result['certification_status']=='completed' and result['elapsed_seconds']<result['fixed_budget_seconds']==120.
    assert result['aperture_budget_seconds']==2.5
    r75 = checked_result(root/'round-75',R75_SHA)
    r74 = checked_result(root/'round-74',R74_SHA)
    r73 = checked_result(root/'round-73',R73_SHA)
    r70 = checked_result(root/'round-70',R70_SHA)
    receipt_path = root/'round-75'/'archive_receipt.json'
    receipt = json.loads(receipt_path.read_text())
    verified_parent = root/'round-75'/'verification.json'
    assert digest(verified_parent)==receipt['verification_sha256']
    assert receipt['results_sha256']==result['parent_result_sha256']==R75_SHA
    assert result['original_readouts']==r75['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert result['new_real_acquisitions']==0
    sweep = root/'round-73'/r73['design_sweep_file']
    assert digest(sweep)==r73['design_sweep_sha256']
    focus = result['selected_second_fold_indices']
    old = r70['second_fold_mixed_ranking']['lower_array_nm']
    assert focus==json.loads(sweep.read_text())['old_frozen_seven_indices']==sorted(range(108),key=lambda j:(-old[j],j))[:7]
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    model = ReadoutOuter(fixed,r75['methods'])
    assert model.rho==decode(result['unrounded_x_plane_reference_residue_max'])
    assert all(result[k]==v for k,v in model.geometric_caps.items())
    assert len(model.pixels)==result['retained_pixel_error_count'] and ROWS-len(model.pixels)==result['projected_pixel_error_count']
    max_peano_error = verify_transfers(model)
    old_rows,rhs,pad = model.encode(model.original_constraints())
    assert old_rows.shape==(result['original_rows_in_relaxation'],result['active_variable_count'])
    assert pad==result['max_outward_row_conversion_nm'] and model_digest(old_rows,rhs,model.bounds)==result['common_system_sha256']
    depth = fixed.truth[108:]
    anchor_truth_p95 = np.quantile(fixed.truth.reshape(2,108),.95,axis=1)
    parent = json.loads(verified_parent.read_text())['layout_replays']
    surfaces = KnownSurfaces(root,model)
    assert surfaces.source_hashes==r75['source_witnesses_R67_R69_R72_sha256']
    recovered = {}
    exact_count = 0
    with np.load(proof,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['retained_native_pixels'],model.pixels)
        for layout,methods in result['methods'].items():
            sites = r75['methods'][layout]['native_sites_yx']
            assert sites==r73['methods'][layout]['native_sites_yx']
            pp = parent[layout]['any_allowed_new_error']
            recovered[layout] = {}
            for kind,state in methods.items():
                raw,b,roundoff = model.encode(model.added_constraints(sites,kind=='relative'))
                A = vstack((old_rows,raw),format='csr')
                b = np.r_[rhs,b]
                assert model_digest(A,b,model.bounds)==state['system_sha256']
                assert raw.shape[0]==state['added_rows']==(8 if kind=='relative' else 6)
                assert roundoff==state['max_added_outward_rounding_nm']
                err = float(np.max(A@model.gauge_test-b))
                assert err<TOL and np.all(abs(model.gauge_test)<=model.bounds)
                case = r75['methods'][layout]['any_allowed_new_error'][f'{kind}_calibration']
                if kind=='mean':
                    old_witness = r74['methods'][layout]['any_allowed_new_error']['compared_methods']['all_five']
                    witness = surfaces.variables(old_witness,decode(case['plane_y_coefficient_nm']))
                else:
                    witness = surfaces.variables(case,Fraction(0))
                witness_excess = max(float(np.max(A@witness-b)),float(np.max(abs(witness)-model.bounds)))
                assert witness_excess<TOL
                assert [row['index'] for row in state['rows']]==focus
                attained = pp[f'{kind}_calibrated_p95_nm'][1]
                np.testing.assert_allclose(state['known_attainable_upper_nm'],attained,atol=TOL,rtol=0)
                numeric_slack, exact = [], []
                for row in state['rows']:
                    i = row['index']
                    assert row['solver_status']==0 and row['old_individual_lower_nm']==old[i]
                    co,constant = model.objective(i)
                    key = row['dual_key']
                    safe = exact_dual(A,b,model.bounds,co,constant,saved[key+'_indices'],saved[key+'_weights'])
                    lo = rat(row['linear_dual_lower_nm'])
                    assert lo<=safe<=rat(depth[i])+rat(TOL)
                    numeric_slack.append(float(safe-lo))
                    exact.append(max(old[i],float(safe)))
                    assert row['individual_lower_nm']==max(old[i],float(lo))
                    exact_count+=1
                lo,hi = sorted(rat(row['individual_lower_nm']) for row in state['rows'])[:2]
                reported = rat(state['p95_seven_apertures_lower_nm'])
                assert 0<=(7*lo+13*hi)/20-reported<rat(TOL)
                prior = r73['methods'][layout]['robust_joint_lower_nm']
                assert state['prior_lower_nm']==state['certified_p95_lower_nm']==prior
                assert not state['strictly_positive_certified'] and reported<rat(prior)<0<attained
                x0,x1 = sorted(exact)[:2]
                assert .35*x0+.65*x1<prior
                recovered[layout][kind] = {'second_fold_minimum_bracket_nm':[prior,attained],
                                           'seven_aperture_lower_nm':float(reported),
                                           'exact_replay_minus_reported_dual_range_nm':[min(numeric_slack),max(numeric_slack)],
                                           'known_analytic_max_row_excess_nm':err,
                                           'archived_attained_witness_max_excess_nm':witness_excess,
                                           'verified_dual_count':len(exact)}
    assert exact_count==28
    assert result['first_fold_outer_nm']==r75['original_p95_first_fold_outer_nm']
    assert result['first_fold_outer_nm'][0]<=anchor_truth_p95[0]<=result['first_fold_outer_nm'][1]
    small = result['controls']
    assert small['exact_small_lower_nm']==-.45 and -.450002<small['computed_safe_small_lower_nm']<=-.45
    return {'results_sha256':RESULT_SHA,'program_sha256':digest(program),'verifier_sha256':digest(Path(__file__)),
            'source_archive_sha256':result['raw_data_sha256'],'protocol_sha256':result['protocol_sha256'],
            'theory_sha256':result['theory_sha256'],'checkpoint_sha256':result['checkpoint_sha256'],
            'dual_npz_sha256':result['dual_sha256'],'parent_R75_verification_sha256':digest(verified_parent),
            'absolute_peano_box_replay_max_difference_nm':max_peano_error,
            'original_readouts':result['original_readouts'],**verify_acquisition_units(root),
            'analytic_truth_p95_nm':anchor_truth_p95.tolist(),'first_fold_outer_nm':result['first_fold_outer_nm'],
            'seven_apertures':focus,'exact_duals_checked':exact_count,'methods':recovered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archive','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    out = verify(args.run,args.archive)
    atomic_json(args.output,out)
    print(json.dumps({'exact_duals_checked':out['exact_duals_checked'],'methods':out['methods']}))


if __name__=='__main__':
    main()
