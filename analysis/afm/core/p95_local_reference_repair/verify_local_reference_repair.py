"""Replay R80 in exact original coordinates, independently of its search LP."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_local_reference_repair import (FixedReadings, LocalDepthChanges, R62_SHA, R73_SHA, R75_SHA, R76_SHA, R78_SHA,
    R79_SHA, ReadoutOuter, SharedRaster, WEIGHTS, bounds_for_local, case_inputs,
    margin_system, model_digest, rat, rational_rows, read_model_inputs, slacks, sparse_rows)
from p95_shared_raw_rank_patterns import N
from p95_support_cuts import atomic_json
from verify_drift_full_model_bound import verify_acquisition_units
from verify_exact_segment import decode
from verify_shared_raw_rank_patterns import exact_depths_from_grid, group_value


RESULT_SHA = '7b5d2e390cdf49e7daa5b39f1fdf3d9cd02174eb620874b4c0043d5c69c86c62'


def corrected_coordinates(shared,original,u,radius):
    x = list(map(rat,original))
    before = tuple(x)
    for j,v in zip(shared.columns,u,strict=True):
        x[j] += radius*rat(v)
    kept = np.ones(shared.raw_width,dtype=bool)
    kept[shared.columns]=False
    assert all(x[j]==before[j] for j in np.flatnonzero(kept))
    assert all(abs(a)<=rat(b) for a,b in zip(x,shared.caps,strict=True))
    return tuple(x)


def exact_native_changes(shared,z):
    """Native height difference at each retained pixel using the original row basis."""
    s = shared.model.stress
    change = []
    for k,pixel in enumerate(shared.image_indices.tolist()):
        y,x = divmod(pixel,N)
        j = shared.count+3*y
        kx = Fraction(2*x-(N-1),N)
        change.append(s[pixel]-z[k]-z[j]-kx*(z[j+1]+kx*z[j+2]))
    return tuple(change)


def exact_project_native_changes(shared,change):
    D = max(v.denominator for v in change)
    assert all(D%v.denominator==0 for v in change)
    h = np.array([v.numerator*(D//v.denominator) for v in change],dtype=object)
    W = shared.weights
    result = []
    for k in range(108):
        a,b = W.indptr[k:k+2]
        weights = [float(v).as_integer_ratio() for v in W.data[a:b]]
        denom = max(y for _,y in weights)
        scaled = np.array([x*(denom//y) for x,y in weights],dtype=object)
        delta = Fraction(int(h[W.indices[a:b]]@scaled),D*denom)
        result.append(rat(shared.truth[k])-rat(shared.center[k])+delta)
    return tuple(result)


def verify_case(shared,local,depth,groups,raw,b0,old_vector,record,archive):
    fresh = record['candidate']
    assert fresh and fresh['exact_finite_model_witness']
    d0 = exact_depths_from_grid(shared,old_vector)
    q0,p0 = group_value(depth.center,d0,groups)
    assert q0==decode(record['initial_group_score_exact_nm'])<0
    radius = decode(record['maximum_safe_radius_exact_nm'])
    L0 = decode(record['fixed_group_Lipschitz_exact'])
    assert L0==sum(w*max(local.l1[i] for i in ids) for w,ids in zip(WEIGHTS,groups,strict=True))
    assert 0<radius<=-q0/(2*L0) and float(radius)==record['maximum_safe_radius_nm']
    assert rat(np.nextafter(float(radius),np.inf))>-q0/(2*L0)
    score_upper = rat(record['group_score_upper_over_radius_nm'])
    assert q0+radius*L0<=score_upper<0
    narrow = raw[:,shared.columns].tocsr()
    original = tuple(map(rat,old_vector[shared.columns]))
    raw_rows = rational_rows(narrow,b0)
    raw_slack = slacks(raw_rows,original)
    depth_slack = slacks(depth.exact_rows,d0)
    assert float(min(raw_slack))==record['initial_raw_minimum_slack_nm']<0<=min(depth_slack)
    original_limits = shared.caps[shared.columns]
    bounds = bounds_for_local(original,original_limits,radius)
    A,b,E = margin_system(narrow,sparse_rows(depth.exact_rows,108),local.matrix,raw_slack,depth_slack,radius)
    assert model_digest(A,b,bounds)==record['matrix_sha256']
    assert model_digest(E,np.zeros(E.shape[0]),bounds)==record['equality_matrix_sha256']
    with np.load(archive,allow_pickle=False) as blob:
        np.testing.assert_array_equal(blob['mutable_column_indices'],shared.columns)
        np.testing.assert_array_equal(blob['original_pixel_indices'],shared.image_indices)
        u = blob['normalized_repair']
        fit = blob['normalized_solver_candidate']
        np.testing.assert_array_equal(u,np.clip(fit[:len(original)],bounds[:,0],bounds[:,1]))
        assert float(fit[-1])==record['numeric_margin_scaled']
    q = corrected_coordinates(shared,old_vector,u,radius)
    native_change = exact_native_changes(shared,q)
    d1 = exact_project_native_changes(shared,native_change)
    named = tuple(map(decode,fresh['exact_depth_deltas_nm']))
    assert d1==named
    for j,(terms,_) in enumerate(local.rows):
        assert d1[j]-d0[j]==radius*sum(a*rat(u[k]) for k,a in terms)
    raw_min = min(slacks(rational_rows(raw,b0),q))
    depth_min = min(slacks(depth.exact_rows,d1))
    assert raw_min==decode(fresh['raw_inequality_minimum_slack_exact_nm'])>0
    assert depth_min==decode(fresh['depth_minimum_slack_exact_nm'])>0
    assert min(depth_min,raw_min)>0 and fresh['original_box_feasible']
    assert fresh['unchanged_omitted_pixels'] and not fresh['continuous_physical_surface_certified']
    g,p = group_value(depth.center,d1,groups)
    assert p<=g<=q0+L0*radius<0
    assert g==decode(fresh['fixed_group_score_exact_nm']) and float(g)==fresh['fixed_group_score_nm']
    assert p==decode(fresh['original_P95_exact_nm']) and float(p)==fresh['original_P95_nm']
    correction = radius*max(abs(rat(v)) for v in u)
    assert correction==decode(fresh['maximum_raw_correction_exact_nm'])
    return {'initial_provisional_group_nm':float(q0),'initial_provisional_P95_nm':float(p0),
            'exact_finite_group_nm':float(g),'exact_finite_P95_nm':float(p),'local_radius_nm':float(radius),
            'maximum_correction_nm':float(correction),'minimum_original_row_slack_nm':float(raw_min),
            'minimum_depth_row_slack_nm':float(depth_min),'all_retained_native_pixels_exact':shared.count,
            'certificate_sha256':record['certificate_sha256']}


def verify(run,archive):
    d = checked_result(run,RESULT_SHA)
    root = run.parent
    code = Path(__file__).with_name('p95_local_reference_repair.py')
    s = json.loads((run/'status.json').read_text())
    assert s['state']=='completed' and s['return_code']==0 and s['result_sha256']==RESULT_SHA
    assert digest(archive)==d['raw_data_sha256'] and digest(code)==d['program_sha256']
    assert digest(run/'protocol.md')==digest(code.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(code.with_name('theory.md'))==d['theory_sha256']
    ck = run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['fixed_budget_seconds']==120.
    assert d['per_case_lp_seconds']==16. and d['new_real_acquisitions']==0
    assert d['controls']=={'repairable_row_excess_nm_after':float(Fraction(1,8)-Fraction(1,2)),
                           'unrepairable_row_excess_nm_after':float(Fraction(3,4)-Fraction(1,2))}
    r79 = checked_result(root/'round-79',R79_SHA)
    bind = json.loads((root/'round-79'/'archive_receipt.json').read_text())
    parent_check = root/'round-79'/'verification.json'
    assert bind['results_sha256']==d['parent_result_sha256']==R79_SHA
    assert digest(parent_check)==d['parent_verification_sha256']==bind['verification_sha256']
    old_check = json.loads(parent_check.read_text())
    assert d['original_readouts']==r79['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    r75 = checked_result(root/'round-75',R75_SHA)
    r76 = checked_result(root/'round-76',R76_SHA)
    r78 = checked_result(root/'round-78',R78_SHA)
    r77 = checked_result(root/'round-77',r78['parent_R77_result_sha256'])
    shared = SharedRaster(ReadoutOuter(FixedReadings(checked_result(root/'round-62',R62_SHA)),r75['methods']))
    local = LocalDepthChanges(shared)
    center,_,frame = read_model_inputs(root,checked_result(root/'round-73',R73_SHA))
    assert len(shared.columns)==d['repair_variable_count']==2894
    assert shared.count-len(shared.model.pixels)==d['unchanged_active_original_raster_pixels']==24480
    np.testing.assert_array_equal(center,shared.center)
    checks = {}
    for layout,modes in d['cases'].items():
        checks[layout] = {}
        for mode,b in modes.items():
            depth,groups,_,raw,b0 = case_inputs(center,frame,r75,r76,r77,r78,shared,layout,mode)
            old = r79['cases'][layout][mode]
            metrics = old_check['methods'][layout][mode]
            assert b['fixed_rank_groups']==list(groups)==old['fixed_groups']
            assert b['solver_status']==0 and b['r79_LP_group_lower_nm']==old['rational_group_lower_numeric_nm']
            assert b['r79_analytic_seed_group_upper_nm']==metrics['replayed_group_upper_nm']
            assert b['inherited_physical_minimum_bracket_nm']==old['inherited_physical_minimum_bracket_nm']
            saved = root/'round-79'/old['certificate']
            own = run/b['certificate']
            assert digest(saved)==b['r79_certificate_sha256']==old['certificate_sha256']
            assert digest(own)==b['certificate_sha256']
            with np.load(saved,allow_pickle=False) as npz:
                np.testing.assert_array_equal(npz['original_pixel_indices'],shared.image_indices)
                z0 = np.clip(npz['numerical_linked_solution'][:shared.raw_width],-shared.caps,shared.caps)
            checks[layout][mode] = verify_case(shared,local,depth,groups,raw,b0,z0,b,own)
    n = sum(map(len,checks.values()))
    assert n==4 and d['first_fold_outer_nm']==r79['first_fold_outer_nm']
    return {'results_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':d['program_sha256'],
            'source_archive_sha256':d['raw_data_sha256'],'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'checkpoint_sha256':d['checkpoint_sha256'],'exact_finite_negative_witnesses':n,
            'first_fold_outer_nm':d['first_fold_outer_nm'],'original_readouts':d['original_readouts'],
            **verify_acquisition_units(root),'methods':checks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    v = verify(args.run,args.archive)
    atomic_json(args.output,v)
    print(json.dumps(v['methods']))


if __name__=='__main__':
    main()
