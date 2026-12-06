"""Check the R66 error profile, rank bounds, and archived local comparator."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from joint_p95 import CUTOFF, RANK_PADDING, SOLVER_MARGIN, pair_constraints
from p95_raster_error_distance import (
    EPS, N, RASTER_RADIUS, ROW_OUTWARD_NM, W, build_readouts, controls,
    construct_profiles, direct_third_difference, independent_radius,
    local_witness_distance, solve_minimum_radius, support_at,
)
from p95_support_cuts import atomic_json
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL
from verify_curvature_support import RESULT_SHA as R65_SHA
from verify_witness import R39_SHA, R55_SHA


RESULT_SHA = 'debc9945f2bf7fb49dc8cac6228caff4c44c5860e787f1e5772f0e4ec0a020ed'


def verify(run, raw_zip):
    result = checked_result(run, RESULT_SHA)
    source = Path(__file__).with_name('p95_raster_error_distance.py')
    assert digest(source) == result['program_sha256']
    assert digest(source.with_name('protocol.md')) == digest(run/'protocol.md') == result['protocol_sha256']
    assert digest(source.with_name('theory.md')) == result['theory_sha256']
    raw_sha = digest(raw_zip)
    assert raw_sha == result['inherited_source_archive_sha256']
    status = run/'checkpoint.json'
    assert digest(status) == result['checkpoint_sha256']
    assert json.loads(status.read_text()) == {'methods':result['methods'],'support':result['support']}
    assert result['original_reads'] == {'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert result['original_readout_error_box_nm'] == EPS.tolist()
    assert result['native_error_distance_variable_max_nm'] == RASTER_RADIUS
    old = run.parent/'round-65'
    prior = checked_result(old,R65_SHA)
    archived = json.loads((old/'archive_receipt.json').read_text())
    assert archived['results_sha256']==result['parent_result_sha256']==R65_SHA
    support_path = old/prior['certificate']['file']
    assert digest(support_path)==result['parent_dual_sha256']==prior['certificate']['sha256']
    assert result['inherited_first_fold_outer_nm']==prior['first_fold_cover_inherited_nm']
    assert result['inherited_second_fold_outer_nm']==prior['second_fold']['covered_intersection_nm']
    assert result['analytic_p95_nm']==prior['analytic_truth_p95_nm']

    r39 = run.parent/'round-39'
    checked_result(r39,R39_SHA)
    checked_result(run.parent/'round-55',R55_SHA)
    register = r39/'nested_curvature_sources.csv'
    assert digest(register)==R39_SOURCES_SHA
    with register.open(newline='') as f:
        original = list(csv.DictReader(f))
    with (run.parent/'round-55'/'archive_replay.csv').open(newline='') as f:
        reused = list(csv.DictReader(f))
    assert len(original)==len({r['scan'] for r in original})==18
    assert len(reused)==4 and {r['original_acquisition']:r['sensor_forward'] for r in reused}==SOURCES
    assert {r['scan']:r['sensor_forward_id'] for r in original if float(r['size_um'])==1}==SOURCES

    _,fixed,a,identity,observed,ref_cap,previous = build_readouts(old)
    np.testing.assert_allclose(identity['linear_readout_identity_residual_nm'],
                               result['observed_linear_response']['linear_readout_identity_residual_nm'],
                               atol=TOL,rtol=0)
    np.testing.assert_allclose(identity['polynomial_gauge_residual_by_kind'],
                               result['observed_linear_response']['polynomial_gauge_residual_by_kind'],
                               atol=TOL,rtol=0)
    binary = run/result['support']['file']
    assert digest(binary)==result['support']['sha256']
    with np.load(binary,allow_pickle=False) as saved:
        directions,table = saved['directions'],saved['lines']
    np.testing.assert_array_equal(directions,np.vstack([np.eye(108),previous]))
    assert list(table.shape)==result['support']['affine_array_shape']
    initial = fixed.error[:N*N]
    dy = direct_third_difference(observed[:N*N].reshape(N,N))
    cap = prior['four_point_curvature_cap_nm']+ROW_OUTWARD_NM
    with np.load(support_path,allow_pickle=False) as saved:
        heads,flat,weights = saved['offsets'],saved['flat_index'],saved['signed_multiplier']
        np.testing.assert_array_equal(directions,saved['directions'])
    restored = construct_profiles(directions,a,ref_cap,dy,cap,initial,heads,flat,weights)
    np.testing.assert_allclose(table,restored,atol=TOL,rtol=0)
    maximum_check = 0.
    for i,u in enumerate(directions):
        direction = u@a
        reference = float(abs(direction[N*N:])@ref_cap)
        for s,sign in enumerate((1.,-1.)):
            start,end = heads[2*i+s:2*i+s+2]
            ids,dual = flat[start:end],weights[start:end]
            r,c = np.divmod(ids,N-3)
            twice = (sign*direction[:N*N]).reshape(N,N).copy()
            np.add.at(twice,(r[:,None],c[:,None]+np.arange(4)),-dual[:,None]*W[None,:])
            penalty = cap*abs(dual).sum()+dual@dy[r,c]
            for family,native,add in [(0,sign*direction[:N*N],0.),(1,twice.ravel(),penalty)]:
                for distance in (0.,EPS[0],RASTER_RADIUS):
                    lo,hi = np.maximum(-EPS[0],initial-distance),np.minimum(EPS[0],initial+distance)
                    check = float(np.maximum(native*lo,native*hi).sum()+reference+add)
                    recorded = float(np.min(table[family,i,s,:,0]+distance*table[family,i,s,:,1]))
                    assert 0. <= recorded-check < TOL
                    maximum_check=max(maximum_check,recorded-check)
    p = json.loads((old/'checkpoint.json').read_text())['support']
    baseline = np.array([[s['readout_box_support_nm'] for s in g['support']] for g in p])
    curved = np.array([[s['certified_support_nm'] for s in g['support']] for g in p])
    returned = [np.max(abs(support_at(table[:1],RASTER_RADIUS)-baseline)),
                np.max(abs(support_at(table,RASTER_RADIUS)-curved))]
    np.testing.assert_allclose(returned,result['full_box_replay_deviation_nm'],atol=TOL,rtol=0)
    np.testing.assert_allclose(support_at(table[:1],0.),support_at(table,0.),atol=TOL,rtol=0)
    assert result['controls']==controls()
    assert result['local_R62_comparator']==local_witness_distance(old,fixed)

    native_center = fixed.center[108:]
    gains = np.r_[np.full(N*N,EPS[0]),ref_cap]
    pairs = pair_constraints(a*gains)
    checks=[]
    for table_now,method in zip((table[:1],table),result['methods'],strict=True):
        basic = independent_radius(native_center,table_now)
        for key,value in basic.items():
            np.testing.assert_allclose(value,method[key],atol=TOL,rtol=0)
        state = method['mixed_integer']
        candidate = state['score_candidate']
        scores = np.array(candidate['scores_nm'])
        deviations = scores-native_center
        retained = candidate['rho_nm']
        selected = directions@deviations
        support = support_at(table_now,retained)
        assert np.max(-selected-support[:,0])<=1e-7
        assert np.max(selected-support[:,1])<=1e-7
        left,lo,hi = pairs
        paired = left@deviations
        assert np.all(paired>=lo-1e-7) and np.all(paired<=hi+1e-7)
        actual = float(np.quantile(scores,CUTOFF))
        np.testing.assert_allclose(actual,candidate['p95_nm'],atol=TOL,rtol=0)
        assert actual<=SOLVER_MARGIN+RANK_PADDING
        replay = solve_minimum_radius(native_center,abs(a)@gains,directions,table_now,pairs)
        assert replay['status']==state['status']==0
        np.testing.assert_allclose(replay['dual_rho_nm'],state['dual_rho_nm'],atol=1e-8,rtol=0)
        lower=max(basic['independent_rho_lower_nm'],replay['dual_rho_nm']-SOLVER_MARGIN)
        np.testing.assert_allclose(lower,method['certified_native_shift_lower_nm'],atol=1e-8,rtol=0)
        checks.append({'method':method['method'],'oracle_p95_lower_nm':basic['oracle_native_error_fixed_p95_lower_nm'],
                       'independent_rho_lower_nm':basic['independent_rho_lower_nm'],
                       'rank_rho_lower_nm':lower,'rank_status':replay['status']})
    assert result['reference_only_reversal_ruled_out_in_simulation'] and checks[1]['rank_rho_lower_nm']>0.
    assert not result['feasible_global_negative_surface_found']
    return {'result_sha256':RESULT_SHA,'program_sha256':digest(source),'verifier_sha256':digest(Path(__file__)),
            'protocol_sha256':result['protocol_sha256'],'theory_sha256':result['theory_sha256'],
            'original_archive_sha256':raw_sha,'parent_result_sha256':R65_SHA,'parent_dual_sha256':digest(support_path),
            'support_npz_sha256':digest(binary),'checkpoint_sha256':digest(status),
            'original_acquisitions_previously_registered':len(original),
            'original_acquisitions_previously_replayed_R55':len(reused),'new_real_measurements':0,
            'profile_senses_replayed':240,'maximum_outward_support_difference_nm':maximum_check,
            'fixed_readouts':result['original_reads'],'replayed_methods':checks,
            'local_R62_comparator':result['local_R62_comparator']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
