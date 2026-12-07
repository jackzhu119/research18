"""Replay each archived pair certificate on the original readout coefficients."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.sparse import vstack

from archive_equivalence import checked_result, digest
from p95_drift_full_model_bound import FixedReadings, NE, ReadoutOuter, R62_SHA, R75_SHA, model_digest, rat
from p95_shared_pixel_rank_pairs import ApertureForms
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_drift_full_model_bound import RESULT_SHA as R76_SHA, exact_dual, verify_acquisition_units
from verify_exact_segment import decode


RESULT_SHA = '7439f4b186734c96610e3278d425a2c3489eb46783b1453023fcc1daf33f5089'
LOW = Fraction(7,20)
HIGH = 1-LOW


def rank_on_pair(x,y):
    a,b = sorted((rat(x),rat(y)))
    return LOW*a+HIGH*b


def check_rank_control(saved):
    assert saved['opposite_error_sign']['pair_minimum_nm']==.5
    assert saved['same_error_sign']['pair_minimum_nm']==-.5
    for name,sign in (('opposite_error_sign',-1),('same_error_sign',1)):
        # The two linear branches can cross only at zero on this unit interval.
        score = min(rank_on_pair(.5+e,.5+sign*e) for e in (-1,0,1))
        assert score==rat(saved[name]['pair_minimum_nm'])
        assert saved[name]['separate_marginal_lower_nm']==-.5
    for d in ((-1,2,2,0,3,4,9),(6,2,0,-2,3,6,1),(0,0,0,0,0,0,0)):
        assert min(rank_on_pair(*p) for p in combinations(d,2))==rank_on_pair(*sorted(d)[:2])


def exact_pixel_weights(fixed,model,indices):
    return {i:{int(k):rat(w) for k,w in zip(fixed.aperture[108+i].indices,
                                            fixed.aperture[108+i].data,strict=True)
               if k not in model.pixel_index} for i in indices}


def omitted_radius(a,b,mean):
    complement = 1-mean
    overlap = a.keys() & b.keys()
    separate = NE*(mean*sum(map(abs,a.values()))+complement*sum(map(abs,b.values())))
    reduction = NE*sum(abs(mean*a[k])+abs(complement*b[k])-abs(mean*a[k]+complement*b[k]) for k in overlap)
    return separate-reduction,separate


def check_hull_projection(forms,data):
    max_error = 0.
    for pair,co,center,vertices in data.values():
        w = forms.weights[pair]
        for a in (LOW,Fraction(9,20),Fraction(1,2),Fraction(11,20),HIGH):
            v = np.array([float(a),float(1-a)])
            error = float(abs(np.min(v@vertices)+float(NE)*np.abs(v@w).sum()))
            max_error = max(error,max_error)
            assert error<1e-11
    return max_error


def replay_candidate(archive,case,specs,model,A,b):
    eligible = [r for r in case['pairs'] if r.get('relaxed_primal_max_violation',float('inf'))<=1e-7]
    best = min(eligible,key=lambda r:r['relaxed_primal_pair_nm'])
    key = f"pair_{best['pair'][0]}_{best['pair'][1]}"
    assert key==case['numeric_reduced_primal_pair_key']
    assert best['relaxed_primal_pair_nm']==case['numeric_reduced_primal_pair_nm']
    z,mu,depth = [archive[key+'_primal_'+v] for v in ('retained','hull_weights','pair_depths')]
    _,c,center,vertices = specs[tuple(best['pair'])]
    np.testing.assert_allclose(center+c@z+vertices@mu,depth,rtol=0,atol=1e-11)
    violation = max(float(np.max(A@z-b)),float(np.max(abs(z)-model.bounds)),float(-mu.min()),abs(float(mu.sum())-1))
    assert abs(violation-best['relaxed_primal_max_violation'])<TOL and violation<=1e-7
    assert abs(float(rank_on_pair(*depth))-best['relaxed_primal_pair_nm'])<1e-11
    return {'pair':best['pair'],'replayed_value_nm':best['relaxed_primal_pair_nm'],
            'maximum_relaxed_constraint_excess':violation,'physical_witness':False}


def verify(run,raw_archive):
    root = run.parent
    d = checked_result(run,RESULT_SHA)
    program = Path(__file__).with_name('p95_shared_pixel_rank_pairs.py')
    assert digest(program)==d['program_sha256'] and digest(raw_archive)==d['raw_data_sha256']
    assert digest(run/'protocol.md')==digest(program.with_name('protocol.md'))==d['protocol_sha256']
    assert digest(program.with_name('theory.md'))==d['theory_sha256']
    state = json.loads((run/'status.json').read_text())
    assert state['state']=='completed' and state['return_code']==0 and state['result_sha256']==RESULT_SHA
    checkpoint = run/'checkpoint.json'
    assert digest(checkpoint)==d['checkpoint_sha256']
    stage = json.loads(checkpoint.read_text())
    assert stage['stage']=='case_completed' and stage['cases']==d['cases']
    assert d['certification_status']=='completed' and d['elapsed_seconds']<d['fixed_budget_seconds']==120.
    assert d['pair_budget_seconds']==1. and d['new_real_acquisitions']==0
    r76 = checked_result(root/'round-76',R76_SHA)
    receipt = json.loads((root/'round-76'/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==d['parent_result_sha256']==R76_SHA
    assert digest(root/'round-76'/'verification.json')==receipt['verification_sha256']==d['parent_verification_sha256']
    assert d['original_readouts']==r76['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['first_fold_outer_nm']==r76['first_fold_outer_nm']
    r75 = checked_result(root/'round-75',R75_SHA)
    fixed = FixedReadings(checked_result(root/'round-62',R62_SHA))
    model = ReadoutOuter(fixed,r75['methods'])
    common,rhs,_ = model.encode(model.original_constraints())
    assert model_digest(common,rhs,model.bounds)==r76['common_system_sha256']==d['common_system_sha256']
    focus = d['fixed_apertures']
    assert focus==r76['selected_second_fold_indices']==[92,91,65,64,38,37,11]
    pairs = list(combinations(focus,2))
    forms = ApertureForms(model,focus)
    specs = {p:forms.pair_data(*p) for p in pairs}
    omitted = exact_pixel_weights(fixed,model,focus)
    assert len(set().union(*(set(v) for v in omitted.values())))==d['number_of_distinct_omitted_pixels_in_pair_endpoints']
    assert len(model.pixels)==d['active_original_raster_pixels']
    hull_error = check_hull_projection(forms,specs)
    check_rank_control(d['controls'])
    out = {}
    count = 0
    for layout,methods in d['cases'].items():
        out[layout] = {}
        for calibration,case in methods.items():
            saved = run/case['npz']
            assert digest(saved)==case['npz_sha256']
            prior = r76['methods'][layout][calibration]
            marginal = {r['index']:r['individual_lower_nm'] for r in prior['rows']}
            assert [tuple(r['pair']) for r in case['pairs']]==pairs
            more,extra,_ = model.encode(model.added_constraints(r75['methods'][layout]['native_sites_yx'],calibration=='relative'))
            A,b = vstack((common,more),format='csr'),np.r_[rhs,extra]
            assert model_digest(A,b,model.bounds)==prior['system_sha256']
            assert np.max(A@model.gauge_test-b)<TOL
            safe_slacks,exact_bounds = [],[]
            positive_marginals,max_positive = 0,0.
            with np.load(saved,allow_pickle=False) as snapshots:
                np.testing.assert_array_equal(snapshots['retained_native_pixels'],model.pixels)
                for row,(i,j) in zip(case['pairs'],pairs,strict=True):
                    assert row['solver_status']==0
                    pair,_,_,vertices = specs[i,j]
                    assert vertices.shape[1]==row['omitted_box_lower_vertices']
                    a = decode(row['blend_on_first'])
                    assert LOW<=a<=HIGH
                    combined,separate = omitted_radius(omitted[i],omitted[j],a)
                    co,constant,c0,s0 = forms.objective(pair,a)
                    assert c0==combined and s0==separate
                    assert [float(v) for v in (combined,separate,separate-combined)]==[
                        row['omitted_shared_radius_nm'],row['omitted_separate_radius_nm'],row['omitted_box_cancellation_nm']]
                    name = f'pair_{i}_{j}'
                    assert name==row['dual_key']
                    slopes = snapshots[name+'_dual_multiplier']
                    # R77 converts numerical multipliers to nonpositive ones before certification.
                    positive_marginals += int(np.count_nonzero(slopes>0))
                    max_positive = max(max_positive,float(np.max(slopes,initial=0.)))
                    rhs_value = exact_dual(A,b,model.bounds,co,constant,snapshots[name+'_dual_index'],np.minimum(slopes,0.))
                    assert rat(row['paired_dual_lower_nm'])<=rhs_value<=rank_on_pair(fixed.truth[108+i],fixed.truth[108+j])+rat(TOL)
                    marginal_lower = rank_on_pair(marginal[i],marginal[j])
                    assert 0<=marginal_lower-rat(row['marginal_baseline_nm'])<rat(TOL)
                    assert row['pair_lower_nm']==max(row['paired_dual_lower_nm'],row['marginal_baseline_nm'])
                    safe_slacks.append(float(rhs_value-rat(row['paired_dual_lower_nm'])))
                    exact_bounds.append(max(float(marginal_lower),float(rhs_value)))
                    count += 1
                primal = replay_candidate(snapshots,case,specs,model,A,b)
            weakest = min(case['pairs'],key=lambda r:r['pair_lower_nm'])
            assert case['duals_replayed']==case['solver_optimal_count']==len(pairs)==21
            assert case['paired_seven_lower_nm']==weakest['pair_lower_nm'] and case['weakest_pair']==weakest['pair']
            lo,hi = prior['certified_p95_lower_nm'],prior['known_attainable_upper_nm']
            assert min(exact_bounds)<lo and case['certified_p95_lower_nm']==lo<0<hi and not case['strict_positive']
            assert case['known_attainable_upper_nm']==hi
            assert case['marginal_lower_nm']==prior['p95_seven_apertures_lower_nm']<case['paired_seven_lower_nm']
            out[layout][calibration] = {'checked_signed_duals':len(pairs),'solver_optimal_count':21,
                  'seven_aperture_gain_nm':case['paired_seven_lower_nm']-case['marginal_lower_nm'],
                  'seven_aperture_lower_nm':case['paired_seven_lower_nm'],'minimum_bracket_nm':[lo,hi],
                  'separation_from_prior_full_model_bound_nm':lo-case['paired_seven_lower_nm'],
                  'exact_replay_minus_archived_cert_range_nm':[min(safe_slacks),max(safe_slacks)],
                  'weakest_certificate_pair':case['weakest_pair'],'numerical_relaxed_candidate':primal,
                  'positive_solver_marginals_clipped':positive_marginals,'maximum_positive_solver_marginal':max_positive,
                  'solver_npz_sha256':case['npz_sha256']}
    assert count==84 and len(out)==2
    return {'results_sha256':RESULT_SHA,'verifier_sha256':digest(Path(__file__)),'program_sha256':d['program_sha256'],
            'source_archive_sha256':d['raw_data_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'protocol_sha256':d['protocol_sha256'],'theory_sha256':d['theory_sha256'],
            'parent_R76_verification_sha256':d['parent_verification_sha256'],'original_readouts':d['original_readouts'],
            **verify_acquisition_units(root),'exact_signed_duals_checked':count,'frozen_apertures':focus,
            'known_hull_support_check_max_error_nm':hull_error,'first_fold_outer_nm':d['first_fold_outer_nm'],
            'methods':out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    notes = verify(args.run,args.archive)
    atomic_json(args.output,notes)
    print(json.dumps({'checked':notes['exact_signed_duals_checked'],'methods':notes['methods']}))


if __name__=='__main__':
    main()
