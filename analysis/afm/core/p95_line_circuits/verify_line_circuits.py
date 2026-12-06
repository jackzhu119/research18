"""Reconstruct R64's archived inequalities and replay its control surface."""

import argparse
import json
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_global_curvature import DualReplay, FixedReadings, SplineDesign
from p95_line_circuits import CircuitSystem, checked_surface, integer_weights
from p95_support_cuts import atomic_json
from reference_lines import TOL
from verify_global import RESULT_SHA as R63_SHA, verify as verify_r63
from verify_witness import RESULT_SHA as R62_SHA


RESULT_SHA = 'f7210eb783746bf32ab51145c3b98ac5d50b43c9c5978e4dea7e1b039723161e'


def verify(run, archive):
    report = checked_result(run, RESULT_SHA)
    module = Path(__file__).with_name('p95_line_circuits.py')
    assert digest(module) == report['program_sha256']
    assert digest(run/'protocol.md') == digest(module.with_name('protocol.md')) == report['protocol_sha256']
    assert digest(module.with_name('theory.md')) == report['theory_sha256']
    prior_run = run.parent/'round-63'
    prior = checked_result(prior_run, R63_SHA)
    prior_archive = json.loads((prior_run/'archive_receipt.json').read_text())
    assert report['parent_result_sha256'] == prior_archive['results_sha256'] == R63_SHA
    lineage = verify_r63(prior_run, archive)
    assert report['inherited_source_archive_sha256'] == lineage['original_archive_sha256']
    assert report['fixed_groups'] == prior['inner']['fixed_groups']
    assert report['baseline_R63_inner_solver_status'] == prior['inner']['solver_status']
    assert report['baseline_R63_inner_shape'] == prior['inner']['lp_shape']
    assert report['outer_cover_inherited_nm'] == lineage['inherited_covers_nm']
    assert report['new_real_measurements'] == 0
    checkpoint = run/'checkpoint.json'
    assert json.loads(checkpoint.read_text()) == {key:report[key] for key in
                                               ('iterations','stop','circuits','best_fixed_group_lower')}
    assert report['stop'] == 'master_unresolved'
    assert [row['master_status'] for row in report['iterations']] == [0,1]
    assert 120. <= report['total_exchange_seconds'] < 121.

    upstream = checked_result(run.parent/'round-62', R62_SHA)
    fixed = FixedReadings(upstream)
    spline = SplineDesign(fixed)
    system = CircuitSystem(fixed, spline, [np.asarray(g) for g in report['fixed_groups']])
    circuit_file = run/report['circuits']['file']
    assert digest(circuit_file) == report['circuits']['sha256']
    with np.load(circuit_file, allow_pickle=False) as data:
        lines, indices = data['line_id'], data['local_indices']
    assert len(lines) == len(indices) == report['circuits']['count'] == 520
    recorded = []
    count_by_points = {3:0,4:0}
    max_columns_change_nm = 0.
    for row_id, local in zip(lines,indices,strict=True):
        line = system.lines[row_id]
        group = local[local>=0]
        assert np.all(np.diff(group)>0) and len(group) == line.degree+2
        points = line.pixels[group]
        numerator = integer_weights(points)
        assert all(sum(int(weight)*int(point)**power for point,weight in zip(points,numerator,strict=True))==0
                   for power in range(line.degree+1))
        x = points.astype(float)
        delta = x[:,None]-x[None,:]
        np.fill_diagonal(delta,1.)
        independent = 1./delta.prod(axis=1)
        independent /= np.abs(independent).sum()
        w = line.weights(group)
        np.testing.assert_allclose(w, np.sign(w[0]*independent[0])*independent, atol=TOL, rtol=0)
        max_columns_change_nm = max(max_columns_change_nm, float(np.max(abs(w@line.V[group]))))
        count_by_points[len(group)] += 1
        recorded.append((int(row_id), *map(int,group)))
    assert len(set(recorded)) == len(recorded)
    assert recorded[:len(system.cut_list)] == system.cut_list
    initial_size = len(system.cut_list)

    proof = report['best_fixed_group_lower']
    proof_file = run/proof['file']
    assert digest(proof_file) == proof['sha256']
    with np.load(proof_file, allow_pickle=False) as data:
        cutoff = int(data['used_circuits'])
        support, multipliers = data['inequalities'], data['multipliers']
    assert initial_size == cutoff == proof['circuit_count']
    A,b = system.master()
    assert list(A.shape) == report['iterations'][0]['master_shape']
    assert len(set(support))==len(support) and np.all(multipliers<0.)
    dual = np.zeros(A.shape[0])
    dual[support] = multipliers
    value,diagnostics = DualReplay(A,b,system.caps).lower(system.objective,dual)
    np.testing.assert_allclose(value, proof['fixed_group_lower_nm'], atol=TOL, rtol=0)
    for key, actual in diagnostics.items():
        np.testing.assert_allclose(actual, proof[key], atol=TOL, rtol=0)
    for line_id,*group in recorded[initial_size:]:
        assert system.add(line_id,tuple(group))
    assert list(system.master()[0].shape) == report['iterations'][1]['master_shape']
    assert len(recorded)-initial_size == report['iterations'][0]['added_circuits']

    candidate = report['candidate']
    surface = run/candidate['file']
    assert digest(surface) == candidate['sha256']
    with np.load(surface, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['knots_nm'],spline.knots)
        coeff = data['coefficients_nm']
        baseline = np.r_[data['raster_baseline'], data['reference_baseline']]
        saved_target = data['p95_nm']
    assert not np.any(coeff) and not np.any(baseline) and candidate['analytic_fallback']
    error = fixed.error - system.samples@coeff
    raw = checked_surface(system,coeff,baseline,error)
    for key,actual in raw.items():
        np.testing.assert_allclose(actual,candidate[key],atol=TOL,rtol=0)
    np.testing.assert_allclose(saved_target,raw['p95_nm'],atol=TOL,rtol=0)
    assert report['decision']=='unresolved_global_sign'
    return {'result_sha256':RESULT_SHA,'program_sha256':digest(module),
            'verifier_sha256':digest(Path(__file__)),'checkpoint_sha256':digest(checkpoint),
            'protocol_sha256':report['protocol_sha256'],'theory_sha256':report['theory_sha256'],
            'original_archive_sha256':lineage['original_archive_sha256'],'parent_result_sha256':R63_SHA,
            'original_acquisitions_previously_registered':lineage['original_acquisitions_previously_registered'],
            'original_acquisitions_previously_replayed_R55':lineage['original_acquisitions_previously_replayed_R55'],
            'new_real_measurements':0,'new_independent_calibrations':0,'circuits_sha256':digest(circuit_file),
            'exact_integer_moment_groups':len(recorded),'groups_by_points':count_by_points,
            'reference_or_raster_columns_max_residual':max_columns_change_nm,
            'replayed_fixed_group_lower_nm':value,'dual_nnz':len(support),'dual_sha256':digest(proof_file),
            'inner_primal_fallback_sha256':digest(surface),'replayed_original_readout_and_curvature':raw,
            'outer_cover_inherited_nm':report['outer_cover_inherited_nm']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','archive','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
