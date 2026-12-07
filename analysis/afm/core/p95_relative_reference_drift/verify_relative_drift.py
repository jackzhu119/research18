"""Replay R75 drift thresholds, two-dimensional rank minima, and original observations."""

import argparse
import csv
from fractions import Fraction
import json
from math import inf, nextafter
from pathlib import Path

import numpy as np

from archive_equivalence import checked_result, digest
from p95_exact_segment_repair import curve_envelopes
from p95_global_curvature import FixedReadings
from p95_support_cuts import atomic_json
from p95_surface_witness import N
from quadratic_references import EPS
from reference_angle import K, NORMAL, SCALE_NM
from reference_lines import R39_SOURCES_SHA, SOURCES, TOL, endpoints, p95
from verify_exact_segment import basis_at, check_curvature, decode, raster, rat, surface_coefficients
from verify_full_cross import (RESULT_SHA as R74_SHA, harmonic, interval_at, observe,
                               old_reference_geometry, projected_rows, replay_curve_sources, verify_rank)
from verify_witness import R39_SHA, R55_SHA, RESULT_SHA as R62_SHA


RESULT_SHA = '5ba5175d9ce465b98c018e68ff085d8f85a20dafcd7bbafcd2d0318acbde5b23'


def linear(w,xy,tau):
    return sum(a*b for a,b in zip(w,(*xy,tau),strict=True))


def drift(positions,refs,secants):
    lines={j:[(x,y) for x,y,i in positions if i==j] for j in range(5)}
    dy=lines[0][-1][1]-lines[0][0][1]
    assert [y for x,y in lines[0]]==[y for x,y in lines[2]]
    dx=[(lines[j][-1][0]-lines[j][0][0])/dy for j in (0,2)]
    assert dx[0]==dx[1]
    relative=[]
    mean=[]
    for a,b in [(v[1],v[5]) for v in refs]+[(-secants[0][1],-secants[2][1])]:
        relative.append(dy*(b-a))
        mean.append(dy*(a+b)/2)
    y_planes=[]
    for i,line in lines.items():
        t=[y if i<3 else x for x,y in line]
        y=[y for x,y in line]
        slope=(y[-1]-y[0])/(t[-1]-t[0])
        offset=y[-1]-slope*t[-1]
        assert all(offset+slope*x==z for x,z in zip(t,y,strict=True))
        y_planes.append((offset,slope))
    return dy,dx[0],relative,mean,y_planes


class Replay:
    def __init__(self, root):
        self.fixed=FixedReadings(checked_result(root/'round-62',R62_SHA))
        self.knots,self.anchors,self.hashes=replay_curve_sources(root,self.fixed)
        self.x=list(map(rat,NORMAL))
        self.bases=[basis_at(self.knots,float(t)) for t in self.x]
        self.harmonic=np.array([float(harmonic(x,y)) for y in self.x for x in self.x])
        self.coordinates,self.secants,self.gauge_errors=old_reference_geometry(self.fixed)
        self.span,self.slope,self.relative,self.mean,self.y_secants=drift(self.coordinates,[r for u,q,r in self.anchors],self.secants)
        self.native=[raster(u,self.bases) for u,q,r in self.anchors]
        self.reference=[[observe(self.knots,u,q,x,y)+r[2*j]+(y if j<3 else x)*r[2*j+1]
                         for x,y,j in self.coordinates] for u,q,r in self.anchors]
        self.curves=[[max(v) for v in curve_envelopes(self.knots)]]
        for u,q,r in self.anchors:
            check=check_curvature(self.knots,surface_coefficients(self.knots,u,q),self.fixed.caps)
            self.curves.append([rat(nextafter(v,inf)) for v in check])
        self.gauge_curvature=abs(2*rat(K)/(1+rat(K)**2)/rat(SCALE_NM)**2)
        self.errors=list(map(rat,self.fixed.error))

    def surface(self,xy,tau,sites,w,plane=Fraction(0)):
        a,b=xy
        raw=[a*x+b*y for x,y in zip(*self.native,strict=True)]
        raw_err=[abs(e-z) for e,z in zip(self.errors[:N*N],raw,strict=True)]
        assert max(raw_err)<=rat(EPS[0])
        ref_err=[]
        for e,x,y,g,(px,py,i) in zip(self.errors[N*N:],*self.reference,self.gauge_errors,self.coordinates,strict=True):
            along=py if i<3 else px
            h,k=self.y_secants[i]
            assert plane*(py-h-k*along)==0
            ref_err.append(abs(e-a*x-b*y-tau*g))
        maxima=[max(ref_err[:696]),max(ref_err[696:])]
        assert all(v<=rat(e) for v,e in zip(maxima,EPS[1:],strict=True))
        bounds=[(1-a-b)*c+a*x+b*y+abs(tau)*self.gauge_curvature for c,x,y in zip(*self.curves,strict=True)]
        assert all(v<=rat(m) for v,m in zip(bounds,self.fixed.caps,strict=True))
        loc=[]
        for row,col in sites:
            y,x=self.x[row],self.x[col]
            loc.append(sum(s*observe(self.knots,u,q,x,y) for s,(u,q,r) in zip(xy,self.anchors,strict=True))+
                       tau*harmonic(x,y)+plane*y)
        d=[(loc[1]+loc[2])/2-loc[0],(loc[3]+loc[4])/2-loc[0]]
        width=(max(0,*d)-min(0,*d))/2
        assert width<=w
        q=a*self.anchors[0][1]+b*self.anchors[1][1]
        rows=np.array([[float(sum(s*q[i,j] for i,s in pts)) for j in range(3)] for pts in self.bases])
        shape=self.fixed.base+np.asarray(raw,dtype=float)+(rows@np.polynomial.polynomial.polyvander(NORMAL,2).T).ravel()
        shape+=float(tau)*self.harmonic+float(plane)*np.repeat(NORMAL,N)
        deep=endpoints(shape.reshape(N,N))[0]
        return deep,{'native':float(max(raw_err)),'old_reference':list(map(float,maxima)),
                     'curvature':list(map(float,bounds)),'new_five':float(width),'cross':d}


def verify_case(read, old, data, prior, sites, forms, mode, parent_npz,new_npz):
    half=rat(EPS[1])*(1 if mode=='nominal' else 2)
    factor=1 if mode=='nominal' else 2
    assert float(half)==data['relative_allowed_difference_nm'] and factor==data['calibration_factor']
    assert prior['tie_vertices_at_minimum']==1 and data['old_optimum_point_unique']
    old_xy=tuple(map(decode,old['point_weights_H0_R67_R72'][1:]))
    old_tau=decode(old['harmonic_parameter_nm'])
    rows=[tuple(map(decode,r)) for r in old['full_3_variable_rows']]
    allowed=interval_at(old_xy,rows)
    assert list(allowed)==list(map(decode,old['harmonic_interval_nm'])) and allowed[0]<=old_tau<=allowed[1]
    lo,hi=sorted(linear(read.relative,old_xy,t) for t in allowed)
    critical=max(0,lo,-hi)/factor
    assert critical==decode(data['critical_scalar_halfwidth_exact_nm']) and float(critical)==data['critical_scalar_halfwidth_nm']
    assert data['old_optimum_relative_drift_interval_nm']==list(map(float,(lo,hi)))
    assert lo<=critical*factor<=hi or lo<=-critical*factor<=hi
    assert rat(EPS[1])<critical and data['critical_equality_compatible']

    baseline=data['mean_calibration']
    p=decode(baseline['plane_y_coefficient_nm'])
    assert linear(read.mean,old_xy,old_tau)-p*read.span==0
    d,qual=read.surface(old_xy,old_tau,sites,half,p)
    np.testing.assert_allclose(d,new_npz[0],atol=TOL,rtol=0)
    np.testing.assert_allclose(d,parent_npz,atol=TOL,rtol=0)
    np.testing.assert_allclose(p95(d),baseline['p95_nm'],atol=TOL,rtol=0)
    assert baseline['relative_drift_at_same_witness_nm']==float(linear(read.relative,old_xy,old_tau))

    expected=rows+[(*tuple(s*v for v in read.relative),half) for s in (-1,1)]
    result=data['relative_calibration']
    assert expected==[tuple(map(decode,v)) for v in result['full_3_variable_rows']]
    projected=projected_rows(expected)
    assert projected=={tuple(map(decode,v)) for v in result['projected_halfspaces']}
    xy,multiplicity,score=verify_rank(projected,forms,result)
    span=interval_at(xy,expected)
    assert list(span)==list(map(decode,result['harmonic_interval_nm']))
    tau=decode(result['harmonic_parameter_nm'])
    assert span[0]<=tau<=span[1]
    assert linear(read.relative,xy,tau)==decode(result['relative_drift_difference_exact_nm'])
    assert abs(linear(read.relative,xy,tau))<=half
    deep,quality=read.surface(xy,tau,sites,half)
    np.testing.assert_allclose(deep,new_npz[1],atol=TOL,rtol=0)
    np.testing.assert_allclose(p95(deep),result['p95_nm'],atol=TOL,rtol=0)
    np.testing.assert_allclose(score,p95(deep)[1],atol=TOL,rtol=0)
    assert quality['native']==result['maximum_native_error_nm']
    assert quality['old_reference']==result['maximum_original_reference_error_nm']
    assert quality['curvature']==result['whole_field_curvature_upper_nm_inverse']
    assert quality['new_five']==result['whole_five_linf_discrepancy_nm']
    assert quality['cross']==list(map(decode,result['exact_five_point_contrasts_nm']))
    expected_gain=decode(result['rank_minimum_exact_from_binary_scores'])-decode(old['rank_minimum_exact_from_binary_scores'])
    assert float(expected_gain)==data['relative_minus_mean_family_minimum_nm'] and expected_gain>0
    return {'critical_per_scalar_nm':float(critical),'verified_minimum_change_nm':float(expected_gain),
            'mean_calibrated_p95_nm':p95(d).tolist(),'relative_calibrated_p95_nm':p95(deep).tolist(),
            'relative_rank_minimum_count':multiplicity,'original_max_raw_error_nm':quality['native'],
            'original_max_reference_errors_nm':quality['old_reference'],'directional_curvature_upper_nm_inverse':quality['curvature']}


def verify(run, archive):
    d=checked_result(run,RESULT_SHA)
    core=Path(__file__).with_name('p95_relative_reference_drift.py')
    assert digest(core)==d['program_sha256']
    assert digest(core.with_name('protocol.md'))==digest(run/'protocol.md')==d['protocol_sha256']
    assert digest(core.with_name('theory.md'))==d['theory_sha256']
    assert digest(archive)==d['source_archive_sha256']
    ck=run/'checkpoint.json'
    assert digest(ck)==d['checkpoint_sha256'] and json.loads(ck.read_text())['methods']==d['methods']
    raw=run/d['postrepair_witness_file']
    assert digest(raw)==d['postrepair_witness_sha256']
    root=run.parent
    r74=checked_result(root/'round-74',R74_SHA)
    assert r74['original_readouts']==d['original_readouts']=={'native':65536,'reference':702,'fixed_apertures':216,'new_real_measurements':0}
    assert d['new_real_measurements']==0 and d['number_of_new_simulated_drift_scalars_per_method']==1
    rv=root/'round-74'/'verification.json'
    receipt=json.loads((root/'round-74'/'archive_receipt.json').read_text())
    assert receipt['results_sha256']==d['parent_result_sha256']==R74_SHA
    assert digest(rv)==receipt['verification_sha256']==d['parent_verification_sha256']
    verdict=json.loads(rv.read_text())['verified_methods']
    older=root/'round-74'/r74['endpoint_archive']
    assert digest(older)==r74['endpoint_archive_sha256']
    checked_result(root/'round-39',R39_SHA)
    checked_result(root/'round-55',R55_SHA)
    table=root/'round-39'/'nested_curvature_sources.csv'
    assert digest(table)==R39_SOURCES_SHA
    with table.open(newline='') as f:
        acquired=list(csv.DictReader(f))
    with (root/'round-55'/'archive_replay.csv').open(newline='') as f:
        exposed=list(csv.DictReader(f))
    assert len({r['scan'] for r in acquired})==len(acquired)==18 and len(exposed)==4
    assert {r['scan']:r['sensor_forward_id'] for r in acquired if float(r['size_um'])==1}==SOURCES
    assert {r['original_acquisition']:r['sensor_forward'] for r in exposed}==SOURCES
    read=Replay(root)
    assert read.hashes==d['source_witnesses_R67_R69_R72_sha256']
    assert float(read.span)==d['common_calibration_span_normalized']
    assert read.slope==decode(d['outer_lines_exact_common_x_secant_slope'])
    for k,func in [('relative',read.relative),('mean',read.mean)]:
        assert func==list(map(decode,d['exact_drift_functionals_R67_R72_harmonic_nm'][k]))
    assert read.y_secants==[tuple(map(decode,v)) for v in d['common_plane_old_reference_secants']]
    control=d['controls']
    assert control['relative_before_after_plane_nm']==[4.,4.] and control['mean_after_plane_nm']==0.
    assert control['synthetic_critical_per_calibration_nm']==2. and control['inclusive_boundary_test_passed']
    replayed={}
    with np.load(older,allow_pickle=False) as previous,np.load(raw,allow_pickle=False) as current:
        original=previous['anchor_depths_nm']
        np.testing.assert_array_equal(current['anchor_depths_nm'],original)
        columns=[list(map(rat,z[108:])) for z in original]
        forms=[(a,b-a,c-a) for a,b,c in zip(*columns,strict=True)]
        for name,layout in d['methods'].items():
            prior=r74['methods'][name]
            sites=layout['native_sites_yx']
            assert sites==prior['native_sites_yx']
            out={}
            for mode in ('nominal','any_allowed_new_error'):
                key=f'{name}_{mode}'
                out[mode]=verify_case(read,prior[mode]['compared_methods']['all_five'],layout[mode],verdict[name][mode]['all_five'],
                                      sites,forms,mode,previous[key+'_all_five_depth_nm'],
                                      (current[key+'_mean_depths_nm'],current[key+'_relative_depths_nm']))
            replayed[name]=out
    return {'results_sha256':RESULT_SHA,'program_sha256':digest(core),'verifier_sha256':digest(Path(__file__)),
            'source_archive_sha256':d['source_archive_sha256'],'protocol_sha256':d['protocol_sha256'],
            'theory_sha256':d['theory_sha256'],'checkpoint_sha256':d['checkpoint_sha256'],
            'witness_npz_sha256':d['postrepair_witness_sha256'],'old_verification_sha256':digest(rv),
            'independently_replayed_native_count_per_witness':65536,'original_reference_count_per_witness':702,
            'acquisitions_registered':len(acquired),'prior_exposed_replays':len(exposed),'new_real_acquisitions':0,
            'layout_replays':replayed}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('run','archive','output'):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    atomic_json(args.output,verify(args.run,args.archive))
