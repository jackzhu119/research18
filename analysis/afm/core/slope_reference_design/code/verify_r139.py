"""Replay every R139 interval with a direct Fourier matrix and radial inequalities."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import max_len_seq

HERE = Path(__file__).resolve().parent
PIN = "36cbca2b08189529f92caa3420db9680919acea7a9178812387093e09835d9d4"
TOL = 1e-12
METHODS = ("repeat", "rectangle", "balanced_rectangle", "broadband")
CONDITIONS = ("shared", "mismatched")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(value, expected, key):
    if isinstance(expected, (bool, np.bool_)):
        assert str(value) == str(expected), key
    elif expected is None:
        assert value is None or value == "", key
    else:
        np.testing.assert_allclose(float(value), expected, rtol=2e-10, atol=2e-12, err_msg=str(key))


def indexed(path, columns):
    with path.open() as stream:
        lines = list(csv.DictReader(stream))
    out = {tuple(line[label] for label in columns): line for line in lines}
    assert len(out) == len(lines)
    return out


def shape(family, n, rep, amplitude, rng):
    # Generate the frozen input using alternative spatial formulas.
    k = np.arange(1, n//2+1)
    phase = rng.uniform(0, 2*np.pi, size=len(k))
    x = np.arange(n)
    if family == "ripple":
        z = np.zeros(n)
        for j in (1, 3, 5):
            z += np.cos(2*np.pi*x*j/n + phase[j-1])/j
    elif family == "trench":
        z = .2 * np.cos(4*np.pi*x/n + phase[1])
        for t in range(-1-rep, 2+rep):
            z[(n//4 + 3*rep + t)%n] -= 2
    elif family == "grain":
        unfiltered = rng.standard_normal(n)
        omega = np.fft.fftfreq(n)
        z = np.fft.ifft(np.fft.fft(unfiltered) * np.exp(-18*omega**2)).real
    elif family == "corrugation":
        z = np.cos(2*np.pi*np.outer(x/n, k[-5:]) + phase[-5:]).sum(axis=1)
    else:
        raise RuntimeError(family)
    return (z - z.mean()) * amplitude / z.std()


def error(rng, dims, radius):
    u = rng.random(dims)
    v = rng.random(dims)
    return radius * np.sqrt(u) * (np.cos(2*np.pi*v) + 1j*np.sin(2*np.pi*v))


def radial_bounds(traces, eps):
    # Derive the product-amplitude interval by intersecting individual disks' radial projections.
    lower, upper = [], []
    for observed, response in traces:
        size = np.absolute(response)
        magnitude = np.absolute(observed)
        lower.append(np.maximum(0, (magnitude-eps)/size))
        upper.append((magnitude+eps)/size)
    return np.vstack(lower).max(axis=0), np.vstack(upper).min(axis=0)


def replay(directory):
    result = read(directory/"results.json")
    assert sha(directory/"results.json") == PIN
    if (directory/"status.json").exists():
        assert read(directory/"status.json")["result_sha256"] == PIN
    assert result["program_sha256"] == sha(HERE/"slope_reference_design.py")
    for file, digest in result["proof_files_sha256"].items():
        assert sha(directory/file) == digest
    for file in ("protocol.md", "design.json"):
        assert sha(HERE/file) == sha(directory/file)
    design = read(HERE/"design.json")
    metrics = indexed(directory/"slope_intervals.csv", ("case", "condition", "method"))
    by_bin = indexed(directory/"frequency_bounds.csv", ("case", "condition", "method", "harmonic"))
    summaries = defaultdict(list)
    paired_width_gains = defaultdict(list)
    cases = records = point_rows = 0
    e = design["coefficient_noise_nm"]
    delta = design["certified_coefficient_error_nm"]
    seed = design["rng_seed"]
    contrast = design["reference_half_contrast_nm"]
    pitch = design["pitch_nm"]

    for bits, expected in zip(design["register_bits"], result["references"], strict=True):
        n = 2**bits-1
        harmonic = np.arange(1, n//2+1)
        w = 2*np.pi*harmonic/n
        F = np.exp(-1j*np.outer(w, np.arange(n)))/n
        def spectrum(surface):
            return F.dot(surface)
        def score(amplitude):
            return float(np.sqrt(np.sum(2 * (np.abs(amplitude) * abs(np.exp(1j*w)-1) / pitch)**2)))
        binary = max_len_seq(bits)[0].astype(int)*2-1
        mls = spectrum(contrast*binary)
        for offset in range(n):
            assert sum(int(binary[i])*int(binary[(i+offset)%n]) for i in range(n)) == (n if offset==0 else -1)
        duties = range(1, n//2+1)
        coefficients = {a: spectrum(np.where(np.arange(n)<a, contrast, -contrast)) for a in duties}
        strongest = max(duties, key=lambda a: abs(coefficients[a]).min())
        references = dict(rectangle=coefficients[strongest], balanced_rectangle=coefficients[n//2], broadband=mls)
        stats = dict(period=n, rectangle_duty=strongest, rectangle_duties_evaluated=len(duties),
                     rectangle_minimum_amplitude_nm=min(abs(references["rectangle"])),
                     broadband_minimum_amplitude_nm=min(abs(mls)), binary_minimax_bound_nm=contrast*np.sqrt(n+1)/n)
        for key, a in stats.items():
            compare(expected[key], a, key)

        min_gain = np.exp(-np.square(design["blur_prior_max_pixels"]*w)/2)
        for family_id, family in enumerate(design["families"]):
            for rep, rms in enumerate(design["truth_rms_nm_by_replicate"]):
                surface = shape(family, n, rep, rms, np.random.default_rng([seed,bits,family_id,rep]))
                truth = spectrum(surface)
                physical = np.linalg.norm((np.roll(surface,1)-surface)/pitch)/np.sqrt(n)
                compare(score(truth), physical, "Parseval")
                for j, scanner in enumerate(design["scanner_configs"]):
                    cases += 1
                    rng = np.random.default_rng([seed,bits,family_id,rep,j,99])
                    perturbations = [error(rng,(2,len(w)),e) for _ in range(2)]
                    uncertainty = error(rng, (len(w),), delta)
                    blur = np.exp(-np.square(scanner["blur_pixels"]*w)/2)
                    responses = []
                    for speed in design["normalized_speeds"]:
                        a = np.exp(-1/(scanner["temporal_samples"]*speed))
                        responses.append((1-a)/(1-a*np.exp(-1j*np.outer([1,-1],w))))
                    true_product = blur*truth
                    low_world = true_product
                    high_world = true_product/min_gain
                    primary = []
                    for transfer, noise in zip(responses,perturbations,strict=True):
                        y = transfer*true_product + noise
                        np.testing.assert_allclose(y, transfer*low_world+noise, atol=2e-12)
                        np.testing.assert_allclose(y, transfer*min_gain*high_world+noise, atol=2e-12)
                        primary.append((y, transfer))
                    first = radial_bounds(primary[:1], e)
                    repeat = radial_bounds(primary, e)
                    exact_repeat_span = score(high_world)-score(low_world)
                    shared_widths = {}
                    for condition in CONDITIONS:
                        other_sigma = scanner["blur_pixels"] if condition=="shared" else design["shifted_reference_blur_pixels"]
                        cal_blur = np.exp(-np.square(other_sigma*w)/2)
                        for method in METHODS:
                            if method == "repeat":
                                target_lo, target_hi = repeat
                                gain_lo, gain_hi = min_gain,np.ones(len(w))
                            else:
                                ref = references[method]
                                zr = responses[0]*cal_blur*(ref+uncertainty) + perturbations[1]
                                a,b = radial_bounds([(zr,responses[0])], e)
                                denom = abs(ref)-delta
                                gain_lo = np.maximum(min_gain, a/(abs(ref)+delta))
                                gain_hi = np.minimum(1,np.divide(b,denom,out=np.ones_like(b),where=denom>0))
                                target_lo,target_hi = first
                            key = (str(cases),condition,method)
                            row = metrics.pop(key)
                            bad = int(np.count_nonzero((target_lo>target_hi+TOL)|(gain_lo>gain_hi+TOL)|(gain_hi<=0)))
                            lo = None if bad else score(target_lo/gain_hi)
                            hi = None if bad else max(lo,score(target_hi/gain_lo))
                            cover = lo is not None and lo-TOL <= physical <= hi+TOL
                            width = None if bad else hi-lo
                            if condition == "shared":
                                shared_widths[method] = width
                            summary = dict(
                                length=n, replicate=rep, scanner=j, ground_truth=physical, lo=lo, hi=hi,
                                width=width, covers=cover, inconsistent_bins=bad,
                                repeat_world_low=score(low_world), repeat_world_high=score(high_world),
                                repeat_lower_width=exact_repeat_span,
                            )
                            assert row["family"] == family
                            for key_name, num in summary.items():
                                compare(row[key_name],num,(key,key_name))
                            data = zip(target_lo,target_hi,gain_lo,gain_hi,abs(truth),blur,strict=True)
                            for k, values in zip(harmonic,data,strict=True):
                                freq = by_bin.pop((*key,str(k)))
                                for label, num in zip(("target_lo","target_hi","gain_lo","gain_hi","true_amplitude","physical_gain"),values,strict=True):
                                    compare(freq[label],num,(key,k,label))
                                point_rows += 1
                            summaries[condition,family,method].append(summary)
                            records += 1
                    if all(shared_widths[k] is not None for k in METHODS):
                        broadband = shared_widths["broadband"]
                        paired_width_gains[family].append((min(shared_widths["rectangle"],shared_widths["balanced_rectangle"])-broadband,
                                                          exact_repeat_span-broadband))
    assert not metrics and not by_bin
    assert cases==result["cases"]==144 and records==result["rows"]==1152 and point_rows==result["band_bounds"]==41856
    assert read(directory/"checkpoint.json") == dict(cases=cases,scored_rows=records)
    assert all(result["controls"].values())
    assert set(summaries) == {(a["condition"],a["family"],a["method"]) for a in result["groups"]}
    for out in result["groups"]:
        rows = summaries[out["condition"],out["family"],out["method"]]
        widths = [a["width"] for a in rows if a["width"] is not None]
        scores = dict(cases=len(rows),valid_cases=len(widths),cover=sum(a["covers"] for a in rows),
                      inconsistent=sum(a["inconsistent_bins"]>0 for a in rows),
                      width_median=np.median(widths) if widths else None,median_repeat_lower=np.median([a["repeat_lower_width"] for a in rows]))
        for k,v in scores.items():
            compare(out[k],v,k)
    criterion = True
    for key, values in paired_width_gains.items():
        left,right = np.asarray(values).T
        evidence = dict(cases=len(values),median_narrower_than_rectangle=np.median(left),
                        median_narrower_than_repeat_lower_bound=np.median(right),narrower_than_both=np.count_nonzero((left>TOL)&(right>TOL)))
        for k,v in evidence.items():
            compare(result["families"][key][k],v,(key,k))
        criterion = criterion and len(values)==36 and np.median(left)>TOL and np.median(right)>TOL
    assert result["width_prediction_met"] == criterion
    assert result["lawful_constraints_check"] == all(a["covers"] for (c,_,_),rows in summaries.items() if c=="shared" for a in rows)
    failures = sum(not a["covers"] for (c,_,m),rows in summaries.items() if c=="mismatched" and m!="repeat" for a in rows)
    assert failures == result["mismatch_detected_or_missed_truth"]
    out = dict(verification_status="completed",result_sha256=PIN, verifier_sha256=sha(Path(__file__)),
               proof_files_sha256=result["proof_files_sha256"], cases=cases, band_bounds=point_rows, intervals=records,
               independent_mathematical_replay="explicit DFT, direct slope norm, disk radial bounds, two indistinguishable worlds",
               shared_coverage=result["lawful_constraints_check"], width_prediction_met=bool(criterion), mismatched_misses=failures,
               synthetic_only=True)
    tmp = directory/"verification.tmp"
    tmp.write_text(json.dumps(out,indent=2)+"\n")
    tmp.replace(directory/"verification.json")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    replay(parser.parse_args().run)
