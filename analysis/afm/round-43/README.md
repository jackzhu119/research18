# TGZ1 repeatability

Round 43 compares the interferometer profile with the synchronous probe
correction on 24 withheld traces from one instrument and one line on a TGZ1
grating. The first six traces set all plateau windows. The contact calibration
sweeps were already used in round 42. The archive includes the exact record
digests, 23 non-synchronous controls and the frozen protocol.

Use Python 3.12 and NumPy with the original 100_Zenodo.zip from the
[public repository](https://doi.org/10.5281/zenodo.7318734).
Create an empty output directory, then run:

```sh
OPENBLAS_NUM_THREADS=1 python tgz1_repeatability.py 100_Zenodo.zip r42_record_manifest.csv protocol.md out
```

The five result tables and results.json reproduce byte-for-byte.
