# Fixed-point AFM stability

Three separate 90-second records from one NMM-1 session were scored at
750 samples per window. The only probe response used was the one
frozen in Round 43. Two result tables are individually gzip-compressed
here. Their SHA-256 values in results.json refer to the uncompressed
CSV bytes. SHA256SUMS refers to the files as they are packaged.

Use Python 3.12 and NumPy with the original 100_Zenodo.zip from the
[public repository](https://doi.org/10.5281/zenodo.7318734).
Create an empty output directory, then run:

```sh
OPENBLAS_NUM_THREADS=1 python standstill_stability.py 100_Zenodo.zip r43_results.json protocol.md out
```

The five result tables and results.json reproduce byte-for-byte.
