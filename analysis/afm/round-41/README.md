# AFM round 41

This is the reviewed, fixed-aperture morphology experiment. The Chinese
review links the proof, exposure register, source identifiers and results.
The original archive remains in research18. Its SHA-256 is recorded in
results.json together with the exact inputs and table digests.

Run `python verify_identification.py` from this bundle to verify the completion
digest and reconstruct the reported common-field radii and p95 ranges.
Python 3.10 or newer is sufficient. Table digests refer to the uncompressed
CSV bytes. The full analysis script uses the existing AFM workspace modules,
the pinned source archive, the frozen computations from rounds 24, 30, and
36–40, and the two public NIST staircase reference fields recorded in
results.json. The scripts and outcome tables are provided here for audit.

The reference radius is a technical same-setting comparison. The conditional
ranges do not have a calibrated coverage probability for the nested archive.

The exposure ledger is available as data_exposure.csv.gz. The original
record identifiers can be joined across the named analysis groups.
