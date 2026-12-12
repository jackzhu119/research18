# Replay

Use python slope_reference_design.py OUTPUT with NumPy and SciPy. The executable accepts the output directory supplied by the run controller. The fixed design records the receiver parameters and random seed. Full spectrum amplitude bounds allow independent verification of every interval. The literature DOI table supplies the scientific context. This experiment simulates real-valued reference and specimen profiles and acquires no physical reference data.

Audit the recorded result with python verify_r139.py RUN_DIR. This compares the original point and group summaries with a direct Fourier matrix and independent radial interval calculations.
