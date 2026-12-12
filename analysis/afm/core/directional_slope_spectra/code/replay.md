# Data and verification

Retrieve or verify the cited public data with python fetch_public.py MIRROR. Run python directional_slope_spectra.py MIRROR OUTPUT with NumPy, SciPy and tifffile. The frozen index gives the full member SHA-256, specimen and recording labels. The JPK encoder slot and row reflection follow Gwyddion's source reader. The internal execution wrapper supplies OUTPUT at launch. CSV outputs retain every scored half, frequency and recorded file.

[JPK reader implementation](https://raw.githubusercontent.com/cbuehler/gwyddion/master/modules/file/jpkscan.c)

Independently replay the archived outputs with python verify_r138.py RUN_DIR MIRROR. The verifier reads TIFF strip bytes and NID integers directly, uses a full complex FFT and solves the weighted trend from centered moments. It records nonterminal CurLine values separately from the verified stored dimensions.
