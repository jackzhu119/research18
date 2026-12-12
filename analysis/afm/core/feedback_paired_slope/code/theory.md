# Paired line contrasts and what they cannot identify

For sampled coordinate i from 0 to n−1, let J denote the cumulative trapezoidal sum, Q remove a row mean, and X=i−(n−1)/2. Let L(v)=(n−1) Xᵀv/‖X‖². L returns the fitted end difference. For direction s in {+1,−1}, write an ideal controller output as

Q h_s = p Q e_s + s b Q J e_s − s b q_s X + Q r_s.

Here b includes dwell. Both traces are recorded along the same spatial index. Each row may have its own initial state and q. The paired prediction without offset calibration is

m = p Q(e_+ + e_−)/2 + b Q J(e_+ − e_−)/2.

With equal q in a row, Q(h_+ + h_−)/2 − m = Q(r_+ + r_−)/2. The error in end difference when q differs is exactly −(n−1)b(q_+ − q_−)/2 + L((r_+ + r_−)/2). A constant mismatch is estimable using the opposite slow-axis half if the mean residual also transfers. For an arbitrary desired added row slope d, take q'_+=q_+−d/b and q'_−=q_−+d/b. Both heights increase by dX while the error maps are identical. Therefore even all the paired feedback cannot identify that mode without a shared setpoint or other information. Adding an arbitrary row constant to both heights also changes no prediction. The bound |L(r)|≤(n−1)‖Qr‖/‖X‖ follows by Cauchy–Schwarz and is sharp. There is no absolute topography claim.

Independent check by sum reversal. For a cumulative sum z_i=Σ_{j=1..i} d_j, Xᵀz=Σ_{j=1..n−1} j(n−j)d_j/2. This directly checks signs and endpoints without a raster integration fit.
