# AFM round 39

## Question

Can fast-axis curvature register the archived nested 1, 3
and 5 µm views despite uncertain row baselines? Round 38
showed that curvature transfers in one separately acquired
repeat. Round 23 used height directly and did not validate
nested point correspondence. Successful cross-scale location
transfer is a prerequisite for a location-specific depth claim.

## Frozen cohort and geometry

Verify the raw archive, the round 38 receipt and the round 24
source and comparison tables. Use all four 1 µm sites,
all eight same-center targets and all 15 different-center
5 µm controls. Use both acquisition directions as technical
readings. Use the two verified 10 µm repeat acquisitions from
round 38 as a measured comparison of the same native sampling,
with their central 1 µm crop compared to the second full field.

Use the original 20 nm smoothing and 19.53 nm common grid, then
use 40 nm Gaussian smoothing for registration in Height. Fit
integer translation with the original round 23 search radius.
Compare the nominal position, registration by height and
registration by the second fast-axis difference. The curvature
eliminates additive terms that are affine along each row.
Fit in one slow-axis strip of the 51-pixel field and test on
the opposite side, then swap. Fix training rows to 8–13 and
37–42, and test depth centers to 12–15 and 35–38 in zero-based
indices. Keep training columns 12–38, sufficient margins
for filtering and no additional position choices.

## Endpoints and controls

Read Height Sensor outcomes from the two held-out patches at
identical comparison support. Use the same annulus, guarded
centers and row-affine projection as round 36. Compare
correlation of projected depth, pointwise RMSE and later-minus-
earlier p95 in nm. Measure full and omitted depth on the same
test supports. Compare nominal, Height and curvature alignment,
keeping matched targets and different-center controls distinct
and preserving errors for all sites and both scan directions.
The result at one fitted window does not replace round 24's
comparison with the whole earlier field.

Simulate a known shifted shared terrain, with and without
additive row-affine contamination, and a spatially unrelated
target. In the positive digital controls, require translation
recovery within three common-grid pixels and projected-depth
correlation of at least 0.75 on each held-out fold.
The separately measured 10 µm repeat tests transfer when the
different native sampling of nested fields is absent.

If curvature can validate location and depth in the repeat and
simulated controls but gives no useful held-out advantage over
the different-center controls in the nested data, the archived
scans cannot corroborate location-specific depth changes.
An independently calibrated slow-axis measurement, fiducials
or new verified revisits would be needed to make that claim.
