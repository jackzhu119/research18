# AFM round 38

## Question

Does the row-affine annular component recur in separately sampled
fields when they are aligned using horizontal curvature alone?
Round 37 found this component in both co-acquired height channels.
Separate visits provide a stronger test of whether it follows the
recorded lateral position or the export's row coordinates.

## Fixed acquisitions

Verify the archive, round 37 and the previously validated contact
pairings. Use `map_0051` and `map_0057` as the same-header-geometry
revisit, 10 µm square and 6 µm/s, recorded about 16 minutes apart.
Use the same-day `map_0063` as a separate shifted candidate.
Its nominal slow-axis center differs by 3 µm and its export leveling
and directory differ. It is a test of coordinate correspondence,
with shared sample identity unverified. Keep both scan directions
as technical measurements of each acquisition.

## Held-out alignment and depth

Use the Height channel only to fit integer translations. Smooth
one native pixel, then take the second fast-axis difference. It
rejects row-specific constant and linear terms. Fit on one guarded
slow-axis band and evaluate on the other, then swap. For the same
center use the previously fixed ±12-native-pixel search. For the
shifted candidate search around the two possible array signs of the
rounded header displacement. Select its sign using training curvature
only. Retain the best correlation, chosen offset and boundary status.

In the Height Sensor channel keep round 36 depth support, smoothing
and 19.53 nm grid. Use fixed 1 µm windows centered at native columns
40, 80, 120, 160 and 200, and at native rows 104 and 152.
Those are sampled at 39.06 nm in the original data. Interpolation
provides no new independent measurements. Compare file coordinates,
training-fit fast-axis correction with file row unchanged, full
curvature-based translation, and a 16-native-row displacement toward
the center as a spatial control. Score full, row-affine and projected
depths in nm. Evaluate paired pointwise RMSE and p95 error on the
fixed windows. Compare held-out projected depth correlation to
evaluate correspondence independently of the row-affine reading.

## Controls and interpretation

Use known digitally shifted terrain and two cases for a row-affine
component. In the first it shifts with the terrain. In the second it
is fixed to file rows. Recover the planted translation from curvature
and verify that the two cases favor their corresponding placement
of the row-affine component. Retain all real windows, even if the
held-out correspondence is poor.

If the geometry-trained alignment transfers and lowers the omitted
depth error, the component recurs with measured lateral position.
If only the file rows predict the component, that supports a line
reference explanation for that case. Weak held-out correspondence
or negligible shifts leave the two explanations unresolved. These
are a single date's instrument-level revisits. They provide neither
a calibrated slow-axis depth truth nor biological replication.
