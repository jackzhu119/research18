# AFM round 40

## Question

At the positions supported by the round 39 curvature test,
do the two earlier scans agree with each other more closely
than either agrees with the later 1 µm scan? This distinguishes
a common earlier reading with a later difference from a
baseline which already varies between the earlier views.

## Frozen input and comparisons

Verify round 39, the source ZIP, the four nested sets and the
15 previously defined different-center controls. Use the two
earlier 3 and 5 µm measurements, the later 1 µm measurement,
and both directions as technical readings. Keep each date
separate. Transfer both frozen round 39 curvature locations
and nominal coordinates to exactly its held-out folds.
All frozen folds are retained, with no new position fit.

Use the same 20 nm smoothing, 19.53 nm grid, valid centers
and 60 nm disk with 90–140 nm annulus. Decompose each
held-out depth into the projected component and the affine
part removed in round 36. Resolve the affine part into
the row intercept and the fast-axis slope contributions,
using that same fixed 43-point row fit. Verify that the maps
add pointwise. Quantiles are scored on each map separately.

## Physical endpoints

In each matched triplet compare the earlier 3 versus 5 µm
RMSE with the smaller of the two later-versus-earlier RMSEs.
Report their difference, the earlier agreement correlation,
and the later p95 minus the larger earlier p95. Use no
candidate selection by these outcomes. Record the values
separately for full, projected and affine depth, plus the
intercept and slope contributions. Summarize by site and date,
without counting pixels or directions as independent samples.

As real spatial controls, replace the matched 5 µm image in
the earlier comparison with each already-defined different-
center 5 µm field at its frozen location. Compare 3 versus
matched 5 against 3 versus those fields over the same support.
This tests whether early agreement reflects known nominal
position. Keep control fields distinct from the time contrast.

## Known cases and limits

Use a shared synthetic surface with a later row-intercept change,
a later row-slope change, and a change in only one earlier
record. Verify that the projected depth is invariant, the
first two cases identify their planted component, and the
last does not look like a later departure from both earlier
records. Record original acquisition times and export
leveling as context.

Agreement of the two earlier measurements and a larger later
difference would support a reproducible difference in the
recorded height. Scan size, time and some export settings
change together. A larger difference does not by itself
distinguish those instrumental conditions from a material
change or establish biological replication.
