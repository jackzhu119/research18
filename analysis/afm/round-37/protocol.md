# AFM round 37

## Question

Do the annular depth differences that require the row-affine
component appear in both archived height channels? A component
unique to Height Sensor would suggest a channel-specific issue.
A component reproduced by Height would narrow the explanation
to surface variation or a shared acquisition or processing effect.

## Frozen measurements and calibration

Verify the archive, round 36 receipt, raw paired Height and
Height Sensor groups, and the round 18 gain method. Use all 12
original nested acquisitions, both directions and the same
physical grid, smoothing, window and guards as round 36.
Fit one Height-to-Sensor gain with the round 18 method on
complete contact acquisitions outside both test dates. Use its
native eight-pixel averaging, plane-corrected strips and equal
date weights. No coefficient is estimated from the test scenes
or the row-affine component. Retain each original channel's
unit conversion before applying the frozen relative gain.

## Comparisons

At every eligible center calculate full annular depth, the
wide-aperture identifiable depth, and their pointwise difference.
The last is the component attributed to the affine row baseline
on the window support. Use the same horizontal coordinates for
both co-acquired channels. Estimate this component in Height
Sensor from scaled Height. Compare co-located RMSE and signed
bias with a zero prediction and with the scaled Height image
reflected in the slow axis. Reflection tests local correspondence.
Its whole-field depth distribution is invariant under reflection
and is not counted as a separate envelope test.

Repeat the original matched 1, 3 and 5 µm contrasts for both
channels and each component separately. Compare the lower
direction's later p95 and maximum to the corresponding earlier
full-field upper bound. Report any case where Height and Height
Sensor disagree about the sign or size of the gap. The component
maps add pointwise. Their p95 or maximum values are not additive.
Weight results at the acquisition level. Keep the two test dates
and both directions visible.

## Controls and limits

Use an elongated known depression and a row-affine signal.
Simulate one case with the row-affine signal shared by the
channels and a second case with the signal only in Sensor.
Apply the known channel scale. Verify that the latter produces
a cross-channel error in the omitted component while leaving
the identifiable depth matched. Verify the explicit aperture
calculation against the previous numerical controls.

Agreement with the secondary channel can rule against a simple
channel-only discrepancy under the common gain and measured
coordinates. Both channels share the same scan and electronics.
The test cannot distinguish true shape from a shared artifact.
A rotated or independently calibrated height reference and
verified sample identity would be needed for that attribution.
