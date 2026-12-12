# Single line predictions with a gauge correction

Let D_s=[sQJe_s,Qe_s], D=(D_++D_−)/2 and P project off the affine row. Q only removes the mean. The reference row supplies h_+,h_−, with `t=(h_++h_−)/2`. Fit θ on the two stacked P D_s and P h_s for that row. Let x run from −1/2 to 1/2 and let L be the fitted end difference. The estimate on row j given reference i is

    t_hat_j = D_j θ_i + x L(t_i−D_i θ_i).

For the row model t_j = D_j θ + x c_j + r_j on the centered subspace, the exact error is

    t_hat_j − t_j = (D_j − x L D_i)(θ_i−θ) + x(c_i−c_j+L r_i) − r_j.

When the two-column calibration has full rank, the gain error is bounded by the norm of the paired projected reference residual divided by its smallest singular value, in the same column units. Neither that residual nor constancy of c is assumed known in real data. Unknown row offsets are never recovered. With arbitrary c_j the missing slope has no finite bound from one reference. With a common c, common gains and exact full-rank model the single reference is sufficient. A line with no independent feedback variation need not identify either gain. Splitting two gains into four may reduce fitting error and increase sensitivity away from the reference. This last statement requires a data test.

To check all reference choices without quadratic memory, form the uncentered aggregate second moment of [D,x,t]. For a coefficient vector [θ, intercept, −1], subtract just the reference moment then evaluate its quadratic form. The same identity applies to L. The designated first-row score is always evaluated directly.
