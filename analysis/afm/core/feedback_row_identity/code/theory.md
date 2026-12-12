# A matching certificate in the units of the original height

All candidate templates are fixed for the experiment. Let L be either the projection P off constant and linear terms or the first difference followed by removal of its mean. Let v_j be the unit feedback template, including the known controller sign. An affine ramp added to the height is killed by either L. A constant added to the input signal is killed by both candidate transforms. For the true index i and any j, the score difference, up to a common positive normalizer, is

    hᵀ w_ij ,  w_ij = Lᵀ (v_i − v_j).

For a correct strict match, the infimum RMS perturbation in raw height that causes a tie or reversal is

    ρ = min_j hᵀw_ij / (√n ‖w_ij‖).

Cauchy–Schwarz gives sufficiency below this value. Subtracting (hᵀw_ij) w_ij / ‖w_ij‖² gives the tie for the minimizer. No distributional assumptions enter. If a wrong label is already tied or wins, set ρ=0. For zero templates use zero scores, and mark a zero target or zero true template unidentifiable. The true excluded template is never used for a tie. Equal templates give zero radius. This is a distance to a failure of the particular row classifier, not a bound on actual AFM error. A level metric and a difference metric cannot fairly be compared in their transformed units. The adjoint returns both to exactly the same raw RMS domain.

Use the Gram of Lᵀv to evaluate all distances. A blinded audit can use the distance for the inferred label instead. A false but highly separated label can still occur. Adjacent lines can share nearly all the true topography. A directly useful stress test is retrieval against every line, with all immediate neighbors present.
