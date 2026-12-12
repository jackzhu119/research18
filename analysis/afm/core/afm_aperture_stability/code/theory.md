# R141 | Frozen derivation and tests of scope

## The measurement and what is being bounded

Take d≥1. Heights over the measured patch are restrictions of a single bivariate polynomial H of total degree ≤d. Write P(x,y)=Σ c_j x^(d−j) y^j for its degree-d homogeneous part. A reading at row i with unit direction u_i=(cos θ_i,sin θ_i), physical abscissa t and an arbitrary origin o_i is H(o_i+t u_i)+b_i(t)+e_i(t). Every b_i is unrestricted of degree ≤d−1. Thus the noiseless row is exactly

    P(u_i) t^d + q_i(t),       deg(q_i) ≤ d−1.

Every q_i is independently possible for every P by adjusting b_i. This accounts for all lower-order surface terms and row offsets. It holds for an unrestricted per-line polynomial drift or a known quotient removing that row space from pre-levelling readings. It need not hold for different filters, a common unknown baseline across several rows or post-projection error boxes. The error set is the full Cartesian product |e_ij|≤ε_ij, ε_ij>0, with no averaging or distribution assumptions. Lateral positions, angles and vertical gain are exact.

P(u) is D_u^d H divided by d factorial. Its units are height per length^d. The following radius is half the largest possible diameter of the target for **one common observed array**, maximized over admissible arrays. It is the deterministic minimax absolute error, also against nonlinear estimators. For linear observations A on the coefficients including nuisance, target vector l, the radius is sup l·x over |Ax|≤ε. The half-difference of two feasible parameters obeys that constraint. Conversely parameters x and −x produce the common zero observation by opposite errors. Linear programming duality gives the minimum of Σ ε_j |w_j| under Aᵀw=l. A feasible w supplies an estimator. For other observations the exact interval follows by separately minimizing and maximizing over their actual fiber. An empty fiber calls for rejection. A nonempty fiber crossing a decision boundary cannot certify a strict side. No probability interpretation is used.

## Finite rows, arbitrary holes

Let a row be effective if at least d+1 distinct abscissae survive. An ineffective row places no constraint because a polynomial of degree d−1 interpolates all its distinct sites. With repeated readings at the same site the zero-data radius uses the smallest error bound at that site. For inconsistent replicates the actual observed fiber may be empty. For an effective row define

    η_i = min over subsets S of d+1 distinct sites
          Σ_{j in S} ε_ij / |∏_{k in S, k≠j}(t_j−t_k)|.

These signed coefficients are the leading-term Lagrange functional on that subset. Indeed the weighted one-norm dual for the row must kill every lower power and return 1 on t^d. A basic optimum after splitting signs uses at most d+1 sites. Fewer cannot work by interpolation. This proves equality including oversampled and irregular rows. The row admits precisely |P(u_i)|≤η_i at zero observations. Shared directions collapse to the smallest η_i, after reversing row orientations if needed. As every row nuisance can be chosen independently, these slabs intersect without a relaxation. A second weighted one-norm problem, with the rows of the angular matrix (cos^(d−j)θ_i sin^j θ_i) indexed by i, now gives the exact radius for any linear l on c. A basic optimum uses at most d+1 effective rows, possibly fewer for a special target. Thus at most (d+1)^2 scalar readings suffice to attain the fixed array's worst radius whenever finite. This compression only concerns the worst radius. It need not preserve the data-dependent interval or detect all inconsistencies.

## Restricted angular sector with common length and error

Allow every θ in [−α,α], 0<α<π/2, and every t in [−L,L], L>0. Angles represent unoriented lines, with signs restored for odd d. All ε_ij=ε. Allow independently chosen rows and repeated readings. The best uniform monic residual on the full interval gives a universal coefficient uncertainty

    η = ε 2^(d−1) / L^d.

Specifically a coefficient A can be hidden whenever |A|≤η, using the row polynomial A L^d 2^(1−d) T_d(t/L) after nuisance adjustment. Here T_d(cos x)=cos(dx). On the d+1 extrema L cos(jπ/d), leading interpolation weights have signs (−1)^j and magnitudes 2^(d−1)/(d L^d) with the endpoints halved. They attain exactly η. On any finite set realizing equality all d+1 extrema must be present. To see this, equality with the hidden Chebyshev polynomial requires all nonzero dual weights to be on extrema and the monic coefficient needs at least d+1 distinct sites.

For u_φ inside the sector direct measurement at φ reaches η. The polynomial η (u_φ·x)^d proves the matching lower bound even with all directions and all sites. Fewer than d+1 readings never suffice. Outside the sector orient u_φ with α<|φ|≤π/2. Put a=sin α. The exact global optimum is

    R(φ)=η T_d(|sin φ|/a).

For the lower bound homogenize T_d(y/a), replacing y^k by y^k(x²+y²)^((d−k)/2). Only powers of the same parity as d occur. Call the result C. On a unit vector C(u_θ)=T_d(sin θ/a), bounded by 1 throughout the sector. The two worlds ±η C, row nuisances chosen as above, have net noiseless row readings ±ε C(u_θ) T_d(t/L). They give identical zero observations for admissible opposite errors at **every** allowed reading. Their target separation is 2R.

For the upper bound use d+1 rows θ_i=arcsin(a cos(iπ/d)). Directional interpolation for homogeneous P is exact with weights

    w_i(φ)=∏_{k≠i} sin(φ−θ_k)/sin(θ_i−θ_k).

The products of linear determinants are homogeneous degree d and interpolate each direction. The projective nodes are distinct. Outside the sector all numerator factors have the same sign and denominator signs alternate. Hence Σ|w_i|=|Σ w_i (−1)^i|=|C(u_φ)|. Pair these directions with the row extrema above. The product weights and two worlds meet. This is simultaneous optimal support for all exterior directions, though the weights for each target differ. Mere uniformity in angle or in slope is not the required alternation condition. The ordinary least squares estimate on any saturated nonsingular array agrees with exact interpolation by uniqueness of the square fit.

The exterior target needs d+1 distinct effective directions. With k≤d, form the product of k linear forms vanishing on the observed directions and multiply by (u_φ·x)^(d−k). This is invisible on effective rows, nonzero at u_φ, and can be hidden on every other row by polynomial interpolation. Scaling it removes any finite guarantee. Therefore (d+1)^2 is the exact minimum number of raw readings. For any finite design attaining R, equality against the lower world first requires all active directions to have |C|=1. All d+1 are necessary. Each such direction needs one row containing the full set of d+1 spatial extrema, because its nonzero weights must cancel all within-row nuisance powers. Splitting sites across incomplete rows does not achieve equality. These equality conditions use a strictly exterior target and ε>0. At α=0 the off-axis target is unbounded. At α=π/2 every target direction is direct. An arbitrarily small opening away from alignment makes the exterior target finitely estimable with enough readings, though T_d(1/a) grows as 2^(d−1) a^(−d) when a→0.

## Which quantities are ill conditioned?

For d+1 rows use ξ_i fixed distinct and tan(θ_i/2)=δ ξ_i, δ>0 small. Then z_i=tan θ_i=δ B_i with B_i=2ξ_i/(1−δ²ξ_i²). Write V(B)_ij=B_i^j and D_δ=diag(δ^j). The exact angular matrix is diag(cos^d θ_i) V(B) D_δ. For a fixed nonzero coefficient target l and j* the greatest j with l_j nonzero, a common finite row uncertainty η_row gives

    lim δ^j* R_l / η_row = |l_j*| ||V(2ξ)^(−T) e_j*||_1 > 0.

This follows directly by multiplying the transposed inverse by δ^j*. For equidistant nodes at pitch h, η_row=ε 2^d/(d! h^d). Scaling the whole trace at fixed angles separately contributes L^(−d). The angular result uses physical unit directions. A nonunit slope convention without the cosine factor gives a different finite constant. For directions moving with the sector l is not fixed and the exponent need not apply. At exact collapse only c_0 survives. This is the first homogeneous layer just beyond row drift, not a claim for arbitrary sampled heights.

For d=2 write P=c_0 x²+c_1 xy+c_2 y². With b=sin²α, put t*=min(α,π/4). A symmetric pair at ±t* gives c_1 from the difference divided by 2 sin t* cos t*. Its radius is η/(sin t* cos t*), by the saturating xy polynomial. This needs two directions. For the trace c_0+c_2 an orthogonal pair gives 2η when b≥1/2, sharp by the radial polynomial. If 0<b<1/2 use the central row and the mean of the two edge rows. The weights on them are 2−1/b and 1/b, giving radius 2η(1−b)/b. The polynomial η(2y²/b−x²−y²) attains it. The product of two direction normals as linear forms has trace equal to their dot product, nonzero without orthogonality. Thus the trace then needs three directions. Trace and mixed targets need at least two because one row gives a rank-one evaluation. For c_2 alone the exterior result is η(2/b−1) below b=1, and direct η at b=1. All three targets are unbounded at b=0. This gives distinct angular phase transitions at fixed row order.

## Fixed plan, up to r known missing scalar readings

Use an exterior target and 0<α<π/2 as above. Infer after the missing indices are known. Count all scheduled readings including repeats. For finiteness each effective direction must still supply a single effective row. Put s=r+1. Let n=d+k be the number of initially effective directions. For direction i let c_i≥1 be the minimum number of deletions needed to disable all its rows, sorted by increasing cost. With N_i scheduled readings for this direction, c_i≤N_i−d since keeping d readings always disables it. Losing any k directions leaves at most d, so Σ_{i≤k} c_i≥s. In particular c_k≥ceil(s/k). Summing costs gives

    N ≥ d(d+k) + s + d ceil(s/k).

It suffices to use 1≤k≤s. Larger k cannot improve the bound. Take k positive costs balanced to sum s, then d copies of the largest, one row at each of n distinct directions with d+c_i distinct sites. These rows have the declared destruction costs. Minimizing k+ceil(s/k) gives ceil(2 sqrt(s)). For an integer m, two positive integers of sum m can have product at least s exactly if floor(m²/4)≥s. Consequently

    N_finite(d,r) = d² + s + d ceil(2 sqrt(s)).

To retain the absolute all-budget radius for every loss mask the equality conditions require each one of the (d+1)^2 angular/spatial extrema pairs to have at least s scheduled readings, or one pair can be erased completely. Repeating a complete optimal array s times suffices, hence

    N_sharp(d,r) = s (d+1)^2.

At arbitrary r>0 a finite surviving guarantee can thus be cheaper than keeping the optimum. The result is for individual observed erasures with no adaptive replacement or borrowing across row baselines. It does not cover loss of whole scans as one fault, corrupted values at unknown locations, or a constraint forbidding repeated sites.

## Boundary controls and attribution

For any finite array of sites a_j and d≥1, the entire function y^d ∏_{ρ>0}(1−(x²+y²)/ρ²), product over distinct positive observed radii ρ, vanishes at all sites including the origin. Its d-th transverse Taylor coefficient at the origin equals one. Multiples disprove extension of any finite bound to unconstrained analytic surfaces. A baseline of degree d can likewise hide all of P. An exactly shared error could remove the alternating sign witness, so a Cartesian-box upper guarantee can cease to be sharp under a stricter dependence model.

R140 handled the noiseless directional quotient and point-reference boxes. R141 treats finite noisy row values, a different information budget. Nečas, Valtr and Klapetek give a metrological warning about levelling. Hoel and Levine and the work by Bos, Levenberg and Ortega-Cerdà relate prediction to polynomial extrema. Trigonometric designs by Dette, Melas and Shpilev, Elfving's variance theory and Donoho's optimal recovery work are antecedents. The proposed AFM specialization combines the row and physical angle alternations, estimable scalar targets and the two erasure budgets. These comparisons use bibliographic metadata and known results, not an exhaustive review of precedence in regression, approximation, or codes. Neither the Chebyshev argument alone nor the row-space criterion is claimed as new.
