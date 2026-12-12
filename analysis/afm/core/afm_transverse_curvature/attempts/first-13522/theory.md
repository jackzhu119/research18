# R142 | Conditional local transverse recovery

## Geometry, class and units

A fixed nonadaptive plan reads rows through the origin at (x,sx), |s|≤m≤1, m>0, with x²(1+s²)≤L². Each reading is H(x,sx)+a_s+b_s x+e, where each acquired row has its own arbitrary affine baseline even for repeated passes and |e|≤ε. Raw errors may be chosen simultaneously and independently anywhere in the product box. Signed fast distance is x sqrt(1+s²), so the baseline degree is invariant under this choice of parametrization. For a C² surface require on that sector
    c=H_yy(0,0)/2,    |H_yy(x,y)/2−c|≤M |x|.
Here |x| is max(|x|,|y|) on the sector. M has units of height per lateral length cubed and c of height per lateral length squared. This is a bound referenced to the origin, not a global pairwise Lipschitz condition. No restriction on the magnitude of c. Even a C-infinity g(x)+y h(x) with unboundedly large amplitude or variation across the surface class meets M=0.

The radius means the smallest maximum absolute error over all permitted surfaces and noise. Opposite parameters giving common zero readings prove a lower bound against nonlinear methods. Adding λ y² shifts the two targets by λ, without affecting admissibility. On such translated observations sharp worst-case intervals are also sharp data-specific intervals. On general data a uniform guarantee alone need not be the tight conditional interval.

## Necessary coordinates at nine readings

Restrict first to quadratics. At most two distinct longitudinal sites on a row give no information on the quadratic term after an arbitrary affine baseline. With at most two effective slopes, a product (y−s_1 x)(y−s_2 x), repeating a slope if necessary, is invisible on these lines yet has transverse coefficient one. Ineffective rows absorb their at most two distinct values. Thus at least three effective slopes with three readings each are necessary. At nine this forces three rows of distinct slopes s_i, each with three distinct x_ij.

Write a_ij for the leading coefficient of the j-th Lagrange cardinal at that row's three x values and b_i for the leading coefficient of the i-th cardinal for the three slopes. Each is the reciprocal product of two nonzero node differences. On quadratics the unique raw contrast is w_ij=b_i a_ij. Indeed it removes each affine row term, extracts the x² coefficient on each row then extracts the s² coefficient among the three slopes. Equivalently the nine-column matrix of x²,xy,y² and six row columns is invertible. Full ordinary least squares on this reduced quadratic model yields exactly w. Global affine height is already in the row column span.

Allow the full class. At every nonzero abscissa common to fewer than three rows, there is an unrestricted perturbation g(x)+y h(x) supported on just one sampled reading among the finite set. Use a Lagrange cardinal on the union of distinct x values. If two rows hit the chosen x, multiply by a factor affine in y equalling one at the chosen slope and zero at the other. The quadratic fit to this reading impulse has a nonzero y² coefficient w_ij. Subtract the unrestricted perturbation from that fit with its row terms, giving a hidden world with nonzero target. Scaling it gives unbounded error. If the three x sets differ, at least one nonzero abscissa has this defect because each set has cardinality three. Conversely, matching the x sets removes both unrestricted functions. This argument uses known exact coordinates. Tiny nonzero displacement already matters if no bounds are imposed on those other components.

## Exact radius for any matched 3 by 3 layout

At common abscissae x_j the weights factor as b_i a_j. For x_j≠0 the second divided difference in slope of H(x_j,s x_j) equals x_j²(c+δ_j), |δ_j|≤M |x_j|, by the second divided-difference mean value formula. The interval between the extreme slopes at that x is observed geometrically within the disk and sector. At x=0 the contribution is zero. The row baselines are eliminated across abscissae. Hence the radius is bounded above by
    ε ||a||_1 ||b||_1 + M Σ_j |a_j| |x_j|³.
For sharpness set δ_j=−M |x_j| sign(a_j). Extend to D(x) with |D(x)|≤M |x| and D(0)=0 by using disjoint C² bumps supported away from zero around every nonzero x_j, each peaking at one, multiplied by −M |x| sign(a_j). For example take (1−t²)^3 on |t|≤1 and zero elsewhere, with radius below half the least separation from zero and from another node. Fit a quadratic and row terms to ε sign(w_ij)−D(x_j) s_i² x_j² using the same nine-column matrix. Add D(x) y² to the surface. Its target is the entire upper bound and its net noiseless readings are ε sign(w). The opposite world attains the other end. This construction uses no regularity bound between nonzero abscissae other than the declared envelope.

## Optimality even with additional rows and points

Choose slopes −m,0,m. Let X=L/sqrt(1+m²) and use common −t,0,t with 0<t≤X. Put A_s=(Y_{s,+}+Y_{s,−})/2−Y_{s,0}. The estimator [(A_m+A_{−m})/2−A_0]/(m t)² has sharp radius
    R(t) = 4ε/(m² t²) + M t.
The minimum occurs at h=X if M m² X³≤8ε, otherwise h=(8ε/(M m²))^(1/3). For X-limited scans the two terms are additive. In the other regime the minimum equals 3(ε M²/m²)^(1/3). The derivative and a strict convexity check give this unique h in this symmetric family. This does not claim that every optimal design must coincide.

A lower bound simultaneously for every raw reading is necessary to rule out better nonsymmetric configurations. Define
    B = 4ε/(m² h²),     γ=Mh/B in [0,2],     z=|x|/h,
    k(x) = B [ 1−γ/2 + (3γ/2)/(1+z²+z⁴) ],
    w(x) = m² x² k(x)/(4ε),     v=s²/m² in [0,1].
The following surface is real analytic on the disk and the intercept is allowed independently on each row.
    H(x,y) = k(x) y² + 4ε (−w+w²/2),
    a_s = ε [2(1−v)²−1],     b_s=0.
Its transverse coefficient is k(0)=B+Mh=R(h). Also 0≤k(0)−k(x)≤M |x|. After clearing positive factors, the upper inequality follows from
    2z(1+z²+z⁴)−3(z²+z⁴)=z(z−1)²(2z²+z+2).
For γ=2, w≤1 because 1+z²+z⁴−3z²=(1−z²)². For general γ, w is the convex combination of z² and 3z²/(1+z²+z⁴), so the same conclusion holds at z≤1. In the remaining case z>1 and γ<2 we have h=X. The physical radius condition gives
    w≤z²≤(1+m²)/(1+m²v)≤2−v.
The last inequality follows from (1−v)(1−m²(1−v))≥0. This step includes the longer projected reach of interior rows. The normalized pre-error reading is exactly
    [H(x,sx)+a_s]/ε = 2(w+v−1)²−1.
Since 0≤w≤2−v the expression lies in [−1,1]. Opposing raw error cancels it at every allowed site. Negating the entire world gives the opposite target and identical readings. This proves the lower bound against arbitrary additional permitted row measurements. It relies on the product box, exact calibration and the common origin. It does not bound a protocol using transverse lines outside the sector, known absolute references, or a shared row baseline. The proof even allows evaluation with arbitrarily many readings on each of the available lines.

## Adversarial controls

At equal physical half-length L with slopes ±m and 0, projected half-lengths are X,X,L. The quartic H=y²−m² x²(L²−x²)/(L²−X²) vanishes at all nine samples, and c=1 with M=0. Its multiples give unbounded ambiguity. The R141 optimal quadratic-only half-width 2ε(2/sin²α−1)/L², tan α=m, is therefore conditional on the quadratic restriction. At M=0 the matched radius exceeds it by 2ε/L² and is valid for the larger class.

On any matched optimum, 2R(h)y²(1−x²/h²) vanishes at the nine readings but has c=2R(h). At x=h its transverse change exceeds M h. This separates model compatibility of a zero reading from truth of the smoothness assumption. For the outside-sector witness check take M=0, m>1, s=0, x=L. Then w=1+m² and the proposed witness exceeds the allowed unit error. No impossibility theorem for wider sectors follows.

If the full model constraints are incompatible, reject the model. If they are compatible and the stated interval touches zero, withhold a definite sign under the uniform rule. The translated zero-data controls prove that the endpoints and the need to withhold are real for those data. A confidence interval would demand separate stochastic assumptions.

For prior context see data_citations.csv. The distinction being tested is between exact projection matching in a model allowing longitudinal variation and the more restrictive finite-degree angular result. The polynomial interpolation and optimal-recovery tools and the generic one-third noise exponent are classical.
