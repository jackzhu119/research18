# R147 | Candidate finite-pool theorem and proof for independent audit

## Model and dimensions

Let H(x,y) be C² in the disk of radius L. Use three lines y=j m x with j=−1,0,1 and 0<m≤1. Write X=L/√(1+m²), A=2ε/m², z=x/X, v=y/(mX) and F=H/(2ε), ε>0. Each row reports F(z,jz) plus its own arbitrary affine function of z and an error of absolute value at most 1/2. Bounds are deterministic and can saturate together. Choose any finite common pool S⊂[−1,1] of distinct z. The physical target H_yy(0,0)/2 is C A/X² where C=F_vv(0,0)/2. This is a directional height derivative, not a principal curvature without metric and slope information.

Assume |F_vv(z,v)/2−C|≤u|z| throughout the disk wedge |v|≤|z|, 0≤u≤1. Assume g(z)=F(z,0) has second derivative with Lipschitz constant ≤6T on the full axial line in the disk, T≥0. In physical units the transverse and axial bounds have constants M=u A/X³ and G=6m² A T/X³ for |H_yy/2−H_yy(0,0)/2|≤M|x| and Lip of H_xx on the axis. No bound on the free transverse linear part. No repeated scans with exchanged affine terms. With at most two sites an arbitrary C z² trace on either edge can be masked by its affine nuisance. In the rest take at least three sites.

## A candidate upper certificate

Let l=min S, r=max S, φ(z)=|z|³, L₀(z) the linear interpolant of φ at l,r, P(z)=(z−l)(r−z). For interior nodes let

    A_i=1/P(i),   h_i=1+u(L₀(i)+φ(i)),   B_i=h_i A_i.
    D(z)=u(L₀(z)−φ(z))/P(z) on (l,r), extended by continuity.

The scalar A without subscript sets physical units. The proposed sharp radius is

    R(T)=min_{s,t interior} A_s+B_t+T |s−t|.                         (1)

Use a second divided difference on the edge mean over (l,t,r), minus the central divided difference on (l,s,r). This uses nine raw readings. Every row affine cancels. Integrate twice across the wedge at a fixed z. The edge mean equals g(z)+Cz² to within uφ(z). Odd transverse terms cancel. Each triple has total absolute weight 2/P at its middle. Thus the center contributes A_s, the edges B_t including the variation term. For s≠t the axial error equals (t−s)[l,s,t,r]g. Its absolute value is at most T|t−s| by the third divided-difference formula. The classical C³ bound extends to C² with Lipschitz g'' by extending g'' constantly at the ends, smoothing, integrating twice and passing to the limit. The error vanishes for s=t. The smaller set of nine sites is always sufficient if (1) is sharp on the full set. At least nine readings are necessary for a finite bound even if T=0. With fewer, at most two rows have three distinct sites. A quadratic product of two factors (v−jz) that vanish on these rows can mask arbitrary C, using affine corrections elsewhere.

## A maximization with only one variable

Both A(z) and B(z) are convex on (l,r). Split 1/P into positive multiples of 1/(z−l) and 1/(r−z). L₀/P is a nonnegative linear combination of the same terms. The function |z|³/q for q>0 is convex in (z,q) by its positive semidefinite Hessian, so the same is true of φ/P as a function of z. Linearly interpolate A_i and B_i on the identical ordered interior grid. Their interpolants are convex. With a single interior node the following claims hold directly.

    R(T)=max_{|b|≤T} [min_s(A_s−bs)+min_t(B_t+bt)].                  (2)

In fact, in the continuous minimization over the two interpolation coordinates, T|s−t| is the maximum of b(t−s). Interchange the min and max by finite LP duality, using convex mixtures of knot values with fixed means. This yields (2). In the continuous minimum, the two linear interpolants plus the absolute difference are affine on every rectangle cut by the diagonal. Identical knots ensure all vertices are grid pairs, so the minimum equals (1). Unrelated knot sets need not have this property.

Select the maximizing b of least absolute value, a=min_i(A_i−bi), H₀(z)=a+bz and K(z)=R(T)−H₀(z). By construction H₀(i)≤A_i and K(i)≤B_i. The lower faces H₀(i)≥0 and K(i)≥D(i) are also needed. They do not follow merely from ordinary LP duality.

## Checking the lower faces

First, for all interior t,

    B_t−max_{[l,r]} D ≥ A_t/2.                                      (3)

Reflect to put the farther endpoint at l=−a₀, a₀≥|r|, a₀>0. D/u is the divided difference [l,z,r]φ if u>0. It is convex in z by the simplex integral of φ''=6|z|. Its maximal endpoint is l. For u>0 multiply the endpoint difference D(l)−D(r) by (r−l)²/u. It equals (a₀−r)(a₀²+4a₀ r+r²) for r≥0 and (a₀+r)³ otherwise. In particular

    (r−l)² D(l)=u[φ(r)−a₀³+3a₀²(r−l)].

Set p=(t−l)/(r−l), v₀=r/a₀. Dropping uφ(t) gives

    P(t)(B_t−D(l)) ≥ 1+u a₀³[1−p²+p²|v₀|³−3p(1−p)(1+v₀)].

The expression p²|v₀|³−3p(1−p)v₀ is at least −2√p (1−p)^(3/2) by minimization in v₀, hence at least −(1−p) by 2√(p(1−p))≤1. The bracket is at least −2p(1−p)≥−1/2. This proves (3), including u=0.

When b=0, H₀ and K are positive constants min A and min B, so (3) suffices. Otherwise reflect if needed so b>0. The left slope at the chosen b in (2) is strictly positive. Otherwise a point closer to zero would also maximize the finite concave polygon. Some active pair s,t therefore has s<t. Then

    A_t−A_s≥b(t−s),    B_s−B_t≥b(t−s),    h_s>h_t.
    b(1+h_t) ≤ A_s (h_s−h_t)/(t−s).                                (4)

Since P_s>P_t, s+t>l+r. If |l|≤|r| then φ_s≤φ_t and L₀ is nondecreasing, a contradiction. Hence l=−a₀ with a₀>|r| in this orientation. Write W=r−l, η=a₀³−φ(r) and s₋=max(0,−s). Convexity of φ bounds the last quotient in (4) by u[η/W+3s₋²]. Now 3s₋²(s−l)≤4a₀³/9, r−t<s−l and r−t<W/2. Consequently

    b(s−l)/A_s ≤ (1+4/9)/2 = 13/18,
    b(r−t)/A_t ≤ (1/2+4/9)/2 = 17/36.

Thus H₀(l)>0 and K(r)>max D by (3). These are the respective minima on the interval. Reflection preserves both inequalities. This check is specific to the variation law, normalized pool and range of u.

## An extremal surface at every budget

Set g(z)=−1/2+P(z)H₀(z) on the entire axis. This single cubic obeys Lip g''=6|b|≤6T. Set the edge row affine term to

    α+βz=1+u L₀(z)−R(T)P(z)−R(T)z².

The right side is affine. The center nuisance is zero. The nominal edge level before transverse adjustment is g(z)+R(T)z²+α+βz=1/2+u L₀(z)−P(z)K(z). At interior nodes it lies in [−1/2−uφ(z),1/2+uφ(z)] by D≤K≤B, while |g|≤1/2 by 0≤H₀≤A. At both endpoints the same bounds hold directly. Clip the nominal edge value to [−1/2,1/2] by adding δ_i z_i², with δ_i=0 at zero. Thus |δ_i|≤u|z_i|. Use disjoint smooth bumps of height one around the nonzero nodes avoiding zero, multiplied by |z| and coefficients δ_i/|z_i|. This extends the node values to a smooth function δ on the disk's projected axis, zero near the origin, bounded by u|z|.

    F(z,v)=g(z)+(R(T)+δ(z))v².

This one surface obeys all raw constraints simultaneously. Its signed opposite and the opposite affine nuisances can give exactly the same zero observations with admissible errors. The target gap is 2R(T). This proves the all-estimator lower bound and sharpness, including arbitrary nonlinear processing. No particular observed data interval except the zero-data one is claimed to have this width. At a known upper bound T, use the optimal nine-point contrast with radius R(T). Withhold a strict sign from that interval when it touches zero. A smaller T needs external justification or must remain an explicit assumption.

## Phase law and counterexamples

Let R∞=min_i(A_i+B_i) and R₀=min A+min B. As a lower envelope of affine functions, R is nondecreasing and concave. The first T with R(T)=R∞ is exactly

    Tcrit=max({0}∪{(R∞−A_s−B_t)/|s−t| : s≠t}).

The finite axial cap improves the minimax guarantee iff T<Tcrit. At equality both bounds are identical. A shared minimizer gives Tcrit=0, including u=0 or symmetric endpoint values and a pool symmetric about zero. At T=Tcrit the smallest maximizing |b| equals Tcrit, including zero, by (2). From (4) and |φ'|≤3 the generally valid bound is Tcrit≤3u max_i A_i. With ρ the closest interior distance to either endpoint this equals 3u/[ρ(W−ρ)]. This does not require knowing an active pair in advance.

Since R∞≤(2+2u)min A and R∞≤2 min B,

    0 ≤ (R∞−R(T))/R∞ ≤ u/[2(1+u)].

Take S={0,h,1−(1+u)h,1} as h↓0 with fixed 0<u≤1. At t=h and s=1−(1+u)h respectively, h times the A values tend to 1 and 1/(1+u), and h times the B values tend to 1 and (1+2u)/(1+u). Here h without a subscript denotes spacing. Therefore h R∞→2, h R(T)→1+1/(1+u) for every fixed finite T, and h Tcrit→u/(1+u). This proves sharpness as a supremum and shows the inverse spacing order cannot be removed even with a fixed unit span. Absolute errors grow in this limiting family. It is a stress test, not a recommended layout. No worst-case relative gain exceeds 1/4 in the stated class.

For the exposed R146 four-site example the improvement at T=0 is 1/126 and the center gap 1/20, giving Tcrit=10/63. In the out-of-class control u=16 on {−1,−1/2,0,1/2,1}, forcing endpoints gives 18. The inner triple contrast gives 16. For T=20 and the first geometry let g=1/2−5z²+4z⁴, C=16 and edge intercept −1. Its axial third derivative is 96z with |z|≤5/4. The clipped edge adjustment gives a simultaneous opposite pair at radius 16. This disproves an unrestricted extension.
