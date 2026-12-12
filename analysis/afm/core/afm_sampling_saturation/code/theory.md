# R144 | Testable saturation criterion

## Normalization and target

Use the R143 height class on the disk of radius L, measured on y=sx with s in {−m,0,+m}, 0<m≤1, independent affine row terms, and one absolute height box |e|≤ε per reading. Let X=L/√(1+m²), A=2ε/m², ℓ=L/X>1. Write z=x/X, r=|z|, v=y/(mX) and measure heights in 2ε. The dimensionless target is C=c X²/A for c=H_yy(0)/2. Edge traces have v=±z up to r=1 and the axial trace has v=0 up to r=ℓ. The normalized vertical error box has radius 1/2. The transverse half derivative may change from C by at most u r on |v|≤r in the disk, where u=M X³/A. The normalized axial height has second derivative Lipschitz constant at most 6T, T=G X³/(6m² A). The surface is C². No constraint is placed on arbitrary smooth terms v h(z).

For 0≤u≤1 and T≥2, the R143 nine-height optimum is B=2+u at the two projected spans 1,1. In fact the reduced objective is p^−2+q^−2+up+T(q−p) on 0<p≤1, p≤q≤ℓ. At (1,1) its supporting-plane increment is (u−4)(p−1)+(T−2)(q−p)≥0. The two-edge average contrast against the central line at 0 and ±1 attains B, using error 2 and transverse variation u. A lower pair for these nine readings alone uses axial height −r² and transverse coefficient B−ur. It also works for the control restricting the central reach to r≤1, which changes the allowed mask but keeps m>0. It fails at r>1. Equal values at a tip and a center after observational errors must not be inferred from coincident geometry alone.

## Candidate all-line obstruction

Put T₀=54/23 and U=min(T,T₀). Take the unique b∈[0,1/6] such that U(1−6b²+4b³)=2. Define
    a=3U(1−4b+2b²)/2,
    f(r)=a r²+U r³−2U(r−b)_+³ on [0,1].
Then f(0)=f'(0)=f'(1)=0, f(1)=1. Its third derivative is +6U before b, −6U after b. Continue by reflection about 1 to ℓ≤√2. The even extension through 0 and the reflection have continuous second derivatives and Lipschitz cost 6U. Define
    J(r)=f(r)/r²−B−u r,    J(0)=a−B,     J*=max on [0,1].
The proposed test is saturation iff J*≤0. When b=0 this maximum is 1−u. For b>0 the maximizer is r=b/ρ where ρ∈[1/2,1) solves U−u=2U(1−ρ)²(1+2ρ). On [0,b], J has positive slope U−u. On (b,1] its derivative decreases through zero. The maximum lies in [b,2b]. At b=1/6 the maximum of f(r)/r² is 45/23<2. Thus a positive test implies U=T. At u=0, r=2b and
    (1−6b²+4b³) J* = (1−2b)(4b²−7b+1).
This gives the interior equality b=(7−√33)/8.

For a proof of strict monotonicity up to T₀, consider any axial profile with the four boundary conditions on f. With w=f''' almost everywhere the unit moment is −∫₀¹ t(1−t)w(t)dt/2=1. For 0<r<1, twice the profile at r is the integral of t(1−t)w(t) times
    K_r(t)=−1+(1−r)²/(1−t) for t≤r,    −r²/t for t≥r.
This follows by eliminating f''(0) via f'(1)=0. The kernel increases strictly and is continuous at r. Subtract K_r(b) using the fixed moment. Minimizing requires w=+6U below b and −6U above. Except on a null set this is the unique minimizer, simultaneously for every r. Increasing U strictly reduces this minimum at interior points, because the old w cannot equal the new one. Compare at the new interior maximizer. Together with continuity and the endpoint signs this yields a unique transition for u<1. For u=1 the boundary is T=2. The cap T₀ just reuses a feasible witness at every larger T.

## Saturation including equality

a≥7/6 on this b interval by the crude bounds on U,b. The derivative f' is positive on (0,b] if b>0 and concave on [b,1], with endpoint zero at one. For b=0 use 3r²−2r³. Thus 0≤f≤1. Also r²≤f(r)≤3r²−2r³ on [0,1]. The lower inequality follows from unimodality of f/r² and its endpoint values a,1. The upper follows from the kernel argument applied to U=2 as the feasible comparison at all U≥2.

For J*≤0 define k(r)=B+u r(1−2χ(r)), where χ is zero through 1/2, one from 3/5 on, and on the intermediate interval equals 10t³−15t⁴+6t⁵, t=10r−5. Then the normalized axial surface value −f lies in [−1,0]. The edge value k(r)r²−f(r) lies in [0,1]. For the high coefficient B+ur, the obstacle proves the lower inequality and (1+u)r²+ur³≤117/125<1 through 3/5 proves the upper one. For B−ur, the lower difference is at least r²[(u−1)+(2−u)r]≥0 from 1/2 on. The upper difference is bounded by (1+u)r²−ur³≤1. The two valid intervals overlap on the entire transition.

Use the common surface −f(r)+Bv²+(k(r)−B)v² ψ(v/z). The angular cutoff ψ is one on [−1,1] and zero off (−2,2), with smooth joins. Set the correction to zero on z=0. Near the origin the correction has degree three with a smooth angular factor, so its second derivatives vanish continuously there. Near any other point on z=0 it vanishes locally. This extension keeps the entire sector bound and the axial restriction. The same prescription works for the nine-point witness with k=B−ur. Axis intercept +1/2 and edge intercepts −1/2 allow opposite errors to give zero everywhere. The negated world gives the other endpoint. This proves saturation even for arbitrarily many positions on the three given directions.

## Strict converse by finitely many readings

Assume J*>0. Take any 0<t<1 with J(t)>0 and t≥b. In the digital tests use t=(1−u)/(2(2+u)) at b=0, otherwise the reciprocal image b/ρ_mid of the midpoint of the frozen rational root bracket. Let E(r) be the mean of the two edges at ±r (the two raw center readings at zero). Let H(q) be the analogous mean of the central trace at ±q. Use 5+3+5 readings with the contrast
    (1+h t²)[E(1)−E(0)] − h[E(t)−E(0)] − [H(q)−H(0)]/q²,
    q=1+h λ,   λ=t(1−t)−(1−t)² b/[2(1−b)].
For b=0 the same λ applies. The choice h>0 is specified below. Define P_l(z)=(1−z/l)_+² for z≥0. With 0≤h≤1/(1−t²) the sharp error of this contrast is
    1+h t²+q^−2 + u[1+h(t²+t³)] + 3T ∫₀^ℓ |(1+h t²)P_1−h t² P_t−P_q| dz.     (1)
Raw absolute weights give the first three terms. The variation term uses the two transverse sites with opposing signs. Attainment follows by multiplying u|z| by disjoint signed C² bumps at the nonzero sampled radii, with signs chosen against the contrast. The formula for the final term follows by integrating the even axial height twice and using the third derivative bound, as in R143. Its sign can be chosen independently on the positive half-axis to attain the integral. Integrate and reflect with zero initial slope. The signed cubic derivative may jump, while the second derivative remains Lipschitz. Choose each raw error independently at the appropriate face. Thus (1) is sharp for the particular contrast. A sign refusal using this uniform half-width does not rule out a better data-specific interval.

Let V(z)=t²(P_1−P_t)−2λ z(1−z)_+. On (0,1) the ratio t²(P_1−P_t)/[2z(1−z)] decreases from t(1−t) to zero, equalling λ at b by continuity. On [t,1] it equals t²(1−z)/(2z). Hence V is nonnegative up to b and nonpositive afterwards. Direct integration and the unit moment give
    t²(1+u+ut)−2λ+3T ∫|V| = −t²J(t).
The derivative in q of P_q is Lipschitz in q≥1 with constant 2, by bounding |−4z/q+6(z/q)²|/q² on z≤q and using a continuous first derivative at q=z. Therefore the integrated remainder is at most ℓ h²λ²≤2 h²λ². The expansion of q^−2 adds at most 3h²λ². Thus (1) is at most
    B−h t²J(t)+(3+6T)h²λ².
Take h=min(1/2,(ℓ−1)/(2λ),t²J(t)/[2(3+6T)λ²]). This fixed positive step gives a strict improvement for every ℓ>1. The gain can go to zero with available reach. This construction proves the converse without exchanging limits between infinitely many readings and a finite design.

At the same positions, the complete quadratic least-squares fit with line nuisances gives h_LS=(2−3t²)/(3−4t²+3t⁴) by centering the squared positions within each row. Also check h_full=1/(1−t²), which cancels the zero-site weights on the edges. Both controls retain the proposed q. Compare their actual contrast radii by (1), avoiding any claim that the fixed step is optimal at thirteen. All R143 controls outside this remaining regime retain their original evidence levels.
