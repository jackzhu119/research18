# R149 | Position, conditional radius and the cost of a finite code

## 1. Observation and target

Use the R148 three-line disk. In units z=x/X, v=y/(mX) with X=L/√(1+m²), 0<m≤1, normalize the physical height field to F=height/(2ε), ε>0. The target C=F_vv(0,0)/2 converts to half the physical transverse second height derivative by multiplying by 2ε/(mX)². It is a derivative of the height chart. The observations are

    Y_j(z)=F(z,jz)+a_j+b_j z+e_j(z),    |e_j|≤1/2,    j=−1,0,1.

Each row has its own unrestricted affine term. On rows −1 and 0 use the sites (−1,0,1), on row +1 use (−1,s,1), |s|≤ρ<1. There are nine readings, including separate observations where rows meet. Require C² and |F_vv/2−C|≤u|z|, 0≤u≤1 in the wedge |v|≤|z| inside the disk. Put g(z)=F(z,0), q(z)=F_v(z,0). Require Lip g''≤6T and for some unknown constant d

    |q'(z)−d|≤V

on the axis, T,V≥0. The new V controls the variation about a common value of the mixed height derivative. A physical bound on |height_xy−d_phys| gives V after multiplication by mX²/(2ε). Smoothness of the axial trace alone says nothing about V. All positions other than s, the common origin, angular slopes and gains are exact. No random error model.

## 2. Fixed s, known data and attainability

Write M_j=(Y_j(−1)+Y_j(1))/2−Y_j(middle), W_j=(Y_j(1)−Y_j(−1))/2. Let M=M_+, W=W_+, k=M_−/2−M_0 and D_s Y=(M+sW)/(1−s²) on the plus row. The saturated quadratic fit with the six row terms and z²,zv,v² is invertible. Each trace first recovers its quadratic coefficient by interpolation, then angular interpolation in j yields

    c(s)=k+(M+sW)/[2(1−s²)].

For any Y the closure of possible C at s is [c(s)−R(s),c(s)+R(s)] where

    R(s)=2+u+[(1+u)s²+u|s|³]/[2(1−s²)]+(T+V)|s|/2.                 (1)

Both endpoints belong exactly when V|s|=0. The closure midpoint is the minimax point estimate. The interval is conditional on observed heights, not a confidence interval.

Proof. Use the weights (D_0/2,−D_0,D_s/2) with the appropriate row data. D_s has coefficients 1/[2(1+s)], −1/(1−s²), 1/[2(1−s)]. The error box costs 3/2+1/[2(1−s²)]. Taylor expansion in v to first order with integral remainder costs u[1+(1+|s|³)/(1−s²)]/2 beyond the target. The axial term is (D_s−D_0)g/2. This equals s/2 times the third divided difference at −1,0,s,1. Its magnitude is at most T|s|/2 by smoothing the Lipschitz second derivative and passing to the limit. A signed cubic realizes equality. At s=0 the discrepancy vanishes directly.

The q term is s/[2(1−s²)] times the residual of endpoint linear interpolation of q at s, defined as interpolant minus q(s). The unknown d cancels. On the two intervals split at s, the integrals of q'−d have opposite coefficients −(1−s)/2 and (1+s)/2. This gives V|s|/2. For positive V and nonzero s, simultaneous equality forces q'−d to take opposite extreme signs immediately on either side of s, impossible for a continuous mixed derivative. The supremum can instead be approached with q containing a signed multiple of V Q_δ(z−s), where

    Q_δ(t)=|t| for |t|≥δ,
    Q_δ(t)=3δ/8+3t²/(4δ)−t⁴/(8δ³) otherwise,   0<δ≤1−|s|.

This C² function matches through second derivatives at ±δ and |Q'_δ|≤1. The exact loss from the supremum is 3δ V |s|/[16(1−s²)].

For the upper endpoint choose noise equal to minus half the weight sign. Add to the surface −sgn(s)T z³, −sgn(s)V v Q_δ(z−s) and w(z)v², with w(±1)=−u, w(s)=u|s|, w(0)=0. Extend w off nonzero sites by disjoint C² bumps times ±u|z|, avoiding zero. One choice is (1−t²)_+³ in a local coordinate vanishing at each center with support radius a third of the nearest distinct site distance. Negate these terms and errors for the lower endpoint. Fit the remaining raw vector by the nine free quadratic and row coefficients. This adds a constant to q', a constant to g'' and shifts F_vv/2 and C equally. The bounds hold on the physical wedge and the entire required axis. Each world matches Y exactly and the two limits are sharp. When s=0 or V=0 no smoothing loss remains. Convexity at fixed s gives every interior value. With no V restriction and s≠0, v times an arbitrary multiple of z² changes the contrast by that multiple times s/2. Subtract its saturated quadratic fit to get an unbounded null family even with T=u=0.

## 3. What unrecorded location costs

For a known compact interval S of possible positions the exact conditional closure is

    [ min_S(c−R), max_S(c+R) ].                                     (2)

Every position admits the same Y by the saturated fit. The intervals overlap locally by continuity and R>0. Endpoint inclusion requires at least one optimizing location with V|s|=0. Given arbitrary Y, split at zero and evaluate the ends and real stationary roots, using the cleared derivative polynomial of degree at most four on each piece. A constant piece contributes all its sites. A robust sign statement with positive margin requires the closure to stay strictly on one side of zero. A missing zero endpoint can give a mathematical strict sign with no positive margin. It gives no such robust certificate.

With unrestricted heights, any label shared by distinct positions hides an arbitrarily large contrast difference. Take the same data (−W,0,W) on the plus row and zero elsewhere. At each location there is a noiseless quadratic fit with C=W s/[2(1−s²)]. This is strictly increasing in s for positive W and scales without limit, even with u=T=V=0. Thus no finite preassigned position code gives a finite uniform guarantee on a continuum of positions in the unrestricted model. Fixed data on a bounded position interval away from ±1 still have a finite closure. Geometry known to finite precision and exact geometry have genuinely different uniform guarantees.

## 4. Observable amplitude and an interval partition

Here H,D denote bounds on the two observed plus-row contrasts |M|≤H and |W|≤D. They index worst-case guarantees for data ranges, with no change to the surface class. No readings are removed. Consider 0≤s≤ρ and define

    G(s)=(H s²+D s)/[2(1−s²)],    P=R+G,    Q=R−G.

For any l≤r the worst conditional half-width for a closed position cell [l,r] is exactly

    F(l,r)=[P(r)+max_{l≤s≤r} Q(s)]/2.                              (3)

Indeed the largest possible |c(t)−c(s)| over data with the two bounds for s≤t is G(t)−G(s), since both position coefficients increase. Choose M=H and W=D in the same vector to realize all the positive differences. The other heights may vanish. For that vector the lower endpoint uses the Q maximizer, the upper uses r. Supremum widths agree for half-open cells by continuity. The uncorrected nominal fit c(0) as a fixed center needs uniform half-width P(r) for that cell. A nominal error bar R(0) can fail. Equation (3) gives an upper and a limiting lower certificate for every rule using the label and heights.

At a target radius λ≥R(ρ), starting at zero, extend each cell as far as F≤λ permits. The cost is continuous and nondecreasing under inclusion. Every interval partition with the same number of cells ends no farther by induction. Use closed cells for the bounds and assign shared boundaries to either side. At λ>R(ρ) a finite partition exists by uniform continuity. At λ=R(ρ) it exists iff Q(s)≤Q(ρ) on some nontrivial left neighborhood of ρ. Necessity is the last cell. Sufficiency follows by covering the remainder with positive slack. This checks a one-sided maximum, including a horizontal tangent. No disconnected-cell claim is needed for general Q.

## 5. A closed label law and its scope

Fix T+V=u, H=κ(1+u), D=κu, κ≥0. Let x(s)=R(s)−R(0), X₀=x(ρ)>0. Then G=κx, x strictly increasing and strictly convex on [0,ρ]. For any location-only preassigned code with at most K labels the smallest uniform half-width is

    R(0)+X₀                                      for κ≤1,
    R(0)+X₀/(1−q₀^K),  q₀=(κ−1)/(κ+1)           for κ>1.                (4)

For κ≤1, P and Q increase weakly and one code suffices. For κ>1, Q decreases. The worst half-width on even a disconnected cell depends only on its infimum and supremum, since opposite endpoints can be approached with the same data. Replacing cells by their interval hulls therefore changes no supremum. Greedy coverage applies to this finite interval cover. To reach radius R(0)+b, each next x must satisfy x_next≤2b/(1+κ)+q₀ x_previous. Iterating gives X₀≤b(1−q₀^K). Equality forces every step to be tight. The cuts x_i=X₀(1−q₀^i)/(1−q₀^K) attain the bound. Their increments strictly decrease. Uniform s has increasing increments in x, and uniform x constant increments, so both lose strictly at K>1 for κ>1. For desired excess η>0 above R(ρ), the least K at κ>1 is the least positive integer with q₀^K≤η/(X₀+η). Equality is sufficient for a closed guarantee. No finite K suffices for η=0 there. A fixed-length bit representation requires ceil(log₂ K) bits. This does not bound the cost of obtaining the coordinate, authorize using height-dependent labels, or imply that a particular AFM has these error constants.

## 6. Nonproportional controls

For u=0 the sign of Q' on the positive side is that of (T+V)(1−s²)²+2(1−H)s−D(1+s²). With the five frozen choices, the first two polynomials decrease to a zero at 1/4 and 1/2 respectively. The third increases to zero at 1/2 and the fourth stays negative. The fifth increases through zero, so its maximum Q on each cell is at an end. For the fifth, Q(0)>Q(ρ) but Q increases near ρ. Thus one label fails and some finite partition works. These controls distinguish an interior maximum from an endpoint test and the two types of terminal tangency. The proportional-spacing law is not asserted for them.
