# R148 | Candidate support theorem for unequal interiors

## Model and a necessary dual representation

On a disk of radius L take three rows y=j m x, j=−1,0,1, 0<m≤1. Set X=L/√(1+m²), z=x/X, v=y/(mX) and F=H/(2ε) with ε>0. Read F(z,jz) plus one unknown affine per row and independent adversarial errors of magnitude at most 1/2. Write C=F_vv(0,0)/2. Convert radius to physical H_yy(0,0)/2 by multiplying by 2ε/(mX)². Require C², |F_vv/2−C|≤u|z| throughout the wedge |v|≤|z| inside the disk with 0≤u≤1, and Lip g''≤6T for g(z)=F(z,0) over the whole axis. T≥0. No other derivative cap is assumed.

The central pool I and the common pool J on the two edges include ±1. Each contains the points ±a or ±b respectively where a,b in [0,1) are the nearest magnitudes, counting 0 once. Other sites have larger magnitudes and need not occur in pairs. Call just the required sites the core. A layout is any fixed subset of individual readings. Zero-weight positions can be omitted.

Use edge weights ν(z)/2 on each edge, central weights −μ(z). Both μ and ν annihilate 1,z and integrate z² to 1. These conditions are necessary for bounded error, even among nonlinear estimators in the dual argument below. The free transverse-linear part v q(z) forces paired equal weights on both edges at each nonzero coordinate by polynomial interpolation. The row-sum constraints then imply equality at zero. On a selected subset pad missing entries with zero. The sharp uniform radius is the minimum over these weights of

    L(μ,ν) = (||μ||₁+||ν||₁)/2 + u Σ |ν(z)| |z|³ + 6T ∫ |K(t)| dt,
    K(t) = Σ (ν(z)−μ(z)) (z−t)_+² / 2,    −1≤t≤1.                       (1)

If no weights exist the radius is infinite. For the upper bound take the edge mean minus the central contrast. Twice integrating the transverse inequality gives a free remainder bounded by u|z|³. Integrating g''' from the left endpoint gives the Peano kernel and no quadratic term.

For necessity, use the surface submodel g(z)+v q(z)+(C+δ(z))v². At finitely many nonzero z one can interpolate q freely and extend δ by disjoint smooth bumps times |z| with |δ|≤u|z|, vanishing near zero. Edge mean deviations thus fill their entire box. The finite evaluations of g are an arbitrary quadratic plus the image of the L∞ ball |g'''|≤6T under finitely many integrals. The latter image is compact by weak-star compactness and the integrable kernels. Extend g''' by zero off [−1,1] along the axis. Together with raw errors this gives a compact symmetric convex nuisance body containing a neighborhood of zero, and a free finite-dimensional subspace. Quotient the readings by that subspace. If the C column vanishes in this quotient, arbitrary targets remain hidden. Otherwise the furthest multiple of the column in the projected body exists. Opposing parameter choices give zero readings with these opposite targets. A supporting hyperplane there, normalized on the column, yields weights with equal loss, since the origin is interior. Expanding the support gives (1). Thus optimal weights exist on any finitely informative subset. This lower bound covers arbitrary estimators and uses only a submodel of the stated surface class. The rest of the proof identifies such weights and exposes which supports can attain equality.

## The core and an explicit bound

Use the functions

    A(h)=1/(1−h²),   B(h)=[1+u(1+h³)]A(h),
    f(h)=(1−h³)A(h)=1+h²/(1+h),   m₀(h)=h/(1+h).
    R* = A(a) + B(b) + T |f(b)−f(a)|.                              (2)

Define D_h(q) by weights A(h)(1±h q)/2 at ±1 and −A(h)(1±q)/2 at ±h. At zero combine the two inner weights. For −1≤q≤1 all moments hold. In particular D_h(0) averages the two possible three-point differences. Its response on |z|³ equals f(h), as does D_h(q).

Take μ=D_a(q_a), ν=D_b(q_b). At T>0 require

    q_a m₀(a) = q_b m₀(b).                                          (3)

At T=0 no balance is necessary. To see sufficiency at T>0, denote the truncated-square contribution of D_h by K_h, so K=K_b−K_a. For 0≤t≤h,

    4K_h(t)=1+q m₀(h)−2t/(1+h)−q t²/(1+h).

For h≤t≤1 it is A(h)(1+h q)(1−t)². Suppose a>b>0. On 0<t≤b the constant cancels and the leading term of 4K is −2t[m₀(a)−m₀(b)]. With common value w in (3), the other term is −w t²(1/b−1/a). Its absolute ratio to the leading term is at most b(1+a)/(2a)<1. Beyond b, K_b/(1−t)² is constant while K_a/(1−t)² is nondecreasing up to a and then constant. If b=0 and a>0, necessarily q_a=0. The ratio starts at equality at 0 and increases strictly for K_a on (0,a). Interchange a,b for the reverse ordering. On negative t reflect both weights, negating q, and use cancellation of moments through degree two. The discrepancy therefore has sign sgn(b−a) sgn t on the two open halves when a≠b. At a=b balanced measures coincide. Integrating against the third derivative of |z|³ proves 6∫|K|=|f(b)−f(a)|. This gives the upper bound (2) on every enlarged pool.

## Simultaneous witness and the exact boundary for extra sites

Let σ=sgn(a−b) and

    g(z)=−1/2+A(a)(1−z²)+σT[ |z|³−1+f(a)(1−z²) ].
    H(t)=A(a)+σT[f(a)−f(t)],   J₀(t)=R*−H(t)=B(b)+σT[f(t)−f(b)].

Here t is a radius. At central sites g=−1/2+(1−t²)H(t). Give both edge rows intercept 1+u−R* with zero slope. The edge value before adjustment is 1/2+u−(1−t²)J₀(t). To put it in the raw box, divide that nominal value by 1+2u t³. The change is achievable as δ(z) z² whenever the nominal value has magnitude ≤1/2+u t³. The two necessary face checks for the construction are

    0 ≤ H(t) ≤ A(t) on central interiors,
    u f(t) ≤ J₀(t) ≤ B(t) on edge interiors.                          (4)

At ±1 check directly. At ±a the central level is +1/2 and at ±b the adjusted edge level is −1/2, with opposite signs at the endpoints. The curve |z|³ has Lipschitz second derivative with constant 6. Bumps as above and sign reversal therefore give feasible opposite worlds at radius R* as long as (4) holds.

When a=b the witness is independent of T and all additional strict interiors of larger radius have slack. Otherwise each extra site of radius t in the indicated row yields one upper bound on T. Divide the following numerator by f(t)−f(h), h=a or b for that row.

| row | a>b | b>a |
|---|---|---|
| central | A(a) | A(t)−A(a) |
| paired edge | B(t)−B(b) | B(b)−u f(t) |

Let T* be the minimum, or infinity with no restrictions. All finite entries exceed 1. Indeed f(t)<3/2, B(b)≥1+u, and A−f=t³/(1−t²) is strictly increasing while B−A is nondecreasing. Thus (4) holds up to T=T*, with strict slack at every extra site when T<T*.

For T>T*, take an extra site giving the minimum. Begin with q_a=q_b=0. Change only the affected D_h(0) toward the triple at the extra coordinate, D_t(sign z), by signed amount λτ for τ>0. Use λ=+1 at an upper face in (4), λ=−1 at a lower face. The new measure is (1−λτ)D_h(0)+λτ D_t(sign z). For small τ the derivative of the box plus transverse cost is exactly the table numerator. For negative edge entry the new inner atom costs (1/2+u t³)A(t) and its associated endpoint change subtracts (1/2+u)A(t), leaving −u f(t) in addition to B(b). The base kernel has strict sign almost everywhere, so dominated convergence differentiates the absolute integral. Pairing with sgn(b−a)|z|³ gives derivative −T[f(t)−f(h)] for the chosen row and sign. The total derivative is strictly negative. This supplies a strictly smaller full-pool contrast and makes T≤T* necessary as well as sufficient for equality to R*. No general closed form above this boundary is asserted.

## Which observations are indispensable?

For T<T*, equality in (1) against the constructed witness requires zero weights at each extra site with strict raw slack, and the stated signs at the remaining contacts. The two sets of three moments force precisely the form D_h(q) with |q|≤1. If T>0 and a≠b, equality of the axial term requires the continuous K to reverse sign at zero because g''' has opposite nonzero signs on the two halves. Thus K(0)=0 forces (3). For a=b, T>0, any K with nonzero integral norm would waste loss. This again imposes (3), sufficient as shown above. At T=0 there is no such constraint.

When a>b, a strictly larger m₀(a) forces |q_a|<1. Four axial readings are necessary. Each edge needs at least three and q_b=1 achieves that cost. Thus ten readings are necessary and sufficient. When b>a both edge rows require four, and q_a=1 allows three central readings, for eleven in total. This reasoning uses T>0. If a=b or T=0, q_a=q_b=1 gives nine. Fewer than nine never suffice since each row needs at least three to satisfy the moments. At a zero radius the two inner weights collapse to a single reading. At T=T* a balanced core plan is still optimal but the minimum-count lower bound may change.

For a=0, b=c>0 and a single extra central point c or −c, T*=1/(1−c). At that boundary a common nine-reading triple attains A(c)+B(c)=R*. Beyond the boundary that same radius stays sharp by monotonicity in T and the unchanged triple. With c↓0 this also shows the universal T≤1 range is sharp across pools. If a required mirror site is absent the formulas can fail. For central {−1,a,1}, a>0 and edge {−1,0,1}, only a nine-point triple remains. Its exact radius is A(a)+B(0)+Ta by the third divided difference. Use g=−1/2+A(a)(1−z²)+T[z³−z+a(1−z²)] with the endpoint nuisance as above to realize it. At a genuine two-sided core with 0<h≤1/4 and a=h, b=0 or the reverse, the best nine-reading cost is A(a)+B(b)+Th. Indeed a triple omitting an endpoint costs more in combined noise and variation in this range. Its unit third moment differs by one instead of h, giving a penalty at least T by testing z³. At the nonzero radius the one-sided triple's noise is 1/[2h(1−h)] rather than 1/[(1−h)(1+h)]. For h≤1/4 the noise ratio (1+h)/(2h)≥5/2 exceeds 1+u(1+h³) for u≤1. Hence with T=h^−2 the best nine-reading cost diverges as 1/h and R* remains bounded. This is not a fixed-T discontinuity.

On symmetric core support, full quadratic least squares separates into three independent row quadratic fits and takes their angular contrast. A four-site row has q=0, a three-site row with nonzero inner node has |q|=1. Therefore on the proposed least-size support it fails (3) when the smaller radius is positive and the two radii differ at T>0. If the smaller radius is zero it ties. Full core OLS has both q=0 and ties. Arbitrary extra columns can affect OLS, with its deterministic loss still given by (1).
