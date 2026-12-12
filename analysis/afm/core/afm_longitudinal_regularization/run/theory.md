# R143 | Derivations to test independently

## Class and necessity

Read (x,sx) on three given straight traces with s=−m,0,m. The projections satisfy |x|≤X=L/√(1+m²) on the edges and |x|≤L on the central axis. The model, raw units and restrictions are in protocol.md. Both M and G have height per lateral length cubed as their units. A target interval half-width has height per lateral length squared as its unit.

A row with fewer than three distinct positions on a single pass yields no quadratic information after its arbitrary affine term is fitted. A product of two linear forms vanishing on two effective directions has c=1 and both regularity costs zero. Thus at least three effective rows each with three distinct positions are required, even if repeated passes are allowed. At nine, the raw quadratic system has independent columns x², xy, y² and six row terms. Its contrast for c is unique. For a triple U=(a,b,c₀), with a<b<c₀, write λ_j(U)=1/Π_{k≠j}(x_j−x_k). The edge weights are λ/(2m²) on each edge triple, the axial weights −λ/m² on the axial triple. They follow by applying row second differences and then the angular second difference. The complete quadratic fit, including global affine terms through their row span, gives that same result.

If edge triples differ, some nonzero x occurs on just one edge. Multiply y by the cardinal polynomial in x on the union of abscissae, normalized to isolate that reading. Its value on the axis is zero. Subtract this impulse from its quadratic and row fit. The remaining nonzero c equals the corresponding raw weight. Divide by this coefficient, then scale without limit. All readings remain zero and both variation costs are zero. This proves necessity for arbitrary estimators. Matching the two edge triples cancels the free y-linear term pointwise. An axial move alone no longer has this obstruction.

## Radius for arbitrary triples

Let E be the common edge triple and J the axial triple. For a triple U define its span u=(c₀−a)/2, skew e=(b−(a+c₀)/2)/u and C(U)=Σ |λ_j(U)| |x_j|³. Its probability density P_U is twice the triangle Peano kernel of the second divided difference. For a<t<b the density is 2(t−a)/[(c₀−a)(b−a)], for b<t<c₀ it is 2(c₀−t)/[(c₀−a)(c₀−b)]. It vanishes elsewhere. Then Σ λ_j g(x_j)=∫g'' dP_U/2. This follows by substituting the integrated second derivative and eliminating the constant and slope. Denote the CDF by F_U. Define
    A = 2ε/m²,   D = G/(6m²),   W = ∫ |F_E−F_J| dt.
Write u,e for E and v,f for J. The proposed sharp half-width is
    R(E,J) = A/[u²(1−e²)] + A/[v²(1−f²)] + M C(E) + 3D W.      (1)

The first terms are the box support since ||λ||₁=2/[(b−a)(c₀−b)]. At each common edge x, the average of the two heights is g(x)+m²x²(c+δ), |δ|≤M|x|, by integrating H_yy along the transverse segment. The central row samples g only. Integrating the Peano difference by parts gives −∫g'''(F_E−F_J)/(2m²), bounded by G W/(2m²). This is also the one-dimensional transport formula. It uses the common g rather than a sum of separate absolute remainders.

All four terms can be saturated together. Set g'''=G sign(F_E−F_J) almost everywhere and integrate three times, giving C² with a Lipschitz second derivative. Choose δ(x_j)=−M|x_j| sign λ_j(E), extended by disjoint C² bumps at nonzero sites as in R142 times −M|x| sign λ_j. Add δ(x)y². These two perturbations contribute the negatives of the two bias terms to the contrast and leave c zero. Fit the remaining nine coefficients (quadratic and row terms) to ε sign(w) minus those perturbations. This shifts g'' by a constant and H_yy/2 and c equally. The resulting surface has c=R and all pre-error readings exactly at their allowed faces. Opposite box errors and simultaneous sign reversal give zero data with both endpoints. Any nine data values translate these worlds through the same nonsingular quadratic fit. Hence the entire interval centered at the raw contrast is attainable on every such layout by convexity. Arbitrary nonlinear estimates cannot improve its worst-case radius.

## Reduction of all nine-site layouts, including skew and translation

For P_U the mean absolute distance from its own median equals
    u [1+(√(1+|e|)−1)²]/3.
Reflect so e≥0. The median is a+u√(1+e). Integrate the left CDF up to it, twice, and add the mean minus the median. This proves the formula. Since |x|³ has second derivative 6|x|, C(E)≥3 E_{P_E}|x|≥u. Testing the CDF difference against the derivative of distance to the edge median gives
    3W ≥ v−u[1+(√(1+|e|)−1)²] ≥ v−u−u e²/4.
Use the symmetric edge half-span u and axial half-span b*=max(u,min(v,u+3W)). These fit the disk. The variation costs of this pair are at most the originals because symmetric triangles are dilates of one law with mean absolute value 1/3 at unit span, giving 3W_sym=b*−u. If b*<v the increase in axial noise compared to A/v² is at most 2A(v−b*)/u³≤A e²/(2u²). If b*≥v there is no increase. Removing edge skew saves at least A e²/u². Thus a symmetric pair is always at least as good. A useful rational check replaces b* by max(u,v−u e²/4), which obeys the same bounds. Equality need not imply a unique geometry.

## Closed optimal spans

For symmetric spans p on the two edges and q on the axis, choose 0<p≤X, p≤q≤L. The cost becomes
    A/p² + A/q² + M p + D(q−p).                              (2)
A shorter axial span than the edge can only worsen both noise and mismatch. Let S=2A/X³ and d=min(D,max(S,M/2)). Minimize the separable lower bound obtained with d instead of D. Its solution is
    p=X if M−d≤S, otherwise p=(2A/(M−d))^(1/3),
    q=L if d≤2A/L³, otherwise q=(2A/d)^(1/3).
Each coordinate cost is strictly convex. If d≤S then q≥X. If d>S then M≥2d and hence p≤q. Whenever d<D either d=S with M≤2S giving p=q=X, or d=M/2>S giving p=q<X. Thus (D−d)(q−p)=0 and the lower bound equals (2) at the solution. This includes zero constants without division by zero. Equal physical spans mean p=X,q=L. The optimized matched control minimizes 2A/t²+M t on (0,X]. Removing the g'' restriction permits an unlimited quartic at equal physical lengths as in R142. Zero G forces g quadratic but leaves the transverse and mixed components unrestricted.

## Delimiting the claim for additional readings on the three fixed traces

Write η=M−d, β=A/p²+η p, α=A/q²+d q and R=α+β. Use r=|x|. If β≥0 define
    F(r)=αr²−d r³ for r≤q,   E(r)=βr²−η r³ for r≤p.
They range from 0 to A by the cap conditions. For a span l strictly inside its cap the associated rate is 2A/l³ and its cubic equals A P(r/l) with P(z)=3z²−2z³. Continue past that span by reflecting the cubic at one and periodically repeating with period two. This is C² since the first derivative vanishes at both endpoints. F(|x|) has second derivative Lipschitz with bound 6d even through the origin and junctions. Put g(x)=−m²F(r). For p=X use k(r)=R−Mr on the whole disk. For p<X put k=(F+E)/r² with k(0)=R. In the latter case d,η≥0. A reflected cubic never falls below its original continuation (on [1,2] the difference is 4(z−1)³ and thereafter the original is negative) and never exceeds 3z². Therefore R−Mr≤k≤R in the sector. Near zero k=R−Mr in both cases.

Use H=g(x)+R y²+(k(r)−R)y² χ(y/x) with the last term zero for x=0. Choose a smooth cutoff one on |y/x|≤m and zero for |y/x|≥2m. The correction near the origin is homogeneous of degree three and smooth in angle, hence C² with zero Hessian there. At x=0,y≠0 it vanishes locally. On the measured rows the surface equals −m²F and +m²E, respectively. Intercepts +ε on the axis and −ε on the edges put every point in the box. Reversing the signs gives the opposite endpoint for the same zero data. This applies to any sampling density on the specified three directions only.

If β<0 and q>p then p=X, d=D and η<0. The previous construction fails near zero. Move the edge zero-site readings into symmetric pairs ±t, using four sites per edge and three on the axis. Let B(r) be the mean of the four edge readings at ±r and J(r) the central-row mean at ±r. Take
    [(B(p)−B(t))/(p²−t²) − (J(q)−J(0))/q²] / m².
For 0<t≤q−p<p the absolute-coordinate law for the first second difference has survival 1−2r/(p+t) up to t and (p−r)²/(p²−t²) from t to p. It is stochastically smaller than the axial survival (1−r/q)² up to q. Check the first interval by expansion and the second by the decreasing ratio (p−r)/(q−r). Its mean is (p³−t³)/[3(p²−t²)]. The resulting worst error bound is
    A/(p²−t²)+A/q²+M(p³+t³)/(p²−t²)+D[q−(p³−t³)/(p²−t²)].
Subtracting (2) gives t²[β+(M+D)t]/(p²−t²). With t=min((q−p)/2,−β/[2(M+D)]) this is strictly negative. This proves that the nine-site saturation statement cannot be universal. It does not give the optimum at eleven. When β<0 and p=q the extrapolation is left open. No claims are made for other slope sets or unknown locations.
