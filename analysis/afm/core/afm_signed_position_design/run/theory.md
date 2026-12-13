# R150 | Signed coordinate information for a crossing measurement

## 1. Conditional input and cost of a message

Adopt the checked R149 observation theorem. In z=x/X, v=y/(mX), X=L_disk/√(1+m²), F=height/(2ε), ε>0, 0<m≤1, observe

    Y_j(z)=F(z,jz)+α_j+β_j z+e_j(z),    |e_j|≤1/2,    j=−1,0,1.

All row affines are unrestricted. The three positions are −1,0,1 on each of rows −1 and 0 and −1,s,1 on row +1, with |s|≤ρ and 0<ρ<1. Only s is uncertain. The target C=F_vv(0,0)/2 is multiplied by 2ε/(mX)² to give half the physical transverse second height derivative. It need not equal a principal curvature. Require C², |F_vv/2−C|≤u|z| in |v|≤|z| of the disk with 0≤u≤1, Lip F_zz(·,0)≤6T and |F_zv(·,0)−d|≤V for some arbitrary constant d. T,V≥0.

Define M_j as the average endpoint reading minus the middle reading, M=M_+, W half the right minus left endpoint difference on row +1 and k=M_−/2−M_0. For any nine heights every s is compatible by a quadratic and row affines. R149 gives the closure of possible targets at fixed s with center c(s) and half-width R(|s|). Write r=|s|, B=T+V−u and

    a(s)=s²/[2(1−s²)],   b(s)=s/[2(1−s²)],
    c(s)=k+M/2+M a(s)+W b(s),
    R(r)=2+u+(1+u)a(r)+u b(r)+Br/2.

The two endpoints are open when Vr>0. All radii below are sharp supremum guarantees using closures. They need not be attained errors. For a single observation use the midpoint of the hull of all compatible intervals. Gaps in this hull do not invalidate the radius but can matter for sign decisions. For uniform performance assume finite |M|≤H, |W|≤D, H,D≥0. The worst half-width for any nonempty preassigned message set S is exactly the supremum over s,t in S of

    J(s,t)=[R(|s|)+R(|t|)+H|a(s)−a(t)|+D|b(s)−b(t)|]/2.            (1)

Indeed, maximize the difference of upper and lower endpoints over the two sites and the common heights. The two contrasts vary independently. Set the plus row to (−W,−M,W) and all other heights to zero. The signs of M and W at their limits can be selected for each pair. The same data admit both positions and the two limiting worlds from R149. Supremums commute, including for unclosed labels. No single corner must maximize all signed pairs. Any point estimator must pay at least half the separation. Unbounded W alone rules out a finite uniform error for any label sharing two different positions.

If only |s| is recorded, the pair ±ρ alone costs R(ρ)+D b(ρ). Arbitrarily fine magnitude bins approach this bound by uniform continuity of J and monotonicity of R(r)+D b(r). When D=0, the pair costs depend only on the magnitudes. Folding any optimal nonnegative code is then optimal for both signs.

## 2. Exact count on a half interval

For 0≤t≤r put

    P(r)=R(r)+H a(r)+D b(r),   Q(t)=R(t)−H a(t)−D b(t),
    L(t)=Q(t)+2D b(t).

Twice the cost is P(r)+Q(t) on a common side or P(r)+L(t) across signs. P increases strictly, since R is strictly increasing for r>0. Fix a closed guarantee λ≥R(ρ). Let N(I) count the least number of unrestricted feasible labels on a nonnegative interval I. Use zero for an empty set and infinity if no finite code exists. A finite cover is equivalent to a partition since deleting overlaps cannot increase cost.

For the suffix [l,ρ] choose t maximizing Q and the largest r with P(r)≤2λ−Q(t). Then r≥t by 2R(t)≤2λ. The entire first interval [l,r] is safe. In any finite cover the label containing t cannot reach beyond r. The other labels must cover (r,ρ]. Taking their closures gives [r,ρ] when r<ρ, since the family is finite and J continuous. Remove the label and repeat. This proves greedy optimality even with disconnected labels. Filling each label's gaps individually does not enter the proof. A stalled iteration before the endpoint precludes finite termination. On an ordered finite grid the same proof removes a prefix up to the last admissible site and advances to its successor.

## 3. Separating the two signs

Let N=N([0,ρ]), let n count the nonnegative tail where R(r)+D b(r)>λ, and let S count both signs on [−ρ,ρ]. A nonempty open-at-left tail has the count of its closure for finite covers. For a grid restrict each set to its sites. The strict inequality assigns equality to the inner part. Then

    N+n ≤ S ≤ 2N.                                                     (2)

The upper bound uses two independent signs. For the lower bound no label can serve both tails. For opposite tail points t≤r the doubled cost is at least P(t)+L(t)>2λ. With a nonempty tail take a tail label having the smallest supremum of magnitude among all tail labels. Reflect if needed to make its outer part positive. Discard the at least n negative-tail labels. Their positive sites can only be inner sites. A lost site t satisfied Q(t)+P(r*)≤2λ, where r* is the chosen smallest supremum, by taking limits in its old label and using L≥Q. Every retained positive member of the chosen label satisfies this inequality too. All lost nonnegative sites fit together with those members since each has magnitude ≤r*. Thus the remaining labels cover the nonnegative half. If n=0 simply restrict the code.

When L is nondecreasing the entire signed inner region fits in one label. For its largest magnitude x the doubled pair bound is at most P(x)+L(x)≤2λ. Cover the two tails separately, so S≤2n+1. Since n≤N≤n+1, the upper choices 2N and 2n+1 give

    S=N+n.                                                           (3)

For D=0 the same equality holds by folding even if L decreases. Both proofs apply to grids. The condition on L matters. At u=T=V=0, H=3, D=1/4, ρ=1/2 and λ=19/8, Q decreases, P(ρ)+Q(0)=2λ, N=1 and n=0. But L(1/16)>Q(0). The pair −1/16,ρ rules out a single label. Two labels suffice. An endpoint-only check of opposite equal magnitudes misses this failure.
## 4. Precision law beyond the proportional family

Write λ=R(ρ)+η. For η>0 a finite code exists by uniform continuity. At η=0 finite retention is equivalent to Q(s)≤Q(ρ) throughout a left neighborhood of ρ. This follows from the last greedy interval, and conversely that neighborhood is safe while the remainder has strict slack. Apply (2) to both signs.

Suppose retention fails. Q is analytic near ρ. In terms of distance t to ρ define

    p(t)=P(ρ)−P(ρ−t)=A t+O(t²),       A=P'(ρ)>0,
    q(t)=Q(ρ−t)−Q(ρ)=c t^j+O(t^(j+1)),   c>0.

For j=1 we have c<A by A−c=2R'(ρ)>0. On a sufficiently short terminal interval of fixed length h, both functions increase. From remaining distance t the greedy distance is

    f_η(t)=p⁻¹(max(0,q(t)−2η)).

This map is well defined there since q(t)<p(t) for t>0. The rest of the half interval takes a bounded number of labels independently of η, by slack, and restricting a code to the terminal interval gives a lower bound. The resulting asymptotics as η decreases to zero are

    N = log(1/η)/log(A/c)+O(1)             if j=1,
    N = log(log(1/η))/log(j)+O(1)          if j≥2.

To see this, use the zero-excess iterations t_i from h. For j=1 they contract geometrically and the O(t_i) corrections to log(t_(i+1)/t_i) are summable. For j≥2 put y_i=−log(t_i). Then y_(i+1)=j y_i+O(1), hence y_i is bounded above and below by positive multiples of j^i for sufficiently small fixed h, by summing the geometric series of bounded errors. Shrink h so f_0 is Lipschitz with constant strictly below one. The inverse p is Lipschitz there, so f_η differs uniformly from f_0 by O(η). Induction gives the same O(η) bound on every iterate. Hitting zero thus requires t_i≤Cη for fixed C. Once t_i≤c'η with sufficiently small positive c', monotonicity and q(t)=O(t) ensure a hit in at most one further step. This proves both rates with bounded additive errors, including equality.

When D>0 is fixed the tail contains a fixed terminal interval for sufficiently small η. Consequently n=N+O(1), and (2) yields S=2N+O(1) without assuming L monotone. For D=0, S=N exactly. The limiting law is pointwise in the model parameters and need not be uniform as D tends to zero. Message counts differ from fixed-length bits, which cost ceil(log₂ S). The limit describes approach to a worst-error guarantee, with unchanged heights.

## 5. Allowed orders and deterministic checks

For 0≤s≤ρ the derivative has the sign of

    Π(s)=2(1−s²)²Q'(s)=B(1−s²)²+(u−D)(1+s²)+2(1+u−H)s.

If Π(ρ)<0 then j=1. If Π(ρ)=0 and Π'(ρ)>0 then j=2. When both vanish,

    D=u+B(1+3ρ²),   1+u−H=Bρ(3+ρ²),   Π''(ρ)=−6B(1−ρ²).

Thus B>0 gives j=3. When the first nonzero derivative has the opposite implication, finite retention holds. The remaining case B=0 at a double zero gives a constant Q. No higher nonconstant contact is possible in this model. The polynomial for L' uses −D in place of D.

All eight controls specify a maximizer of Q and monotonicity on either side, to be checked by a polynomial sign certificate. Rational lower and upper locations bracket the inverse of strictly increasing P, and, where needed, that of R+D b. The farthest admissible step is nondecreasing in its start because the suffix maximum of Q is nonincreasing. Moving the start toward zero and each next boundary inward gives an achievable upper count. Moving the start toward ρ and rounding each boundary up gives a lower count. Stop immediately at the endpoint. At D=0 no tail is needed. At positive D and equality at ρ the tail is empty. Evidence for the exact contact laws is the argument above. The dyadic tests give finite precision certificates only.
