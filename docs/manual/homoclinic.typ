// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Homoclinic orbits, reversibility, unfolding and Lin multi-pulse switching <homoclinic>

Solitary waves and bores of local spatial differential equations are homoclinic and heteroclinic orbits approaching hyperbolic equilibria as $t arrow.r plus.minus oo$. How do projection boundary conditions accelerate truncation convergence exponentially compared with scalar far-field clamping, why do reversible symmetry and Hamiltonian unfolding regularize conservative solitary waves, how do we prove algebraically that the Champneys--Groves fifth-order Korteweg--de Vries wave decays strictly along the strong eigenspace, and how does Lin's method switch systematically from a primary solitary wave onto two-pulse and three-pulse bound states? This chapter proves each of these pillars in full, documents a confirmed fourth-derivative misprint in @Doedel2012, Section 27.3, and verifies the classical `AUTO-07p` benchmarks `rev` and `kdv`, keeping our fourth promise from @overview.

== Asymptotic projection boundary conditions and smooth Schur continuation

Consider a connecting orbit $u(t)$ of $dot(u) = f(u, p)$ linking hyperbolic equilibria $u_- = lim_(t arrow.r -oo) u(t)$ and $u_+ = lim_(t arrow.r +oo) u(t)$ (with $u_- = u_+$ for a homoclinic solitary wave). Let $A_- = f_u (u_-, p)$ and $A_+ = f_u (u_+, p)$ have no eigenvalues on the imaginary axis, with unstable subspace $E^u (u_-)$ of dimension $n_u$ and stable subspace $E^s (u_+)$ of dimension $n_s$. Truncating the real line to $[-T, T]$ and rescaling $tau = (t + T) / (2 T) in [0, 1]$ gives $u'(tau) = 2 T f(u(tau), p)$. Let $Q_u in bb(R)^(d times n_u)$ and $Q_s in bb(R)^(d times n_s)$ be orthonormal bases of $E^u (u_-)$ and $E^s (u_+)$, and let $Q_(u, perp) in bb(R)^(d times (d - n_u))$ and $Q_(s, perp) in bb(R)^(d times (d - n_s))$ span their orthogonal complements (#name("asymptotic_eigenspace")). The projection boundary conditions of @BEYN1990 require the endpoints to lie in the linear asymptotic tangent spaces:

$ Q_(u, perp)^T (u(0) - u_-) = 0, quad Q_(s, perp)^T (u(1) - u_+) = 0. $ <eq-beyn-bc>

#theorem[
  Let $u^*(t)$ be a non-degenerate connecting orbit of $dot(u) = f(u, p)$ approaching hyperbolic equilibria $u_-$ and $u_+$ with spectral gap rates $mu_- = min{"Re"(lambda) : lambda in sigma(A_-), "Re"(lambda) > 0} > 0$ and $mu_+ = min{-"Re"(lambda) : lambda in sigma(A_+), "Re"(lambda) < 0} > 0$, assuming the leading eigenvalues achieving $mu_-$ and $mu_+$ are semisimple (if a leading Jordan block of size $r > 1$ occurs, such as at a Belyakov collision, each exponential rate acquires a polynomial prefactor $T^(r - 1)$, or equivalently $O(exp(-2 (mu_plus.minus - epsilon) T))$ for any $epsilon > 0$). Let $u_T$ solve the truncated problem on $[-T, T]$ with projection boundary conditions @eq-beyn-bc and a transverse phase condition. Then for $T$ sufficiently large:
  + Imposing scalar far-field component clamping (such as setting $d - n_u$ coordinate components of $u(-T) - u_-$ and $d - n_s$ coordinate components of $u(T) - u_+$ to zero rather than aligning with the invariant eigenspaces; clamping the entire state vector $u(-T) = u_-$ would force the constant equilibrium by initial-value uniqueness) commits a first-order tail defect of size $O(exp(-mu_- T) + exp(-mu_+ T))$.
  + Projection boundary conditions @eq-beyn-bc double the exponential decay rate, achieving quadratic tail error
    $ norm(u_T - u^*)_(L^oo) = O(exp(-2 mu_- T) + exp(-2 mu_+ T)). $ <eq-beyn-rate>
  + Along a parameter branch $p_0 arrow.r p_1$, if $Q_"prev"$ is an orthonormal basis of $E^u (p_0)$ and $Q_"raw"$ is any orthonormal basis of $E^u (p_1)$, solving the orthogonal Procrustes problem $min_(W^T W = I) norm(Q_"raw" W - Q_"prev")_F$ via the singular value decomposition $Q_"raw"^T Q_"prev" = U Sigma V^T$ sets $Q_"cont" = Q_"raw" U V^T$, which preserves orthonormality to machine roundoff and varies smoothly without sign jumps whenever the subspace angle stays below $pi / 2$.
] <thm-beyn-projection>

#proof[
  We prove the quadratic tail-error gain directly from the local stable/unstable manifold graph representation (@BEYN1990; @CHAMPNEYS1996; @Champneys2007, pp. 6--10) and establish the Procrustes optimality formula.

  *Step 1 (Quadratic tangency of invariant manifolds).* By the Stable and Unstable Manifold Theorem, near $u_-$ the true nonlinear unstable manifold $W^u (u_-)$ is the graph of a smooth map $phi_u : E^u (u_-) arrow.r (E^u (u_-))^perp$ satisfying $phi_u (0) = 0$ and $D phi_u (0) = 0$. Consequently, any point $u^*(t)$ on $W^u (u_-)$ near $u_-$ decomposes orthogonally as $u^*(t) - u_- = y_u (t) + phi_u (y_u (t))$ with $y_u (t) in E^u (u_-)$ and $norm(phi_u (y_u (t))) = O(norm(y_u (t))^2)$. Because the leading eigenvalues at $u_-$ are semisimple, $u^*(t) - u_- = O(exp(mu_- t))$ as $t arrow.r -oo$; evaluating at $t = -T$ yields $norm(y_u (-T)) = O(exp(-mu_- T))$, and therefore
  $ norm(Q_(u, perp)^T (u^*(-T) - u_-)) = norm(phi_u (y_u (-T))) = O(exp(-2 mu_- T)). $
  By the identical argument on $W^s (u_+)$ at $t = +T$,
  $ norm(Q_(s, perp)^T (u^*(+T) - u_+)) = O(exp(-2 mu_+ T)). $

  *Step 2 (Uniform inverse bound and contrast with unaligned clamping).* Because $u^*$ is non-degenerate and the phase condition is transverse, @BEYN1990 proves that the linearized boundary-value operator on $[-T, T]$ with projection boundary conditions @eq-beyn-bc has a uniformly bounded inverse as $T arrow.r oo$. Applying that uniform bound to the $O(exp(-2 mu_- T) + exp(-2 mu_+ T))$ boundary defect establishes @eq-beyn-rate. In contrast, clamping unaligned coordinate components at $t = plus.minus T$ produces a boundary defect linear in the leading eigenspace coordinates $y_u (-T)$ and $y_s (+T)$, leaving an $O(exp(-mu_- T) + exp(-mu_+ T))$ error (assuming the clamped linear problem itself stays well-posed).

  *Step 3 (Smooth Procrustes Schur continuation).* For any orthogonal matrix $W in O(n_u)$, expand the squared Frobenius distance using $Q_"raw"^T Q_"raw" = Q_"prev"^T Q_"prev" = I$:
  $ norm(Q_"raw" W - Q_"prev")_F^2 = "tr"(W^T Q_"raw"^T Q_"raw" W) + "tr"(Q_"prev"^T Q_"prev") - 2 "tr"(W^T Q_"raw"^T Q_"prev") = 2 n_u - 2 "tr"(W^T U Sigma V^T). $
  Setting $Z = V^T W^T U in O(n_u)$, cyclic invariance of the trace gives $"tr"(W^T U Sigma V^T) = "tr"(Z Sigma) = sum_(i = 1)^(n_u) Z_(i i) sigma_i$. Because every diagonal entry of an orthogonal matrix satisfies $|Z_(i i)| lt.eq.slant 1$ and every singular value satisfies $sigma_i gt.eq.slant 0$, the trace is maximized uniquely (when $sigma_i > 0$, i.e. all principal angles strictly below $pi / 2$) at $Z = I$, which yields $W = U V^T$ and $Q_"cont" = Q_"raw" U V^T$ with $Q_"cont"^T Q_"cont" = V U^T I U V^T = I$.
]

Both #name("asymptotic_eigenspace") and #name("continue_schur_basis") delegate to LAPACK `schur` and `ordschur` in `Float32` and `Float64` and run `WaveOrbits`'s pure-Julia real Schur decomposition with Bartels--Stewart block swapping in `Double64` and `BigFloat`, preserving orthonormality to machine precision across all four types. Moreover, during native Taylor-series `ANM` continuation, individual eigenvectors lose differentiability whenever two eigenvalues collide inside the stable or unstable cluster (such as at the Belyakov transition $P = -2$), whereas the invariant subspace itself remains analytic as long as the spectral gap across the imaginary axis stays open. Writing a basis of the perturbed invariant subspace as $tilde(L)(s) = L + Q X(s)$ in the fixed base real Schur frame $[L, Q]$ (where $A_0^T L = L B$, $A_0^T Q = Q D + L E$, and the spectra of $B$ and $D$ are strictly disjoint), invariance of $"range"(L + Q X(s))$ under $A(s)^T$ reduces to the algebraic Riccati equation
$ C(s) + D(s) X(s) - X(s) (B(s) + E(s) X(s)) = 0, $ <eq-sylvester-lift>
where $B(s) = L^T A(s)^T L$, $E(s) = L^T A(s)^T Q$, $C(s) = Q^T A(s)^T L$, and $D(s) = Q^T A(s)^T Q$ satisfy $C(0) = 0$ and $X(0) = 0$. Comparing degree-$k$ Taylor coefficients in @eq-sylvester-lift determines every series coefficient $X_k$ ($k gt.eq.slant 1$) uniquely from the same nonsingular linear Sylvester operator $X_k mapsto D_0 X_k - X_k B_0$ without ever differentiating individual eigenvectors; the resulting basis $L + Q X(s)$ (whose Gram matrix is $I + X(s)^T X(s)$) is then orthonormalized explicitly at every evaluation, enabling `WaveOrbits` to trace homoclinic branches smoothly right across Belyakov collisions with native `ANM`.

== Reversible half-interval reduction and the Belyakov transition

Many nonlinear water-wave travelling-wave equations are time-reversible under a linear involution $R in bb(R)^(d times d)$ satisfying $R^2 = I$ and $f(R u, p) = -R f(u, p)$ (@Champneys1998; @Doedel2012, Chapter 26, pp. 244--247). A symmetric homoclinic orbit approaching a symmetric equilibrium $u_0 in "Fix"(R)$ satisfies $u(-t) = R u(t)$, so its midpoint $u(0)$ lies in the fixed subspace $"Fix"(R) = {v in bb(R)^d : R v = v}$. For any involution $R^2 = I$ (orthogonal or non-orthogonal), the orthogonal complement of $"Fix"(R)$ equals $ker(R^T + I)$ because $R^T w = -w$ implies $w^T v = w^T R v = (R^T w)^T v = -w^T v = 0$ for every $v in "Fix"(R)$ and $dim ker(R^T + I) = d - dim "Fix"(R)$; #name("anti_fixed_subspace_basis") returns an orthonormal basis of $ker(R^T + I)$ so $Q_"anti"^T u(0) = 0$ enforces $u(0) in "Fix"(R)$ cleanly. Solving strictly on the half-interval $[0, T]$ with $u(0) in "Fix"(R)$ ($d - dim "Fix"(R)$ scalar conditions) and $u(T) - u_0 in E^s (u_0)$ ($d - n_s$ scalar conditions) imposes $(d - dim "Fix"(R)) + (d - n_s)$ conditions on a $d$-dimensional ODE. When $dim "Fix"(R) = n_u$ and $n_u + n_s = d$ (as in every four-dimensional reversible wave equation with $dim "Fix"(R) = n_s = 2$), the count equals $d$ identically: the problem is square and codimension zero with no phase condition and no unfolding parameter.

Consider `AUTO-07p` demo `rev` (@Champneys1998; @Doedel2012, Chapter 26, p. 245):

$ u'''' + P u'' + u - u^3 = 0, $ <eq-auto-rev>

written as the first-order system $u'_1 = u_2$, $u'_2 = u_3$, $u'_3 = u_4$, $u'_4 = -u_1 - P u_3 + u_1^3$, which admits the two classical involutions $R_1 = "diag"(1, -1, 1, -1)$ (even profiles) and $R_2 = "diag"(-1, 1, -1, 1)$ (odd profiles), each with $dim "Fix"(R_i) = 2$.

#theorem[
  At the trivial equilibrium $u = 0$ of @eq-auto-rev, the linearization $A(P)$ has characteristic polynomial
  $ det(lambda I - A(P)) = lambda^4 + P lambda^2 + 1 = 0, $ <eq-rev-char>
  whose spectral regimes are partitioned by two exact codimension-one transitions:
  + At $P = -2$, the four eigenvalues collide in two real double roots $lambda = plus.minus 1$, marking the exact *Belyakov transition* from a real saddle ($P < -2$, four distinct real eigenvalues) to a complex saddle-focus quartet $lambda = plus.minus alpha plus.minus i omega_"tail"$ ($-2 < P < 2$). Both the biquadratic discriminant $P^2 - 4$ and the leading stable-pair splitting discriminant $Delta_"pair" (P) = (lambda_(s, 1) - lambda_(s, 2))^2 = -P - 2$ (reported as `belyakov_stable` by #name("homoclinic_test_functions")) change sign cleanly through zero at $P = -2$.
  + At $P = +2$, the four eigenvalues collide on the imaginary axis in two double purely imaginary roots $lambda = plus.minus i$, marking the reversible *Hamiltonian--Hopf bifurcation* above which the origin is a center ($P > 2$, four purely imaginary eigenvalues).
] <thm-belyakov>

#proof[
  Setting $z = lambda^2$ in @eq-rev-char yields the quadratic equation $z^2 + P z + 1 = 0$, whose roots are
  $ z_(plus.minus) = frac(-P plus.minus sqrt(P^2 - 4), 2). $
  We check the three intervals in order.
  *Regime 1 ($P < -2$).* Here $-P > 2$ and $P^2 - 4 > 0$ with $sqrt(P^2 - 4) < -P$, so both $z_+$ and $z_-$ are strictly positive and distinct. Taking square roots gives four distinct real eigenvalues $plus.minus sqrt(z_+)$ and $plus.minus sqrt(z_-)$ (real saddle), and the stable-pair splitting $(lambda_(s, 1) - lambda_(s, 2))^2 = z_+ + z_- - 2 sqrt(z_+ z_-) = -P - 2 > 0$. At $P = -2$, $z_+ = z_- = +1$, giving double real roots $lambda = plus.minus 1$ and $Delta_"pair" (-2) = 0$ (Belyakov transition).
  *Regime 2 ($-2 < P < 2$).* Here $P^2 - 4 < 0$, so $z_(plus.minus) = (-P plus.minus i sqrt(4 - P^2)) / 2$ lie on the unit circle $|z| = 1$ off the real axis. Taking square roots gives the complex quartet $lambda = plus.minus alpha plus.minus i omega_"tail"$ with
  $ alpha = frac(sqrt(2 - P), 2) > 0, quad omega_"tail" = frac(sqrt(2 + P), 2) > 0, $
  confirmed by $(alpha + i omega_"tail")^2 = (alpha^2 - omega_"tail"^2) + 2 i alpha omega_"tail" = (-P + i sqrt(4 - P^2)) / 2 = z_+$, and $(lambda_(s, 1) - lambda_(s, 2))^2 = (2 i omega_"tail")^2 = -4 omega_"tail"^2 = -P - 2 < 0$.
  *Regime 3 ($P > 2$).* Here $-P < -2$ and $sqrt(P^2 - 4) < P$, so both $z_+$ and $z_-$ are strictly negative, giving four purely imaginary eigenvalues $plus.minus i sqrt(-z_(plus.minus))$. At $P = +2$, $z_+ = z_- = -1$, giving double imaginary roots $lambda = plus.minus i$ (Hamiltonian--Hopf bifurcation).
]

Tracing the `R1` solitary-wave branch of @eq-auto-rev across the transition locates the exact Belyakov zero of #name("homoclinic_test_functions") (`belyakov_stable`) at $P = #number("revBelyakovP")$ while the odd `R2` family is tracked on the saddle-focus side (ending at $P = -1.4$ as its two peaks drift outward per @Doedel2012, PDF pp. 246--247), as displayed in @fig-homoclinic_rev_kdv.

== Exact algebraic proof of strong-tail decay in Champneys--Groves and a verified AUTO erratum

A second classical water-wave benchmark is the fifth-order Korteweg--de Vries travelling-wave equation of @Champneys1997, pp. 1--10, and @Doedel2012, Section 27.3, p. 258 (`AUTO` demo `kdv`), governing capillary--gravity solitary waves near Bond number $1 / 3$:

$ frac(2, 15) r'''' - b r'' + a r + frac(3, 2) r^2 - frac(1, 2) (r')^2 + (r r')' = 0. $ <eq-cg-kdv>

The fourth-order model @eq-cg-kdv is Hamiltonian with spatial energy $cal(H)$ and admits an explicit closed-form solitary wave along the parameter parabola $a = (3 / 5) (2 b + 1) (b - 2)$. The next theorem proves purely algebraically that for every $b > 2$ this explicit wave decays strictly along the *strong* (non-leading) real eigenspace of the origin (a codimension-one orbit-flip configuration; an orbit-flip *bifurcation* occurs when a one-parameter family crosses this curve transversely so the slow leading tail coefficient changes sign, as analyzed in @Champneys1997, pp. 17--20).

#theorem[
  Along the parameter curve $a = (3 / 5) (2 b + 1) (b - 2)$ with $b > -1 / 2$, let $k = sqrt(3 (2 b + 1)) / 2 > 0$ and $A = 3 (b + 1 / 2) = 2 k^2$. Then:
  + The explicit pulse
    $ r(t) = A sech^2 (k t) = 3 (b + frac(1, 2)) sech^2 (frac(sqrt(3 (2 b + 1)), 2) t) $ <eq-cg-exact>
    solves the fourth-order differential relation @eq-cg-kdv identically for all $t in bb(R)$.
  + Linearizing @eq-cg-kdv at the trivial equilibrium $r = 0$ on $a = (3 / 5) (2 b + 1) (b - 2)$ factors exactly over the reals as
    $ frac(2, 15) mu^4 - b mu^2 + a = frac(2, 15) (mu^2 - 3 (2 b + 1)) (mu^2 - frac(3, 2) (b - 2)) = 0. $ <eq-cg-factor>
  + Consequently, for every $b > 2$, all four eigenvalues of $r = 0$ are strictly real with strong decay rate $mu_"fast" = sqrt(3 (2 b + 1)) = 2 k$ and leading (slow) decay rate $mu_"slow" = sqrt((3 / 2) (b - 2)) < mu_"fast"$. Because $r(t) tilde 4 A exp(-2 k |t|) = 4 A exp(-mu_"fast" |t|)$ as $|t| arrow.r oo$, the solitary wave @eq-cg-exact approaches $r = 0$ strictly along the strong non-leading eigenvector $E^(s s) (0)$ as $t arrow.r +oo$ (and $E^(u u) (0)$ as $t arrow.r -oo$), with vanishing leading slow-tail component for all $b > 2$.
] <thm-cg-orbit-flip>

#proof[
  Set $s = sech^2 (k t)$ so that $r = A s$ with $A = 2 k^2$. We compute every term of @eq-cg-kdv explicitly as a polynomial in $s$.

  *Step 1 (Derivatives of $s = sech^2 (k t)$).* Using $(sech u)' = -sech u tanh u$, $(tanh u)' = sech^2 u$, and $tanh^2 u = 1 - s$, repeated differentiation gives
  $ s' = -2 k s tanh(k t), quad (s')^2 = 4 k^2 s^2 (1 - s) = 4 k^2 (s^2 - s^3), $
  $ s'' = 4 k^2 s - 6 k^2 s^2, quad s'''' = 16 k^4 s - 120 k^4 s^2 + 120 k^4 s^3. $
  Moreover, expanding $(r r')' = (r')^2 + r r''$ yields
  $ -frac(1, 2) (r')^2 + (r r')' = frac(1, 2) (r')^2 + r r'' = A^2 (2 k^2 (s^2 - s^3) + 4 k^2 s^2 - 6 k^2 s^3) = A^2 k^2 (6 s^2 - 8 s^3). $

  *Step 2 (Exact cancellation of $s^3$, $s^2$, and $s$).* Substitute $r = A s$ and $A = 2 k^2$ (so $k^2 = (3 / 4) (2 b + 1)$ and $A = (3 / 2) (2 b + 1)$) into the left-hand side of @eq-cg-kdv and collect powers of $s$:
  - Coefficient of $s^3$: $(2 / 15) (120 k^4 A) - 8 A^2 k^2 = 16 k^4 A - 8 (2 k^2) k^2 A = 16 k^4 A - 16 k^4 A = 0$.
  - Coefficient of $s^2$: $(2 / 15) (-120 k^4 A) - b (-6 k^2 A) + (3 / 2) A^2 + 6 A^2 k^2 = A (-16 k^4 + 6 b k^2 + 3 k^2 + 12 k^4) = A k^2 (6 b + 3 - 4 k^2)$. Because $4 k^2 = 3 (2 b + 1) = 6 b + 3$, this coefficient vanishes identically.
  - Coefficient of $s^1$: $(2 / 15) (16 k^4 A) - b (4 k^2 A) + a A = A ((32 / 15) k^4 - 4 b k^2 + a)$. Substituting $k^2 = (3 / 4) (2 b + 1)$ yields
  $ frac(32, 15) dot frac(9, 16) (2 b + 1)^2 - 3 b (2 b + 1) + a = (2 b + 1) (frac(6, 5) (2 b + 1) - 3 b) + a = (2 b + 1) (frac(6 - 3 b, 5)) + a = -frac(3, 5) (2 b + 1) (b - 2) + a = 0. $
  Expanding the factor $(6 / 5) (2 b + 1) - 3 b = (12 b + 6 - 15 b) / 5 = -(3 / 5) (b - 2)$ confirms that all three powers of $s$ vanish identically, so @eq-cg-exact solves @eq-cg-kdv for all $t in bb(R)$.

  *Step 3 (Exact factorization and strong-decay inequality).* Expanding the right-hand side of @eq-cg-factor gives
  $ frac(2, 15) (mu^4 - (3 (2 b + 1) + frac(3, 2) (b - 2)) mu^2 + frac(9, 2) (2 b + 1) (b - 2)) = frac(2, 15) mu^4 - frac(2, 15) (frac(15, 2) b) mu^2 + frac(3, 5) (2 b + 1) (b - 2) = frac(2, 15) mu^4 - b mu^2 + a, $
  confirming @eq-cg-factor identically. For $b > 2$, both squared roots are strictly positive, and their difference is
  $ mu_"fast"^2 - mu_"slow"^2 = 3 (2 b + 1) - frac(3, 2) (b - 2) = frac(9, 2) b + 6 > 0, $
  so $mu_"fast" = sqrt(3 (2 b + 1)) = 2 k > mu_"slow" > 0$. Since $sech^2 (k t) = 4 e^(-2 k |t|) / (1 + e^(-2 k |t|))^2 = 4 e^(-mu_"fast" |t|) + O(e^(-2 mu_"fast" |t|))$, the solution decays purely at the non-leading rate $mu_"fast"$ with zero component along the leading slow eigenvectors $plus.minus mu_"slow"$.
]

#remark[
  *Verified erratum in @Doedel2012, Section 27.3, printed p. 258 (PDF p. 259).* When quoting the parent fifth-order Korteweg--de Vries partial differential equation behind `AUTO` demo `kdv`, printed p. 258 of @Doedel2012 misprints the fifth-order dispersive derivative as $r_(x x x x)$ instead of $r_(x x x x x)$ and places $= 0$ inside the subscript of $r_(x x x = 0)$. Starting from the true time-dependent parent PDE $r_t + (2 / 15) r_(x x x x x) - b r_(x x x) + 3 r r_x + r r_(x x x) + 2 r_x r_(x x) = 0$ (@Champneys1997, Eq. (1.1), p. 2), substituting the travelling-wave ansatz $r(x + a t)$ (matching @Doedel2012, PDF p. 259, which replaces $r_t$ by $+a r'$) and integrating once with zero decay at infinity recovers @eq-cg-kdv cleanly, matching `AUTO`'s own Fortran source `kdv.f`.
] <rem-doedel-erratum>

Solving @eq-cg-kdv with `HamiltonianUnfolding` in `WaveOrbits` (without enforcing symmetry) matches @eq-cg-exact to #number("kdvOrbitFlipErr") with unfolding residual $|lambda| = #number("kdvOrbitFlipUnfold")$.

== Bounded adjoints, degeneracy monitors and Lin's multi-pulse switching

Along a non-degenerate homoclinic orbit $u(t)$ of $dot(u) = f(u, p)$ in $bb(R)^d$, at each point $u(t)$ the tangent sum $T_(u(t)) W^u (u_0) + T_(u(t)) W^s (u_0)$ has codimension one in $bb(R)^d$ (in a generic codimension-one homoclinic) or is orthogonal to $nabla cal(H)(u(t))$ in a Hamiltonian system. On the infinite line, its unique normalized orthogonal complement (up to sign $plus.minus 1$) is the bounded solution $psi(t)$ of the adjoint variational equation $dot(psi) = -f_u (u(t), p)^T psi$ (@CHAMPNEYS1994; @CHAMPNEYS1996; @Sandstede1997). On a finite truncated interval $[-T, T]$, the true infinite-line adjoint has an $O(e^(-mu T))$ endpoint projection defect against $Q_u (u_0)$ and $Q_s (u_0)$; accordingly, #name("bounded_adjoint_solution") solves the regularized finite-domain boundary-value problem

$ dot(psi)(t) &= -f_u (u(t), p)^T psi(t) + alpha f(u(t), p), \ Q_u (u_0)^T psi(-T) &= 0, quad Q_s (u_0)^T psi(+T) = 0, quad norm(psi)_(L^2) = 1, $ <eq-bounded-adjoint>

where the scalar slack $alpha = O(e^(-mu T))$ absorbs the finite-domain truncation defect and an explicit canonical sign pin selects one representative from $plus.minus psi$. From the equilibrium linearization $A = f_u (u_-, p)$ (ordering unstable eigenvalues $lambda_(u, 1), lambda_(u, 2), dots$ by increasing real part and stable eigenvalues $lambda_(s, 1), lambda_(s, 2), dots$ by decreasing real part) together with the orbit endpoints and bounded adjoint $psi$, the routine #name("homoclinic_test_functions") evaluates the eight classical codimension-two degeneracy monitors of @CHAMPNEYS1994, @Sandstede1997, and @Doedel2012, Chapters 20--21: the neutral-saddle sum $"Re"(lambda_(u, 1)) + "Re"(lambda_(s, 1))$ (`neutral_saddle`), the leading pair discriminants $"Re"((lambda_(u, 1) - lambda_(u, 2))^2)$ and $"Re"((lambda_(s, 1) - lambda_(s, 2))^2)$ (`belyakov_unstable`, `belyakov_stable`), the equilibrium saddle-node distance $min_(lambda in sigma(A)) |lambda|$ (`saddle_node`), the normalized dual-eigenvector tail projections $chevron.l q_(u, 1), u(-T) - u_- chevron.r / norm(u(-T) - u_-)$ and $chevron.l q_(s, 1), u(T) - u_+ chevron.r / norm(u(T) - u_+)$ (`orbit_flip_unstable`, `orbit_flip_stable`, where $A^T q = lambda q$ for real leading roots or the 2-D dual Schur projection norm for complex pairs), and the corresponding adjoint tail projections for $-A^T$ onto $psi(-T)$ and $psi(T)$ (`inclination_flip_unstable`, `inclination_flip_stable`).

#theorem[
  Every smooth solution $psi(t)$ of the exact adjoint differential equation $dot(psi) = -f_u (u(t), p)^T psi$ along an autonomous trajectory $dot(u) = f(u, p)$ satisfies the exact conservation identity $d / d t chevron.l psi(t), f(u(t), p) chevron.r = 0$. In particular, if $u(t)$ is a connecting orbit approaching $u_0$ with $f(u_0, p) = 0$ and $psi(t)$ is bounded as $|t| arrow.r oo$, then $psi(t)$ is strictly orthogonal to the vector field everywhere along the orbit:
  $ chevron.l psi(t), f(u(t), p) chevron.r = 0, quad forall t in bb(R). $ <eq-adjoint-orth>
] <thm-bounded-adjoint>

#proof[
  Differentiate the inner product $chevron.l psi(t), f(u(t), p) chevron.r$ using the product rule, $dot(psi) = -f_u^T psi$, and $(d / d t) f(u(t), p) = f_u (u(t), p) dot(u)(t) = f_u (u(t), p) f(u(t), p)$:
  $ frac(d, d t) chevron.l psi(t), f(u(t), p) chevron.r = chevron.l dot(psi), f chevron.r + chevron.l psi, f_u f chevron.r = -chevron.l f_u^T psi, f chevron.r + chevron.l psi, f_u f chevron.r = 0. $
  Thus $chevron.l psi(t), f(u(t), p) chevron.r = C$ is constant for all $t in bb(R)$. Because $psi(t)$ stays bounded while $u(t) arrow.r u_0$ and $f(u_0, p) = 0$ as $t arrow.r +oo$, taking the limit $t arrow.r +oo$ gives $|C| = lim_(t arrow.r +oo) |chevron.l psi(t), f(u(t), p) chevron.r| lt.eq.slant (sup_t norm(psi(t))) lim_(t arrow.r +oo) norm(f(u(t), p)) = 0$, proving @eq-adjoint-orth identically.
]

Near a saddle-focus equilibrium or an orbit flip, an $N$-pulse solitary wave stays close to $N$ translated copies of the primary homoclinic orbit separated by finite return times $T_1, dots, T_(N - 1)$ near $u_0$. Following @Lin1990, @OLDEMAN2003, @Champneys2007, and @Doedel2012, Chapter 27, pp. 252--261, anchor a codimension-one Poincaré section $Sigma = {u in bb(R)^d : chevron.l u - u_star, n_star chevron.r = 0}$ with unit normal $n_star = f(u_star, p) / norm(f(u_star, p))$ at an interior point $u_star = u(tau_star)$ on the primary pulse, and define the unit Lin vector $Z = psi(tau_star) / norm(psi(tau_star))$ projected into $T_(u_star) Sigma$ from #name("bounded_adjoint_solution").

#theorem[
  Split an $N$-pulse homoclinic candidate into $N + 1$ coupled segments $u^((1)), dots, u^((N + 1))$ (outer segments $u^((1))$ and $u^((N + 1))$ approaching $u_0$, and $N - 1$ inner turnaround segments of physical return times $T_1, dots, T_(N - 1)$) meeting inside the Poincaré section $Sigma$ at each pulse junction $j = 1, dots, N$ with a one-dimensional signed jump along the normalized adjoint Lin vector $Z$:
  $ u^((j + 1)) (0) - u^((j)) (1) = xi_j Z, quad chevron.l u^((j)) (1) - u_star, n_star chevron.r = 0. $ <eq-lin-jump>
  Under the non-degeneracy hypotheses of @Lin1990 (one-dimensional bounded adjoint kernel spanned by $psi$ and exponential dichotomy on the outer tails), $Z$ lies inside $T_(u_star) Sigma = n_star^perp$ and complements $E_0 = (T_(u_star) W^u + T_(u_star) W^s) inter T_(u_star) Sigma$. Consequently, for sufficiently large return times $(T_1, dots, T_(N - 1))$, Lyapunov--Schmidt reduction yields a unique smooth family of piecewise-smooth trajectories with signed *Lin gaps* $xi_j (T_1, dots, T_(N - 1), p)$ ($j = 1, dots, N$). Whenever all $N$ exact gaps vanish simultaneously ($xi_1 = dots.c = xi_N = 0$; in a reversible or Hamiltonian system the final gap closes automatically by symmetry or energy once the first $N - 1$ gaps close), the exact concatenated trajectory is globally $C^1$ and forms a genuine $N$-pulse homoclinic solitary wave. In a four-dimensional saddle-focus Hamiltonian system with non-degenerate primary pulse and tail eigenvalues $plus.minus alpha plus.minus i omega_"tail"$, the leading two-pulse gap oscillates at frequency $omega_"tail"$ with envelope $exp(-alpha T_1)$, producing infinite families of bound states labelled $2(1), 2(2), dots$ and $3(1,1), dots$ (@Buffoni1996, pp. 18--25; @Sandstede1997; @Champneys2007) whose consecutive return times approach spacing $Delta T_1 approx pi / omega_"tail"$.
] <thm-lin-gap>

#proof[
  At the section anchor $u_star$ with transverse unit normal $n_star = f(u_star, p) / norm(f(u_star, p))$, @thm-bounded-adjoint guarantees $chevron.l Z, n_star chevron.r = 0$, so the line $bb(R) Z$ lies strictly inside the hyperplane $T_(u_star) Sigma$. By construction of the bounded adjoint, any tangent vector $v$ extending to a bounded solution on $(-oo, 0]$ satisfies $chevron.l psi(tau_star), v chevron.r = 0$ (integrating $d / d t chevron.l psi, v chevron.r = 0$ from $-oo$ to $tau_star$), and likewise for bounded solutions on $[0, oo)$. Therefore $Z$ is orthogonal to $E_0 = (T_(u_star) W^u + T_(u_star) W^s) inter T_(u_star) Sigma$, yielding the direct sum decomposition $T_(u_star) Sigma = E_0 plus.o bb(R) Z$. Under the uniform exponential-dichotomy contraction bounds of @Lin1990, the Lyapunov--Schmidt operator on the $(N + 1)$-segment problem has a uniformly bounded inverse for large $(T_1, dots, T_(N - 1))$, determining the $E_0$ coordinates uniquely as smooth functions of $(T_1, dots, T_(N - 1), p)$ and leaving one scalar signed gap $xi_j$ along $Z$ at each junction $j = 1, dots, N$. When $xi_j = 0$ for every $j$, @eq-lin-jump yields $u^((j + 1)) (0) = u^((j)) (1)$; on the continuous ODE $dot(u) = f(u, p)$, matching states automatically match all time derivatives, proving global $C^1$ smoothness (on a discrete Gauss collocation mesh, junction matching enforces $C^0$ continuity while physical derivative jumps across junctions decay at the polynomial rate $O(h^(m + 1))$, and #name("switch_multipulse") independently checks the full joined collocation residual before reporting convergence). Finally, across a non-degenerate saddle-focus equilibrium with tail eigenvalues $plus.minus alpha plus.minus i omega_"tail"$, the leading linear transition across return time $T_1$ rotates the asymptotic tail vector by angle $omega_"tail" T_1$ while damping by $exp(-alpha T_1)$ (@Sandstede1997; @Champneys2007), spacing consecutive gap zeros by $Delta T_1 approx pi / omega_"tail"$.
]

To verify Lin multi-pulse switching on a classical saddle-focus water-wave model, consider the quadratic fourth-order dispersive wave equation $u'''' + P u'' + u - u^2 = 0$ at $P = 1$ (differing from the cubic `AUTO` `rev` system @eq-auto-rev in its quadratic nonlinearity, studied by @Buffoni1996, pp. 18--25). Calling #name("LinMultiPulseProblem"), #name("lin_gap_problem"), and #name("switch_multipulse") at $P = 1$ closes the largest signed Lin gap $max_j |xi_j|$ to #number("linGapResidual") at converged two-pulse separations #number("linTwoPulseSep1") (`2(1)`) and #number("linTwoPulseSep2") (`2(2)`) and three-pulse separation #number("linThreePulseSep") (`3(1,1)`), while independently checking the full joined collocation residual across all $N + 1$ segments in @tab-multipulse and @fig-homoclinic_rev_kdv.

#drawing("homoclinic_rev_kdv", placement: none, width: 100%, caption: [Top left: `AUTO` demo `rev` ($u'''' + P u'' + u - u^3 = 0$) reversible $R_1$ branch crossing the exact Belyakov transition at $P = #number("revBelyakovP")$ alongside the odd $R_2$ branch started at $P = 1.0$ and continued leftward on the saddle-focus side down to $P = -1.4$. Top right: Champneys--Groves fifth-order Korteweg--de Vries strong-tail solitary wave @eq-cg-exact at $b = 3$, $a = 4.2$. Bottom left: oscillatory Lin gap function $xi_1 (T_1)$ for $u'''' + P u'' + u - u^2 = 0$ at $P = 1$, with shaded bands highlighting sign-change brackets around the quantized two-pulse bound states. Bottom right: bounded adjoint norm $norm(psi(x))$ along the fifth-order solitary wave.]) <fig-homoclinic_rev_kdv>

#figure(numbers-table("multipulse_table"), kind: table, caption: [Converged multi-pulse bound states of $u'''' + u'' + u - u^2 = 0$ at $P = 1$: pulse counts, return times, initial open Lin gaps $|xi|$, and full joined collocation residuals across all $N + 1$ segments.]) <tab-multipulse>
