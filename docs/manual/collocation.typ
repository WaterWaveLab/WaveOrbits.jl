// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Adaptive Gauss--Legendre collocation and Floquet multipliers <collocation>

General two-point boundary-value problems, stiff relaxation cycles, and sharp boundary layers rarely match a single global basis, so piecewise polynomial collocation at the zeros of the Legendre polynomials provides the workhorse engine of `WaveOrbits`. Why does enforcing a differential equation at $m$ interior Gaussian points per subinterval yield $O(h^(2 m))$ accuracy at every mesh breakpoint and for the unknown period $T$, how does local stage condensation keep the linear algebra $O(M)$ rather than $O(M^3)$, and how do we extract Floquet multipliers of stiff cycles without overflowing the monodromy matrix? This chapter answers all three questions with full proofs, keeping our first promise from @overview.

== Piecewise polynomials and superconvergence at Gaussian points

Consider a smooth autonomous or non-autonomous first-order differential equation scaled onto the unit interval $tau in [0, 1]$,

$ u'(tau) = T f(u(tau), p, tau), quad tau in [0, 1], quad b(u(0), u(1), T, p) = 0, quad integral_0^1 g(u(tau), tau, p) d tau = 0, $ <eq-bvp-unit>

where $u : [0, 1] arrow.r bb(R)^d$ is the state trajectory, $T > 0$ is the physical period or domain length, $p in bb(R)$ is the continuation parameter, $b$ collects endpoint boundary or periodicity conditions, and $g$ collects optional phase or integral constraints (omitting explicit $tau$ in $f$ for autonomous systems). Partition $[0, 1]$ by $M$ subintervals with breakpoints $0 = tau_0 < tau_1 < dots.c < tau_M = 1$ and widths $h_j = tau_j - tau_(j-1)$, setting $h = max_(1 lt.eq.slant j lt.eq.slant M) h_j$. On each subinterval $[tau_(j-1), tau_j]$, the discrete trajectory $u_h$ is a vector polynomial of degree $m$ represented in the Lagrange basis at $m + 1$ local base nodes $0 = sigma_0 < sigma_1 < dots.c < sigma_m = 1$ (defaulting to the well-conditioned Gauss--Lobatto nodes with barycentric interpolation and differentiation matrices following @Berrut2004, Section 3, constructed in arbitrary precision by #name("gauss_lobatto") and #name("collocation_matrices")). Sharing the endpoint nodal values $U_(j, 0) = U_(j-1, m)$ enforces global continuity $u_h in C([0, 1], bb(R)^d)$ identically.

The discrete equations enforce @eq-bvp-unit exactly at the $m$ shifted Gauss--Legendre collocation points $tau_(j, k) = tau_(j-1) + h_j c_k$ ($k = 1, dots, m$), where $0 < c_1 < dots.c < c_m < 1$ are the roots of the shifted Legendre polynomial $P_m (2 c - 1)$ computed by #name("gauss_legendre"):

$ u'_h (tau_(j, k)) = T f(u_h (tau_(j, k)), p, tau_(j, k)), quad j = 1, dots, M, quad k = 1, dots, m. $ <eq-colloc-stage>

Because $u_h$ is piecewise of degree $m$, its global interpolation error on smooth solutions is $O(h^(m + 1))$. At the mesh breakpoints $tau_j$ (and in the free period $T$ of a phase-pinned autonomous periodic orbit), however, the error collapses to $O(h^(2 m))$, a classical phenomenon established by @DeBoor1973, @Ascher1979, and @Ascher1995b, Section 5.4, pp. 218--227 (Green's function argument on p. 222; nonlinear local convergence in Theorem 5.88, p. 226). Before stating the theorem, observe the mechanism: the collocation residual vanishes at the $m$ Gauss--Legendre nodes, so its projection against any smooth test function vanishes to order $2 m$ because Gauss--Legendre quadrature integrates polynomials of degree up to $2 m - 1$ exactly.

#theorem[
  Suppose $u in C^(2 m + 1) ([0, 1], bb(R)^d)$ is an isolated solution of @eq-bvp-unit at fixed $T$ (with smooth $f$ and $b$, and no free scalar unknowns) whose linearized operator $cal(L) v = v' - T f_u (u, p, tau) v$ paired with $B_0 v(0) + B_1 v(1) = 0$ is invertible. For $h$ sufficiently small, there exists a unique continuous piecewise degree-$m$ collocation solution $u_h$ of @eq-colloc-stage in a neighborhood of $u$, and it satisfies:
  + Global uniform accuracy $max_(tau in [0, 1]) norm(u_h (tau) - u(tau)) = O(h^(m + 1))$.
  + Superconvergent order $2 m$ accuracy at every mesh breakpoint $tau_j$ ($j = 0, 1, dots, M$):
    $ max_(0 lt.eq.slant j lt.eq.slant M) norm(u_h (tau_j) - u(tau_j)) = O(h^(2 m)). $ <eq-superconv>
    (For a free-period autonomous periodic orbit pinned by a transverse integral phase condition, augmenting the invertible linearized operator with the period column $-f(u, p)$ and linearized phase row yields the same $O(h^(2 m))$ superconvergence for both $u_h (tau_j)$ and the discrete period $T_h$.)
  + On the scalar model equation $u' = p u$ across one interval of width $h$, the discrete nodal multiplier $u_h (tau_j) / u_h (tau_(j-1))$ equals the $(m, m)$ diagonal Padé approximant $R_(m, m) (p h)$ to $exp(p h)$, which is A-stable: $|R_(m, m) (z)| lt.eq.slant 1$ for every $"Re"(z) lt.eq.slant 0$, with $|R_(m, m) (i y)| = 1$ on the imaginary axis.
] <thm-superconvergence>

#proof[
  We prove the superconvergence estimate through the Green's function of the linearized boundary-value problem (@Ascher1995b, Section 5.4, pp. 222--227) and establish the Padé identity and A-stability directly by an energy estimate.

  *Step 1 (Nearby local branch and linearized defect).* Because the linearized boundary-value problem is invertible, @Ascher1995b, Theorem 5.88, p. 226, guarantees a unique nearby collocation solution $u_h$ for $h$ sufficiently small with uniform error $norm(e)_(L^oo) = O(h^(m + 1))$ (where $e = u_h - u$) and uniform bounds on the derivatives of $u_h$ up to order $m$ on every subinterval. Define the collocation defect $r(tau) = u'_h (tau) - T f(u_h (tau), p, tau)$, which vanishes at all $m$ Gauss--Legendre points $tau_(j, k)$. Expanding $f(u_h, p, tau) - f(u, p, tau)$ and $b(u_h (0), u_h (1), T, p) - b(u(0), u(1), T, p)$ around $u$ gives
  $ (cal(L) e)(tau) = r(tau) + q(tau), quad B_0 e(0) + B_1 e(1) = q_b, $
  where the quadratic remainders satisfy $norm(q)_(L^oo) = O(norm(e)_(L^oo)^2) = O(h^(2 m + 2))$ and $norm(q_b) = O(norm(e(0))^2 + norm(e(1))^2) = O(h^(2 m + 2))$.

  *Step 2 (Green's function representation at breakpoints).* Because the linearized boundary-value problem is invertible, there exist a matrix Green's function $G(tau, s)$ (smooth in $s$ on $[0, tau)$ and $(tau, 1]$ with a unit jump at $s = tau$) and a smooth boundary-response matrix $H_b (tau)$ such that for every breakpoint $tau_i$ ($0 lt.eq.slant i lt.eq.slant M$),
  $ e(tau_i) = H_b (tau_i) q_b + sum_(j = 1)^M integral_(tau_(j-1))^(tau_j) G(tau_i, s) (r(s) + q(s)) d s. $
  Because $tau_i$ is a mesh breakpoint, the jump line $s = tau_i$ never enters any open subinterval $(tau_(j-1), tau_j)$, so $s mapsto G(tau_i, s)$ is $C^(2 m)$ on every $[tau_(j-1), tau_j]$.

  *Step 3 (Gauss--Legendre quadrature cancellation).* Let $w_1, dots, w_m$ be the Gauss--Legendre weights on $[0, 1]$, exact for polynomials of degree up to $2 m - 1$. On subinterval $j$, because $r(tau_(j, k)) = 0$ for every $k = 1, dots, m$,
  $ integral_(tau_(j-1))^(tau_j) G(tau_i, s) r(s) d s = h_j sum_(k = 1)^m w_k G(tau_i, tau_(j, k)) r(tau_(j, k)) + E_j = E_j. $
  Factor $r(s) = omega_j (s) g_j (s)$, where $omega_j (s) = product_(k = 1)^m (s - tau_(j, k))$ is proportional to the shifted degree-$m$ Legendre polynomial on $[tau_(j-1), tau_j]$. On $[tau_(j-1), tau_j]$, $u_h$ is a degree-$m$ polynomial whose derivatives up to order $m$ stay uniformly bounded by the local convergence theorem and whose higher derivatives vanish identically, so $s mapsto G(tau_i, s) g_j (s)$ has $m$-th derivative uniformly bounded independently of $h_j$. Expanding $G(tau_i, s) g_j (s)$ in a Taylor polynomial of degree $m - 1$ about the midpoint leaves a remainder of size $O(h_j^m)$. Orthogonality of $omega_j$ to all polynomials of degree less than $m$ annihilates the Taylor polynomial identically, yielding
  $ norm(E_j) lt.eq.slant C integral_(tau_(j-1))^(tau_j) |omega_j (s)| h_j^m d s lt.eq.slant C' h_j^(2 m + 1). $
  Summing over $j = 1, dots, M$ (with $sum_(j = 1)^M h_j = 1$) and adding the $O(h^(2 m + 2))$ contributions of $q$ and $q_b$ establishes @eq-superconv.

  *Step 4 (Exact diagonal Padé equivalence and A-stability).* On $u' = p u$ over $[0, h]$ with $u_h (0) = 1$, the collocation defect $r(s) = u'_h (s) - p u_h (s)$ is a degree-$m$ polynomial vanishing at the $m$ Gauss--Legendre nodes, so $u'_h (s) - p u_h (s) = alpha P_m (2 s / h - 1)$ for a scalar $alpha$. Integrating $(e^(-p s) u_h (s))' = alpha e^(-p s) P_m (2 s / h - 1)$ over $[0, h]$ via $m$-fold integration by parts (using $P_m^((k)) (1) = (-1)^(m + k) P_m^((k)) (-1)$) yields
  $ u_h (h) = frac(Q_m (p h), Q_m (-p h)), quad Q_m (z) = sum_(k = 0)^m frac((2 m - k)! m!, (2 m)! k! (m - k)!) z^k, $
  which is the $(m, m)$ diagonal Padé approximant $R_(m, m) (p h)$. To prove A-stability and verify simultaneously that $Q_m (-z)$ has no zeros in $"Re"(z) lt.eq.slant 0$, note that $s mapsto overline(u_h (s)) u'_h (s)$ is a polynomial of degree $2 m - 1$, so $m$-point Gauss--Legendre quadrature integrates it *exactly*:
  $ frac(|u_h (h)|^2 - |u_h (0)|^2, 2) = "Re" integral_0^h overline(u_h (s)) u'_h (s) d s = "Re"(p) h sum_(k = 1)^m w_k |u_h (c_k h)|^2. $
  Whenever $"Re"(p h) lt.eq.slant 0$, the right-hand side is nonpositive (since $w_k > 0$), so $|u_h (h)| lt.eq.slant |u_h (0)|$. In particular, if $u_h (0) = 0$ and $"Re"(p h) lt.eq.slant 0$, then $|u_h (h)|^2 lt.eq.slant 0$ forces $u_h (h) = 0$ and (for $"Re"(p h) < 0$) $u_h (c_k h) = 0$ for all $k$, hence $u_h equiv 0$ (and for $p h = i y$, $|Q_m (i y)| = |Q_m (-i y)|$ with no common roots since $u'_h = i y u_h / h$ at $m$ points with $u_h (0) = 0$ forces $u_h equiv 0$ by degree counting). Thus $Q_m (-z) != 0$ and $|R_(m, m) (z)| lt.eq.slant 1$ throughout $"Re"(z) lt.eq.slant 0$, with $|R_(m, m) (i y)| = 1$ on the imaginary axis.
]

== Local stage condensation in linear work

Assembling the full Jacobian of @eq-colloc-stage over $M$ subintervals produces a sparse matrix of dimension roughly $M m d$. In `AUTO` and `COLSYS` (@Ascher1995b, Section 5.6; @Dankowicz2013, Chapters 6--8), one never factors that full matrix densely: every internal base value $U_(j, 1), dots, U_(j, m - 1)$ appears strictly inside subinterval $j$, so local elimination shrinks each interval to a single $d times d$ discrete transition matrix $Phi_j$.

#theorem[
  On subinterval $j$ ($1 lt.eq.slant j lt.eq.slant M$), partition the $m d$ linearized collocation equations into the left breakpoint variation $Delta U_(j - 1) in bb(R)^d$, the internal stage variations $Delta V_j in bb(R)^((m - 1) d)$, the right breakpoint variation $Delta U_j in bb(R)^d$, and the global scalar variations $Delta q in bb(R)^r$ (period $T$, unfolding parameters, or auxiliary scalars):
  $ C_(j, L) Delta U_(j - 1) + C_(j, I) Delta V_j + C_(j, R) Delta U_j + C_(j, q) Delta q = g_j. $ <eq-local-block>
  Whenever every $m d times m d$ local stage matrix $M_j = [C_(j, I), C_(j, R)]$ ($j = 1, dots, M$) is nonsingular, eliminating $Delta V_j$ reduces @eq-local-block to the exact affine shooting relation
  $ Delta U_j = Phi_j Delta U_(j - 1) + Psi_j Delta q + d_j, $ <eq-condensed-map>
  where $Phi_j in bb(R)^(d times d)$ is the last $d$ rows of $-M_j^(-1) C_(j, L)$, $Psi_j in bb(R)^(d times r)$ is the last $d$ rows of $-M_j^(-1) C_(j, q)$, and $d_j in bb(R)^d$ is the last $d$ rows of $M_j^(-1) g_j$. Assuming the resulting global condensed boundary-value system is nonsingular, solving it for fixed degree $m$, state dimension $d$, and border width $r$ requires $O(M)$ arithmetic operations and $O(M)$ storage in the subinterval count $M$.
] <thm-condensation>

#proof[
  Let $E_R = [0_(d times (m - 1) d), I_d] in bb(R)^(d times m d)$ extract the final $d$ rows of a vector of length $m d$. Grouping the internal stages and the right endpoint into the single column vector $W_j = (Delta V_j; Delta U_j) in bb(R)^(m d)$, @eq-local-block reads
  $ M_j W_j = g_j - C_(j, L) Delta U_(j - 1) - C_(j, q) Delta q. $
  Because $M_j$ is nonsingular, multiplying on the left by $M_j^(-1)$ determines $W_j$ uniquely:
  $ mat(Delta V_j; Delta U_j) = -M_j^(-1) C_(j, L) Delta U_(j - 1) - M_j^(-1) C_(j, q) Delta q + M_j^(-1) g_j. $
  Applying $E_R$ to both sides yields @eq-condensed-map directly with $Phi_j = -E_R M_j^(-1) C_(j, L)$, $Psi_j = -E_R M_j^(-1) C_(j, q)$, and $d_j = E_R M_j^(-1) g_j$. Once the nonsingular condensed system of $(M + 1) d + r$ unknowns $(Delta U_0, dots, Delta U_M, Delta q)$ is solved (whose state block is block-bidiagonal with $d times d$ subblocks plus $d + r$ boundary and phase rows, eliminated in $O(M (d + r)^3)$ time), each local internal vector $Delta V_j$ is recovered independently by substituting $Delta U_(j - 1)$ and $Delta q$ back into the upper $(m - 1) d$ rows of the stored factorization of $M_j$. Factoring $M$ independent $m d times m d$ blocks costs $O(M m^3 d^3)$ operations and stores $O(M (m^2 d^2 + d r))$ entries, both strictly linear in $M$ for fixed $m, d, r$.
]

In `WaveOrbits`, #name("condense_collocation_blocks") forms the exact factors $(Phi_j, Psi_j, d_j)$ in generic precision (`Float32`, `Float64`, `Double64`, and `BigFloat`). Because an individual local stage block $M_j$ can become ill-conditioned near a local Padé pole even when the global Jacobian is well-conditioned, #name("solve_collocation_linear") monitors the global backward residual of `:condensed` and falls back automatically to `:sparse` whenever accuracy degrades, while also exposing `:sparse` and `:dense` directly.

== Russell--Christiansen mesh equidistribution

Uniform meshes waste degrees of freedom on smooth tails while under-resolving boundary layers or stiff relaxation jumps. Following @Russell1978 and @Ascher1995b, Chapter 9, pp. 362--385, suppose the local polynomial truncation error on subinterval $[tau_(j-1), tau_j]$ scales as $e_j approx h_j^(m + 1) phi(tau_j^*)$ where $phi(tau) gt.eq.slant phi_"min" > 0$ is a positive monitor density estimating the $(m + 1)$-st derivative magnitude from jumps of the piecewise $m$-th derivative across adjacent intervals.

#theorem[
  Let $phi : [0, 1] arrow.r (0, oo)$ be continuous and strictly positive, and define the global $L^oo$ error functional $E(tau_0, dots, tau_M) = max_(1 lt.eq.slant j lt.eq.slant M) (integral_(tau_(j-1))^(tau_j) phi(tau)^(1 / (m + 1)) d tau)^(m + 1)$. Among all partitions $0 = tau_0 < tau_1 < dots.c < tau_M = 1$ with fixed subinterval count $M$, the unique minimizer is the equidistributed mesh satisfying
  $ integral_(tau_(j-1))^(tau_j) phi(tau)^(1 / (m + 1)) d tau = frac(1, M) integral_0^1 phi(tau)^(1 / (m + 1)) d tau, quad j = 1, dots, M, $ <eq-equidist>
  and its optimal maximum local error satisfies the bound
  $ E_"opt" = M^(-(m + 1)) (integral_0^1 phi(tau)^(1 / (m + 1)) d tau)^(m + 1) lt.eq.slant M^(-(m + 1)) integral_0^1 phi(tau) d tau. $ <eq-equidist-bound>
] <thm-equidistribution>

#proof[
  Set $I_j = integral_(tau_(j-1))^(tau_j) phi(tau)^(1 / (m + 1)) d tau > 0$ and $I_"tot" = integral_0^1 phi(tau)^(1 / (m + 1)) d tau$. Because the subintervals partition $[0, 1]$, we have $sum_(j = 1)^M I_j = I_"tot"$. By the pigeonhole principle, the maximum of $M$ positive numbers is at least their arithmetic mean:
  $ max_(1 lt.eq.slant j lt.eq.slant M) I_j gt.eq.slant frac(1, M) sum_(j = 1)^M I_j = frac(I_"tot", M), $
  with equality if and only if $I_1 = I_2 = dots.c = I_M = I_"tot" / M$, which is precisely @eq-equidist. Raising both sides to the power $m + 1 > 0$ proves that @eq-equidist uniquely minimizes $E$ with value $E_"opt" = (I_"tot" / M)^(m + 1)$. Finally, applying Hölder's inequality on $[0, 1]$ with conjugate exponents $p = m + 1$ and $q = (m + 1) / m$ yields
  $ I_"tot" = integral_0^1 phi(tau)^(1 / (m + 1)) dot 1 d tau lt.eq.slant (integral_0^1 phi(tau) d tau)^(1 / (m + 1)) (integral_0^1 1^q d tau)^(m / (m + 1)) = (integral_0^1 phi(tau) d tau)^(1 / (m + 1)). $
  Raising both sides to the power $m + 1$ and dividing by $M^(m + 1)$ yields @eq-equidist-bound, with strict inequality whenever $phi$ varies sharply across $[0, 1]$ (giving orders-of-magnitude gains on boundary layers).
]

The routines #name("estimate_mesh_error") and #name("adapt_mesh") implement @eq-equidist with bounded smoothing so adjacent interval ratios never blow up, cutting the boundary-layer error by a factor of #number("blErrorReduction") at fixed $M = 32$ intervals, as shown in @fig-collocation_convergence.

#drawing("collocation_convergence", placement: none, width: 100%, caption: [Left: measured breakpoint slope error on the nonlinear Bratu problem $u'' + p e^u = 0$ ($u(0) = u(1) = 0$, $p = 2 k^2 / cosh^2 (k / 2)$ at $k = 1.8$) for Gauss--Legendre degrees $m = 2, 3, 4$, confirming superconvergent orders #number("bratuOrderM2"), #number("bratuOrderM3"), and #number("bratuOrderM4") against @thm-superconvergence. Right: sharp boundary-layer profile of $epsilon u'' + u' = 0$ ($u(0) = 0$, $u(1) = 1$, $epsilon = 10^(-3)$) and pointwise error before and after Russell--Christiansen mesh equidistribution at fixed $M = 32$ intervals, reducing the maximum error by a factor of #number("blErrorReduction").]) <fig-collocation_convergence>

#figure(numbers-table("collocation_convergence_table"), kind: table, caption: [Breakpoint slope errors on the Bratu boundary-value problem ($k = 1.8$) for Gauss--Legendre degrees $m = 2, 3, 4$ across $M = 8, 16, 32$ uniform subintervals.]) <tab-collocation-conv>

== Periodic phase conditions and Hamiltonian unfolding

An autonomous periodic orbit $u(t + T) = u(t)$ of $u' = T f(u, p)$ is invariant under arbitrary time shifts $tau mapsto tau + s$, creating a one-dimensional kernel spanned by $u'(tau)$. Pinning the shift with the integral phase condition of @Doedel1991a and @Dankowicz2013, Section 8.2, pp. 191--194,

$ integral_0^1 chevron.l u(tau) - u_"ref" (tau), u'_"ref" (tau) chevron.r d tau = 0, $ <eq-phase-integral>

is the stationarity condition at $s = 0$ for the $L^2$ shift distance $s mapsto integral_0^1 norm(u(tau + s) - u_"ref" (tau))^2 d tau$ (after integration by parts on the periodic domain); it meets the time-shift orbit transversely and removes the shift kernel whenever the overlap $integral_0^1 chevron.l u'(tau), u'_"ref" (tau) chevron.r d tau != 0$.

In a conservative or Hamiltonian system possessing a smooth first integral $cal(H)(u, p)$ satisfying $chevron.l nabla cal(H)(u, p), f(u, p) chevron.r = 0$, normal periodic orbits (in the sense of @Munoz-Almaraz2003, Section 3.2, pp. 9--10, where the return map has geometric multiplicity one for the unit multiplier on each energy shell) form smooth one-parameter energy families at fixed $p$, so even after adding @eq-phase-integral the periodic Jacobian remains rank-deficient. Adding an artificial scalar unfolding parameter $lambda$ along $nabla cal(H)$ restores a regular continuation system without altering any physical orbit.

#theorem[
  Suppose $f(u, p)$ admits a smooth first integral $cal(H)(u, p)$ satisfying $chevron.l nabla cal(H)(u, p), f(u, p) chevron.r = 0$ everywhere, and suppose $u(tau)$ is a smooth $1$-periodic solution of the unfolded differential equation
  $ u'(tau) = T (f(u(tau), p) + lambda nabla cal(H)(u(tau), p)), quad u(0) = u(1), $ <eq-unfolded-po>
  along which $nabla cal(H)(u(tau), p)$ does not vanish identically. Then $lambda = 0$ identically, and $u(tau)$ is a true periodic orbit of the original conservative vector field $u' = T f(u, p)$.
] <thm-unfolding>

#proof[
  Differentiate the scalar function $tau mapsto cal(H)(u(tau), p)$ along the solution of @eq-unfolded-po using the chain rule and the orthogonality $chevron.l nabla cal(H), f chevron.r = 0$:
  $ frac(d, d tau) cal(H)(u(tau), p) = chevron.l nabla cal(H)(u(tau), p), u'(tau) chevron.r = T chevron.l nabla cal(H), f chevron.r + T lambda norm(nabla cal(H)(u(tau), p))^2 = T lambda norm(nabla cal(H)(u(tau), p))^2. $
  Integrating both sides over one period $tau in [0, 1]$ and applying periodicity $u(0) = u(1)$ gives
  $ 0 = cal(H)(u(1), p) - cal(H)(u(0), p) = T lambda integral_0^1 norm(nabla cal(H)(u(tau), p))^2 d tau. $
  Because $T > 0$ and the continuous nonnegative integrand $norm(nabla cal(H)(u(tau), p))^2$ is strictly positive at some point of $[0, 1]$, the integral is strictly positive. Therefore $lambda = 0$, and @eq-unfolded-po reduces identically to $u'(tau) = T f(u, p)$.
]

Passing `unfolding = HamiltonianUnfolding(...)` to #name("PeriodicOrbitProblem") verifies @thm-unfolding numerically on the nonlinear pendulum $theta'' + sin theta = 0$, yielding $|lambda| = #number("pendulumUnfoldAbs")$ while matching the exact elliptic-integral period $4 K(sin^2 (theta_0 / 2))$.

== Product-free periodic-QR Floquet multipliers

From @thm-condensation, linearizing @eq-colloc-stage around a converged periodic orbit yields the $M$ condensed interval transition matrices $Phi_1, dots, Phi_M in bb(R)^(d times d)$ satisfying $Delta U_j = Phi_j Delta U_(j - 1)$ for $j = 1, dots, M$. The discrete monodromy matrix is their cyclic product $Pi = Phi_M Phi_(M - 1) dots.c Phi_1$, whose eigenvalues $mu_1, dots, mu_d$ approximate the Floquet multipliers of the periodic orbit (@Doedel2012, Section 11.5, p. 118). On stiff relaxation cycles such as Van der Pol at large $mu$, individual factors can amplify or damp by factors exceeding $10^(16)$, so explicitly forming $Pi$ loses all accuracy in small multipliers or overflows altogether. Following @Fairgrieve1991 and @Watkins2005, pp. 11--16, periodic (cyclic) QR iteration computes the exact eigenvalues of $Pi$ by orthogonal similarity transformations applied directly to the factor sequence $(Phi_1, dots, Phi_M)$.

#theorem[
  Let $Phi_1, dots, Phi_M in bb(R)^(d times d)$ be real square matrices and let $Q_0, Q_1, dots, Q_M in bb(R)^(d times d)$ be orthogonal matrices with cyclic identification $Q_M = Q_0$. Define the transformed factors
  $ tilde(Phi)_j = Q_j^T Phi_j Q_(j - 1), quad j = 1, dots, M. $ <eq-cyclic-sim>
  Then the cyclic product $tilde(Pi) = tilde(Phi)_M tilde(Phi)_(M - 1) dots.c tilde(Phi)_1$ is orthogonally similar to $Pi = Phi_M dots.c Phi_1$ via $tilde(Pi) = Q_0^T Pi Q_0$, so both products share the exact same spectrum. In particular, when periodic QR reduces $tilde(Phi)_M$ to real quasi-upper-triangular (Schur) form while $tilde(Phi)_1, dots, tilde(Phi)_(M - 1)$ are upper triangular, the eigenvalues of $Pi$ equal the eigenvalues of the $1 times 1$ and $2 times 2$ diagonal blocks formed from the corresponding diagonal blocks across $j = 1, dots, M$.
] <thm-periodic-qr>

#proof[
  Substitute @eq-cyclic-sim into the product $tilde(Pi)$ and cancel every adjacent interior orthogonal pair $Q_j Q_j^T = I_d$ for $j = 1, dots, M - 1$:
  $ tilde(Pi) = (Q_M^T Phi_M Q_(M - 1)) (Q_(M - 1)^T Phi_(M - 1) Q_(M - 2)) dots.c (Q_1^T Phi_1 Q_0) = Q_M^T (Phi_M Phi_(M - 1) dots.c Phi_1) Q_0. $
  Because $Q_M = Q_0$ and $Q_0^T = Q_0^(-1)$, this simplifies to $tilde(Pi) = Q_0^T Pi Q_0$, proving exact orthogonal similarity and identical characteristic polynomials. Now suppose $tilde(Phi)_M$ is block upper triangular with diagonal blocks of size $1 times 1$ and $2 times 2$, and every $tilde(Phi)_1, dots, tilde(Phi)_(M - 1)$ is upper triangular (hence conforms to the same block upper-triangular partition). Because the product of conforming block upper-triangular matrices is block upper triangular whose $r$-th diagonal block equals the product of the $r$-th diagonal blocks of the factors, the characteristic polynomial of $tilde(Pi)$ factors cleanly into the $1 times 1$ scalar products and $2 times 2$ block products along the diagonal. Evaluating each $1 times 1$ product in log-magnitude and reducing each $2 times 2$ factor chain via orthogonal cyclic QR preserves extreme reciprocal scales without intermediate overflow or underflow.
]

In `WaveOrbits`, #name("floquet_multipliers") implements the Francis-shifted cyclic Hessenberg--triangular reduction and periodic QR iteration of @Watkins2005 in generic precision, yielding trivial-multiplier error $|mu_1 - 1| = #number("vdpTrivialFloquetErr")$ on Van der Pol at $mu = 3$ (period $T = #number("vdpPeriodMu3")$) and recovering the contracting Van der Pol multiplier $1.5560 times 10^(-52)$ at $mu = 6$ in `Float64` (matching the continuous Liouville determinant formula $det(M_"cont") = exp(integral_0^T "tr" f_u (u(t)) d t)$ of @Kuznetsov2023a, p. 32, to seven significant digits on a refined mesh, noting that $10^(-52)$ naturally underflows in `Float32` whose smallest normal magnitude is $approx 1.18 times 10^(-38)$).

Because every engine in `WaveOrbits` preserves the caller's floating-point type from `Float32` through `BigFloat`, @tab-precision summarizes cross-precision accuracy across four representative building blocks drawn from this chapter and the chapters ahead: composite Gauss--Legendre quadrature, real Schur basis orthogonality (`Schur orth`, used for asymptotic eigenspaces in @homoclinic), the $N = 32$ even rational Chebyshev Korteweg--de Vries solitary wave (`TB_n KdV`, developed in @spectral), and fixed-mesh $(M = 16, m = 6)$ linear parameter sensitivity (`Sensitivity`, developed in @multisegment).

#figure(numbers-table("precision_table"), kind: table, caption: [Cross-precision accuracy across `Float32`, `Float64`, `Double64`, and `BigFloat` for Gauss--Legendre quadrature, real Schur orthogonality, $N = 32$ rational Chebyshev KdV crest height, and $(M = 16, m = 6)$ collocation parameter sensitivity.]) <tab-precision>

In @tab-precision, algebraic operations (Gauss quadrature and real Schur orthogonality) track unit roundoff down to $10^(-78)$ in `BigFloat`, while fixed-discretization problems ($"TB"_32$ at $N = 32$ and the $(16, 6)$ sensitivity mesh) plateau cleanly at their spatial truncation floors once arithmetic roundoff drops below truncation error, separating discretization error from floating-point error cleanly.
