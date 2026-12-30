// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Multi-segment chains and coupled variational collocation <multisegment>

Single-segment boundary-value problems break down whenever a trajectory crosses a non-smooth switching surface, links distinct vector fields in a hybrid cycle, or must be continued simultaneously with its tangent eigenbundle, periodic adjoint, or optimal-control costate. How does `WaveOrbits` assemble arbitrary multi-segment boundary-value chains following @Dankowicz2013, Chapter 9, and how does coupled variational collocation compute Floquet eigenbundles, periodic Phase Response Curves, exact parameter sensitivities, and boundary-value optimal controls? This chapter proves the governing identities and verifies each mode, keeping our fifth promise from @overview.

== Multi-segment chains and piecewise-smooth hybrid cycles

A multi-segment problem (#name("MultiSegmentProblem")) joins $K gt.eq.slant 1$ smooth trajectory segments $u^((k)) : [0, 1] arrow.r bb(R)^(d_k)$ (#name("SegmentSpec")), each carrying its own vector field $f^((k))$, collocation discretization, and fixed or free duration $T_k > 0$:

$ u^((k)') (tau) = T_k f^((k)) (u^((k)) (tau), p), quad k = 1, dots, K, $ <eq-ms-ode>

coupled through an algebraic boundary and switching-surface map $g(u^((1..K)) (0), u^((1..K)) (1), T_1, dots, T_K, p, q) = 0$ together with optional global integral constraints (@Dankowicz2013, Chapter 9, pp. 213--244). Counting the $n_"var" = sum_(k = 1)^K d_k (M_k m_k + 1) + n_"free" + n_"aux"$ scalar unknowns against the $sum_(k = 1)^K d_k M_k m_k$ collocation equations leaves precisely $sum_(k = 1)^K d_k + n_"free" + n_"aux"$ scalar glue and integral rows for a regular square problem at fixed $p$ (and codimension one under continuation via #name("continue_multisegment")).

#theorem[
  Consider a two-segment piecewise-linear conservative oscillator switching across the hyperplane $u_1 = 0$: on segment $1$ ($u_1 gt.eq.slant 0$), $dot(u)_1 = u_2$ and $dot(u)_2 = -p u_1$; on segment $2$ ($u_1 lt.eq.slant 0$), $dot(u)_1 = u_2$ and $dot(u)_2 = -4 p u_1$, with $p > 0$. Imposing the six independent scalar constraints balancing the six degrees of freedom $(u^((1)) (0), u^((2)) (0), T_1, T_2)$ namely continuity $u^((1)) (1) = u^((2)) (0)$ (two conditions), switching conditions $u_1^((1)) (0) = 0$, $u_1^((1)) (1) = 0$, and $u_1^((2)) (1) = 0$ (three conditions), and velocity amplitude pinning $u_2^((1)) (0) = 1$ (one condition) yields a unique $C^1$ hybrid two-segment periodic orbit (periodic velocity closure $u_2^((2)) (1) = 1$ follows automatically from piecewise energy conservation, while $u''_2$ jumps at the switch) with exact durations
  $ T_1 = frac(pi, sqrt(p)), quad T_2 = frac(pi, 2 sqrt(p)), quad T_"tot" = T_1 + T_2 = frac(3 pi, 2 sqrt(p)). $ <eq-hybrid-periods>
] <thm-hybrid-cycle>

#proof[
  On segment $1$ with physical time $t in [0, T_1]$ and initial data $u^((1)) (0) = (0, 1)^T$, solving the linear harmonic oscillator $u''_1 + p u_1 = 0$ gives
  $ u_1^((1)) (t) = frac(1, sqrt(p)) sin(sqrt(p) t), quad u_2^((1)) (t) = cos(sqrt(p) t). $
  The first positive return to the switching surface $u_1 = 0$ occurs at $sqrt(p) T_1 = pi$, i.e. $T_1 = pi / sqrt(p)$, where $u^((1)) (T_1) = (0, -1)^T$. Continuity across the switching hyperplane sets the initial state of segment $2$ to $u^((2)) (0) = (0, -1)^T$. Solving $u''_1 + 4 p u_1 = 0$ on $t in [0, T_2]$ yields
  $ u_1^((2)) (t) = -frac(1, 2 sqrt(p)) sin(2 sqrt(p) t), quad u_2^((2)) (t) = -cos(2 sqrt(p) t). $
  The first positive return to $u_1 = 0$ occurs at $2 sqrt(p) T_2 = pi$, i.e. $T_2 = pi / (2 sqrt(p))$, where $u^((2)) (T_2) = (0, +1)^T = u^((1)) (0)$. Notice that both segments share identical state and first derivative $(1, 0)^T$ at $u_1 = 0$ (hence $C^1$ regularity), while $u''_2$ jumps from $-p u_2$ to $-4 p u_2$, establishing @eq-hybrid-periods.
]

== Coupled tangent, adjoint and optimal-control variational collocation

Following @Dankowicz2013, Chapter 10, pp. 251--287, and @Ahsan2022, #name("VariationalCollocationProblem") solves a nonlinear orbit $u(tau)$ simultaneously with a linear variational trajectory $w(tau)$ on the same collocation mesh, forming dense block-structured Jacobians (via per-segment stage blocks in #name("multisegment_jacobian") and direction-normalized central finite differences in #name("variational_jacobian")) across three complementary modes:

- *Forward tangent mode* (`kind = :tangent`): solves $w'(tau) = T f_u (u(tau), p) w(tau)$ with Floquet boundary condition $w(1) = mu w(0)$ and scalar normalization $norm(w)^2 = 1$, continuing a real Floquet eigenbundle $(u, w, mu)$ directly along a parameter branch.
- *Adjoint variational mode* (`kind = :adjoint`): solves the inhomogeneous or homogeneous adjoint equation $psi'(tau) = -T f_u (u(tau), p)^T psi(tau)$ with periodic condition $psi(1) = mu psi(0)$, computing periodic Phase Response Curves (PRCs) when $mu = 1$.
- *Boundary-value optimal control mode* (`kind = :optimal_control`): solves the coupled state and costate Euler--Lagrange two-point boundary-value problem $u' = T f(u, psi, p)$ (or decoupled $f(u, p)$) and $psi' = -T f_u (u, p)^T psi - T nabla_u L(u, p)$ via direct continuation (@Doedel1991a; @Doedel2012, Section 17.3, pp. 194--196).

#theorem[
  Let $u(tau)$ be a smooth $1$-periodic orbit of $u'(tau) = T f(u(tau), p)$ whose unit Floquet multiplier $mu = 1$ is algebraically simple. Then the periodic adjoint problem
  $ psi'(tau) = -T f_u (u(tau), p)^T psi(tau), quad psi(1) = psi(0), quad chevron.l psi(0), f(u(0), p) chevron.r = 1 $ <eq-prc>
  admits a unique solution $psi(tau)$ (the infinitesimal Phase Response Curve), and its inner product with the vector field is strictly invariant: $chevron.l psi(tau), f(u(tau), p) chevron.r = 1$ for every $tau in [0, 1]$. On the Stuart--Landau limit cycle $dot(x) = p x - y - x (x^2 + y^2)$, $dot(y) = x + p y - y (x^2 + y^2)$ of radius $r_0 = sqrt(p)$ ($p > 0$) and period $T = 2 pi$, the exact periodic Phase Response Curve is
  $ psi(t) = frac(1, sqrt(p)) mat(-sin t; cos t). $ <eq-sl-prc>
] <thm-prc-invariance>

#proof[
  *Step 1 (Existence, uniqueness, and invariance).* Because the monodromy matrix $M(1)$ has a simple eigenvalue $1$ with right eigenvector $f(u(0), p)$, its transpose $M(1)^T$ (whose inverse $M(1)^(-T)$ is the monodromy matrix of the adjoint equation $psi' = -T f_u^T psi$) also has a simple eigenvalue $1$ with a unique right eigenvector $psi_0$ (equivalently a left eigenvector of $M(1)$) normalized by the biorthogonality condition $chevron.l psi_0, f(u(0), p) chevron.r = 1$. Propagating $psi_0$ under the adjoint equation gives the unique periodic solution $psi(tau)$. By the identical differentiation identity proved in @thm-bounded-adjoint,
  $ frac(d, d tau) chevron.l psi(tau), f(u(tau), p) chevron.r = chevron.l -T f_u^T psi, f chevron.r + chevron.l psi, T f_u f chevron.r = 0, $
  so $chevron.l psi(tau), f(u(tau), p) chevron.r = chevron.l psi(0), f(u(0), p) chevron.r = 1$ for all $tau in [0, 1]$.

  *Step 2 (Exact Stuart--Landau formula).* Along the circular orbit $u(t) = r_0 (cos t, sin t)^T$ ($r_0 = sqrt(p)$), the vector field is $f(u(t), p) = r_0 (-sin t, cos t)^T$, and the Jacobian is
  $ f_u (u(t), p) = mat(-2 p cos^2 t, -1 - 2 p sin t cos t; 1 - 2 p sin t cos t, -2 p sin^2 t). $
  Verify @eq-sl-prc by direct substitution into $-f_u^T psi$: because $mat(cos^2 t, sin t cos t; sin t cos t, sin^2 t) mat(-sin t; cos t) = mat(0; 0)$, the radial damping terms vanish identically on $psi(t) = r_0^(-1) (-sin t, cos t)^T$, leaving only the skew-symmetric rotation block:
  $ -f_u (u(t), p)^T psi(t) = -mat(0, 1; -1, 0) frac(1, r_0) mat(-sin t; cos t) = frac(1, r_0) mat(-cos t; -sin t) = frac(d, d t) psi(t). $
  Moreover, $psi(2 pi) = psi(0)$ and $chevron.l psi(0), f(u(0), p) chevron.r = (1 / r_0) r_0 (0 + 1) = 1$, proving @eq-sl-prc identically.
]

== Exact linear parameter sensitivities

Differentiating the boundary-value problem $u'(tau) = T f(u(tau), p)$ and $b(u(0), u(1), p) = 0$ with respect to the scalar parameter $p$ yields a linear inhomogeneous boundary-value problem for the sensitivity trajectory $w(tau) = partial u(tau) / partial p$ (#name("parameter_sensitivity")).

#theorem[
  At a regular fixed-period solution $u(tau; p)$ of $u'(tau) = T f(u(tau), p)$ with boundary conditions $b(u(0), u(1), p) = 0$, the exact parameter sensitivity $w(tau) = partial u(tau; p) / partial p$ is the unique solution of the linear collocation problem
  $ w'(tau) - T f_u (u(tau), p) w(tau) = T f_p (u(tau), p), quad B_0 w(0) + B_1 w(1) = -frac(partial b, partial p), $ <eq-sensitivity>
  where $B_0 = partial b / partial u(0)$ and $B_1 = partial b / partial u(1)$. On any sufficiently fine mesh where the discrete linearized collocation matrix is nonsingular and stable (with analytical `jacobian`, `param_jacobian`, `bc_jacobian`, and `bc_param_jacobian` supplied), discretizing @eq-sensitivity inherits the full $O(h^(2 m))$ superconvergent accuracy of @thm-superconvergence in generic precision with zero finite-difference parameter step error (when boundary Jacobians are omitted, central finite differences are applied to the boundary callback).
] <thm-variational-sensitivity>

#proof[
  Differentiating both $u'(tau; p) = T f(u(tau; p), p)$ and $b(u(0; p), u(1; p), p) = 0$ with respect to $p$ via the chain rule and interchanging $partial / partial p$ with $partial / partial tau$ on the smooth solution $u$ yields @eq-sensitivity immediately. Because the homogeneous left-hand side of @eq-sensitivity is the identical invertible linearized boundary-value operator $cal(L)$ of @thm-superconvergence, for sufficiently small mesh width $h$ the discrete collocation matrix is nonsingular and stable, and reproduces $w(tau_j)$ to $O(h^(2 m))$ at every mesh breakpoint $tau_j$.
]

Solving the Stuart--Landau periodic PRC at $p = 0.25$ with #name("solve_variational") matches @eq-sl-prc to #number("prcMaxErr"), and computing #name("parameter_sensitivity") in `Double64` on $u' = p u$ ($u(0) = 1$, $p = 1$, $M = 16$, $m = 6$) achieves accuracy #number("sensDouble64Err") (plotted across precisions in @fig-tut_multipulse_variational), while the hybrid cycle at $p = 1$ and PRC appear in @fig-multisegment_variational.

#drawing("multisegment_variational", placement: none, width: 100%, caption: [Left: piecewise-smooth two-segment hybrid periodic orbit solved by #name("MultiSegmentProblem") across the switching line $u_1 = 0$ at $p = 1$, verifying exact half-periods $T_1 = pi / sqrt(p)$ and $T_2 = pi / (2 sqrt(p))$. Right: Stuart--Landau periodic Phase Response Curve $psi_1 (t), psi_2 (t)$ at $p = 0.25$ computed by #name("VariationalCollocationProblem") against @eq-sl-prc (maximum error #number("prcMaxErr")); precision scaling of #name("parameter_sensitivity") appears in @fig-tut_multipulse_variational.]) <fig-multisegment_variational>
