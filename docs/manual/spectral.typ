// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Unbounded rational Chebyshev and ultraspherical spectral solvers <spectral>

Piecewise Gauss--Legendre collocation handles sharp gradients on finite intervals effortlessly, yet computing a smooth solitary wave on $(-oo, oo)$ requires truncating the domain at a finite half-length $T$. When should an unbounded spectral basis or a finite-interval ultraspherical operator replace piecewise collocation, how does the algebraic map scale $L$ govern accuracy, and how do banded ultraspherical operators eliminate the $O(N^4)$ ill-conditioning of dense Chebyshev differentiation matrices? This chapter proves the exact differentiation formulas for $"TB"_n$, $"TL"_n$, and $C^((lambda))$ bases, corrects a normalization misprint in Equation (2.2) of @Olver2013, and cross-checks spectral solitary waves directly against adaptive collocation, keeping our second promise from @overview.

== Algebraic mappings on the whole line and half-line

Following @Boyd1987a (whole line), @Boyd1987 (half-line), and @Boyd2001, Chapter 17, pp. 357--376, map the entire real line $x in (-oo, oo)$ onto the open angle interval $theta in (0, pi)$ through the cotangent map with positive length parameter $L > 0$,

$ x = L cot theta = L frac(cos theta, sin theta), quad theta in (0, pi), quad "TB"_n (x) = cos(n theta), $ <eq-tb-map>

evaluated on the $N$ interior Gauss--Chebyshev angles $theta_j = pi (2 j - 1) / (2 N)$ ($j = 1, dots, N$) so every collocation node $x_j = L cot theta_j$ is strictly finite with zero division by zero at infinity. On the positive half-line $x in [0, oo)$, the algebraic map

$ x = L frac(1 + xi, 1 - xi), quad xi in (-1, 1), quad "TL"_n (x) = T_n (xi), $ <eq-tl-map>

places interior nodes at $xi_j = -cos(pi (2 j - 1) / (2 N))$ (#name("RationalChebyshevTL")). Because $x(pi - theta) = -x(theta)$ under the reflection $theta mapsto pi - theta$, the even functions $"TB"_(2 k) (x) = cos(2 k theta)$ satisfy $u(-x) = u(x)$ identically and require only $N$ nodes on $(0, pi / 2)$ (`parity = :even`), halving the linear system size for symmetric solitary waves, while the odd functions $"TB"_(2 k + 1) (x) = cos((2 k + 1) theta)$ represent antisymmetric heteroclinic kinks (`parity = :odd`).

#theorem[
  Under the algebraic whole-line mapping $x = L cot theta$ of @eq-tb-map, the spatial derivative $d / d x$ transforms into the trigonometric operator with bounded weight $sin^2 theta / L$:
  $ frac(d, d x) = -frac(sin^2 theta, L) frac(d, d theta), $ <eq-tb-d1>
  and higher spatial derivatives satisfy the exact recursive chain rule $D_x^(k) = (-(sin^2 theta / L) D_theta)^k$. Whenever $u(x)$ is smooth and approaches finite limits $u_plus.minus$ rapidly enough that $u'(x) = o(|x|^(-2))$ as $|x| arrow.r oo$ (in particular, for every exponentially decaying solitary wave or kink), the pulled-back function $tilde(u)(theta) = u(L cot theta)$ extends continuously to $[0, pi]$ with zero endpoint slope $tilde(u)'(0) = tilde(u)'(pi) = 0$ (whereas slow algebraic tails such as $(1 + x^2)^(-1 / 2) = sin theta$ have nonzero endpoint slope $plus.minus 1$). Moreover, the interior-node differentiation matrix $D_1 = -"diag"(sin^2 theta_j / L) D_theta$ preserves even-to-odd and odd-to-even parity strictly:
  $ (D_x u)(-x) = -D_x (u(-x)), quad (D_x^2 u)(-x) = D_x^2 (u(-x)). $
  Under the half-line mapping $x = L (1 + xi) / (1 - xi)$ of @eq-tl-map, the corresponding spatial derivative operator is
  $ frac(d, d x) = frac((1 - xi)^2, 2 L) frac(d, d xi). $ <eq-tl-d1>
] <thm-tb-diff>

#proof[
  Differentiating $x = L cos theta / sin theta$ with respect to $theta$ gives
  $ frac(d x, d theta) = L frac(-sin^2 theta - cos^2 theta, sin^2 theta) = -frac(L, sin^2 theta). $
  Inverting this strictly negative Jacobian on $(0, pi)$ yields $d theta / d x = -(sin^2 theta) / L$, which proves @eq-tb-d1 immediately by the chain rule. Repeated composition yields $D_x^k = (D_x)^k$ for $k = 1, 2, 3, 4$, and in particular
  $ frac(d^2, d x^2) = frac(sin^4 theta, L^2) frac(d^2, d theta^2) + frac(2 sin^3 theta cos theta, L^2) frac(d, d theta). $
  By the chain rule, $tilde(u)'(theta) = u'(L cot theta) (-L / sin^2 theta) = -(x^2 + L^2) u'(x) / L$, which tends to zero as $theta arrow.r 0^+$ or $pi^-$ whenever $u'(x) = o(|x|^(-2))$. Under reflection $theta mapsto pi - theta$, we have $sin(pi - theta) = sin theta$, $cos(pi - theta) = -cos theta$, and $d / d(pi - theta) = -d / d theta$, so $D_x$ flips sign while $D_x^2$ is invariant. Thus restricting to the cosine basis $"TB"_(2 k) (x) = cos(2 k theta)$ maps into the sine basis $sin(2 k theta)$ under $D_x$ and back into the even cosine basis under $D_x^2$ and $D_x^4$, preserving symmetry identically. For the half-line map @eq-tl-map, differentiating $x = L (1 + xi) / (1 - xi)$ gives
  $ frac(d x, d xi) = L frac((1 - xi) - (1 + xi)(-1), (1 - xi)^2) = frac(2 L, (1 - xi)^2), $
  whose reciprocal $d xi / d x = (1 - xi)^2 / (2 L)$ establishes @eq-tl-d1 directly.
]

Map scaling matters sharply for solitary waves such as $sech(A x)$: @Boyd2001, Section 17.14, p. 375, derives the asymptotic optimal map scale $L_"opt" approx 1.07 N^(1 / 3) / A$ (balancing core resolution against sub-geometric tail decay at $theta = 0$, where $exp(-A L / sin theta)$ is $C^oo$ yet non-analytic). On the Korteweg--de Vries solitary wave at $c = 1.6$ with $N = 32$ even modes, setting $L = 2.5$ leaves crest error #number("kdvSpecBadScaleErr"), whereas tuning to $L = 5.0$ collapses the crest error by four orders of magnitude to #number("kdvSpecCrestErr") and agrees with reversible Gauss collocation to #number("kdvSpecVsCollDiff").

== Ultraspherical spectral operators and a verified correction to Olver and Townsend

On finite intervals $[a, b]$, dense Chebyshev collocation differentiation matrices have condition numbers growing like $O(N^(2 k))$ for a $k$-th order boundary-value problem, degrading accuracy above a few hundred modes. Following @Olver2013, Sections 2--4, pp. 467--482, expanding the solution in the Chebyshev basis $T_k (xi)$ and representing its $lambda$-th derivative in the ultraspherical (Gegenbauer) polynomial basis $C_k^((lambda)) (xi)$ produces strictly sparse, almost-banded linear systems whose diagonally preconditioned condition number stays bounded as $N arrow.r oo$.

#theorem[
  For any integer order $lambda gt.eq.slant 1$, let $u in C^lambda ([-1, 1])$ admit an absolutely and uniformly convergent Chebyshev expansion $u(xi) = sum_(k = 0)^oo u_k T_k (xi)$ term-by-term differentiable $lambda$ times. Then:
  + The $lambda$-th derivative maps Chebyshev coefficients into the ultraspherical basis $C^((lambda))$ via the strictly superdiagonal operator $cal(D)_lambda$ (#name("ultraspherical_diff")):
    $ frac(d^lambda u, d xi^lambda) = sum_(k = lambda)^oo 2^(lambda - 1) (lambda - 1)! k u_k C_(k - lambda)^((lambda)) (xi). $ <eq-ultra-diff>
  + Conversion from $C^((0)) = T$ to $C^((1)) = U$ and from $C^((lambda))$ to $C^((lambda + 1))$ ($lambda gt.eq.slant 1$) is represented by bidiagonal operators $cal(S)_0$ and $cal(S)_lambda$ (#name("ultraspherical_convert")) satisfying the exact identities
    $ T_0 = C_0^((1)), quad T_1 = frac(1, 2) C_1^((1)), quad T_k = frac(1, 2) (C_k^((1)) - C_(k - 2)^((1))) quad (k gt.eq.slant 2), $ <eq-ultra-s0>
    $ C_0^((lambda)) = C_0^((lambda + 1)), quad C_1^((lambda)) = frac(lambda, lambda + 1) C_1^((lambda + 1)), quad C_k^((lambda)) = frac(lambda, lambda + k) (C_k^((lambda + 1)) - C_(k - 2)^((lambda + 1))) quad (k gt.eq.slant 2). $ <eq-ultra-sl>
  + Consequently, writing $cal(M)_(a_j)^((k))$ for the banded multiplication operator by a degree-$d_a$ polynomial $a_j (xi)$ in the $C^((k))$ basis, the differential operator $L u = sum_(j = 0)^k a_j (xi) u^((j)) (xi)$ maps Chebyshev coefficients into $C^((k))$ via the banded matrix $sum_(j = 0)^k cal(M)_(a_j)^((k)) cal(S)_(k - 1) dots.c cal(S)_j cal(D)_j$ with lower bandwidth at most $d_a$ and upper bandwidth at most $2 k + d_a$. When the boundary-value problem is uniquely solvable, appending $k$ bounded boundary rows and applying the diagonal right preconditioner of @Olver2013, Section 4, Lemmas 4.3--4.4 and Theorem 4.5, pp. 480--481, yields an almost-banded system with $N$-independent condition number in the associated weighted coefficient norms (solved sparsely in `Float64` and via dense fallback in generic precision by #name("ultraspherical_linear_bvp")).
] <thm-ultraspherical>

#proof[
  We verify the differentiation and conversion identities term by term from the classical trigonometric and Gegenbauer recurrences (@Olver2013, Section 2.1, pp. 468--471).

  *Step 1 (First derivative and induction for $cal(D)_lambda$).* Write $xi = cos theta$, so $T_k (cos theta) = cos(k theta)$ and $C_(k - 1)^((1)) (cos theta) = U_(k - 1) (cos theta) = sin(k theta) / sin theta$. Differentiating $T_k (cos theta) = cos(k theta)$ with respect to $theta$ gives
  $ -sin theta T'_k (cos theta) = -k sin(k theta) arrow.r.double T'_k (xi) = k frac(sin(k theta), sin theta) = k C_(k - 1)^((1)) (xi), $
  which verifies @eq-ultra-diff for $lambda = 1$ since $2^0 0! = 1$. For the inductive step from $lambda$ to $lambda + 1$, differentiate the Gegenbauer generating function $(1 - 2 xi t + t^2)^(-lambda) = sum_(n = 0)^oo C_n^((lambda)) (xi) t^n$ with respect to $xi$:
  $ sum_(n = 0)^oo frac(d, d xi) C_n^((lambda)) (xi) t^n = 2 lambda t (1 - 2 xi t + t^2)^(-(lambda + 1)) = 2 lambda sum_(m = 0)^oo C_m^((lambda + 1)) (xi) t^(m + 1). $
  Matching coefficients of $t^n$ proves $d C_n^((lambda)) / d xi = 2 lambda C_(n - 1)^((lambda + 1))$ for every $n gt.eq.slant 1$ (and $0$ for $n = 0$). Applying this identity to the inductive hypothesis for $d^lambda u / d xi^lambda$ multiplies the leading prefactor $2^(lambda - 1) (lambda - 1)!$ by $2 lambda$ to yield $2^lambda lambda!$ and shifts the lower index from $k - lambda$ to $k - lambda - 1$, proving @eq-ultra-diff for all $lambda gt.eq.slant 1$.

  *Step 2 (Bidiagonal conversion $cal(S)_0$ and $cal(S)_lambda$).* For $lambda = 0$, the trigonometric identity $sin((k + 1) theta) - sin((k - 1) theta) = 2 cos(k theta) sin theta$ divides by $2 sin theta$ to give
  $ T_k (cos theta) = cos(k theta) = frac(1, 2) (frac(sin((k + 1) theta), sin theta) - frac(sin((k - 1) theta), sin theta)) = frac(1, 2) (C_k^((1)) (xi) - C_(k - 2)^((1)) (xi)) $
  for all $k gt.eq.slant 2$, while $T_0 = 1 = C_0^((1))$ and $T_1 = xi = (1 / 2) (2 xi) = (1 / 2) C_1^((1))$, proving @eq-ultra-s0. For $lambda gt.eq.slant 1$, differentiate the generating function $(1 - 2 xi t + t^2)^(-lambda)$ with respect to $t$ and combine with the identity $(1 - t^2) (1 - 2 xi t + t^2)^(-(lambda + 1)) = (1 - 2 xi t + t^2)^(-lambda) + 2 t (xi - t) (1 - 2 xi t + t^2)^(-(lambda + 1))$:
  $ (1 - t^2) sum_(k = 0)^oo C_k^((lambda + 1)) (xi) t^k = sum_(k = 0)^oo (1 + frac(k, lambda)) C_k^((lambda)) (xi) t^k. $
  Equating coefficients of $t^k$ gives $(1 + k / lambda) C_k^((lambda)) = C_k^((lambda + 1)) - C_(k - 2)^((lambda + 1))$ (with $C_(-1)^((lambda + 1)) = C_(-2)^((lambda + 1)) = 0$), which divides by $(lambda + k) / lambda$ to establish @eq-ultra-sl for all $k gt.eq.slant 0$.

  *Step 3 (Banded structure).* For each derivative term $0 lt.eq.slant j lt.eq.slant k$, $cal(D)_j$ shifts indices upward by $j$ and each of the $k - j$ conversion factors $cal(S)_r$ shifts upward by $0$ or $+2$, giving combined upper offset $j + 2 (k - j) = 2 k - j lt.eq.slant 2 k$ (maximal at $j = 0$). Multiplication $cal(M)_(a_j)^((k))$ by a degree-$d_a$ polynomial in the $C^((k))$ basis is banded with half-bandwidth at most $d_a$ by the three-term Gegenbauer recurrence (@Olver2013, Section 2.2, pp. 471--472), so every summand has lower bandwidth at most $d_a$ and upper bandwidth at most $2 k + d_a$. Replacing the bottom $k$ high-frequency rows with bounded boundary functionals yields an almost-banded system whose diagonally preconditioned condition number stays $O(1)$ as $N arrow.r oo$ by @Olver2013, Lemmas 4.3--4.4 and Theorem 4.5, pp. 480--481.
]

#remark[
  *Verified correction to @Olver2013, Equation (2.2), p. 467.* In the introductory Chebyshev coefficient integral printed on p. 467 of @Olver2013, the normalization factors $1 / pi$ and $2 / pi$ are swapped between the constant mode $g_0$ and the higher modes $g_k$ ($k gt.eq.slant 1$). Using $T_0 (cos theta) = 1$ and $T_k (cos theta) = cos(k theta)$, exact orthogonality on $[-1, 1]$ with weight $(1 - x^2)^(-1 / 2)$ gives
  $ integral_(-1)^1 frac(T_0 (x)^2, sqrt(1 - x^2)) d x = integral_0^pi 1 d theta = pi, quad integral_(-1)^1 frac(T_k (x)^2, sqrt(1 - x^2)) d x = integral_0^pi cos^2 (k theta) d theta = frac(pi, 2) quad (k gt.eq.slant 1). $
  Therefore the exact Chebyshev coefficients of a function $g(x) = sum_(k = 0)^oo g_k T_k (x)$ are
  $ g_0 = frac(1, pi) integral_(-1)^1 frac(g(x), sqrt(1 - x^2)) d x, quad g_k = frac(2, pi) integral_(-1)^1 frac(g(x) T_k (x), sqrt(1 - x^2)) d x quad (k gt.eq.slant 1). $ <eq-olver-fix>
  Every transform in #name("chebyshev_coefficients"), #name("chebyshev_values"), and #name("ultraspherical_linear_bvp") implements @eq-olver-fix and verifies $g(x) = 1$ ($g_0 = 1$, $g_k = 0$) and $g(x) = T_k (x)$ ($g_k = 1$) to machine roundoff across all four precisions.
] <rem-olver-correction>

#drawing("spectral_vs_collocation", placement: none, width: 100%, caption: [Left: rapid super-algebraic decay of rational Chebyshev coefficients $|a_k|$ on the Korteweg--de Vries solitary wave $u'' = c u - (3 / 2) u^2$ at $c = 1.6$ ($L = 5.0$ reaching #number("kdvSpecCrestErr") crest error against $L = 2.5$ stalled at #number("kdvSpecBadScaleErr")) and the odd Allen--Cahn kink $u'' = u^3 - u$. Right: condition number $kappa(A)$ on the Dirichlet boundary-value problem $u'' + u = f$ on $[-1, 1]$, comparing the diagonally preconditioned ultraspherical operator #name("ultraspherical_linear_bvp") (bounded) against $O(N^4)$ growth for dense Chebyshev collocation.]) <fig-spectral_vs_collocation>
