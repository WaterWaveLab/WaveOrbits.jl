// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#pagebreak(weak: true)

= Worked tutorials <tutorials>

The four progressive tutorials below teach every major computational decision in `WaveOrbits` through five acts each: a hand-checkable baseline, a quantitative nonlinear confrontation, a controlled breakdown showing how a plausible shortcut fails silently, a principled recovery verified with assertions, and a boundary or extended-precision check with explicit units and diagnostics. Every script lives under `docs/examples/` and runs cleanly both standalone (`make tutorials`) and sequentially in one Julia session.

== Periodic orbits, mesh adaptation and Floquet multipliers <tutorial-periodic>

This first tutorial solves the decision problem of choosing collocation degree, adaptive mesh equidistribution, Hamiltonian unfolding, and product-free Floquet extraction on periodic orbits (corresponding to `docs/examples/tut_periodic.jl` and the theoretical proofs in @collocation).

*Act 1 (Hand prediction on Stuart--Landau).* At $p = 0.25$, the Stuart--Landau normal form has exact radius $r = 0.5$, exact period $T = 2 pi$, and exact Floquet multipliers $1$ and $e^(-pi)$.

#example("tut_periodic-1")

*Act 2 (Superconvergence and Van der Pol continuation).* Increasing Gauss--Legendre degree $m in {2, 3, 4}$ confirms orders four, six, and eight on the nonlinear Bratu problem, and continuation follows the Van der Pol relaxation cycle from $mu = 0.5$ to $mu = 3.0$ with both `PALC` and native-jet `ANM`.

#example("tut_periodic-2")

#drawing("tut_periodic_stuart_vdp", placement: none, width: 100%, caption: [Left: Stuart--Landau exact circular cycle with radius $r = 0.5$ and initial point. Right: Van der Pol relaxation phase portraits traced from $mu = 0.2$ to $mu = 5.0$.]) <fig-tut_periodic_stuart_vdp>

*Act 3 (Controlled breakdown on stiff jumps and matrix products).* At $mu = 6.0$, a coarse uniform mesh under-resolves the thin relaxation jump layer while naive direct multiplication of condensed transition matrices loses accuracy in the tiny strongly contracting Floquet multiplier.

#example("tut_periodic-3")

#animation("tut_periodic_anim", caption: [Key frames of the Van der Pol limit cycle deforming from $mu = 0.2$ to $mu = 5.0$ with adapted breakpoints shown beside the growing period $T(mu)$.]) <fig-tut_periodic_anim>

*Act 4 (Principled recovery).* Enabling Russell--Christiansen mesh equidistribution via #name("adapt_mesh") slashes error at the same subinterval count $M$, while periodic QR (#name("floquet_multipliers")) extracts both the trivial unit multiplier and the strongly contracting multiplier cleanly.

#example("tut_periodic-4")

#drawing("tut_periodic_adapt_floquet", placement: none, width: 100%, caption: [Top left: adapted Van der Pol mesh at $mu = 5.0$; top right: non-trivial Floquet multiplier magnitude $|rho| = |mu_2|$ decaying with $mu$; bottom left: conservative nonlinear pendulum period against the exact elliptic integral $4 K(sin^2 (theta_0 / 2))$; bottom right: artificial Hamiltonian unfolding magnitude $|lambda| < 10^(-16)$.]) <fig-tut_periodic_adapt_floquet>

*Act 5 (Hamiltonian unfolding on the nonlinear pendulum).* Passing `HamiltonianUnfolding` to #name("PeriodicOrbitProblem") regularizes the conservative pendulum family with $|lambda| = #number("pendulumUnfoldAbs")$ and recovers the exact elliptic-integral period.

#example("tut_periodic-5")

== Unbounded spectral solvers versus Harmonic Balance <tutorial-spectral-hbm>

This second tutorial guides the choice between unbounded rational Chebyshev bases, banded ultraspherical operators, and native-jet Harmonic Balance for solitary waves, nonlinear frequency-response curves, and time-periodic PDE breathers (`docs/examples/tut_spectral_hbm.jl`, proved in @spectral and @hbm).

*Act 1 (Exact solitary wave, kink, half-line and ultraspherical baselines).* Even $"TB"_32$ recovers the exact Korteweg--de Vries solitary wave, odd $"TB"_32$ recovers the Allen--Cahn kink, $"TL"_24$ solves the half-line boundary-value problem, and #name("ultraspherical_linear_bvp") verifies the corrected Chebyshev coefficients of @rem-olver-correction.

#example("tut_spectral_hbm-1")

*Act 2 (Forced Duffing folds with PALC and native-jet ANM).* Both methods round the lower and upper saddle-node folds of the forced Duffing oscillator to matching frequencies within #number("duffingFoldDiff"), with order-18 `ANM` requiring only #number("duffingAnmFactors") factorizations against #number("duffingPalcFactors") for `PALC`.

#example("tut_spectral_hbm-2")

#drawing("tut_spectral_kdv_scale", placement: none, width: 100%, caption: [Left: Korteweg--de Vries crest error of $"TB"_32$ versus algebraic map scale $L$, showing the four-decade gain from $L = 2.5$ to $L = 5.0$. Right: corresponding spectral tail ratio versus map scale $L$.]) <fig-tut_spectral_kdv_scale>

*Act 3 (Controlled breakdown from poor map scale and under-truncation).* Choosing too small a map scale ($L = 2.5$) degrades $"TB"_32$ crest accuracy by four orders of magnitude, while truncating the half-period-symmetric Van der Pol oscillator at $H = 2$ yields a misleading zero second harmonic whereas checking $H = 3$ exposes the unresolved third-harmonic tail immediately.

#example("tut_spectral_hbm-3")

#animation("tut_spectral_hbm_anim", caption: [Key frames of the discrete eight-site ($Delta x = 3$, periodic nodes $x_j in {-12, -9, dots, 9}$) cubic Klein--Gordon breather $u(x, t)$ oscillating over one period $t / T in [0, 1]$ beside its central-site displacement trace.]) <fig-tut_spectral_hbm_anim>

*Act 4 (Principled recovery and Hill-versus-QR cross-check).* Restoring $L = 5.0$ recovers fourteen-digit solitary-wave accuracy, while increasing $H$ drops the Van der Pol tail ratio and brings #name("hill_floquet_exponents") into agreement with periodic-QR #name("floquet_multipliers") within #number("vdpHillVsQrDiff").

#example("tut_spectral_hbm-4")

#drawing("tut_hbm_duffing_folds", placement: none, width: 100%, caption: [Left: forced Duffing S-shaped frequency-response curve traced across both saddle-node folds by `PALC` and native-jet `ANM`. Right: magnified view covering both folds showing the agreement of both methods within #number("duffingFoldDiff").]) <fig-tut_hbm_duffing_folds>

*Act 5 (Matrix-free PDE breather).* Calling #name("PDEHarmonicBalanceProblem") on the cubic Klein--Gordon equation computes the spatially localized breather with both direct elimination and matrix-free `KrylovBordered` actions.

#example("tut_spectral_hbm-5")

== Homoclinic solitary waves, reversibility and orbit flips <tutorial-homoclinic>

This third tutorial demonstrates how to compute homoclinic solitary waves and heteroclinic fronts accurately with Beyn projection boundary conditions, reversible symmetry, Hamiltonian unfolding, and degeneracy monitors (`docs/examples/tut_homoclinic.jl`, proved in @homoclinic).

*Act 1 (Exact KdV solitary wave and Allen--Cahn kink).* Projection boundary conditions recover both exact profiles cleanly on finite half-lengths with doubled exponential convergence $O(exp(-2 mu T))$.

#example("tut_homoclinic-1")

*Act 2 (`AUTO` demo `rev` across the Belyakov transition).* Tracing the $R_1$ reversible solitary-wave family of @eq-auto-rev detects the exact real-to-focus Belyakov transition at $P = #number("revBelyakovP")$ through the sign change of the `belyakov_stable` test function in #name("homoclinic_test_functions"), complemented by the odd $R_2$ branch on the saddle-focus side.

#example("tut_homoclinic-2")

#drawing("tut_homoclinic_projection", placement: none, width: 100%, caption: [Left: truncation error versus half-length $T$ for the Korteweg--de Vries solitary wave, comparing Beyn projection boundary conditions ($O(e^(-2 mu T))$) against naive fixed-endpoint clamping ($O(e^(-mu T))$). Right: ratio of clamped error to projected error across half-length $T$.]) <fig-tut_homoclinic_projection>

*Act 3 (Controlled breakdown from endpoint clamping).* Replacing Beyn projection boundary conditions with naive clamping $u(plus.minus T) = 0$ at moderate $T = 6$ inflates the truncation error by orders of magnitude at the same grid resolution.

#example("tut_homoclinic-3")

#animation("tut_homoclinic_anim", caption: [Key frames of the reversible $R_1$ solitary wave of `AUTO` demo `rev` sweeping across the Belyakov transition at $P = -2$ beside the imaginary tail frequency $|"Im" lambda|$ lifting off zero.]) <fig-tut_homoclinic_anim>

*Act 4 (Champneys--Groves orbit flip with Hamiltonian unfolding).* Solving the fifth-order Korteweg--de Vries model @eq-cg-kdv via `HamiltonianUnfolding` reproduces @eq-cg-exact to #number("kdvOrbitFlipErr") with unfolding parameter $|lambda| = #number("kdvOrbitFlipUnfold")$ and bounded-adjoint orthogonality $|chevron.l psi, f chevron.r| < 10^(-11)$.

#example("tut_homoclinic-4")

#drawing("tut_homoclinic_rev_kdv", placement: none, width: 100%, caption: [Left: `AUTO` demo `rev` $R_1$ branch crossing $P = -2$ alongside the odd $R_2$ branch continued leftward from $P = 1.0$ to $P = -1.4$ on the saddle-focus side. Right: absolute profile error of the Champneys--Groves fifth-order Korteweg--de Vries strong-tail solution against @eq-cg-exact (the shaded `0` band below the logarithmic axis collects exact machine-zero nodal differences).]) <fig-tut_homoclinic_rev_kdv>

*Act 5 (Extended-precision Schur continuation).* Running #name("continue_schur_basis") and reversible KdV collocation in `Double64` verifies machine-roundoff subspace orthonormality beyond double precision.

#example("tut_homoclinic-5")

== Multi-pulse bound states, hybrid cycles and variational sensitivities <tutorial-multipulse>

This final tutorial combines Lin's multi-pulse branch-switching engine with COCO-style multi-segment chains and coupled variational collocation (`docs/examples/tut_multipulse.jl`, proved in @homoclinic and @multisegment).

*Act 1 (Primary saddle-focus solitary wave and Lin vector).* Computing the primary one-pulse homoclinic wave of $u'''' + P u'' + u - u^2 = 0$ at $P = 1$ together with its normalized #name("bounded_adjoint_solution") supplies the unit Lin vector $Z$ and predicts quantized two-pulse crest-to-crest return times spaced by $pi / omega_"tail"$.

#example("tut_multipulse-1")

*Act 2 (Lin gap landscape).* Sweeping separation $T_1$ through #name("LinMultiPulseProblem") and #name("lin_gap_problem") reveals the oscillatory zeros of $xi_1 (T_1)$ locating distinct two-pulse bound states `2(1)` and `2(2)`.

#example("tut_multipulse-2")

#drawing("tut_multipulse_lin_gap", placement: none, width: 100%, caption: [Left: oscillatory Lin gap function $xi_1 (T_1)$ for $u'''' + u'' + u - u^2 = 0$ at $P = 1$, with shaded bands marking the sign-change brackets around the quantized two-pulse separations #number("linTwoPulseSep1") and #number("linTwoPulseSep2"). Right: the two translated initial primary pulses positioned at separation $T_1 = 5.025$.]) <fig-tut_multipulse_lin_gap>

*Act 3 (Controlled breakdown from off-resonance gluing).* A raw superposition of two primary pulses has zero jump at the section yet leaves a large differential defect; correcting the trajectory at a fixed off-resonance separation exposes a macroscopic nonzero open Lin gap $|xi_1| > 0$ at the Poincaré section.

#example("tut_multipulse-3")

#animation("tut_multipulse_anim", caption: [Key frames of the two-pulse composite segments sweeping separation $T_1$ across the quantized bound states beside the signed Lin gap curve $xi_1 (T_1)$.]) <fig-tut_multipulse_anim>

*Act 4 (Principled recovery via Lin branch switching).* Calling #name("switch_multipulse") drives all gaps below #number("linGapResidual") and locks onto smooth converged two-pulse (`2(1)`, `2(2)`) and three-pulse (`3(1,1)`) bound states.

#example("tut_multipulse-4")

#drawing("tut_multipulse_variational", placement: none, width: 100%, caption: [Left: Stuart--Landau periodic Phase Response Curve computed by #name("VariationalCollocationProblem") against @eq-sl-prc. Right: `parameter_sensitivity` error scaling across `Float32`, `Float64`, `Double64`, and `BigFloat`.]) <fig-tut_multipulse_variational>

*Act 5 (Multi-segment hybrid cycle, PRC and Double64 sensitivity).* The final act solves the piecewise-linear two-segment hybrid periodic orbit, computes the exact Stuart--Landau Phase Response Curve (@eq-sl-prc) via #name("VariationalCollocationProblem"), and verifies `Double64` #name("parameter_sensitivity") to #number("sensDouble64Err").

#example("tut_multipulse-5")
