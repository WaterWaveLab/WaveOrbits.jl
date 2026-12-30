// Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
#import "/WaterWaveDocs/manual.typ": *
#set cite(form: "prose")
#show: manual.with(
  subtitle: "Continuous orbits, breathers, solitary waves and multi-pulse bound states",
  opening: [
    Continuous differential orbits of nonlinear wave models cannot be solved by algebraic root finding alone: stiff limit cycles form thin jump layers, solitary waves decay exponentially on unbounded domains, breathers couple many Fourier harmonics, and multi-pulse bound states bifurcate near saddle-focus equilibria. Below, `WaveOrbits` packs Gauss--Legendre breakpoints automatically into the relaxation jump of a stiff Van der Pol cycle and branches from a primary solitary wave onto smooth two- and three-pulse bound states.

    #drawing("hero_orbits", placement: none, width: 78%, caption: [Left: stiff Van der Pol limit cycle $u'_1 = u_2$, $u'_2 = mu (1 - u_1^2) u_2 - u_1$ at $mu = 6$ on an equidistributed Gauss--Legendre mesh concentrating breakpoints in the fast jump layer. Right: primary solitary wave of $u'''' + u'' + u - u^2 = 0$ alongside Lin-switched two-pulse $2(1)$ and three-pulse $3(1,1)$ bound states.]) <fig-hero_orbits>

    Six pillars unify differential-orbit continuation across arbitrary precision: superconvergent Gauss--Legendre collocation with $O(M)$ condensation, mesh equidistribution, and periodic-QR Floquet multipliers; unbounded rational Chebyshev and ultraspherical spectral operators (correcting Equation (2.2) of @Olver2013); Harmonic Balance with native Taylor-jet `ANM` and Hill stability; asymptotic projection, Riccati--Sylvester subspace continuation, reversible reduction, Hamiltonian unfolding, and Lin multi-pulse switching (proving strong-tail decay along the Champneys--Groves branch and documenting a misprint in @Doedel2012, Section 27.3); multi-segment and variational collocation; and four illustrated tutorials.
  ],
  guide: [
    #v(1.5mm)
    Start with @overview for the notation, quick start, and formulations; read @collocation through @multisegment for proofs and numerical verifications of each engine, @models for the complete eight-formulation catalogue, and @tutorials for four worked five-act tutorials.
  ],
)

= Following continuous differential orbits <overview>

Every continuous orbit computed by this library satisfies a smooth nonlinear differential equation cast as a staged boundary-value problem whose geometry, tail behavior, and symmetry select the fastest accurate discretization. Whether the target is a limit cycle of an oscillator, a standing wave or breather of a dispersive partial differential equation, a solitary wave on the real line, a heteroclinic bore connecting distinct states, or a multi-pulse bound state, the discrete residual compiles into one `WaveContinuation.ZeroProblem` (the shared residual-and-Jacobian container of `WaveContinuation.jl`) accepted seamlessly by both adaptive pseudo-arclength continuation (`PALC`) and native Taylor-jet asymptotic numerical continuation (`ANM`, powered by the univariate truncated Taylor-series number type `WaveContinuation.ContinuationJet`).

== First solitary wave in ten lines <quickstart>

Install Julia 1.10 or later, activate an environment pointing at `WaveOrbits`, and solve the exact Korteweg--de Vries solitary-wave equation $u'' = c u - (3 / 2) u^2$ at speed $c = 1.6$ directly on the infinite line $(-oo, oo)$ using an even rational Chebyshev basis of thirty-two modes, recovering the exact crest height $u(0) = c = 1.6$ to fourteen digits (absolute error $1.665 times 10^(-14)$ on this perturbed seed, matching the $1.643 times 10^(-14)$ floor of the spectral tutorial cross-check).

#example("first")

Every exported routine preserves the caller's floating-point type (`Float32`, `Float64`, double-double `Double64`, or arbitrary-precision `BigFloat`) in its returned orbit arrays, periods, and parameters, while passing generic `WaveContinuation.ContinuationJet` series cleanly through collocation, spectral, and Alternating Frequency--Time Harmonic Balance residuals so high-order `ANM` continuation runs without manual quadratic recasting. All coordinates, periods, and tolerances stay in the caller's physical or dimensionless units.

== Promises and roadmap of this manual

This manual makes six concrete promises and keeps each one at its named chapter. First, @collocation proves $O(h^(2 m))$ Gauss--Legendre breakpoint superconvergence, $O(M)$ local stage condensation, Russell--Christiansen mesh equidistribution, Muñoz-Almaraz--Doedel Hamiltonian unfolding, and product-free periodic-QR Floquet multipliers (@thm-superconvergence through @thm-periodic-qr). Second, @spectral derives unbounded rational Chebyshev ($"TB"_n$ and $"TL"_n$) and Olver--Townsend ultraspherical ($C^((lambda))$) operators, corrects the swapped factor pair in Equation (2.2) of @Olver2013 (@rem-olver-correction), and cross-checks spectral waves against collocation. Third, @hbm proves the Alternating Frequency--Time dealiasing threshold and Hill-matrix Floquet equivalence (@thm-aft-dealiasing and @thm-hill-floquet), comparing `PALC` against native-jet `ANM` on forced Duffing folds (#number("duffingAnmFactors") against #number("duffingPalcFactors") factorizations) and solving spatially discretized time-periodic Klein--Gordon breathers matrix-free. Fourth, @homoclinic proves Beyn's exponential projection bound alongside analytic Riccati--Sylvester subspace continuation across eigenvalue collisions (@eq-sylvester-lift), proves the exact Belyakov transition at $P = -2$, proves strong-tail decay along the exact Champneys--Groves fifth-order Korteweg--de Vries branch (@thm-cg-orbit-flip), documents the fourth-derivative misprint on p. 258 of @Doedel2012 (@rem-doedel-erratum), proves bounded-adjoint orthogonality (@thm-bounded-adjoint), and establishes Lin's multi-pulse gap equations (@thm-lin-gap). Fifth, @multisegment develops COCO-style multi-segment chains and coupled tangent, adjoint, and optimal-control collocation (@thm-hybrid-cycle through @thm-variational-sensitivity). Sixth, @tutorials walks both human readers and software agents through four five-act, assertion-checked tutorials, rendered here with synchronized multi-panel vector key-frame montages (and interactive looping animations on the companion web pages). Local codimension-two equilibrium normal forms and multi-parameter invariant manifolds lie outside this scope, keeping this library dedicated to one-parameter differential orbits.

== Shared notation

The table below fixes the shared notation in dimensionless form (`1` denotes a dimensionless quantity; every solver preserves physical units when dimensional equations are passed). Chapter-local parameters such as Van der Pol stiffness $mu$, ultraspherical order $lambda$, and condensed block factors are defined explicitly where they first appear.

#notation(key: "orbits")

== Formulations at a glance

Eight canonical orbit formulations organize `WaveOrbits`, spanning piecewise collocation, unbounded and ultraspherical spectral solvers, Harmonic Balance, connecting orbits, reversible and Hamiltonian solitary waves, Lin multi-pulse branch switching, and multi-segment or variational collocation. Full symbol tables, conservation identities, exact analytical benchmarks, and primary literature credits appear in @models.

#models()

#include "collocation.typ"
#include "spectral.typ"
#include "hbm.typ"
#include "homoclinic.typ"
#include "multisegment.typ"
#include "models.typ"
#include "tutorials.typ"
#pagebreak()
= Julia names and sources
#reference()
#pagebreak()
#heading(level: 2, numbering: none, outlined: false)[Sources]
#bibliography("/refs.bib", style: "/WaterWaveDocs/references.csl", title: none)
