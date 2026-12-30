---
name: wave-orbits
description: Discretize, adapt, continue, and verify periodic orbits, PDE breathers, homoclinic solitary waves, heteroclinic fronts, multi-pulse bound states, and multi-segment or variational differential-equation orbits in Julia with WaveOrbits.
---
<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Compute and continue differential-equation orbits

Use Julia 1.10 or later with `WaveOrbits` installed (see [README.md](../../README.md)). Consult the [built plain-text reading list](../build/llms.txt), the [built Markdown tutorials](../build/tutorial-periodic.md), the [worked programs](../examples), the [numerical checks](../../VALIDATION.md), and the [mathematical manual](../manual/manual.typ) (or the online pages at `https://waterwavelab.org/docs/WaveOrbits/`).

## Periodic orbits and adaptive Gauss–Legendre collocation

Wrap an ODE in `OrbitBVPProblem` or `PeriodicOrbitProblem` and choose `CollocationDiscretization(M, m)`. Call `solve_orbit(prob, guess, p; disc, adapt = true)` to solve with Russell–Christiansen mesh equidistribution, or `continue_orbit(prob, guess, p0, PALC())` / `ANM()` to follow a branch. Extract stability with `floquet_multipliers(prob, seg)` (periodic QR on the condensed interval factors, avoiding matrix-product overflow) and verify that one multiplier lies at `1` on autonomous cycles. For conservative systems, supply `unfolding = HamiltonianUnfolding(...)` and verify `abs(only(sol.unfolding)) < 1e-12`.

## Unbounded spectral BVPs and Harmonic Balance

For smooth solitary waves and fronts on `(-∞, ∞)` or `[0, ∞)`, pair `SpectralBVPProblem` with `RationalChebyshevTB(N; L, parity)` or `RationalChebyshevTL(N; L)` and call `solve_spectral_bvp`; inspect `sol.tail_ratio` and adjust `L` until spectral decay reaches target precision. On finite intervals use `UltrasphericalBVP` or `ultraspherical_linear_bvp`. For smooth periodic oscillators and 1D/2D PDE breathers, use `HarmonicBalanceDiscretization(H)` with `HarmonicBalanceProblem` or `PDEHarmonicBalanceProblem`, trace folds via `build_zero_problem` under `ANM()` (using native `ContinuationJet` AFT transforms without manual recasting) or `PALC(; linear_solver = KrylovBordered())`, and compute stability via `hill_floquet_exponents`.

## Homoclinic, reversible, Hamiltonian, and Lin multi-pulse orbits

Define `HomoclinicProblem` or `HeteroclinicProblem` with `half_length = T`. For reversible 4D systems (`R² = I`, `dim Fix(R) = 2`), pass `reversibility = ReversibleSymmetry(R)` for a codimension-zero half-interval solve; for non-symmetric conservative systems pass `unfolding = HamiltonianUnfolding(...)`. Solve with `solve_connecting_orbit`, compute the bounded adjoint with `bounded_adjoint_solution(prob, orbit)`, inspect codimension-two monitors with `homoclinic_test_functions(prob, orbit; adjoint)`, and switch onto 2-pulse and 3-pulse bound states using `switch_multipulse(prob, primary, n_pulses, disc; separations = ...)`.

## Multi-segment and coupled variational collocation

Use `MultiSegmentProblem([SegmentSpec(...), ...], coupling)` with `solve_multisegment` and `continue_multisegment` for hybrid periodic orbits and heteroclinic cycles. Use `VariationalCollocationProblem` (`kind = :tangent`, `:adjoint`, or `:optimal_control`) with `solve_variational` for Floquet eigenbundles, periodic Phase Response Curves, and boundary-value optimal control, or `parameter_sensitivity` for exact linear parameter sensitivities `∂u/∂p`.
