<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Guide for software agents using WaveOrbits.jl

This guide explains how an autonomous software agent builds, solves, continues, verifies, and troubleshoots differential-equation boundary-value orbits using `WaveOrbits.jl` without relying on visual plots. Every routine returns structured named results, checks dimensional and algebraic compatibility explicitly, and preserves the element type of the supplied state and parameter (`Float32`, `Float64`, `Double64`, and `BigFloat`).

## Scope boundary and dependencies

Use `WaveOrbits.jl` strictly for continuous differential-equation orbits discretized as boundary-value problems: two-point orbit segments, autonomous and forced periodic orbits, Floquet multipliers, unbounded-domain rational Chebyshev and finite-interval ultraspherical spectral boundary-value problems, real Fourier Harmonic Balance for ODEs and time-periodic PDE breathers, homoclinic and heteroclinic connecting orbits with asymptotic projection boundary conditions, reversible `R₁`/`R₂` reduction, Hamiltonian unfolding, codimension-two homoclinic test functions, Lin's multi-pulse branch switching, multi-segment connecting chains, and coupled variational or adjoint collocation. Core runtime dependencies are `WaterWaveBase`, `WaveContinuation`, `AbstractFFTs`, `FFTW`, `LinearAlgebra`, and `SparseArrays`. Local equilibrium and cycle codimension-two normal forms, multi-parameter invariant manifolds and tori, and chaotic unstable periodic orbit shooting lie outside this library's scope, keeping `WaveOrbits.jl` focused on one-parameter boundary-value orbit discretization and continuation.

## Choosing the right engine

Select the discretization matching the orbit geometry before writing code:

1. **Smooth solitary waves or fronts on `(-∞, ∞)` or `[0, ∞)`**: choose `RationalChebyshevTB(N; L, parity = :even | :odd | :full)` or `RationalChebyshevTL(N; L)` with `SpectralBVPProblem` and `solve_spectral_bvp`. Inspect `sol.tail_ratio`: if `tail_ratio > 1e-8`, increase `N` or adjust the map scale `L` (for a `sech(A x)` pulse, Boyd 2001 Section 17.14 gives the asymptotic optimum `L ≈ 1.07 N^(1/3) / A`).
2. **General periodic orbits, stiff relaxation cycles, or boundary layers**: choose `CollocationDiscretization(M, m; base_nodes = :lobatto, linear_solver = :condensed)` with `OrbitBVPProblem` or `PeriodicOrbitProblem`. Use `adapt = true` in `solve_orbit` or `adapt_mesh(seg)` whenever sharp gradients appear, and compute Floquet multipliers with `floquet_multipliers(prob, seg)` (never multiply transition matrices directly).
3. **Smooth nonlinear oscillators or time-periodic 1D/2D PDE breathers**: choose `HarmonicBalanceDiscretization(H)` with `HarmonicBalanceProblem` or `PDEHarmonicBalanceProblem`. Because the Alternating Frequency–Time transform supports `ContinuationJet`, `WaveContinuation.ANM` traces smooth frequency-response folds in far fewer factorizations than `PALC`; for large spatial grids use `KrylovBordered()` via the built-in matrix-free `jvp`.
4. **Homoclinic/heteroclinic orbits, reversible waves, and multi-pulse trees**: choose `HomoclinicProblem` or `HeteroclinicProblem` with `solve_connecting_orbit`, `bounded_adjoint_solution`, `homoclinic_test_functions`, and `switch_multipulse`. For reversible 4D systems (`R² = I`, `dim Fix(R) = 2`), passing `reversibility = ReversibleSymmetry(R)` yields a square codimension-zero half-interval problem without unfolding; for non-symmetric conservative waves pass `unfolding = HamiltonianUnfolding(...)` and verify `abs(only(sol.unfolding)) < 1e-12`.
5. **Coupled chains, hybrid cycles, Floquet bundles, PRCs, and optimal control**: choose `MultiSegmentProblem` (`SegmentSpec`, `solve_multisegment`, `continue_multisegment`), `VariationalCollocationProblem` (`solve_variational`), or `parameter_sensitivity`.

```julia
using WaveOrbits

basis = RationalChebyshevTB(32; L = 5.0, parity = :even)
prob = SpectralBVPProblem(
    (U, ops, c) -> ops.D2 * U[1, :] .- c .* U[1, :] .+ 1.5 .* (U[1, :] .^ 2);
    state_dim = 1,
)
x = spectral_nodes(basis)
sol = solve_spectral_bvp(prob, basis, reshape(1.4 .* sech.(0.5 .* x) .^ 2, 1, :), 1.6)
@assert sol.converged && abs(spectral_evaluate(sol, 0.0)[1] - 1.6) < 1e-12
```

## Exact field contracts and error semantics

Inspect these exact return structures rather than guessing field names:

- `OrbitSegment{T}` exposes `mesh`, `base_nodes`, `values` (size `d × (M*m + 1)`), `period`, `parameter`, `aux_params`, `residual_norm`, `mesh_error`, `converged`, and `metadata`.
- `PeriodicOrbit{T}` wraps `segment`, `floquet_multipliers`, and `unfolding`.
- `ConnectingOrbit{T}` exposes `kind`, `segment`, `u_minus`, `u_plus`, `unstable_basis`, `stable_basis`, `eigvals_minus`, `eigvals_plus`, `unfolding`, and `degeneracies`.
- `SpectralOrbitSolution{T, B}` exposes `basis`, `nodes`, `values`, `coefficients`, `parameter`, `aux_params`, `residual_norm`, `tail_ratio`, and `converged`.
- `HBMSolution{T}` exposes `harmonics`, `state_dim`, `omega`, `period`, `a0`, `acos`, `asin`, `parameter`, `aux_params`, `residual_norm`, `tail_ratio`, `converged`, and `n_samples`.
- `MultiSegmentOrbit{T}` exposes `segments`, `parameter`, `aux_params`, `residual_norm`, `converged`, and `metadata`.
- `VariationalOrbit{T}` exposes `kind`, `state`, `variation`, `multiplier`, `residual_norm`, and `converged`.
- `OrbitBranch{T, S}` wraps `branch::WaveBranch{T}`, `orbits::Vector{S}`, and `mesh_adaptations::Int`.

Always verify `sol.converged` and `sol.residual_norm` before continuing a branch, confirm the trivial unit Floquet multiplier `|μ - 1|` on autonomous periodic orbits, and verify `abs(λ) < 1e-12` for artificial Hamiltonian unfolding parameters. For complete assertion-checked workflows, read `docs/build/llms.txt`, `docs/build/*.md`, or run the four tutorials under `docs/examples/` (`tut_periodic.jl`, `tut_spectral_hbm.jl`, `tut_homoclinic.jl`, and `tut_multipulse.jl`).
