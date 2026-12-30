<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# WaveOrbits.jl

Adaptive Gauss–Legendre orthogonal collocation, unbounded-domain rational Chebyshev and ultraspherical spectral boundary-value solvers, real Fourier Harmonic Balance with native Taylor-jet continuation, `HomCont`-class homoclinic, heteroclinic, reversible, and Hamiltonian orbit continuation, Lin's multi-pulse solitary-wave branch switching, and multi-segment and variational collocation in Julia.

## Purpose and scope

Nonlinear wave and dynamical-system problems routinely require computing continuous differential orbits rather than purely algebraic equilibria: limit cycles and conservative oscillation families, strongly nonlinear time-periodic PDE breathers and standing waves, solitary waves formulated as homoclinic orbits, bores and fronts formulated as heteroclinic orbits, and multi-pulse bound states emerging near saddle-focus equilibria or orbit-flip bifurcations. The library `WaveOrbits.jl` provides the Layer 0 orbit-discretization and boundary-value continuation engine of the WaterWaveLab Julia ecosystem, sitting directly above `WaterWaveBase.jl` and `WaveContinuation.jl`.

Every continuous orbit problem compiles into a staged `WaveContinuation.ZeroProblem` consumed seamlessly by both predictor-corrector pseudo-arclength continuation (`PALC`) and native Taylor-jet asymptotic-numerical continuation (`ANM`). Four complementary clean-room discretization engines share one uniform interface across `Float32`, `Float64`, `Double64`, and arbitrary-precision `BigFloat`:

- **Adaptive piecewise-polynomial Gauss–Legendre orthogonal collocation** (`CollocationMesh`, `CollocationDiscretization`, `OrbitBVPProblem`, `PeriodicOrbitProblem`, `solve_orbit`, `continue_orbit`): superconvergent `O(h^{2m})` endpoint and period accuracy at Gaussian points (de Boor and Swartz 1973; Ascher, Mattheij, and Russell 1995), `O(M)` local stage condensation (`condense_collocation_blocks`, `solve_collocation_linear`), Russell–Christiansen mesh equidistribution (`estimate_mesh_error`, `adapt_mesh`; Russell and Christiansen 1978), integral and Poincaré phase conditions, Muñoz-Almaraz–Doedel Hamiltonian unfolding (Muñoz-Almaraz et al. 2003), and product-free periodic-QR Floquet multipliers (`monodromy_matrix`, `floquet_multipliers`; Fairgrieve and Jepson 1991; Watkins 2005).
- **Unbounded-domain and finite-interval spectral boundary-value solvers** (`RationalChebyshevTB`, `RationalChebyshevTL`, `UltrasphericalBVP`, `SpectralBVPProblem`, `solve_spectral_bvp`, `ultraspherical_linear_bvp`): algebraic-mapped rational Chebyshev bases on `(−∞, ∞)` with `:full`, `:even`, and `:odd` parity and on `[0, ∞)` (Boyd 1987, 2001), paired with Olver–Townsend sparse ultraspherical operators `D_λ` and `S_λ` (Olver and Townsend 2013, honoring the verified normalization correction in Equation 2.2 on p. 467).
- **Real Fourier Harmonic Balance (`HBM`) for ODEs and time-periodic PDEs** (`HarmonicBalanceDiscretization`, `HarmonicBalanceProblem`, `PDEHarmonicBalanceProblem`, `solve_hbm`, `hill_floquet_exponents`): Alternating Frequency–Time transforms combining `FFTW` for `Float32`/`Float64` with exact generic real Fourier transforms for `Double64`, `BigFloat`, and `ContinuationJet` so high-order `ANM` traces forced and autonomous periodic branches without manual quadratic recasting (Cochelin and Vergez 2009; Karkar 2012), matrix-free `KrylovBordered` support for 1D/2D PDE breathers (Uecker 2019), and frequency-domain Hill Floquet exponents (Lazarus and Thomas 2010; Detroux et al. 2015; Krack and Gross 2019).
- **`HomCont`-class connecting orbits, Lin multi-pulse switching, and COCO multi-segment and variational collocation** (`asymptotic_eigenspace`, `continue_schur_basis`, `ReversibleSymmetry`, `HomoclinicProblem`, `HeteroclinicProblem`, `solve_connecting_orbit`, `bounded_adjoint_solution`, `homoclinic_test_functions`, `LinMultiPulseProblem`, `switch_multipulse`, `MultiSegmentProblem`, `VariationalCollocationProblem`, `parameter_sensitivity`): asymptotic projection boundary conditions (Beyn 1990), smooth real Schur subspace continuation, `R₁`/`R₂` reversible reduction (Champneys 1998), codimension-two homoclinic degeneracy monitors (Champneys and Kuznetsov 1994; Champneys, Kuznetsov, and Sandstede 1996; Champneys and Sandstede 2007), Lin's gap-closing multi-pulse switching on fifth-order KdV and Kawahara solitary waves (Lin 1990; Champneys and Groves 1997; Oldeman, Champneys, and Krauskopf 2003; Buffoni, Champneys, and Toland 1996), and multi-segment chains and coupled tangent/adjoint/optimal-control collocation (Dankowicz and Schilder 2013, Chapters 9–10; Ahsan et al. 2022).

## Installation

Use Julia 1.10 or later. Run this command once from any folder to add the WaterWaveLab Julia registry and install `WaveOrbits`.

```sh
julia --project=@orbits -e '
  using Pkg
  Pkg.Registry.add("General")
  Pkg.Registry.add(Pkg.RegistrySpec(
      url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
  Pkg.add("WaveOrbits")'
```

Start Julia with `julia --project=@orbits`. The [manual](https://waterwavelab.org/docs/WaveOrbits/manual.pdf) proves every algorithm and water-wave orbit benchmark, and the [online pages](https://waterwavelab.org/docs/WaveOrbits/) provide searchable documentation, plain-text copies for AI agents, an eight-formulation model catalogue, and four progressive five-act illustrated and animated tutorials.

## Quick start

Solve the exact Korteweg–de Vries solitary wave `u'' = c u − (3/2) u²` directly on the infinite line `(−∞, ∞)` with an even rational Chebyshev basis and verify the exact crest height `u(0) = c`.

```julia
using WaveOrbits

basis = RationalChebyshevTB(32; L = 5.0, parity = :even)
prob = SpectralBVPProblem(
    (U, ops, c) -> ops.D2 * U[1, :] .- c .* U[1, :] .+ 1.5 .* (U[1, :] .^ 2);
    state_dim = 1,
)
x = spectral_nodes(basis)
guess = reshape(1.4 .* sech.(0.5 .* x) .^ 2, 1, :)
sol = solve_spectral_bvp(prob, basis, guess, 1.6)
(converged = sol.converged, crest = round(spectral_evaluate(sol, 0.0)[1]; digits = 12))
```

## Documentation, tutorials, and testing

The library ships synchronized human and agent documentation: a downloadable Typst mathematical manual (`docs/build/manual.pdf`, with full proofs, literature corrections, and verified orbit benchmarks), searchable online web pages with plain-text copies (`docs/build/*.md`), an eight-formulation model catalogue (`docs/models.json`), an agent guide ([AGENTS.md](AGENTS.md)), a machine-readable overview ([llms.txt](llms.txt)), and four progressive five-act assertion-checked tutorials (`docs/examples/tut_periodic.jl`, `tut_spectral_hbm.jl`, `tut_homoclinic.jl`, and `tut_multipulse.jl`). Run `make test` for the full verification suite, `make tutorials` to execute all four tutorials standalone, and `make measure docs check` to regenerate numerical tables, vector figures, synchronized animations, web pages, and the PDF manual.

## Licensing and support

The package is released under the GNU Affero General Public License v3.0 only ([LICENSE](LICENSE)), with an optional commercial licence available for closed-source distribution ([COMMERCIAL.md](COMMERCIAL.md)). Voluntary support options are described in [SUPPORT.md](SUPPORT.md), citation metadata live in [CITATION.cff](CITATION.cff), and validation evidence is summarised in [VALIDATION.md](VALIDATION.md).
