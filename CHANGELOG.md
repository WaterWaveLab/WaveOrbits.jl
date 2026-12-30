<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Changelog

All notable changes to `WaveOrbits.jl` are recorded here in reverse chronological order.

## [0.1.0] - 2026-12-30

Initial release of `WaveOrbits.jl` under `AGPL-3.0-only` (with optional commercial licence through Eudaemonic Enterprises Inc., EE Inc).

### Added

- Shared orbit types, generic-precision Householder QR, Francis real Schur decomposition with Bartels–Stewart block reordering, and Gauss–Legendre and Gauss–Lobatto quadrature and barycentric Lagrange differentiation across `Float32`, `Float64`, `Double64`, and `BigFloat`.
- Adaptive piecewise-polynomial Gauss–Legendre orthogonal collocation (`OrbitBVPProblem`, `PeriodicOrbitProblem`) with `O(M)` local stage condensation, Russell–Christiansen mesh equidistribution (`adapt_mesh`), Muñoz-Almaraz–Doedel Hamiltonian unfolding, native `ContinuationJet` compatibility for `WaveContinuation.ANM`, and Fairgrieve–Jepson / Watkins product-free periodic-QR Floquet multipliers (`floquet_multipliers`).
- Unbounded-domain rational Chebyshev (`RationalChebyshevTB` with `:full`, `:even`, and `:odd` parity; `RationalChebyshevTL`) and Olver–Townsend ultraspherical (`UltrasphericalBVP`, `ultraspherical_linear_bvp`, honoring the verified Eq. 2.2 normalization correction) spectral boundary-value solvers.
- Real Fourier Harmonic Balance (`HarmonicBalanceProblem`, `PDEHarmonicBalanceProblem`) with dual `FFTW`, extended-precision, and native `ContinuationJet` Alternating Frequency–Time transforms, matrix-free `KrylovBordered` support for time-periodic PDE breathers, and Hill-matrix Floquet exponents (`hill_floquet_exponents`).
- `HomCont`-class homoclinic and heteroclinic continuation (`HomoclinicProblem`, `HeteroclinicProblem`, `asymptotic_eigenspace`, `continue_schur_basis`), `R₁`/`R₂` reversible reduction (`ReversibleSymmetry`), bounded adjoint solutions (`bounded_adjoint_solution`), codimension-two homoclinic test functions (`homoclinic_test_functions`), and Lin's method multi-pulse branch switching (`LinMultiPulseProblem`, `lin_gap_problem`, `switch_multipulse`), verified on `AUTO-07p` demos `rev` and `kdv` (Champneys and Groves 1997, documenting the fourth-derivative misprint on p. 258 of the `AUTO-07p` manual) and Kawahara multi-pulse solitary waves.
- COCO-style multi-segment connecting-orbit collocation (`SegmentSpec`, `MultiSegmentProblem`, `solve_multisegment`, `continue_multisegment`) and coupled tangent, adjoint, and boundary-value optimal-control variational collocation (`VariationalCollocationProblem`, `solve_variational`, `parameter_sensitivity`).
- Complete two-form human and AI-agent documentation: printable Typst mathematical manual with full proofs, eleven searchable web pages with plain-text Markdown twins, eight-formulation model catalogue, verified bibliography, house-style vector figures, and four progressive five-act illustrated and animated tutorials.
