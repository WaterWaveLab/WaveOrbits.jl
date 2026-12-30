<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Validation and verification record

Check WaveOrbits against exact profiles, measured convergence rates and independent calculations of the same physical quantities.

A small residual establishes how closely a computed state satisfies its discrete equations. The tests also compare observables after changing the mesh, the truncation length, the number of harmonics or the arithmetic precision. The [worked examples](docs/examples/) reproduce the numerical checks below. The [shared bibliography](docs/refs.bib) identifies each cited source.

## Reproduce the checks

Start in the WaveOrbits package directory with the local dependencies available as specified in [the test project](test/Project.toml). Instantiate both environments before running the suite.

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate()'
make test
```

The [test driver](test/runtests.jl) also accepts group names. For example, run the connecting orbits and cross-precision checks together with

```sh
julia --startup-file=no --project=test test/runtests.jl homoclinic precision
```

The following measurements come from the full seven-group verification suite (`1,364` passing checks on both Julia 1.10.14 and Julia 1.13.6, covering collocation, spectral and harmonic balance, homoclinic and multi-pulse connections, multi-segment and variational systems, cross-precision arithmetic, regression checks, and reader documentation tests), together with the first example and all four tutorials run in sequence in one Julia 1.13.6 session with a single BLAS thread. The scripts assert error bounds before reporting their results. Values here are rounded for comparison. The acceptance criteria in the linked programs allow for differences in rounding across machines.

## Check a known crest first

The [first example](docs/examples/first.jl) computes the dimensionless solitary wave of [Korteweg1895](@cite) at speed `c = 1.6`. The exact profile `u(x) = c / cosh²(√c x / 2)` gives the crest without using either numerical solver. The even rational basis of [Boyd1987a](@cite) with 32 modes and scale five gave an absolute crest error of `1.67 × 10⁻¹⁴` (`1.64 × 10⁻¹⁴` in the spectral tutorial). The last coefficients had a relative size of `7.57 × 10⁻¹²`. The two numbers measure different properties of the approximation.

## Collocation, phase and stability

The [collocation tests](test/collocation.jl) compare condensed, sparse and dense solves and check the state and parameter derivatives against Taylor coefficients. On the Bratu family of [Boyd2003a](@cite) the slope at mesh breakpoints tests the order predicted by [Ascher1995b](@cite), Section 5.4. The [periodic tutorial](docs/examples/tut_periodic.jl) measured orders `3.99`, `6.00` and `7.98` for degrees two, three and four by doubling the interval count from eight to sixteen.

The Stuart–Landau circle in the Hopf normal form of [Kuznetsov2023a](@cite) has radius one half, period `2π` and multipliers `1` and `exp(−π)`. For the Van der Pol oscillator of [Hairer1993a](@cite), Section I.16, the tutorial separates errors in the orbit from loss of the contracting direction in the matrix product. At `μ = 6` two redistributions of twenty intervals reduced the period error by a factor of 456. On the finer reference mesh periodic QR following [Watkins2005](@cite) returned a small multiplier of `1.5560 × 10⁻⁵²`, matching Liouville's trace formula from [Kuznetsov2023a](@cite), p. 32, while explicit multiplication underflowed the contracting multiplier to zero.

The conservative pendulum supplies an energy check on the unfolding of [Munoz-Almaraz2003](@cite). At an amplitude of one radian, independent quadrature of the energy equation gave a period within `1.78 × 10⁻¹⁵` of the computed period and the unfolding coefficient had magnitude `8.62 × 10⁻¹⁸`.

## Spectral representation and periodic forcing

The [spectral and harmonic balance tests](test/spectral_hbm.jl) differentiate representable functions on the full and parity-reduced grids of [Boyd1987a](@cite) and the half-line grid of [Boyd1987](@cite). Direct differentiation through fourth order checks the map factors. On the finite interval, the polynomial `1 + x + x²` has Chebyshev coefficients `1.5, 1, 0.5`. This checks the constant-mode convention against the correction to [Olver2013](@cite), equation (2.2).

The [spectral tutorial](docs/examples/tut_spectral_hbm.jl) deliberately shortens the map scale and tests a harmonic cutoff that hides a nonzero odd mode. The forced Duffing problem uses the Fourier projection of [Karkar2012](@cite). With five harmonics, pseudo-arclength continuation following [Allgower2003](@cite) and Taylor continuation following [Cochelin1994](@cite) found turns at angular frequencies `1.13367655` and `1.16822410`. Their maximum difference was below `10⁻¹²` on this common discretisation.

For a spatially discretised cubic Klein–Gordon breather the tutorial compares a Krylov continuation step based on [Saad1986](@cite) with a direct correction at the resulting amplitude. The packed states agreed within `10⁻⁹`. This checks the spatial operator action and the linear solve. A continuum accuracy study would also need spatial refinement.

## Connections and reversible waves

The [connection tests](test/homoclinic.jl) check the projection normals on a nonnormal matrix and compare full Hamiltonian and reversible half-interval KdV solutions with the exact profile. The maximum nodal state error must be below `10⁻¹⁰` and the Hamiltonian unfolding magnitude below `10⁻¹²`. The kink described by Nepomnyashchy in [Colinet2010](@cite), p. 76, is tested with both fixed and solved endpoints.

The [solitary wave tutorial](docs/examples/tut_homoclinic.jl) measures the truncation error of the projections in [BEYN1990](@cite). Increasing the half-length from six to seven gave logarithmic decay rates of `2.0054` for the pulse and `2.8276` for the kink, close to `2` and `2√2`. Clamping the pulse endpoint gave a rate of `0.9969`.

The reversible example in [Doedel2012](@cite), Chapter 26, has double real roots at `P = −2` and double imaginary roots at `P = 2`. The even branch crosses the first collision. The odd branch is checked in the saddle-focus regime. The exact strong-tail branch of [Champneys1997](@cite) tests the canonical variables and the bounded adjoint of [Champneys2007](@cite). The profile error was `2.22 × 10⁻¹³`, the unfolding magnitude was `9.38 × 10⁻¹⁷`, and the absolute mean pairing with the tangent was `3.18 × 10⁻¹⁵`.

## Joined pulses and sensitivity

The [multi-pulse tutorial](docs/examples/tut_multipulse.jl) solves the open gap equations of [Lin1990](@cite) and [OLDEMAN2003](@cite) before freeing the return times. At unit load in the quadratic model of [Buffoni1996](@cite), the two pairs had separations `5.046228` and `7.943981`. The triplet had two separations of `5.029419`. The largest closed gap was `3.06 × 10⁻¹⁵` and the maximum joined residual was `2.83 × 10⁻¹⁴`. The connection tests also evaluate the differential equations again at every Gauss point on the combined mesh and compute two-pulse and three-pulse solutions away from the exact fifth-order orbit flip.

The [multiple segment and variation tests](test/multisegment_variational.jl) use the coupled equations of [Dankowicz2013](@cite), Chapters 9 and 10. They check event times, the radial multiplier, a periodic adjoint, an optimal-control boundary condition and the derivative of `exp(p t)` at fixed time. In the tutorial the largest phase response error was `1.86 × 10⁻¹¹` and the `Double64` endpoint sensitivity error was about `3 × 10⁻²⁴`.

## Precision, independent solvers and reader checks

The [precision tests](test/precision.jl) exercise Gauss quadrature, polynomial differentiation and Schur orthogonality in `Float32`, `Float64`, `Double64` and `BigFloat`. They compare the KdV profile computed by spectral and reversible collocation methods. On the Van der Pol cycle the independent comparison converts a Hill exponent to a multiplier over one period. The tutorial measured a maximum difference of `1.38 × 10⁻¹⁰` in multiplier magnitudes at fourteen harmonics.

The [reader tests](test/readers.jl) check help coverage, doctests, package quality, explicit imports, compact displays and runnable Julia blocks in the repository guides. To regenerate the measurements and check both editions of the documentation, follow the [build instructions](docs/README.md) and run

```sh
make tutorials
make measure
make docs
make check
```

The [online reference](docs/src/index.md) and [mathematical manual](docs/manual/manual.typ) use the same examples, tables and figures. When investigating a discrepancy, compare the underlying sampled values before comparing the rounded text.
