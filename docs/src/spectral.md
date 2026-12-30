<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Spectral boundary value problems

Represent a smooth profile on the line, the half-line or a finite interval and check its physical derivatives and coefficient decay.

The [spectral tutorial](tutorial-spectral-hbm.md) tests parity on a pulse and a front, then changes the map length while holding the mode count fixed. See [spectral](@manual) for the operators and their derivation.

## Select the domain and symmetry

For the whole line, the rational basis of [Boyd1987a](@cite) uses the map and functions

```math
x=L\frac{\cos\theta}{\sin\theta}, \quad 0<\theta<\pi, \quad \mathrm{TB}_{k}(x)=\cos(k\theta).
```

The scale ``L>0`` has the units of ``x``. With `parity = :full` the grid spans both signs of ``x``. With `:even` or `:odd` the solver keeps the positive half of a grid twice as large and selects the corresponding modes. The origin need not be a node. Evaluate the interpolant there when checking a crest.

For a half-line starting at zero, the map of [Boyd1987](@cite) is ``x=L(1+\xi)/(1-\xi)``. Its nodes are interior and increasing. Evaluate the endpoint constraint at ``\xi=-1``. On a finite interval `UltrasphericalBVP` orders the extrema from the right endpoint to the left.

```@docs
RationalChebyshevTB
RationalChebyshevTL
UltrasphericalBVP
spectral_nodes
```

## Differentiate in physical space

Choose the required derivative order directly. Differentiation reverses parity, so squaring a first derivative matrix reduced to one parity generally gives the wrong second derivative. The package applies the chain rule before the reduction, as shown in [thm-tb-diff](@manual).

Quadrature weights include the physical Jacobian. A reduced whole-line grid counts both halves of an even integrand. The squared norm of a front with nonzero limits diverges. Subtract a reference front with the same limits before measuring a localised difference.

```@docs
spectral_diff_matrix
spectral_quadrature_weights
spectral_coefficients
spectral_evaluate
```

## Solve a nonlinear profile

Pass a residual that accepts a matrix with one row per component, the operators and the parameter. The operators provide `x`, `w`, `D1` through `D4` and the basis. Replace differential rows with boundary conditions as needed. Append one equation per free auxiliary scalar. For continuation pass the same problem and basis to [`build_zero_problem`](@ref).

Inspect `converged` and `residual_norm` first. The field `tail_ratio` divides the largest absolute coefficient in the last eighth by the largest overall. Compare several truncations and lengths. For the [solitary wave](index.md) of [Korteweg1895](@cite), the crest computed on the whole line differs from the reversible collocation crest by [kdvSpecVsCollDiff](@number).

```@docs
SpectralBVPProblem
solve_spectral_bvp
```

## Work directly with coefficients

The Chebyshev expansion uses the full constant coefficient. For ``g(\cos\theta)`` the cosine projection on ``[0,\pi]`` therefore reads

```math
g_{0}=\frac{1}{\pi}\int_{0}^{\pi}g(\cos\theta)\,d\theta, \quad
g_{k}=\frac{2}{\pi}\int_{0}^{\pi}g(\cos\theta)\cos(k\theta)\,d\theta, \quad k\geqslant 1.
```

A constant of value one must give a first coefficient of one. See [rem-olver-correction](@manual) for the correction to equation (2.2) of [Olver2013](@cite), p. 467.

```@docs
chebyshev_coefficients
chebyshev_values
chebyshev_multiply
```

## Solve a linear equation on a finite interval

The ultraspherical method in [Olver2013](@cite), Sections 2 and 3, differentiates a Chebyshev series into higher order bases. Convert the lower derivatives to the same basis before adding them. For an equation of order ``k`` supply coefficients from order zero through order ``k`` and exactly ``k`` boundary rows acting on the original Chebyshev coefficients. The linear solver returns those coefficients. See [thm-ultraspherical](@manual) for the operator identities.

[The whole-line series decay at different rates as the map length changes. The finite-interval calculation compares the conditioning of an ultraspherical system with dense Chebyshev differentiation.](@drawing:spectral_vs_collocation)

Inspect the [coefficient magnitudes](@data:spectral_decay) and the [condition numbers](@data:ultraspherical_cond). The first comparison concerns representation error. The second concerns amplification of errors in a linear solve.

```@docs
ultraspherical_diff
ultraspherical_convert
ultraspherical_linear_bvp
```
