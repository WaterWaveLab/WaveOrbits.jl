<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Harmonic balance and Hill stability

Follow a forced or autonomous periodic response in Fourier coefficients and convert its Hill exponents into Floquet multipliers.

The [harmonic balance tutorial](tutorial-spectral-hbm.md) locates both turns of a forced response, tests the harmonic cutoff and checks a spatially discretised breather. See [hbm](@manual) for the projection and stability equations.

## Choose harmonics and time samples separately

Use the real Fourier representation in [Karkar2012](@cite), Section 3.2, with angular frequency ``\omega=2\pi/T``,

```math
u(t)=a_{0}+\sum_{k=1}^{H}(a_{k}\cos(k\omega t)+b_{k}\sin(k\omega t)).
```

The mean is unscaled. The arrays `acos` and `asin` have one row per component and one column per positive harmonic. The time samples start at zero and omit the repeated endpoint. The evaluation routines take physical time.

The alternating frequency–time calculation evaluates the field at the sample times and projects it back onto the retained modes. A polynomial of degree ``q`` can generate frequencies through ``qH``. To keep those modes from aliasing into the retained band, take more than ``(q+1)H`` samples. The default ``4H+2`` handles a cubic. For other nonlinearities increase the sample count at fixed ``H`` before increasing ``H`` itself. See [thm-aft-dealiasing](@manual).

```@docs
HarmonicBalanceDiscretization
hbm_to_time
time_to_hbm
hbm_evaluate
hbm_evaluate_derivative
```

## Decide whether frequency is free

An autonomous orbit needs a phase and an unknown angular frequency. The default phase sets the first sine coefficient of the selected component to zero. Choose a component with a nonzero first harmonic. For conservative families a `HamiltonianUnfolding` supplies an extra coefficient, following [Munoz-Almaraz2003](@cite). Check that it vanishes.

A forced field receives physical time as its third argument. Set `autonomous = false` and prescribe `omega`, or use `omega_from_param = true` to follow the forcing frequency. With varying frequency the parameter callback may supply both the derivative at fixed time and the time derivative. The latter accounts for the movement of sample times.

Pack the mean first, then the cosine columns, then the sine columns. Append the angular frequency only when free, then the auxiliary scalars. A forced calculation with ``d`` components and no auxiliaries therefore has ``d(2H+1)`` unknowns.

```@docs
HarmonicBalanceProblem
pack_hbm
unpack_hbm
```

## Solve and continue a response

The residual subtracts the projected field from the Fourier derivative. When testing its Jacobian, hold the reference profile for the integral phase fixed. Inspect the nonlinear residual and the final eighth of the harmonic amplitudes. Symmetry can force a high coefficient to zero. Try an adjacent cutoff as well as a larger one.

Use [`build_zero_problem`](@ref) for continuation. In the forced Duffing example, pseudo-arclength correction as in [Allgower2003](@cite) takes [duffingPalcFactors](@number) factorisations and the Taylor arcs of [Cochelin1994](@cite) take [duffingAnmFactors](@number). The ratio of [duffingFactorRatio](@number) compares factorisation counts for these solver settings. Wall time also depends on the cost of forming each Taylor coefficient.

[hbm_duffing_table](@table)

Compare the [pseudo-arclength samples](@data:duffing_palc) and the [Taylor samples and located folds](@data:duffing_anm) in path order. Plot rows marked `is_fold = 1` separately because the file appends these refined points to the path. Sorting by frequency would connect distinct responses at the same forcing frequency.

```@docs
hbm_residual
hbm_jacobian
solve_hbm
```

## Apply a spatial operator

For a spatially discretised equation, supply the linear operator as a matrix or as an action on a vector. Set `second_order = true` for ``u_{tt}=Lu+N(u,p)``. An action of the nonlinear Jacobian lets `KrylovBordered` use iterative solves based on [Saad1986](@cite). For a conservative second-order family, `amplitude_from_param = true` selects the first cosine coefficient and adds a velocity feedback coefficient. Check that the feedback vanishes, following [Karkar2012](@cite).

[Both continuation methods follow the forced Duffing response through two folds. The cubic Klein–Gordon breather shows how a periodic motion can stay localised in space.](@drawing:hbm_duffing_breather)

The [breather samples](@data:kg_breather) give displacement as a function of position and time over one period. For the formulation of spatially discretised periodic problems see [HannesUecker2018](@cite).

```@docs
PDEHarmonicBalanceProblem
```

## Interpret Hill exponents

For a first-order ordinary differential equation write a perturbation as ``\exp(\sigma t)v(t)`` with periodic ``v``. Substitution gives

```math
f_{u}(u(t),p)v(t)-v'(t)=\sigma v(t), \quad \mu=\exp(\sigma T).
```

The Hill calculation described in [Karkar2012](@cite) produces a Fourier eigenproblem with copies shifted by integer multiples of ``i\omega``. The solver selects one exponent per state component and reduces imaginary parts to ``\lvert\mathrm{Im}(\sigma)\rvert\leqslant\omega/2``. Near a strip edge or a repeated exponent, increase the harmonic cutoff and compare the multipliers with [collocation](collocation.md). See [thm-hill-floquet](@manual) for the relation between the two spectra.

```@docs
hill_floquet_exponents
```
