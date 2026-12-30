<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# WaveOrbits.jl

Compute a periodic orbit, a solitary wave or a front in Julia and check how its shape and stability change with a parameter.

Suppose you know the speed of a solitary wave and want its height. You can expand the profile on the whole line, or follow a trajectory that leaves an equilibrium and returns to it. The first example takes the whole line approach. The third tutorial solves the same equation with endpoint conditions, so you can compare two independent answers.

## Install

Use Julia 1.10 or later. Run these lines once in Julia to create a shared environment for the examples. Skip any registry you have already added.

```text
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(Pkg.RegistrySpec(
    url="https://github.com/WaterWaveLab/WaterWaveRegistry.git"))
Pkg.activate("orbits"; shared = true)
Pkg.add(["WaveOrbits", "WaveContinuation", "DoubleFloats"])
```

Start the examples with `julia --project=@orbits`. The package uses `WaveContinuation` to follow families of solutions. The precision checks also use `Double64` from `DoubleFloats`.

## Predict the crest before solving

The solitary wave derived in [Korteweg1895](@cite) takes a particularly simple form in dimensionless travelling coordinates. For speed ``c>0`` the centred profile satisfies

```math
u''=cu-\frac{3}{2}u^{2}, \quad u(x)=\frac{c}{\cosh^{2}(\sqrt{c}\,x/2)}.
```

The crest must equal the speed, here ``c=1.6``. Choosing even parity fixes the centre at the origin. The rational Chebyshev functions of [Boyd1987a](@cite) let the profile decay on both sides without choosing a finite endpoint.

[first](@example)

Read the crest at the origin by interpolation. The crest error measures agreement with an exact value. The field `tail_ratio` measures the relative size of the last coefficients and remains available when the exact wave is unknown. Repeat the calculation with a different map length or more modes to check the digits you need. See [quickstart](@manual) for the calculation and [overview](@manual) for the choice of problem.

## Choose a tutorial

A relaxation cycle needs short intervals where the state changes quickly. A bound state needs the right distance between successive pulses. The two calculations below use the same piecewise polynomial representation.

[The mesh follows the fast turns of a Van der Pol cycle. The solitary profiles show how one pulse, two pulses and three pulses occupy different lengths of the travelling coordinate.](@drawing:hero_orbits)

Inspect the [mesh locations](@data:hero_vdp_mesh) or the [solitary profiles](@data:hero_multipulse). The cycle uses adaptive collocation as in [Ascher1979](@cite). The bound states use the fourth-order equation of [Buffoni1996](@cite).

Start by [checking a period and its multipliers](tutorial-periodic.md). Then [choose a spectral scale and a harmonic cutoff](tutorial-spectral-hbm.md). To work with isolated waves, [select the tail conditions](tutorial-homoclinic.md) and [find separations that join several pulses](tutorial-multipulse.md). Each tutorial runs in five parts. See [tutorials](@manual) for the complete sequence.

## Find a solver

Use [collocation](collocation.md) for two-point conditions, changing mesh widths or an unknown period. Use [spectral boundary values](spectral.md) for smooth profiles on finite or unbounded domains. Use [harmonic balance](hbm.md) when the harmonics of a periodic response are the quantities of interest.

Use [connecting orbits](homoclinic.md) to impose decay towards one or two equilibria and to join pulses. Use [multiple segments and variations](multisegment.md) when the equations change at an event or when you need the derivative of a solution with respect to a parameter.

## Equations and checks

The [model catalogue](models.md) gives assumptions, units, invariants and exact checks. See [models](@manual) for the corresponding derivations.

[models](@models)

## Notation

The examples use dimensionless variables. The coordinate on each collocation segment runs from zero to one. Its physical duration or length converts that coordinate back to the units of the original problem.

[orbits](@notation)

## Julia help

```@docs
WaveOrbits.WaveOrbits
```
