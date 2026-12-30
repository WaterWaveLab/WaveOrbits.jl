<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Models and equations

Choose an orbit formulation by the domain of the profile, the conditions at its ends and the quantity you need to measure.

Start with what repeats. A periodic orbit returns to its initial state after a finite time. A solitary pulse approaches the same equilibrium in both directions along an unbounded coordinate. A front approaches two different equilibria. These choices determine which values are free and which conditions the solver must enforce.

Each entry gives the equations, units, assumptions, checks and Julia interface. The examples use dimensionless variables. For dimensional data give every period, segment duration and map length in the units of its independent variable. See [models](@manual) for the catalogue in the mathematical manual.

## Solve on a finite interval

Use [collocation](collocation.md) when the mesh must resolve a localised change. The second entry adds periodic closure and the stability calculation. The [periodic tutorial](tutorial-periodic.md) uses a known unit multiplier to detect a poorly resolved orbit.

[gauss-collocation](@model)

[periodic-orbits-floquet](@model)

## Choose a global expansion

Use [spectral boundary values](spectral.md) to resolve a smooth spatial profile. Use [harmonic balance](hbm.md) when the response repeats in time. A map length controls where spatial nodes lie, while a harmonic cutoff controls which temporal frequencies can be represented. The [spectral tutorial](tutorial-spectral-hbm.md) varies each independently.

[rational-chebyshev-ultraspherical](@model)

[harmonic-balance-aft](@model)

## Choose conditions at infinity

For a [connecting orbit](homoclinic.md), identify the two limiting equilibria before selecting a symmetry. The [solitary wave tutorial](tutorial-homoclinic.md) tests a half-interval reduction for an even pulse and a full interval for a front. A Hamiltonian formulation also provides an energy check.

[homoclinic-projection](@model)

[reversible-hamiltonian-solitary](@model)

## Decide what happens at a join

In a bound state the neighbouring pieces must agree after the return times have been corrected. The [multi-pulse tutorial](tutorial-multipulse.md) checks the signed gaps and the differential equations separately. A hybrid system can instead prescribe a reset at a crossing. See [multiple segments and variations](multisegment.md) for the endpoint callbacks and for derivatives along a computed trajectory.

[lin-multipulse](@model)

[multisegment-variational](@model)
