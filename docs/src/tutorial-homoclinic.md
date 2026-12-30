<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on solitary waves and fronts

Choose endpoint conditions for a solitary wave, detect when its tails start to oscillate and verify a fifth-order KdV orbit flip.

Run the five parts of `docs/examples/tut_homoclinic.jl` in order in one Julia session. The [first example](index.md) solves the same centred pulse on the whole line. Here the independent variable is a dimensionless travelling coordinate and ``T`` denotes the distance from the centre to either truncation point. See [tutorial-homoclinic](@manual) for the derivations.

## Predict two rates of convergence

The unit-speed KdV pulse of [Korteweg1895](@cite) returns to zero at both ends. Its symmetry lets us start at the crest with zero slope and solve on ``[0,T]``. The Allen–Cahn kink given by Nepomnyashchy in [Colinet2010](@cite), p. 76, connects different limits. Solve for it on ``[-T,T]`` and compare both components with the exact profiles

```math
u_{\mathrm{pulse}}(x)=\frac{1}{\cosh^{2}(x/2)}, \quad
u_{\mathrm{kink}}(x)=\tanh(x/\sqrt{2}).
```

The linear decay rates are one and ``\sqrt{2}``. At distance ``T`` a tail of rate ``\alpha`` has size of order ``\exp(-\alpha T)``. Projecting onto its tangent space removes the leading mismatch, as in [BEYN1990](@cite). For these profiles expect twice the decay rate in the state error. Estimate it from ``\log(E(6)/E(7))``.

[tut_homoclinic-1](@example)

The exact endpoint values in the initial guesses need not satisfy the linear projections at finite distance. The correction measures the resulting truncation error while the mesh is fine enough to resolve it.

## Distinguish two double roots

The reversible example `rev` of [Doedel2012](@cite), Chapter 26, uses ``u''''+Pu''+u-u^{3}=0``. A spatial exponential with rate ``s`` satisfies ``s^{4}+Ps^{2}+1=0`` at the zero equilibrium. At ``P=-2`` this polynomial is ``(s^{2}-1)^{2}``. At ``P=2`` it is ``(s^{2}+1)^{2}``. Only the first collision changes real decaying modes into an oscillatory pair while the equilibrium remains hyperbolic.

[tut_homoclinic-2](@example)

The field `belyakov_stable` equals ``-P-2`` along the sampled family. It changes sign on the even branch at [revBelyakovP](@number). The odd branch runs from ``P=1`` to ``P=-1.4`` and remains on the oscillatory side. The two reversals select different centre conditions, as explained in [Champneys1998](@cite).

[The even profile evolves as the spatial roots meet at minus two. The imaginary part grows from zero on the side with oscillatory tails.](@animation:tut_homoclinic_anim)

Inspect the [profiles and spatial eigenvalues](@data:tut_homoclinic_rev_frames). The imaginary part may reveal oscillations before they become visible on the scale of the crest.

## Clamp the endpoint and measure the lost accuracy

Replace the stable projection for the KdV pulse by ``u(T)=0``. Keep the same mesh, initial profile and centre condition. The missing tail alone now gives an error of order ``\exp(-T)``.

[tut_homoclinic-3](@example)

At ``T=6`` the clamped error exceeds the projected error by a factor of three hundred. Refining the mesh at fixed length cannot restore the missing tail.

[The projected error decays twice as fast as the clamped error for the unit-speed KdV pulse. Their ratio measures the cost of fixing the endpoint at zero.](@drawing:tut_homoclinic_projection)

Use the [truncation errors](@data:tut_homoclinic_truncation) to repeat the rate estimate at other lengths. Once the change in error stalls, refine the mesh before increasing the length again.

## Check a Hamiltonian orbit flip

At an orbit flip the coefficient of the slow tail vanishes. The fifth-order water-wave model of [Champneys1997](@cite), equations (26) and (27), gives a test with a known fast tail. Take ``a=3`` and ``b=(\sqrt{65}+3)/4``. The exact solution in the travelling coordinate ``t`` is

```math
r(t)=\frac{3(b+1/2)}{\cosh^{2}(\sqrt{3(2b+1)/4}\,t)}.
```

Use canonical momenta and the full interval. The Hamiltonian unfolding of [Munoz-Almaraz2003](@cite) balances the extra phase equation. The bounded adjoint of [Champneys2007](@cite) supplies an independent test because its pairing with the tangent must vanish.

[tut_homoclinic-4](@example)

The measured profile error is [kdvOrbitFlipErr](@number) and the absolute unfolding coefficient is [kdvOrbitFlipUnfold](@number). The script also checks that the absolute mean pairing of the adjoint with the vector field is below ``10^{-11}``. See [thm-cg-orbit-flip](@manual) for the substitution.

[The stable discriminant crosses zero on the even reversible branch. The separate fifth-order calculation compares the computed orbit-flip profile with its exact value at every sampled position.](@drawing:tut_homoclinic_rev_kdv)

## Check the orientation in extended precision

An orthonormal basis may change sign even when its subspace barely moves. Align each new frame with the preceding one following the continuation strategy in [CHAMPNEYS1996](@cite). A positive overlap close to one checks orientation. The norm checks orthogonality separately.

[tut_homoclinic-5](@example)

The extended-precision solve checks the unit-height crest on a longer interval. Keep the scalar type of the mesh, the speed and the seed consistent. See [connecting orbits](homoclinic.md) for the projection and adjoint conventions, then [use the adjoint to join pulses](tutorial-multipulse.md).
