<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Connecting orbits and multi-pulse waves

Compute a pulse returning to one equilibrium or a front joining two equilibria, then test the tails for a change of shape or a new bound state.

The [solitary wave tutorial](tutorial-homoclinic.md) compares two truncation rules on exact profiles. The [multi-pulse tutorial](tutorial-multipulse.md) finds three bound states by closing signed gaps. See [homoclinic](@manual) for both boundary value formulations.

## Project along the correct subspace

Write ``T`` for the half-length and ``\tau=(x+T)/(2T)`` for the full-interval coordinate. At the left equilibrium the displacement must lie in the unstable space. At the right equilibrium it must lie in the stable space. Following [BEYN1990](@cite) and [Champneys2007](@cite), impose

```math
L_{s}^{T}(u(0)-u_{-})=0, \quad L_{u}^{T}(u(1)-u_{+})=0.
```

The columns of `L_s` span the orthogonal complement of the left unstable basis ``Q_{u}``. Those of `L_u` span the orthogonal complement of the right stable basis ``Q_{s}``. For a hyperbolic equilibrium these conditions give one row per stable direction on the left and one per unstable direction on the right. The stable and unstable spaces of a nonnormal matrix need not be orthogonal. Using the stable basis itself as the left normal can reject a valid outgoing tail. See [thm-beyn-projection](@manual) for the error estimate.

The two Schur orderings select real parts above `threshold` and below its negative. Check that the dimensions add to the state dimension before using hyperbolic boundary conditions. The overlap with a preceding basis fixes arbitrary signs and rotations as in [CHAMPNEYS1996](@cite). A change of dimension requires a new choice of subspaces.

```@docs
asymptotic_eigenspace
continue_schur_basis
```

## Use a reversal to halve the interval

A reversing matrix must satisfy ``R^{2}=I`` and ``f(Ru,p)=-Rf(u,p)``. The constructor checks the matrix identity. Verify the field identity for your equations. On ``[0,T]`` impose ``Ru(0)=u(0)`` and the stable projection at the far end. Reflection then gives the other half by ``u(-x)=Ru(x)``, following [Champneys1998](@cite). The fixed plane replaces the phase condition. For an orthogonal reversal the anti-fixed basis supplies its normals. For an oblique reversal the normals come from the negative eigenspace of the transpose.

In the cubic example of [Doedel2012](@cite), Chapter 26, the state consists of the profile and its first three derivatives. The first reversal changes the signs of the odd derivatives. The second is its negative and selects an odd profile. Each fixed plane has dimension two. Together with two conditions at the far end this closes a four-component problem.

```@docs
ReversibleSymmetry
fixed_subspace_basis
anti_fixed_subspace_basis
```

## Correct a connection and continue it

A homoclinic problem uses one equilibrium, by default the origin. A heteroclinic problem uses two. Give each equilibrium as a vector or a function of the parameter, or solve the equilibrium equations together with the profile. The seed is an [`OrbitSegment`](@ref). Its duration is ``2T`` on the full interval and ``T`` on the reversible half.

A full connection normally needs a phase condition. In a Hamiltonian system the extra scalar in ``f+\lambda\nabla\mathcal{H}`` balances that equation, following [Munoz-Almaraz2003](@cite). Check `orbit.unfolding` separately. For a fixed-length problem with one excess condition and no supplied gradient, the solver introduces a scalar defect along a reference adjoint. Only zeros of `orbit.segment.metadata.defect` represent solutions of the original field.

For continuation build the zero problem with the corrected segment `s` as `guess`. Pass `pack_segment(s.values, s.period, s.aux_params; free_period = prob.free_half_length)` and the parameter to `continue_branch`. The optional duration is the entire stored segment length. See [`build_zero_problem`](@ref) for the shared interface.

```@docs
HomoclinicProblem
HeteroclinicProblem
solve_connecting_orbit
```

## Compute a bounded adjoint

On the full segment of duration ``D`` the adjoint of [Champneys2007](@cite) satisfies

```math
\psi'=-D f_{u}^{T}\psi, \quad Q_{u}^{T}\psi(0)=0, \quad Q_{s}^{T}\psi(1)=0.
```

The solver reflects a reversible half orbit before solving this problem. The returned `variation` has unit norm in normalised time and its largest absolute nodal component is positive. For a simple bounded adjoint these choices fix the scale and sign. Check the unforced residual and the pairing with the tangent. See [thm-bounded-adjoint](@manual).

```@docs
bounded_adjoint_solution
```

## Interpret a zero of a test function

The tests of [CHAMPNEYS1994](@cite) and [Sandstede1997](@cite) use the modes nearest the imaginary axis on each side. The field `neutral_saddle` adds their real parts. The field `saddle_node` records the smallest eigenvalue modulus. Each Belyakov test takes the real part of the squared difference of two leading roots on the same side. A positive value indicates distinct real roots and a negative value indicates a conjugate pair.

For the cubic equation ``u''''+Pu''+u-u^{3}=0``, the stable test is ``-P-2`` in the hyperbolic range. The collision at ``P=-2`` is real. At ``P=2`` the roots are imaginary and hyperbolicity fails. See [thm-belyakov](@manual).

The fields `orbit_flip_unstable` and `orbit_flip_stable` project normalised orbit tails onto the leading modes using dual vectors. The corresponding fields `inclination_flip_unstable` and `inclination_flip_stable` use adjoint tails. A real mode gives a signed test, a complex pair gives a magnitude and a missing second root or vanishing tail can give `NaN`. Check a candidate zero after changing both length and mesh.

The exact fifth-order KdV orbit flip in [Champneys1997](@cite) lies on ``a=3(2b+1)(b-2)/5``. See [thm-cg-orbit-flip](@manual) for the profile. The parent evolution equation has a fifth spatial derivative. Integration of its travelling equation leaves a fourth derivative, which explains the correction to [Doedel2012](@cite), p. 258, in [rem-doedel-erratum](@manual).

[The even branch crosses the vertical guide at the change of tail type. The odd branch stays on the oscillatory side. The fifth-order KdV profile agrees with the exact wave. The lower panels show signed Lin gaps and the size of the bounded adjoint.](@drawing:homoclinic_rev_kdv)

Inspect the [reversible branches](@data:rev_branches) and the [orbit-flip profile and adjoint](@data:kdv_orbit_flip). Pass a computed adjoint to the test functions to reuse it at the same orbit.

```@docs
homoclinic_test_functions
```

## Find a multi-pulse solution

The construction of [Lin1990](@cite) and [OLDEMAN2003](@cite) permits one signed mismatch at each passage through a transverse section. For ``N`` pulses use ``N+1`` pieces, with two outer tails and ``N-1`` inner flights. The unit direction ``Z`` is the projection of the bounded adjoint into the section, normalised there. The sign convention is

```math
u^{(j+1)}(0)-u^{(j)}(1)=\xi_{j}Z, \quad j=1,\ldots,N.
```

First solve with prescribed separations and open gaps. With `return_guess = true` the result provides the zero problem, the initial state and the indices of the gaps and free times. Measure the gaps after correcting the initial state. Freeing the inner times closes the first ``N-1`` gaps. A Hamiltonian unfolding can close the last one. Otherwise it remains an independent check. See [thm-lin-gap](@manual).

The table compares bound states of the quadratic equation in [Buffoni1996](@cite). Each separation is a return time between consecutive section crossings. The joined residual includes all gaps and a fresh evaluation of the differential equations across the joins.

[multipulse_table](@table)

Check `segment.converged` on the returned connection. Its `segment.metadata` contains `open_gaps`, `gaps`, `separations` and the original pieces in `multisegment`. For arbitrary reset laws use [multiple segments](multisegment.md).

```@docs
LinMultiPulseProblem
lin_gap_problem
switch_multipulse
```
