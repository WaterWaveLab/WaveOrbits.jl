<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Multiple segments and variational equations

Join orbit segments at prescribed events, compute a phase response or differentiate a boundary value solution with respect to a parameter.

The [multi-pulse tutorial](tutorial-multipulse.md) ends with a hybrid oscillator, a periodic adjoint and a sensitivity with a known answer. See [multisegment](@manual) for the coupled equations.

## Give each segment a clock

Use one `SegmentSpec` for each interval on which the differential equation is smooth. The segment has its own state dimension, mesh and positive duration. With ``0\leqslant\tau\leqslant 1`` the equation on segment ``k`` is

```math
u_{k}'(\tau)=T_{k}f_{k}(u_{k}(\tau),p).
```

The coupling function receives tuples of starts, ends and durations, then the common parameter and any auxiliary vector. Return a vector of residuals for the events, joins and remaining boundary conditions, as in [Dankowicz2013](@cite), Chapter 9. To impose a reset, subtract the reset image of the preceding end from the next start. For a continuous crossing the reset is the identity.

Each segment contributes as many free initial values as it has components. Count one additional unknown per free duration and per auxiliary scalar. Match this count with coupling, integral and fixed monitor equations at fixed parameter.

```@docs
SegmentSpec
MultiSegmentProblem
```

## Pack and correct the chain

Pack each segment in order, with its nodal matrix followed immediately by its duration if free. Put the shared auxiliary vector last. Supply all durations to `pack_multisegment`. The specification determines which entries are stored. Unpacking restores the fixed durations as well.

Use `solve_multisegment` to correct an initial guess and inspect `segments` on the result. For direct continuation call [`build_zero_problem`](@ref) with the problem alone, since each specification already includes its discretisation. The convenience routine `continue_multisegment` keeps one solution per stored branch point.

```@docs
pack_multisegment
unpack_multisegment
multisegment_residual
multisegment_jacobian
solve_multisegment
continue_multisegment
```

## Check an event time

Start at zero displacement with velocity one. Evolve with stiffness ``p>0`` to the next zero, then switch to stiffness ``4p`` until the displacement vanishes again. Each leg is half a harmonic cycle, so its duration is known,

```math
T_{1}=\frac{\pi}{\sqrt{p}}, \quad T_{2}=\frac{\pi}{2\sqrt{p}}.
```

The intermediate velocity is minus one and the final velocity is one. Check both to detect an unwanted extra crossing. See [thm-hybrid-cycle](@manual) for the explicit solution.

[The two parts of the hybrid cycle meet at zero displacement with continuous velocity. The periodic adjoint of a smooth circular orbit follows two exact phase response curves.](@drawing:multisegment_variational)

The [hybrid trajectory](@data:hybrid_cycle) uses local normalised coordinates for each leg. Multiply by the corresponding duration and add the elapsed durations before comparing points in physical time. The [phase response data](@data:stuart_landau_prc) already use physical time.

## Choose the direction of the linearisation

Let ``A(\tau)=f_{u}(u(\tau),p)``. With zero forcing, the tangent and adjoint equations in [Dankowicz2013](@cite), Chapter 10, read

```math
w'=TAw, \quad \psi'=-TA^{T}\psi.
```

The pairing ``\langle\psi,w\rangle`` is constant. For the phase response choose the physical velocity as the tangent and set ``\langle\psi,f\rangle=1``. On the Stuart–Landau circle of radius one half and unit angular speed in [Kuznetsov2023a](@cite), this gives ``\psi(t)=2(-\sin t,\cos t)``. See [thm-prc-invariance](@manual) for the invariant.

Supply both `state_bc` and `var_bc`. A free multiplier uses a unit integral norm by default. Supply `norm_constraint` for the velocity pairing above. The `:optimal_control` option uses the adjoint sign and lets `var_forcing` add a running-cost gradient, as in [Doedel2012](@cite), Section 17.3.

The packed vector holds all state values, all variation values, the period if free and the multiplier if free. For Taylor continuation supply an analytical field Jacobian that accepts Taylor coefficients. The returned solution stores the two trajectories as `state` and `variation`.

```@docs
VariationalCollocationProblem
variational_residual
variational_jacobian
solve_variational
```

## Differentiate at fixed duration

For a converged segment with fixed ``T``, let ``w=\partial u/\partial p``. Differentiating the field and the two-point boundary condition gives

```math
w'-TAw=Tf_{p}, \quad B_{0}w(0)+B_{1}w(1)=-b_{p}.
```

The matrices ``B_{0}`` and ``B_{1}`` differentiate the boundary residual with respect to the two endpoints. The solver differences the boundary callback and solves once for the entire sensitivity. If the duration varies, its derivative also contributes to the field equation. Use a coupled variation for that case.

For ``u'=pu`` on the unit interval with ``u(0)=1`` the exact sensitivity is ``\tau\exp(p\tau)``. Compare the returned segment with this profile as well as inspecting its linear residual. See [thm-variational-sensitivity](@manual) for the derivation.

```@docs
parameter_sensitivity
```
