<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on periodic orbits and stability

Use an exact cycle to check a period and two Floquet multipliers, then recover a rapidly contracting mode on a relaxation cycle.

Run the five parts of `docs/examples/tut_periodic.jl` in order in one Julia session. The [installation instructions](index.md) give the environment. The examples use dimensionless time and measure angles in radians. See [tutorial-periodic](@manual) for the derivation.

## Predict the radius and both multipliers

The Stuart–Landau equation is the supercritical Hopf normal form in [Kuznetsov2023a](@cite). In polar coordinates the radius satisfies ``r'=r(p-r^{2})`` and the angular speed is one. At ``p=1/4`` the circle has radius ``1/2`` and period ``2\pi``. Linearising the radial equation gives the rate ``-2p``, so one revolution multiplies a radial perturbation by ``\exp(-\pi)``. A phase shift persists unchanged.

[tut_periodic-1](@example)

The two checks test different parts of the calculation. Measuring the radius tests the orbit. Recovering the multipliers tests the linearised flow along it.

[The circular Stuart–Landau orbit gives a period by inspection. The Van der Pol cycle develops two fast turns as the damping parameter increases.](@drawing:tut_periodic_stuart_vdp)

## Measure the order and follow a family

Before trusting an unknown period, measure how the mesh affects a known solution. The Bratu problem has an exact family described in [Boyd2003a](@cite), p. 194. Its boundary values are prescribed, so use the slope at the mesh breakpoints as the independent check. Halving the interval width should reduce the error by a factor of ``2^{2m}`` for degree ``m``, following [Ascher1995b](@cite), Section 5.4.

Next consider the Van der Pol equation from [Hairer1993a](@cite), Section I.16,

```math
u''=\mu(1-u^{2})u'-u.
```

Start at ``\mu=0.5`` and follow the period to ``\mu=3``. The pseudo-arclength method `PALC` corrects predictions along the branch tangent as in [Allgower2003](@cite). The asymptotic numerical method `ANM` builds Taylor arcs following [Cochelin1994](@cite). Give both methods the same mesh and phase condition.

[tut_periodic-2](@example)

Both final periods use twenty intervals. Compare them with the value [vdpPeriodMu3](@number) on eighty adapted intervals of degree six. The difference that persists when both continuation methods agree is a reason to refine the mesh. Use the [continuation data](@data:tut_periodic_branch) to follow the change in waveform.

[The moving mesh points crowd into the fast parts of the cycle as the Van der Pol parameter grows. The period changes along the same branch.](@animation:tut_periodic_anim)

## Find a converged cycle with the wrong stability

Keep the twenty uniform intervals and increase the parameter to ``\mu=6``. The nonlinear equations can converge while the polynomial misses a fast turn. The exact unit multiplier gives a check that costs no extra reference solution.

[tut_periodic-3](@example)

The larger multiplier now differs from one by more than a tenth. Two errors can enter this calculation. A coarse mesh changes the orbit and its interval maps. Multiplying those maps explicitly can also erase the small contracting direction.

## Separate the mesh error from the product error

Redistribute the same intervals twice, correcting the orbit after each move. Compare the two period errors against a finer solution. Then keep that fine solution fixed and change only the multiplier algorithm. The periodic QR method operates on the factors separately, following [Watkins2005](@cite).

[tut_periodic-4](@example)

The period error falls by more than a factor of one hundred at fixed interval count. At ``\mu=6`` the small multiplier on the fine mesh is positive and below ``10^{-30}``. The explicit product loses that scale even on the fine mesh. As a separate check, the unit multiplier at ``\mu=3`` differs from one by [vdpTrivialFloquetErr](@number).

## Check the energy of a conservative oscillator

The pendulum in [Hairer1993a](@cite), Example 14.10, satisfies ``\theta''+\sin\theta=0`` in the chosen time units. Choose a turning angle ``\theta_{0}`` and set the angular velocity to zero there. Holding the energy fixed selects a member of the family. The gradient term in the unfolding of [Munoz-Almaraz2003](@cite) adds one unknown coefficient ``\lambda``, which must vanish for a conservative solution.

[tut_periodic-5](@example)

[The Van der Pol mesh concentrates at the fast turns as the transverse multiplier shrinks. The lower panels compare the pendulum period with its exact value and show the magnitude of the unfolding coefficient.](@drawing:tut_periodic_adapt_floquet)

Integrating the energy equation gives the independent period ``4K(\sin^{2}(\theta_{0}/2))``, where the argument of the complete elliptic integral is the parameter. At one radian the script checks the period to ``10^{-11}`` and the absolute unfolding coefficient to ``10^{-14}``. The reference value of the latter is [pendulumUnfoldAbs](@number). Compare the [periods at other amplitudes](@data:tut_periodic_pendulum) or see [collocation](collocation.md) for the phase and mesh options. The next tutorial [checks a period in Fourier coefficients](tutorial-spectral-hbm.md).
