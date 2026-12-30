<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on multi-pulse bound states

Find two distinct separations for a pair of solitary waves and test whether three pulses can join smoothly at the same parameter.

Run the five parts of `docs/examples/tut_multipulse.jl` in order in one Julia session. The [preceding tutorial](tutorial-homoclinic.md) explains the projected endpoints and bounded adjoint. Here a separation is a distance along the dimensionless travelling coordinate between successive section crossings. See [tutorial-multipulse](@manual) for the construction.

## Predict the tail of one pulse

Take the quadratic fourth-order equation of [Buffoni1996](@cite), equation (1.1),

```math
u''''+Pu''+u-u^{2}=0, \quad P=1.
```

The stable roots at zero are ``-1/2\pm i\sqrt{3}/2``. The tail decays while its sign alternates, so moving a second pulse can change the sign of the mismatch between the two. Compute the symmetric primary pulse on a half-interval and its bounded adjoint on the reflected full interval.

[tut_multipulse-1](@example)

The adjoint has unit integral norm. The Lin vector ``Z`` is a unit vector in the plane of the section. The script checks its Euclidean length and its orthogonality to the section normal separately.

## Bracket two zeros of the gap

Following [Lin1990](@cite) and [OLDEMAN2003](@cite), allow a mismatch only along ``Z``. Two pulses give three segments, two jumps and one time between crossings. At each prescribed time solve for the segments and the signed jumps. The first gap ``\xi_{1}`` is positive when the next start lies in the direction of ``Z`` from the preceding end.

[tut_multipulse-2](@example)

The first gap changes sign in ``[5.0,5.2]`` and ``[7.8,8.0]``. Reversing ``Z`` reverses all gap signs and leaves both brackets unchanged.

[The shaded intervals bracket two sign changes of the computed gap. The neighbouring panel shows the two translated primary waves used to seed one trial separation.](@drawing:tut_multipulse_lin_gap)

Compare the [more finely sampled gaps](@data:lin_gap_sweep) with the [successive trial profiles](@data:tut_multipulse_frames). The sections determine the return time even if a small tail shifts a local maximum.

## Test an apparently continuous guess

Superpose two translates ``u_{1}`` and ``u_{2}`` at separation ``5.6``. The sampled pieces may agree exactly at their shared endpoints. Substituting their sum into the equation leaves the cross term ``-2u_{1}u_{2}``, so the differential equations still need correction.

[tut_multipulse-3](@example)

The initial stage defect exceeds a tenth. After correcting the segments at fixed separation, the first gap has magnitude greater than ``0.3``. This is why the previous sweep measures gaps after the open problem has converged.

[The two primary waves in the initial guess move apart as the trial return time increases. The point below them tracks the gap after correction at that separation and passes through zero twice.](@animation:tut_multipulse_anim)

## Close the jumps and verify the joined orbit

Start near each bracket and let `switch_multipulse` adjust the return time. For a triplet start with two copies of the shorter trial separation. The last gap supplies a further check in this reversible example. Inspect every gap and the differential residual on the joined mesh.

[tut_multipulse-4](@example)

The states `2(1)` and `2(2)` have separations [linTwoPulseSep1](@number) and [linTwoPulseSep2](@number). The two inner flights of `3(1,1)` each have length [linThreePulseSep](@number) to the displayed precision. The third pulse changes the interaction, so its separation must be solved for again. The maximum closed gap is [linGapResidual](@number).

## Check a change of equations and a change of parameter

A hybrid orbit has a prescribed rule at each join. Start a harmonic oscillator at zero displacement with unit velocity and switch the stiffness from ``p`` to ``4p`` at the next zero. The two half-periods must be ``\pi/\sqrt{p}`` and ``\pi/(2\sqrt{p})``. Use the coupled segment and variation equations of [Dankowicz2013](@cite), Chapters 9 and 10.

The periodic adjoint on the Stuart–Landau circle of [Kuznetsov2023a](@cite) measures the phase shift caused by a small perturbation. Normalise its pairing with the velocity to one. Finally, differentiate ``u(t)=\exp(pt)`` at fixed time to predict the endpoint sensitivity at ``t=1``.

[tut_multipulse-5](@example)

[The computed phase response follows both components of the exact rotating vector. The endpoint sensitivity error shows what changes with arithmetic precision at fixed mesh size.](@drawing:tut_multipulse_variational)

The maximum phase response error is [prcMaxErr](@number). The `Double64` endpoint error is [sensDouble64Err](@number). Compare the [precision measurements](@data:tut_multipulse_sens) before choosing a scalar type. See [connecting orbits](homoclinic.md) for the gap diagnostics and [multiple segments and variations](multisegment.md) for the coupling and sensitivity callbacks.
