<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Tutorial on spectral resolution and harmonic balance

Choose a map length for an isolated wave and a Fourier cutoff for an oscillator, then check both choices against independent calculations.

Run the five parts of `docs/examples/tut_spectral_hbm.jl` in order in one Julia session. Start with the [KdV crest calculation](index.md). Here the spatial coordinate and time are dimensionless, and the frequency is angular. See [tutorial-spectral-hbm](@manual) for the derivations.

## Match the basis to the boundary conditions

The centred pulse of [Korteweg1895](@cite) is even. The stationary Allen–Cahn front given by Nepomnyashchy in [Colinet2010](@cite), p. 76, is the odd function ``u(x)=\tanh(x/\sqrt{2})``. With the whole-line map of [Boyd1987a](@cite) both fits use only positive nodes. Evaluate the front at a negative coordinate to test the reflection.

On the half-line, the map of [Boyd1987](@cite) places the origin at the left end of the Chebyshev interval. The alternating sum of the coefficients therefore gives ``u(0)``. For the finite interval, predict the first three coefficients of ``1+x+x^{2}`` using ``T_{2}(x)=2x^{2}-1``.

[tut_spectral_hbm-1](@example)

The coefficients must be ``3/2,1,1/2``. In the unhalved constant convention, the integral for the mean carries ``1/\pi`` and those for higher modes carry ``2/\pi``. This check detects the normalisation issue in [Olver2013](@cite), equation (2.2). See [rem-olver-correction](@manual) for the calculation.

## Follow a forced response through two turns

Use five harmonics in the Fourier projection of [Karkar2012](@cite), Section 3.2. The forced Duffing oscillator in this example satisfies

```math
u''+0.1u'+u+u^{3}=0.08\cos(\omega t).
```

Increasing the prescribed frequency at every step would miss the part of the branch where the frequency decreases. Follow the tangent using `PALC`, then repeat with the Taylor arcs of [Cochelin1994](@cite) using `ANM`. Compare the two fold frequencies and count matrix factorisations over the same frequency range.

[tut_spectral_hbm-2](@example)

The two folds occur at [duffingFoldLow](@number) and [duffingFoldHigh](@number). The largest difference between the methods is [duffingFoldDiff](@number). Both runs use the same truncation, so this comparison tests the continuation methods.

[The response bends back twice. Following the curve in arclength reaches the middle branch and locates both turns with either continuation method.](@drawing:tut_hbm_duffing_folds)

## Catch two ways to lose resolution

Keep the same number of spatial modes and halve the map length. The nodes move towards the crest and leave fewer points in the tails. Next truncate the Van der Pol oscillator of [Hairer1993a](@cite), Section I.16, after the second harmonic. Half-period antisymmetry makes every even harmonic vanish. A tiny second harmonic can therefore conceal a large third harmonic.

[tut_spectral_hbm-3](@example)

In the reference sweep the KdV crest error rises from [kdvSpecCrestErr](@number) at ``L=5`` to [kdvSpecBadScaleErr](@number) at ``L=2.5``. In the oscillator calculation the tail ratio at two harmonics is below ``10^{-12}``, yet the period differs by more than ``0.3`` from the twelve-harmonic value. Adding one odd mode exposes the missing signal.

[The map length changes both the KdV crest error and the relative size of the last coefficients at fixed mode count. A scale sweep locates the useful range for this wave.](@drawing:tut_spectral_kdv_scale)

Use the [scale sweep](@data:tut_spectral_scale) to choose a range of lengths for the next refinement. The best length depends on the width of the wave. Near machine precision, rounding can change which length gives the smallest pointwise error.

## Compare stability over one complete period

Restore ``L=5`` for the pulse. For the oscillator, retain fourteen harmonics and use the reconstructed solution as the starting profile for Gauss collocation. A Hill exponent ``\sigma`` has units of inverse time. Its multiplier over a period ``T`` is ``\exp(\sigma T)``. Compare these multipliers with the periodic QR calculation of [Watkins2005](@cite).

[tut_spectral_hbm-4](@example)

The reference discrepancy in multiplier magnitudes is [vdpHillVsQrDiff](@number). Comparing magnitudes avoids an ordering ambiguity here. When a complex pair matters, also compare its arguments modulo a full turn. The [periodic tutorial](tutorial-periodic.md) explains the independent time-domain computation.

## Test a spatially localised oscillator

Use the dimensionless cubic Klein–Gordon equation ``u_{tt}=u_{xx}-u+u^{3}`` on a periodic grid of eight sites with spacing three. A spatial discretisation gives a periodic orbit problem as in [HannesUecker2018](@cite). Fix the first cosine coefficient at the central site, solve once with a matrix, then take one continuation step using only operator actions.

[tut_spectral_hbm-5](@example)

The direct correction at the new parameter must agree with the Krylov step to ``10^{-9}`` in the packed state. This checks the operator action on the chosen spatial grid. To assess spatial accuracy, repeat with smaller spacing at fixed domain length.

[The breather oscillates in time while its largest displacement stays close to the central site. The frames cover one full period.](@animation:tut_spectral_hbm_anim)

Download the [breather frames](@data:tut_hbm_breather_frames). See [spectral boundary values](spectral.md) and [harmonic balance](hbm.md) for the coefficient conventions. The next tutorial [computes the pulse and the front on a truncated interval](tutorial-homoclinic.md).
