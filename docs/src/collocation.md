<!-- Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org) -->

# Gauss collocation and Floquet multipliers

Solve a boundary value problem, follow a periodic orbit and check its stability on a mesh that resolves fast changes.

The [periodic orbit tutorial](tutorial-periodic.md) starts with a circle whose radius, period and multipliers are known. For the derivation of the discrete equations see [collocation](@manual).

## Count the equations

Write physical time as ``t=T\tau``. Supply the physical vector field ``f``. The package applies the factor ``T`` in

```math
u'(\tau)=T f(u(\tau),p), \quad 0\leqslant\tau\leqslant 1, \quad b(u(0),u(1),T,p)=0.
```

With ``d`` components, ``M`` intervals and polynomial degree ``m``, there are ``d(Mm+1)`` nodal unknowns and ``dMm`` differential equations. At fixed parameter supply ``d`` more equations plus one for each free scalar. Boundary conditions, phase conditions, integral constraints and fixed monitors all count. A nonautonomous field receives the normalised coordinate as its last argument.

Use `OrbitBVPProblem` for general end conditions. A `PeriodicOrbitProblem` identifies the two endpoints. For an autonomous cycle the phase condition supplies the extra row for the unknown period, as in [Dankowicz2013](@cite), Section 8.2.

```@docs
AbstractOrbitProblem
AbstractOrbitDiscretization
AbstractOrbitSolution
AbstractSpectralBasis
OrbitBVPProblem
PeriodicOrbitProblem
```

## Choose the mesh and storage order

Neighbouring polynomials share their endpoint. Each column of `values` holds all components at one base node. Packing stacks the columns, then the period if free, then the auxiliary scalars. Pass the same choice of `free_period` in both directions. The continuation parameter is separate.

```@docs
CollocationMesh
CollocationDiscretization
n_intervals
collocation_degree
n_base_nodes
interval_lengths
mesh_base_grid
OrbitSegment
state_dimension
pack_segment
unpack_segment
```

## Evaluate between stored nodes

The default Lobatto base nodes include both ends of each interval. The differential equations hold at the interior Gauss points. On an interval of normalised width ``h_{j}`` the matrix `L` evaluates the interpolant and `D` differentiates it in the local unit coordinate. Divide that derivative by ``h_{j}T`` for the physical rate.

The evaluation routines accept ``\tau`` by default. With `physical = true` they accept elapsed time from the left endpoint and return derivatives with respect to that time. Resampling supplies an initial guess on another mesh. Correct it before measuring the new residual.

```@docs
gauss_legendre
gauss_lobatto
base_nodes_unit
barycentric_weights
lagrange_eval_matrix
lagrange_diff_matrix
collocation_matrices
evaluate_orbit
evaluate_orbit_derivative
resample_segment
```

## Compare profiles on a common interval

The integral and inner product use Gauss quadrature on ``[0,1]``. Multiply an integral by ``T`` to obtain the integral over physical time. A rule with ``m`` points integrates polynomials through degree ``2m-1`` exactly. The product of two degree ``m`` profiles can have degree ``2m``, so check a sensitive inner product by refinement. The positive diagonal weights from `segment_l2_weights` give a continuation metric that accounts for the duration represented by each node.

```@docs
segment_quadrature_weights
segment_l2_weights
orbit_integral
orbit_l2_dot
orbit_l2_norm
```

## Fix the phase and select the energy

Time translation gives a whole family of descriptions of the same autonomous cycle. The default phase makes the change from a reference profile orthogonal to its tangent,

```math
\int_{0}^{1}\langle u-u_{\mathrm{ref}},u'_{\mathrm{ref}}\rangle\,d\tau=0.
```

Hold the reference fixed while testing a Jacobian. A Poincaré section or a fixed component works when the orbit crosses the selected plane transversely. At a turning point fix the velocity if the acceleration is nonzero.

For an energy family, `HamiltonianUnfolding` from `WaveContinuation` adds ``\lambda\nabla\mathcal{H}`` to the field. Select an energy and check that ``\lambda`` tends to zero, following [Munoz-Almaraz2003](@cite). See [thm-unfolding](@manual) for the energy identity.

```@docs
AbstractPhaseCondition
AutoIntegralPhaseCondition
IntegralPhaseCondition
PoincarePhaseCondition
FixedComponentPhaseCondition
build_integral_phase_condition
```

## Solve the linearised equations

The residual uses the local derivative minus ``h_{j}T`` times the field at each Gauss point. The Jacobian returns the state matrix and the parameter column. Local elimination gives a map from the left correction and scalar corrections to the right correction. For fixed state dimension and degree, the condensed solve takes work proportional to the interval count. See [Ascher1995b](@cite), Section 5.6, and [thm-condensation](@manual). The `:dense` and `:sparse` solvers provide independent checks.

```@docs
collocation_residual
collocation_jacobian
condense_collocation_blocks
solve_collocation_linear
```

## Decide when to move the mesh

On a smooth regular problem, expect error of order ``h^{m+1}`` in the interior and ``h^{2m}`` at breakpoints, where ``h`` is the largest interval width. The Gaussian superconvergence argument appears in [Ascher1979](@cite) and [thm-superconvergence](@manual). The table gives the maximum slope error at the breakpoints for the Bratu problem of [Boyd2003a](@cite). Doubling the interval count from eight to sixteen gives orders [bratuOrderM2](@number), [bratuOrderM3](@number) and [bratuOrderM4](@number) for degrees two, three and four. At the finest resolution the degree-four error approaches the rounding level.

[collocation_convergence_table](@table)

When error concentrates in a boundary layer, redistribute the breakpoints according to the smoothed monitor in [Ascher1995b](@cite), Chapter 9. See [thm-equidistribution](@manual) for the mesh construction. The error estimate refers to the input mesh. The boundary layer calculation reduces the error by a factor of [blErrorReduction](@number) at fixed interval count.

[The slope of each refinement curve measures endpoint order. The boundary layer comparison shows where moving the same number of intervals removes the largest errors.](@drawing:collocation_convergence)

Inspect the [refinement errors](@data:collocation_conv) and [boundary layer profiles](@data:bl_adaptation). A small nonlinear residual certifies the discrete solve. The mesh estimate and a second solve on a finer grid check the remaining discretisation error.

```@docs
estimate_mesh_error
adapt_mesh
solve_orbit
```

## Continue the orbit

Use `continue_orbit` to keep the profiles, update the phase reference and optionally move the mesh between accepted steps. The underlying branch records why continuation stopped. For direct access to `WaveContinuation`, build a zero problem and pass the packed initial state and parameter separately. Pseudo-arclength correction follows [Allgower2003](@cite). The Taylor arcs of [Cochelin1994](@cite) require callbacks that preserve Taylor coefficients.

The same `build_zero_problem` interface accepts [spectral problems](spectral.md), [harmonic balance](hbm.md), [connections](homoclinic.md) and [multiple segments](multisegment.md). Choose the packing convention of the specific problem.

```@docs
build_zero_problem
continue_orbit
OrbitBranch
```

## Compute Floquet multipliers

Each interval propagates a perturbation by a matrix ``\Phi_{j}``. The multipliers are the eigenvalues of ``\Phi_{M}\cdots\Phi_{1}``. The default `:periodic_qr` method works with the factors as in [Watkins2005](@cite). The explicit `:monodromy` product is useful on well-conditioned cycles. See [thm-periodic-qr](@manual) for the factorisation.

For an autonomous cycle, check that a multiplier is near one. A transverse multiplier with modulus greater than one signals instability. Near the unit circle repeat the calculation with a finer mesh before assigning stability.

```@docs
PeriodicOrbit
monodromy_matrix
floquet_multipliers
```

## Inspect the returned solution

The solution type identifies which quantities the solver has stored. A connecting orbit stores a segment, a harmonic balance solution stores Fourier coefficients, and a variational orbit pairs a base profile with its variation. Use the precision comparison below to separate arithmetic error from resolution limits. The measurements cover quadrature, invariant subspace orthogonality, the solitary wave crest and a parameter derivative.

[precision_table](@table)

The last two rows agree in the crest and sensitivity columns even though the orthogonality error keeps falling. At the fixed resolution of this experiment, gaining more digits in those two observables requires changing the discretisation.

```@docs
ConnectingOrbit
MultiSegmentOrbit
VariationalOrbit
SpectralOrbitSolution
HBMSolution
```
