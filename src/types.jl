# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Core abstract types, meshes, orbit containers, phase-condition descriptors,
# segment packing/unpacking (preserving ContinuationJet element types for ANM),
# compact Base.show methods, and generic-precision linear-algebra kernels
# (Householder QR, Francis real Schur, and Bartels–Stewart block-reordering).

# ---------------------------------------------------------------------------
# Input validation and precision helpers
# ---------------------------------------------------------------------------

function _check_positive_int(name::AbstractString, n::Integer; min_val::Integer = 1)
    n isa Bool && throw(ArgumentError(lazy"Got $name = $n (Bool). Give an integer ⩾ $min_val."))
    n >= min_val || throw(ArgumentError(lazy"Got $name = $n. Give an integer ⩾ $min_val."))
    return Int(n)
end

function _check_positive_real(name::AbstractString, x::Real)
    x isa Bool && throw(ArgumentError(lazy"Got $name = $x (Bool). Give a finite positive real number."))
    isfinite(x) && x > 0 ||
        throw(ArgumentError(lazy"Got $name = $x. Give a finite positive real number."))
    return x
end

function _check_finite_real(name::AbstractString, x::Real)
    x isa Bool && throw(ArgumentError(lazy"Got $name = $x (Bool). Give a finite real number."))
    isfinite(x) || throw(ArgumentError(lazy"Got $name = $x. Give a finite real number."))
    return x
end

@inline _scalar_float_type(::Type{T}) where {T<:AbstractFloat} = T
@inline _scalar_float_type(::Type{Complex{T}}) where {T<:AbstractFloat} = T
@inline _scalar_float_type(::Type{ContinuationJet{T}}) where {T<:Number} = _scalar_float_type(T)
@inline _scalar_float_type(::Type{T}) where {T<:Real} = float(T)

@inline _acc_type(::Type{T}) where {T<:AbstractFloat} = accumulator_precision(T)
@inline _acc_type(::Type{Complex{T}}) where {T<:AbstractFloat} = accumulator_precision(T)
@inline _acc_type(::Type{T}) where {T<:Real} = accumulator_precision(float(T))

# ---------------------------------------------------------------------------
# Abstract type hierarchy
# ---------------------------------------------------------------------------

"""
    AbstractOrbitProblem

Supertype for continuous differential-equation orbit problems discretized by
`WaveOrbits` into `WaveContinuation.ZeroProblem` instances, covering general
two-point boundary-value segments ([`OrbitBVPProblem`](@ref)), periodic orbits
([`PeriodicOrbitProblem`](@ref)), unbounded-domain spectral boundary-value
problems ([`SpectralBVPProblem`](@ref)), Harmonic Balance systems
([`HarmonicBalanceProblem`](@ref), [`PDEHarmonicBalanceProblem`](@ref)),
connecting orbits ([`HomoclinicProblem`](@ref), [`HeteroclinicProblem`](@ref)),
multi-segment chains ([`MultiSegmentProblem`](@ref)), and coupled variational
or adjoint systems ([`VariationalCollocationProblem`](@ref)).

```jldoctest
julia> using WaveOrbits

julia> isabstracttype(AbstractOrbitProblem)
true
```
"""
abstract type AbstractOrbitProblem end

"""
    AbstractOrbitDiscretization

Supertype for numerical discretizations that map an [`AbstractOrbitProblem`](@ref)
to a finite-dimensional nonlinear residual (piecewise-polynomial Gauss–Legendre
collocation [`CollocationDiscretization`](@ref), unbounded spectral bases
[`AbstractSpectralBasis`](@ref), or truncated Fourier series
[`HarmonicBalanceDiscretization`](@ref)).

```jldoctest
julia> using WaveOrbits

julia> isabstracttype(AbstractOrbitDiscretization)
true
```
"""
abstract type AbstractOrbitDiscretization end

"""
    AbstractOrbitSolution{T<:AbstractFloat}

Supertype for converged or trial continuous-orbit solutions carrying precision
`T` (`Float32`, `Float64`, `Double64`, or `BigFloat`).

```jldoctest
julia> using WaveOrbits

julia> isabstracttype(AbstractOrbitSolution)
true
```
"""
abstract type AbstractOrbitSolution{T<:AbstractFloat} end

"""
    AbstractSpectralBasis <: AbstractOrbitDiscretization

Supertype for global spectral boundary-value bases. The rational Chebyshev
bases of [Boyd (2001)](@cite:Boyd2001), Chapter 17, cover the whole line
`(-∞, ∞)` with [`RationalChebyshevTB`](@ref) and the half-line `[0, ∞)`
with [`RationalChebyshevTL`](@ref). The ultraspherical discretization
[`UltrasphericalBVP`](@ref) follows [Olver and Townsend (2013)](@cite:Olver2013).

```jldoctest
julia> using WaveOrbits

julia> AbstractSpectralBasis <: AbstractOrbitDiscretization
true
```
"""
abstract type AbstractSpectralBasis <: AbstractOrbitDiscretization end

"""
    AbstractPhaseCondition

Supertype for scalar phase constraints removing the continuous time-shift
invariance of autonomous periodic, homoclinic, and heteroclinic orbits:
[`IntegralPhaseCondition`](@ref), [`AutoIntegralPhaseCondition`](@ref),
[`PoincarePhaseCondition`](@ref), and [`FixedComponentPhaseCondition`](@ref).

```jldoctest
julia> using WaveOrbits

julia> isabstracttype(AbstractPhaseCondition)
true
```
"""
abstract type AbstractPhaseCondition end

# ---------------------------------------------------------------------------
# Phase condition descriptors
# ---------------------------------------------------------------------------

"""
    AutoIntegralPhaseCondition()

Construct the standard integral phase condition
`∫₀¹ ⟨u(τ) − u_ref(τ), u'_ref(τ)⟩ dτ = 0` automatically from the supplied
initial orbit guess and update `u_ref` smoothly along continuation runs,
following [Doedel, Keller and Kernévez (1991)](@cite:Doedel1991a) and
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), pp. 191–194.

```jldoctest
julia> using WaveOrbits

julia> AutoIntegralPhaseCondition() isa AbstractPhaseCondition
true
```
"""
struct AutoIntegralPhaseCondition <: AbstractPhaseCondition end

Base.show(io::IO, ::AutoIntegralPhaseCondition) = print(io, "AutoIntegralPhaseCondition()")

"""
    IntegralPhaseCondition(reference, reference_derivative)

Pin the temporal phase of an autonomous orbit against a fixed reference profile
`u_ref` and its derivative `u'_ref` via the orthogonal projection
`∫₀¹ ⟨u(τ) − u_ref(τ), u'_ref(τ)⟩ dτ = 0`
([Doedel, Keller and Kernévez (1991)](@cite:Doedel1991a);
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), pp. 191–194).
Both `reference` and `reference_derivative` have shape `(d, n_nodes)` on the
segment mesh (or represent sampled collocation values).

```jldoctest
julia> using WaveOrbits

julia> pc = IntegralPhaseCondition([1.0 0.0; 0.0 1.0], [0.0 -1.0; 1.0 0.0]);

julia> size(pc.reference)
(2, 2)
```
"""
struct IntegralPhaseCondition{T<:AbstractFloat} <: AbstractPhaseCondition
    reference::Matrix{T}
    reference_derivative::Matrix{T}
    function IntegralPhaseCondition(reference::AbstractMatrix{<:Real},
                                    reference_derivative::AbstractMatrix{<:Real})
        size(reference) == size(reference_derivative) ||
            throw(DimensionMismatch(lazy"Reference size $(size(reference)) does not match reference_derivative size $(size(reference_derivative))."))
        isempty(reference) && throw(ArgumentError("Reference profile cannot be empty."))
        all(isfinite, reference) && all(isfinite, reference_derivative) ||
            throw(ArgumentError("Reference profile and derivative must contain finite entries."))
        T = float(promote_type(eltype(reference), eltype(reference_derivative)))
        return new{T}(Matrix{T}(reference), Matrix{T}(reference_derivative))
    end
end

Base.show(io::IO, pc::IntegralPhaseCondition{T}) where {T} =
    print(io, "IntegralPhaseCondition{", T, "}(size=", size(pc.reference), ")")

"""
    PoincarePhaseCondition(point, normal)

Pin the initial point `u(0)` of an autonomous orbit to the hyperplane
`⟨u(0) − point, normal⟩ = 0` transverse to the vector field at `point`
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), p. 192).

```jldoctest
julia> using WaveOrbits

julia> pc = PoincarePhaseCondition([1.0, 0.0], [0.0, 1.0]);

julia> pc.normal
2-element Vector{Float64}:
 0.0
 1.0
```
"""
struct PoincarePhaseCondition{T<:AbstractFloat} <: AbstractPhaseCondition
    point::Vector{T}
    normal::Vector{T}
    function PoincarePhaseCondition(point::AbstractVector{<:Real},
                                    normal::AbstractVector{<:Real})
        length(point) == length(normal) ||
            throw(DimensionMismatch(lazy"Point length $(length(point)) does not match normal length $(length(normal))."))
        isempty(point) && throw(ArgumentError("PoincarePhaseCondition vectors cannot be empty."))
        all(isfinite, point) && all(isfinite, normal) ||
            throw(ArgumentError("PoincarePhaseCondition point and normal must be finite."))
        iszero(norm(normal)) && throw(ArgumentError("PoincarePhaseCondition normal must be nonzero."))
        T = float(promote_type(eltype(point), eltype(normal)))
        return new{T}(Vector{T}(point), Vector{T}(normal))
    end
end

Base.show(io::IO, pc::PoincarePhaseCondition{T}) where {T} =
    print(io, "PoincarePhaseCondition{", T, "}(dim=", length(pc.point), ")")

"""
    FixedComponentPhaseCondition(component, value)

Pin component `component` of the initial state `u(0)` to `value`, enforcing
`u(0)[component] − value = 0`.

```jldoctest
julia> using WaveOrbits

julia> pc = FixedComponentPhaseCondition(2, 0.0);

julia> (pc.component, pc.value)
(2, 0.0)
```
"""
struct FixedComponentPhaseCondition{T<:AbstractFloat} <: AbstractPhaseCondition
    component::Int
    value::T
    function FixedComponentPhaseCondition(component::Integer, value::Real)
        c = _check_positive_int("component", component)
        _check_finite_real("value", value)
        T = float(typeof(value))
        return new{T}(c, T(value))
    end
end

Base.show(io::IO, pc::FixedComponentPhaseCondition{T}) where {T} =
    print(io, "FixedComponentPhaseCondition{", T, "}(component=", pc.component, ", value=", pc.value, ")")

# ---------------------------------------------------------------------------
# Mesh and collocation discretization
# ---------------------------------------------------------------------------

"""
    CollocationMesh(n_intervals, degree; T = Float64)
    CollocationMesh(nodes, degree)

Partition the normalized orbit interval `[0, 1]` into `M = length(nodes) - 1`
subintervals `0 = τ₀ < τ₁ < ⋯ < τ_M = 1`, each carrying piecewise-polynomial
collocation of degree `m = degree ⩾ 1` at `m` Gauss–Legendre points
([Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapter 5;
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 6, pp. 122–125).

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(10, 4);

julia> (n_intervals(mesh), collocation_degree(mesh), n_base_nodes(mesh))
(10, 4, 41)
```
"""
struct CollocationMesh{T<:AbstractFloat}
    nodes::Vector{T}
    degree::Int
    function CollocationMesh(nodes::AbstractVector{<:Real}, degree::Integer)
        m = _check_positive_int("degree", degree)
        length(nodes) >= 2 ||
            throw(ArgumentError(lazy"CollocationMesh needs at least 2 nodes (1 interval), got $(length(nodes))."))
        T = float(eltype(nodes))
        τ = Vector{T}(nodes)
        all(isfinite, τ) || throw(ArgumentError("CollocationMesh nodes must be finite."))
        iszero(τ[1]) || throw(ArgumentError(lazy"CollocationMesh must start at 0, got $(τ[1])."))
        τ[end] == one(T) || throw(ArgumentError(lazy"CollocationMesh must end at 1, got $(τ[end])."))
        for j in 1:(length(τ) - 1)
            τ[j + 1] > τ[j] ||
                throw(ArgumentError(lazy"CollocationMesh nodes must be strictly increasing at index $j: $(τ[j]) ⩾ $(τ[j+1])."))
        end
        return new{T}(τ, m)
    end
end

function CollocationMesh(n_intervals::Integer, degree::Integer;
                         T::Type{<:AbstractFloat} = Float64)
    M = _check_positive_int("n_intervals", n_intervals)
    m = _check_positive_int("degree", degree)
    nodes = [T(j) / T(M) for j in 0:M]
    nodes[1] = zero(T)
    nodes[end] = one(T)
    return CollocationMesh(nodes, m)
end

"""
    n_intervals(mesh::CollocationMesh)

Return the number of mesh subintervals `M`.

```jldoctest
julia> using WaveOrbits

julia> n_intervals(CollocationMesh(8, 3))
8
```
"""
n_intervals(mesh::CollocationMesh) = length(mesh.nodes) - 1

"""
    collocation_degree(mesh::CollocationMesh)

Return the polynomial degree `m` (number of Gauss–Legendre collocation nodes
per subinterval).

```jldoctest
julia> using WaveOrbits

julia> collocation_degree(CollocationMesh(8, 3))
3
```
"""
collocation_degree(mesh::CollocationMesh) = mesh.degree

"""
    n_base_nodes(mesh::CollocationMesh)

Return the total number of shared piecewise-polynomial nodal columns `M * m + 1`
on `mesh`.

```jldoctest
julia> using WaveOrbits

julia> n_base_nodes(CollocationMesh(8, 3))
25
```
"""
n_base_nodes(mesh::CollocationMesh) = n_intervals(mesh) * mesh.degree + 1

"""
    interval_lengths(mesh::CollocationMesh)

Return the vector of subinterval widths `h_j = τ_j − τ_{j-1}` for `j = 1, …, M`.

```jldoctest
julia> using WaveOrbits

julia> interval_lengths(CollocationMesh(4, 2))
4-element Vector{Float64}:
 0.25
 0.25
 0.25
 0.25
```
"""
interval_lengths(mesh::CollocationMesh{T}) where {T} =
    T[mesh.nodes[j + 1] - mesh.nodes[j] for j in 1:n_intervals(mesh)]

Base.show(io::IO, mesh::CollocationMesh{T}) where {T} =
    print(io, "CollocationMesh{", T, "}(M=", n_intervals(mesh), ", m=", mesh.degree, ")")

"""
    CollocationDiscretization(mesh; base_nodes = :lobatto, linear_solver = :condensed)
    CollocationDiscretization(n_intervals, degree; T = Float64, base_nodes = :lobatto,
                              linear_solver = :condensed)

Configure piecewise-polynomial Gauss–Legendre orthogonal collocation on `mesh`
following [Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapter 5,
and [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapters 6–7.

Choose `base_nodes = :lobatto` (Gauss–Lobatto nodal basis on each subinterval,
well conditioned at high degree) or `:equidistant`, and `linear_solver = :condensed`
(local stage condensation following [Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b),
Section 5.6), `:sparse`, or `:dense`.

```jldoctest
julia> using WaveOrbits

julia> disc = CollocationDiscretization(12, 4);

julia> (n_intervals(disc.mesh), disc.base_nodes, disc.linear_solver)
(12, :lobatto, :condensed)
```
"""
struct CollocationDiscretization{T<:AbstractFloat} <: AbstractOrbitDiscretization
    mesh::CollocationMesh{T}
    base_nodes::Symbol
    linear_solver::Symbol
    function CollocationDiscretization(mesh::CollocationMesh{T}, base_nodes::Symbol,
                                       linear_solver::Symbol) where {T<:AbstractFloat}
        base_nodes in (:lobatto, :equidistant) ||
            throw(ArgumentError(lazy"Got base_nodes = :$base_nodes. Choose :lobatto or :equidistant."))
        linear_solver in (:condensed, :sparse, :dense) ||
            throw(ArgumentError(lazy"Got linear_solver = :$linear_solver. Choose :condensed, :sparse, or :dense."))
        return new{T}(mesh, base_nodes, linear_solver)
    end
end

CollocationDiscretization(mesh::CollocationMesh; base_nodes::Symbol = :lobatto,
                          linear_solver::Symbol = :condensed) =
    CollocationDiscretization(mesh, base_nodes, linear_solver)

CollocationDiscretization(n_intervals::Integer, degree::Integer;
                          T::Type{<:AbstractFloat} = Float64,
                          base_nodes::Symbol = :lobatto,
                          linear_solver::Symbol = :condensed) =
    CollocationDiscretization(CollocationMesh(n_intervals, degree; T = T),
                              base_nodes, linear_solver)

Base.show(io::IO, d::CollocationDiscretization{T}) where {T} =
    print(io, "CollocationDiscretization{", T, "}(M=", n_intervals(d.mesh),
          ", m=", d.mesh.degree, ", base=", d.base_nodes, ", solver=", d.linear_solver, ")")

# ---------------------------------------------------------------------------
# Orbit solution containers
# ---------------------------------------------------------------------------

"""
    OrbitSegment{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a continuous piecewise-polynomial orbit trajectory `u(τ) ∈ ℝ^d` on
`τ ∈ [0, 1]` rescaled to physical time `t = period * τ`.

**Fields:**
The `mesh` and `base_nodes` locate the columns of the `d × (M*m + 1)` matrix
`values`. The duration is `period`, with continuation parameter `parameter`
and auxiliary scalars `aux_params`. The solve records `residual_norm`,
`mesh_error`, `converged` and additional diagnostics in `metadata`.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 2);

julia> seg = OrbitSegment(mesh, zeros(2, n_base_nodes(mesh)), 2π, 1.0);

julia> (state_dimension(seg), seg.period ≈ 2π)
(2, true)
```
"""
struct OrbitSegment{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    mesh::CollocationMesh{T}
    base_nodes::Symbol
    values::Matrix{T}
    period::T
    parameter::T
    aux_params::Vector{T}
    residual_norm::T
    mesh_error::T
    converged::Bool
    metadata::NamedTuple
    function OrbitSegment(mesh::CollocationMesh{T}, base_nodes::Symbol,
                          values::AbstractMatrix{<:Real}, period::Real,
                          parameter::Real, aux_params::AbstractVector{<:Real},
                          residual_norm::Real, mesh_error::Real,
                          converged::Bool, metadata::NamedTuple) where {T<:AbstractFloat}
        base_nodes in (:lobatto, :equidistant) ||
            throw(ArgumentError(lazy"Got base_nodes = :$base_nodes. Choose :lobatto or :equidistant."))
        size(values, 1) >= 1 || throw(ArgumentError("OrbitSegment state dimension must be ⩾ 1."))
        size(values, 2) == n_base_nodes(mesh) ||
            throw(DimensionMismatch(lazy"Expected $(n_base_nodes(mesh)) nodal columns for mesh, got $(size(values, 2))."))
        _check_positive_real("period", period)
        _check_finite_real("parameter", parameter)
        P = promote_type(T, float(eltype(values)), typeof(float(period)),
                         typeof(float(parameter)),
                         isempty(aux_params) ? T : float(eltype(aux_params)))
        meshP = P === T ? mesh : CollocationMesh(Vector{P}(mesh.nodes), mesh.degree)
        return new{P}(meshP, base_nodes, Matrix{P}(values), P(period), P(parameter),
                      Vector{P}(aux_params), P(residual_norm), P(mesh_error),
                      converged, metadata)
    end
end

function OrbitSegment(mesh::CollocationMesh{T}, values::AbstractMatrix{<:Real},
                      period::Real, parameter::Real;
                      base_nodes::Symbol = :lobatto,
                      aux_params::AbstractVector{<:Real} = T[],
                      residual_norm::Real = zero(T),
                      mesh_error::Real = zero(T),
                      converged::Bool = true,
                      metadata::NamedTuple = NamedTuple()) where {T<:AbstractFloat}
    return OrbitSegment(mesh, base_nodes, values, period, parameter,
                        aux_params, residual_norm, mesh_error, converged, metadata)
end

"""
    state_dimension(sol::AbstractOrbitSolution)

Return the ODE or PDE state dimension `d` of an orbit solution.

```jldoctest
julia> using WaveOrbits

julia> seg = OrbitSegment(CollocationMesh(4, 2), zeros(3, 9), 1.0, 0.0);

julia> state_dimension(seg)
3
```
"""
state_dimension(seg::OrbitSegment) = size(seg.values, 1)

Base.show(io::IO, seg::OrbitSegment{T}) where {T} =
    print(io, "OrbitSegment{", T, "}(d=", state_dimension(seg),
          ", M=", n_intervals(seg.mesh), ", m=", seg.mesh.degree,
          ", T=", seg.period, ", p=", seg.parameter,
          ", residual=", seg.residual_norm, ", converged=", seg.converged, ")")

"""
    PeriodicOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a periodic orbit `u(t + T) = u(t)` represented by an [`OrbitSegment`](@ref),
optionally paired with computed Floquet multipliers and Hamiltonian unfolding
scalars ([Doedel, Keller and Kernévez (1991)](@cite:Doedel1991a);
[Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003)).

**Fields:**
The `segment` holds one period, including its duration and solve diagnostics.
The vectors `floquet_multipliers` and `unfolding` hold the computed spectrum
and unfolding coefficients, respectively, and are empty when omitted.

```jldoctest
julia> using WaveOrbits

julia> seg = OrbitSegment(CollocationMesh(4, 2), zeros(2, 9), 2π, 1.0);

julia> po = PeriodicOrbit(seg);

julia> state_dimension(po)
2
```
"""
struct PeriodicOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    segment::OrbitSegment{T}
    floquet_multipliers::Vector{Complex{T}}
    unfolding::Vector{T}
    function PeriodicOrbit(segment::OrbitSegment{T},
                           floquet_multipliers::AbstractVector{<:Number} = Complex{T}[],
                           unfolding::AbstractVector{<:Real} = T[]) where {T<:AbstractFloat}
        return new{T}(segment, Vector{Complex{T}}(floquet_multipliers), Vector{T}(unfolding))
    end
end

state_dimension(po::PeriodicOrbit) = state_dimension(po.segment)

Base.show(io::IO, po::PeriodicOrbit{T}) where {T} =
    print(io, "PeriodicOrbit{", T, "}(d=", state_dimension(po),
          ", T=", po.segment.period, ", p=", po.segment.parameter,
          ", converged=", po.segment.converged, ")")

"""
    ConnectingOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a homoclinic, heteroclinic, reversible half-orbit, or multi-pulse
connecting orbit approaching equilibria `u_minus` as `t → -∞` and `u_plus` as
`t → +∞`, together with orthonormal bases for the asymptotic unstable subspace
`E^u(u_minus)` and stable subspace `E^s(u_plus)`, asymptotic eigenvalues,
unfolding parameters, and codimension-two homoclinic test-function values
([Beyn (1990)](@cite:BEYN1990); [Champneys, Kuznetsov and Sandstede (1996)](@cite:CHAMPNEYS1996);
[Champneys and Sandstede (2007)](@cite:Champneys2007)).

**Fields:**
The `kind` identifies the connection represented by `segment`. The limiting
equilibria `u_minus` and `u_plus` have spectra `eigvals_minus` and `eigvals_plus`.
The columns of `unstable_basis` and `stable_basis` span the departing and
arriving subspaces. The `unfolding` vector stores auxiliary coefficients and
`degeneracies` holds named bifurcation tests.

```jldoctest
julia> using WaveOrbits

julia> seg = OrbitSegment(CollocationMesh(4, 2), zeros(2, 9), 10.0, 1.0);

julia> co = ConnectingOrbit(:homoclinic, seg, zeros(2), zeros(2), reshape([1.0, 0.0], 2, 1), reshape([0.0, 1.0], 2, 1));

julia> co.kind
:homoclinic
```
"""
struct ConnectingOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    kind::Symbol
    segment::OrbitSegment{T}
    u_minus::Vector{T}
    u_plus::Vector{T}
    unstable_basis::Matrix{T}
    stable_basis::Matrix{T}
    eigvals_minus::Vector{Complex{T}}
    eigvals_plus::Vector{Complex{T}}
    unfolding::Vector{T}
    degeneracies::NamedTuple
    function ConnectingOrbit(kind::Symbol, segment::OrbitSegment{T},
                             u_minus::AbstractVector{<:Real},
                             u_plus::AbstractVector{<:Real},
                             unstable_basis::AbstractMatrix{<:Real},
                             stable_basis::AbstractMatrix{<:Real};
                             eigvals_minus::AbstractVector{<:Number} = Complex{T}[],
                             eigvals_plus::AbstractVector{<:Number} = Complex{T}[],
                             unfolding::AbstractVector{<:Real} = T[],
                             degeneracies::NamedTuple = NamedTuple()) where {T<:AbstractFloat}
        kind in (:homoclinic, :heteroclinic, :reversible_R1, :reversible_R2, :multipulse) ||
            throw(ArgumentError(lazy"Got connecting orbit kind = :$kind."))
        d = state_dimension(segment)
        length(u_minus) == d && length(u_plus) == d ||
            throw(DimensionMismatch(lazy"Equilibria dimensions ($(length(u_minus)), $(length(u_plus))) must match state dimension $d."))
        size(unstable_basis, 1) == d && size(stable_basis, 1) == d ||
            throw(DimensionMismatch("Asymptotic subspace basis row count must match state dimension $d."))
        return new{T}(kind, segment, Vector{T}(u_minus), Vector{T}(u_plus),
                      Matrix{T}(unstable_basis), Matrix{T}(stable_basis),
                      Vector{Complex{T}}(eigvals_minus), Vector{Complex{T}}(eigvals_plus),
                      Vector{T}(unfolding), degeneracies)
    end
end

state_dimension(co::ConnectingOrbit) = state_dimension(co.segment)

Base.show(io::IO, co::ConnectingOrbit{T}) where {T} =
    print(io, "ConnectingOrbit{", T, "}(:", co.kind, ", d=", state_dimension(co),
          ", T=", co.segment.period, ", p=", co.segment.parameter,
          ", converged=", co.segment.converged, ")")

"""
    MultiSegmentOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a coupled chain of `K ⩾ 1` [`OrbitSegment`](@ref) trajectories joined by
algebraic boundary and glue conditions in the multi-segment collocation
architecture of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Chapter 9, pp. 213–244.

**Fields:**
The ordered `segments` share the continuation `parameter` and auxiliary scalars
`aux_params`. The coupled solve reports `residual_norm`, `converged` and
additional diagnostics in `metadata`.

```jldoctest
julia> using WaveOrbits

julia> s1 = OrbitSegment(CollocationMesh(4, 2), zeros(2, 9), 1.0, 0.5);

julia> ms = MultiSegmentOrbit([s1], 0.5);

julia> length(ms.segments)
1
```
"""
struct MultiSegmentOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    segments::Vector{OrbitSegment{T}}
    parameter::T
    aux_params::Vector{T}
    residual_norm::T
    converged::Bool
    metadata::NamedTuple
    function MultiSegmentOrbit(segments::AbstractVector{OrbitSegment{T}},
                               parameter::Real;
                               aux_params::AbstractVector{<:Real} = T[],
                               residual_norm::Real = zero(T),
                               converged::Bool = true,
                               metadata::NamedTuple = NamedTuple()) where {T<:AbstractFloat}
        isempty(segments) && throw(ArgumentError("MultiSegmentOrbit requires at least one segment."))
        _check_finite_real("parameter", parameter)
        return new{T}(collect(OrbitSegment{T}, segments), T(parameter),
                      Vector{T}(aux_params), T(residual_norm), converged, metadata)
    end
end

state_dimension(ms::MultiSegmentOrbit) = state_dimension(first(ms.segments))

Base.show(io::IO, ms::MultiSegmentOrbit{T}) where {T} =
    print(io, "MultiSegmentOrbit{", T, "}(K=", length(ms.segments),
          ", p=", ms.parameter, ", residual=", ms.residual_norm,
          ", converged=", ms.converged, ")")

"""
    VariationalOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a coupled state orbit `state` together with its forward-tangent or
adjoint-variational trajectory `variation` and scalar multiplier, following
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 10, pp. 251–287.

**Fields:**
The `kind` selects a tangent, adjoint or optimal-control problem. The
trajectories `state` and `variation` are orbit segments. The scalar
`multiplier` depends on the problem, and `residual_norm` and `converged`
describe the solve.

```jldoctest
julia> using WaveOrbits

julia> s = OrbitSegment(CollocationMesh(4, 2), zeros(2, 9), 1.0, 0.0);

julia> vo = VariationalOrbit(:adjoint, s, s, 0.0);

julia> vo.kind
:adjoint
```
"""
struct VariationalOrbit{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    kind::Symbol
    state::OrbitSegment{T}
    variation::OrbitSegment{T}
    multiplier::T
    residual_norm::T
    converged::Bool
    function VariationalOrbit(kind::Symbol, state::OrbitSegment{T},
                              variation::OrbitSegment{T}, multiplier::Real;
                              residual_norm::Real = zero(T),
                              converged::Bool = true) where {T<:AbstractFloat}
        kind in (:tangent, :adjoint, :optimal_control) ||
            throw(ArgumentError(lazy"Got VariationalOrbit kind = :$kind. Choose :tangent, :adjoint, or :optimal_control."))
        state_dimension(state) == state_dimension(variation) ||
            throw(DimensionMismatch("State and variation segments must have the same state dimension."))
        _check_finite_real("multiplier", multiplier)
        return new{T}(kind, state, variation, T(multiplier), T(residual_norm), converged)
    end
end

state_dimension(vo::VariationalOrbit) = state_dimension(vo.state)

Base.show(io::IO, vo::VariationalOrbit{T}) where {T} =
    print(io, "VariationalOrbit{", T, "}(:", vo.kind, ", d=", state_dimension(vo),
          ", multiplier=", vo.multiplier, ", converged=", vo.converged, ")")

"""
    SpectralOrbitSolution{T<:AbstractFloat, B<:AbstractSpectralBasis} <: AbstractOrbitSolution{T}

Store a spectral boundary-value solution computed on a global rational
Chebyshev (`TB_n`/`TL_n`) or ultraspherical (`C^{(λ)}`) basis
([Boyd (2001)](@cite:Boyd2001), Chapter 17;
[Olver and Townsend (2013)](@cite:Olver2013)).

**Fields:**
The `basis` determines the physical `nodes`, nodal `values` and spectral
`coefficients`. The solution stores `parameter` and `aux_params` together
with `residual_norm`, the spectral decay indicator `tail_ratio` and the
flag `converged`.

```jldoctest
julia> using WaveOrbits

julia> SpectralOrbitSolution <: AbstractOrbitSolution
true
```
"""
struct SpectralOrbitSolution{T<:AbstractFloat, B<:AbstractSpectralBasis} <: AbstractOrbitSolution{T}
    basis::B
    nodes::Vector{T}
    values::Matrix{T}
    coefficients::Matrix{T}
    parameter::T
    aux_params::Vector{T}
    residual_norm::T
    tail_ratio::T
    converged::Bool
    function SpectralOrbitSolution(basis::B, nodes::AbstractVector{<:Real},
                                   values::AbstractMatrix{<:Real},
                                   coefficients::AbstractMatrix{<:Real},
                                   parameter::Real;
                                   aux_params::AbstractVector{<:Real} = Float64[],
                                   residual_norm::Real = 0.0,
                                   tail_ratio::Real = 0.0,
                                   converged::Bool = true) where {B<:AbstractSpectralBasis}
        T = float(promote_type(eltype(nodes), eltype(values), eltype(coefficients), typeof(parameter)))
        size(values, 1) == size(coefficients, 1) ||
            throw(DimensionMismatch("State rows of values and coefficients must match."))
        return new{T, B}(basis, Vector{T}(nodes), Matrix{T}(values), Matrix{T}(coefficients),
                         T(parameter), Vector{T}(aux_params), T(residual_norm),
                         T(tail_ratio), converged)
    end
end

state_dimension(sol::SpectralOrbitSolution) = size(sol.values, 1)

Base.show(io::IO, sol::SpectralOrbitSolution{T}) where {T} =
    print(io, "SpectralOrbitSolution{", T, "}(d=", state_dimension(sol),
          ", N=", length(sol.nodes), ", p=", sol.parameter,
          ", tail=", sol.tail_ratio, ", converged=", sol.converged, ")")

"""
    HBMSolution{T<:AbstractFloat} <: AbstractOrbitSolution{T}

Store a real truncated Fourier Harmonic Balance periodic orbit
`u(t) = a₀ + ∑_{k=1}^H (a_k cos(k ω t) + b_k sin(k ω t))` of angular frequency
`ω = 2π / T` ([Cochelin and Vergez (2009)](@cite:Cochelin2009);
[Karkar (2012)](@cite:Karkar2012), Chapter 4).

**Fields:**
The counts `state_dim` and `harmonics` give the row and column dimensions
of `acos` and `asin`. The vector `a0` holds the mean. The angular frequency
`omega` sets the `period`, and `n_samples` counts time samples per period
(zero when unspecified). Other fields record `parameter`, `aux_params`,
`residual_norm`, the harmonic decay indicator `tail_ratio` and `converged`.

```jldoctest
julia> using WaveOrbits

julia> sol = HBMSolution(2, [0.0], [1.0 0.0], [0.0 0.0], 1.0, 0.0);

julia> (sol.harmonics, sol.period ≈ 2π)
(2, true)
```
"""
struct HBMSolution{T<:AbstractFloat} <: AbstractOrbitSolution{T}
    harmonics::Int
    state_dim::Int
    omega::T
    period::T
    a0::Vector{T}
    acos::Matrix{T}
    asin::Matrix{T}
    parameter::T
    aux_params::Vector{T}
    residual_norm::T
    tail_ratio::T
    converged::Bool
    n_samples::Int
    function HBMSolution(harmonics::Integer, a0::AbstractVector{<:Real},
                         acos::AbstractMatrix{<:Real}, asin::AbstractMatrix{<:Real},
                         omega::Real, parameter::Real;
                         aux_params::AbstractVector{<:Real} = Float64[],
                         residual_norm::Real = 0.0,
                         tail_ratio::Real = 0.0,
                         converged::Bool = true,
                         n_samples::Integer = 0)
        H = _check_positive_int("harmonics", harmonics; min_val = 1)
        d = length(a0)
        d >= 1 || throw(ArgumentError("HBMSolution state dimension must be ⩾ 1."))
        size(acos) == (d, H) && size(asin) == (d, H) ||
            throw(DimensionMismatch(lazy"Expected ($d, $H) harmonic matrices, got $(size(acos)) and $(size(asin))."))
        _check_positive_real("omega", omega)
        _check_finite_real("parameter", parameter)
        ns = Int(n_samples)
        ns >= 0 || throw(ArgumentError("n_samples must be ⩾ 0."))
        T = float(promote_type(eltype(a0), eltype(acos), eltype(asin), typeof(omega), typeof(parameter)))
        ωT = T(omega)
        return new{T}(H, d, ωT, T(2) * T(π) / ωT, Vector{T}(a0), Matrix{T}(acos), Matrix{T}(asin),
                      T(parameter), Vector{T}(aux_params), T(residual_norm),
                      T(tail_ratio), converged, ns)
    end
end

state_dimension(sol::HBMSolution) = sol.state_dim

Base.show(io::IO, sol::HBMSolution{T}) where {T} =
    print(io, "HBMSolution{", T, "}(d=", sol.state_dim, ", H=", sol.harmonics,
          ", ω=", sol.omega, ", p=", sol.parameter,
          ", tail=", sol.tail_ratio, ", converged=", sol.converged, ")")

"""
    OrbitBranch{T<:AbstractFloat, S<:AbstractOrbitSolution{T}}

Store a one-parameter branch of continuous orbits returned by
[`continue_orbit`](@ref).

**Fields:**
The underlying `branch` is a `WaveContinuation.WaveBranch`. The vector
`orbits` contains the corresponding unpacked solutions in continuation
order, and `mesh_adaptations` counts remeshing passes.

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> isabstracttype(OrbitBranch)
false
```
"""
struct OrbitBranch{T<:AbstractFloat, S<:AbstractOrbitSolution{T}}
    branch::WaveBranch{T}
    orbits::Vector{S}
    mesh_adaptations::Int
end

Base.length(br::OrbitBranch) = length(br.orbits)
Base.getindex(br::OrbitBranch, i::Integer) = br.orbits[i]
Base.first(br::OrbitBranch) = first(br.orbits)
Base.last(br::OrbitBranch) = last(br.orbits)
Base.iterate(br::OrbitBranch, st...) = iterate(br.orbits, st...)

Base.show(io::IO, br::OrbitBranch{T, S}) where {T, S} =
    print(io, "OrbitBranch{", T, ", ", nameof(S), "}(", length(br.orbits),
          " orbits, ", length(special_points(br.branch)), " special points, ",
          br.mesh_adaptations, " mesh adaptations)")

# ---------------------------------------------------------------------------
# Generic pack / unpack utilities (ContinuationJet-safe for ANM!)
# ---------------------------------------------------------------------------

"""
    pack_segment(values, period, aux_params = Float64[]; free_period = true)

Pack nodal state matrix `values` of size `(d, n_nodes)`, optional free scalar
`period`, and auxiliary parameters `aux_params` into one flat vector consumed
by `WaveContinuation.ZeroProblem`. Preserves generic scalar types including
`ContinuationJet`.

```jldoctest
julia> using WaveOrbits

julia> v = pack_segment([1.0 2.0; 3.0 4.0], 5.0, [0.2]; free_period = true);

julia> length(v)
6
```
"""
function pack_segment(values::AbstractMatrix, period, aux_params::AbstractVector = Float64[];
                      free_period::Bool = true)
    E = promote_type(eltype(values),
                     free_period ? typeof(period) : eltype(values),
                     isempty(aux_params) ? eltype(values) : eltype(aux_params))
    n_state = length(values)
    n_per = free_period ? 1 : 0
    n_aux = length(aux_params)
    out = Vector{E}(undef, n_state + n_per + n_aux)
    @inbounds for i in 1:n_state
        out[i] = E(values[i])
    end
    idx = n_state
    if free_period
        idx += 1
        @inbounds out[idx] = E(period)
    end
    @inbounds for k in 1:n_aux
        out[idx + k] = E(aux_params[k])
    end
    return out
end

"""
    unpack_segment(u_flat, d, n_nodes; free_period = true, fixed_period = 1.0, n_aux = 0)

Unpack a flat continuation vector `u_flat` into `(values, period, aux_params)`,
where `values` is a `d × n_nodes` matrix. Preserves generic scalar types
including `ContinuationJet`.

```jldoctest
julia> using WaveOrbits

julia> v = pack_segment([1.0 2.0; 3.0 4.0], 5.0, [0.2]; free_period = true);

julia> vals, T, aux = unpack_segment(v, 2, 2; free_period = true, n_aux = 1);

julia> (vals == [1.0 2.0; 3.0 4.0], T == 5.0, aux == [0.2])
(true, true, true)
```
"""
function unpack_segment(u_flat::AbstractVector{E}, d::Integer, n_nodes::Integer;
                        free_period::Bool = true, fixed_period = one(E),
                        n_aux::Integer = 0) where {E<:Number}
    n_state = Int(d) * Int(n_nodes)
    expected = n_state + (free_period ? 1 : 0) + Int(n_aux)
    length(u_flat) == expected ||
        throw(DimensionMismatch(lazy"Expected packed segment vector of length $expected, got $(length(u_flat))."))
    vals = reshape(Vector{E}(@view u_flat[1:n_state]), Int(d), Int(n_nodes))
    idx = n_state
    period = if free_period
        idx += 1
        u_flat[idx]
    else
        E(fixed_period)
    end
    aux = Int(n_aux) > 0 ? Vector{E}(@view u_flat[(idx + 1):(idx + Int(n_aux))]) : E[]
    return vals, period, aux
end

# ---------------------------------------------------------------------------
# Generic-precision linear algebra kernels (Float32, Float64, Double64, BigFloat)
# ---------------------------------------------------------------------------

# Householder QR returning orthonormal thin Q (m × k) and upper-triangular R (k × n),
# working identically for Float32, Float64, Double64, and BigFloat.
function _generic_qr(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    m, n = size(A)
    k = min(m, n)
    if T === Float32 || T === Float64
        F = qr(Matrix{T}(A))
        return Matrix{T}(F.Q)[:, 1:k], Matrix{T}(F.R)[1:k, :]
    end
    R = Matrix{T}(A)
    Q = Matrix{T}(I, m, m)
    for j in 1:k
        # Householder reflection zeroing R[j+1:m, j]
        v = R[j:m, j]
        # Normalize each column independently before squaring. A common
        # matrix scale need not protect both columns of a reciprocal pair.
        scale = maximum(abs, v)
        iszero(scale) && continue
        v ./= scale
        nx = sqrt(sum(abs2, v))
        α = v[1] >= 0 ? -nx : nx
        v[1] -= α
        nv2 = sum(abs2, v)
        if iszero(nv2)
            continue
        end
        β = T(2) / nv2
        # Apply H = I - β v vᵀ from left to R[j:m, j:n]
        for c in j:n
            s = zero(T)
            @inbounds for r in eachindex(v)
                s += v[r] * R[j + r - 1, c]
            end
            s *= β
            @inbounds for r in eachindex(v)
                R[j + r - 1, c] -= s * v[r]
            end
        end
        R[j, j] = α * scale
        for r in (j + 1):m
            R[r, j] = zero(T)
        end
        # Accumulate Q = Q * H
        for r in 1:m
            s = zero(T)
            @inbounds for c in eachindex(v)
                s += Q[r, j + c - 1] * v[c]
            end
            s *= β
            @inbounds for c in eachindex(v)
                Q[r, j + c - 1] -= s * v[c]
            end
        end
    end
    return Q[:, 1:k], R[1:k, :]
end

# Deflation writes exact zeros. A second magnitude test would split an
# unbalanced conjugate pair whose small subdiagonal survived QR.
_schur_pair(H, i) = i < size(H, 1) && !iszero(H[i + 1, i])

# Scale before forming the quadratic discriminant or an eigenvector.
function _scaled_schur_block(H, i)
    A, B = H[i, i], H[i, i + 1]
    C, D = H[i + 1, i], H[i + 1, i + 1]
    scale = max(abs(A), abs(B), abs(C), abs(D))
    a, b, c, d = A / scale, B / scale, C / scale, D / scale
    δ = abs((a - d) / 2)
    bc = b * c
    if abs(bc) < floatmin(eltype(H))
        # In a very unbalanced block even the scaled product can underflow.
        # Form its square root first and factor the difference of squares.
        q = (sqrt(abs(B)) * sqrt(abs(C))) / scale
        opposite = signbit(B) != signbit(C)
        root = opposite ? sqrt(abs(δ - q)) * sqrt(δ + q) : hypot(δ, q)
        return a, b, c, d, scale, root, opposite && δ < q
    end
    disc = δ^2 + bc
    return a, b, c, d, scale, sqrt(abs(disc)), disc < 0
end

# Extract eigenvalues from a quasi-upper-triangular real Schur matrix T_mat.
function _schur_eigenvalues(T_mat::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(T_mat, 1)
    vals = Vector{Complex{T}}(undef, n)
    i = 1
    while i <= n
        if _schur_pair(T_mat, i)
            a, _, _, d, scale, root, nonreal = _scaled_schur_block(T_mat, i)
            tr = scale * ((a + d) / T(2))
            s = scale * root
            if !nonreal
                vals[i] = Complex{T}(tr + s, zero(T))
                vals[i + 1] = Complex{T}(tr - s, zero(T))
            else
                vals[i] = Complex{T}(tr, s)
                vals[i + 1] = Complex{T}(tr, -s)
            end
            i += 2
        else
            vals[i] = Complex{T}(T_mat[i, i], zero(T))
            i += 1
        end
    end
    return vals
end

# Pure-Julia Householder Hessenberg reduction: A = Q H Qᵀ.
function _generic_hessenberg(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(A, 1)
    H = Matrix{T}(A)
    Q = Matrix{T}(I, n, n)
    for k in 1:(n - 2)
        x = H[(k + 1):n, k]
        nx = sqrt(sum(abs2, x))
        iszero(nx) && continue
        α = x[1] >= 0 ? -nx : nx
        v = copy(x)
        v[1] -= α
        nv2 = sum(abs2, v)
        iszero(nv2) && continue
        β = T(2) / nv2
        # Left update H[k+1:n, k:n]
        for j in k:n
            s = zero(T)
            @inbounds for i in eachindex(v)
                s += v[i] * H[k + i, j]
            end
            s *= β
            @inbounds for i in eachindex(v)
                H[k + i, j] -= s * v[i]
            end
        end
        # Right update H[1:n, k+1:n]
        for i in 1:n
            s = zero(T)
            @inbounds for j in eachindex(v)
                s += H[i, k + j] * v[j]
            end
            s *= β
            @inbounds for j in eachindex(v)
                H[i, k + j] -= s * v[j]
            end
        end
        # Accumulate Q[:, k+1:n]
        for i in 1:n
            s = zero(T)
            @inbounds for j in eachindex(v)
                s += Q[i, k + j] * v[j]
            end
            s *= β
            @inbounds for j in eachindex(v)
                Q[i, k + j] -= s * v[j]
            end
        end
        for i in (k + 2):n
            H[i, k] = zero(T)
        end
    end
    return H, Q
end

# Apply 2×2 or 3×3 Householder reflector to rows/columns of H and columns of Q.
function _apply_small_householder!(H::Matrix{T}, Q::Matrix{T}, idx::UnitRange{Int},
                                   v_in::AbstractVector{T}, col_start::Int,
                                   row_end::Int) where {T<:AbstractFloat}
    n = size(H, 1)
    nx = sqrt(sum(abs2, v_in))
    iszero(nx) && return nothing
    α = v_in[1] >= 0 ? -nx : nx
    v = copy(v_in)
    v[1] -= α
    nv2 = sum(abs2, v)
    iszero(nv2) && return nothing
    β = T(2) / nv2
    i0 = first(idx) - 1
    for j in col_start:n
        s = zero(T)
        @inbounds for r in eachindex(v)
            s += v[r] * H[i0 + r, j]
        end
        s *= β
        @inbounds for r in eachindex(v)
            H[i0 + r, j] -= s * v[r]
        end
    end
    for i in 1:row_end
        s = zero(T)
        @inbounds for c in eachindex(v)
            s += H[i, i0 + c] * v[c]
        end
        s *= β
        @inbounds for c in eachindex(v)
            H[i, i0 + c] -= s * v[c]
        end
    end
    for i in 1:n
        s = zero(T)
        @inbounds for c in eachindex(v)
            s += Q[i, i0 + c] * v[c]
        end
        s *= β
        @inbounds for c in eachindex(v)
            Q[i, i0 + c] -= s * v[c]
        end
    end
    return nothing
end

# Standardize a 2×2 block with real eigenvalues into upper triangular form.
function _standardize_2x2_block!(H::Matrix{T}, Q::Matrix{T}, i::Int) where {T<:AbstractFloat}
    n = size(H, 1)
    _schur_pair(H, i) || return nothing
    a, b, c, d, _, s, nonreal = _scaled_schur_block(H, i)
    nonreal && return nothing
    tr = (a + d) / T(2)
    # Real eigenvalues: compute right eigenvector v = [x1, x2] of M = [a b; c d]
    # for eigenvalue λ (picking the better-conditioned row of M - λ I) and apply
    # Givens similarity Q = [cg -sg; sg cg] with first column v / ‖v‖ so (Qᵀ M Q)[2,1] = 0.
    λ = (a - d) >= 0 ? tr + s : tr - s
    # Two candidate right eigenvectors: [λ - d, c] (row 2) and [b, λ - a] (row 1).
    r1 = hypot(λ - d, c)
    r2 = hypot(b, λ - a)
    if r1 >= r2
        x1, x2, r = λ - d, c, r1
    else
        x1, x2, r = b, λ - a, r2
    end
    iszero(r) && return nothing
    cg = x1 / r
    sg = x2 / r
    # Left multiply rows (i, i+1) by [cg sg; -sg cg]
    for j in i:n
        h1, h2 = H[i, j], H[i + 1, j]
        H[i, j] = cg * h1 + sg * h2
        H[i + 1, j] = -sg * h1 + cg * h2
    end
    # Right multiply cols (i, i+1) by [cg -sg; sg cg]
    for k in 1:(i + 1)
        h1, h2 = H[k, i], H[k, i + 1]
        H[k, i] = cg * h1 + sg * h2
        H[k, i + 1] = -sg * h1 + cg * h2
    end
    H[i + 1, i] = zero(T)
    for k in 1:n
        q1, q2 = Q[k, i], Q[k, i + 1]
        Q[k, i] = cg * q1 + sg * q2
        Q[k, i + 1] = -sg * q1 + cg * q2
    end
    return nothing
end

# Generic-precision real Schur decomposition (Francis implicit double-shift QR).
function _generic_real_schur(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Real Schur requires a square matrix."))
    if T === Float32 || T === Float64
        F = schur(Matrix{T}(A))
        return (; T_mat = Matrix{T}(F.T), Z = Matrix{T}(F.Z),
                  values = Vector{Complex{T}}(F.values))
    end
    n == 0 && return (; T_mat = Matrix{T}(undef, 0, 0), Z = Matrix{T}(undef, 0, 0),
                        values = Complex{T}[])
    n == 1 && return (; T_mat = Matrix{T}(A), Z = ones(T, 1, 1),
                        values = Complex{T}[Complex{T}(A[1, 1], zero(T))])
    H, Q = _generic_hessenberg(A)
    tol = eps(T)
    hnorm = maximum(abs, H)
    hi = n
    max_iter = 60 * n
    iter = 0
    stuck = 0
    while hi > 1 && iter < max_iter
        iter += 1
        # Deflate negligible subdiagonal entries.
        lo = hi
        while lo > 1
            s = abs(H[lo - 1, lo - 1]) + abs(H[lo, lo])
            sub = abs(H[lo, lo - 1])
            sup = abs(H[lo - 1, lo])
            # A small subdiagonal can still make a large contribution to
            # the determinant if the opposite entry is large. Compare the
            # geometric mean without forming a potentially overflowing product.
            if sub <= tol * max(s, hnorm) &&
               (iszero(sub) || sqrt(sub) * sqrt(sup) <= sqrt(tol) * max(s, sub))
                H[lo, lo - 1] = zero(T)
                break
            end
            lo -= 1
        end
        if lo == hi
            hi -= 1
            stuck = 0
            continue
        elseif lo == hi - 1
            _standardize_2x2_block!(H, Q, lo)
            hi -= 2
            stuck = 0
            continue
        end
        stuck += 1
        # Choose Francis double shift (or exceptional shift every 10 stuck iterations).
        if stuck % 10 == 0
            s_shift = abs(H[hi, hi - 1]) + abs(H[hi - 1, hi - 2])
            tr = T(3) / T(2) * s_shift
            det_s = T(9) / T(16) * s_shift^2
        else
            a, b = H[hi - 1, hi - 1], H[hi - 1, hi]
            c, d = H[hi, hi - 1], H[hi, hi]
            tr = a + d
            det_s = a * d - b * c
        end
        # First column of (H - λ₁ I)(H - λ₂ I) on active block lo:hi
        h11, h12 = H[lo, lo], H[lo, lo + 1]
        h21, h22 = H[lo + 1, lo], H[lo + 1, lo + 1]
        h32 = H[lo + 2, lo + 1]
        x = h11 * (h11 - tr) + h12 * h21 + det_s
        y = h21 * (h11 + h22 - tr)
        z = h21 * h32
        for k in lo:(hi - 2)
            col_start = max(lo, k - 1)
            row_end = min(hi, k + 3)
            _apply_small_householder!(H, Q, k:(k + 2), T[x, y, z], col_start, row_end)
            if k > lo
                H[k + 1, k - 1] = zero(T)
                H[k + 2, k - 1] = zero(T)
            end
            if k < hi - 2
                x = H[k + 1, k]
                y = H[k + 2, k]
                z = H[k + 3, k]
            end
        end
        # Final 2×2 bulge chase at (hi-1):hi
        _apply_small_householder!(H, Q, (hi - 1):hi,
                                  T[H[hi - 1, hi - 2], H[hi, hi - 2]],
                                  hi - 2, hi)
        H[hi, hi - 2] = zero(T)
    end
    # Clean any 2×2 blocks with real eigenvalues across the whole matrix.
    i = 1
    while i < n
        if !iszero(H[i + 1, i])
            _standardize_2x2_block!(H, Q, i)
            i += iszero(H[i + 1, i]) ? 1 : 2
        else
            i += 1
        end
    end
    return (; T_mat = H, Z = Q, values = _schur_eigenvalues(H))
end

# Swap two adjacent diagonal blocks in real Schur form of sizes n1, n2 ∈ {1, 2}
# starting at row/column p (Golub & Van Loan §7.6.2, Bai & Demmel 1993).
function _swap_schur_blocks!(T_mat::Matrix{T}, Z::Matrix{T}, p::Int, n1::Int, n2::Int) where {T<:AbstractFloat}
    n = size(T_mat, 1)
    m = n1 + n2
    A11 = T_mat[p:(p + n1 - 1), p:(p + n1 - 1)]
    A22 = T_mat[(p + n1):(p + m - 1), (p + n1):(p + m - 1)]
    A12 = T_mat[p:(p + n1 - 1), (p + n1):(p + m - 1)]
    # Solve Sylvester equation A11 * X - X * A22 = -A12 for X (n1 × n2)
    K = zeros(T, n1 * n2, n1 * n2)
    rhs = zeros(T, n1 * n2)
    for j in 1:n2, i in 1:n1
        row = (j - 1) * n1 + i
        rhs[row] = -A12[i, j]
        for k in 1:n1
            K[row, (j - 1) * n1 + k] += A11[i, k]
        end
        for l in 1:n2
            K[row, (l - 1) * n1 + i] -= A22[l, j]
        end
    end
    xvec = lu(K) \ rhs
    X = reshape(xvec, n1, n2)
    # Orthonormal basis of [X; I_{n2}] via QR gives orthogonal swap matrix U (m × m)
    M_basis = vcat(X, Matrix{T}(I, n2, n2))
    # Full m × m Householder QR of M_basis
    U = Matrix{T}(I, m, m)
    R = copy(M_basis)
    for j in 1:n2
        col = R[j:m, j]
        nx = sqrt(sum(abs2, col))
        iszero(nx) && continue
        α = col[1] >= 0 ? -nx : nx
        v = copy(col)
        v[1] -= α
        nv2 = sum(abs2, v)
        iszero(nv2) && continue
        β = T(2) / nv2
        for c in j:n2
            s = sum(v[r] * R[j + r - 1, c] for r in eachindex(v)) * β
            for r in eachindex(v)
                R[j + r - 1, c] -= s * v[r]
            end
        end
        for r in 1:m
            s = sum(U[r, j + c - 1] * v[c] for c in eachindex(v)) * β
            for c in eachindex(v)
                U[r, j + c - 1] -= s * v[c]
            end
        end
    end
    idx = p:(p + m - 1)
    # Similarity transform T_mat <- Uᵀ T_mat U, Z <- Z U on slice idx
    T_mat[idx, p:n] = transpose(U) * T_mat[idx, p:n]
    T_mat[1:(p + m - 1), idx] = T_mat[1:(p + m - 1), idx] * U
    Z[:, idx] = Z[:, idx] * U
    # Zero strict lower-left block of swapped diagonal pair
    for r in (p + n2):(p + m - 1), c in p:(p + n2 - 1)
        T_mat[r, c] = zero(T)
    end
    # Standardize any resulting 2×2 blocks if they have real eigenvalues
    if n2 == 2
        _standardize_2x2_block!(T_mat, Z, p)
    end
    if n1 == 2
        _standardize_2x2_block!(T_mat, Z, p + n2)
    end
    return nothing
end

# Reorder real Schur decomposition so all blocks matching `select(λ)` move to top-left.
function _order_real_schur(A::AbstractMatrix{T}, select) where {T<:AbstractFloat}
    n = size(A, 1)
    if T === Float32 || T === Float64
        F = schur(Matrix{T}(A))
        flags = Bool[select(λ) for λ in F.values]
        # Count predicate matches, even when moving a conjugate pair
        # requires carrying an unselected partner with the selected root.
        k = count(flags)
        # Ensure conjugate pairs carry identical selection flag
        i = 1
        while i <= n
            if _schur_pair(F.T, i)
                flag = flags[i] || flags[i + 1]
                flags[i] = flag
                flags[i + 1] = flag
                i += 2
            else
                i += 1
            end
        end
        Fs = ordschur(F, flags)
        return (; T_mat = Matrix{T}(Fs.T), Z = Matrix{T}(Fs.Z),
                  values = Vector{Complex{T}}(Fs.values), n_selected = k)
    end
    sch = _generic_real_schur(A)
    T_mat = copy(sch.T_mat)
    Z = copy(sch.Z)
    # Identify block starts and sizes
    function _blocks(M)
        bs = Tuple{Int, Int, Bool}[]
        vals = _schur_eigenvalues(M)
        i = 1
        while i <= n
            if _schur_pair(M, i)
                push!(bs, (i, 2, select(vals[i]) || select(vals[i + 1])))
                i += 2
            else
                push!(bs, (i, 1, select(vals[i])))
                i += 1
            end
        end
        return bs
    end
    # Bubble selected blocks to the top-left
    moved = true
    while moved
        moved = false
        bs = _blocks(T_mat)
        for idx in 1:(length(bs) - 1)
            p1, s1, f1 = bs[idx]
            _, s2, f2 = bs[idx + 1]
            if !f1 && f2
                _swap_schur_blocks!(T_mat, Z, p1, s1, s2)
                moved = true
                break
            end
        end
    end
    vals = _schur_eigenvalues(T_mat)
    k = count(select, vals)
    return (; T_mat, Z, values = vals, n_selected = k)
end

# Compute one unit right null-vector of a nearly singular matrix A in generic precision.
function _generic_null_vector(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    m, n = size(A)
    if T === Float32 || T === Float64
        F = svd(Matrix{T}(A); full = true)
        v = Vector{T}(F.V[:, end])
        return v ./ norm(v)
    end
    if m < n
        # The last column of the full orthogonal factor of Aᵀ is
        # perpendicular to every row, even if leading columns of A vanish.
        Q = qr(Matrix(transpose(A))).Q
        return Vector{T}(Q[:, n])
    end
    # Generic precision: shifted inverse iteration on Aᵀ A
    G = transpose(A) * A
    # Power/inverse iteration on shifted G using QR factorization of A for initial estimate
    _, R = _generic_qr(A)
    # Find smallest diagonal of R
    k = min(m, n)
    v = zeros(T, n)
    idx_min = argmin([abs(R[i, i]) for i in 1:k])
    v[idx_min] = one(T)
    # Back-substitute R[1:idx_min-1, 1:idx_min-1] * y = -R[1:idx_min-1, idx_min]
    if idx_min > 1
        y = UpperTriangular(R[1:(idx_min - 1), 1:(idx_min - 1)]) \ (-R[1:(idx_min - 1), idx_min])
        v[1:(idx_min - 1)] = y
    end
    v ./= norm(v)
    # Refine with 4 steps of shifted inverse iteration on G + σ I
    scale = maximum(abs, G)
    σ = max(scale * eps(T), eps(T))
    F_g = lu(G + σ * Matrix{T}(I, n, n))
    for _ in 1:5
        w = F_g \ v
        nw = norm(w)
        iszero(nw) && break
        v = w ./ nw
    end
    return v
end
