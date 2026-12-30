# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Generic-precision Gauss–Legendre and Gauss–Lobatto quadrature, barycentric
# Lagrange interpolation and differentiation matrices, collocation operators,
# piecewise-polynomial orbit evaluation, L² inner products, and phase conditions.

export gauss_legendre, gauss_lobatto, base_nodes_unit,
       barycentric_weights, lagrange_eval_matrix, lagrange_diff_matrix,
       collocation_matrices, mesh_base_grid, segment_quadrature_weights,
       segment_l2_weights, evaluate_orbit, evaluate_orbit_derivative,
       resample_segment, orbit_integral, orbit_l2_norm,
       orbit_l2_dot, build_integral_phase_condition

# Evaluate Legendre polynomial P_m(x) and its derivative P'_m(x) at x ∈ [-1, 1]
# via the three-term recurrence in generic floating-point precision T.
function _legendre_p_dp(m::Int, x::T) where {T<:AbstractFloat}
    if m == 0
        return one(T), zero(T)
    elseif m == 1
        return x, one(T)
    end
    p_prev = one(T)
    p_curr = x
    for k in 2:m
        p_next = (T(2k - 1) * x * p_curr - T(k - 1) * p_prev) / T(k)
        p_prev = p_curr
        p_curr = p_next
    end
    denom = x * x - one(T)
    dp = iszero(denom) ? (x > 0 ? T(m * (m + 1)) / T(2) : (isodd(m) ? one(T) : -one(T)) * T(m * (m + 1)) / T(2)) :
         T(m) * (x * p_curr - p_prev) / denom
    return p_curr, dp
end

# The last few interior abscissas may round to one or to each other
# on conversion. Assign the nearest distinct interior Float32 values.
function _interior_float32!(nodes, last_interior)
    upper = 1f0
    for i in last_interior:-1:1
        nodes[i] < upper && break
        upper = nodes[i] = prevfloat(upper)
    end
    return nodes
end

"""
    gauss_legendre(m; T = Float64)
    gauss_legendre(::Type{T}, m)

Compute the `m`-point Gauss–Legendre quadrature nodes `c ∈ (0, 1)` and positive
weights `w` (summing to `1`) on the unit interval `[0, 1]` in floating-point
precision `T` (`Float32`, `Float64`, `Double64`, or `BigFloat`). Nodes are
computed by Newton refinement of the Legendre polynomial `P_m` and integrate
every polynomial of degree `⩽ 2m - 1` exactly up to `unit_roundoff(T)`
([Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Section 5.4,
pp. 210–214; [de Boor and Swartz (1973)](@cite:DeBoor1973)).

```jldoctest
julia> using WaveOrbits

julia> c, w = gauss_legendre(3);

julia> isapprox(sum(w .* c.^5), 1/6; atol = 1e-15)
true
```
"""
function gauss_legendre(::Type{T}, m::Integer) where {T<:AbstractFloat}
    n = _check_positive_int("m", m)
    if T === Float32
        # At large degree, a Float32 Newton iterate can land on ±1.
        c, w = gauss_legendre(Float64, n)
        return _interior_float32!(Float32.(c), n), Float32.(w)
    end
    nodes = Vector{T}(undef, n)
    weights = Vector{T}(undef, n)
    half_n = fld(n + 1, 2)
    piT = T(π)
    tol = T(8) * eps(T)
    for i in 1:half_n
        # Asymptotic initial guess on [-1, 1] ordered from -1 to +1.
        θ = piT * (T(n - i + 1) - T(1) / T(4)) / (T(n) + T(1) / T(2))
        x = cos(θ)
        # Refine symmetric root in (-1, 1) with quadratic Newton convergence.
        for _ in 1:40
            p, dp = _legendre_p_dp(n, x)
            dx = p / dp
            x -= dx
            if abs(dx) <= tol * (one(T) + abs(x))
                break
            end
        end
        _, dp = _legendre_p_dp(n, x)
        wk = one(T) / ((one(T) - x * x) * dp * dp) # already divided by 2 for [0, 1]
        c_left = (one(T) - abs(x)) / T(2)
        c_right = (one(T) + abs(x)) / T(2)
        if i == n - i + 1
            nodes[i] = T(1) / T(2)
            weights[i] = wk
        else
            nodes[i] = c_left
            nodes[n - i + 1] = c_right
            weights[i] = wk
            weights[n - i + 1] = wk
        end
    end
    return nodes, weights
end
gauss_legendre(m::Integer; T::Type{<:AbstractFloat} = Float64) = gauss_legendre(T, m)

"""
    gauss_lobatto(m; T = Float64)
    gauss_lobatto(::Type{T}, m)

Compute the `m + 1` Gauss–Lobatto nodes `0 = σ₀ < σ₁ < ⋯ < σ_m = 1` on `[0, 1]`
in floating-point precision `T`, where interior nodes are zeros of `P'_m(2σ - 1)`.
Endpoint inclusion guarantees exact `C⁰` continuity across mesh interfaces
while avoiding Runge instability at high collocation degrees.

```jldoctest
julia> using WaveOrbits

julia> σ = gauss_lobatto(2);

julia> σ ≈ [0.0, 0.5, 1.0]
true
```
"""
function gauss_lobatto(::Type{T}, m::Integer) where {T<:AbstractFloat}
    n = _check_positive_int("m", m)
    if T === Float32
        return _interior_float32!(Float32.(gauss_lobatto(Float64, n)), n)
    end
    nodes = Vector{T}(undef, n + 1)
    nodes[1] = zero(T)
    nodes[end] = one(T)
    if n == 1
        return nodes
    elseif n == 2
        nodes[2] = T(1) / T(2)
        return nodes
    end
    piT = T(π)
    tol = T(8) * eps(T)
    n_int = n - 1
    half_int = fld(n_int + 1, 2)
    for j in 1:half_int
        # Interior root index j corresponds to cos(π * (n - j) / n) in (-1, 0].
        x = -cos(piT * T(j) / T(n))
        for _ in 1:40
            p, dp = _legendre_p_dp(n, x)
            # (1 - x^2) P''_n(x) = 2 x P'_n(x) - n(n+1) P_n(x)
            ddp = (T(2) * x * dp - T(n * (n + 1)) * p) / (one(T) - x * x)
            dx = dp / ddp
            x -= dx
            if abs(dx) <= tol * (one(T) + abs(x))
                break
            end
        end
        s_left = (one(T) - abs(x)) / T(2)
        s_right = (one(T) + abs(x)) / T(2)
        if j == n_int - j + 1
            nodes[j + 1] = T(1) / T(2)
        else
            nodes[j + 1] = s_left
            nodes[n + 1 - j] = s_right
        end
    end
    return nodes
end
gauss_lobatto(m::Integer; T::Type{<:AbstractFloat} = Float64) = gauss_lobatto(T, m)

"""
    base_nodes_unit(::Type{T}, m, kind = :lobatto)

Return the `m + 1` Lagrange base nodes on `[0, 1]` for collocation degree `m`
with either `:lobatto` (Gauss–Lobatto) or `:equidistant` spacing.

```jldoctest
julia> using WaveOrbits

julia> base_nodes_unit(Float64, 3, :equidistant) ≈ [0.0, 1/3, 2/3, 1.0]
true
```
"""
function base_nodes_unit(::Type{T}, m::Integer, kind::Symbol = :lobatto) where {T<:AbstractFloat}
    n = _check_positive_int("m", m)
    if kind === :lobatto
        return gauss_lobatto(T, n)
    elseif kind === :equidistant
        pts = [T(k) / T(n) for k in 0:n]
        pts[1] = zero(T)
        pts[end] = one(T)
        return pts
    else
        throw(ArgumentError(lazy"Got base_nodes = :$kind. Choose :lobatto or :equidistant."))
    end
end

"""
    barycentric_weights(nodes)

Compute normalized barycentric Lagrange weights `λ_j = 1 / ∏_{k ≠ j} (x_j - x_k)`
for distinct nodes `nodes` in generic precision `T`
([Berrut and Trefethen (2004)](@cite:Berrut2004), Section 3).

```jldoctest
julia> using WaveOrbits

julia> w = barycentric_weights([0.0, 0.5, 1.0]);

julia> w ./ w[1] ≈ [1.0, -2.0, 1.0]
true
```
"""
function barycentric_weights(nodes::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(nodes)
    n >= 1 || throw(ArgumentError("Need at least one node for barycentric weights."))
    λ = ones(T, n)
    # Rescale pairwise differences by interval span to prevent overflow/underflow at high degree.
    span = maximum(nodes) - minimum(nodes)
    scale = iszero(span) ? one(T) : span / T(4)
    for j in 1:n
        prod_j = one(T)
        xj = nodes[j]
        for k in 1:n
            k == j && continue
            diff = (xj - nodes[k]) / scale
            iszero(diff) && throw(ArgumentError("Interpolation nodes must be distinct."))
            prod_j *= diff
        end
        λ[j] = one(T) / prod_j
    end
    maxw = maximum(abs, λ)
    if !iszero(maxw)
        λ ./= maxw
    end
    return λ
end

"""
    lagrange_eval_matrix(src, dst)

Assemble the `length(dst) × length(src)` barycentric Lagrange interpolation
matrix `L` mapping nodal values at `src` to polynomial values at `dst`
([Berrut and Trefethen (2004)](@cite:Berrut2004), Eq. (4.2)).

```jldoctest
julia> using WaveOrbits

julia> L = lagrange_eval_matrix([0.0, 0.5, 1.0], [0.25]);

julia> (L * [0.0, 0.25, 1.0])[1] ≈ 0.0625
true
```
"""
function lagrange_eval_matrix(src::AbstractVector{T}, dst::AbstractVector{T}) where {T<:AbstractFloat}
    ns = length(src)
    nd = length(dst)
    λ = barycentric_weights(src)
    L = zeros(T, nd, ns)
    for i in 1:nd
        xi = dst[i]
        nearest = argmin(j -> abs(xi - src[j]), 1:ns)
        δ = xi - src[nearest]
        if iszero(δ)
            L[i, nearest] = one(T)
        else
            # Cancel the nearest pole before summing the barycentric terms.
            s = zero(T)
            for j in 1:ns
                val = λ[j] * (δ / (xi - src[j]))
                L[i, j] = val
                s += val
            end
            for j in 1:ns
                L[i, j] /= s
            end
        end
    end
    return L
end

"""
    lagrange_diff_matrix(src, dst)

Assemble the `length(dst) × length(src)` barycentric Lagrange differentiation
matrix `D` mapping nodal values at `src` to first-derivative values `p'(dst)`
([Berrut and Trefethen (2004)](@cite:Berrut2004), Section 9.3).

```jldoctest
julia> using WaveOrbits

julia> D = lagrange_diff_matrix([0.0, 0.5, 1.0], [0.25, 0.75]);

julia> D * [0.0, 0.25, 1.0] ≈ [0.5, 1.5]
true
```
"""
function lagrange_diff_matrix(src::AbstractVector{T}, dst::AbstractVector{T}) where {T<:AbstractFloat}
    ns = length(src)
    nd = length(dst)
    λ = barycentric_weights(src)
    D = zeros(T, nd, ns)
    for i in 1:nd
        xi = dst[i]
        nearest = argmin(j -> abs(xi - src[j]), 1:ns)
        δ = xi - src[nearest]
        # Differentiate the pole-cancelled weights λₖ δ / (x - xₖ).
        # The nearest weight is constant, including at an exact node.
        S, Sp = λ[nearest], zero(T)
        for k in 1:ns
            k == nearest && continue
            dx = xi - src[k]
            ratio = δ / dx
            S += λ[k] * ratio
            D[i, k] = λ[k] * ((one(T) - ratio) / dx)
            Sp += D[i, k]
        end
        row_sum = zero(T)
        for k in 1:ns
            k == nearest && continue
            lk = λ[k] * (δ / (xi - src[k])) / S
            D[i, k] = (D[i, k] - lk * Sp) / S
            row_sum += D[i, k]
        end
        D[i, nearest] = -row_sum
    end
    return D
end

"""
    collocation_matrices(::Type{T}, m; base_nodes = :lobatto)
    collocation_matrices(m; T = Float64, base_nodes = :lobatto)

Build the reference-interval collocation operators on `[0, 1]` for polynomial
degree `m`: base nodes `sigma` (`m + 1`), Gauss–Legendre collocation points `c`
and weights `w` (`m`), evaluation matrix `L` (`m × (m + 1)`), and
differentiation matrix `D` (`m × (m + 1)`)
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Section 6.1, pp. 122–125).

```jldoctest
julia> using WaveOrbits

julia> ops = collocation_matrices(Float64, 3);

julia> (size(ops.L), size(ops.D))
((3, 4), (3, 4))
```
"""
function collocation_matrices(::Type{T}, m::Integer; base_nodes::Symbol = :lobatto) where {T<:AbstractFloat}
    n = _check_positive_int("m", m)
    sigma = base_nodes_unit(T, n, base_nodes)
    c, w = gauss_legendre(T, n)
    L = lagrange_eval_matrix(sigma, c)
    D = lagrange_diff_matrix(sigma, c)
    return (; sigma, c, w, L, D)
end
collocation_matrices(m::Integer; T::Type{<:AbstractFloat} = Float64, base_nodes::Symbol = :lobatto) =
    collocation_matrices(T, m; base_nodes = base_nodes)

"""
    mesh_base_grid(mesh::CollocationMesh; base_nodes = :lobatto)

Return the vector of `M * m + 1` global coordinates `τ ∈ [0, 1]` corresponding
to all nodal columns of an [`OrbitSegment`](@ref) on `mesh`.

```jldoctest
julia> using WaveOrbits

julia> g = mesh_base_grid(CollocationMesh(2, 2));

julia> g ≈ [0.0, 0.25, 0.5, 0.75, 1.0]
true
```
"""
function mesh_base_grid(mesh::CollocationMesh{T}; base_nodes::Symbol = :lobatto) where {T}
    M = n_intervals(mesh)
    m = mesh.degree
    sigma = base_nodes_unit(T, m, base_nodes)
    grid = Vector{T}(undef, M * m + 1)
    for j in 1:M
        t0 = mesh.nodes[j]
        h = mesh.nodes[j + 1] - t0
        base_idx = (j - 1) * m
        for l in 1:m
            grid[base_idx + l] = t0 + h * sigma[l]
        end
    end
    grid[end] = one(T)
    return grid
end

"""
    segment_quadrature_weights(mesh::CollocationMesh; base_nodes = :lobatto)

Return composite Gauss–Legendre nodal weights of length `M * m + 1` such that
`sum(w .* v)` evaluates `∫₀¹ v(τ) dτ` exactly for every continuous piecewise
polynomial of degree `⩽ m` on `mesh`.

```jldoctest
julia> using WaveOrbits

julia> w = segment_quadrature_weights(CollocationMesh(4, 3));

julia> sum(w) ≈ 1.0
true
```
"""
function segment_quadrature_weights(mesh::CollocationMesh{T}; base_nodes::Symbol = :lobatto) where {T}
    M = n_intervals(mesh)
    m = mesh.degree
    ops = collocation_matrices(T, m; base_nodes = base_nodes)
    w_loc = transpose(ops.L) * ops.w # length m + 1
    weights = zeros(T, M * m + 1)
    for j in 1:M
        h = mesh.nodes[j + 1] - mesh.nodes[j]
        idx0 = (j - 1) * m
        for l in 1:(m + 1)
            weights[idx0 + l] += h * w_loc[l]
        end
    end
    return weights
end

# Products of two degree-m interpolants require a rule exact through 2m.
function _l2_rule(::Type{T}, m, base_nodes) where {T}
    c, w = gauss_legendre(T, m + 1)
    L = lagrange_eval_matrix(base_nodes_unit(T, m, base_nodes), c)
    return (; c, w, L)
end

"""
    segment_l2_weights(mesh::CollocationMesh; base_nodes = :lobatto)

Return strictly positive diagonal `L²` nodal weights of length `M * m + 1`
suitable for `WaveContinuation.WeightedMetric` so pseudo-arclength step sizes
remain invariant under mesh refinement and adaptation
([Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapter 9).

```jldoctest
julia> using WaveOrbits

julia> w = segment_l2_weights(CollocationMesh(4, 3));

julia> all(>(0), w)
true
```
"""
function segment_l2_weights(mesh::CollocationMesh{T}; base_nodes::Symbol = :lobatto) where {T}
    M = n_intervals(mesh)
    m = mesh.degree
    ops = _l2_rule(T, m, base_nodes)
    # Strictly positive diagonal mass lumping ∫₀¹ ℓ_l(σ)^2 dσ > 0 scaled so sum = 1 per interval.
    w_loc = Vector{T}(undef, m + 1)
    for l in 1:(m + 1)
        s = zero(T)
        for k in eachindex(ops.w)
            s += ops.w[k] * ops.L[k, l]^2
        end
        w_loc[l] = s
    end
    w_loc ./= sum(w_loc)
    weights = zeros(T, M * m + 1)
    for j in 1:M
        h = mesh.nodes[j + 1] - mesh.nodes[j]
        idx0 = (j - 1) * m
        for l in 1:(m + 1)
            weights[idx0 + l] += h * w_loc[l]
        end
    end
    return weights
end

# Permit roundoff at the endpoints, then clamp the coordinate used for
# both the interval lookup and the local polynomial evaluation.
function _orbit_coordinate(seg::OrbitSegment{T}, τ, physical) where {T}
    s = physical ? T(τ) / seg.period : T(τ)
    slack = T(16) * eps(T)
    isfinite(s) && -slack <= s <= one(T) + slack ||
        throw(DomainError(τ, physical ? "Time must lie in [0, period]." :
                                      "The normalized coordinate must lie in [0, 1]."))
    return clamp(s, zero(T), one(T))
end

# Locate subinterval index j ∈ 1:M containing τ ∈ [0, 1].
function _locate_interval(mesh::CollocationMesh{T}, τ::Real) where {T}
    M = n_intervals(mesh)
    t = clamp(T(τ), zero(T), one(T))
    if t >= one(T)
        return M
    end
    j = searchsortedlast(mesh.nodes, t)
    return clamp(j, 1, M)
end

"""
    evaluate_orbit(seg::OrbitSegment, τ; physical = false)

Evaluate the piecewise-polynomial orbit `seg` at normalized coordinate
`τ ∈ [0, 1]` (or at physical time `t ∈ [0, seg.period]` when `physical = true`)
using barycentric Lagrange interpolation on the enclosing subinterval.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 2);

julia> g = mesh_base_grid(mesh);

julia> seg = OrbitSegment(mesh, reshape(g.^2, 1, :), 2.0, 0.0);

julia> evaluate_orbit(seg, 0.37)[1] ≈ 0.37^2
true
```
"""
function evaluate_orbit(seg::OrbitSegment{T}, τ::Real; physical::Bool = false) where {T}
    s = _orbit_coordinate(seg, τ, physical)
    j = _locate_interval(seg.mesh, s)
    t0 = seg.mesh.nodes[j]
    h = seg.mesh.nodes[j + 1] - t0
    σ_eval = (s - t0) / h
    m = seg.mesh.degree
    sigma = base_nodes_unit(T, m, seg.base_nodes)
    L_row = lagrange_eval_matrix(sigma, T[σ_eval])
    cols = ((j - 1) * m + 1):(j * m + 1)
    d = state_dimension(seg)
    out = zeros(T, d)
    @inbounds for l in 1:(m + 1)
        w = L_row[1, l]
        col = cols[l]
        for r in 1:d
            out[r] += w * seg.values[r, col]
        end
    end
    return out
end

"""
    evaluate_orbit_derivative(seg::OrbitSegment, τ; physical = false)

Evaluate the piecewise-polynomial derivative `du/dτ` at `τ ∈ [0, 1]` (or the
physical time derivative `du/dt = (1/T) du/dτ` at `t ∈ [0, seg.period]` when
`physical = true`).

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 2);

julia> g = mesh_base_grid(mesh);

julia> seg = OrbitSegment(mesh, reshape(g.^2, 1, :), 2.0, 0.0);

julia> evaluate_orbit_derivative(seg, 0.37)[1] ≈ 2 * 0.37
true
```
"""
function evaluate_orbit_derivative(seg::OrbitSegment{T}, τ::Real; physical::Bool = false) where {T}
    s = _orbit_coordinate(seg, τ, physical)
    j = _locate_interval(seg.mesh, s)
    t0 = seg.mesh.nodes[j]
    h = seg.mesh.nodes[j + 1] - t0
    σ_eval = (s - t0) / h
    m = seg.mesh.degree
    sigma = base_nodes_unit(T, m, seg.base_nodes)
    D_row = lagrange_diff_matrix(sigma, T[σ_eval])
    cols = ((j - 1) * m + 1):(j * m + 1)
    scale = physical ? one(T) / (h * seg.period) : one(T) / h
    d = state_dimension(seg)
    out = zeros(T, d)
    @inbounds for l in 1:(m + 1)
        w = scale * D_row[1, l]
        col = cols[l]
        for r in 1:d
            out[r] += w * seg.values[r, col]
        end
    end
    return out
end

"""
    resample_segment(seg::OrbitSegment, new_mesh::CollocationMesh; base_nodes = seg.base_nodes)

Interpolate `seg` onto a new [`CollocationMesh`](@ref), preserving the period,
parameter and auxiliary parameters. The result is an initial guess with
`converged = false`. Its residual and mesh error are unknown until correction.

```jldoctest
julia> using WaveOrbits

julia> m1 = CollocationMesh(4, 3);

julia> g1 = mesh_base_grid(m1);

julia> s1 = OrbitSegment(m1, reshape(g1.^3, 1, :), 1.0, 0.0);

julia> s2 = resample_segment(s1, CollocationMesh(7, 3));

julia> evaluate_orbit(s2, 0.41)[1] ≈ 0.41^3
true
```
"""
function resample_segment(seg::OrbitSegment{T}, new_mesh::CollocationMesh{S};
                          base_nodes::Symbol = seg.base_nodes) where {T, S}
    P = promote_type(T, S)
    meshP = CollocationMesh(Vector{P}(new_mesh.nodes), new_mesh.degree)
    grid = mesh_base_grid(meshP; base_nodes = base_nodes)
    d = state_dimension(seg)
    vals = Matrix{P}(undef, d, length(grid))
    for (idx, τ) in enumerate(grid)
        vals[:, idx] = P.(evaluate_orbit(seg, τ))
    end
    return OrbitSegment(meshP, vals, P(seg.period), P(seg.parameter);
                        base_nodes = base_nodes, aux_params = P.(seg.aux_params),
                        residual_norm = P(NaN), mesh_error = P(NaN),
                        converged = false, metadata = seg.metadata)
end

"""
    orbit_integral(func, seg::OrbitSegment)

Evaluate the composite Gauss–Legendre integral `∫₀¹ func(u(τ), τ) dτ` over
`seg` using the exact `m`-point Gauss–Legendre quadrature on every subinterval.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 3);

julia> g = mesh_base_grid(mesh);

julia> seg = OrbitSegment(mesh, reshape(g.^2, 1, :), 1.0, 0.0);

julia> isapprox(orbit_integral((u, τ) -> u[1], seg), 1/3; atol = 1e-15)
true
```
"""
function orbit_integral(func, seg::OrbitSegment{T}) where {T}
    M = n_intervals(seg.mesh)
    m = seg.mesh.degree
    ops = collocation_matrices(T, m; base_nodes = seg.base_nodes)
    d = state_dimension(seg)
    u_c = Vector{T}(undef, d)
    acc = zero(_acc_type(T))
    for j in 1:M
        t0 = seg.mesh.nodes[j]
        h = seg.mesh.nodes[j + 1] - t0
        cols = ((j - 1) * m + 1):(j * m + 1)
        for k in 1:m
            τ = t0 + h * ops.c[k]
            fill!(u_c, zero(T))
            @inbounds for l in 1:(m + 1)
                wL = ops.L[k, l]
                col = cols[l]
                for r in 1:d
                    u_c[r] += wL * seg.values[r, col]
                end
            end
            acc += _acc_type(T)(h * ops.w[k]) * _acc_type(T)(func(u_c, τ))
        end
    end
    return T(acc)
end

"""
    orbit_l2_dot(u_vals, v_vals, mesh::CollocationMesh; base_nodes = :lobatto)

Compute the exact piecewise-polynomial `L²([0, 1])` inner product
`∫₀¹ ⟨u(τ), v(τ)⟩ dτ` with `m + 1` Gauss–Legendre points per interval,
which integrate products of degree `2m` exactly up to roundoff.
Preserves `ContinuationJet` element types for native Taylor-jet `ANM`.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 3);

julia> g = mesh_base_grid(mesh);

julia> u = reshape(g, 1, :);

julia> isapprox(orbit_l2_dot(u, u, mesh), 1/3; atol = 1e-15)
true
```
"""
function orbit_l2_dot(u_vals::AbstractMatrix, v_vals::AbstractMatrix,
                      mesh::CollocationMesh{T}; base_nodes::Symbol = :lobatto) where {T}
    size(u_vals) == size(v_vals) ||
        throw(DimensionMismatch(lazy"State matrices $(size(u_vals)) and $(size(v_vals)) must match."))
    d, nn = size(u_vals)
    nn == n_base_nodes(mesh) ||
        throw(DimensionMismatch(lazy"Expected $(n_base_nodes(mesh)) nodal columns, got $nn."))
    M = n_intervals(mesh)
    m = mesh.degree
    ops = _l2_rule(T, m, base_nodes)
    E = promote_type(eltype(u_vals), eltype(v_vals), T)
    acc = zero(E)
    for j in 1:M
        h = mesh.nodes[j + 1] - mesh.nodes[j]
        cols = ((j - 1) * m + 1):(j * m + 1)
        for k in eachindex(ops.w)
            wk = h * ops.w[k]
            dot_k = zero(E)
            for r in 1:d
                ur = zero(E)
                vr = zero(E)
                @inbounds for l in 1:(m + 1)
                    Lkl = ops.L[k, l]
                    col = cols[l]
                    ur += Lkl * u_vals[r, col]
                    vr += Lkl * v_vals[r, col]
                end
                dot_k += ur * vr
            end
            acc += wk * dot_k
        end
    end
    return acc
end

"""
    orbit_l2_norm(seg::OrbitSegment)

Return the `L²([0, 1])` norm `√(∫₀¹ ‖u(τ)‖₂² dτ)` of `seg`.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(4, 3);

julia> g = mesh_base_grid(mesh);

julia> seg = OrbitSegment(mesh, reshape(g, 1, :), 1.0, 0.0);

julia> isapprox(orbit_l2_norm(seg), 1 / sqrt(3); atol = 1e-15)
true
```
"""
orbit_l2_norm(seg::OrbitSegment{T}) where {T} =
    sqrt(max(zero(T), orbit_l2_dot(seg.values, seg.values, seg.mesh; base_nodes = seg.base_nodes)))

"""
    build_integral_phase_condition(seg::OrbitSegment)
    build_integral_phase_condition(values, mesh::CollocationMesh; base_nodes = :lobatto)

Construct an [`IntegralPhaseCondition`](@ref) whose reference derivative
`u'_ref` is computed analytically on each subinterval at the Gauss–Legendre
collocation points (stored as a `(d, M * m)` collocation-point matrix paired
with the `(d, M * m)` collocation values of `u_ref`, or nodal derivatives for
consistent integral projection `∫₀¹ ⟨u(τ) − u_ref(τ), u'_ref(τ)⟩ dτ = 0`).

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(6, 3);

julia> g = mesh_base_grid(mesh);

julia> vals = vcat(cos.(2π .* g)', sin.(2π .* g)');

julia> pc = build_integral_phase_condition(vals, mesh);

julia> size(pc.reference) == (2, 18)
true
```
"""
function build_integral_phase_condition(values::AbstractMatrix{<:Real},
                                        mesh::CollocationMesh{T};
                                        base_nodes::Symbol = :lobatto) where {T}
    d, nn = size(values)
    nn == n_base_nodes(mesh) ||
        throw(DimensionMismatch(lazy"Expected $(n_base_nodes(mesh)) nodal columns, got $nn."))
    M = n_intervals(mesh)
    m = mesh.degree
    ops = collocation_matrices(T, m; base_nodes = base_nodes)
    P = promote_type(T, float(eltype(values)))
    u_ref_c = zeros(P, d, M * m)
    du_ref_c = zeros(P, d, M * m)
    for j in 1:M
        h = P(mesh.nodes[j + 1] - mesh.nodes[j])
        cols = ((j - 1) * m + 1):(j * m + 1)
        for k in 1:m
            c_idx = (j - 1) * m + k
            for r in 1:d
                ur = zero(P)
                dur = zero(P)
                @inbounds for l in 1:(m + 1)
                    v_rl = P(values[r, cols[l]])
                    ur += P(ops.L[k, l]) * v_rl
                    dur += (P(ops.D[k, l]) / h) * v_rl
                end
                u_ref_c[r, c_idx] = ur
                du_ref_c[r, c_idx] = dur
            end
        end
    end
    return IntegralPhaseCondition(u_ref_c, du_ref_c)
end

build_integral_phase_condition(seg::OrbitSegment) =
    build_integral_phase_condition(seg.values, seg.mesh; base_nodes = seg.base_nodes)

# Evaluate both reference formats on the same product quadrature rule.
# With m Gauss samples the interpolant has degree m-1. The omitted
# degree-m Legendre mode is orthogonal to the reference derivative.
function _phase_rule(pc, mesh::CollocationMesh{T}, base_nodes, d) where {T}
    m = mesh.degree
    size(pc.reference, 1) == d || throw(DimensionMismatch("Wrong phase reference dimension."))
    nr = size(pc.reference, 2)
    ops = _l2_rule(T, m, base_nodes)
    if nr == n_base_nodes(mesh)
        return ops, ops.L
    elseif nr == n_base_nodes(mesh) - 1
        c, _ = gauss_legendre(T, m)
        return ops, lagrange_eval_matrix(c, ops.c)
    end
    throw(DimensionMismatch("Supply M*m Gauss samples or M*m+1 nodal values."))
end

function _eval_phase_condition(pc::IntegralPhaseCondition, vals::AbstractMatrix,
                               mesh::CollocationMesh{T}, base_nodes::Symbol) where {T}
    d, nn = size(vals)
    nn == n_base_nodes(mesh) || throw(DimensionMismatch("Wrong number of state nodes."))
    m = mesh.degree
    ops, V = _phase_rule(pc, mesh, base_nodes, d)
    E = promote_type(eltype(vals), eltype(pc.reference), T)
    acc = zero(E)
    for j in 1:n_intervals(mesh)
        h = mesh.nodes[j + 1] - mesh.nodes[j]
        offset = (j - 1) * m
        for k in eachindex(ops.w), r in 1:d
            u = zero(E)
            for l in axes(ops.L, 2)
                u += ops.L[k, l] * vals[r, offset + l]
            end
            ref = dref = zero(promote_type(T, eltype(pc.reference)))
            for l in axes(V, 2)
                ref += V[k, l] * pc.reference[r, offset + l]
                dref += V[k, l] * pc.reference_derivative[r, offset + l]
            end
            acc += (h * ops.w[k] * dref) * (u - ref)
        end
    end
    return acc
end

function _eval_phase_condition(pc::PoincarePhaseCondition, vals::AbstractMatrix,
                               ::CollocationMesh, ::Symbol)
    E = promote_type(eltype(vals), eltype(pc.point), eltype(pc.normal))
    acc = zero(E)
    @inbounds for r in eachindex(pc.point, pc.normal)
        acc += (vals[r, 1] - pc.point[r]) * pc.normal[r]
    end
    return acc
end

function _eval_phase_condition(pc::FixedComponentPhaseCondition, vals::AbstractMatrix,
                               ::CollocationMesh, ::Symbol)
    return vals[pc.component, 1] - pc.value
end

# Exact gradient of phase condition with respect to flat nodal state vector `vec(vals)`.
function _phase_condition_gradient(pc::IntegralPhaseCondition, ::Type{T}, d::Int,
                                   mesh::CollocationMesh{T}, base_nodes::Symbol) where {T<:AbstractFloat}
    ops, V = _phase_rule(pc, mesh, base_nodes, d)
    g = zeros(T, d, n_base_nodes(mesh))
    for j in 1:n_intervals(mesh)
        h = mesh.nodes[j + 1] - mesh.nodes[j]
        offset = (j - 1) * mesh.degree
        for k in eachindex(ops.w), r in 1:d
            dref = zero(T)
            for l in axes(V, 2)
                dref += V[k, l] * T(pc.reference_derivative[r, offset + l])
            end
            coeff = h * ops.w[k] * dref
            for l in axes(ops.L, 2)
                g[r, offset + l] += coeff * ops.L[k, l]
            end
        end
    end
    return vec(g)
end

function _phase_condition_gradient(pc::PoincarePhaseCondition, ::Type{T}, d::Int,
                                   mesh::CollocationMesh{T}, ::Symbol) where {T<:AbstractFloat}
    g = zeros(T, d, n_base_nodes(mesh))
    for r in 1:d
        g[r, 1] = T(pc.normal[r])
    end
    return vec(g)
end

function _phase_condition_gradient(pc::FixedComponentPhaseCondition, ::Type{T}, d::Int,
                                   mesh::CollocationMesh{T}, ::Symbol) where {T<:AbstractFloat}
    g = zeros(T, d, n_base_nodes(mesh))
    g[pc.component, 1] = one(T)
    return vec(g)
end
