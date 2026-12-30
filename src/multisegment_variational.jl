# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# COCO-style multi-segment connecting-orbit collocation (Dankowicz & Schilder 2013,
# Chapter 9) and coupled forward-tangent, adjoint-variational, and boundary-value
# optimal-control collocation (Dankowicz & Schilder 2013, Chapter 10; Doedel et al. 1991b).

export SegmentSpec, MultiSegmentProblem, VariationalCollocationProblem,
       pack_multisegment, unpack_multisegment,
       multisegment_residual, multisegment_jacobian,
       solve_multisegment, continue_multisegment,
       variational_residual, variational_jacobian,
       solve_variational, parameter_sensitivity,
       build_zero_problem

# ---------------------------------------------------------------------------
# Generic-precision finite-difference helpers (ContinuationJet-free paths)
# ---------------------------------------------------------------------------

function _ms_fd_step(::Type{T}, x::T) where {T<:AbstractFloat}
    return cbrt(eps(T)) * max(one(T), abs(x))
end

function _ms_components(v, d, name)
    length(v) == d || throw(DimensionMismatch(lazy"Expected $d entries from $name, got $(length(v))."))
    v isa AbstractArray && Base.require_one_based_indexing(v)
    return v
end

# Immutable tuples of scalar components already hold their own values.
_ms_snapshot(v::Tuple) = v
_ms_snapshot(v) = copy(v)

function _ms_matrix(A, m, n, name)
    size(A) == (m, n) ||
        throw(DimensionMismatch(lazy"Expected a $m × $n matrix from $name, got $(size(A))."))
    return A
end

function _ms_eval_rhs(rhs, u, p, τ, nonautonomous::Bool)
    f = nonautonomous ? rhs(u, p, τ) : rhs(u, p)
    return _ms_components(f, length(u), "rhs")
end

function _ms_fd_matrix(f, u::AbstractVector{T}) where {T<:AbstractFloat}
    J = Matrix{T}(undef, length(u), length(u))
    v = copy(u)
    for j in eachindex(u)
        h = _ms_fd_step(T, u[j])
        v[j] = u[j] + h
        # A callback may return its input, a view, or a shared work array.
        fp = _ms_snapshot(f(v))
        v[j] = u[j] - h
        J[:, j] .= (fp .- f(v)) ./ (T(2) * h)
        v[j] = u[j]
    end
    return J
end

function _ms_jac_u(rhs, jacobian, u::AbstractVector{T}, p::T, τ::T,
                   nonautonomous::Bool) where {T<:AbstractFloat}
    if !isnothing(jacobian)
        A = nonautonomous ? jacobian(u, p, τ) : jacobian(u, p)
        return Matrix{T}(_ms_matrix(A, length(u), length(u), "jacobian"))
    end
    return _ms_fd_matrix(v -> _ms_eval_rhs(rhs, v, p, τ, nonautonomous), u)
end

function _ms_jac_p(rhs, param_jacobian, u::AbstractVector{T}, p::T, τ::T,
                   nonautonomous::Bool) where {T<:AbstractFloat}
    if !isnothing(param_jacobian)
        b = nonautonomous ? param_jacobian(u, p, τ) : param_jacobian(u, p)
        return collect(T, _ms_components(b, length(u), "param_jacobian"))
    end
    h = _ms_fd_step(T, p)
    fp = _ms_snapshot(_ms_eval_rhs(rhs, u, p + h, τ, nonautonomous))
    fm = _ms_eval_rhs(rhs, u, p - h, τ, nonautonomous)
    return collect(T, (fp .- fm) ./ (T(2) * h))
end

function _ms_check_square(res, u)
    length(res) == length(u) ||
        throw(DimensionMismatch(lazy"Expected a square collocation system, got $(length(res)) equations for $(length(u)) unknowns."))
end

_ms_tol(::Type{T}, tol) where {T} = isnothing(tol) ?
    max(T(100) * eps(T), eps(T)^(T(3) / T(4))) : _check_positive_real("tol", T(tol))

# Sparse LU promotes Float32, so convert its solution before Newton updates
# or residual checks. Extended precision uses the native dense factorization.
function _ms_factor(A::Matrix{T}; check = true) where {T}
    return lu(T === Float32 || T === Float64 ? sparse(A) : A; check)
end

# ---------------------------------------------------------------------------
# Multi-segment boundary-value continuation problems (COCO Chapter 9)
# ---------------------------------------------------------------------------

"""
    SegmentSpec(rhs, state_dim, discretization; jacobian = nothing,
                param_jacobian = nothing, free_period = false,
                fixed_period = 1.0, nonautonomous = false)

Describe one trajectory segment `u^{(k)'}(τ) = T_k f^{(k)}(u^{(k)}(τ), p)` in a
[`MultiSegmentProblem`](@ref), following [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Section 9.1, pp. 213–217, Eqs. (9.1)–(9.3).

```jldoctest
julia> using WaveOrbits

julia> seg = SegmentSpec((u, p) -> [u[2], -u[1]], 2, CollocationDiscretization(6, 3); fixed_period = π);

julia> (seg.state_dim, seg.free_period)
(2, false)
```
"""
struct SegmentSpec{F, J, JP, T<:AbstractFloat, P<:Real}
    rhs::F
    state_dim::Int
    discretization::CollocationDiscretization{T}
    jacobian::J
    param_jacobian::JP
    free_period::Bool
    fixed_period::P
    nonautonomous::Bool
    function SegmentSpec(rhs::F, state_dim::Integer,
                         discretization::CollocationDiscretization{T},
                         jacobian::J, param_jacobian::JP,
                         free_period::Bool, fixed_period::P,
                         nonautonomous::Bool) where {F, J, JP, T<:AbstractFloat, P<:Real}
        d = _check_positive_int("state_dim", state_dim)
        _check_positive_real("fixed_period", fixed_period)
        return new{F, J, JP, T, P}(rhs, d, discretization, jacobian, param_jacobian,
                                   free_period, fixed_period, nonautonomous)
    end
end

function SegmentSpec(rhs, state_dim::Integer, discretization::CollocationDiscretization;
                     jacobian = nothing, param_jacobian = nothing,
                     free_period::Bool = false, fixed_period::Real = 1.0,
                     nonautonomous::Bool = false)
    return SegmentSpec(rhs, state_dim, discretization, jacobian, param_jacobian,
                       free_period, fixed_period, nonautonomous)
end

Base.show(io::IO, s::SegmentSpec) =
    print(io, "SegmentSpec(d=", s.state_dim, ", M=", n_intervals(s.discretization.mesh),
          ", m=", s.discretization.mesh.degree, ", free_period=", s.free_period, ")")

"""
    MultiSegmentProblem(segments, coupling; coupling_jacobian = nothing,
                        integral_constraints = nothing, n_aux = 0,
                        parameter_name = :p, monitors = MonitorFunction[])

Assemble a coupled chain of `K ⩾ 1` collocation segments `segments` linked by
algebraic boundary and glue conditions
`coupling(u_starts, u_ends, periods, p, aux) = 0` (or
`coupling(u_starts, u_ends, periods, p) = 0` when `n_aux == 0`), where
`u_starts` and `u_ends` are tuples of segment endpoint vectors
`(u^{(1)}(0), …, u^{(K)}(0))` and `(u^{(1)}(1), …, u^{(K)}(1))`, and `periods`
is the tuple `(T_1, …, T_K)`, following
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 9, pp. 213–244.

Optional `integral_constraints(segments_vals, periods, p, aux)` appends global
integral or phase conditions across segments. The final argument is optional
for both callbacks when `n_aux == 0`.

The optional `coupling_jacobian` takes the same arguments as `coupling`.
Return `(J_starts, J_ends, J_periods, J_p, J_aux)` in argument order.
Each endpoint block is a tuple of matrices, one per segment. The period
matrix has one column per segment or one per free period in segment order.
The parameter column is a vector. The auxiliary matrix may be omitted if
there are no auxiliary variables. Alternatively, return `(J_packed, J_p)`
with state columns in `pack_multisegment` order. Include only coupling rows.

```jldoctest
julia> using WaveOrbits

julia> s1 = SegmentSpec((u, p) -> [u[2], -u[1]], 2, CollocationDiscretization(4, 2); fixed_period = π/2);

julia> s2 = SegmentSpec((u, p) -> [u[2], -u[1]], 2, CollocationDiscretization(4, 2); fixed_period = π/2);

julia> bc = (u0s, u1s, Ts, p) -> [u0s[1][1] - p, u0s[1][2], u0s[2][1] - u1s[1][1], u0s[2][2] - u1s[1][2]];

julia> ms = MultiSegmentProblem([s1, s2], bc);

julia> length(ms.segments)
2
```
"""
struct MultiSegmentProblem{S<:SegmentSpec, C, CJ, IC} <: AbstractOrbitProblem
    segments::Vector{S}
    coupling::C
    coupling_jacobian::CJ
    integral_constraints::IC
    n_aux::Int
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    function MultiSegmentProblem(segments::AbstractVector{<:SegmentSpec},
                                 coupling::C, coupling_jacobian::CJ,
                                 integral_constraints::IC, n_aux::Integer,
                                 parameter_name::Symbol,
                                 monitors::Vector{MonitorFunction}) where {C, CJ, IC}
        isempty(segments) && throw(ArgumentError("MultiSegmentProblem requires at least one SegmentSpec."))
        na = _check_positive_int("n_aux", n_aux; min_val = 0)
        segs = SegmentSpec[s for s in segments]
        return new{SegmentSpec, C, CJ, IC}(segs, coupling, coupling_jacobian,
                                           integral_constraints, na, parameter_name,
                                           copy(monitors))
    end
end

function MultiSegmentProblem(segments::AbstractVector{<:SegmentSpec}, coupling;
                             coupling_jacobian = nothing,
                             integral_constraints = nothing,
                             n_aux::Integer = 0,
                             parameter_name::Symbol = :p,
                             monitors::AbstractVector{<:MonitorFunction} = MonitorFunction[])
    return MultiSegmentProblem(segments, coupling, coupling_jacobian,
                               integral_constraints, n_aux, parameter_name,
                               MonitorFunction[m for m in monitors])
end

Base.show(io::IO, ms::MultiSegmentProblem) =
    print(io, "MultiSegmentProblem(K=", length(ms.segments), ", n_aux=", ms.n_aux,
          ", parameter=", ms.parameter_name, ")")

# Compute contiguous slice ranges for packed multi-segment vector.
function _multisegment_layout(prob::MultiSegmentProblem)
    K = length(prob.segments)
    state_ranges = Vector{UnitRange{Int}}(undef, K)
    period_indices = zeros(Int, K)
    offset = 0
    for k in 1:K
        s = prob.segments[k]
        len = s.state_dim * n_base_nodes(s.discretization.mesh)
        state_ranges[k] = (offset + 1):(offset + len)
        offset += len
        if s.free_period
            offset += 1
            period_indices[k] = offset
        end
    end
    aux_range = (offset + 1):(offset + prob.n_aux)
    total_len = offset + prob.n_aux
    return (; state_ranges, period_indices, aux_range, total_len)
end

"""
    pack_multisegment(prob::MultiSegmentProblem, seg_values, periods, aux = Float64[])
    pack_multisegment(prob::MultiSegmentProblem, segments::AbstractVector{<:OrbitSegment}, aux = Float64[])

Pack segment nodal matrices `seg_values`, free periods `periods`, and auxiliary
scalars `aux` into one flat vector consumed by `WaveContinuation.ZeroProblem`.
Preserves generic scalar types including `ContinuationJet`.

```jldoctest
julia> using WaveOrbits

julia> s = SegmentSpec((u, p) -> [u[1]], 1, CollocationDiscretization(2, 2); free_period = true);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1] - 1.0, T[1] - p]);

julia> length(pack_multisegment(ms, [zeros(1, 5)], [1.0]))
6
```
"""
function pack_multisegment(prob::MultiSegmentProblem, seg_values::AbstractVector{<:AbstractMatrix},
                           periods::AbstractVector, aux::AbstractVector = Float64[])
    K = length(prob.segments)
    length(seg_values) == K && length(periods) == K ||
        throw(DimensionMismatch(lazy"Expected $K segments and periods, got $(length(seg_values)) and $(length(periods))."))
    length(aux) == prob.n_aux ||
        throw(DimensionMismatch(lazy"Expected $(prob.n_aux) auxiliary scalars, got $(length(aux))."))
    layout = _multisegment_layout(prob)
    E = promote_type(map(eltype, seg_values)..., eltype(periods),
                     isempty(aux) ? eltype(first(seg_values)) : eltype(aux))
    out = Vector{E}(undef, layout.total_len)
    for k in 1:K
        s = prob.segments[k]
        vals = seg_values[k]
        size(vals) == (s.state_dim, n_base_nodes(s.discretization.mesh)) ||
            throw(DimensionMismatch(lazy"Segment $k matrix size $(size(vals)) mismatches spec ($(s.state_dim), $(n_base_nodes(s.discretization.mesh)))."))
        out[layout.state_ranges[k]] .= E.(vec(vals))
        if s.free_period
            out[layout.period_indices[k]] = E(periods[k])
        end
    end
    if prob.n_aux > 0
        out[layout.aux_range] .= E.(aux)
    end
    return out
end

function pack_multisegment(prob::MultiSegmentProblem,
                           segments::AbstractVector{<:OrbitSegment},
                           aux::AbstractVector = Float64[])
    return pack_multisegment(prob, [s.values for s in segments],
                             [s.period for s in segments], aux)
end

"""
    unpack_multisegment(prob::MultiSegmentProblem, u_flat)

Unpack a flat multi-segment continuation vector into `(values_list, periods, aux)`,
preserving generic element types including `ContinuationJet`.

```jldoctest
julia> using WaveOrbits

julia> s = SegmentSpec((u, p) -> [u[1]], 1, CollocationDiscretization(2, 2); free_period = true);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1] - 1.0, T[1] - p]);

julia> v = pack_multisegment(ms, [ones(1, 5)], [2.5]);

julia> vals, Ts, aux = unpack_multisegment(ms, v);

julia> (size(vals[1]), Ts[1], isempty(aux))
((1, 5), 2.5, true)
```
"""
function unpack_multisegment(prob::MultiSegmentProblem, u_flat::AbstractVector{E}) where {E<:Number}
    layout = _multisegment_layout(prob)
    length(u_flat) == layout.total_len ||
        throw(DimensionMismatch(lazy"Expected packed length $(layout.total_len), got $(length(u_flat))."))
    K = length(prob.segments)
    vals_list = Vector{Matrix{E}}(undef, K)
    periods = Vector{E}(undef, K)
    for k in 1:K
        s = prob.segments[k]
        nn = n_base_nodes(s.discretization.mesh)
        vals_list[k] = reshape(Vector{E}(@view u_flat[layout.state_ranges[k]]), s.state_dim, nn)
        periods[k] = s.free_period ? u_flat[layout.period_indices[k]] : E(s.fixed_period)
    end
    aux = prob.n_aux > 0 ? Vector{E}(@view u_flat[layout.aux_range]) : E[]
    return vals_list, periods, aux
end

function _ms_with_aux(f, aux, args...)
    return isempty(aux) && !applicable(f, args..., aux) ? f(args...) : f(args..., aux)
end

"""
    multisegment_residual(prob::MultiSegmentProblem, u_flat, p)

Evaluate the full multi-segment collocation, coupling, and integral residual
vector at packed state `u_flat` and parameter `p`. Preserves generic scalar
types including `WaveContinuation.ContinuationJet` for native-jet `ANM`.

```jldoctest
julia> using WaveOrbits

julia> s = SegmentSpec((u, p) -> [p], 1, CollocationDiscretization(2, 2); fixed_period = 1.0);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1]]);

julia> g = mesh_base_grid(s.discretization.mesh);

julia> maximum(abs, multisegment_residual(ms, pack_multisegment(ms, [reshape(2.0 .* g, 1, :)], [1.0]), 2.0)) < 1e-14
true
```
"""
function multisegment_residual(prob::MultiSegmentProblem, u_flat::AbstractVector, p)
    vals_list, periods, aux = unpack_multisegment(prob, u_flat)
    E = promote_type(eltype(u_flat), typeof(p))
    Tflt = _scalar_float_type(E)
    K = length(prob.segments)
    res_parts = Vector{Vector{E}}()
    u_starts = Vector{Vector{E}}(undef, K)
    u_ends = Vector{Vector{E}}(undef, K)
    for k in 1:K
        s = prob.segments[k]
        mesh = s.discretization.mesh
        M = n_intervals(mesh)
        m = mesh.degree
        d = s.state_dim
        ops = collocation_matrices(Tflt, m; base_nodes = s.discretization.base_nodes)
        U = vals_list[k]
        Tk = periods[k]
        u_starts[k] = U[:, 1]
        u_ends[k] = U[:, end]
        r_seg = Vector{E}(undef, d * M * m)
        row = 0
        u_c = Vector{E}(undef, d)
        du_c = Vector{E}(undef, d)
        for j in 1:M
            t0 = Tflt(mesh.nodes[j])
            h = Tflt(mesh.nodes[j + 1] - mesh.nodes[j])
            cols = ((j - 1) * m + 1):(j * m + 1)
            for q in 1:m
                τ = t0 + h * ops.c[q]
                for r in 1:d
                    ur = zero(E)
                    dur = zero(E)
                    @inbounds for l in 1:(m + 1)
                        v_rl = U[r, cols[l]]
                        ur += ops.L[q, l] * v_rl
                        dur += (ops.D[q, l] / h) * v_rl
                    end
                    u_c[r] = ur
                    du_c[r] = dur
                end
                f_val = _ms_eval_rhs(s.rhs, u_c, p, τ, s.nonautonomous)
                @inbounds for r in 1:d
                    row += 1
                    r_seg[row] = du_c[r] - Tk * f_val[r]
                end
            end
        end
        push!(res_parts, r_seg)
    end
    bc_res = _ms_with_aux(prob.coupling, aux, Tuple(u_starts), Tuple(u_ends), Tuple(periods), p)
    push!(res_parts, E[E(x) for x in bc_res])
    if !isnothing(prob.integral_constraints)
        ic_res = _ms_with_aux(prob.integral_constraints, aux, Tuple(vals_list), Tuple(periods), p)
        push!(res_parts, E[E(x) for x in ic_res])
    end
    return reduce(vcat, res_parts)
end

function _ms_coupling_blocks!(Ju, Jp, blocks, layout, prob)
    m, n = size(Ju)
    if length(blocks) == 2
        Ju .= _ms_matrix(blocks[1], m, n, "packed coupling Jacobian")
        Jp .= vec(_ms_components(blocks[2], m, "coupling parameter derivative"))
        return
    end
    length(blocks) == 5 || (length(blocks) == 4 && prob.n_aux == 0) ||
        throw(ArgumentError("Return coupling derivatives in argument order or as (J_packed, J_p)."))
    starts, ends, periods, dp = blocks
    K = length(prob.segments)
    _ms_components(starts, K, "coupling start blocks")
    _ms_components(ends, K, "coupling end blocks")
    free = findall(>(0), layout.period_indices)
    all_periods = size(periods, 2) == K
    _ms_matrix(periods, m, all_periods ? K : length(free), "coupling period derivative")
    for k in 1:K
        d = prob.segments[k].state_dim
        cols = layout.state_ranges[k]
        Ju[:, cols[1:d]] .= _ms_matrix(starts[k], m, d, "coupling start block")
        Ju[:, cols[end-d+1:end]] .= _ms_matrix(ends[k], m, d, "coupling end block")
    end
    for (j, k) in enumerate(free)
        Ju[:, layout.period_indices[k]] .= periods[:, all_periods ? k : j]
    end
    Jp .= vec(_ms_components(dp, m, "coupling parameter derivative"))
    if length(blocks) == 5
        Ju[:, layout.aux_range] .= _ms_matrix(blocks[5], m, prob.n_aux, "coupling auxiliary derivative")
    end
    return nothing
end

function _ms_fd_rows!(Ju, Jp, f, u::Vector{T}, p::T, cols) where {T}
    v = copy(u)
    for j in cols
        h = _ms_fd_step(T, u[j])
        v[j] = u[j] + h
        fp = _ms_snapshot(f(v, p))
        v[j] = u[j] - h
        Ju[:, j] .= (fp .- f(v, p)) ./ (2h)
        v[j] = u[j]
    end
    h = _ms_fd_step(T, p)
    Jp .= (_ms_snapshot(f(u, p+h)) .- f(u, p-h)) ./ (2h)
    return nothing
end

"""
    multisegment_jacobian(prob::MultiSegmentProblem, u_flat, p)

Assemble the dense Jacobian pair `(J_u, J_p)` of
[`multisegment_residual`](@ref) at `(u_flat, p)`, exploiting exact per-segment
block structure for all collocation equations. Supply `coupling_jacobian` for
analytical coupling derivatives. Otherwise the endpoint rows use central
differences. Integral constraints are differentiated separately.

```jldoctest
julia> using WaveOrbits

julia> s = SegmentSpec((u, p) -> [p], 1, CollocationDiscretization(2, 2); fixed_period = 1.0);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1]]);

julia> g = mesh_base_grid(s.discretization.mesh);

julia> Ju, Jp = multisegment_jacobian(ms, pack_multisegment(ms, [reshape(g, 1, :)], [1.0]), 1.0);

julia> size(Ju) == (5, 5) && length(Jp) == 5
true
```
"""
function multisegment_jacobian(prob::MultiSegmentProblem, u_flat::AbstractVector{<:Real}, p::Real)
    T = float(promote_type(eltype(u_flat), typeof(p)))
    uT = Vector{T}(u_flat)
    pT = T(p)
    layout = _multisegment_layout(prob)
    vals_list, periods, aux = unpack_multisegment(prob, uT)
    K = length(prob.segments)
    n_coll_total = sum(s.state_dim * n_intervals(s.discretization.mesh) * s.discretization.mesh.degree for s in prob.segments)
    starts = Tuple(v[:, 1] for v in vals_list)
    ends = Tuple(v[:, end] for v in vals_list)
    n_bc = length(_ms_with_aux(prob.coupling, aux, starts, ends, Tuple(periods), pT))
    n_ic = isnothing(prob.integral_constraints) ? 0 :
        length(_ms_with_aux(prob.integral_constraints, aux, Tuple(vals_list), Tuple(periods), pT))
    n_eq = n_coll_total + n_bc + n_ic
    n_var = layout.total_len
    J_u = zeros(T, n_eq, n_var)
    J_p = zeros(T, n_eq)

    # Exact block-structured collocation rows for each segment.
    row_offset = 0
    for k in 1:K
        s = prob.segments[k]
        mesh = s.discretization.mesh
        M = n_intervals(mesh)
        m = mesh.degree
        d = s.state_dim
        ops = collocation_matrices(T, m; base_nodes = s.discretization.base_nodes)
        U = vals_list[k]
        Tk = periods[k]
        seg_col_start = first(layout.state_ranges[k]) - 1
        u_c = Vector{T}(undef, d)
        for j in 1:M
            t0 = T(mesh.nodes[j])
            h = T(mesh.nodes[j + 1] - mesh.nodes[j])
            cols = ((j - 1) * m + 1):(j * m + 1)
            for q in 1:m
                τ = t0 + h * ops.c[q]
                for r in 1:d
                    ur = zero(T)
                    @inbounds for l in 1:(m + 1)
                        ur += ops.L[q, l] * U[r, cols[l]]
                    end
                    u_c[r] = ur
                end
                df_du = _ms_jac_u(s.rhs, s.jacobian, u_c, pT, τ, s.nonautonomous)
                df_dp = _ms_jac_p(s.rhs, s.param_jacobian, u_c, pT, τ, s.nonautonomous)
                for l in 1:(m + 1)
                    col_node = cols[l]
                    D_h = ops.D[q, l] / h
                    L_ql = ops.L[q, l]
                    for c_comp in 1:d
                        col_idx = seg_col_start + (col_node - 1) * d + c_comp
                        for r_comp in 1:d
                            val = -Tk * L_ql * df_du[r_comp, c_comp]
                            if r_comp == c_comp
                                val += D_h
                            end
                            J_u[row_offset + r_comp, col_idx] += val
                        end
                    end
                end
                if s.free_period
                    f_val = _ms_eval_rhs(s.rhs, u_c, pT, τ, s.nonautonomous)
                    pidx = layout.period_indices[k]
                    for r_comp in 1:d
                        J_u[row_offset + r_comp, pidx] = -f_val[r_comp]
                    end
                end
                for r_comp in 1:d
                    J_p[row_offset + r_comp] = -Tk * df_dp[r_comp]
                end
                row_offset += d
            end
        end
    end

    bc_rows = n_coll_total+1:n_coll_total+n_bc
    if !isnothing(prob.coupling_jacobian)
        blocks = _ms_with_aux(prob.coupling_jacobian, aux, starts, ends, Tuple(periods), pT)
        _ms_coupling_blocks!(view(J_u, bc_rows, :), view(J_p, bc_rows), blocks, layout, prob)
    elseif n_bc > 0
        # Coupling depends only on endpoints, free times and auxiliary scalars.
        active = Int[]
        for k in 1:K
            d = prob.segments[k].state_dim
            cols = layout.state_ranges[k]
            append!(active, cols[1:d])
            append!(active, cols[end-d+1:end])
            prob.segments[k].free_period && push!(active, layout.period_indices[k])
        end
        append!(active, layout.aux_range)
        function coupling(u, p)
            vl, ts, ax = unpack_multisegment(prob, u)
            us = Tuple(v[:, 1] for v in vl)
            ue = Tuple(v[:, end] for v in vl)
            return _ms_components(_ms_with_aux(prob.coupling, ax, us, ue, Tuple(ts), p), n_bc, "coupling")
        end
        _ms_fd_rows!(view(J_u, bc_rows, :), view(J_p, bc_rows), coupling, uT, pT, active)
    end
    if n_ic > 0
        rows = n_eq-n_ic+1:n_eq
        function integrals(u, p)
            vl, ts, ax = unpack_multisegment(prob, u)
            ic = _ms_with_aux(prob.integral_constraints, ax, Tuple(vl), Tuple(ts), p)
            return _ms_components(ic, n_ic, "integral_constraints")
        end
        _ms_fd_rows!(view(J_u, rows, :), view(J_p, rows), integrals, uT, pT, eachindex(uT))
    end
    return J_u, J_p
end

function _multisegment_metric(prob::MultiSegmentProblem)
    layout = _multisegment_layout(prob)
    T = promote_type((eltype(s.discretization.mesh.nodes) for s in prob.segments)...)
    weights = ones(T, layout.total_len)
    for k in 1:length(prob.segments)
        s = prob.segments[k]
        w_nodes = segment_l2_weights(s.discretization.mesh; base_nodes = s.discretization.base_nodes)
        c0 = first(layout.state_ranges[k]) - 1
        d = s.state_dim
        for (j, wj) in enumerate(w_nodes)
            for r in 1:d
                weights[c0 + (j - 1) * d + r] = wj
            end
        end
    end
    return WeightedMetric(weights; param_weight = one(T))
end

"""
    build_zero_problem(prob::MultiSegmentProblem; metric = nothing)

Wrap a [`MultiSegmentProblem`](@ref) as a `WaveContinuation.ZeroProblem`
supporting both `PALC` and native-jet `ANM` continuation
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 9).

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> s = SegmentSpec((u, p) -> [p], 1, CollocationDiscretization(2, 2); fixed_period = 1.0);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1]]);

julia> zp = build_zero_problem(ms);

julia> zp isa ZeroProblem
true
```
"""
function build_zero_problem(prob::MultiSegmentProblem; metric = nothing)
    m = isnothing(metric) ? _multisegment_metric(prob) : metric
    return ZeroProblem(
        (u, p) -> multisegment_residual(prob, u, p);
        jacobian = (u, p) -> multisegment_jacobian(prob, u, p),
        parameter_name = prob.parameter_name,
        monitors = prob.monitors,
        metric = m,
    )
end

function _build_multisegment_orbit(prob::MultiSegmentProblem, u_flat::AbstractVector{T},
                                   p::T, res_norm::T, converged::Bool) where {T<:AbstractFloat}
    vals_list, periods, aux = unpack_multisegment(prob, u_flat)
    K = length(prob.segments)
    segs = Vector{OrbitSegment{T}}(undef, K)
    for k in 1:K
        s = prob.segments[k]
        meshT = CollocationMesh(Vector{T}(s.discretization.mesh.nodes), s.discretization.mesh.degree)
        segs[k] = OrbitSegment(meshT, vals_list[k], periods[k], p;
                               base_nodes = s.discretization.base_nodes,
                               residual_norm = res_norm, converged = converged)
    end
    return MultiSegmentOrbit(segs, p; aux_params = aux, residual_norm = res_norm,
                             converged = converged)
end

"""
    solve_multisegment(prob::MultiSegmentProblem, guesses, p;
                       aux0 = nothing, maxiter = 25, tol = nothing)

Solve a [`MultiSegmentProblem`](@ref) at fixed parameter `p` using damped
Newton iteration on the sparse collocation-and-coupling Jacobian, returning a
[`MultiSegmentOrbit`](@ref).

```jldoctest
julia> using WaveOrbits

julia> s1 = SegmentSpec((u, p) -> [u[2], -u[1]], 2, CollocationDiscretization(6, 3); fixed_period = π/2);

julia> s2 = SegmentSpec((u, p) -> [u[2], -u[1]], 2, CollocationDiscretization(6, 3); fixed_period = π/2);

julia> bc = (u0, u1, Ts, p) -> [u0[1][1] - p, u0[1][2], u0[2][1] - u1[1][1], u0[2][2] - u1[1][2]];

julia> ms = MultiSegmentProblem([s1, s2], bc);

julia> g1 = OrbitSegment(s1.discretization.mesh, zeros(2, n_base_nodes(s1.discretization.mesh)), π/2, 1.0);

julia> g2 = OrbitSegment(s2.discretization.mesh, zeros(2, n_base_nodes(s2.discretization.mesh)), π/2, 1.0);

julia> sol = solve_multisegment(ms, [g1, g2], 1.0);

julia> sol.converged && isapprox(sol.segments[2].values[1, end], -1.0; atol = 1e-8)
true
```
"""
function solve_multisegment(prob::MultiSegmentProblem,
                            guesses::AbstractVector{<:OrbitSegment}, p::Real;
                            aux0 = nothing, maxiter::Integer = 25, tol = nothing)
    _check_positive_int("maxiter", maxiter)
    T = float(promote_type(typeof(p), map(s -> eltype(s.values), guesses)...))
    ax0 = isnothing(aux0) ? zeros(T, prob.n_aux) : Vector{T}(aux0)
    u = Vector{T}(pack_multisegment(prob, guesses, ax0))
    pT = T(p)
    rtol = _ms_tol(T, tol)
    res = multisegment_residual(prob, u, pT)
    _ms_check_square(res, u)
    rnorm = norm(res, Inf)
    converged = rnorm <= rtol
    for _ in 1:maxiter
        converged && break
        Ju, _ = multisegment_jacobian(prob, u, pT)
        δ = Vector{T}(_ms_factor(Ju) \ (-res))
        # Backtracking line search for robust convergence from coarse initial guesses.
        α = one(T)
        accepted = false
        for _ in 1:8
            u_try = u .+ α .* δ
            r_try = multisegment_residual(prob, u_try, pT)
            rn_try = norm(r_try, Inf)
            if isfinite(rn_try) && (rn_try < rnorm || rn_try <= rtol)
                u = u_try
                res = r_try
                rnorm = rn_try
                accepted = true
                break
            end
            α /= T(2)
        end
        if !accepted
            u = u .+ δ
            res = multisegment_residual(prob, u, pT)
            rnorm = norm(res, Inf)
        end
        if rnorm <= rtol && norm(δ, Inf) <= sqrt(rtol)
            converged = true
            break
        end
    end
    converged = converged || (rnorm <= rtol)
    return _build_multisegment_orbit(prob, u, pT, rnorm, converged)
end

"""
    continue_multisegment(prob::MultiSegmentProblem, guesses, p0, method;
                          aux0 = nothing, metric = nothing)

Trace a one-parameter branch of [`MultiSegmentOrbit`](@ref) solutions using any
`WaveContinuation` method (`PALC` or `ANM`), returning an [`OrbitBranch`](@ref).

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> s = SegmentSpec((u, p) -> [p], 1, CollocationDiscretization(2, 2); fixed_period = 1.0);

julia> ms = MultiSegmentProblem([s], (u0, u1, T, p) -> [u0[1][1]]);

julia> g = OrbitSegment(s.discretization.mesh, zeros(1, 5), 1.0, 0.0);

julia> obr = continue_multisegment(ms, [g], 0.0, PALC(; step = 0.5, max_steps = 3));

julia> length(obr) >= 2
true
```
"""
function continue_multisegment(prob::MultiSegmentProblem,
                               guesses::AbstractVector{<:OrbitSegment}, p0::Real,
                               method; aux0 = nothing, metric = nothing)
    sol0 = solve_multisegment(prob, guesses, p0; aux0 = aux0)
    T = eltype(sol0.segments[1].values)
    u0 = pack_multisegment(prob, sol0.segments, sol0.aux_params)
    zp = build_zero_problem(prob; metric = metric)
    wbr = continue_branch(zp, u0, T(p0), method)
    orbits = MultiSegmentOrbit{T}[
        _build_multisegment_orbit(prob, pt.state, pt.parameter, pt.residual_norm, true)
        for pt in wbr.points
    ]
    return OrbitBranch{T, MultiSegmentOrbit{T}}(wbr, orbits, 0)
end

# ---------------------------------------------------------------------------
# Coupled variational, adjoint, and optimal-control collocation (COCO Ch. 10)
# ---------------------------------------------------------------------------

"""
    VariationalCollocationProblem(rhs, state_dim; kind = :tangent,
                                  jacobian = nothing, param_jacobian = nothing,
                                  state_bc = nothing, var_bc = nothing,
                                  var_forcing = nothing, norm_constraint = nothing,
                                  free_period = false, fixed_period = 1.0,
                                  free_multiplier = true, fixed_multiplier = 1.0,
                                  nonautonomous = false, parameter_name = :p,
                                  monitors = MonitorFunction[])

Couple a state orbit `u'(τ) = T f(u(τ), p)` with its linear variational or
adjoint trajectory `w(τ)` on the same collocation mesh, following
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 10, pp. 251–287,
and [Doedel, Keller and Kernévez (1991)](@cite:Doedel1991a).

Supported variational modes:

- `kind = :tangent`: `w'(τ) = T f_u(u(τ), p) w(τ) + T var_forcing(u, w, μ, p, τ)`
  (Floquet eigenbundles `w(1) = μ w(0)` or sensitivity equations).
- `kind = :adjoint`: `w'(τ) = −T f_u(u(τ), p)ᵀ w(τ) + T var_forcing(u, w, μ, p, τ)`
  (bounded homoclinic adjoints, periodic phase-response curves, adjoint bundles).
- `kind = :optimal_control`: `w'(τ) = −T f_u(u(τ), p)ᵀ w(τ) + T var_forcing(u, w, μ, p, τ)`
  where `var_forcing` supplies the running-cost gradient `−∇_u L(u, p)` and
  `norm_constraint` enforces parameter optimality or boundary transversality
  ([Doedel and Oldeman (2012)](@cite:Doedel2012), Section 17.3).

For optimal control the state equation also accepts `rhs(u, w, p)` or
`rhs(u, w, p, τ)` with costate feedback. Use `nonautonomous = true` for
time-dependent fields. This flag distinguishes `rhs(u, p, τ)` from
`rhs(u, w, p)`. Analytical `jacobian` and `param_jacobian` may take the
same arguments and differentiate with the costate held fixed. The Newton
matrix includes the dependence of both equations on the costate.

```jldoctest
julia> using WaveOrbits

julia> vp = VariationalCollocationProblem((u, p) -> [-p * u[1]], 1;
                                          kind = :tangent,
                                          state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
                                          var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1]],
                                          fixed_period = 1.0);

julia> vp.kind
:tangent
```
"""
struct VariationalCollocationProblem{F, J, JP, SBC, VBC, VF, NC, P1<:Real, P2<:Real} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    kind::Symbol
    jacobian::J
    param_jacobian::JP
    state_bc::SBC
    var_bc::VBC
    var_forcing::VF
    norm_constraint::NC
    free_period::Bool
    fixed_period::P1
    free_multiplier::Bool
    fixed_multiplier::P2
    nonautonomous::Bool
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    function VariationalCollocationProblem(rhs::F, state_dim::Integer, kind::Symbol,
                                           jacobian::J, param_jacobian::JP,
                                           state_bc::SBC, var_bc::VBC, var_forcing::VF,
                                           norm_constraint::NC, free_period::Bool,
                                           fixed_period::P1, free_multiplier::Bool,
                                           fixed_multiplier::P2, nonautonomous::Bool,
                                           parameter_name::Symbol,
                                           monitors::Vector{MonitorFunction}) where {F, J, JP, SBC, VBC, VF, NC, P1<:Real, P2<:Real}
        d = _check_positive_int("state_dim", state_dim)
        kind in (:tangent, :adjoint, :optimal_control) ||
            throw(ArgumentError(lazy"Got kind = :$kind. Choose :tangent, :adjoint, or :optimal_control."))
        _check_positive_real("fixed_period", fixed_period)
        _check_finite_real("fixed_multiplier", fixed_multiplier)
        isnothing(state_bc) && throw(ArgumentError("VariationalCollocationProblem requires state_bc."))
        isnothing(var_bc) && throw(ArgumentError("VariationalCollocationProblem requires var_bc."))
        return new{F, J, JP, SBC, VBC, VF, NC, P1, P2}(
            rhs, d, kind, jacobian, param_jacobian, state_bc, var_bc, var_forcing,
            norm_constraint, free_period, fixed_period, free_multiplier,
            fixed_multiplier, nonautonomous, parameter_name, copy(monitors))
    end
end

function VariationalCollocationProblem(rhs, state_dim::Integer; kind::Symbol = :tangent,
                                       jacobian = nothing, param_jacobian = nothing,
                                       state_bc = nothing, var_bc = nothing,
                                       var_forcing = nothing, norm_constraint = nothing,
                                       free_period::Bool = false, fixed_period::Real = 1.0,
                                       free_multiplier::Bool = true, fixed_multiplier::Real = 1.0,
                                       nonautonomous::Bool = false,
                                       parameter_name::Symbol = :p,
                                       monitors::AbstractVector{<:MonitorFunction} = MonitorFunction[])
    return VariationalCollocationProblem(rhs, state_dim, kind, jacobian, param_jacobian,
                                         state_bc, var_bc, var_forcing, norm_constraint,
                                         free_period, fixed_period, free_multiplier,
                                         fixed_multiplier, nonautonomous, parameter_name,
                                         MonitorFunction[m for m in monitors])
end

Base.show(io::IO, vp::VariationalCollocationProblem) =
    print(io, "VariationalCollocationProblem(:", vp.kind, ", d=", vp.state_dim,
          ", free_period=", vp.free_period, ", free_multiplier=", vp.free_multiplier, ")")

function _pack_variational(prob::VariationalCollocationProblem, U::AbstractMatrix,
                           W::AbstractMatrix, period, multiplier)
    E = promote_type(eltype(U), eltype(W), typeof(period), typeof(multiplier))
    n = length(U)
    out = Vector{E}(undef, 2n + (prob.free_period ? 1 : 0) + (prob.free_multiplier ? 1 : 0))
    out[1:n] .= E.(vec(U))
    out[(n + 1):(2n)] .= E.(vec(W))
    idx = 2n
    if prob.free_period
        idx += 1
        out[idx] = E(period)
    end
    if prob.free_multiplier
        idx += 1
        out[idx] = E(multiplier)
    end
    return out
end

function _unpack_variational(prob::VariationalCollocationProblem, u_flat::AbstractVector{E},
                             nn::Int) where {E<:Number}
    d = prob.state_dim
    n = d * nn
    expected = 2n + (prob.free_period ? 1 : 0) + (prob.free_multiplier ? 1 : 0)
    length(u_flat) == expected ||
        throw(DimensionMismatch(lazy"Expected variational vector length $expected, got $(length(u_flat))."))
    U = reshape(Vector{E}(@view u_flat[1:n]), d, nn)
    W = reshape(Vector{E}(@view u_flat[(n + 1):(2n)]), d, nn)
    idx = 2n
    period = prob.free_period ? (idx += 1; u_flat[idx]) : E(prob.fixed_period)
    mult = prob.free_multiplier ? (idx += 1; u_flat[idx]) : E(prob.fixed_multiplier)
    return U, W, period, mult
end

function _var_feedback(prob, f, u, w, p, τ)
    prob.kind === :optimal_control || return false
    return prob.nonautonomous ? applicable(f, u, w, p, τ) : applicable(f, u, w, p)
end

function _var_call(prob, f, u, w, p, τ)
    if _var_feedback(prob, f, u, w, p, τ)
        return prob.nonautonomous ? f(u, w, p, τ) : f(u, w, p)
    end
    return prob.nonautonomous ? f(u, p, τ) : f(u, p)
end

function _var_state(prob, u, w, p, τ)
    return _ms_components(_var_call(prob, prob.rhs, u, w, p, τ), prob.state_dim, "rhs")
end

function _var_state_jac(prob, u, w, p, τ)
    if !isnothing(prob.jacobian)
        A = _var_call(prob, prob.jacobian, u, w, p, τ)
        return _ms_matrix(A, prob.state_dim, prob.state_dim, "jacobian")
    end
    eltype(u) <: AbstractFloat ||
        throw(ArgumentError("Supply an analytical state Jacobian for Taylor-jet (ANM) evaluation."))
    return _ms_fd_matrix(v -> _var_state(prob, v, w, p, τ), u)
end

function _var_state_dp(prob, u, w, p::T, τ) where {T}
    if !isnothing(prob.param_jacobian)
        b = _var_call(prob, prob.param_jacobian, u, w, p, τ)
        return _ms_components(b, prob.state_dim, "param_jacobian")
    end
    h = _ms_fd_step(T, p)
    fp = _ms_snapshot(_var_state(prob, u, w, p+h, τ))
    return (fp .- _var_state(prob, u, w, p-h, τ)) ./ (2h)
end

function _var_rhs(prob, A, u, w, μ, p, τ)
    v = prob.kind === :tangent ? A * w : -(transpose(A) * w)
    isnothing(prob.var_forcing) && return v
    vf = _ms_components(prob.var_forcing(u, w, μ, p, τ), prob.state_dim, "var_forcing")
    return v .+ vf
end

"""
    variational_residual(prob::VariationalCollocationProblem, disc::CollocationDiscretization, u_flat, p)

Evaluate the coupled state-and-variational collocation residual vector at
packed state `u_flat` and parameter `p`
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Section 10.2, pp. 264–275).

```jldoctest
julia> using WaveOrbits

julia> disc = CollocationDiscretization(8, 3);

julia> vp = VariationalCollocationProblem((u, p) -> [-p * u[1]], 1;
                                          kind = :tangent,
                                          jacobian = (u, p) -> reshape([-p], 1, 1),
                                          state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
                                          var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1]],
                                          fixed_period = 1.0);

julia> g = mesh_base_grid(disc.mesh);

julia> U = reshape(exp.(-g), 1, :);

julia> r = variational_residual(vp, disc, vcat(vec(U), vec(U), [exp(-1.0)]), 1.0);

julia> maximum(abs, r[1:(end - 1)]) < 1e-6
true
```
"""
function variational_residual(prob::VariationalCollocationProblem,
                              disc::CollocationDiscretization,
                              u_flat::AbstractVector, p)
    mesh = disc.mesh
    M = n_intervals(mesh)
    m = mesh.degree
    nn = n_base_nodes(mesh)
    d = prob.state_dim
    U, W, T_per, μ = _unpack_variational(prob, u_flat, nn)
    E = promote_type(eltype(u_flat), typeof(p))
    Tflt = _scalar_float_type(E)
    ops = collocation_matrices(Tflt, m; base_nodes = disc.base_nodes)
    r_state = Vector{E}(undef, d * M * m)
    r_var = Vector{E}(undef, d * M * m)
    u_c = Vector{E}(undef, d)
    du_c = Vector{E}(undef, d)
    w_c = Vector{E}(undef, d)
    dw_c = Vector{E}(undef, d)
    row = 0
    for j in 1:M
        t0 = Tflt(mesh.nodes[j])
        h = Tflt(mesh.nodes[j + 1] - mesh.nodes[j])
        cols = ((j - 1) * m + 1):(j * m + 1)
        for q in 1:m
            τ = t0 + h * ops.c[q]
            for r in 1:d
                ur = zero(E); dur = zero(E)
                wr = zero(E); dwr = zero(E)
                @inbounds for l in 1:(m + 1)
                    Lql = ops.L[q, l]
                    Dh = ops.D[q, l] / h
                    col = cols[l]
                    ur += Lql * U[r, col]
                    dur += Dh * U[r, col]
                    wr += Lql * W[r, col]
                    dwr += Dh * W[r, col]
                end
                u_c[r] = ur; du_c[r] = dur
                w_c[r] = wr; dw_c[r] = dwr
            end
            A_mat = _var_state_jac(prob, u_c, w_c, p, τ)
            v_rhs = _var_rhs(prob, A_mat, u_c, w_c, μ, p, τ)
            f_val = _var_state(prob, u_c, w_c, p, τ)
            @inbounds for r in 1:d
                row += 1
                r_state[row] = du_c[r] - T_per * f_val[r]
                r_var[row] = dw_c[r] - T_per * v_rhs[r]
            end
        end
    end
    sbc = E[E(x) for x in prob.state_bc(U[:, 1], U[:, end], T_per, p)]
    vbc = E[E(x) for x in prob.var_bc(U[:, 1], U[:, end], W[:, 1], W[:, end], μ, T_per, p)]
    extra = if !isnothing(prob.norm_constraint)
        nc = prob.norm_constraint(U, W, μ, T_per, p, mesh, disc.base_nodes)
        nc isa AbstractVector ? E[E(x) for x in nc] : E[E(nc)]
    elseif prob.free_multiplier
        # Default L² unit normalization ∫₀¹ ‖w(τ)‖² dτ - 1 = 0 for homogeneous eigenbundle / adjoint modes.
        E[orbit_l2_dot(W, W, mesh; base_nodes = disc.base_nodes) - one(E)]
    else
        E[]
    end
    return vcat(r_state, r_var, sbc, vbc, extra)
end

"""
    variational_jacobian(prob::VariationalCollocationProblem, disc::CollocationDiscretization, u_flat, p)

Compute the Jacobian `(J_u, J_p)` of [`variational_residual`](@ref) at
`(u_flat, p)` using direction-normalized central finite differences in precision `T`.

```jldoctest
julia> using WaveOrbits

julia> disc = CollocationDiscretization(3, 2);

julia> vp = VariationalCollocationProblem((u, p) -> [-p * u[1]], 1;
                                          kind = :tangent,
                                          jacobian = (u, p) -> reshape([-p], 1, 1),
                                          state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
                                          var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1]],
                                          fixed_period = 1.0);

julia> nn = n_base_nodes(disc.mesh);

julia> Ju, Jp = variational_jacobian(vp, disc, ones(2 * nn + 1), 1.0);

julia> size(Ju) == (2 * nn + 1, 2 * nn + 1)
true
```
"""
function variational_jacobian(prob::VariationalCollocationProblem,
                              disc::CollocationDiscretization,
                              u_flat::AbstractVector{<:Real}, p::Real)
    T = float(promote_type(eltype(u_flat), typeof(p)))
    uT = Vector{T}(u_flat)
    pT = T(p)
    mesh = disc.mesh
    M = n_intervals(mesh)
    m = mesh.degree
    nn = n_base_nodes(mesh)
    d = prob.state_dim
    n = d * nn
    n_coll = d * M * m
    U, W, T_per, μ = _unpack_variational(prob, uT, nn)
    ops = collocation_matrices(T, m; base_nodes = disc.base_nodes)
    r0 = variational_residual(prob, disc, uT, pT)
    m_eq = length(r0)
    n_var = length(uT)
    J_u = zeros(T, m_eq, n_var)
    J_p = zeros(T, m_eq)
    per_idx = prob.free_period ? 2n + 1 : 0
    mul_idx = prob.free_multiplier ? (2n + (prob.free_period ? 1 : 0) + 1) : 0

    # Local block assembly for state and variational collocation rows: O(M m d^3).
    u_c = Vector{T}(undef, d)
    w_c = Vector{T}(undef, d)
    row = 0
    for j in 1:M
        t0 = T(mesh.nodes[j])
        h = T(mesh.nodes[j + 1] - mesh.nodes[j])
        cols = ((j - 1) * m + 1):(j * m + 1)
        for q in 1:m
            τ = t0 + h * ops.c[q]
            for r in 1:d
                ur = zero(T); wr = zero(T)
                @inbounds for l in 1:(m + 1)
                    Lql = ops.L[q, l]
                    col = cols[l]
                    ur += Lql * U[r, col]
                    wr += Lql * W[r, col]
                end
                u_c[r] = ur; w_c[r] = wr
            end
            feedback = _var_feedback(prob, prob.rhs, u_c, w_c, pT, τ)
            f_val = prob.free_period ? _ms_snapshot(_var_state(prob, u_c, w_c, pT, τ)) : nothing
            A_mat = Matrix{T}(_var_state_jac(prob, u_c, w_c, pT, τ))
            df_dp = _var_state_dp(prob, u_c, w_c, pT, τ)
            df_dw = feedback ? _ms_fd_matrix(w -> _var_state(prob, u_c, w, pT, τ), w_c) : nothing
            eval_vrhs = (uu, ww, mm, pp) -> begin
                Am = _var_state_jac(prob, uu, ww, pp, τ)
                return _var_rhs(prob, Am, uu, ww, mm, pp, τ)
            end
            v0 = prob.free_period ? _var_rhs(prob, A_mat, u_c, w_c, μ, pT, τ) : nothing
            dv_du = _ms_fd_matrix(u -> eval_vrhs(u, w_c, μ, pT), u_c)
            dv_dw = if feedback
                # Both f_u and the cost term may depend on the costate.
                _ms_fd_matrix(w -> eval_vrhs(u_c, w, μ, pT), w_c)
            else
                B = prob.kind === :tangent ? copy(A_mat) : Matrix{T}(-transpose(A_mat))
                if !isnothing(prob.var_forcing)
                    B .+= _ms_fd_matrix(w_c) do w
                        _ms_components(prob.var_forcing(u_c, w, μ, pT, τ), d, "var_forcing")
                    end
                end
                B
            end
            hp = _ms_fd_step(T, pT)
            dv_dp = (eval_vrhs(u_c, w_c, μ, pT + hp) .- eval_vrhs(u_c, w_c, μ, pT - hp)) ./ (T(2) * hp)
            dv_dμ = if prob.free_multiplier && !isnothing(prob.var_forcing)
                hm = _ms_fd_step(T, μ)
                (eval_vrhs(u_c, w_c, μ + hm, pT) .- eval_vrhs(u_c, w_c, μ - hm, pT)) ./ (T(2) * hm)
            else
                zeros(T, d)
            end

            for l in 1:(m + 1)
                col_node = cols[l]
                Dh = ops.D[q, l] / h
                Lql = ops.L[q, l]
                for c in 1:d
                    u_col = (col_node - 1) * d + c
                    w_col = n + u_col
                    for r in 1:d
                        val_uu = -T_per * Lql * A_mat[r, c] + (r == c ? Dh : zero(T))
                        J_u[row + r, u_col] += val_uu
                        if feedback
                            J_u[row + r, w_col] += -T_per * Lql * df_dw[r, c]
                        end
                        J_u[n_coll + row + r, u_col] += -T_per * Lql * dv_du[r, c]
                        val_ww = -T_per * Lql * dv_dw[r, c] + (r == c ? Dh : zero(T))
                        J_u[n_coll + row + r, w_col] += val_ww
                    end
                end
            end
            if prob.free_period
                for r in 1:d
                    J_u[row + r, per_idx] = -f_val[r]
                    J_u[n_coll + row + r, per_idx] = -v0[r]
                end
            end
            if prob.free_multiplier && !isnothing(prob.var_forcing)
                for r in 1:d
                    J_u[n_coll + row + r, mul_idx] = -T_per * dv_dμ[r]
                end
            end
            for r in 1:d
                J_p[row + r] = -T_per * df_dp[r]
                J_p[n_coll + row + r] = -T_per * dv_dp[r]
            end
            row += d
        end
    end

    # Boundary conditions and normalization may depend on every state column.
    n_bc_start = 2 * n_coll
    n_extra = m_eq - n_bc_start
    if n_extra > 0
        eval_extra = (u_vec, p_val) -> begin
            Uu, Ww, Tp, mm = _unpack_variational(prob, u_vec, nn)
            sbc = T[T(x) for x in prob.state_bc(Uu[:, 1], Uu[:, end], Tp, p_val)]
            vbc = T[T(x) for x in prob.var_bc(Uu[:, 1], Uu[:, end], Ww[:, 1], Ww[:, end], mm, Tp, p_val)]
            ex = if !isnothing(prob.norm_constraint)
                nc = prob.norm_constraint(Uu, Ww, mm, Tp, p_val, mesh, disc.base_nodes)
                nc isa AbstractVector ? T[T(x) for x in nc] : T[T(nc)]
            elseif prob.free_multiplier
                T[orbit_l2_dot(Ww, Ww, mesh; base_nodes = disc.base_nodes) - one(T)]
            else
                T[]
            end
            return _ms_components(vcat(sbc, vbc, ex), n_extra, "variational boundary conditions")
        end
        rows = n_bc_start+1:m_eq
        _ms_fd_rows!(view(J_u, rows, :), view(J_p, rows), eval_extra, uT, pT, eachindex(uT))
    end
    return J_u, J_p
end

"""
    build_zero_problem(prob::VariationalCollocationProblem, disc::CollocationDiscretization; metric = nothing)

Wrap a [`VariationalCollocationProblem`](@ref) as a `WaveContinuation.ZeroProblem`
for continuing Floquet eigenbundles, bounded adjoints, or optimal-control orbits.

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> disc = CollocationDiscretization(3, 2);

julia> vp = VariationalCollocationProblem((u, p) -> [-p * u[1]], 1;
                                          kind = :tangent,
                                          jacobian = (u, p) -> reshape([-p], 1, 1),
                                          state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
                                          var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1]],
                                          fixed_period = 1.0);

julia> build_zero_problem(vp, disc) isa ZeroProblem
true
```
"""
function build_zero_problem(prob::VariationalCollocationProblem,
                            disc::CollocationDiscretization; metric = nothing)
    T = eltype(disc.mesh.nodes)
    w_nodes = segment_l2_weights(disc.mesh; base_nodes = disc.base_nodes)
    d = prob.state_dim
    n = d * length(w_nodes)
    extra = (prob.free_period ? 1 : 0) + (prob.free_multiplier ? 1 : 0)
    ws = ones(T, 2n + extra)
    for (j, wj) in enumerate(w_nodes)
        for r in 1:d
            ws[(j - 1) * d + r] = wj
            ws[n + (j - 1) * d + r] = wj
        end
    end
    m = isnothing(metric) ? WeightedMetric(ws; param_weight = one(T)) : metric
    return ZeroProblem(
        (u, p) -> variational_residual(prob, disc, u, p);
        jacobian = (u, p) -> variational_jacobian(prob, disc, u, p),
        parameter_name = prob.parameter_name,
        monitors = prob.monitors,
        metric = m,
    )
end

"""
    solve_variational(prob::VariationalCollocationProblem, state_guess::OrbitSegment,
                      var_guess::OrbitSegment, p; disc = nothing,
                      multiplier0 = one(eltype(state_guess.values)), maxiter = 25, tol = nothing)

Solve a coupled [`VariationalCollocationProblem`](@ref) at fixed parameter `p`
via damped Newton iteration, returning a [`VariationalOrbit`](@ref).

```jldoctest
julia> using WaveOrbits

julia> disc = CollocationDiscretization(6, 3);

julia> vp = VariationalCollocationProblem((u, p) -> [-p * u[1]], 1;
                                          kind = :tangent,
                                          jacobian = (u, p) -> reshape([-p], 1, 1),
                                          state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
                                          var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1]],
                                          fixed_period = 1.0);

julia> g = mesh_base_grid(disc.mesh);

julia> s0 = OrbitSegment(disc.mesh, reshape(exp.(-g), 1, :), 1.0, 1.0);

julia> vo = solve_variational(vp, s0, s0, 1.0; disc = disc, multiplier0 = 0.4);

julia> vo.converged && isapprox(vo.multiplier, exp(-1.0); atol = 1e-10)
true
```
"""
function solve_variational(prob::VariationalCollocationProblem,
                           state_guess::OrbitSegment, var_guess::OrbitSegment, p::Real;
                           disc = nothing, multiplier0::Real = one(eltype(state_guess.values)),
                           maxiter::Integer = 25, tol = nothing)
    _check_positive_int("maxiter", maxiter)
    T = float(promote_type(eltype(state_guess.values), eltype(var_guess.values),
                           typeof(p), typeof(multiplier0)))
    disc_use = isnothing(disc) ?
        CollocationDiscretization(CollocationMesh(Vector{T}(state_guess.mesh.nodes),
                                                  state_guess.mesh.degree);
                                  base_nodes = state_guess.base_nodes) : disc
    sg = state_guess.mesh.nodes == disc_use.mesh.nodes && state_guess.mesh.degree == disc_use.mesh.degree ?
         state_guess : resample_segment(state_guess, disc_use.mesh; base_nodes = disc_use.base_nodes)
    vg = var_guess.mesh.nodes == disc_use.mesh.nodes && var_guess.mesh.degree == disc_use.mesh.degree ?
         var_guess : resample_segment(var_guess, disc_use.mesh; base_nodes = disc_use.base_nodes)
    u = _pack_variational(prob, Matrix{T}(sg.values), Matrix{T}(vg.values),
                          T(sg.period), T(multiplier0))
    pT = T(p)
    rtol = _ms_tol(T, tol)
    res = variational_residual(prob, disc_use, u, pT)
    _ms_check_square(res, u)
    rnorm = norm(res, Inf)
    converged = rnorm <= rtol
    for _ in 1:maxiter
        converged && break
        Ju, _ = variational_jacobian(prob, disc_use, u, pT)
        δ = Vector{T}(_ms_factor(Ju) \ (-res))
        α = one(T)
        accepted = false
        for _ in 1:8
            u_try = u .+ α .* δ
            r_try = variational_residual(prob, disc_use, u_try, pT)
            rn_try = norm(r_try, Inf)
            if isfinite(rn_try) && (rn_try < rnorm || rn_try <= rtol)
                u = u_try
                res = r_try
                rnorm = rn_try
                accepted = true
                break
            end
            α /= T(2)
        end
        if !accepted
            u = u .+ δ
            res = variational_residual(prob, disc_use, u, pT)
            rnorm = norm(res, Inf)
        end
        if rnorm <= rtol && norm(δ, Inf) <= sqrt(rtol)
            converged = true
            break
        end
    end
    converged = converged || (rnorm <= rtol)
    U, W, T_per, μ = _unpack_variational(prob, u, n_base_nodes(disc_use.mesh))
    meshT = CollocationMesh(Vector{T}(disc_use.mesh.nodes), disc_use.mesh.degree)
    s_out = OrbitSegment(meshT, U, T_per, pT; base_nodes = disc_use.base_nodes,
                         residual_norm = rnorm, converged = converged)
    v_out = OrbitSegment(meshT, W, T_per, pT; base_nodes = disc_use.base_nodes,
                         residual_norm = rnorm, converged = converged)
    return VariationalOrbit(prob.kind, s_out, v_out, μ;
                            residual_norm = rnorm, converged = converged)
end

"""
    parameter_sensitivity(rhs, seg::OrbitSegment, bc; jacobian = nothing,
                          param_jacobian = nothing, bc_jacobian = nothing,
                          bc_param_jacobian = nothing, nonautonomous = false,
                          tol = nothing)

Compute the linear parameter-sensitivity trajectory `w(τ) = ∂u(τ)/∂p`
along a converged fixed-period orbit segment `seg` by solving the linear
inhomogeneous collocation boundary-value problem
`w'(τ) − T f_u(u(τ), p) w(τ) = T f_p(u(τ), p)` paired with
`B₀ w(0) + B₁ w(1) = −∂b/∂p`
([Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapter 10).

The boundary callback `bc(a, b, p)` must return one scalar equation per
state component. Supply `bc_jacobian(a, b, p)` returning the pair `(B₀, B₁)`
and `bc_param_jacobian(a, b, p)` returning the parameter derivative vector.
Missing derivatives use central differences. The returned segment reports
the infinity norm of the linear residual in its own precision. Convergence
requires successful factorization and a residual at most `tol`, by default
`max(100eps(T), eps(T)^(3/4))` for scalar type `T`. A singular factorization
returns a zero placeholder with `converged = false` and its measured residual.

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(10, 4);

julia> g = mesh_base_grid(mesh);

julia> seg = OrbitSegment(mesh, reshape(exp.(2.0 .* g), 1, :), 1.0, 2.0);

julia> sens = parameter_sensitivity((u, p) -> [p * u[1]], seg, (u0, u1, p) -> [u0[1] - 1.0]);

julia> isapprox(sens.values[1, end], exp(2.0); atol = 1e-9)
true
```
"""
function parameter_sensitivity(rhs, seg::OrbitSegment{T}, bc;
                               jacobian = nothing, param_jacobian = nothing,
                               bc_jacobian = nothing, bc_param_jacobian = nothing,
                               nonautonomous::Bool = false, tol = nothing) where {T<:AbstractFloat}
    mesh = seg.mesh
    M = n_intervals(mesh)
    m = mesh.degree
    nn = n_base_nodes(mesh)
    d = state_dimension(seg)
    rtol = _ms_tol(T, tol)
    u0, u1, pT = seg.values[:, 1], seg.values[:, end], seg.parameter
    boundary(a, b, p) = _ms_components(bc(a, b, p), d, "bc")
    boundary(u0, u1, pT)
    ops = collocation_matrices(T, m; base_nodes = seg.base_nodes)
    n_var = d * nn
    A_mat = zeros(T, n_var, n_var)
    rhs_vec = zeros(T, n_var)
    Tk = seg.period
    u_c = Vector{T}(undef, d)
    row = 0
    for j in 1:M
        t0 = mesh.nodes[j]
        h = mesh.nodes[j + 1] - t0
        cols = ((j - 1) * m + 1):(j * m + 1)
        for q in 1:m
            τ = t0 + h * ops.c[q]
            for r in 1:d
                ur = zero(T)
                @inbounds for l in 1:(m + 1)
                    ur += ops.L[q, l] * seg.values[r, cols[l]]
                end
                u_c[r] = ur
            end
            df_du = _ms_jac_u(rhs, jacobian, u_c, pT, τ, nonautonomous)
            df_dp = _ms_jac_p(rhs, param_jacobian, u_c, pT, τ, nonautonomous)
            for l in 1:(m + 1)
                col_node = cols[l]
                Dh = ops.D[q, l] / h
                Lql = ops.L[q, l]
                for c in 1:d
                    col_idx = (col_node - 1) * d + c
                    for r in 1:d
                        val = -Tk * Lql * df_du[r, c]
                        if r == c
                            val += Dh
                        end
                        A_mat[row + r, col_idx] += val
                    end
                end
            end
            for r in 1:d
                rhs_vec[row + r] = Tk * df_dp[r]
            end
            row += d
        end
    end
    # Linearize the d boundary equations at both endpoints.
    B0, B1 = if isnothing(bc_jacobian)
        (_ms_fd_matrix(a -> boundary(a, u1, pT), u0),
         _ms_fd_matrix(b -> boundary(u0, b, pT), u1))
    else
        _ms_components(bc_jacobian(u0, u1, pT), 2, "bc_jacobian")
    end
    rows = row+1:n_var
    A_mat[rows, 1:d] .= _ms_matrix(B0, d, d, "bc_jacobian start block")
    A_mat[rows, end-d+1:end] .= _ms_matrix(B1, d, d, "bc_jacobian end block")
    bp = if isnothing(bc_param_jacobian)
        hp = _ms_fd_step(T, pT)
        plus = _ms_snapshot(boundary(u0, u1, pT + hp))
        (plus .- boundary(u0, u1, pT - hp)) ./ (2hp)
    else
        _ms_components(bc_param_jacobian(u0, u1, pT), d, "bc_param_jacobian")
    end
    rhs_vec[rows] .= .-bp
    F = _ms_factor(A_mat; check = false)
    w_flat = issuccess(F) ? Vector{T}(F \ rhs_vec) : zeros(T, n_var)
    res_norm = norm(A_mat * w_flat - rhs_vec, Inf)
    return OrbitSegment(mesh, reshape(w_flat, d, nn), Tk, pT;
                        base_nodes = seg.base_nodes, residual_norm = res_norm,
                        converged = issuccess(F) && isfinite(res_norm) && res_norm <= rtol)
end
