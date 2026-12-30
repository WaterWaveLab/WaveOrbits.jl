# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export OrbitBVPProblem, PeriodicOrbitProblem, collocation_residual, collocation_jacobian,
       condense_collocation_blocks, solve_collocation_linear, estimate_mesh_error, adapt_mesh,
       build_zero_problem, solve_orbit, continue_orbit, monodromy_matrix, floquet_multipliers

"""
    OrbitBVPProblem(rhs; state_dim, jacobian=nothing, param_jacobian=nothing,
        bc=nothing, bc_jacobian=nothing, integral_constraints=nothing,
        free_period=false, fixed_period=1.0, n_aux=0, nonautonomous=false,
        parameter_name=:p, monitors=MonitorFunction[], unfolding=nothing)

Define a first-order boundary value problem as in
[Ascher, Christiansen and Russell (1979)](@cite:Ascher1979) and
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapters 6–8.
Physical time is the period times the normalized coordinate τ. Supply
`rhs(u,p)` in physical units. Append the physical auxiliary vector if
`n_aux > 0`, then τ if nonautonomous. State and parameter derivatives take
the same arguments and return a matrix and a vector respectively.

Supply `bc(left,right,period,p,aux)` or `bc(left,right,p)` as a vector.
Its optional Jacobian returns the five or three corresponding derivative
blocks in argument order. Omitted boundary conditions contribute no rows.
The vector `integral_constraints(u,τ,p,aux)` integrates to zero over
the unit interval. Unfolding coefficients follow the physical auxiliaries
in the packed state. Boundary and integral callbacks see the full vector.
Supply one scalar condition per state component, free period, auxiliary
and unfolding coefficient for a square solve. Fixed monitors also count.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> b.state_dim
1
```
"""
struct OrbitBVPProblem{F,J,P,B,BJ,C,R,U} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    jacobian::J
    param_jacobian::P
    bc::B
    bc_jacobian::BJ
    integral_constraints::C
    free_period::Bool
    fixed_period::R
    n_aux::Int
    nonautonomous::Bool
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    unfolding::U
end

function OrbitBVPProblem(rhs; state_dim::Integer, jacobian=nothing, param_jacobian=nothing,
                         bc=nothing, bc_jacobian=nothing, integral_constraints=nothing,
                         free_period::Bool=false, fixed_period::Real=1.0, n_aux::Integer=0,
                         nonautonomous::Bool=false, parameter_name::Symbol=:p,
                         monitors=MonitorFunction[],
                         unfolding::Union{Nothing,HamiltonianUnfolding}=nothing)
    d = _check_positive_int("state_dim", state_dim)
    n = _check_positive_int("n_aux", n_aux; min_val=0)
    _check_positive_real("fixed_period", fixed_period)
    return OrbitBVPProblem(rhs, d, jacobian, param_jacobian, bc, bc_jacobian,
                           integral_constraints, free_period, fixed_period, n, nonautonomous,
                           parameter_name, MonitorFunction[monitors...], unfolding)
end

"""
    PeriodicOrbitProblem(rhs; state_dim, jacobian=nothing, param_jacobian=nothing,
        phase_condition=AutoIntegralPhaseCondition(), free_period=true,
        fixed_period=2π, nonautonomous=false, parameter_name=:p,
        monitors=MonitorFunction[], unfolding=nothing, integral_constraints=nothing)

Close the two endpoints and, for a free period, fix the phase as in
[Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Section 8.2.
The field and its derivatives accept `(u,p)` or, for a forced system,
`(u,p,τ)` with normalized time `0 ⩽ τ ⩽ 1`. The default fixed period
is evaluated in the working precision.

Each gradient in a Hamiltonian unfolding adds a scalar coefficient and
its multiple of the gradient to the physical field, following
[Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003), Section 3.2.
Give one fixed monitor on the packed state or one integral constraint
per coefficient. With one coefficient and neither supplied, the parameter
selects the invariant at the left endpoint, or the period if no invariant
callback is supplied and the period is free. The field still receives p.

```jldoctest
julia> using WaveOrbits

julia> prob = PeriodicOrbitProblem((u,p) -> [u[2], -u[1]]; state_dim=2);

julia> prob.phase_condition isa AutoIntegralPhaseCondition
true
```
"""
struct PeriodicOrbitProblem{F,J,P,H,R,U,C} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    jacobian::J
    param_jacobian::P
    phase_condition::H
    free_period::Bool
    fixed_period::R
    nonautonomous::Bool
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    unfolding::U
    integral_constraints::C
end

function PeriodicOrbitProblem(rhs; state_dim::Integer, jacobian=nothing, param_jacobian=nothing,
                              phase_condition::AbstractPhaseCondition=AutoIntegralPhaseCondition(),
                              free_period::Bool=true, fixed_period::Union{Nothing,Real}=nothing,
                              nonautonomous::Bool=false, parameter_name::Symbol=:p,
                              monitors=MonitorFunction[],
                              unfolding::Union{Nothing,HamiltonianUnfolding}=nothing,
                              integral_constraints=nothing)
    d = _check_positive_int("state_dim", state_dim)
    isnothing(fixed_period) || _check_positive_real("fixed_period", fixed_period)
    return PeriodicOrbitProblem(rhs, d, jacobian, param_jacobian, phase_condition, free_period,
                                isnothing(fixed_period) ? 2π : fixed_period, nonautonomous, parameter_name,
                                MonitorFunction[monitors...], unfolding, integral_constraints)
end

const _CollocationProblem = Union{OrbitBVPProblem,PeriodicOrbitProblem}
state_dimension(prob::_CollocationProblem) = prob.state_dim
_col_physical(prob::OrbitBVPProblem) = prob.n_aux
_col_physical(::PeriodicOrbitProblem) = 0
_col_unfold(prob) = isnothing(prob.unfolding) ? 0 : length(prob.unfolding.gradients)
_col_aux(prob) = _col_physical(prob) + _col_unfold(prob)
_col_extra(prob) = Int(prob.free_period) + _col_aux(prob)
_col_fixed(prob, T) = prob isa PeriodicOrbitProblem && prob.fixed_period === 2π ?
                      T(2)*T(π) : T(prob.fixed_period)
_col_primal(x) = x
_col_primal(x::ContinuationJet) = _col_primal(jet_coeff(x, 0))

function _col_unpack(prob, disc, x)
    return unpack_segment(x, prob.state_dim, n_base_nodes(disc.mesh);
                          free_period=prob.free_period, n_aux=_col_aux(prob),
                          fixed_period=_col_fixed(prob, _scalar_float_type(eltype(x))))
end

function _col_phase(prob, disc, vals, override)
    (prob isa OrbitBVPProblem || !prob.free_period) && return nothing
    pc = isnothing(override) ? prob.phase_condition : override
    if pc isa AutoIntegralPhaseCondition
        isnothing(vals) && return pc
        v = eltype(vals) <: ContinuationJet ? _col_primal.(vals) : vals
        pc = build_integral_phase_condition(v, disc.mesh; base_nodes=disc.base_nodes)
    end
    d = prob.state_dim
    if pc isa IntegralPhaseCondition
        size(pc.reference, 1) == d || throw(DimensionMismatch("Wrong phase reference dimension."))
    elseif pc isa PoincarePhaseCondition
        length(pc.point) == d || throw(DimensionMismatch("Wrong phase section dimension."))
    elseif pc isa FixedComponentPhaseCondition
        pc.component <= d || throw(DimensionMismatch("Phase component exceeds state dimension."))
    else
        throw(ArgumentError("Supply an integral, section or component phase condition."))
    end
    return pc
end

function _col_eval(f, prob, u, p, aux, τ)
    n = _col_physical(prob)
    if n > 0
        a = n == length(aux) ? aux : aux[1:n]
        if prob.nonautonomous
            return applicable(f,u,p,a,τ) ? f(u,p,a,τ) : f(u,p,τ)
        end
        return applicable(f,u,p,a) ? f(u,p,a) : f(u,p)
    end
    return prob.nonautonomous ? f(u, p, τ) : f(u, p)
end

function _col_field(prob, u, p, aux, τ)
    f = _col_eval(prob.rhs, prob, u, p, aux, τ)
    length(f) == prob.state_dim || throw(DimensionMismatch("Wrong number of field components."))
    for i in 1:_col_unfold(prob)
        g = prob.unfolding.gradients[i](u, p)
        length(g) == prob.state_dim || throw(DimensionMismatch("Wrong invariant gradient dimension."))
        f = f .+ aux[_col_physical(prob)+i] .* g
    end
    return f
end

function _col_boundary(prob::OrbitBVPProblem, a, b, period, p, aux)
    isnothing(prob.bc) && return similar(a, 0)
    return applicable(prob.bc, a, b, period, p, aux) ?
           prob.bc(a,b,period,p,aux) : prob.bc(a,b,p)
end

_col_pair(prob) = _col_unfold(prob) == 1 && isnothing(prob.integral_constraints) &&
                  all(m -> m.active, prob.monitors)

function _col_boundary(prob::PeriodicOrbitProblem, a, b, period, p, aux)
    bc = a .- b
    if _col_pair(prob)
        invs = prob.unfolding.invariants
        isnothing(invs) && !prob.free_period &&
            throw(ArgumentError("Supply an invariant or fixed monitor for a fixed-period unfolding."))
        return vcat(bc, (isnothing(invs) ? period : only(invs)(a,p)) - p)
    end
    return bc
end

# Subtract the left value before differentiation so constants cancel exactly.
function _col_ops(disc)
    mesh = disc.mesh
    ops = collocation_matrices(eltype(mesh.nodes), mesh.degree; base_nodes=disc.base_nodes)
    for k in 1:mesh.degree
        ops.L[k,1] = one(eltype(mesh.nodes)) - sum(@view ops.L[k,2:end])
        ops.D[k,1] = -sum(@view ops.D[k,2:end])
    end
    return ops
end

function _col_sample(vals, ops, left, k)
    u = vals[:,left]
    du = zeros(eltype(vals), size(vals,1))
    for l in 1:length(ops.c), r in eachindex(u)
        δ = vals[r,left+l] - vals[r,left]
        u[r] += ops.L[k,l+1] * δ
        du[r] += ops.D[k,l+1] * δ
    end
    return u, du
end

function _col_stage!(out, prob, vals, period, p, aux, mesh, ops, j, integral)
    m, d = mesh.degree, prob.state_dim
    left = (j-1)*m+1
    t = mesh.nodes[j]
    h = mesh.nodes[j+1] - t
    for k in 1:m
        τ = t + h*ops.c[k]
        u, du = _col_sample(vals, ops, left, k)
        f = _col_field(prob,u,p,aux,τ)
        for i in 1:d
            out[(k-1)*d+i] = du[i] - h*period*f[i]
        end
        if !isnothing(integral)
            w = h*ops.w[k]
            g = prob.integral_constraints(u,τ,p,aux)
            if j == k == 1
                resize!(integral, length(g))
                fill!(integral, zero(eltype(out)))
            end
            length(g) == length(integral) || throw(DimensionMismatch("Integral count changed."))
            integral .+= w .* g
        end
    end
    return out
end

"""
    collocation_residual(prob, disc, u_flat, p; phase_condition=nothing)

Evaluate the Gauss equations of [Dankowicz and Schilder (2013)](@cite:Dankowicz2013)
on each unit reference interval. Each stage row is the local polynomial
derivative minus the field times the interval duration. Shared endpoints
enforce continuity. Boundary, phase, integral and fixed monitor rows follow
in that order. The state uses `pack_segment` order and may contain Taylor
jets. For a standalone automatic phase evaluation the current profile
defines the reference. Pass a fixed reference when comparing two profiles.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> collocation_residual(b, CollocationDiscretization(1,1), [0.,2.], 2.)
2-element Vector{Float64}:
 0.0
 0.0
```
"""
function collocation_residual(prob::_CollocationProblem, disc::CollocationDiscretization,
                              u_flat::AbstractVector, p; phase_condition=nothing)
    return _col_residual(prob, disc, u_flat, p, phase_condition, true)
end

function _col_residual(prob, disc, x, p, phase, fixed)
    vals, period, aux = _col_unpack(prob,disc,x)
    mesh = disc.mesh
    E = promote_type(eltype(x), typeof(p), eltype(mesh.nodes))
    M, n = n_intervals(mesh), prob.state_dim * mesh.degree
    out = Vector{E}(undef,M*n)
    integral = isnothing(prob.integral_constraints) ? nothing : E[]
    ops = _col_ops(disc)
    for j in 1:M
        rows = (j-1)*n+1:j*n
        _col_stage!(view(out,rows), prob, vals, period, p, aux, mesh, ops, j, integral)
    end
    append!(out, _col_boundary(prob,vals[:,1],vals[:,end],period,p,aux))
    pc = _col_phase(prob,disc,vals,phase)
    isnothing(pc) || push!(out, _eval_phase_condition(pc, vals, mesh, disc.base_nodes))
    isnothing(integral) || append!(out,integral)
    if fixed
        for mon in prob.monitors
            mon.active || push!(out, mon.func(x,p) - mon.target)
        end
    end
    return out
end


# Each coordinate has unit direction. Divide by the *represented* separation,
# which matters when the evaluation point is far from zero.
function _col_fd(f, x::AbstractVector{T}, n) where {T}
    A = Matrix{T}(undef, n, length(x))
    y = copy(x)
    for j in eachindex(x)
        h = cbrt(eps(T))*max(one(T),abs(x[j]))
        hi, lo = x[j]+h, x[j]-h
        y[j] = hi
        a = collect(f(y))
        y[j] = lo
        b = f(y)
        A[:,j] .= (a .- b) ./ (hi-lo)
        y[j] = x[j]
    end
    return A
end

function _col_dp(f, p::T) where {T}
    h = cbrt(eps(T))*max(one(T),abs(p))
    return (f(p+h) .- f(p-h)) ./ ((p+h)-(p-h))
end

# Linearize the physical field before scattering through the interpolation map.
function _col_partials(prob,u::Vector{T},p,aux,τ; state_only=false) where {T}
    d, n = length(u), _col_physical(prob)
    field(v,r,a) = _col_eval(prob.rhs,prob,v,r,a,τ)
    A = isnothing(prob.jacobian) ? _col_fd(v -> field(v,p,aux), u, d) :
        Matrix{T}(_col_eval(prob.jacobian,prob,u,p,aux,τ))
    size(A) == (d,d) || throw(DimensionMismatch("Expected a square field Jacobian."))
    B = zeros(T, d, state_only ? 0 : length(aux)+1)
    if !state_only
        B[:,end] .= isnothing(prob.param_jacobian) ? _col_dp(r -> field(u,r,aux), p) :
                    vec(_col_eval(prob.param_jacobian,prob,u,p,aux,τ))
        if n > 0
            B[:,1:n] .= _col_fd(a -> field(u,p,a),aux[1:n],d)
        end
    end
    for i in 1:_col_unfold(prob)
        uf = prob.unfolding
        g, λ = uf.gradients[i], aux[n+i]
        state_only || (B[:,n+i] .= g(u,p))
        iszero(λ) && continue
        if isnothing(uf.hessian_actions)
            A .+= λ .* _col_fd(v -> g(v,p),u,d)
            state_only || (B[:,end] .+= λ .* _col_dp(r -> g(u,r),p))
        else
            action = uf.hessian_actions[i]
            e = zeros(T,d)
            for l in 1:d
                e[l] = one(T)
                A[:,l] .+= λ .* action(u,p,e,zero(T))
                e[l] = zero(T)
            end
            state_only || (B[:,end] .+= λ .* action(u,p,e,one(T)))
        end
    end
    return A,B
end

function _col_block(prob,mesh,ops,vals::AbstractMatrix{T},period,p,aux,j;
                    state_only=false) where {T}
    d, m = prob.state_dim, mesh.degree
    n, left = d*m, (j-1)*m+1
    t = mesh.nodes[j]
    h = mesh.nodes[j+1] - t
    C = zeros(T,n,d+n+(state_only ? 0 : _col_extra(prob)+1))
    for k in 1:m
        τ = t+h*ops.c[k]
        u, _ = _col_sample(vals,ops,left,k)
        A,B = _col_partials(prob,u,p,aux,τ; state_only)
        rows = (k-1)*d+1:k*d
        for l in 0:m
            w = h*period*ops.L[k,l+1]
            for r in 1:d, i in 1:d
                C[rows[i],l*d+r] = (i == r ? ops.D[k,l+1] : zero(T)) - w*A[i,r]
            end
        end
        if !state_only
            col = d+n+1
            if prob.free_period
                C[rows,col] .= -h .* _col_field(prob,u,p,aux,τ)
                col += 1
            end
            C[rows,col:end] .= (-h*period) .* B
        end
    end
    return C
end

# The dense border has few rows. Its last column always means ∂/∂p.
function _col_bc_rows(prob::OrbitBVPProblem,a,b,period,p,aux,N)
    T, d = eltype(a), length(a)
    isnothing(prob.bc) && return zeros(T,0,N+1)
    nb = length(_col_boundary(prob,a,b,period,p,aux))
    J = zeros(T,nb,N+1)
    tail = N-_col_extra(prob)
    if isnothing(prob.bc_jacobian)
        z = vcat(a,b,period,p,aux)
        M = _col_fd(z,nb) do y
            _col_boundary(prob,y[1:d],y[d+1:2d],y[2d+1],y[2d+2],y[2d+3:end])
        end
        blocks = (M[:,1:d], M[:,d+1:2d], M[:,2d+1], M[:,2d+2], M[:,2d+3:end])
    else
        f = prob.bc_jacobian
        blocks = applicable(f,a,b,period,p,aux) ? f(a,b,period,p,aux) : f(a,b,p)
    end
    J[:,1:d] .= blocks[1]
    J[:,tail-d+1:tail] .= blocks[2]
    if length(blocks) == 2
        J[:,end] .= _col_dp(r -> _col_boundary(prob,a,b,period,r,aux),p)
    elseif length(blocks) == 3
        J[:,end] .= vec(blocks[3])
    elseif length(blocks) == 5
        prob.free_period && (J[:,tail+1] .= vec(blocks[3]))
        J[:,end] .= vec(blocks[4])
        isempty(aux) || (J[:,N-length(aux)+1:N] .= blocks[5])
    else
        throw(ArgumentError("Return two, three or five boundary derivative blocks in argument order."))
    end
    return J
end

function _col_bc_rows(prob::PeriodicOrbitProblem,a,b,period,p,aux,N)
    T, d = eltype(a), length(a)
    tail = N-_col_extra(prob)
    J = zeros(T,d+_col_pair(prob),N+1)
    for r in 1:d
        J[r,r] = one(T)
        J[r,tail-d+r] = -one(T)
    end
    if _col_pair(prob)
        if isnothing(prob.unfolding.invariants)
            prob.free_period || throw(ArgumentError("An unfolding needs a scalar constraint."))
            J[end,tail+1] = one(T)
            J[end,end] = -one(T)
        else
            H = only(prob.unfolding.invariants)
            J[end,1:d] .= only(prob.unfolding.gradients)(a,p)
            J[end,end] = _col_dp(r -> H(a,r),p)-one(T)
        end
    end
    return J
end

function _col_integral_rows(prob,mesh,ops,vals,p,aux,N)
    T, d, m = eltype(vals), prob.state_dim, mesh.degree
    f = prob.integral_constraints
    G = zeros(T,0,N+1)
    for j in 1:n_intervals(mesh), k in 1:m
        left = (j-1)*m+1
        u, _ = _col_sample(vals,ops,left,k)
        h = mesh.nodes[j+1]-mesh.nodes[j]
        τ = mesh.nodes[j]+h*ops.c[k]
        j == k == 1 && (G = zeros(T,length(f(u,τ,p,aux)),N+1))
        K = _col_fd(vcat(u,aux,p),size(G,1)) do z
            f(z[1:d],τ,z[end],z[d+1:end-1])
        end
        for l in 0:m
            col = (left+l-1)*d
            G[:,col+1:col+d] .+= (h*ops.w[k]*ops.L[k,l+1]) .* view(K,:,1:d)
        end
        G[:,N-length(aux)+1:end] .+= (h*ops.w[k]) .* view(K,:,d+1:size(K,2))
    end
    return G
end

function _col_border(prob,disc,ops,x,p,vals,period,aux,phase,fixed)
    mesh, N, T = disc.mesh, length(x), eltype(x)
    B = _col_bc_rows(prob,vals[:,1],vals[:,end],period,p,aux,N)
    pc = _col_phase(prob,disc,vals,phase)
    if !isnothing(pc)
        g = _phase_condition_gradient(pc,eltype(mesh.nodes),prob.state_dim,mesh,disc.base_nodes)
        B = vcat(B,transpose(vcat(g,zeros(T,N+1-length(g)))))
    end
    if !isnothing(prob.integral_constraints)
        B = vcat(B,_col_integral_rows(prob,mesh,ops,vals,p,aux,N))
    end
    if fixed
        for mon in prob.monitors
            mon.active && continue
            if isnothing(mon.derivative)
                row = _col_fd(z -> [mon.func(z[1:end-1],z[end])], vcat(x,p),1)
            else
                gu,gp = mon.derivative(x,p)
                row = transpose(vcat(gu,gp))
            end
            B = vcat(B,row)
        end
    end
    return B
end

"""
    collocation_jacobian(prob, disc, u_flat, p; phase_condition=nothing)

Return the state matrix and continuation column of the scaled residual.
The local chain rule follows [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Chapter 6. Supplied field, boundary and monitor derivatives are used
directly. Missing derivatives and integral callbacks use centered
differences along unit coordinate directions in the input precision.
The `:sparse` discretization returns a sparse state matrix.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> A, q = collocation_jacobian(b, CollocationDiscretization(1,1), [0.,2.], 2.);

julia> size(A) == (2,2) && q ≈ [-1.,0.]
true
```
"""
function collocation_jacobian(prob::_CollocationProblem, disc::CollocationDiscretization,
                              u_flat::AbstractVector, p; phase_condition=nothing)
    return _col_jacobian(prob,disc,u_flat,p,phase_condition,true)
end

function _col_jacobian(prob,disc,x,p,phase,fixed)
    mesh = disc.mesh
    T = float(promote_type(eltype(x),typeof(p),eltype(mesh.nodes)))
    v, r = collect(T,x), T(p)
    vals, period, aux = _col_unpack(prob,disc,v)
    ops = _col_ops(disc)
    B = _col_border(prob,disc,ops,v,r,vals,period,aux,phase,fixed)
    M, d = n_intervals(mesh), prob.state_dim
    n, N = d*mesh.degree, length(v)
    nr = M*n+size(B,1)
    is_sparse = disc.linear_solver === :sparse
    J = is_sparse ? zeros(T,0,0) : zeros(T,nr,N)
    b = Vector{T}(undef,nr)
    ii, jj, entries = Int[], Int[], T[]
    function insert_block!(block, i0, j0)
        if is_sparse
            for l in axes(block,2), k in axes(block,1)
                iszero(block[k,l]) && continue
                push!(ii,i0+k)
                push!(jj,j0+l)
                push!(entries,block[k,l])
            end
        else
            J[i0+1:i0+size(block,1),j0+1:j0+size(block,2)] .= block
        end
    end
    for j in 1:M
        offset = (j-1)*n
        C = _col_block(prob,mesh,ops,vals,period,r,aux,j)
        insert_block!(@view(C[:,1:d+n]), offset, offset)
        insert_block!(@view(C[:,d+n+1:end-1]), offset, length(vals))
        b[offset+1:offset+n] .= @view C[:,end]
    end
    insert_block!(@view(B[:,1:N]),M*n,0)
    b[M*n+1:end] .= @view B[:,end]
    return (is_sparse ? sparse(ii,jj,entries,nr,N) : J), b
end


# Eliminate all unknowns after the left endpoint in one local factorization.
function _col_reduce(C,d,n,rhs; check=true)
    F = lu(C[:,d+1:d+n]; check)
    issuccess(F) || return nothing
    return F \ hcat(-C[:,1:d], -C[:,d+n+1:end], rhs)
end

function _col_aux_values(prob,aux,T)
    k = _col_unfold(prob)
    if length(aux) == _col_physical(prob)
        return vcat(collect(T,aux),zeros(T,k))
    end
    length(aux) == _col_aux(prob) || throw(DimensionMismatch("Wrong auxiliary count."))
    return collect(T,aux)
end

"""
    condense_collocation_blocks(prob, disc, vals, period, p; aux=Float64[])

Return one named tuple per interval. Local elimination as in
[Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Sections 5.6
and 7.1, gives the right correction `Φ * δleft + Ψ * δq + g`.
The columns of Ψ refer to the free period if present, auxiliaries,
unfolding coefficients, then p. The vector g uses the negative stage
residual. The matrix `stages` contains the same maps for all nodes
after the left endpoint, with g in the final column. A singular local
stage matrix prevents defining a transition.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1);

julia> a = only(condense_collocation_blocks(b, CollocationDiscretization(1,1), [0. 2.], 1., 2.));

julia> a.Φ[1] ≈ 1 && a.Ψ[1] ≈ 1 && iszero(a.g[1])
true
```
"""
function condense_collocation_blocks(prob::_CollocationProblem, disc::CollocationDiscretization,
                                     vals::AbstractMatrix, period, p; aux=Float64[])
    mesh, d = disc.mesh, prob.state_dim
    size(vals) == (d,n_base_nodes(mesh)) || throw(DimensionMismatch("Wrong nodal matrix size."))
    T = float(promote_type(eltype(vals),eltype(mesh.nodes),typeof(period),typeof(p)))
    v, a = Matrix{T}(vals), _col_aux_values(prob,aux,T)
    ops, n = _col_ops(disc), d*mesh.degree
    return map(1:n_intervals(mesh)) do j
        C = _col_block(prob,mesh,ops,v,T(period),T(p),a,j)
        F = _col_stage!(zeros(T,n),prob,v,T(period),T(p),a,mesh,ops,j,nothing)
        stages = _col_reduce(C,d,n,-F)
        rows = n-d+1:n
        (; Φ=stages[rows,1:d], Ψ=stages[rows,d+1:end-1], g=stages[rows,end], stages)
    end
end

# A link stores [A B C b] for A*x₀ + B*xⱼ + C*q = b. Merge adjacent
# links by an orthogonal elimination of xⱼ. Keeping both outer endpoints
# avoids forward amplification of growing modes in a two-point problem.
function _col_condensed(prob,disc,x::Vector{T},p,rhs,phase) where {T}
    vals,period,aux = _col_unpack(prob,disc,x)
    mesh,ops = disc.mesh,_col_ops(disc)
    d, q, M = prob.state_dim, _col_extra(prob), n_intervals(mesh)
    n, N = d*mesh.degree, length(vals)
    border = _col_border(prob,disc,ops,x,p,vals,period,aux,phase,true)
    size(border,1) == d+q || throw(DimensionMismatch("The boundary and constraint rows must number $(d+q)."))
    # Retain the unmodified rows for a linear-work residual check. Near
    # a local pole the original global system can still be well conditioned.
    B = copy(border)
    blocks = Vector{Matrix{T}}(undef,M)
    B[:,end] .= rhs[M*n+1:end]
    stages = Vector{Matrix{T}}(undef,M)
    links = Vector{Matrix{T}}(undef,M-1)
    identity_d = Matrix{T}(I,d,d)
    link = zeros(T,d,2d+q+1)
    for j in 1:M
        offset = (j-1)*n
        C = _col_block(prob,mesh,ops,vals,period,p,aux,j)
        blocks[j] = C
        S = _col_reduce(view(C,:,1:size(C,2)-1),d,n,view(rhs,offset+1:offset+n);check=false)
        (isnothing(S) || !all(isfinite,S)) && return nothing
        stages[j] = S
        # Substitute the interior nodes in every integral and boundary row.
        if n > d
            W = B[:,offset+d+1:offset+n]*S[1:n-d,:]
            B[:,offset+1:offset+d] .+= W[:,1:d]
            B[:,N+1:end-1] .+= W[:,d+1:end-1]
            B[:,end] .-= W[:,end]
        end
        R = @view S[n-d+1:n,:]
        if j == 1
            link[:,1:d] .= -R[:,1:d]
            link[:,d+1:2d] .= identity_d
            link[:,2d+1:end-1] .= -R[:,d+1:end-1]
            link[:,end] .= R[:,end]
        else
            F = qr(vcat(link[:,d+1:2d],-R[:,1:d]))
            link[:,d+1:2d] .= zero(T)
            next = hcat(zeros(T,d,d),identity_d,-R[:,d+1:end-1],R[:,end])
            reduced = adjoint(F.Q)*vcat(link,next)
            # The top rows recover xⱼ₋₁ after the endpoint solve.
            W = F.R \ reduced[1:d,:]
            links[j-1] = W
            G = B[:,offset+1:offset+d]*W
            B[:,1:d] .-= G[:,1:d]
            B[:,offset+n+1:offset+n+d] .-= G[:,d+1:2d]
            B[:,N+1:end] .-= G[:,2d+1:end]
            link .= view(reduced,d+1:2d,:)
        end
    end
    system = vcat(link,hcat(B[:,1:d],B[:,N-d+1:end]))
    all(isfinite,system) || return nothing
    F = lu(system[:,1:end-1];check=false)
    issuccess(F) || return nothing
    y = F \ system[:,end]
    δ = similar(x)
    δ[1:d] .= y[1:d]
    δ[N-d+1:end] .= y[d+1:end]
    for j in M:-1:2
        r = (j-1)*n
        W = links[j-1]
        y[d+1:2d] .= δ[r+n+1:r+n+d]
        δ[r+1:r+d] .= W[:,end] - W[:,1:end-1]*y
    end
    for j in 1:M
        r = (j-1)*n
        S = stages[j]
        δ[r+d+1:r+n] .= S[1:n-d,1:d]*δ[r+1:r+d] +
                         S[1:n-d,d+1:end-1]*δ[N+1:end] + S[1:n-d,end]
    end
    # Evaluate J*δ - rhs directly from the original stage and border rows,
    # without reconstructing a dense Jacobian or calling user functions again.
    tol = min(T(1e-6), T(100)*sqrt(eps(T))) * norm(rhs,Inf)
    err = @views border[:,1:end-1]*δ - rhs[M*n+1:end]
    norm(err,Inf) <= tol || return nothing
    for j in 1:M
        r = (j-1)*n
        C = blocks[j]
        e = @views C[:,1:d+n]*δ[r+1:r+d+n] - rhs[r+1:r+n]
        if q > 0
            @views e .+= C[:,d+n+1:end-1]*δ[N+1:end]
        end
        norm(e,Inf) <= tol || return nothing
    end
    return δ
end

# The standard sparse LU backend works in Float64. For other precisions,
# keep active rows sparse and apply the elimination directly to this one
# right hand side. A column index identifies the available pivot rows.
function _col_sparse_solve(A::SparseMatrixCSC{T},b::Vector{T}) where {T}
    if T === Float64
        F = lu(A)
        x = F \ b
        # Reuse the sparse factors for one correction if pivoting left
        # an appreciable residual in the original collocation equations.
        r = b - A*x
        if norm(r,Inf) > 8eps(T)*norm(b,Inf)
            y = x + F \ r
            norm(b - A*y,Inf) < norm(r,Inf) && return y
        end
        return x
    end
    n = length(b)
    rows = [Dict{Int,T}() for _ in 1:n]
    active = [Set{Int}() for _ in 1:n]
    for j in 1:n, l in A.colptr[j]:A.colptr[j+1]-1
        i = A.rowval[l]
        rows[i][j] = A.nzval[l]
        push!(active[j],i)
    end
    pivots = Vector{Int}(undef,n)
    for k in 1:n
        isempty(active[k]) && error("Singular sparse collocation matrix at column $k.")
        r = argmax(i -> abs(rows[i][k]),active[k])
        pivots[k] = r
        for j in keys(rows[r])
            delete!(active[j],r)
        end
        for i in active[k]
            α = pop!(rows[i],k)/rows[r][k]
            b[i] -= α*b[r]
            for (j,a) in rows[r]
                j == k && continue
                v = get(rows[i],j,zero(T))-α*a
                if iszero(v)
                    delete!(rows[i],j)
                    delete!(active[j],i)
                else
                    rows[i][j] = v
                    push!(active[j],i)
                end
            end
        end
    end
    x = similar(b)
    for k in n:-1:1
        r = pivots[k]
        s = b[r]
        for (j,a) in rows[r]
            j > k && (s -= a*x[j])
        end
        x[k] = s/rows[r][k]
    end
    return x
end

"""
    solve_collocation_linear(prob, disc, u_flat, p, rhs_vec; phase_condition=nothing)

Solve the square state Jacobian system at fixed p for the given right
hand side. The default `:condensed` solver eliminates local stages,
then mesh points by orthogonal transformations. Its work and storage
are linear in the interval count for fixed local sizes. See
[Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapter 7.
Choose `:dense` or `:sparse` for independent LU solves. Sparse LU uses
the system sparse backend for Float64 and sparse row elimination at
other precisions. If local elimination fails or the relative residual
exceeds `min(1e-6, 100sqrt(eps(T)))`, the condensed solver retries the
original system with sparse LU.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> solve_collocation_linear(b, CollocationDiscretization(1,1), [0.,2.], 2., [1.,0.]) ≈ [0.,1.]
true
```
"""
function solve_collocation_linear(prob::_CollocationProblem,disc::CollocationDiscretization,
                                  u_flat::AbstractVector,p,rhs_vec::AbstractVector;
                                  phase_condition=nothing)
    length(rhs_vec) == length(u_flat) || throw(DimensionMismatch("Expected a square system."))
    T = float(promote_type(eltype(u_flat),typeof(p),eltype(disc.mesh.nodes),eltype(rhs_vec)))
    x, b = collect(T,u_flat), collect(T,rhs_vec)
    if disc.linear_solver === :condensed
        δ = _col_condensed(prob,disc,x,T(p),b,phase_condition)
        isnothing(δ) || return δ
        disc = CollocationDiscretization(disc.mesh,disc.base_nodes,:sparse)
    end
    A, _ = collocation_jacobian(prob,disc,x,T(p);phase_condition)
    size(A,1) == length(b) || throw(DimensionMismatch("Expected a square Jacobian."))
    return A isa SparseMatrixCSC ? _col_sparse_solve(A,b) : lu(A) \ b
end


# The highest divided difference equals the leading coefficient, i.e.
# the mth derivative divided by m!. Differences at the interval midpoints
# thus supply the next derivative with the same normalization.
function _col_leading(seg::OrbitSegment{T}, h, σ) where {T}
    m = seg.mesh.degree
    top = zeros(T,state_dimension(seg),length(h))
    for j in eachindex(h)
        v = seg.values[:,(j-1)*m+1:j*m+1]
        for l in 1:m, k in 1:m+1-l, r in axes(v,1)
            v[r,k] = (v[r,k+1]-v[r,k])/(σ[k+l]-σ[k])
        end
        # A constant or lower-degree component has exactly zero tail even
        # when h^m underflows. Divide nonzero coefficients one factor at a
        # time in that case to avoid underflow of the denominator alone.
        hm = h[j]^m
        for r in axes(v,1)
            a = v[r,1]
            iszero(a) && continue
            if iszero(hm)
                for _ in 1:m
                    a /= h[j]
                end
                top[r,j] = a
            else
                top[r,j] = a / hm
            end
        end
    end
    return top
end

"""
    estimate_mesh_error(seg::OrbitSegment)

Estimate the absolute error between mesh points by differencing the
leading polynomial derivatives at neighboring interval midpoints.
The shape factor is the maximum absolute integral of the monic Gauss
polynomial on the reference interval. This is an asymptotic indicator,
without a rigorous upper bound. A single interval uses its polynomial
tail. See [Ascher, Christiansen and Russell (1979)](@cite:Ascher1979)
and [Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Section 9.3.

Return `max_error`, `interval_errors` and the nonnegative `monitor_density`
whose integral determines the relative number of intervals.

```jldoctest
julia> using WaveOrbits

julia> seg = OrbitSegment(CollocationMesh(4,2),ones(1,9),1.,0.);

julia> estimate_mesh_error(seg).max_error
0.0
```
"""
function estimate_mesh_error(seg::OrbitSegment{T}) where {T}
    mesh = seg.mesh
    m, h = mesh.degree, interval_lengths(mesh)
    ops = collocation_matrices(T,m;base_nodes=seg.base_nodes)
    top = _col_leading(seg,h,ops.sigma)
    # Extrema of the integrated error polynomial occur at the Gauss points.
    shape = maximum(ops.c) do x
        abs(x * sum(ops.w[k]*prod(x*ops.c[k]-z for z in ops.c) for k in 1:m))
    end
    φ = zeros(T,length(h))
    if length(h) == 1
        φ[1] = maximum(abs,top)
    else
        for j in 2:length(h)
            jump = maximum(abs,top[:,j] .- top[:,j-1])
            slope = T(2)*jump/(h[j]+h[j-1])
            φ[j-1] = max(φ[j-1],slope)
            φ[j] = slope
        end
    end
    interval_errors = (shape .* φ) .* h.^(m+1)
    monitor_density = (shape .* φ).^(one(T)/T(m+1))
    return (; max_error=maximum(interval_errors),interval_errors,monitor_density)
end

"""
    adapt_mesh(seg::OrbitSegment; target_intervals=n_intervals(seg.mesh),
        tol=nothing, min_intervals=4, max_intervals=400, smoothing=0.5)

Redistribute the mesh by inverting the cumulative monitor of
[Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapter 9.
The density is smoothed toward its neighbors with weight between zero
and one. Adjacent widths differ by at most a factor of three and the
global ratio is bounded by 256 up to rounding. With an absolute tolerance
the predicted count may grow up to twice the target, within the limits.

Return the new `mesh`, an interpolated `segment` ready for correction,
and `error_estimate` and `interval_errors` on the input mesh.
Only a fresh solve establishes the accuracy on the new mesh.

```jldoctest
julia> using WaveOrbits

julia> seg = OrbitSegment(CollocationMesh(4,2),ones(1,9),1.,0.);

julia> n_intervals(adapt_mesh(seg;target_intervals=6).mesh)
6
```
"""
function adapt_mesh(seg::OrbitSegment{T}; target_intervals::Integer=n_intervals(seg.mesh),
                    tol=nothing,min_intervals::Integer=4,max_intervals::Integer=400,
                    smoothing::Real=0.5) where {T}
    target = _check_positive_int("target_intervals",target_intervals)
    lo = _check_positive_int("min_intervals",min_intervals)
    hi = _check_positive_int("max_intervals",max_intervals;min_val=lo)
    zero(T) <= smoothing <= one(T) || throw(ArgumentError("Give 0 ⩽ smoothing ⩽ 1."))
    est = estimate_mesh_error(seg)
    h, m = interval_lengths(seg.mesh),seg.mesh.degree
    ρ = est.monitor_density
    all(isfinite,ρ) || throw(ArgumentError("The mesh monitor must be finite."))
    M, s = length(h), T(smoothing)
    if !isnothing(tol)
        _check_positive_real("tol",tol)
        need = dot(h,ρ)/T(tol)^(one(T)/T(m+1))
        target = max(target,ceil(Int,min(T(hi),T(2)*target,need)))
    end
    count = clamp(target,lo,hi)
    if iszero(maximum(ρ))
        fill!(ρ,one(T))
    else
        ρ = [(1-s)*ρ[j] + s*(ρ[max(j-1,1)]+ρ[min(j+1,M)])/2 for j in 1:M]
        ρ .= max.(ρ,maximum(ρ)/T(256))
    end
    cdf = vcat(zero(T),cumsum(h .* ρ))
    nodes = zeros(T,count+1)
    nodes[end] = one(T)
    j = 1
    for i in 1:count-1
        z = cdf[end]*(T(i)/T(count))
        while j < M && cdf[j+1] < z
            j += 1
        end
        nodes[i+1] = seg.mesh.nodes[j]+(z-cdf[j])/ρ[j]
    end
    widths = diff(nodes)
    for i in 2:count
        widths[i] = min(widths[i],3widths[i-1])
    end
    for i in count-1:-1:1
        widths[i] = min(widths[i],3widths[i+1])
    end
    nodes[2:end] .= cumsum(widths)
    nodes ./= nodes[end]
    mesh = CollocationMesh(nodes,m)
    segment = resample_segment(seg,mesh)
    return (; mesh,segment,error_estimate=est.max_error,interval_errors=est.interval_errors)
end


function _col_on_grid(guess,disc)
    mesh = disc.mesh
    if guess.mesh.degree == mesh.degree && guess.mesh.nodes == mesh.nodes &&
       guess.base_nodes === disc.base_nodes && eltype(guess.values) === eltype(mesh.nodes)
        return guess
    end
    return resample_segment(guess,mesh;base_nodes=disc.base_nodes)
end

function _col_pack(prob,seg)
    state_dimension(seg) == prob.state_dim || throw(DimensionMismatch("Wrong guess dimension."))
    aux = _col_aux_values(prob,seg.aux_params,eltype(seg.values))
    return pack_segment(seg.values,seg.period,aux;free_period=prob.free_period)
end

function _col_metric(prob,disc)
    w = segment_l2_weights(disc.mesh;base_nodes=disc.base_nodes)
    return WeightedMetric(vcat(repeat(w;inner=prob.state_dim),ones(eltype(w),_col_extra(prob))))
end

"""
    build_zero_problem(prob, disc::CollocationDiscretization;
                       guess=nothing, phase_condition=nothing, metric=nothing)

Construct a WaveContinuation zero problem for pseudo-arclength or Taylor
continuation following [Dankowicz and Schilder (2013)](@cite:Dankowicz2013),
Chapters 7–8. The default metric weights each component by the lumped
unit-time mass and gives scalar unknowns unit weight. Provide a segment,
nodal matrix or packed initial vector for automatic phase selection.
Without a guess the first evaluation sets the reference for this problem.
Monitor functions receive the packed vector and parameter. Field and
constraint callbacks must support scalar jet arithmetic for ANM.

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> z = build_zero_problem(b,CollocationDiscretization(2,2));

julia> z.metric isa WeightedMetric && length(z.metric.state_weights) == 5
true
```
"""
function build_zero_problem(prob::_CollocationProblem,disc::CollocationDiscretization;
                            guess=nothing,phase_condition=nothing,metric=nothing)
    vals = if guess isa OrbitSegment
        _col_on_grid(guess,disc).values
    elseif guess isa AbstractVector
        first(_col_unpack(prob,disc,guess))
    else
        guess
    end
    pc = _col_phase(prob,disc,vals,phase_condition)
    template = Ref{Union{Nothing,AbstractPhaseCondition}}(pc)
    function reference(x)
        if template[] isa AutoIntegralPhaseCondition
            v = first(_col_unpack(prob,disc,x))
            template[] = _col_phase(prob,disc,v,template[])
        end
        return template[]
    end
    # WaveContinuation appends its own fixed monitor rows once. Unfolding
    # acts inside each field evaluation, never on the packed residual.
    f = (x,p) -> _col_residual(prob,disc,x,p,reference(x),false)
    jac = (x,p) -> _col_jacobian(prob,disc,x,p,reference(x),false)
    mons = copy(prob.monitors)
    for i in 1:_col_unfold(prob)
        offset = _col_unfold(prob)-i
        push!(mons,MonitorFunction(prob.unfolding.names[i],(x,p) -> x[end-offset]))
    end
    return ZeroProblem(f;jacobian=jac,parameter_name=prob.parameter_name,monitors=mons,
                       metric=isnothing(metric) ? _col_metric(prob,disc) : metric)
end

function _col_segment(prob,disc,x,p,residual,converged,metadata)
    vals,period,aux = _col_unpack(prob,disc,x)
    seg = OrbitSegment(disc.mesh,vals,period,p;base_nodes=disc.base_nodes,
                       aux_params=aux,residual_norm=residual,converged,metadata)
    err = estimate_mesh_error(seg).max_error
    return OrbitSegment(seg.mesh,seg.base_nodes,seg.values,seg.period,seg.parameter,
                        seg.aux_params,seg.residual_norm,err,converged,metadata)
end

_col_solution(::OrbitBVPProblem,seg,compute) = seg
function _col_solution(prob::PeriodicOrbitProblem,seg::OrbitSegment{T},compute) where {T}
    μ = compute ? floquet_multipliers(prob,seg) : Complex{T}[]
    return PeriodicOrbit(seg,μ,seg.aux_params)
end

function _col_newton(prob,disc,guess,p,pc,maxiter,tol,adaptations)
    x = _col_pack(prob,guess)
    all(isfinite,x) || throw(ArgumentError("The initial orbit must be finite."))
    T = eltype(x)
    r = T(p)
    F(y) = collocation_residual(prob,disc,y,r;phase_condition=pc)
    f = F(x)
    length(f) == length(x) || throw(DimensionMismatch(
        "Got $(length(f)) equations for $(length(x)) unknowns. Check the scalar constraints."))
    atol = isnothing(tol) ? T(64)*eps(T)*max(one(T),maximum(abs,guess.values)) : T(tol)
    err = norm(f,Inf)
    it = 0
    while err > atol && isfinite(err) && it < maxiter
        δ = solve_collocation_linear(prob,disc,x,r,-f;phase_condition=pc)
        it += 1
        α = one(T)
        accepted = false
        for _ in 1:24
            y = x .+ α .* δ
            if all(isfinite,y) && (!prob.free_period || y[length(guess.values)+1] > 0)
                g = F(y)
                next = norm(g,Inf)
                if next < err
                    x,f,err = y,g,next
                    accepted = true
                    break
                end
            end
            α /= 2
        end
        accepted || break
    end
    md = merge(guess.metadata,(; iterations=it, mesh_adaptations=adaptations))
    return _col_segment(prob,disc,x,r,err,isfinite(err) && err <= atol,md)
end

# Interpolate both samples of a user-specified fixed phase reference. The
# reference may have been supplied at base nodes or at Gauss nodes.
function _col_transfer_phase(pc,disc,new_disc)
    pc isa IntegralPhaseCondition || return pc
    mesh, newmesh = disc.mesh,new_disc.mesh
    old, new = _col_ops(disc), _col_ops(new_disc)
    T = eltype(mesh.nodes)
    nodal = size(pc.reference,2) == n_base_nodes(mesh)
    src = nodal ? old.sigma : old.c
    v = zeros(T,size(pc.reference,1),n_base_nodes(newmesh)-1)
    w = similar(v)
    for j in 1:n_intervals(newmesh), k in 1:newmesh.degree
        τ = newmesh.nodes[j] + new.c[k]*(newmesh.nodes[j+1]-newmesh.nodes[j])
        i = _locate_interval(mesh,τ)
        z = (τ-mesh.nodes[i])/(mesh.nodes[i+1]-mesh.nodes[i])
        c = vec(lagrange_eval_matrix(src,T[z]))
        cols = (i-1)*mesh.degree .+ (1:length(src))
        l = (j-1)*newmesh.degree+k
        v[:,l] .= pc.reference[:,cols]*c
        w[:,l] .= pc.reference_derivative[:,cols]*c
    end
    return IntegralPhaseCondition(v,w)
end

"""
    solve_orbit(prob, guess::OrbitSegment, p; disc=nothing, phase_condition=nothing,
        adapt=false, adapt_tol=1e-8, max_adapt=5, maxiter=25, tol=nothing)

Correct a segment by damped Newton iteration at fixed p, following
[Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b), Chapters 8–9.
The absolute residual tolerance applies to the scaled collocation rows.
With adaptation, solve again after each redistribution until the mesh
indicator reaches `adapt_tol` or the adaptation budget is exhausted.

Return an `OrbitSegment` for a boundary value problem or a `PeriodicOrbit`
for periodic closure. The segment's `converged` flag concerns the nonlinear
solve. Inspect `mesh_error` separately. Singular linear systems raise an
exception. Use `floquet_multipliers` for stability after convergence.

```jldoctest
julia> using WaveOrbits

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> g = OrbitSegment(CollocationMesh(3,2),zeros(1,7),1.,0.);

julia> s = solve_orbit(b,g,2.);

julia> s.converged && s.values[1,end] ≈ 2
true
```
"""
function solve_orbit(prob::_CollocationProblem,guess::OrbitSegment,p::Real;
                     disc=nothing,phase_condition=nothing,adapt::Bool=false,
                     adapt_tol::Real=1e-8,max_adapt::Integer=5,maxiter::Integer=25,tol=nothing)
    _check_finite_real("p",p)
    _check_positive_int("maxiter",maxiter;min_val=0)
    _check_positive_int("max_adapt",max_adapt;min_val=0)
    _check_positive_real("adapt_tol",adapt_tol)
    isnothing(tol) || _check_positive_real("tol",tol)
    d = isnothing(disc) ? CollocationDiscretization(guess.mesh;base_nodes=guess.base_nodes) : disc
    seg = _col_on_grid(guess,d)
    pc = _col_phase(prob,d,nothing,phase_condition)
    for i in 0:max_adapt
        ref = _col_phase(prob,d,seg.values,pc)
        seg = _col_newton(prob,d,seg,p,ref,maxiter,tol,i)
        (!adapt || !seg.converged || i == max_adapt || seg.mesh_error <= adapt_tol) && break
        moved = adapt_mesh(seg;tol=adapt_tol)
        next = CollocationDiscretization(moved.mesh,d.base_nodes,d.linear_solver)
        pc = _col_transfer_phase(pc,d,next)
        d,seg = next,moved.segment
    end
    return _col_solution(prob,seg,false)
end


# WaveContinuation works on a fixed set of equations per call. Restart
# only at a completed step (PALC) or completed arc (ANM), carrying the
# tangent orientation across mesh and phase changes.
_col_steps(m::PALC) = m.max_steps
_col_steps(m::ANM) = m.max_arcs
_col_options(m) = NamedTuple{fieldnames(typeof(m))}(ntuple(i -> getfield(m,i),fieldcount(typeof(m))))
_col_chunk(m::ANM,n,s) = ANM(;_col_options(m)...,max_arcs=n)
_col_chunk(m::PALC,n,s) = PALC(;_col_options(m)...,max_steps=n,max_arclength=m.max_arclength-s)

function _col_shift_point(pt,i,s)
    return typeof(pt)(pt.state,pt.parameter,pt.tangent_state,pt.tangent_param,
                      pt.arclength+s,pt.monitors,pt.residual_norm,pt.plane_residual,
                      pt.step_size,pt.newton_iters,pt.linear_residual,pt.condition_estimate,
                      pt.precision_verdict,pt.event,pt.index+i,pt.valid)
end

function _col_join_branch(previous,b,method)
    if isnothing(previous)
        pts, events, arcs = copy(b.points),copy(b.specials),copy(b.arcs)
        nf,ns,nr = 0,0,0
    else
        pts,events,arcs = previous.points,previous.specials,previous.arcs
        nf,ns,nr = previous.factorizations,previous.linear_solves,previous.residual_evals
        i,s = length(pts)-1,last(pts).arclength
        for pt in Iterators.drop(b.points,1)
            push!(pts,_col_shift_point(pt,i,s))
        end
        for sp in b.specials
            push!(events,typeof(sp)(sp.kind,_col_shift_point(sp.point,i,s),sp.bracket .+ i,
                                    sp.residual,sp.converged,sp.label,sp.diagnostics))
        end
        append!(arcs,b.arcs)
    end
    md = merge(b.metadata,(;arclength=isempty(pts) ? b.metadata.arclength : last(pts).arclength))
    return WaveBranch(pts,events,arcs,method,b.status,b.parameter_name,nf+b.factorizations,
                      ns+b.linear_solves,nr+b.residual_evals,md)
end

function _col_transfer_tangent(seg,new_disc,pt)
    n = length(seg.values)
    v = reshape(pt.tangent_state[1:n],size(seg.values))
    field = OrbitSegment(seg.mesh,v,seg.period,seg.parameter;base_nodes=seg.base_nodes)
    mapped = _col_on_grid(field,new_disc)
    return (vcat(vec(mapped.values),pt.tangent_state[n+1:end]),pt.tangent_param)
end

"""
    continue_orbit(prob, guess::OrbitSegment, p0, method; disc=nothing,
        adapt_every=0, adapt_tol=1e-8, update_phase=true, compute_floquet=false)

Trace a family with WaveContinuation's PALC or native Taylor ANM. Return
an `OrbitBranch` containing the underlying branch and one solution per
stored point. Automatic phase updates occur between accepted steps or
arcs as in [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Section 8.2.
A positive `adapt_every` checks the mesh at that interval between steps
or arcs and redistributes the same number of intervals if the error
indicator exceeds `adapt_tol`, following [Doedel and Oldeman (2012)](@cite:Doedel2012).
Each restart preserves the tangent orientation. Inspect `branch.status`
for the stopping reason. Stability calculation is optional for periodic
orbits.

```jldoctest
julia> using WaveOrbits, WaveContinuation

julia> b = OrbitBVPProblem((u,p) -> [p]; state_dim=1, bc=(a,b,p) -> [a[1]]);

julia> g = OrbitSegment(CollocationMesh(2,2),zeros(1,5),1.,0.);

julia> br = continue_orbit(b,g,0.,PALC(;max_steps=2));

julia> length(br) == 3 && last(br).parameter > 0
true
```
"""
function continue_orbit(prob::_CollocationProblem,guess::OrbitSegment,p0::Real,
                        method::Union{PALC,ANM};disc=nothing,adapt_every::Integer=0,
                        adapt_tol::Real=1e-8,update_phase::Bool=true,compute_floquet::Bool=false)
    _check_positive_int("adapt_every",adapt_every;min_val=0)
    _check_positive_real("adapt_tol",adapt_tol)
    d = isnothing(disc) ? CollocationDiscretization(guess.mesh;base_nodes=guess.base_nodes) : disc
    seg = _col_on_grid(guess,d)
    T = eltype(seg.values)
    orbits = prob isa PeriodicOrbitProblem ? PeriodicOrbit{T}[] : OrbitSegment{T}[]
    auto = _col_phase(prob,d,nothing,nothing)
    update = update_phase && auto isa AutoIntegralPhaseCondition
    pc = _col_phase(prob,d,seg.values,auto)
    p, tangent, branch = T(p0),nothing,nothing
    total, done, changes = _col_steps(method),0,0
    while true
        n = total-done
        if adapt_every > 0
            n = min(n,adapt_every - done % adapt_every)
        end
        update && (n = min(1,n))
        s = isnothing(branch) ? zero(T) : branch.metadata.arclength
        part = n == total ? method : _col_chunk(method,n,s)
        zp = build_zero_problem(prob,d;phase_condition=pc)
        b = continue_branch(zp,_col_pack(prob,seg),p,part;tangent)
        for pt in Iterators.drop(b.points,isnothing(branch) ? 0 : 1)
            seg = _col_segment(prob,d,pt.state,pt.parameter,pt.residual_norm,pt.valid,
                               (;iterations=pt.newton_iters,mesh_adaptations=changes))
            push!(orbits,_col_solution(prob,seg,compute_floquet && pt.valid))
        end
        branch = _col_join_branch(branch,b,method)
        done += n
        (done >= total || !(b.status in (:max_steps,:max_arcs)) || isempty(b.points)) && break
        method isa PALC && branch.metadata.arclength >= method.max_arclength && break
        pt = last(b.points)
        p, tangent = pt.parameter,(pt.tangent_state,pt.tangent_param)
        if adapt_every > 0 && done % adapt_every == 0 && seg.mesh_error > adapt_tol
            moved = adapt_mesh(seg;min_intervals=1,max_intervals=n_intervals(seg.mesh))
            next = CollocationDiscretization(moved.mesh,d.base_nodes,d.linear_solver)
            tangent = _col_transfer_tangent(seg,next,pt)
            update || (pc = _col_transfer_phase(pc,d,next))
            d,seg = next,moved.segment
            changes += 1
            update && (pc = _col_phase(prob,d,seg.values,auto))
            seg = _col_newton(prob,d,seg,p,pc,25,nothing,changes)
            seg.converged || error("Newton correction after mesh redistribution failed.")
        end
        update && (pc = _col_phase(prob,d,seg.values,auto))
    end
    return OrbitBranch(branch,orbits,changes)
end


# Only state derivatives enter the variational equation. In particular
# computing stability does not require a parameter derivative or a phase.
function _col_transitions(prob,seg::OrbitSegment{T}) where {T}
    mesh, d = seg.mesh,prob.state_dim
    state_dimension(seg) == d || throw(DimensionMismatch("Wrong orbit dimension."))
    disc = CollocationDiscretization(mesh;base_nodes=seg.base_nodes)
    ops, n = _col_ops(disc),d*mesh.degree
    aux = _col_aux_values(prob,seg.aux_params,T)
    return map(1:n_intervals(mesh)) do j
        C = _col_block(prob,mesh,ops,seg.values,seg.period,seg.parameter,aux,j;state_only=true)
        S = lu(C[:,d+1:end]) \ (-C[:,1:d])
        S[n-d+1:n,:]
    end
end

"""
    monodromy_matrix(prob, seg::OrbitSegment)
    monodromy_matrix(prob::PeriodicOrbitProblem, po::PeriodicOrbit)

Return the discrete map for initial state perturbations after one orbit.
The interval transitions follow from the collocation Jacobian, as in
[Doedel and Oldeman (2012)](@cite:Doedel2012), Section 11.5. This routine
forms the product explicitly. Use `floquet_multipliers` when growth or
decay over a period makes that product ill-conditioned.

```jldoctest
julia> using WaveOrbits

julia> b = PeriodicOrbitProblem((u,p) -> [p*u[1]]; state_dim=1,free_period=false);

julia> g = OrbitSegment(CollocationMesh(3,2),zeros(1,7),1.,0.);

julia> monodromy_matrix(b,g)[1] ≈ 1
true
```
"""
function monodromy_matrix(prob::_CollocationProblem,seg::OrbitSegment{T}) where {T}
    d = prob.state_dim
    P = Matrix{T}(I,d,d)
    for A in _col_transitions(prob,seg)
        P = A*P
    end
    return P
end

monodromy_matrix(prob::PeriodicOrbitProblem, po::PeriodicOrbit) =
    monodromy_matrix(prob, po.segment)

# Split off powers of two before small projected quantities are combined.
# Keep the signed product of scalar factors even below the working range.
function _col_scaled_mul((value, power), x)
    m, k = frexp(x)
    v, j = frexp(value*m)
    return v, power+k+j
end

function _col_scaled_add((a, k), (b, l))
    iszero(a) && return b, l
    iszero(b) && return a, k
    e = max(k,l)
    v, j = frexp(ldexp(a,k-e) + ldexp(b,l-e))
    return v, e+j
end

function _col_scaled_product(xs,init)
    value = frexp(init)
    for x in xs
        value = _col_scaled_mul(value,x)
    end
    return value
end

function _col_normalize!(A::AbstractMatrix{T}) where {T}
    e = last(frexp(maximum(abs,A)))
    if e > 0
        # Keep every nonzero input to QR in range. Even one transition
        # can contain both a very large and a very small diagonal entry.
        emin = exponent(floatmin(T))
        for x in A
            iszero(x) && continue
            e = min(e, max(0,exponent(x)-emin))
        end
    end
    A .= ldexp.(A,-e)
    return e
end

# Transform H on the left, propagate the basis change around the chain of
# upper triangular factors and close the cycle on the right of H.
function _col_cycle!(H,tri,idx,Q)
    H[idx,:] .= transpose(Q)*H[idx,:]
    for R in tri
        R[:,idx] .= R[:,idx]*Q
        Q,U = _generic_qr(R[idx,idx])
        R[idx,:] .= transpose(Q)*R[idx,:]
        R[idx,idx] .= U
    end
    H[:,idx] .= H[:,idx]*Q
    return nothing
end

function _col_reflector(v::AbstractVector{T}) where {T}
    m = length(v)
    A = Matrix{T}(I,m,m)
    A[:,1] .= v
    return first(_generic_qr(A))
end

# Only the two columns of a diagonal block are needed for a shift or for
# reading a conjugate pair. The third component supplies the initial bulge.
function _col_projection(H::Matrix{T},tri,i,third=false) where {T}
    # The cyclic QR factors are upper triangular. Store each entry of
    # [a b; 0 d] with its own binary exponent until the cycle closes.
    # Sharing a scale here would discard d during long stretches of
    # expansion along a, even when later factors invert that expansion.
    a = d = frexp(one(T))
    b = frexp(zero(T))
    for R in tri
        b = _col_scaled_add(_col_scaled_mul(b,R[i,i]), _col_scaled_mul(d,R[i,i+1]))
        a = _col_scaled_mul(a,R[i,i])
        d = _col_scaled_mul(d,R[i+1,i+1])
    end
    entries = Matrix{Tuple{T,Int}}(undef,2+Int(third),2)
    for j in axes(entries,1)
        x, y = H[i+j-1,i], H[i+j-1,i+1]
        entries[j,1] = _col_scaled_mul(a,x)
        entries[j,2] = _col_scaled_add(_col_scaled_mul(b,x), _col_scaled_mul(d,y))
    end
    # Balance the off-diagonal exponents by a diagonal similarity when
    # only eigenvalues are needed. A bulge must retain its original basis.
    if !third
        x, k = entries[1,2]
        y, l = entries[2,1]
        if !iszero(x) && !iszero(y)
            shift = fld(k-l,2)
            entries[1,2] = (x,k-shift)
            entries[2,1] = (y,l+shift)
        end
    end
    e = maximum((k for (v,k) in entries if !iszero(v));init=typemin(Int))
    e == typemin(Int) && (e = 0)
    B = map(entries) do (v,k)
        iszero(v) ? v : ldexp(v,k-e)
    end
    return B,e
end

_col_det2(A) = A[1,1]*A[2,2]-A[1,2]*A[2,1]

function _col_double_shift(H::Matrix{T},tri,lo,hi,iter) where {T}
    F,f = _col_projection(H,tri,lo,true)
    G,g = _col_projection(H,tri,hi-1)
    # Scale the two projected blocks by the same power of two.
    e = max(f,g)
    F .= ldexp.(F,f-e)
    G .= ldexp.(G,g-e)
    tr,det = G[1,1]+G[2,2],_col_det2(G)
    if iter % 16 == 0
        σ = F[1,1]+abs(F[2,1])
        tr,det = 2σ,σ^2
    end
    return T[F[1,1]*(F[1,1]-tr)+F[1,2]*F[2,1]+det,
             F[2,1]*(F[1,1]+F[2,2]-tr), F[2,1]*F[3,2]]
end

function _col_extract_pair!(out,H::Matrix{T},tri,i,scale) where {T}
    B,k = _col_projection(H,tri,i)
    center = (B[1,1]+B[2,2])/2
    disc = ((B[1,1]-B[2,2])/2)^2+B[1,2]*B[2,1]
    if disc < 0
        pair = _generic_real_schur(B).values
        for λ in pair
            push!(out,Complex{T}(ldexp(real(λ),scale+k),ldexp(imag(λ),scale+k)))
        end
    else
        # Recover the small root from the independently scaled determinant,
        # preserving a decaying mode even when the projected block lost it.
        λ = center + copysign(sqrt(disc),center)
        idx = i:i+1
        det, power = _col_scaled_product((R[j,j] for R in tri for j in idx),
                                         _col_det2(H[idx,idx]))
        push!(out,ldexp(λ,scale+k))
        push!(out,iszero(λ) ? zero(T) : ldexp(det/λ,scale+power-k))
    end
end

# Periodic QR in Hessenberg-triangular form. No full orbit product enters
# the iteration. Restricting the moving transformations to two or three
# coordinates keeps every triangular factor triangular after each chase.
function _col_periodic_qr(factors::Vector{Matrix{T}}) where {T}
    n = size(first(factors),1)
    Q = Matrix{T}(I,n,n)
    tri = Matrix{T}[]
    scale = 0
    for j in 1:length(factors)-1
        A = copy(factors[j])
        scale += _col_normalize!(A)
        Q,R = _generic_qr(A*Q)
        push!(tri,R)
    end
    H = copy(last(factors))
    scale += _col_normalize!(H)
    H = H*Q
    for k in 1:n-2
        idx = k+1:n
        _col_cycle!(H,tri,idx,_col_reflector(H[idx,k]))
        H[k+2:n,k] .= zero(T)
    end
    out = Complex{T}[]
    hi, iter = n,0
    while hi > 0
        lo = hi
        while lo > 1
            size_diag = abs(H[lo-1,lo-1])+abs(H[lo,lo])
            if abs(H[lo,lo-1]) <= 8eps(T)*size_diag
                H[lo,lo-1] = zero(T)
                break
            end
            lo -= 1
        end
        if lo == hi
            x,k = _col_scaled_product((R[hi,hi] for R in tri),H[hi,hi])
            push!(out,ldexp(x,scale+k))
            hi -= 1
            iter = 0
        elseif hi == lo+1
            _col_extract_pair!(out,H,tri,lo,scale)
            hi -= 2
            iter = 0
        else
            iter += 1
            iter <= 100n || error("Periodic QR failed to isolate a real or conjugate block.")
            start = _col_double_shift(H,tri,lo,hi,iter)
            for j in lo:hi-1
                idx = j:min(j+2,hi)
                v = j == lo ? start : H[idx,j-1]
                _col_cycle!(H,tri,idx,_col_reflector(v))
                j == lo || (H[j+1:last(idx),j-1] .= zero(T))
            end
        end
    end
    return out
end

"""
    floquet_multipliers(prob, seg::OrbitSegment; method=:periodic_qr)
    floquet_multipliers(prob::PeriodicOrbitProblem, po::PeriodicOrbit; method=:periodic_qr)

Return the discrete Floquet multipliers as a `Vector{Complex{T}}` for a
segment of precision `T`. The order follows block deflation for
`:periodic_qr` and the real Schur decomposition for `:monodromy`.
Neither method sorts by magnitude or reserves a position for a unit
multiplier. Conjugate pairs occupy adjacent entries.
Following [Doedel and Oldeman (2012)](@cite:Doedel2012), Section 11.5,
extract the linearized interval maps from the collocation equations.
The default uses cyclic orthogonal transformations as described by
[Watkins (2005)](@cite:Watkins2005). Only scaled one- and two-dimensional
diagonal blocks are needed to recover eigenvalues. An autonomous orbit's
unit multiplier is a numerical check and is never imposed. Choose
`:monodromy` to check a well-conditioned example by explicit multiplication.

```jldoctest
julia> using WaveOrbits

julia> b = PeriodicOrbitProblem((u,p) -> [p*u[1]]; state_dim=1,free_period=false);

julia> g = OrbitSegment(CollocationMesh(8,3),zeros(1,25),1.,-1.);

julia> only(floquet_multipliers(b,g)) ≈ exp(-1)
true
```
"""
function floquet_multipliers(prob::_CollocationProblem,seg::OrbitSegment;method::Symbol=:periodic_qr)
    method === :periodic_qr && return _col_periodic_qr(_col_transitions(prob,seg))
    method === :monodromy && return _generic_real_schur(monodromy_matrix(prob,seg)).values
    throw(ArgumentError("Choose :periodic_qr or :monodromy."))
end

floquet_multipliers(prob::PeriodicOrbitProblem, po::PeriodicOrbit; kwargs...) =
    floquet_multipliers(prob, po.segment; kwargs...)
