# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export asymptotic_eigenspace, continue_schur_basis,
       ReversibleSymmetry, fixed_subspace_basis, anti_fixed_subspace_basis,
       HomoclinicProblem, HeteroclinicProblem, build_zero_problem, solve_connecting_orbit,
       bounded_adjoint_solution, homoclinic_test_functions,
       LinMultiPulseProblem, lin_gap_problem, switch_multipulse

"""
    asymptotic_eigenspace(A::AbstractMatrix; threshold = 0)

Split the real linearization at an equilibrium into outgoing and incoming
invariant subspaces. The columns of `unstable_basis` and `stable_basis` are
orthonormal within each space. The last columns of the two independently
ordered Schur matrices give `L_s` and `L_u`. Their transposes impose the left
and right endpoint conditions of [Beyn (1990)](@cite:BEYN1990), also given
by [Champneys and Sandstede (2007)](@cite:Champneys2007), equation (5). Modes with `|Re μ| ⩽ threshold` belong to neither selected
space and are excluded from both tails. Rates are in inverse physical time.

```jldoctest
julia> using WaveOrbits

julia> e = asymptotic_eigenspace([1.0 3; 0 -2]);

julia> (e.n_unstable, e.n_stable, size(e.L_s))
(1, 1, (2, 1))
```
"""
function asymptotic_eigenspace(A::AbstractMatrix{<:Real}; threshold = 0)
    d = size(A, 1)
    d > 0 && size(A, 2) == d || throw(DimensionMismatch("Give a nonempty square linearization."))
    all(isfinite, A) || throw(ArgumentError("The linearization must be finite."))
    _check_finite_real("threshold", threshold) >= 0 ||
        throw(ArgumentError("The threshold must be nonnegative."))
    B = float.(A)
    U = _order_real_schur(B, μ -> real(μ) > threshold)
    S = _order_real_schur(B, μ -> real(μ) < -threshold)
    nu, ns = U.n_selected, S.n_selected
    return (; unstable_basis = U.Z[:, 1:nu], stable_basis = S.Z[:, 1:ns],
            eigvals = U.values, unstable_eigvals = U.values[1:nu],
            stable_eigvals = S.values[1:ns], n_unstable = nu, n_stable = ns,
            L_s = U.Z[:, nu+1:end], L_u = S.Z[:, ns+1:end])
end

"""
    continue_schur_basis(A, Q_prev; kind = :unstable, threshold = 0)

Align the ordered `:stable` or `:unstable` Schur frame to the preceding
orthonormal frame. Orthogonal Procrustes alignment removes arbitrary signs
and rotations from the projection conditions. For smooth invariant spaces
in HomCont see [Champneys, Kuznetsov and Sandstede (1996)](@cite:CHAMPNEYS1996),
Section 3.2. The generic precision
path uses the polar factor of the small overlap matrix. A change of
dimension or a singular overlap requires a new starting frame.

```jldoctest
julia> using WaveOrbits

julia> q = reshape([-1.0, 0.0], 2, 1);

julia> continue_schur_basis([2.0 1; 0 -1], q) ≈ q
true
```
"""
function continue_schur_basis(A::AbstractMatrix, Q_prev::AbstractMatrix;
                              kind = :unstable, threshold = 0)
    kind in (:stable, :unstable) || throw(ArgumentError("Choose :stable or :unstable."))
    e = asymptotic_eigenspace(A; threshold)
    Q = kind === :stable ? e.stable_basis : e.unstable_basis
    size(Q) == size(Q_prev) || throw(DimensionMismatch("The selected invariant space changed size."))
    isempty(Q) && return Q
    T = eltype(Q)
    C = transpose(Q) * Matrix{T}(Q_prev)
    if T === Float32 || T === Float64
        F = svd(C)
        minimum(F.S) > eps(T) || throw(ArgumentError("The frames have singular overlap."))
        return Q * (F.U * F.Vt)
    end
    # Newton's polar iteration acts only on the overlap, never on the large system.
    for _ in 1:(precision(T) + 8)
        F = lu(C; check = false)
        issuccess(F) || throw(ArgumentError("The frames have singular overlap."))
        R = (C + transpose(F \ Matrix{T}(I, size(C)...))) / T(2)
        norm(R - C) <= 8eps(T) * norm(R) && return Q * R
        C = R
    end
    throw(ArgumentError("The polar alignment did not converge. Reduce the parameter step."))
end

"""
    ReversibleSymmetry(involution; name = :R1)

Describe a linear time reversal `R`, checking `R² ≈ I`. The vector field
must satisfy `f(Ru,p) = −R f(u,p)`. The fixed plane selects a symmetric
orbit as in [Champneys (1998)](@cite:Champneys1998) and the two reversals of
[Doedel and Oldeman (2012)](@cite:Doedel2012), Chapter 26. For oblique
involutions the normal space is the negative eigenspace of the transpose.

```jldoctest
julia> using WaveOrbits

julia> rev = ReversibleSymmetry([1 0; 0 -1]);

julia> rev.name
:R1
```
"""
struct ReversibleSymmetry{T<:AbstractFloat}
    involution::Matrix{T}
    name::Symbol
    fixed::Matrix{T}
    anti_fixed::Matrix{T}
    normals::Matrix{T}
end

function ReversibleSymmetry(involution::AbstractMatrix{<:Real}; name::Symbol = :R1)
    R = Matrix{float(eltype(involution))}(involution)
    d = size(R, 1)
    d > 0 && size(R, 2) == d || throw(DimensionMismatch("Give a nonempty square involution."))
    all(isfinite, R) && R * R ≈ Matrix{eltype(R)}(I, d, d) ||
        throw(ArgumentError("The involution must square to the identity."))
    e = asymptotic_eigenspace(R)
    return ReversibleSymmetry(R, name, e.unstable_basis, e.stable_basis, e.L_s)
end

"""
    fixed_subspace_basis(rev::ReversibleSymmetry)

Return orthonormal columns spanning `ker(R − I)`, the section of symmetry
in [Champneys (1998)](@cite:Champneys1998).

```jldoctest
julia> using WaveOrbits

julia> size(fixed_subspace_basis(ReversibleSymmetry([1 0; 0 -1])))
(2, 1)
```
"""
fixed_subspace_basis(rev::ReversibleSymmetry) = copy(rev.fixed)

"""
    anti_fixed_subspace_basis(rev::ReversibleSymmetry)

Return orthonormal columns spanning the normal space of `Fix(R)`, namely
`ker(Rᵀ + I)`. For this basis `Q`, the condition `Qᵀu = 0` selects the fixed
plane even for oblique involutions. For the orthogonal reversals of
[Doedel and Oldeman (2012)](@cite:Doedel2012), Chapter 26, these normals
also span `ker(R + I)`.

```jldoctest
julia> using WaveOrbits

julia> rev = ReversibleSymmetry([1 3; 0 -1]);

julia> iszero(transpose(anti_fixed_subspace_basis(rev)) * fixed_subspace_basis(rev))
true
```
"""
anti_fixed_subspace_basis(rev::ReversibleSymmetry) = copy(rev.normals)

"""
    HomoclinicProblem(rhs; state_dim, jacobian = nothing, param_jacobian = nothing,
        equilibrium = nothing, solve_equilibrium = false, half_length = 10.0,
        free_half_length = false, phase_condition = AutoIntegralPhaseCondition(),
        reversibility = nothing, unfolding = nothing, parameter_name = :p,
        monitors = MonitorFunction[], eq_tol = nothing, threshold = nothing)

Seek an orbit of `u′ = rhs(u,p)` returning to one hyperbolic equilibrium.
Supply a vector, a function of `p`, or omit it for the origin. Optional
callbacks give the state matrix and parameter column at `(u,p)`.
The physical interval is `[−T,T]`, where `T = half_length`. With a reversal
it is `[0,T]` and the fixed plane replaces the left projection and phase
condition [Champneys and Sandstede (2007)](@cite:Champneys2007).
A full Hamiltonian problem can use a single gradient in
`WaveContinuation.HamiltonianUnfolding` following
[Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003).
Set `solve_equilibrium` to solve for the equilibrium together with the orbit.
Prescribed equilibria must have vector field and reversal defects of infinity
norm at most `eq_tol`, by default `sqrt(eps(T)) * max(1, norm(q, Inf))` for
equilibrium `q` in working precision `T`. The projection requires every
absolute real part to exceed `threshold`, by default `sqrt(eps(T)) * norm(A)`
for the equilibrium Jacobian `A`. Set a smaller threshold for a known weak saddle.

```jldoctest
julia> using WaveOrbits

julia> h = HomoclinicProblem((u,p) -> [u[2], p*u[1] - u[1]^2]; state_dim = 2);

julia> state_dimension(h)
2
```
"""
struct HomoclinicProblem{F,J,K,E,T,C,R,U,V,H} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    jacobian::J
    param_jacobian::K
    equilibrium::E
    solve_equilibrium::Bool
    half_length::T
    free_half_length::Bool
    phase_condition::C
    reversibility::R
    unfolding::U
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    eq_tol::V
    threshold::H
end

function HomoclinicProblem(rhs; state_dim::Integer, jacobian = nothing,
        param_jacobian = nothing, equilibrium = nothing, solve_equilibrium::Bool = false,
        half_length::Real = 10.0, free_half_length::Bool = false,
        phase_condition::AbstractPhaseCondition = AutoIntegralPhaseCondition(),
        reversibility::Union{Nothing,ReversibleSymmetry} = nothing,
        unfolding::Union{Nothing,HamiltonianUnfolding} = nothing,
        parameter_name::Symbol = :p, monitors = MonitorFunction[],
        eq_tol = nothing, threshold = nothing)
    d = _check_positive_int("state_dim", state_dim)
    _check_positive_real("half_length", half_length)
    _ho_check_equilibrium(equilibrium, d)
    if !isnothing(reversibility)
        size(reversibility.involution, 1) == d ||
            throw(DimensionMismatch("Reversal and state dimensions differ."))
        isnothing(unfolding) || throw(ArgumentError("Use the reversal or a full unfolding separately."))
    end
    !isnothing(unfolding) && length(unfolding.gradients) != 1 &&
        throw(ArgumentError("Give one Hamiltonian gradient for the full connection."))
    return HomoclinicProblem(rhs, d, jacobian, param_jacobian, equilibrium,
        solve_equilibrium, float(half_length), free_half_length, phase_condition,
        reversibility, unfolding, parameter_name, MonitorFunction[monitors...],
        _ho_tolerance("eq_tol", eq_tol), _ho_tolerance("threshold", threshold))
end

"""
    HeteroclinicProblem(rhs; state_dim, jacobian = nothing, param_jacobian = nothing,
        u_minus = nothing, u_plus = nothing, solve_equilibria = false,
        half_length = 10.0, free_half_length = false,
        phase_condition = AutoIntegralPhaseCondition(), parameter_name = :p,
        monitors = MonitorFunction[], eq_tol = nothing, threshold = nothing)

Connect `u_minus` to `u_plus` in physical time `2 * half_length` with the
two distinct projections of [Champneys and Sandstede (2007)](@cite:Champneys2007).
Equilibria may be vectors or functions of `p`. When solving for them, omitted
seeds are taken from the endpoints of the guess. The optional Jacobians
differentiate `rhs(u,p)` with respect to `u` and `p` respectively.
Both prescribed equilibria must satisfy the infinity norm tolerance `eq_tol`.
The hyperbolicity cutoff `threshold` and both defaults follow `HomoclinicProblem`.

```jldoctest
julia> using WaveOrbits

julia> front = HeteroclinicProblem((u,p) -> [u[1]*(1-u[1])]; state_dim = 1,
                                   u_minus = [0.0], u_plus = [1.0]);

julia> state_dimension(front)
1
```
"""
struct HeteroclinicProblem{F,J,K,E,G,T,C,V,H} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    jacobian::J
    param_jacobian::K
    u_minus::E
    u_plus::G
    solve_equilibria::Bool
    half_length::T
    free_half_length::Bool
    phase_condition::C
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    eq_tol::V
    threshold::H
end

function HeteroclinicProblem(rhs; state_dim::Integer, jacobian = nothing,
        param_jacobian = nothing, u_minus = nothing, u_plus = nothing,
        solve_equilibria::Bool = false, half_length::Real = 10.0, free_half_length::Bool = false,
        phase_condition::AbstractPhaseCondition = AutoIntegralPhaseCondition(),
        parameter_name::Symbol = :p, monitors = MonitorFunction[],
        eq_tol = nothing, threshold = nothing)
    d = _check_positive_int("state_dim", state_dim)
    _check_positive_real("half_length", half_length)
    _ho_check_equilibrium(u_minus, d)
    _ho_check_equilibrium(u_plus, d)
    return HeteroclinicProblem(rhs, d, jacobian, param_jacobian, u_minus, u_plus,
        solve_equilibria, float(half_length), free_half_length, phase_condition,
        parameter_name, MonitorFunction[monitors...],
        _ho_tolerance("eq_tol", eq_tol), _ho_tolerance("threshold", threshold))
end

const _Connection = Union{HomoclinicProblem,HeteroclinicProblem}
state_dimension(prob::_Connection) = prob.state_dim
_ho_rev(prob::HomoclinicProblem) = prob.reversibility
_ho_rev(::HeteroclinicProblem) = nothing
_ho_gradient(prob::HomoclinicProblem) = isnothing(prob.unfolding) ? nothing : only(prob.unfolding.gradients)
_ho_gradient(::HeteroclinicProblem) = nothing
_ho_neq(prob::HomoclinicProblem) = Int(prob.solve_equilibrium)
_ho_neq(prob::HeteroclinicProblem) = 2 * Int(prob.solve_equilibria)

function _ho_tolerance(name, x)
    isnothing(x) && return nothing
    x isa Real && _check_finite_real(name, x) >= 0 ||
        throw(ArgumentError("Give a finite nonnegative $name."))
    return x
end

function _ho_check_equilibrium(x, d)
    if x isa AbstractVector
        length(x) == d || throw(DimensionMismatch("The equilibrium must have $d components."))
        all(isfinite, x) || throw(ArgumentError("Give finite equilibrium coordinates."))
    end
end

function _ho_eq(x, d, p)
    isnothing(x) && return zeros(typeof(p), d)
    y = collect(typeof(p), x isa AbstractVector ? x : x(p))
    _ho_check_equilibrium(y, d)
    return y
end

_ho_step(x::T) where {T<:AbstractFloat} = cbrt(eps(T)) * max(one(T), abs(x))
_ho_step(x::ContinuationJet) = _ho_step(jet_coeff(x, 0))

function _ho_fd(f, u)
    A = similar(u, length(u), length(u))
    v = copy(u)
    for j in eachindex(u)
        h = _ho_step(u[j])
        v[j] = u[j] + h
        plus = collect(f(v))
        v[j] = u[j] - h
        A[:, j] .= (plus .- f(v)) ./ (2h)
        v[j] = u[j]
    end
    return A
end

function _ho_jac(prob, u, p)
    isnothing(prob.jacobian) && return _ho_fd(v -> prob.rhs(v, p), u)
    J = prob.jacobian(u, p)
    return Matrix{eltype(u)}(J isa Tuple ? first(J) : J)
end

function _ho_dp(prob, u, p)
    if !isnothing(prob.param_jacobian)
        return prob.param_jacobian(u, p)
    end
    h = _ho_step(p)
    return (collect(prob.rhs(u, p+h)) .- prob.rhs(u, p-h)) ./ (2h)
end

# Taylor continuation needs the derivatives of the boundary spaces, even at a
# collision *within* a selected cluster. In the fixed frame [L Q], the graph
# L + QX is invariant under Aᵀ iff C + DX − X(B + EX) = 0. Every positive
# degree uses the same Sylvester operator, with no eigenvector derivatives.
function _ho_lift(A::AbstractMatrix{ContinuationJet{T}}, L, Q) where {T}
    s, r = size(Q, 2), size(L, 2)
    kmax = maximum(x -> length(x.coeffs), A) - 1
    iszero(s*r*kmax) && return L
    B, E = transpose(L) * transpose(A) * L, transpose(L) * transpose(A) * Q
    C, D = transpose(Q) * transpose(A) * L, transpose(Q) * transpose(A) * Q
    K = zeros(T, s*r, s*r)
    for i in 1:s, j in 1:r
        k = i + (j-1)*s
        for l in 1:s
            K[k, l+(j-1)*s] += jet_coeff(D[i,l], 0)
        end
        for l in 1:r
            K[k, i+(l-1)*s] -= jet_coeff(B[l,j], 0)
        end
    end
    F = lu(K)
    X = [ContinuationJet(zero(T), kmax) for i in 1:s, j in 1:r]
    for k in 1:kmax
        defect = C + D * X - X * (B + E * X)
        xk = F \ (-vec(jet_coeff.(defect, k)))
        for i in eachindex(X)
            X[i].coeffs[k+1] = xk[i]
        end
    end
    return _ho_orthogonalize(L + Q * X)
end

# The positive square root fixes the signs of the projected reference columns
# for both real and series arguments. The reference is immutable during Newton.
function _ho_orthogonalize(V)
    for j in axes(V, 2)
        v = view(V, :, j)
        for i in 1:j-1
            q = view(V, :, i)
            v .-= sum(q .* v) .* q
        end
        s = sum(v .* v)
        jet_coeff(s, 0) > eps(_scalar_float_type(eltype(V))) ||
            throw(ArgumentError("The projection lost rank. Restart from a nearer reference orbit."))
        v ./= sqrt(s)
    end
    return V
end

function _ho_verify_equilibrium(prob, x, p)
    # Check the base point of an ANM expansion. Higher Taylor coefficients
    # describe how the equilibrium moves along the branch.
    q = jet_coeff.(x, 0)
    T = eltype(q)
    tol = isnothing(prob.eq_tol) ? sqrt(eps(T)) * max(one(T), norm(q, Inf)) : T(prob.eq_tol)
    f = prob.rhs(q, jet_coeff(p, 0))
    length(f) == length(q) || throw(DimensionMismatch("The vector field must have $(length(q)) components."))
    norm(f, Inf) <= tol ||
        throw(ArgumentError("The equilibrium has a vector field defect above $tol."))
    rev = _ho_rev(prob)
    if !isnothing(rev)
        norm(Matrix{T}(rev.involution) * q - q, Inf) <= tol ||
            throw(ArgumentError("The equilibrium must lie in the fixed space of the reversal."))
    end
    return nothing
end

_ho_threshold(A, threshold) = isnothing(threshold) ? sqrt(eps(eltype(A))) * norm(A) : threshold

function _ho_normal(A, ref, left, threshold)
    series = eltype(A) <: ContinuationJet
    B = series ? jet_coeff.(A, 0) : A
    δ = _ho_threshold(B, threshold)
    F = _order_real_schur(B, μ -> left ? real(μ) > δ : real(μ) < -δ)
    all(μ -> abs(real(μ)) > δ, F.values) ||
        throw(ArgumentError("A hyperbolic equilibrium is required for the endpoint projection."))
    k = F.n_selected
    L = F.Z[:, k+1:end]
    size(L) == size(ref) || throw(ArgumentError("The asymptotic index changed. Check hyperbolicity."))
    if series
        L = _ho_lift(A, L, F.Z[:, 1:k])
    end
    return _ho_orthogonalize(L * (transpose(L) * ref))
end

function _ho_split(prob, x, p; threshold = prob.threshold)
    _ho_neq(prob) == 0 && _ho_verify_equilibrium(prob, x, p)
    A = _ho_jac(prob, x, p)
    e = asymptotic_eigenspace(A; threshold = _ho_threshold(A, threshold))
    e.n_stable + e.n_unstable == length(x) ||
        throw(ArgumentError("A hyperbolic equilibrium is required for the endpoint projection."))
    return e
end

# Build only nonzero blocks of the collocation Jacobian. Column n+1 stores
# the parameter derivative for WaveContinuation. A residual-only evaluation
# also accepts ContinuationJet coefficients.
struct _ConnectionJacobian{T}
    rows::Vector{Int}
    cols::Vector{Int}
    data::Vector{T}
end
_ConnectionJacobian(::Type{T}) where {T} = _ConnectionJacobian(Int[], Int[], T[])
function _ho_add!(J::_ConnectionJacobian, i, j, a)
    if !iszero(a)
        push!(J.rows, i)
        push!(J.cols, j)
        push!(J.data, a)
    end
    return nothing
end
function _ho_block!(J, row, col, B)
    for j in axes(B, 2), i in axes(B, 1)
        _ho_add!(J, row+i, col+j, B[i,j])
    end
end
function _ho_columns(J, n)
    A = sparse(J.rows, J.cols, J.data, n, n+1)
    return A[:, 1:n], Vector(A[:, n+1])
end

function _ho_field(prob, u, p, λ, grad)
    f = prob.rhs(u, p)
    return isnothing(grad) ? f : f .+ λ .* grad(u, p)
end

# Use the local coordinate on each mesh interval. The differential equations
# are multiplied by the interval width, avoiding division by tiny time steps.
function _ho_stages!(res, J, prob, Y, p, period, λ, disc, ops, row, col,
                     time_col, λ_col, forcing)
    d, m = prob.state_dim, disc.mesh.degree
    grad = _ho_gradient(prob)
    for j in 1:n_intervals(disc.mesh)
        h = disc.mesh.nodes[j+1] - disc.mesh.nodes[j]
        idx = (j-1)*m
        block = view(Y, :, idx+1:idx+m+1)
        U, D = block * transpose(ops.L), block * transpose(ops.D)
        for k in 1:m
            r = row + (idx+k-1)*d
            u = U[:, k]
            f = _ho_field(prob, u, p, λ, grad)
            if !isnothing(forcing)
                f = f .+ λ .* view(forcing, :, idx+k)
            end
            res[r+1:r+d] .= view(D, :, k) .- (h * period) .* f
            isnothing(J) && continue
            A = _ho_jac(prob, u, p)
            b = _ho_dp(prob, u, p)
            if !isnothing(grad) && !iszero(λ)
                A .+= λ .* _ho_fd(v -> grad(v, p), u)
                δ = _ho_step(p)
                b = b .+ (λ/(2δ)) .* (grad(u, p+δ) .- grad(u, p-δ))
            end
            for l in 1:m+1
                c = col + (idx+l-1)*d
                scale = -h * period * ops.L[k,l]
                for a in 1:d, bcol in 1:d
                    v = scale * A[a,bcol]
                    _ho_add!(J, r+a, c+bcol, a == bcol ? v + ops.D[k,l] : v)
                end
            end
            g = isnothing(grad) ? (isnothing(forcing) ? nothing : view(forcing, :, idx+k)) : grad(u, p)
            for a in 1:d
                _ho_add!(J, r+a, length(res)+1, -h * period * b[a])
                time_col > 0 && _ho_add!(J, r+a, time_col, -h * f[a])
                λ_col > 0 && _ho_add!(J, r+a, λ_col, -h * period * g[a])
            end
        end
    end
    return nothing
end

# Integrate the adjoint subspaces from the two tails to a common interior
# node. QR after each interval prevents a faster mode from hiding a slower
# one. A particular solution for the scalar forcing α f is carried along
# and projected off the transported space at every step (chapter 11, (13)).
function _ho_transport(prob, seg::OrbitSegment{T}, Q, indices, forward, ops) where {T}
    d, m = prob.state_dim, seg.mesh.degree
    p = seg.parameter
    steps = NamedTuple[]
    y = zeros(T, d)
    enter = forward ? (1:d) : (d*m+1:d*(m+1))
    unknown = forward ? (d+1:d*(m+1)) : (1:d*m)
    leave = forward ? (d*(m-1)+1:d*m) : (1:d)
    for j in indices
        h = seg.period * (seg.mesh.nodes[j+1] - seg.mesh.nodes[j])
        cols = (j-1)*m+1:j*m+1
        U = view(seg.values, :, cols) * transpose(ops.L)
        A = zeros(T, d*m, d*(m+1))
        b = zeros(T, d*m)
        for k in 1:m
            rr = (k-1)*d+1:k*d
            B = transpose(_ho_jac(prob, U[:, k], p))
            b[rr] .= h .* prob.rhs(U[:, k], p)
            for l in 1:m+1
                cc = (l-1)*d+1:l*d
                A[rr, cc] .= (h * ops.L[k,l]) .* B
                for a in 1:d
                    A[rr[a], cc[a]] += ops.D[k,l]
                end
            end
        end
        P = A[:, enter]
        H = lu(A[:, unknown]) \ hcat(-P * Q, b - P * y)
        Q, R = _generic_qr(H[leave, 1:end-1])
        offset = transpose(Q) * H[leave, end]
        y = H[leave, end] - Q * offset
        push!(steps, (; j, R, H, offset))
    end
    return (; Q, y, steps, forward)
end

function _ho_adjoint_profile(prob, seg::OrbitSegment{T}, em, ep) where {T}
    M, m, d = n_intervals(seg.mesh), seg.mesh.degree, prob.state_dim
    ops = collocation_matrices(T, m; base_nodes = seg.base_nodes)
    # The two halves share a mesh node. The matching block stays of size d.
    mid = M ÷ 2
    left = _ho_transport(prob, seg, em.L_s, 1:mid, true, ops)
    right = _ho_transport(prob, seg, ep.L_u, M:-1:mid+1, false, ops)
    B = hcat(left.Q, -right.Q)
    size(B, 2) == d || throw(ArgumentError("The bounded adjoint requires equal asymptotic indices."))
    w = _generic_null_vector(B)
    G = [B left.y-right.y; transpose(w) zero(T)]
    a = lu(G) \ vcat(zeros(T, d), one(T))
    α = a[end]
    Ψ = zeros(T, size(seg.values))
    n = size(left.Q, 2)
    for (side, c) in ((left, a[1:n]), (right, a[n+1:d]))
        Ψ[:, mid*m+1] = side.Q * c + α * side.y
        for step in Iterators.reverse(side.steps)
            c = UpperTriangular(step.R) \ (c - α * step.offset)
            V = reshape(step.H * vcat(c, α), d, m)
            i = (step.j-1)*m
            if side.forward
                Ψ[:, i+2:i+m+1] = V
                step.j == 1 && (Ψ[:, 1] = em.L_s * c)
            else
                Ψ[:, i+1:i+m] = V
                step.j == M && (Ψ[:, end] = ep.L_u * c)
            end
        end
    end
    scale = sqrt(orbit_l2_dot(Ψ, Ψ, seg.mesh; base_nodes = seg.base_nodes))
    scale > 0 || throw(ArgumentError("The adjoint has zero norm."))
    Ψ[argmax(abs.(Ψ))] < 0 && (scale = -scale)
    return Ψ ./ scale, α / scale
end

_ho_period(prob, T) = T(prob.half_length) * (isnothing(_ho_rev(prob)) ? 2 : 1)

function _ho_prepare(prob, disc, guess::OrbitSegment, p::T, u_minus, u_plus) where {T}
    d = prob.state_dim
    state_dimension(guess) == d || throw(DimensionMismatch("The seed has the wrong state dimension."))
    s = if guess.mesh.nodes == disc.mesh.nodes && guess.mesh.degree == disc.mesh.degree &&
            guess.base_nodes === disc.base_nodes
        guess
    else
        resample_segment(guess, disc.mesh; base_nodes = disc.base_nodes)
    end
    all(isfinite, s.values) || throw(ArgumentError("Give a finite orbit seed."))
    rev = _ho_rev(prob)
    homo = prob isa HomoclinicProblem
    neq = _ho_neq(prob)
    minus = isnothing(u_minus) ? (homo ? prob.equilibrium : prob.u_minus) : u_minus
    plus = homo ? minus : (isnothing(u_plus) ? prob.u_plus : u_plus)
    if !homo && (isnothing(minus) || isnothing(plus))
        neq > 0 || throw(ArgumentError("Give both fixed equilibria or solve for them."))
        isnothing(minus) && (minus = s.values[:, 1])
        isnothing(plus) && (plus = s.values[:, end])
    end
    xm, xp = _ho_eq(minus, d, p), _ho_eq(plus, d, p)
    em = _ho_split(prob, xm, p)
    ep = homo ? em : _ho_split(prob, xp, p)
    refm = isnothing(rev) ? em.L_s : Matrix{T}(rev.normals)
    refp = ep.L_u
    nbc = size(refm, 2) + size(refp, 2)
    phase = if !isnothing(rev)
        nothing
    elseif prob.phase_condition isa AutoIntegralPhaseCondition
        build_integral_phase_condition(s.values, disc.mesh; base_nodes = disc.base_nodes)
    else
        prob.phase_condition
    end
    if phase isa IntegralPhaseCondition
        size(phase.reference, 1) == d && size(phase.reference, 2) in (size(s.values, 2)-1, size(s.values, 2)) ||
            throw(DimensionMismatch("The phase reference and discretization differ."))
    elseif phase isa PoincarePhaseCondition
        length(phase.point) == d || throw(DimensionMismatch("The section has the wrong dimension."))
    elseif phase isa FixedComponentPhaseCondition
        phase.component <= d || throw(DimensionMismatch("The fixed component exceeds the state dimension."))
    end
    phase_grad = isnothing(phase) ? nothing :
        _phase_condition_gradient(phase, T, d, disc.mesh, disc.base_nodes)
    ops = collocation_matrices(T, disc.mesh.degree; base_nodes = disc.base_nodes)
    period = prob.free_half_length ? T(s.period) : _ho_period(prob, T)
    grad = _ho_gradient(prob)
    excess = nbc + !isnothing(phase) - d - !isnothing(grad)
    # A generic full orbit has one scalar solvability condition. For a
    # prescribed parameter, retain that condition as an explicit defect.
    # An orbit is accepted only when the defect itself vanishes.
    forcing = nothing
    if excess == 1 && isnothing(rev) && isnothing(grad) && !prob.free_half_length
        ref = OrbitSegment(disc.mesh, T.(s.values), period, p; base_nodes = disc.base_nodes)
        ψ, _ = _ho_adjoint_profile(prob, ref, em, ep)
        forcing = similar(ψ, d, size(ψ, 2)-1)
        m = disc.mesh.degree
        for j in 1:n_intervals(disc.mesh)
            i = (j-1)*m
            forcing[:, i+1:i+m] = view(ψ, :, i+1:i+m+1) * transpose(ops.L)
        end
        excess -= 1
    end
    tail = nothing
    if prob.free_half_length
        if iszero(excess)
            tail = norm(s.values[:, end] - xp)
            tail > 0 || throw(ArgumentError("A free truncation time needs a nonzero reference tail."))
        else
            excess -= 1
        end
    end
    iszero(excess) || throw(ArgumentError("The endpoint indices and free scalars do not give a square system."))
    n = length(s.values)
    time_col = prob.free_half_length ? n+1 : 0
    hasλ = !isnothing(grad) || !isnothing(forcing)
    λ_col = hasλ ? n+prob.free_half_length+1 : 0
    aux = T[]
    hasλ && push!(aux, isempty(s.aux_params) ? zero(T) : first(s.aux_params))
    neq > 0 && append!(aux, xm)
    neq == 2 && append!(aux, xp)
    initial = pack_segment(T.(s.values), period, aux; free_period = prob.free_half_length)
    return (; prob, disc, ops, rev, minus, plus, refm, refp, phase, phase_grad, tail,
            forcing, period, time_col, λ_col, n, neq, initial)
end

function _ho_ends(data, eq, p)
    d = data.prob.state_dim
    xm = data.neq == 0 ? _ho_eq(data.minus, d, p) : eq[1:d]
    xp = data.prob isa HomoclinicProblem ? xm :
        (data.neq == 0 ? _ho_eq(data.plus, d, p) : eq[d+1:2d])
    return xm, xp
end

function _ho_boundary(data, x, y, eq, p; verify = true)
    prob = data.prob
    xm, xp = _ho_ends(data, eq, p)
    if verify && data.neq == 0
        _ho_verify_equilibrium(prob, xm, p)
        prob isa HeteroclinicProblem && _ho_verify_equilibrium(prob, xp, p)
    end
    rev = data.rev
    L = isnothing(rev) ? _ho_normal(_ho_jac(prob, xm, p), data.refm, true, prob.threshold) : data.refm
    R = _ho_normal(_ho_jac(prob, xp, p), data.refp, false, prob.threshold)
    r = vcat(transpose(L) * (isnothing(rev) ? x - xm : x), transpose(R) * (y - xp))
    if !isnothing(data.tail)
        push!(r, (sum(abs2, y - xp) - data.tail^2) / (2 * data.tail))
    end
    data.neq > 0 && append!(r, prob.rhs(xm, p))
    data.neq == 2 && append!(r, prob.rhs(xp, p))
    return r, L, R
end

function _ho_boundary!(res, J, data, z, p, x, y, i, n)
    d = data.prob.state_dim
    off = length(z) - data.neq*d
    eq = z[off+1:end]
    bc, L, R = _ho_boundary(data, x, y, eq, p)
    rows = i+1:i+length(bc)
    res[rows] = bc
    isnothing(J) && return nothing
    _ho_block!(J, i, 0, transpose(L))
    _ho_block!(J, i+size(L, 2), n-d, transpose(R))
    if !isnothing(data.tail)
        _, xp = _ho_ends(data, eq, p)
        _ho_block!(J, i+size(L, 2)+size(R, 2), n-d, transpose((y-xp)/data.tail))
    end
    # Only the small endpoint block is differenced. Recompute the aligned
    # spaces at each perturbation of the equilibria and parameter.
    for k in 1:length(eq)+1
        isparam = k > length(eq)
        h = _ho_step(isparam ? p : eq[k])
        function at(δ)
            v = copy(eq)
            isparam || (v[k] += δ)
            # A prescribed root at p need not be a root at the auxiliary FD probes.
            return first(_ho_boundary(data, x, y, v, isparam ? p+δ : p; verify = false))
        end
        _ho_block!(J, i, off+k-1, (at(h) - at(-h))/(2h))
    end
    return nothing
end

function _ho_system(data, z, p, linearize)
    prob, disc, n = data.prob, data.disc, data.n
    length(z) == length(data.initial) ||
        throw(DimensionMismatch("Expected $(length(data.initial)) packed connection entries, got $(length(z))."))
    d = prob.state_dim
    T = promote_type(eltype(z), typeof(p))
    period = iszero(data.time_col) ? data.period : z[data.time_col]
    λ = iszero(data.λ_col) ? zero(T) : z[data.λ_col]
    Y = reshape(view(z, 1:n), d, :)
    res = zeros(T, length(z))
    J = linearize ? _ConnectionJacobian(T) : nothing
    _ho_stages!(res, J, prob, Y, p, period, λ, disc, data.ops, 0, 0,
                data.time_col, data.λ_col, data.forcing)
    i = n - d
    _ho_boundary!(res, J, data, z, p, Y[:, 1], Y[:, end], i, n)
    if !isnothing(data.phase)
        res[end] = _eval_phase_condition(data.phase, Y, disc.mesh, disc.base_nodes)
        linearize && _ho_block!(J, length(z)-1, 0, transpose(data.phase_grad))
    end
    linearize || return res
    A, b = _ho_columns(J, length(z))
    return res, A, b
end

function _ho_zero(system, prob)
    residual(z, p) = system(z, p, false)
    function jacobian(z, p)
        _, A, b = system(z, p, true)
        return Matrix(A), b
    end
    return ZeroProblem(residual; jacobian, parameter_name = prob.parameter_name,
                       monitors = prob.monitors)
end

"""
    build_zero_problem(prob::Union{HomoclinicProblem,HeteroclinicProblem},
                       disc::CollocationDiscretization; guess = nothing,
                       u_minus = nothing, u_plus = nothing)

Build a `WaveContinuation.ZeroProblem` for collocation with aligned endpoint
spaces [Champneys and Sandstede (2007)](@cite:Champneys2007). Pass
`pack_segment(s.values, s.period, s.aux_params; free_period = prob.free_half_length)`
from a solved segment `s` to `continue_branch`. The optional full duration
precedes the unfolding scalar and then any equilibrium unknowns. A fixed-time
full problem of codimension one without a supplied gradient uses a scalar
defect in the reference adjoint direction. Only its zeros are physical
connections. A free duration on an already square problem preserves the
reference right tail length. Without a guess the first real evaluation fixes
the reference. The residual accepts Taylor series for analytic callbacks.

```jldoctest
julia> using WaveOrbits

julia> h = HomoclinicProblem((u,p) -> [u[2], p*u[1] - u[1]^2]; state_dim = 2,
                              reversibility = ReversibleSymmetry([1 0; 0 -1]));

julia> z = build_zero_problem(h, CollocationDiscretization(3, 2));

julia> length(z.residual(zeros(14), 1.0))
14
```
"""
function build_zero_problem(prob::_Connection, disc::CollocationDiscretization{T};
                            guess = nothing, u_minus = nothing, u_plus = nothing) where {T}
    if !isnothing(guess)
        data = _ho_prepare(prob, disc, guess, T(guess.parameter), u_minus, u_plus)
        return _ho_zero((z, p, lin) -> _ho_system(data, z, p, lin), prob)
    end
    cache = Ref{Any}(nothing)
    function system(z, p, lin)
        if isnothing(cache[])
            n = prob.state_dim * n_base_nodes(disc.mesh)
            length(z) >= n + prob.free_half_length || throw(DimensionMismatch("Incomplete seed."))
            V = reshape(T.(jet_coeff.(z[1:n], 0)), prob.state_dim, :)
            D = prob.free_half_length ? T(jet_coeff(z[n+1], 0)) : _ho_period(prob, T)
            s = OrbitSegment(disc.mesh, V, D, T(jet_coeff(p, 0)); base_nodes = disc.base_nodes)
            cache[] = _ho_prepare(prob, disc, s, s.parameter, u_minus, u_plus)
        end
        return _ho_system(cache[], z, p, lin)
    end
    return _ho_zero(system, prob)
end

_ho_tol(T, tol) = isnothing(tol) ? max(128eps(T), eps(T)^(T(4)/T(5))) :
    _check_positive_real("tol", T(tol))

function _ho_newton(system, initial, p, maxiter, tol, positive; dense = false, restore = nothing)
    _check_positive_int("maxiter", maxiter; min_val = 0)
    T = eltype(initial)
    z = copy(initial)
    r = system(z, p, false)
    err = norm(r, Inf)
    it = 0
    while isfinite(err) && err > tol && it < maxiter
        it += 1
        _, A, _ = system(z, p, true)
        Δ = T === Float64 && !dense ? -(A \ r) : -(lu(Matrix(A)) \ r)
        all(isfinite, Δ) || break
        step = one(T)
        accepted = false
        for _ in 1:18
            trial = z + step * Δ
            if all(i -> trial[i] > 0, positive)
                rr = system(trial, p, false)
                e = norm(rr, Inf)
                if !isnothing(restore) && e >= err && step == one(T)
                    trial = restore(trial)
                    rr = system(trial, p, false)
                    e = norm(rr, Inf)
                end
                if e < err || e <= tol
                    z, r, err = trial, rr, e
                    accepted = true
                    break
                end
            end
            step /= 2
        end
        accepted || break
    end
    return z, err, it
end

function _ho_orbit(prob, seg, xm, xp, unfolding; multipulse = false)
    if seg.converged && _ho_neq(prob) > 0 && !isnothing(_ho_rev(prob))
        _ho_verify_equilibrium(prob, xm, seg.parameter)
    end
    em, ep = _ho_split(prob, xm, seg.parameter), _ho_split(prob, xp, seg.parameter)
    rev = _ho_rev(prob)
    kind = multipulse ? :multipulse : prob isa HeteroclinicProblem ? :heteroclinic :
        isnothing(rev) ? :homoclinic : rev.name === :R2 ? :reversible_R2 : :reversible_R1
    return ConnectingOrbit(kind, seg, xm, xp, em.unstable_basis, ep.stable_basis;
        eigvals_minus = em.eigvals, eigvals_plus = ep.eigvals, unfolding)
end

"""
    solve_connecting_orbit(prob, guess::OrbitSegment, p;
                           disc = nothing, maxiter = 25, tol = nothing)

Correct a sampled orbit by damped Newton iteration with the projection and
phase conditions of [Champneys and Sandstede (2007)](@cite:Champneys2007).
An omitted discretization reuses the seed mesh. The residual is the maximum
absolute local-coordinate Gauss defect, boundary error and phase error.
Inspect `orbit.segment.converged` and `orbit.unfolding` before using a
connection. The latter must be small for a Hamiltonian orbit.
Use `adapt_mesh(orbit.segment)` as the next guess to refine the mesh.

```jldoctest
julia> using WaveOrbits

julia> h = HeteroclinicProblem((u,p) -> [u[1]*(1-u[1])]; state_dim = 1,
                                u_minus = [0.0], u_plus = [1.0], half_length = 5);

julia> mesh = CollocationMesh(10, 3); t = mesh_base_grid(mesh);

julia> s = OrbitSegment(mesh, reshape(@.((1 + exp(5 - 10t))^(-1)), 1, :), 10.0, 0.0);

julia> solve_connecting_orbit(h, s, 0.0).segment.converged
true
```
"""
function solve_connecting_orbit(prob::_Connection, guess::OrbitSegment, p;
                                disc = nothing, maxiter = 25, tol = nothing)
    if isnothing(disc)
        disc = CollocationDiscretization(guess.mesh; base_nodes = guess.base_nodes)
    end
    T = eltype(disc.mesh.nodes)
    q = T(_check_finite_real("p", p))
    ε = _ho_tol(T, tol)
    data = _ho_prepare(prob, disc, guess, q, nothing, nothing)
    positive = prob.free_half_length ? (data.time_col,) : ()
    system = (z, v, lin) -> _ho_system(data, z, v, lin)
    z, err, it = _ho_newton(system, data.initial, q, maxiter, ε, positive;
                             dense = disc.linear_solver === :dense)
    d, n = prob.state_dim, data.n
    xm, xp = _ho_ends(data, z[end-data.neq*d+1:end], q)
    period = prob.free_half_length ? z[n+1] : data.period
    λ = iszero(data.λ_col) ? zero(T) : z[data.λ_col]
    defect = isnothing(data.forcing) ? zero(T) : λ
    err = max(err, abs(defect))
    unfolding = isnothing(_ho_gradient(prob)) ? T[] : T[λ]
    seg = OrbitSegment(disc.mesh, reshape(z[1:n], d, :), period, q;
        base_nodes = disc.base_nodes, aux_params = z[n+prob.free_half_length+1:end],
        residual_norm = err, converged = err <= ε,
        metadata = (; iterations = it, defect, half_length = isnothing(_ho_rev(prob)) ? period/2 : period))
    return _ho_orbit(prob, seg, xm, xp, unfolding)
end

function _ho_full_segment(prob, orbit::ConnectingOrbit{T}) where {T}
    s = orbit.segment
    orbit.kind in (:reversible_R1, :reversible_R2) || return s
    rev = prob.reversibility
    isnothing(rev) && throw(ArgumentError("A half orbit needs the original reversal."))
    half = s.mesh.nodes ./ T(2)
    nodes = vcat(T(1)/2 .- reverse(half[2:end]), T(1)/2 .+ half)
    mesh = CollocationMesh(nodes, s.mesh.degree)
    Y = hcat(Matrix{T}(rev.involution) * s.values[:, end:-1:2], s.values)
    return OrbitSegment(mesh, Y, 2 * s.period, s.parameter; base_nodes = s.base_nodes,
                        converged = s.converged, residual_norm = s.residual_norm)
end

"""
    bounded_adjoint_solution(prob::HomoclinicProblem, orbit::ConnectingOrbit)

Compute the bounded solution of `ψ′ = −period * fᵤᵀ ψ` on normalized time
with `Qᵤᵀψ(0) = Qₛᵀψ(1) = 0`. The result has unit `orbit_l2_norm` and its
largest absolute nodal component is positive. The small auxiliary multiplier
of [Champneys and Sandstede (2007)](@cite:Champneys2007), equations (10)–(13),
is returned separately. The reported residual tests the unforced equation.
Reversible half orbits are first reflected onto the full interval.
The example uses the rescaled solitary wave of
[Korteweg and de Vries (1895)](@cite:Korteweg1895).

```jldoctest
julia> using WaveOrbits

julia> f(u,p) = [u[2], u[1] - 3u[1]^2/2];

julia> h = HomoclinicProblem(f; state_dim = 2, reversibility = ReversibleSymmetry([1 0; 0 -1]));

julia> m = CollocationMesh(24, 4); x = 10mesh_base_grid(m);

julia> a = sech.(x/2).^2; s = OrbitSegment(m, [a'; (-a .* tanh.(x/2))'], 10.0, 1.0);

julia> w = bounded_adjoint_solution(h, solve_connecting_orbit(h, s, 1.0));

julia> orbit_l2_norm(w.variation) ≈ 1
true
```
"""
function bounded_adjoint_solution(prob::HomoclinicProblem, orbit::ConnectingOrbit{T}) where {T}
    s = _ho_full_segment(prob, orbit)
    p, m = s.parameter, s.mesh.degree
    em = _ho_split(prob, orbit.u_minus, p)
    ep = _ho_split(prob, orbit.u_plus, p)
    Ψ, α = _ho_adjoint_profile(prob, s, em, ep)
    err = max(norm(transpose(em.unstable_basis)*Ψ[:, 1], Inf),
              norm(transpose(ep.stable_basis)*Ψ[:, end], Inf))
    ops = collocation_matrices(T, m; base_nodes = s.base_nodes)
    for j in 1:n_intervals(s.mesh)
        h = s.period * (s.mesh.nodes[j+1] - s.mesh.nodes[j])
        cols = (j-1)*m+1:j*m+1
        U = view(s.values, :, cols) * transpose(ops.L)
        W = view(Ψ, :, cols) * transpose(ops.L)
        D = view(Ψ, :, cols) * transpose(ops.D)
        for k in 1:m
            J = _ho_jac(prob, U[:, k], p)
            err = max(err, norm(D[:, k] + h * transpose(J) * W[:, k], Inf))
        end
    end
    ok = s.converged && err <= sqrt(eps(T)) * max(one(T), maximum(abs, Ψ))
    w = OrbitSegment(s.mesh, Ψ, s.period, p; base_nodes = s.base_nodes,
                      residual_norm = err, converged = ok)
    return VariationalOrbit(:adjoint, s, w, α; residual_norm = err, converged = ok)
end

function _ho_discriminant(μ::Vector{Complex{T}}) where {T}
    length(μ) < 2 && return T(NaN)
    Δ = real((μ[1] - μ[2])^2)
    return abs(Δ) <= 128eps(T)*max(abs2(μ[1]), abs2(μ[2])) ? zero(T) : Δ
end

# A Euclidean dot with a *right* eigenvector would not vanish on the
# strong subspace of a nonnormal saddle. Use the dual covector instead.
function _ho_tail(A::AbstractMatrix{T}, v, μ) where {T}
    n = norm(v)
    iszero(n) && return T(NaN)
    if isreal(μ)
        q = _generic_null_vector(transpose(A) - real(μ)*I)
        # Orient in the first resolved coordinate chart. Changes in the
        # relative size of two large components then preserve orientation.
        j = findfirst(x -> abs(x) > sqrt(eps(T)), q)
        q[j] < 0 && (q = -q)
        return dot(q, v) / n
    end
    pair = _order_real_schur(transpose(A),
        z -> abs(z-μ) <= sqrt(eps(T))*abs(μ) || abs(z-conj(μ)) <= sqrt(eps(T))*abs(μ))
    return norm(transpose(pair.Z[:, 1:pair.n_selected]) * v) / n
end

"""
    homoclinic_test_functions(prob::HomoclinicProblem, orbit::ConnectingOrbit;
                              adjoint = nothing)

Return the leading real-part sum, signed squared eigenvalue differences,
minimum eigenvalue modulus, and normalized orbit and adjoint tail tests of
[Doedel and Oldeman (2012)](@cite:Doedel2012), Chapters 20–21.
For the codimension-two conditions see
[Champneys and Kuznetsov (1994)](@cite:CHAMPNEYS1994) and
[Sandstede (1997)](@cite:Sandstede1997). The Belyakov tests are positive for two real roots and negative for a
conjugate pair. A missing second root or a zero tail gives `NaN`.
A real flip test orients the unit dual eigenvector by making its first
component above `sqrt(eps(T))` in magnitude positive. Check that the same
coordinate stays resolved when interpreting a change of sign along a branch.
The adjoint rates for the outgoing and incoming tails are the negatives of
the incoming and outgoing primal rates, respectively. A complex pair gives
a projection norm. Use a supplied `VariationalOrbit` to reuse an adjoint.
The example uses [Korteweg and de Vries (1895)](@cite:Korteweg1895).

```jldoctest
julia> using WaveOrbits

julia> h = HomoclinicProblem((u,p) -> [u[2], u[1] - 3u[1]^2/2]; state_dim = 2,
                              reversibility = ReversibleSymmetry([1 0; 0 -1]));

julia> m = CollocationMesh(24, 4); x = 10mesh_base_grid(m); a = sech.(x/2).^2;

julia> s = OrbitSegment(m, [a'; (-a .* tanh.(x/2))'], 10.0, 1.0);

julia> t = homoclinic_test_functions(h, solve_connecting_orbit(h, s, 1.0));

julia> abs(t.neutral_saddle) < 1e-9
true
```
"""
function homoclinic_test_functions(prob::HomoclinicProblem, orbit::ConnectingOrbit; adjoint = nothing)
    s = _ho_full_segment(prob, orbit)
    A = _ho_jac(prob, orbit.u_minus, s.parameter)
    e = asymptotic_eigenspace(A)
    u = sort(e.unstable_eigvals; by = real)
    v = sort(e.stable_eigvals; by = real, rev = true)
    (isempty(u) || isempty(v)) && throw(ArgumentError("The equilibrium must have both growing and decaying modes."))
    w = isnothing(adjoint) ? bounded_adjoint_solution(prob, orbit) : adjoint
    Ψ = w isa VariationalOrbit ? w.variation.values : w.values
    B = -transpose(A)
    return (; neutral_saddle = real(u[1]) + real(v[1]),
        belyakov_unstable = _ho_discriminant(u), belyakov_stable = _ho_discriminant(v),
        saddle_node = minimum(abs, e.eigvals),
        orbit_flip_unstable = _ho_tail(A, s.values[:, 1] - orbit.u_minus, u[1]),
        orbit_flip_stable = _ho_tail(A, s.values[:, end] - orbit.u_plus, v[1]),
        inclination_flip_unstable = _ho_tail(B, Ψ[:, 1], -v[1]),
        inclination_flip_stable = _ho_tail(B, Ψ[:, end], -u[1]))
end

"""
    LinMultiPulseProblem(base_prob::HomoclinicProblem, primary::ConnectingOrbit,
                         n_pulses; lin_vector = nothing, section_point = nothing,
                         section_normal = nothing)

Split a train of `N ⩾ 2` copies of a primary pulse into `N+1` segments.
The construction follows [Lin (1990)](@cite:Lin1990) and
[Oldeman, Champneys and Krauskopf (2003)](@cite:OLDEMAN2003).
The default section passes through the midpoint of the full pulse and is
normal to the velocity there. The unit Lin vector is the section component
of the bounded adjoint, as in [Doedel and Oldeman (2012)](@cite:Doedel2012),
Chapters 20 and 27. Computing this direction requires a converged bounded
adjoint. The jump is the next start minus the previous end.
A custom section point selects the closest sampled primary time.
The example uses [Korteweg and de Vries (1895)](@cite:Korteweg1895).

```jldoctest
julia> using WaveOrbits

julia> h = HomoclinicProblem((u,p) -> [u[2], u[1] - 3u[1]^2/2]; state_dim = 2,
                              reversibility = ReversibleSymmetry([1 0; 0 -1]));

julia> m = CollocationMesh(24, 4); x = 10mesh_base_grid(m); a = sech.(x/2).^2;

julia> s = OrbitSegment(m, [a'; (-a .* tanh.(x/2))'], 10.0, 1.0);

julia> lin = LinMultiPulseProblem(h, solve_connecting_orbit(h, s, 1.0), 2);

julia> sum(abs2, lin.lin_vector) ≈ 1
true
```
"""
struct LinMultiPulseProblem{P,T<:AbstractFloat} <: AbstractOrbitProblem
    base_prob::P
    primary::ConnectingOrbit{T}
    n_pulses::Int
    lin_vector::Vector{T}
    section_point::Vector{T}
    section_normal::Vector{T}
    section_time::T
end

function LinMultiPulseProblem(base_prob::HomoclinicProblem, primary::ConnectingOrbit{T},
        n_pulses::Integer; lin_vector = nothing, section_point = nothing,
        section_normal = nothing) where {T}
    N = _check_positive_int("n_pulses", n_pulses; min_val = 2)
    s = _ho_full_segment(base_prob, primary)
    d = base_prob.state_dim
    d == state_dimension(s) || throw(DimensionMismatch("The primary has the wrong dimension."))
    primary.kind === :heteroclinic && throw(ArgumentError("Use a primary homoclinic orbit."))
    s.converged || throw(ArgumentError("Correct the primary orbit before switching."))
    τ = one(T)/2
    if isnothing(section_point)
        point = evaluate_orbit(s, τ)
    else
        point = Vector{T}(section_point)
        _ho_check_equilibrium(point, d)
        i = argmin([norm(x-point) for x in eachcol(s.values)])
        τ = mesh_base_grid(s.mesh; base_nodes = s.base_nodes)[i]
        0 < τ < 1 || throw(ArgumentError("Choose an interior section."))
    end
    f = Vector{T}(base_prob.rhs(point, s.parameter))
    normal = isnothing(section_normal) ? copy(f) : Vector{T}(section_normal)
    _ho_check_equilibrium(normal, d)
    abs(dot(f, normal)) > sqrt(eps(T)) * norm(normal) * norm(f) ||
        throw(ArgumentError("The section must be transverse to the flow."))
    normal ./= norm(normal)
    z = if isnothing(lin_vector)
        w = bounded_adjoint_solution(base_prob, primary)
        w.converged || throw(ArgumentError("The bounded adjoint did not converge. Refine the primary orbit before switching."))
        evaluate_orbit(w.variation, τ)
    else
        Vector{T}(lin_vector)
    end
    _ho_check_equilibrium(z, d)
    scale = norm(z)
    z .-= dot(normal, z) .* normal
    norm(z) > sqrt(eps(T)) * scale || throw(ArgumentError("Give a nonzero direction in the section."))
    return LinMultiPulseProblem(base_prob, primary, N, z / norm(z), point, normal, τ)
end
state_dimension(lin::LinMultiPulseProblem) = lin.base_prob.state_dim

function _lin_prepare(lin, disc::CollocationDiscretization{T}, separations, p, close) where {T}
    prob = lin.base_prob
    d, N = prob.state_dim, lin.n_pulses
    s = _ho_full_segment(prob, lin.primary)
    times = separations isa Real ? fill(T(separations), N-1) : collect(T, separations)
    length(times) == N-1 || throw(DimensionMismatch("Give one positive return time between consecutive pulses."))
    all(t -> isfinite(t) && t > 0, times) || throw(ArgumentError("Return times must be positive and finite."))
    neq = _ho_neq(prob)
    xm = neq > 0 ? Vector{T}(lin.primary.u_minus) : _ho_eq(prob.equilibrium, d, p)
    e = _ho_split(prob, xm, p)
    u0 = lin.primary.u_minus
    t0 = T(lin.section_time*s.period)
    periods = vcat(t0, times, T(s.period)-t0)
    events = cumsum(periods)
    grid = mesh_base_grid(disc.mesh; base_nodes = disc.base_nodes)
    D = d * length(grid)
    n = (N+1)*D
    gaps = n+1:n+N
    free = n+N+1:n+N+(close ? N-1 : 0)
    λ_col = close && !isnothing(_ho_gradient(prob)) ? last(free)+1 : 0
    initial = zeros(T, n+N+length(free)+!iszero(λ_col)+neq*d)
    Y = reshape(view(initial, 1:n), d, :)
    for i in 1:N+1, k in eachindex(grid)
        t = (i == 1 ? zero(T) : events[i-1]) + periods[i] * grid[k]
        y = copy(xm)
        for j in 1:N
            τ = (t-events[j]+t0)/s.period
            if zero(T) <= τ <= one(T)
                y .+= evaluate_orbit(s, τ) .- u0
            end
        end
        Y[:, (i-1)*length(grid)+k] = y
    end
    close && (initial[free] = times)
    neq > 0 && (initial[end-d+1:end] = xm)
    ops = collocation_matrices(T, disc.mesh.degree; base_nodes = disc.base_nodes)
    return (; lin, prob, disc, ops, initial, periods, n, D, gaps, free, λ_col,
            neq, minus = prob.equilibrium, refm = e.L_s, refp = e.L_u,
            rev = nothing, tail = nothing)
end

function _lin_system(data, z, p, linearize; fixed = nothing)
    lin, prob = data.lin, data.prob
    d, N, D = prob.state_dim, lin.n_pulses, data.D
    length(z) == length(data.initial) || throw(DimensionMismatch("Incorrect packed Lin state length."))
    T = promote_type(eltype(z), typeof(p))
    res = zeros(T, length(z))
    J = linearize ? _ConnectionJacobian(T) : nothing
    λ = iszero(data.λ_col) ? zero(T) : z[data.λ_col]
    for i in 1:N+1
        c = (i-1)*D
        col = 1 < i <= N && !isempty(data.free) ? data.free[i-1] : 0
        period = iszero(col) ? data.periods[i] : z[col]
        Y = reshape(view(z, c+1:c+D), d, :)
        _ho_stages!(res, J, prob, Y, p, period, λ, data.disc, data.ops,
                    (i-1)*(D-d), c, col, data.λ_col, nothing)
    end
    row = (N+1)*(D-d)
    _ho_boundary!(res, J, data, z, p, z[1:d], z[data.n-d+1:data.n], row, data.n)
    row += (data.neq+1)*d
    Z, normal = lin.lin_vector, lin.section_normal
    for j in 1:N
        c = j*D
        left, right = view(z, c-d+1:c), view(z, c+1:c+d)
        gap = data.gaps[j]
        res[row+1:row+d] .= right .- left .- z[gap] .* Z
        res[row+d+1] = sum(normal .* (left .- lin.section_point))
        if linearize
            for a in 1:d
                _ho_add!(J, row+a, c-d+a, -one(T))
                _ho_add!(J, row+a, c+a, one(T))
                _ho_add!(J, row+a, gap, -Z[a])
                _ho_add!(J, row+d+1, c-d+a, normal[a])
            end
        end
        row += d+1
    end
    # With a Hamiltonian unfolding the last jump fixes λ. Otherwise the
    # last gap is an independent check of solvability at the supplied p.
    for j in 1:length(data.free)+!iszero(data.λ_col)
        row += 1
        col = isnothing(fixed) ? data.gaps[j] : last(data.gaps)+j
        res[row] = isnothing(fixed) ? z[col] : z[col]-fixed[col]
        linearize && _ho_add!(J, row, col, one(T))
    end
    linearize || return res
    A, b = _ho_columns(J, length(z))
    return res, A, b
end

"""
    lin_gap_problem(lin::LinMultiPulseProblem, disc::CollocationDiscretization;
                    separations, p = lin.primary.segment.parameter,
                    close_gaps = false, return_guess = false)

Build the linked boundary problem of [Doedel and Oldeman (2012)](@cite:Doedel2012),
Chapter 27. Give `N−1` physical times between successive section crossings,
or one common time. Each segment uses `disc`. Fixed times leave all `N`
signed jumps open. Setting `close_gaps` frees the inner times and closes
the first `N−1` jumps. An available Hamiltonian unfolding also closes the
last jump, which otherwise remains a check. Set `return_guess` to obtain
the zero problem, seed and index ranges for jumps and free times.
The example illustrates opening jumps for the solitary wave of
[Korteweg and de Vries (1895)](@cite:Korteweg1895).

```jldoctest
julia> using WaveOrbits

julia> h = HomoclinicProblem((u,p) -> [u[2], u[1] - 3u[1]^2/2]; state_dim = 2,
                              reversibility = ReversibleSymmetry([1 0; 0 -1]));

julia> m = CollocationMesh(24, 4); x = 10mesh_base_grid(m); a = sech.(x/2).^2;

julia> s = OrbitSegment(m, [a'; (-a .* tanh.(x/2))'], 10.0, 1.0);

julia> lin = LinMultiPulseProblem(h, solve_connecting_orbit(h, s, 1.0), 2);

julia> z = lin_gap_problem(lin, CollocationDiscretization(m); separations = [8.0], return_guess = true);

julia> length(z.gaps)
2
```
"""
function lin_gap_problem(lin::LinMultiPulseProblem, disc::CollocationDiscretization{T};
        separations, p = lin.primary.segment.parameter, close_gaps::Bool = false,
        return_guess::Bool = false) where {T}
    data = _lin_prepare(lin, disc, separations, T(p), close_gaps)
    problem = _ho_zero((z, v, jac) -> _lin_system(data, z, v, jac), lin.base_prob)
    return return_guess ? (; problem, initial_state = data.initial,
                           gaps = data.gaps, times = data.free) : problem
end

function _lin_result(data, z, p, err, tol, iterations, open_gaps)
    d, N, T = data.prob.state_dim, data.lin.n_pulses, eltype(z)
    gap = z[data.gaps]
    times = z[data.free]
    λ = iszero(data.λ_col) ? T[] : T[z[data.λ_col]]
    durations = vcat(first(data.periods), times, last(data.periods))
    duration = sum(durations)
    err = max(err, norm(gap, Inf), norm(λ, Inf))
    mesh, base = data.disc.mesh, data.disc.base_nodes
    values = [reshape(z[(j-1)*data.D+1:j*data.D], d, :) for j in 1:N+1]
    nodes = T[0]
    offset = zero(T)
    for j in 1:N+1
        append!(nodes, (offset .+ durations[j] .* mesh.nodes[2:end]) ./ duration)
        offset += durations[j]
    end
    nodes[end] = one(T)
    joined = CollocationMesh(nodes, mesh.degree)
    Y = hcat(first(values), (V[:, 2:end] for V in values[2:end])...)
    # Check the actual joined solution. A jump at a shared node changes
    # the derivative in the next interval even if the jump itself is small.
    residual = zeros(T, length(Y)-d)
    disc = CollocationDiscretization(joined; base_nodes = base)
    _ho_stages!(residual, nothing, data.prob, Y, p, duration, zero(T), disc,
                data.ops, 0, 0, 0, 0, nothing)
    err = max(err, norm(residual, Inf))
    converged = err <= tol
    segments = [OrbitSegment(mesh, values[j], durations[j], p; base_nodes = base,
                             residual_norm = err, converged) for j in 1:N+1]
    diagnostics = (; gaps = gap, separations = times, open_gaps, iterations,
                   section_point = data.lin.section_point, lin_vector = data.lin.lin_vector)
    multi = MultiSegmentOrbit(segments, p; aux_params = times, residual_norm = err,
                              converged, metadata = diagnostics)
    seg = OrbitSegment(joined, Y, duration, p; base_nodes = base, aux_params = λ,
                       residual_norm = err, converged,
                       metadata = (; diagnostics..., multisegment = multi))
    xm, xp = _ho_ends(data, z[end-data.neq*d+1:end], p)
    return _ho_orbit(data.prob, seg, xm, xp, λ; multipulse = true)
end

"""
    switch_multipulse(base_prob, primary, n_pulses, disc;
                      separations, p = primary.segment.parameter, maxiter = 30, tol = nothing)

Correct a superposition first at prescribed return times, then free those
times to close the Lin gaps [Oldeman, Champneys and Krauskopf (2003)](@cite:OLDEMAN2003).
The parameter stays fixed, so choose a side of the bifurcation supporting
bound states. For the orbit flip of [Champneys and Groves (1997)](@cite:Champneys1997)
see [Doedel and Oldeman (2012)](@cite:Doedel2012), Section 27.3. The joined `ConnectingOrbit` carries the original
`MultiSegmentOrbit` in `segment.metadata.multisegment` alongside `open_gaps`,
`gaps` and `separations` in physical time. A nonzero final jump or unfolding
above tolerance prevents convergence. Convergence tests the discrete equations
on the joined mesh. Verify the pulse count and separations under mesh refinement
and longer truncation times before identifying a physical bound state.
The example uses the quadratic
fourth-order equation of [Buffoni, Champneys and Toland (1996)](@cite:Buffoni1996).

```jldoctest
julia> using WaveOrbits

julia> f(u,p) = [u[2], u[3], u[4], -p*u[3] - u[1] + u[1]^2];

julia> r = ReversibleSymmetry([1 0 0 0; 0 -1 0 0; 0 0 1 0; 0 0 0 -1]);

julia> h = HomoclinicProblem(f; state_dim = 4, half_length = 25, reversibility = r);

julia> m = CollocationMesh(50, 5); x = 25mesh_base_grid(m);

julia> Y = zeros(4, length(x)); Y[1,:] = 1.5 .* sech.(0.65x).^2;

julia> o = solve_connecting_orbit(h, OrbitSegment(m, Y, 25.0, 1.0), 1.0);

julia> b = switch_multipulse(h, o, 2, CollocationDiscretization(m); separations = [8.0]);

julia> b.segment.converged && length(b.segment.metadata.multisegment.segments) == 3
true
```
"""
function switch_multipulse(base_prob::HomoclinicProblem, primary::ConnectingOrbit, n_pulses::Integer,
        disc::CollocationDiscretization{T}; separations, p = primary.segment.parameter,
        maxiter = 30, tol = nothing) where {T}
    lin = LinMultiPulseProblem(base_prob, primary, n_pulses)
    q, ε = T(_check_finite_real("p", p)), _ho_tol(T, tol)
    open = _lin_prepare(lin, disc, separations, q, false)
    closed = _lin_prepare(lin, disc, separations, q, true)
    dense = disc.linear_solver === :dense
    initial, _, it = _ho_newton((z, v, jac) -> _lin_system(open, z, v, jac),
        open.initial, q, maxiter, ε, (); dense)
    seed = closed.initial
    seed[1:last(open.gaps)] = initial[1:last(open.gaps)]
    if open.neq > 0
        d = base_prob.state_dim
        seed[end-d+1:end] = initial[end-d+1:end]
    end
    # Near a flip a tiny gap can require a sizable change in flight time.
    # Restore the differential equations at the proposed times before
    # damping such a step on the basis of its much larger stage defects.
    function restore(trial)
        locked = (z, v, jac) -> _lin_system(closed, z, v, jac; fixed = trial)
        return first(_ho_newton(locked, trial, q, min(3, maxiter), ε, (); dense))
    end
    z, err, jt = _ho_newton((z, v, jac) -> _lin_system(closed, z, v, jac),
        seed, q, maxiter, ε, closed.free; dense, restore)
    return _lin_result(closed, z, q, err, ε, (open = it, close = jt), initial[open.gaps])
end
