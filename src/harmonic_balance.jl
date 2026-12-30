# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export HarmonicBalanceDiscretization, hbm_to_time, time_to_hbm, pack_hbm,
       unpack_hbm, hbm_evaluate, hbm_evaluate_derivative, HarmonicBalanceProblem,
       PDEHarmonicBalanceProblem, hbm_residual, hbm_jacobian, build_zero_problem,
       solve_hbm, hill_floquet_exponents

"""
    HarmonicBalanceDiscretization(harmonics; oversample = 2, n_samples = nothing)

Keep the mean and `H` harmonics of the real Fourier expansion in
[Karkar (2012)](@cite:Karkar2012), p. 45. The time grid has at least
`2H+1` points. The default `4H+2` points prevent cubic products from
aliasing into the retained harmonics. Increase the sampling for higher
powers or check convergence by doubling it for nonpolynomial terms.

```jldoctest
julia> using WaveOrbits

julia> HarmonicBalanceDiscretization(5).n_samples
22
```
"""
struct HarmonicBalanceDiscretization <: AbstractOrbitDiscretization
    harmonics::Int
    n_samples::Int
    function HarmonicBalanceDiscretization(harmonics::Integer; oversample = 2,
                                            n_samples = nothing)
        H = _check_positive_int("harmonics", harmonics)
        s = _check_positive_real("oversample", oversample)
        n = isnothing(n_samples) ? 2 * max(H + 1, ceil(Int, s * H + 1)) :
            _check_positive_int("n_samples", n_samples; min_val = 2H+1)
        new(H, n)
    end
end

function _harmonic_shape(a0, ac, as)
    d = _check_positive_int("state_dim", length(a0))
    H = _check_positive_int("harmonics", size(ac, 2))
    size(ac) == size(as) == (d, H) || throw(DimensionMismatch("Use two d × H harmonic arrays."))
    return d, H
end

# Build real trigonometric weights in the coefficient precision, including
# when each time sample is itself a vector of Taylor coefficients.
function _hbm_trig(::Type{T}, H, n) where {T}
    c, s = Matrix{T}(undef, H, n), Matrix{T}(undef, H, n)
    for j in 1:n, k in 1:H
        s[k, j], c[k, j] = sincospi(T(2k * (j-1)) / n)
    end
    return c, s
end

"""
    hbm_to_time(a0, acos, asin, N_t)

Synthesize the real Fourier series of [Karkar (2012)](@cite:Karkar2012),
Eq. (3.6), at phases `2πj/N_t` starting at zero. The result has `d` rows
and `N_t` columns. The mean `a0` is unscaled. The two `d × H` arrays
contain positive modes. Float32 and Float64 use the inverse real FFT,
other precisions and Taylor jets use real trigonometric sums.

```jldoctest
julia> using WaveOrbits

julia> hbm_to_time([2.], ones(1,1), zeros(1,1), 4) ≈ [3 2 1 2]
true
```
"""
function hbm_to_time(a0::AbstractVector, ac::AbstractMatrix, as::AbstractMatrix, N_t::Integer)
    d, H = _harmonic_shape(a0, ac, as)
    n = _check_positive_int("N_t", N_t; min_val = 2H + 1)
    E = promote_type(eltype(a0), eltype(ac), eltype(as))
    T = _scalar_float_type(E)
    if E === Float32 || E === Float64
        z = zeros(Complex{E}, d, div(n, 2)+1)
        z[:, 1] .= n .* a0
        z[:, 2:H+1] .= (T(n)/2) .* complex.(ac, .-as)
        return irfft(z, n, 2)
    end
    c, s = _hbm_trig(T, H, n)
    return (ac * c .+ as * s) .+ a0
end

"""
    time_to_hbm(samples, H)

Project columns of equally spaced time samples over one period, without
the duplicate endpoint. Return `(a0, acos, asin)` in the convention of
[Karkar (2012)](@cite:Karkar2012), p. 45. A real FFT or generic
trigonometric sums compute the same normalized projection. Require
`2H+1 ⩽ size(samples,2)` so the last retained sine mode is resolved.

```jldoctest
julia> using WaveOrbits

julia> a, c, s = time_to_hbm([1. 3 1 -1], 1);

julia> (only(a), only(c), only(s)) == (1, 0, 2)
true
```
"""
function time_to_hbm(samples::AbstractMatrix{E}, H::Integer) where {E}
    _check_positive_int("harmonics", H)
    d, n = size(samples)
    d > 0 && n >= 2H+1 || throw(DimensionMismatch("Supply d rows with at least 2H+1 samples."))
    T = _scalar_float_type(E)
    if E === Float32 || E === Float64
        z = rfft(samples, 2)
        z1 = view(z, :, 2:H+1)
        return (a0 = real.(z[:, 1]) ./ n, acos = real.(z1) .* (T(2)/n),
                asin = imag.(z1) .* (-T(2)/n))
    end
    c, s = _hbm_trig(T, H, n)
    return (a0 = vec(sum(samples; dims = 2)) ./ n,
            acos = (samples * transpose(c)) .* (T(2)/n),
            asin = (samples * transpose(s)) .* (T(2)/n))
end

"""
    pack_hbm(a0, acos, asin, omega, aux = Float64[]; free_omega = true)

Pack the mean, all cosine columns, all sine columns, optional angular
frequency and auxiliary scalars in that order. The coefficients follow
[Karkar (2012)](@cite:Karkar2012), Section 3.2, grouped by trigonometric
function. Empty auxiliary data do not affect precision.

```jldoctest
julia> using WaveOrbits

julia> pack_hbm([1.], [2. 3.], [4. 5.], 6.) == collect(1:6)
true
```
"""
function pack_hbm(a0::AbstractVector, ac::AbstractMatrix, as::AbstractMatrix, omega,
                  aux::AbstractVector = Float64[]; free_omega::Bool = true)
    _harmonic_shape(a0, ac, as)
    coeffs = vcat(a0, vec(ac), vec(as))
    u = free_omega ? vcat(coeffs, omega) : coeffs
    return isempty(aux) ? u : vcat(u, aux)
end

"""
    unpack_hbm(u_flat, d, H; free_omega = true, fixed_omega = 1.0, n_aux = 0)

Read a packed vector as `(a0, acos, asin, omega, aux)` with views into
the original data. Use a fixed frequency for the forced problem in
[Karkar (2012)](@cite:Karkar2012), pp. 46–47. The frequency is in
radians per unit time.

```jldoctest
julia> using WaveOrbits

julia> q = unpack_hbm(Float32[1, 2, 3], 1, 1; free_omega = false);

julia> only(q.asin) == 3 && q.omega === 1f0
true
```
"""
function unpack_hbm(u::AbstractVector{E}, d::Integer, H::Integer;
                    free_omega::Bool = true, fixed_omega = 1.0, n_aux = 0) where {E}
    d = _check_positive_int("d", d)
    H = _check_positive_int("H", H)
    m = _check_positive_int("n_aux", n_aux; min_val = 0)
    n = d * (2H+1)
    length(u) == n + free_omega + m || throw(DimensionMismatch("Wrong packed HBM length."))
    ω = if free_omega
        u[n+1]
    elseif fixed_omega isa ContinuationJet
        fixed_omega
    else
        convert(E, fixed_omega)
    end
    return (a0 = view(u, 1:d), acos = reshape(view(u, d+1:d*(H+1)), d, H),
            asin = reshape(view(u, d*(H+1)+1:n), d, H), omega = ω,
            aux = view(u, n+free_omega+1:length(u)))
end

function _hbm_at(sol::HBMSolution{T}, t, derivative) where {T}
    y = derivative ? zeros(T, sol.state_dim) : copy(sol.a0)
    for k in 1:sol.harmonics
        ν = k * sol.omega
        s, c = sincos(ν * T(t))
        if derivative
            c, s = -ν*s, ν*c
        end
        for r in eachindex(y)
            y[r] += c * sol.acos[r, k] + s * sol.asin[r, k]
        end
    end
    return y
end

"""
    hbm_evaluate(sol::HBMSolution, t)

Return the state at physical time `t` from the truncated Fourier series
of [Karkar (2012)](@cite:Karkar2012), Eq. (3.6).

```jldoctest
julia> using WaveOrbits

julia> s = HBMSolution(1, [1.], ones(1,1), zeros(1,1), 2., 0.);

julia> hbm_evaluate(s, 0) == [2]
true
```
"""
hbm_evaluate(sol::HBMSolution, t::Real) = _hbm_at(sol, t, false)

"""
    hbm_evaluate_derivative(sol::HBMSolution, t)

Return the physical time derivative by differentiating every mode in
[Karkar (2012)](@cite:Karkar2012), Eq. (3.6). Each mode carries a factor
of its angular frequency `kω`.

```jldoctest
julia> using WaveOrbits

julia> s = HBMSolution(1, [0.], zeros(1,1), ones(1,1), 3., 0.);

julia> hbm_evaluate_derivative(s, 0) == [3]
true
```
"""
hbm_evaluate_derivative(sol::HBMSolution, t::Real) = _hbm_at(sol, t, true)

function _check_hbm_settings(d, autonomous, omega, omega_from_param, component, mode)
    _check_positive_int("state_dim", d)
    _check_positive_real("omega", omega)
    _check_positive_int("phase_component", component) <= d ||
        throw(ArgumentError("The phase component must be part of the state."))
    mode in (:sine_zero, :integral) || throw(ArgumentError("Use :sine_zero or :integral."))
    autonomous && omega_from_param && throw(ArgumentError("An autonomous orbit has free frequency."))
end

"""
    HarmonicBalanceProblem(rhs; state_dim, jacobian = nothing, param_jacobian = nothing,
        autonomous = true, omega = 1.0, omega_from_param = false, phase_component = 1,
        phase_mode = :sine_zero, parameter_name = :p, monitors = MonitorFunction[],
        unfolding = nothing)

Balance `u′ = rhs(u,p)` with free frequency and a phase condition, or
`u′ = rhs(u,p,t)` with `autonomous = false` and a prescribed frequency
([Karkar (2012)](@cite:Karkar2012), pp. 45–47). In the forced case use
`omega_from_param = true` to set `ω = p`. A time-independent field can
omit `t` even with prescribed frequency. Derivative callbacks have the
same arguments and return the state matrix and parameter column at fixed
time. The latter may also return `(f_p, f_t)` when varying frequency.

The default phase fixes the first sine coefficient of `phase_component`.
Integral phase uses a fixed reference orbit. For conservative systems
pass a `HamiltonianUnfolding` as in [Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003),
Eq. (3.12). Append one scalar per gradient. Each supplied invariant
at time zero is constrained to `p`. Without an invariant, a single
gradient uses the first cosine amplitude of the phase component as `p`.

```jldoctest
julia> using WaveOrbits

julia> f = HarmonicBalanceProblem((u,p,t) -> [cos(t) - p*u[1]]; state_dim = 1, autonomous = false);

julia> state_dimension(f)
1
```
"""
struct HarmonicBalanceProblem{F,J,P,W,U} <: AbstractOrbitProblem
    rhs::F
    state_dim::Int
    jacobian::J
    param_jacobian::P
    autonomous::Bool
    omega::W
    omega_from_param::Bool
    phase_component::Int
    phase_mode::Symbol
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
    unfolding::U
end
function HarmonicBalanceProblem(rhs; state_dim, jacobian = nothing, param_jacobian = nothing,
                                autonomous = true, omega = 1.0, omega_from_param = false,
                                phase_component = 1, phase_mode = :sine_zero,
                                parameter_name = :p, monitors = MonitorFunction[],
                                unfolding::Union{Nothing,HamiltonianUnfolding} = nothing)
    _check_hbm_settings(state_dim, autonomous, omega, omega_from_param, phase_component, phase_mode)
    if !isnothing(unfolding)
        autonomous || throw(ArgumentError("Unfolding requires an autonomous oscillator."))
        if isnothing(unfolding.invariants) && length(unfolding.gradients) > 1
            throw(ArgumentError("Supply an invariant for each of the unfolding gradients."))
        end
    end
    return HarmonicBalanceProblem(rhs, Int(state_dim), jacobian, param_jacobian, autonomous,
                                  omega, omega_from_param, Int(phase_component), phase_mode,
                                  parameter_name, MonitorFunction[monitors...], unfolding)
end

"""
    PDEHarmonicBalanceProblem(linear_op, nonlinear_rhs; state_dim,
        nonlinear_jacobian = nothing, param_jacobian = nothing, second_order = false,
        autonomous = true, omega = 1.0, omega_from_param = false, phase_component = 1,
        phase_mode = :sine_zero, amplitude_from_param = false, parameter_name = :p,
        monitors = MonitorFunction[])

Apply the Fourier projection of [Karkar (2012)](@cite:Karkar2012),
Sections 3.2 and 4.3, to a spatial discretization of `uₜ = L u + N(u,p)`
or `uₜₜ = L u + N(u,p)`. Use a matrix or a function `v -> L(v)`.
The nonlinear Jacobian can return a matrix or act directly as `(u,p,v)`.
For a forced equation include time after `p` in each callback. The
parameter derivative has the same convention as `HarmonicBalanceProblem`.

For a conservative second-order family, `amplitude_from_param = true`
fixes the first cosine coefficient of `phase_component` to `p` and
appends one auxiliary velocity feedback coefficient. This is the
dissipative continuation construction of [Karkar (2012)](@cite:Karkar2012),
p. 81. Check that the feedback vanishes on the computed orbit.

```jldoctest
julia> using WaveOrbits

julia> prob = PDEHarmonicBalanceProblem(v -> -v, (u,p) -> u.^3; state_dim = 8, second_order = true);

julia> state_dimension(prob)
8
```
"""
struct PDEHarmonicBalanceProblem{L,F,J,P,W} <: AbstractOrbitProblem
    linear_op::L
    nonlinear_rhs::F
    state_dim::Int
    nonlinear_jacobian::J
    param_jacobian::P
    second_order::Bool
    autonomous::Bool
    omega::W
    omega_from_param::Bool
    phase_component::Int
    phase_mode::Symbol
    amplitude_from_param::Bool
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
end
function PDEHarmonicBalanceProblem(linear_op, nonlinear_rhs; state_dim,
                                   nonlinear_jacobian = nothing, param_jacobian = nothing,
                                   second_order = false, autonomous = true, omega = 1.0,
                                   omega_from_param = false, phase_component = 1,
                                   phase_mode = :sine_zero, amplitude_from_param = false,
                                   parameter_name = :p, monitors = MonitorFunction[])
    _check_hbm_settings(state_dim, autonomous, omega, omega_from_param, phase_component, phase_mode)
    if linear_op isa AbstractMatrix && size(linear_op) != (state_dim, state_dim)
        throw(DimensionMismatch("The linear operator must act on the full spatial state."))
    end
    if amplitude_from_param && !(autonomous && second_order)
        throw(ArgumentError("Velocity feedback requires an autonomous second-order equation."))
    end
    return PDEHarmonicBalanceProblem(linear_op, nonlinear_rhs, Int(state_dim), nonlinear_jacobian,
                                     param_jacobian, second_order, autonomous, omega,
                                     omega_from_param, Int(phase_component), phase_mode,
                                     amplitude_from_param, parameter_name, MonitorFunction[monitors...])
end

const _HBMProblem = Union{HarmonicBalanceProblem,PDEHarmonicBalanceProblem}
state_dimension(prob::_HBMProblem) = prob.state_dim
_hbm_aux(prob::HarmonicBalanceProblem) =
    isnothing(prob.unfolding) ? 0 : length(prob.unfolding.gradients)
_hbm_aux(prob::PDEHarmonicBalanceProblem) = Int(prob.amplitude_from_param)
_hbm_field(prob::HarmonicBalanceProblem) = prob.rhs
_hbm_field(prob::PDEHarmonicBalanceProblem) = prob.nonlinear_rhs
_hbm_jac(prob::HarmonicBalanceProblem) = prob.jacobian
_hbm_jac(prob::PDEHarmonicBalanceProblem) = prob.nonlinear_jacobian
_hbm_linear(L, v) = L isa AbstractMatrix ? L * v : L(v)

function _hbm_initial_frequency(prob, a0, ac, as)
    T = float(promote_type(eltype(a0), eltype(ac), eltype(as)))
    return T(prob.omega)
end

function _hbm_guess(prob, disc, guess)
    if guess isa AbstractVector
        u = collect(guess)
    elseif guess isa HBMSolution
        u = pack_hbm(guess.a0, guess.acos, guess.asin, guess.omega, guess.aux_params;
                     free_omega = prob.autonomous)
    elseif guess isa NamedTuple
        ω = haskey(guess, :omega) ? guess.omega :
            _hbm_initial_frequency(prob, guess.a0, guess.acos, guess.asin)
        u = pack_hbm(guess.a0, guess.acos, guess.asin, ω,
                     get(guess, :aux, Float64[]); free_omega = prob.autonomous)
    elseif guess isa Tuple && length(guess) in (3, 4, 5)
        ω = length(guess) > 3 ? guess[4] :
            _hbm_initial_frequency(prob, guess[1], guess[2], guess[3])
        aux = length(guess) > 4 ? guess[5] : Float64[]
        u = pack_hbm(guess[1], guess[2], guess[3], ω, aux; free_omega = prob.autonomous)
    else
        throw(ArgumentError("Give a packed HBM vector, coefficients or HBMSolution."))
    end
    n = prob.state_dim * (2disc.harmonics + 1) + prob.autonomous
    m = _hbm_aux(prob)
    if length(u) == n && m > 0
        append!(u, zeros(eltype(u), m))
    end
    length(u) == n+m || throw(DimensionMismatch("Wrong number of HBM unknowns."))
    return u
end

_hbm_unpack(prob, disc, u, p) =
    unpack_hbm(u, prob.state_dim, disc.harmonics; free_omega = prob.autonomous,
               fixed_omega = prob.omega_from_param ? p : prob.omega, n_aux = _hbm_aux(prob))

function _hbm_phase(prob, v, reference)
    prob.phase_mode === :sine_zero && return v.asin[prob.phase_component, 1]
    isnothing(reference) && throw(ArgumentError("Integral phase needs a fixed reference orbit."))
    d, H = size(v.acos)
    ref = reference isa AbstractVector ?
        unpack_hbm(reference, d, H; n_aux = _hbm_aux(prob)) : reference
    total = zero(eltype(v.a0))
    for k in 1:H, i in 1:d
        total += k * (v.asin[i,k] * ref.acos[i,k] - v.acos[i,k] * ref.asin[i,k])
    end
    return total
end

function _hbm_constraints(prob, q, p)
    _hbm_aux(prob) == 0 && return similar(q.a0, 0)
    if prob isa PDEHarmonicBalanceProblem || isnothing(prob.unfolding.invariants)
        return [q.acos[prob.phase_component,1] - p]
    end
    x = q.a0 + vec(sum(q.acos; dims = 2))
    return [f(x, p) - p for f in prob.unfolding.invariants]
end

_hbm_call(prob, f, u, p, t) =
    !prob.autonomous && applicable(f, u, p, t) ? f(u, p, t) : f(u, p)

function _hbm_rhs(prob, u, p, t, aux)
    y = _hbm_call(prob, _hbm_field(prob), u, p, t)
    if prob isa PDEHarmonicBalanceProblem
        return _hbm_linear(prob.linear_op, u) + y
    end
    for j in eachindex(aux)
        y = y + aux[j] .* prob.unfolding.gradients[j](u, p)
    end
    return y
end

# The phase mesh is fixed while the physical sample times vary with ω.
function _hbm_samples(prob, disc, u, p)
    q = _hbm_unpack(prob, disc, u, p)
    _check_positive_real("omega", jet_coeff(q.omega, 0))
    n = disc.n_samples
    T = _scalar_float_type(eltype(u))
    U = hbm_to_time(q.a0, q.acos, q.asin, n)
    Δt = (2T(π) / n) / q.omega
    return q, U, Δt
end

# Common temporal part of the residual and its linearization. For the
# residual take v = q and δω = δα = 0. For the derivative take v = δq.
function _hbm_balance(prob, q, v, δω, δα, F, reference, constraints)
    d, H = size(q.acos)
    f = time_to_hbm(F, H)
    second = prob isa PDEHarmonicBalanceProblem && prob.second_order
    feedback = prob isa PDEHarmonicBalanceProblem && prob.amplitude_from_param
    E = promote_type(eltype(F), eltype(v.a0), typeof(q.omega))
    out = Vector{E}(undef, d*(2H+1) + prob.autonomous + length(constraints))
    out[1:d] .= .-f.a0
    for k in 1:H
        ω, dω = k*q.omega, k*δω
        for i in 1:d
            a, b = q.acos[i,k], q.asin[i,k]
            da, db = v.acos[i,k], v.asin[i,k]
            if second
                c = -ω^2 * da - 2ω*dω * a
                s = -ω^2 * db - 2ω*dω * b
                if feedback
                    c += q.aux[1] * (ω*db + dω*b) + δα*ω*b
                    s -= q.aux[1] * (ω*da + dω*a) + δα*ω*a
                end
            else
                c = ω*db + dω*b
                s = -ω*da - dω*a
            end
            out[k*d+i] = c - f.acos[i,k]
            out[(H+k)*d+i] = s - f.asin[i,k]
        end
    end
    n = d*(2H+1)
    prob.autonomous && (out[n+1] = _hbm_phase(prob, v, reference))
    out[n+prob.autonomous+1:end] .= constraints
    return out
end

"""
    hbm_residual(prob, disc, u_flat, p; reference = nothing)

Evaluate the time derivative minus the projected right-hand side in
the packed Fourier order of `pack_hbm`. Autonomous equations append
the phase, then any invariant constraints. Pass a packed reference or
an `HBMSolution` for integral phase. Taylor jets flow through synthesis,
pointwise evaluation and projection, so the series of
[Karkar (2012)](@cite:Karkar2012), pp. 81–82, can be computed directly
for smooth nonlinearities.

```jldoctest
julia> using WaveOrbits

julia> f = HarmonicBalanceProblem((u,p,t) -> [cos(t)]; state_dim = 1, autonomous = false);

julia> r = hbm_residual(f, HarmonicBalanceDiscretization(1), [0., 0., 1.], 0.);

julia> maximum(abs, r) < 1e-14
true
```
"""
function hbm_residual(prob::_HBMProblem, disc::HarmonicBalanceDiscretization,
                      u::AbstractVector, p; reference = nothing)
    q, U, Δt = _hbm_samples(prob, disc, u, p)
    F = similar(U, promote_type(eltype(U), typeof(p)))
    for j in axes(U, 2)
        F[:,j] .= _hbm_rhs(prob, view(U, :, j), p, (j-1)*Δt, q.aux)
    end
    return _hbm_balance(prob, q, q, zero(q.omega), zero(q.omega), F, reference,
                        _hbm_constraints(prob, q, p))
end

# Pointwise linearizations act before projection. The PDE path can apply
# both spatial operators without ever forming a state_dim × state_dim array.
function _hbm_point_jac(prob, u, p, t)
    J = _hbm_jac(prob)
    args = prob.autonomous ? (u, p) : (u, p, t)
    if !isnothing(J)
        applicable(J, args...) && return J(args...)
        return applicable(J, u, p) ? J(u, p) : nothing
    end
    prob isa PDEHarmonicBalanceProblem && return nothing
    T = eltype(u)
    A = Matrix{T}(undef, length(u), length(u))
    f(x) = _hbm_call(prob, prob.rhs, x, p, t)
    v = copy(u)
    for i in eachindex(u)
        h = cbrt(eps(T)) * max(one(T), abs(u[i]))
        v[i] = u[i] + h
        fp = collect(f(v))
        v[i] = u[i] - h
        fm = f(v)
        A[:,i] .= (fp .- fm) ./ (2h)
        v[i] = u[i]
    end
    return A
end

function _hbm_point_action(prob, A, u, p, t, v)
    J = _hbm_jac(prob)
    if !isnothing(A)
        y = A * v
    elseif !isnothing(J)
        y = prob.autonomous ? J(u, p, v) : J(u, p, t, v)
    else
        # First-order Taylor seeds also handle non-polynomial local forces.
        uj = ContinuationJet.(u, v, 1)
        f = _hbm_field(prob)
        y = jet_coeff.(_hbm_call(prob, f, uj, p, t), 1)
    end
    return prob isa PDEHarmonicBalanceProblem ? _hbm_linear(prob.linear_op, v) + y : y
end

function _hbm_parameter(prob, u, p, t)
    f, P = _hbm_field(prob), prob.param_jacobian
    T = eltype(u)
    if isnothing(P)
        if prob isa PDEHarmonicBalanceProblem
            q = ContinuationJet(p, one(p), 1)
            tq = prob.omega_from_param ? (t*p)/q : t
            return jet_coeff.(_hbm_call(prob, f, u, q, tq), 1)
        end
        # With prescribed frequency each column represents a fixed phase.
        h = cbrt(eps(T)) * max(one(T), abs(p))
        value(q) = _hbm_call(prob, f, u, q, prob.omega_from_param ? t*p/q : t)
        return (value(p+h) .- value(p-h)) ./ (2h)
    end
    r = _hbm_call(prob, P, u, p, t)
    fp = r isa Tuple ? r[1] : r
    !prob.omega_from_param && return fp
    ft = if r isa Tuple
        r[2]
    else
        jet_coeff.(_hbm_call(prob, f, u, p, ContinuationJet(t, one(t), 1)), 1)
    end
    return fp .- (t/p) .* ft
end

function _hbm_unfold_action!(y, unfolding, u, p, α, v, μ, dα)
    for j in eachindex(α)
        g = unfolding.gradients[j]
        y .+= dα[j] .* g(u, p)
        iszero(α[j]) && continue
        dg = if isnothing(unfolding.hessian_actions)
            jet_coeff.(g(ContinuationJet.(u, v, 1), ContinuationJet(p, μ, 1)), 1)
        else
            unfolding.hessian_actions[j](u, p, v, μ)
        end
        y .+= α[j] .* dg
    end
    return y
end

function _hbm_constraint_action(prob, q, p, v, μ)
    isempty(q.aux) && return similar(q.a0, 0)
    if prob isa PDEHarmonicBalanceProblem || isnothing(prob.unfolding.invariants)
        return [v.acos[prob.phase_component,1] - μ]
    end
    x = q.a0 + vec(sum(q.acos; dims = 2))
    dx = v.a0 + vec(sum(v.acos; dims = 2))
    xj, pj = ContinuationJet.(x, dx, 1), ContinuationJet(p, μ, 1)
    return [jet_coeff(f(xj, pj), 1) - μ for f in prob.unfolding.invariants]
end

function _hbm_linearization(prob, disc, u, p, reference)
    q, U, Δt = _hbm_samples(prob, disc, u, p)
    matrices = [_hbm_point_jac(prob, view(U, :, j), p, (j-1)*Δt) for j in axes(U, 2)]
    function action(du, μ)
        v = _hbm_unpack(prob, disc, du, μ)
        δω = prob.autonomous || prob.omega_from_param ? v.omega : zero(μ)
        δα = prob isa PDEHarmonicBalanceProblem && prob.amplitude_from_param ? v.aux[1] : zero(μ)
        V = hbm_to_time(v.a0, v.acos, v.asin, disc.n_samples)
        F = similar(U)
        for j in axes(U, 2)
            x, y = view(U, :, j), view(V, :, j)
            t = (j-1)*Δt
            dest = view(F, :, j)
            dest .= _hbm_point_action(prob, matrices[j], x, p, t, y)
            if !iszero(μ)
                dest .+= μ .* _hbm_parameter(prob, x, p, t)
            end
            if prob isa HarmonicBalanceProblem && !isempty(q.aux)
                _hbm_unfold_action!(dest, prob.unfolding, x, p, q.aux, y, μ, v.aux)
            end
        end
        extra = _hbm_constraint_action(prob, q, p, v, μ)
        return _hbm_balance(prob, q, v, δω, δα, F, reference, extra)
    end
    return action
end

function _hbm_columns(action, u::AbstractVector{T}, n) where {T}
    J = Matrix{T}(undef, n, n)
    v = zeros(T, length(u))
    for j in 1:n
        v[j] = one(T)
        J[:,j] .= view(action(v, zero(T)), 1:n)
        v[j] = zero(T)
    end
    return J
end

"""
    hbm_jacobian(prob, disc, u_flat, p; reference = nothing)

Return `(J_u, J_p)` for the alternating frequency–time projection.
Differentiate temporal factors and phase analytically. Synthesize a
variation, apply the pointwise linearization, then project, consistent
with [Karkar (2012)](@cite:Karkar2012), Sections 3.2 and 4.3. Missing
ODE derivatives use centered differences. Missing PDE derivatives use
first-order Taylor seeds to retain matrix-free actions.

```jldoctest
julia> using WaveOrbits

julia> f = HarmonicBalanceProblem((u,p,t) -> [p-u[1]]; state_dim = 1, autonomous = false);

julia> A, b = hbm_jacobian(f, HarmonicBalanceDiscretization(1), zeros(3), 0.);

julia> A ≈ [1 0 0; 0 1 1; 0 -1 1] && b ≈ [-1, 0, 0]
true
```
"""
function hbm_jacobian(prob::_HBMProblem, disc::HarmonicBalanceDiscretization,
                      u::AbstractVector{T}, p; reference = nothing) where {T<:AbstractFloat}
    action = _hbm_linearization(prob, disc, u, T(p), reference)
    return _hbm_columns(action, u, length(u)), action(zeros(T, length(u)), one(T))
end

"""
    build_zero_problem(prob::Union{HarmonicBalanceProblem,PDEHarmonicBalanceProblem},
                       disc::HarmonicBalanceDiscretization; guess = nothing)

Return a `WaveContinuation.ZeroProblem` with the packed Fourier residual,
its dense Jacobian and a matrix-free directional derivative for
`KrylovBordered`. Pass `guess` to fix the reference in integral phase.
Taylor continuation uses the original equations, including smooth
nonpolynomial terms, with the series convention of
[Karkar (2012)](@cite:Karkar2012), pp. 81–82.

```jldoctest
julia> using WaveOrbits

julia> f = PDEHarmonicBalanceProblem(v -> -v, (u,p) -> u.^3; state_dim = 1);

julia> z = build_zero_problem(f, HarmonicBalanceDiscretization(2));

julia> !isnothing(z.jvp)
true
```
"""
function build_zero_problem(prob::_HBMProblem, disc::HarmonicBalanceDiscretization;
                            guess = nothing)
    reference = if prob.autonomous && prob.phase_mode === :integral
        isnothing(guess) && throw(ArgumentError("Integral phase needs a reference guess."))
        _hbm_guess(prob, disc, guess)
    end
    residual(u, p) = hbm_residual(prob, disc, u, p; reference)
    jacobian(u, p) = hbm_jacobian(prob, disc, u, p; reference)
    jvp(u, p, v, μ) = _hbm_linearization(prob, disc, u, p, reference)(v, μ)
    return ZeroProblem(residual; jacobian, jvp, parameter_name = prob.parameter_name,
                       monitors = prob.monitors)
end

"""
    solve_hbm(prob, disc, guess, p; maxiter = 25, tol = nothing)

Correct a packed vector, `(a0, acos, asin, omega[, aux])` or previous
`HBMSolution` at parameter `p` by damped Newton iteration. With
`autonomous = false`, pass `(a0, acos, asin)` for a frequency set by
`prob.omega` or by `p` when `omega_from_param = true`. For autonomous
problems this three-tuple starts the frequency at `prob.omega` in the
coefficient precision. Omitted unfolding variables start at zero.
The final `tail_ratio` compares the
largest harmonic amplitude in the last eighth to the largest amplitude
including the mean. Check both this ratio and `residual_norm` when
increasing the truncation order of [Karkar (2012)](@cite:Karkar2012),
Chapter 5.

```jldoctest
julia> using WaveOrbits

julia> f = HarmonicBalanceProblem((u,p,t) -> [cos(t) - u[1]]; state_dim = 1, autonomous = false);

julia> s = solve_hbm(f, HarmonicBalanceDiscretization(2), zeros(5), 0.);

julia> s.converged && only(hbm_evaluate(s, 0)) ≈ 0.5
true
```
"""
function solve_hbm(prob::_HBMProblem, disc::HarmonicBalanceDiscretization, guess, p;
                   maxiter = 25, tol = nothing)
    u = _hbm_guess(prob, disc, guess)
    T = float(eltype(u))
    z = build_zero_problem(prob, disc; guess = u)
    frequency_index = prob.state_dim * (2disc.harmonics+1) + 1
    admissible(v) = !prob.autonomous || v[frequency_index] > zero(T)
    v, err, ok = _orbit_newton(z, collect(T, u), T(p), maxiter, tol; admissible)
    q = _hbm_unpack(prob, disc, v, T(p))
    amplitudes = hypot.(q.acos, q.asin)
    scale = max(maximum(abs, q.a0), maximum(amplitudes))
    H = disc.harmonics
    tail = iszero(scale) ? zero(T) : maximum(view(amplitudes, :, H-cld(H,8)+1:H)) / scale
    return HBMSolution(H, q.a0, q.acos, q.asin, q.omega, T(p); aux_params = q.aux,
                       residual_norm = err, tail_ratio = tail, converged = ok,
                       n_samples = disc.n_samples)
end

# Back-substitute through a real quasi-triangular Schur factor. One vector
# suffices for a conjugate pair because both have the same harmonic energy.
function _hill_vector(R::Matrix{T}, Z, σ, j, last, small) where {T}
    v = zeros(Complex{T}, size(R, 1))
    if last == j
        v[j] = one(T)
    elseif abs(R[j,last]) >= abs(R[last,j])
        v[j], v[last] = R[j,last], σ - R[j,j]
    else
        v[j], v[last] = σ - R[last,last], R[last,j]
    end
    i = j - 1
    while i > 0
        paired = i > 1 && !iszero(R[i,i-1])
        lo = paired ? i-1 : i
        for k in lo:i, l in i+1:last
            v[k] -= R[k,l] * v[l]
        end
        # Bound the inverse of a nearly singular pivot for repeated roots.
        a = R[lo,lo] - σ
        if paired
            b, c, d = R[lo,i], R[i,lo], R[i,i] - σ
            det = a*d - b*c
            floor_det = small * max(abs(a), abs(b), abs(c), abs(d), small)
            abs(det) < floor_det && (det = complex(floor_det))
            v[lo], v[i] = (d*v[lo] - b*v[i])/det, (a*v[i] - c*v[lo])/det
        else
            v[i] /= abs(a) < small ? complex(small) : a
        end
        i = lo - 1
    end
    v ./= norm(v)
    return Z * v
end

# The positive and negative Fourier coefficients are (a ∓ ib)/2. Their
# combined energy is (|a|² + |b|²)/2. Penalise both the mean absolute
# harmonic index and displacement of the energy centroid from zero.
function _hill_score(v::Vector{Complex{T}}, d, H) where {T}
    energy = 2sum(abs2, view(v, 1:d))
    moment, center = zero(T), zero(T)
    for k in 1:H, i in 1:d
        a, b = v[k*d+i], v[(H+k)*d+i]
        e = abs2(a) + abs2(b)
        energy += e
        moment += k * e
        center += 2k * imag(conj(a)*b)
    end
    return (moment + abs(center)) / energy
end

function _hill_shift(a::Complex{T}, b::Complex{T}, ω) where {T}
    tol = sqrt(eps(T))
    abs(real(a) - real(b)) <= tol * max(ω, abs(real(a)), abs(real(b))) || return false
    for Δ in (imag(a) - imag(b), imag(a) + imag(b))
        k = round(Δ/ω)
        !iszero(k) && abs(Δ - k*ω) <= tol * ω && return true
    end
    return false
end

# Choose whole real Schur blocks. If a ladder contains coincident physical
# modes, retain multiplicity by admitting the best remaining blocks.
function _hill_select(modes, d, ω::T) where {T}
    sort!(modes; by = m -> (m.score, abs(imag(m.σ))))
    distinct = empty(modes)
    for m in modes
        any(q -> _hill_shift(m.σ, q.σ, ω), distinct) || push!(distinct, m)
    end
    for candidates in (distinct, modes)
        singles = filter(m -> !m.pair, candidates)
        pairs = filter(m -> m.pair, candidates)
        best, count = T(Inf), -1
        for k in 0:min(length(pairs), d ÷ 2)
            r = d - 2k
            r > length(singles) && continue
            cost = sum(i -> singles[i].score, 1:r; init = zero(T)) +
                   2sum(i -> pairs[i].score, 1:k; init = zero(T))
            if cost < best
                best, count = cost, k
            end
        end
        count < 0 && continue
        result = Complex{T}[singles[i].σ for i in 1:d-2count]
        for i in 1:count
            σ = pairs[i].σ
            y = abs(rem(imag(σ), ω, RoundNearest))
            tol = 32eps(T) * max(ω, abs(imag(σ)))
            y <= tol && (y = zero(T))
            # At the identified ends of the strip use the positive endpoint.
            if abs(y - ω/2) <= tol
                push!(result, complex(real(σ), ω/2), complex(real(σ), ω/2))
            else
                push!(result, complex(real(σ), -y), complex(real(σ), y))
            end
        end
        return sort!(result; by = z -> (real(z), imag(z)))
    end
    error("Could not isolate a complete set of Hill modes.")
end

"""
    hill_floquet_exponents(prob::HarmonicBalanceProblem, sol::HBMSolution{T};
                           disc = nothing, n_samples = nothing)

Return the `d` Floquet exponents `σ` in inverse time units as a
`Vector{Complex{T}}`, sorted by increasing real part and then imaginary
part. The multipliers are `μ = exp(σ T)` for physical period `T`.
For a perturbation `exp(σt) v(t)` with periodic `v` the real Fourier Hill matrix represents
`fᵤ(t)v − v′`. Its mass matrix is the identity in the normalized Fourier
projection. This is the real form of the eigenproblem of
[Lazarus and Thomas (2010)](@cite:Lazarus2010), Eq. (13). Free frequency,
phase and invariant rows are excluded.

Rank eigenvectors by their harmonic energy distribution, retaining
conjugate pairs together and removing frequency shifts before folding
into `−ω/2 < Im(σ) ⩽ ω/2`. Both strip edges represent the same multiplier.
In one dimension the mean Jacobian identifies the physical real root.
Check convergence as the harmonic order and sample count increase,
especially for nearly coincident exponents and at strip edges.

The time grid defaults to `sol.n_samples` or, for a manually constructed
solution without this information, the default HBM grid. Override it with
a matching-order `disc` or an explicit `n_samples`.

```jldoctest
julia> using WaveOrbits

julia> f = HarmonicBalanceProblem((u,p,t) -> -u; state_dim = 1, autonomous = false);

julia> s = HBMSolution(1, [0.], zeros(1,1), zeros(1,1), 1., 0.);

julia> only(hill_floquet_exponents(f, s)) ≈ -1
true
```
"""
function hill_floquet_exponents(prob::HarmonicBalanceProblem, sol::HBMSolution{T};
                               disc = nothing, n_samples = nothing) where {T}
    d, H = sol.state_dim, sol.harmonics
    d == prob.state_dim || throw(DimensionMismatch("Wrong Hill state dimension."))
    if !isnothing(disc)
        disc.harmonics == H || throw(DimensionMismatch("Match the solution harmonic order."))
        isnothing(n_samples) || n_samples == disc.n_samples ||
            throw(ArgumentError("Conflicting Hill sample counts."))
    else
        isnothing(n_samples) && sol.n_samples > 0 && (n_samples = sol.n_samples)
        disc = HarmonicBalanceDiscretization(H; n_samples)
    end
    u = _hbm_guess(prob, disc, sol)
    n = d * (2H+1)
    action = _hbm_linearization(prob, disc, u, sol.parameter, sol)
    hill = -_hbm_columns(action, u, n)
    sch = _generic_real_schur(hill)
    small = eps(T) * maximum(abs, sch.T_mat)
    modes = NamedTuple{(:σ, :score, :pair),Tuple{Complex{T},T,Bool}}[]
    j = 1
    while j <= n
        σ = sch.values[j]
        pair = !iszero(imag(σ))
        v = _hill_vector(sch.T_mat, sch.Z, σ, j, j+pair, small)
        score = _hill_score(v, d, H)
        push!(modes, (; σ, score, pair))
        j += 1 + pair
    end
    if d == 1
        # Scalar periodic growth is the mean of fᵤ. At low order, extra
        # real roots can have more central energy than the physical mode.
        best = argmin(m -> (abs(m.σ - hill[1,1]), m.score), filter(m -> !m.pair, modes))
        return Complex{T}[best.σ]
    end
    return _hill_select(modes, d, sol.omega)
end
