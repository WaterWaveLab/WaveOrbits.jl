# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

export RationalChebyshevTB, RationalChebyshevTL, UltrasphericalBVP,
       spectral_nodes, spectral_diff_matrix, spectral_quadrature_weights,
       spectral_coefficients, spectral_evaluate, chebyshev_coefficients,
       chebyshev_values, ultraspherical_diff, ultraspherical_convert,
       chebyshev_multiply, ultraspherical_linear_bvp, SpectralBVPProblem,
       build_zero_problem, solve_spectral_bvp

"""
    RationalChebyshevTB(N; L = 1.0, parity = :full, T = Float64)

Choose `N` interior points on the line with `x = L cot(θ)` and modes
`cos(kθ)` as in [Boyd (2001)](@cite:Boyd2001), pp. 357–360. The full grid
has `θⱼ = π(2j − 1)/(2N)`. With `:even` or `:odd` the nodes are the positive
half of a `2N` grid and the degrees are respectively `0,2,…` or `1,3,…`.
The scale `L` is a positive length in the same units as `x`.

```jldoctest
julia> using WaveOrbits

julia> all(>(0), spectral_nodes(RationalChebyshevTB(8; parity = :even)))
true
```
"""
struct RationalChebyshevTB{T<:AbstractFloat} <: AbstractSpectralBasis
    N::Int
    L::T
    parity::Symbol
    function RationalChebyshevTB(N::Integer; L = 1.0, parity::Symbol = :full,
                                 T::Type{<:AbstractFloat} = Float64)
        parity in (:full, :even, :odd) || throw(ArgumentError("Use :full, :even or :odd."))
        new{T}(_check_positive_int("N", N), _check_positive_real("L", T(L)), parity)
    end
end

"""
    RationalChebyshevTL(N; L = 1.0, T = Float64)

Use the half-line basis of [Boyd (1987)](@cite:Boyd1987) and
[Boyd (2001)](@cite:Boyd2001), p. 369. The length `L` sets the scale of
`x = L(1 + ξ)/(1 − ξ)` on the increasing interior Gauss grid. The value
at zero is the alternating sum of the coefficients.

```jldoctest
julia> using WaveOrbits

julia> x = spectral_nodes(RationalChebyshevTL(7; L = 2));

julia> issorted(x) && first(x) > 0 && x[4] ≈ 2
true
```
"""
struct RationalChebyshevTL{T<:AbstractFloat} <: AbstractSpectralBasis
    N::Int
    L::T
    function RationalChebyshevTL(N::Integer; L = 1.0, T::Type{<:AbstractFloat} = Float64)
        new{T}(_check_positive_int("N", N), _check_positive_real("L", T(L)))
    end
end

"""
    UltrasphericalBVP(N; domain = (-1.0, 1.0), T = Float64)

Choose `N ⩾ 2` Chebyshev extrema, ordered from the right endpoint to the
left. Use nodal values for nonlinear problems and Chebyshev coefficients
for the linear solver of [Olver and Townsend (2013)](@cite:Olver2013),
Sections 2–3.

```jldoctest
julia> using WaveOrbits

julia> spectral_nodes(UltrasphericalBVP(3; domain = (0, 2))) == [2, 1, 0]
true
```
"""
struct UltrasphericalBVP{T<:AbstractFloat} <: AbstractSpectralBasis
    N::Int
    domain::Tuple{T,T}
    function UltrasphericalBVP(N::Integer; domain = (-1.0, 1.0),
                               T::Type{<:AbstractFloat} = Float64)
        length(domain) == 2 || throw(ArgumentError("Give two endpoints."))
        a, b = T.(domain)
        isfinite(b - a) && a < b || throw(ArgumentError("Give finite increasing endpoints."))
        basis = new{T}(_check_positive_int("N", N; min_val = 2), (a, b))
        x = spectral_nodes(basis)
        all(j -> x[j] > x[j+1], 1:basis.N-1) ||
            throw(ArgumentError("Increase precision to separate the physical Chebyshev nodes."))
        return basis
    end
end

_tb_length(b::RationalChebyshevTB) = b.parity === :full ? b.N : 2b.N
_gauss_fraction(::Type{T}, j, n) where {T} = T(2j - 1) / (2n)
_halfspan(b::UltrasphericalBVP) = (last(b.domain) - first(b.domain)) / 2

"""
    spectral_nodes(basis)

Return physical abscissas in the order used for residuals and transforms.
The whole-line and finite grids descend, while the half-line grid ascends
([Boyd (2001)](@cite:Boyd2001), Chapter 17,
[Olver and Townsend (2013)](@cite:Olver2013), p. 467).

```jldoctest
julia> using WaveOrbits

julia> x = spectral_nodes(RationalChebyshevTB(5));

julia> all(isfinite, x) && x ≈ -reverse(x)
true
```
"""
function spectral_nodes(b::RationalChebyshevTB{T}) where {T}
    n = _tb_length(b)
    return map(1:b.N) do j
        s, c = sincospi(_gauss_fraction(T, j, n))
        b.L * c / s
    end
end
function spectral_nodes(b::RationalChebyshevTL{T}) where {T}
    # The half-angle form avoids cancellation at both ends of the line.
    return map(1:b.N) do j
        s, c = sincospi(_gauss_fraction(T, j, b.N) / 2)
        b.L * (s / c)^2
    end
end
function spectral_nodes(b::UltrasphericalBVP{T}) where {T}
    a, z = b.domain
    x = [a + _halfspan(b) * (1 + cospi(T(j) / (b.N - 1))) for j in 0:b.N-1]
    x[1], x[end] = z, a
    return x
end

# Compute the cosine transform with unhalved constant coefficient. On a
# Lobatto grid both the data endpoints and the two terminal modes have
# half weight. A Gauss grid has only the constant mode at half weight.
function _cheb_transform(v::AbstractVector, grid, inverse)
    grid in (:lobatto, :gauss) || throw(ArgumentError("Use :lobatto or :gauss."))
    n = _check_positive_int("number of entries", length(v))
    T = _scalar_float_type(eltype(v))
    E = promote_type(T, eltype(v))
    n == 1 && return collect(E, v)
    lobatto = grid === :lobatto
    m = lobatto ? n - 1 : n
    if E === Float64 || E === Float32
        u = collect(E, v)
        if inverse
            u[1] *= 2
            lobatto && (u[end] *= 2)
            return FFTW.r2r(u, lobatto ? FFTW.REDFT00 : FFTW.REDFT01) ./ 2
        end
        a = FFTW.r2r(u, lobatto ? FFTW.REDFT00 : FFTW.REDFT10) ./ m
        a[1] /= 2
        lobatto && (a[end] /= 2)
        return a
    end
    out = zeros(E, n)
    for j in 1:n
        θ = lobatto ? T(j - 1) / m : _gauss_fraction(T, j, n)
        w = lobatto && (j == 1 || j == n) ? one(T) / 2 : one(T)
        for k in 1:n
            c = cospi((k - 1) * θ)
            if inverse
                out[j] += c * v[k]
            else
                out[k] += (w * c) * v[j]
            end
        end
    end
    if !inverse
        out .*= T(2) / m
        out[1] /= 2
        lobatto && (out[end] /= 2)
    end
    return out
end

"""
    chebyshev_coefficients(values; grid = :lobatto)

Transform descending extrema (`:lobatto`, DCT-I) or roots (`:gauss`,
DCT-II) to increasing powers of the Chebyshev basis. The weights in
Eq. (2.2) of [Olver and Townsend (2013)](@cite:Olver2013), p. 467,
are interchanged in print. Use `1/π` for the mean and `2/π` for the
positive degrees, with the terminal DCT-I mode counted once.

```jldoctest
julia> using WaveOrbits

julia> chebyshev_coefficients([3., 2., 1.]) ≈ [2, 1, 0]
true
```
"""
chebyshev_coefficients(values::AbstractVector; grid = :lobatto) =
    _cheb_transform(values, grid, false)

"""
    chebyshev_values(coeffs; grid = :lobatto)

Evaluate a series with ordinary constant term at descending extrema
or at descending roots (`grid = :gauss`). This inverts the interpolation
in [Olver and Townsend (2013)](@cite:Olver2013), Eq. (2.4).

```jldoctest
julia> using WaveOrbits

julia> chebyshev_values([2., 1., 0.]) ≈ [3, 2, 1]
true
```
"""
chebyshev_values(coeffs::AbstractVector; grid = :lobatto) =
    _cheb_transform(coeffs, grid, true)

"""
    spectral_coefficients(basis, values)

Return coefficients in increasing mode order, restricted to the chosen
parity for [Boyd (2001)](@cite:Boyd2001)'s whole-line basis. Pass a
vector or a matrix with one row per state component. The finite grid uses
[Olver and Townsend (2013)](@cite:Olver2013)'s Chebyshev expansion.

```jldoctest
julia> using WaveOrbits

julia> b = RationalChebyshevTB(5; parity = :odd); x = spectral_nodes(b);

julia> spectral_coefficients(b, x ./ sqrt.(1 .+ x.^2)) ≈ [1, 0, 0, 0, 0]
true
```
"""
function spectral_coefficients(b::AbstractSpectralBasis, v::AbstractVector)
    length(v) == b.N || throw(DimensionMismatch("Supply one value at each spectral node."))
    b isa UltrasphericalBVP && return chebyshev_coefficients(v)
    b isa RationalChebyshevTL && return chebyshev_coefficients(reverse(v); grid = :gauss)
    b.parity === :full && return chebyshev_coefficients(v; grid = :gauss)
    even = b.parity === :even
    a = chebyshev_coefficients(vcat(v, even ? reverse(v) : -reverse(v)); grid = :gauss)
    return a[(even ? 1 : 2):2:end]
end
function spectral_coefficients(b::AbstractSpectralBasis, values::AbstractMatrix)
    return permutedims(reduce(hcat, [spectral_coefficients(b, row) for row in eachrow(values)]))
end

_spectral_angle(b::RationalChebyshevTB{T}, x) where {T} = atan(b.L, T(x))
function _spectral_angle(b::RationalChebyshevTL{T}, x) where {T}
    x >= 0 || throw(DomainError(x, "A half-line coordinate must be nonnegative."))
    return 2atan(sqrt(b.L), sqrt(T(x)))
end
function _spectral_angle(b::UltrasphericalBVP{T}, x) where {T}
    a, z = b.domain
    a <= x <= z || throw(DomainError(x, "Point outside the finite domain."))
    return acos(clamp((T(x) - a) / _halfspan(b) - 1, -one(T), one(T)))
end

"""
    spectral_evaluate(sol::SpectralOrbitSolution, x)

Return all state components at physical coordinate `x`. The rational
maps of [Boyd (2001)](@cite:Boyd2001), Chapter 17, also permit evaluating
the appropriate limits at infinity. Finite intervals include both ends.

```jldoctest
julia> using WaveOrbits

julia> b = UltrasphericalBVP(3); x = spectral_nodes(b); u = reshape(x, 1, :);

julia> sol = SpectralOrbitSolution(b, x, u, spectral_coefficients(b, u), 0.0);

julia> only(spectral_evaluate(sol, 0.5)) ≈ 0.5
true
```
"""
function spectral_evaluate(sol::SpectralOrbitSolution, x::Real)
    b = sol.basis
    θ = _spectral_angle(b, x)
    degrees = if b isa RationalChebyshevTB && b.parity !== :full
        (b.parity === :even ? 0 : 1):2:(2b.N - 1)
    else
        0:b.N-1
    end
    return sol.coefficients * [cos(k * θ) for k in degrees]
end

# Integrate the interpolant of the transformed integrand. Even Chebyshev
# moments equal 2/(1-k²) and all odd moments vanish.
function _cheb_weights(::Type{T}, n, lobatto) where {T}
    m = lobatto ? n - 1 : n
    moments = zeros(T, n)
    for k in 0:2:n-1
        moments[k + 1] = T(2) / (1 - k^2)
    end
    moments[1] /= 2
    lobatto && (moments[end] /= 2)
    w = chebyshev_values(moments; grid = lobatto ? :lobatto : :gauss) .* (T(2) / m)
    if lobatto
        w[1] /= 2
        w[end] /= 2
    end
    return w
end

"""
    spectral_quadrature_weights(basis)

Return weights for integration against physical `dx`. Apply them only to
integrable functions. The reduced whole-line grids include both halves
for even integrands such as squared norms. An odd integrand integrates
to zero by symmetry. The maps follow [Boyd (2001)](@cite:Boyd2001),
Sections 17.7 and 17.11.

```jldoctest
julia> using WaveOrbits

julia> b = RationalChebyshevTB(16; L = 2); x = spectral_nodes(b);

julia> sum(spectral_quadrature_weights(b) ./ (4 .+ x.^2)) ≈ π/2
true
```
"""
function spectral_quadrature_weights(b::RationalChebyshevTB{T}) where {T}
    n = _tb_length(b)
    return [(T(π) * b.L / b.N) / sinpi(_gauss_fraction(T, j, n))^2 for j in 1:b.N]
end
function spectral_quadrature_weights(b::RationalChebyshevTL{T}) where {T}
    # The Jacobian is L/(2 cos⁴(θ/2)). Scale by the length only once.
    w = _cheb_weights(T, b.N, false)
    for j in eachindex(w)
        c = cospi(_gauss_fraction(T, j, b.N) / 2)
        w[j] = b.L * ((w[j] / 2) / c^4)
    end
    return w
end
spectral_quadrature_weights(b::UltrasphericalBVP{T}) where {T} =
    _halfspan(b) .* _cheb_weights(T, b.N, true)

# Differentiate the cardinal polynomials in ξ, then apply the chain rule.
# Their barycentric weights have alternating signs. On the Gauss grid the
# absolute weights are sin(θ), on the extrema grid only the endpoints differ.
function _spectral_grid(b::UltrasphericalBVP{T}) where {T}
    n = b.N
    ξ = [cospi(T(j) / (n - 1)) for j in 0:n-1]
    w = [isodd(j) ? one(T) : -one(T) for j in 1:n]
    w[1] /= 2
    w[end] /= 2
    return ξ, w
end
function _spectral_grid(b::Union{RationalChebyshevTB{T},RationalChebyshevTL{T}}) where {T}
    n = b isa RationalChebyshevTB ? _tb_length(b) : b.N
    ξ, w = Vector{T}(undef, n), Vector{T}(undef, n)
    for j in 1:n
        s, c = sincospi(_gauss_fraction(T, j, n))
        ξ[j] = b isa RationalChebyshevTB ? c : -c
        w[j] = isodd(j) ? s : -s
    end
    return ξ, w
end

# These four numbers are the physical derivatives of the inverse map ξ(x).
function _inverse_derivatives(b::RationalChebyshevTB, ξ, s)
    r = s / b.L
    return (s^2*r, -3ξ*s^2*r^2, (15ξ^2-3)*s^2*r^3, (45-105ξ^2)*ξ*s^2*r^4)
end
function _inverse_derivatives(b::RationalChebyshevTL, ξ, s)
    h = ξ > 0 ? s^2 / (1 + ξ) : 1 - ξ
    r = h / (2b.L)
    return (h*r, -2h*r^2, 6h*r^3, -24h*r^4)
end
_inverse_derivatives(b::UltrasphericalBVP, ξ, s) =
    (inv(_halfspan(b)), zero(ξ), zero(ξ), zero(ξ))

# A rounded diagonal alone cannot cancel a row whose largest entries
# exceed 1/eps(T). Apply each dense row to differences from its own node.
# The odd subspace on the half-grid does not contain the constant mode.
struct _SpectralDerivative{T} <: AbstractMatrix{T}
    entries::Matrix{T}
end
Base.size(D::_SpectralDerivative) = size(D.entries)
Base.getindex(D::_SpectralDerivative, i::Int, j::Int) = D.entries[i, j]
Base.copy(D::_SpectralDerivative) = _SpectralDerivative(copy(D.entries))

function _zero_sum_derivative(A::Matrix{T}) where {T}
    for i in axes(A, 1)
        A[i,i] = zero(T)
        A[i,i] = -sum(view(A, i, :))
    end
    return _SpectralDerivative(A)
end

function Base.:*(D::_SpectralDerivative{T}, u::AbstractVector{S}) where {T,S<:Number}
    axes(u, 1) == axes(D, 2) || throw(DimensionMismatch("Supply one value per spectral node."))
    E = promote_type(T, S)
    result = zeros(E, length(u))
    for j in axes(D, 2), i in axes(D, 1)
        i == j && continue
        result[i] += D.entries[i,j] * (u[j] - u[i])
    end
    return result
end

Base.:*(A::_SpectralDerivative, B::_SpectralDerivative) =
    _zero_sum_derivative(A.entries * B.entries)

function _spectral_derivatives(b, order)
    ξ, w = _spectral_grid(b)
    T, n = eltype(ξ), length(ξ)
    length(unique(ξ)) == n || throw(ArgumentError("Increase precision to separate the nodes."))
    D = ntuple(_ -> zeros(T, b.N, b.N), order)
    # Differentiate (ξ-ξⱼ)ℓⱼ(ξ) = (wⱼ/wᵢ)(ξ-ξᵢ)ℓᵢ(ξ) at node i.
    # The diagonal follows from the derivative of the partition of unity.
    row = zeros(T, n)
    for i in 1:b.N
        a, c, e, g = _inverse_derivatives(b, ξ[i], abs(w[i]))
        chain = ((a,), (c, a^2), (e, 3a*c, a^3),
                 (g, 4a*e + 3c^2, 6a^2*c, a^4))
        fill!(row, zero(T))
        row[i] = one(T)
        for r in 1:order
            diag = row[i]
            row[i] = zero(T)
            for j in 1:n
                j == i && continue
                row[j] = r * (w[j] / w[i] * diag - row[j]) / (ξ[i] - ξ[j])
            end
            row[i] = -sum(row)
            for j in 1:b.N
                val = row[j]
                if b.N < n
                    val += b.parity === :even ? row[n+1-j] : -row[n+1-j]
                end
                for m in r:order
                    D[m][i, j] += chain[m][r] * val
                end
            end
        end
    end
    return b isa RationalChebyshevTB && b.parity === :odd ? D : map(_zero_sum_derivative, D)
end

"""
    spectral_diff_matrix(basis, order)

Map nodal values to physical derivatives of the interpolant for integer
orders one through four. Derivatives of the maps in
[Boyd (2001)](@cite:Boyd2001), Eqs. (17.38) and (17.61), act before
parity reduction. Each differentiation therefore retains the correct
parity, even for odd orders on a reduced grid. On grids containing the
constant mode, the dense operator acts on nodal differences to annihilate
constants exactly. Use `Matrix(D)` for a mutable matrix of its entries.

```jldoctest
julia> using WaveOrbits

julia> b = UltrasphericalBVP(9); x = spectral_nodes(b);

julia> spectral_diff_matrix(b, 2) * x.^3 ≈ 6x
true
```
"""
function spectral_diff_matrix(b::AbstractSpectralBasis, order::Integer)
    1 <= order <= 4 && !(order isa Bool) || throw(ArgumentError("Choose order 1 through 4."))
    return last(_spectral_derivatives(b, Int(order)))
end

"""
    ultraspherical_diff(T, N, λ)

Build the sparse `N × N` differentiation operator from Chebyshev modes
to `C⁽λ⁾` modes on `[-1,1]`. The only nonzero entry of column `k+1`
for `k ⩾ λ > 0` is `2^(λ−1) (λ−1)! k` at row `k−λ+1`
([Olver and Townsend (2013)](@cite:Olver2013), p. 474). Order zero
returns the identity.

```jldoctest
julia> using WaveOrbits

julia> ultraspherical_diff(Float64, 4, 2) * [0, 0, 1, 2] == [4, 12, 0, 0]
true
```
"""
function ultraspherical_diff(::Type{T}, N::Integer, λ::Integer) where {T<:AbstractFloat}
    n = _check_positive_int("N", N)
    k = _check_positive_int("λ", λ; min_val = 0)
    k == 0 && return sparse(1:n, 1:n, ones(T, n), n, n)
    k >= n && return spzeros(T, n, n)
    scale = one(T)
    for j in 1:k-1
        scale *= 2j
    end
    return sparse(1:n-k, k+1:n, scale .* (k:n-1), n, n)
end

"""
    ultraspherical_convert(T, N, λ)

Convert `N` coefficients of order `λ` to order `λ+1` using the diagonal
and second superdiagonal of [Olver and Townsend (2013)](@cite:Olver2013),
pp. 469 and 474. Order zero denotes the Chebyshev basis.

```jldoctest
julia> using WaveOrbits

julia> ultraspherical_convert(Float64, 3, 0) * [2, 4, 6] == [-1, 2, 3]
true
```
"""
function ultraspherical_convert(::Type{T}, N::Integer, λ::Integer) where {T<:AbstractFloat}
    n = _check_positive_int("N", N)
    k = _check_positive_int("λ", λ; min_val = 0)
    a = k == 0 ? fill(one(T)/2, n) : [T(k)/(k+j) for j in 0:n-1]
    a[1] = one(T)
    return sparse(vcat(1:n, 1:n-2), vcat(1:n, 3:n), vcat(a, -a[3:end]), n, n)
end

"""
    chebyshev_multiply(a_coeffs, N)

Return the leading `N × N` block of multiplication by a Chebyshev
series. The two contributions from `2TⱼTₖ = Tⱼ₊ₖ + T_|j−k|` form the
Toeplitz and Hankel terms of [Olver and Townsend (2013)](@cite:Olver2013),
pp. 468–469. Modes outside the block are discarded without aliasing.

```jldoctest
julia> using WaveOrbits

julia> chebyshev_multiply([0., 1.], 3) * [0, 1, 0] == [0.5, 0, 0.5]
true
```
"""
function chebyshev_multiply(a_coeffs::AbstractVector, N::Integer)
    n = _check_positive_int("N", N)
    E = eltype(a_coeffs)
    T = E <: ContinuationJet ? promote_type(E, _scalar_float_type(E)) : float(E)
    rows, cols, vals = Int[], Int[], T[]
    for k in 0:min(length(a_coeffs)-1, 2n-2)
        a = T(a_coeffs[k+1]) / 2
        iszero(a) && continue
        for j in 0:n-1
            for r in (k+j, abs(k-j))
                if r < n
                    push!(rows, r+1)
                    push!(cols, j+1)
                    push!(vals, a)
                end
            end
        end
    end
    return sparse(rows, cols, vals, n, n)
end

# Multiplication by a Chebyshev expansion on C⁽λ⁾ coefficients. Evaluate
# Tₖ(X) recursively using the tridiagonal operator X of multiplication by ξ.
# The caller pads the workspace to retain terms which later move down.
function _ultra_product(a::Vector{T}, n, λ) where {T}
    λ == 0 && return chebyshev_multiply(a, n)
    prev = ultraspherical_diff(T, n, 0)
    M = a[1] * prev
    length(a) == 1 && return M
    lower = [T(j+1)/(2(j+λ)) for j in 0:n-2]
    upper = [T(j+2λ-1)/(2(j+λ)) for j in 1:n-1]
    X = sparse(vcat(2:n, 1:n-1), vcat(1:n-1, 2:n), vcat(lower, upper), n, n)
    curr = X
    M += a[2] * curr
    for k in 3:length(a)
        prev, curr = curr, 2 * (X * curr) - prev
        M += a[k] * curr
    end
    return M
end

function _ultra_data(f, x::Vector{T}, count) where {T}
    if f isa Number
        return T[f]
    elseif f isa AbstractVector
        isempty(f) && throw(ArgumentError("Give at least one coefficient."))
        return collect(T, f)
    end
    a = chebyshev_coefficients(T[f(t) for t in x])[1:count]
    cutoff = 4eps(T) * maximum(abs, a)
    lastmode = findlast(c -> abs(c) > cutoff, a)
    return a[1:something(lastmode, 1)]
end

"""
    ultraspherical_linear_bvp(coeff_funcs_or_vecs, rhs_func_or_vec, bc_rows, bc_vals;
                              domain = (-1.0, 1.0), N = 32, T = Float64)

Return `N` Chebyshev coefficients solving `∑ aⱼ(x) u⁽ʲ⁾(x) = f(x)`.
Supply `(a₀, …, aₖ)` in increasing derivative order. Each entry and the
right-hand side may be a constant, a physical-coordinate function or a
vector of Chebyshev coefficients. Functions are sampled on an oversampled
grid of `max(4N, N+32)` extrema before projection. Supply `k` boundary
rows acting directly on the coefficients, as a matrix or collection of
vectors, and `k` values.

The almost-banded system of [Olver and Townsend (2013)](@cite:Olver2013),
Sections 3–4, combines all terms in order `k` before truncation and scales
the columns by the inverse leading derivative. For regular problems the
unscaled conditioning typically grows linearly with `N`. Boundary operators
involving derivatives may require stronger norms. The solve uses sparse
factorization for Float64 and native dense arithmetic for other precisions.

```jldoctest
julia> using WaveOrbits

julia> B = [1. -1 1 -1; 1 1 1 1];

julia> a = ultraspherical_linear_bvp((0, 0, 1), 2, B, [1, 1]; N = 4);

julia> a ≈ [0.5, 0, 0.5, 0]
true
```
"""
function ultraspherical_linear_bvp(coeff_funcs_or_vecs, rhs_func_or_vec, bc_rows, bc_vals;
                                    domain = (-1.0, 1.0), N = 32, T = Float64)
    b = UltrasphericalBVP(N; domain, T)
    k = length(coeff_funcs_or_vecs) - 1
    1 <= k < N || throw(ArgumentError("Give an equation of order 1 ⩽ k < N."))
    B = if bc_rows isa AbstractMatrix
        Matrix{T}(bc_rows)
    elseif bc_rows isa AbstractVector{<:Number}
        reshape(collect(T, bc_rows), 1, :)
    else
        reduce(vcat, [reshape(collect(T, row), 1, :) for row in bc_rows])
    end
    size(B) == (k, N) && length(bc_vals) == k ||
        throw(DimensionMismatch("Give k boundary rows of length N and k values."))
    # The N-k retained equations can receive coefficients up to degree
    # N+k-1 through the k second-superdiagonal conversions. Multiplication
    # can also move a mode down by the degree of the unknown polynomial.
    sampled(f) = !(f isa Number || f isa AbstractVector)
    x = if sampled(rhs_func_or_vec) || any(sampled, coeff_funcs_or_vecs)
        spectral_nodes(UltrasphericalBVP(max(4N, N+32); domain, T))
    else
        T[]
    end
    a = [_ultra_data(f, x, 2N+k-1) for f in coeff_funcs_or_vecs]
    f = _ultra_data(rhs_func_or_vec, x, N+k)
    m = max(N + maximum(length, a) - 1, length(f))
    rhs = vcat(f, zeros(T, m - length(f)))
    A = spzeros(T, m, m)
    for j in 0:k
        if j > 0
            S = ultraspherical_convert(T, m, j-1)
            A = S * A
            rhs = S * rhs
        end
        all(iszero, a[j+1]) && continue
        D = ultraspherical_diff(T, m, j) / _halfspan(b)^j
        A += _ultra_product(a[j+1], m, j) * D
    end
    system = vcat(sparse(B), A[1:N-k, 1:N])
    data = vcat(collect(T, bc_vals), rhs[1:N-k])
    weights = ones(T, N)
    for j in k:N-1
        weights[j+1] = inv(T(j))
    end
    scaled = system * Diagonal(weights)
    return weights .* ((T === Float64 ? scaled : Matrix(scaled)) \ data)
end

"""
    SpectralBVPProblem(residual_fn; state_dim = 1, jacobian = nothing,
        param_jacobian = nothing, n_aux = 0, parameter_name = :p,
        monitors = MonitorFunction[])

Specify nodal equations `residual_fn(U, ops, p)` or, with auxiliary
unknowns, `residual_fn(U, ops, p, aux)`. The matrix `U` has one row per
state and one column per node. The named tuple `ops` contains `x`, `w`,
`D1` through `D4` and `basis`. Replace equation rows to impose boundary
conditions. Return as many entries as there are state and auxiliary
unknowns, in column-major order with auxiliary equations last.

Optional derivative callbacks take the same arguments and return the
state matrix (including auxiliary columns) and parameter column
respectively. With no callbacks, the continuation engine can differentiate
the original equations using Taylor series as in
[Karkar (2012)](@cite:Karkar2012), pp. 35–38. The spatial maps follow
[Boyd (2001)](@cite:Boyd2001), Chapter 17.

```jldoctest
julia> using WaveOrbits

julia> prob = SpectralBVPProblem((U, ops, p) -> ops.D2 * vec(U) - p * vec(U));

julia> prob.state_dim == 1
true
```
"""
struct SpectralBVPProblem{F,J,P} <: AbstractOrbitProblem
    residual_fn::F
    state_dim::Int
    jacobian::J
    param_jacobian::P
    n_aux::Int
    parameter_name::Symbol
    monitors::Vector{MonitorFunction}
end
function SpectralBVPProblem(residual_fn; state_dim = 1, jacobian = nothing,
                            param_jacobian = nothing, n_aux = 0, parameter_name = :p,
                            monitors = MonitorFunction[])
    d = _check_positive_int("state_dim", state_dim)
    m = _check_positive_int("n_aux", n_aux; min_val = 0)
    return SpectralBVPProblem(residual_fn, d, jacobian, param_jacobian, m,
                              parameter_name, MonitorFunction[monitors...])
end
state_dimension(prob::SpectralBVPProblem) = prob.state_dim

function _spectral_call(f, prob, ops, u, p)
    n = prob.state_dim * length(ops.x)
    length(u) == n + prob.n_aux || throw(DimensionMismatch("Wrong number of spectral unknowns."))
    U = reshape(view(u, 1:n), prob.state_dim, :)
    return prob.n_aux == 0 ? f(U, ops, p) : f(U, ops, p, view(u, n+1:length(u)))
end

"""
    build_zero_problem(prob::SpectralBVPProblem, basis; metric = nothing)

Cache the spatial matrices once and return a `WaveContinuation.ZeroProblem`
for pseudo-arclength or Taylor continuation
([Karkar (2012)](@cite:Karkar2012), Chapter 2). The unknown vector is
`vcat(vec(U), aux)`. The default metric is Euclidean.

```jldoctest
julia> using WaveOrbits

julia> prob = SpectralBVPProblem((U, ops, p) -> vec(U) .- p);

julia> z = build_zero_problem(prob, RationalChebyshevTL(4));

julia> iszero(z.residual(ones(4), 1.0))
true
```
"""
function build_zero_problem(prob::SpectralBVPProblem, basis::AbstractSpectralBasis;
                            metric = nothing)
    x, w = spectral_nodes(basis), spectral_quadrature_weights(basis)
    D1, D2, D3, D4 = _spectral_derivatives(basis, 4)
    ops = (; x, w, D1, D2, D3, D4, basis)
    residual(u, p) = vec(_spectral_call(prob.residual_fn, prob, ops, u, p))
    function jac(u, p)
        J, P = prob.jacobian, prob.param_jacobian
        A = isnothing(J) ? nothing : _spectral_call(J, prob, ops, u, p)
        A isa Tuple && return A
        if isnothing(A)
            A = first(evaluate_jacobian(ZeroProblem(residual), u, p))
        end
        if isnothing(P)
            h = cbrt(eps(typeof(p))) * max(one(p), abs(p))
            return A, (residual(u, p+h) - residual(u, p-h)) / (2h)
        end
        return A, vec(_spectral_call(P, prob, ops, u, p))
    end
    jacobian = isnothing(prob.jacobian) && isnothing(prob.param_jacobian) ? nothing : jac
    return ZeroProblem(residual; jacobian, metric = something(metric, EuclideanMetric()),
                       parameter_name = prob.parameter_name, monitors = prob.monitors)
end

# Shared fixed-parameter Newton correction. Use only accepted iterates when
# reporting convergence, including after a failed line search.
function _orbit_newton(z, u::Vector{T}, p::T, maxiter, tol;
                       admissible = _ -> true) where {T<:AbstractFloat}
    _check_positive_int("maxiter", maxiter; min_val = 0)
    target = isnothing(tol) ? max(64eps(T), eps(T)^(T(3)/4)) : T(_check_positive_real("tol", tol))
    r = evaluate_residual(z, u, p)
    length(u) == length(r) || throw(DimensionMismatch("Newton requires one equation per unknown."))
    err = norm(r, Inf)
    for _ in 1:maxiter
        (!isfinite(err) || err <= target) && break
        J, _ = evaluate_jacobian(z, u, p)
        F = lu(J; check = false)
        issuccess(F) || break
        step = F \ r
        accepted = false
        α = one(T)
        for _ in 1:24
            v = u - α * step
            α /= 2
            all(isfinite, v) && admissible(v) || continue
            rv = try
                evaluate_residual(z, v, p)
            catch e
                e isa DomainError || rethrow()
                continue
            end
            next = norm(rv, Inf)
            if isfinite(next) && next < err
                u, r, err = v, rv, next
                accepted = true
                break
            end
        end
        accepted || break
    end
    return u, err, err <= target
end

function _orbit_tail(a::AbstractMatrix)
    scale = maximum(abs, a)
    iszero(scale) && return zero(scale)
    n = size(a, 2)
    return maximum(abs, view(a, :, n-cld(n, 8)+1:n)) / scale
end

"""
    solve_spectral_bvp(prob, basis, u0, p; aux0 = zeros(...), maxiter = 25, tol = nothing)

Correct nodal values at fixed parameter by damped Newton iteration.
The basis sets the precision. Return a `SpectralOrbitSolution` with
the residual infinity norm, convergence flag and `tail_ratio`, the
largest coefficient magnitude in the final eighth divided by the
largest overall. Check this indicator on successive resolutions as in
[Boyd (2001)](@cite:Boyd2001), Chapter 17.

```jldoctest
julia> using WaveOrbits

julia> b = UltrasphericalBVP(8);

julia> f = SpectralBVPProblem((U, o, p) -> vec(U) .- p .* o.x);

julia> s = solve_spectral_bvp(f, b, zeros(8), 2.0);

julia> s.converged && only(spectral_evaluate(s, 0.5)) ≈ 1
true
```
"""
function solve_spectral_bvp(prob::SpectralBVPProblem, basis::AbstractSpectralBasis, u0, p;
                            aux0 = nothing, maxiter = 25, tol = nothing)
    x = spectral_nodes(basis)
    T = eltype(x)
    n = prob.state_dim * length(x)
    length(u0) == n && (u0 isa AbstractVector || size(u0) == (prob.state_dim, length(x))) ||
        throw(DimensionMismatch("Give a state_dim × N initial matrix or its vectorization."))
    aux = isnothing(aux0) ? zeros(T, prob.n_aux) : collect(T, aux0)
    length(aux) == prob.n_aux || throw(DimensionMismatch("Give n_aux initial auxiliary values."))
    u = vcat(collect(T, vec(u0)), aux)
    z = build_zero_problem(prob, basis)
    v, err, ok = _orbit_newton(z, u, T(p), maxiter, tol)
    U = reshape(v[1:n], prob.state_dim, :)
    a = spectral_coefficients(basis, U)
    return SpectralOrbitSolution(basis, x, U, a, T(p); aux_params = v[n+1:end],
                                 residual_norm = err, tail_ratio = _orbit_tail(a), converged = ok)
end
