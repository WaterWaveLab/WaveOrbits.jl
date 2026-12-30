# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module SpectralHBMTests

using Test, WaveOrbits
using DoubleFloats: Double64
using LinearAlgebra: Diagonal, I, dot, norm
using SparseArrays: issparse
using WaveContinuation: ANM, ContinuationJet, HamiltonianUnfolding, KrylovBordered,
                        MonitorFunction, PALC, WeightedMetric, continue_branch,
                        evaluate_jacobian, evaluate_jvp, evaluate_residual, folds,
                        jet_coeff, parameters

# Compare physical derivatives of exactly representable functions against
# independent Taylor arithmetic. In particular the reduced D₂ is not D₁².
function check_derivatives(b, f)
    x = spectral_nodes(b)
    @test length(x) == b.N
    @test all(isfinite, x)
    jets = f.(ContinuationJet.(x, 1., 4))
    for order in 1:4
        exact = factorial(order) .* jet_coeff.(jets, order)
        @test spectral_diff_matrix(b, order) * f.(x) ≈ exact atol = 5e-10 rtol = 1e-11
    end
    U = reshape(f.(x), 1, :)
    sol = SpectralOrbitSolution(b, x, U, spectral_coefficients(b, U), 0.)
    for t in (0.0, 0.37, 1.0)
        @test only(spectral_evaluate(sol, t)) ≈ f(t) atol = 2e-14
    end
end

kdv(x, c) = c .* sech.(sqrt(c) .* x ./ 2).^2

# The stationary Korteweg–de Vries wave has a translation mode. Pin the
# full-grid crest halfway between its two central nodes. The omitted row
# is checked independently once the symmetric solution has converged.
function kdv_problem(pin)
    function residual(U, o, c)
        u = vec(U)
        r = o.D2*u - c*u + (3//2) .* u.^2
        if pin
            j = length(u) ÷ 2
            r[j] = u[j] - u[j+1]
        end
        return r
    end
    function jac(U, o, c)
        u = vec(U)
        A = o.D2 + Diagonal(3u .- c)
        q = -u
        if pin
            j = length(u) ÷ 2
            A[j,:] .= 0
            A[j,j], A[j,j+1], q[j] = 1, -1, 0
        end
        return A, q
    end
    return SpectralBVPProblem(residual; jacobian = jac, parameter_name = :c)
end

function solitary_wave(parity, n)
    b = RationalChebyshevTB(parity === :full ? n : n÷2; L = 8, parity)
    problem = kdv_problem(parity === :full)
    x = spectral_nodes(b)
    s = solve_spectral_bvp(problem, b, 1.01kdv(x, 1.), 1.; tol = 1e-13)
    @test s.converged
    v = vec(s.values)
    @test norm(spectral_diff_matrix(b, 2)*v - v + 1.5v.^2, Inf) < 1e-11
    err = maximum(abs(only(spectral_evaluate(s, t)) - kdv(t, 1.)) for t in -6:.2:6)
    return (; s, err)
end

function continue_solitary(s)
    z = build_zero_problem(kdv_problem(false), s.basis)
    @test z.parameter_name === :c
    for method in (PALC(; step = 0.07, max_steps = 4),
                   ANM(; order = 10, tol = 1e-8, max_arcs = 2,
                       max_arc_step = 0.2, polish_tol = 1e-12))
        branch = continue_branch(z, vec(s.values), 1., method)
        @test branch[end].parameter > 1.2
        @test maximum(norm(pt.state - kdv(s.nodes, pt.parameter), Inf)
                      for pt in branch) < 1e-9
    end
end

function kink(n)
    b = RationalChebyshevTB(n; parity = :odd, L = 5)
    x = spectral_nodes(b)
    exact(t) = tanh(t / sqrt(2))
    prob = SpectralBVPProblem((U,o,p) -> o.D2*vec(U) - vec(U).^3 + vec(U))
    s = solve_spectral_bvp(prob, b, 1.01 .* exact.(x), 1.; tol = 1e-13)
    @test s.converged
    @test only(spectral_evaluate(s, -1.)) ≈ -only(spectral_evaluate(s, 1.))
    return maximum(abs(only(spectral_evaluate(s, t)) - exact(t)) for t in -4:.1:4)
end

function half_line()
    b = RationalChebyshevTL(36; L = 8)
    x = spectral_nodes(b)
    @test first(x) > 0 && issorted(x)
    # Evaluate the boundary condition at x = 0, outside the Gauss grid.
    signs = (-1.).^(0:b.N-1)
    function residual(U, o, p)
        v = vec(U)
        r = o.D2*v - v + p .* exp.(-o.x)
        r[1] = dot(signs, spectral_coefficients(o.basis, v)) - 1
        return r
    end
    s = solve_spectral_bvp(SpectralBVPProblem(residual), b, zeros(b.N), 1.; tol = 1e-10)
    @test s.converged
    @test only(spectral_evaluate(s, 0.)) ≈ 1 atol = 2e-11
    @test abs(only(spectral_evaluate(s, Inf))) < 1e-9
    @test norm(vec(s.values) - (1 .+ x/2) .* exp.(-x), Inf) < 1e-9
    @test dot(spectral_quadrature_weights(b), exp.(-x)) ≈ 1 atol = 1e-9
    @test_throws DomainError spectral_evaluate(s, -1.)
end

# Coefficients of the Airy equation u″ = x u with u(0) = 1 and u′(0) = 0
# follow directly from (j+3)(j+2)cⱼ₊₃ = cⱼ. Use no spectral operators here.
function airy_series(x)
    value = one(x)
    for j in 12:-1:1
        value = 1 + x^3 * value / ((3j) * (3j-1))
    end
    return value
end

function linear_problems()
    n = 32
    b = UltrasphericalBVP(n)
    x = spectral_nodes(b)
    B = [(-1.).^(0:n-1)'; ones(n)']
    a = ultraspherical_linear_bvp((t -> -t, 0., 1.), 0., B, airy_series.([-1., 1.]); N = n)
    @test norm(chebyshev_values(a) - airy_series.(x), Inf) < 1e-14
    # On [0,2] the Helmholtz solution is sin(2x), with nonzero right data.
    a = ultraspherical_linear_bvp(([4.], [0.], [1.]), [0.], collect(eachrow(B)),
                                [0., sin(4.)]; domain = (0., 2.), N = n)
    @test norm(chebyshev_values(a) - sin.(2 .* (1 .+ x)), Inf) < 1e-14
    # Exercise variable coefficients at positive ultraspherical orders.
    a = ultraspherical_linear_bvp((1, t -> t^2, t -> 2 + t),
                                t -> t^3 + 3t^4 + 6t*(2+t), B, [-1.,1.]; N = n)
    @test norm(chebyshev_values(a) - x.^3, Inf) < 1e-14
    a = ultraspherical_linear_bvp((0, 0, 0, 1), 6,
                                [B; (0.:n-1)'.^2], [-1.,1.,3.]; N = n)
    @test norm(chebyshev_values(a) - x.^3, Inf) < 1e-14
end

function bratu(U, ops, p)
    u = vec(U)
    r = ops.D2*u + p*exp.(u)
    r[1], r[end] = u[1], u[end]
    return r
end
function bratu_jac(U, ops, p)
    q = exp.(vec(U))
    A = ops.D2 + Diagonal(p .* q)
    A[[1,end],:] .= 0
    A[1,1] = A[end,end] = 1
    q[1] = q[end] = 0
    return A, q
end
function bratu_fold()
    b = UltrasphericalBVP(20; domain = (0., 1.))
    z = build_zero_problem(SpectralBVPProblem(bratu; jacobian = bratu_jac), b)
    # Substitution of 2log(cosh(a/2)/cosh(a(x-1/2))) gives the exact
    # branch p = 2a²/cosh²(a/2). Its maximum has a tanh(a/2) = 2.
    a = 2.4
    for _ in 1:5
        a -= (a*tanh(a/2) - 2)/(tanh(a/2) + a/2 * sech(a/2)^2)
    end
    critical = 2a^2 / cosh(a/2)^2
    for method in (PALC(; step = .15, max_step = .25, max_steps = 31, newton_tol = 1e-10),
                   ANM(; order = 15, tol = 1e-8, max_arcs = 9,
                       max_arc_step = 1., polish_tol = 1e-10))
        branch = continue_branch(z, zeros(b.N), 0., method)
        @test length(folds(branch)) == 1
        pt = only(folds(branch)).point
        @test abs(pt.parameter - critical) < 5e-11
        @test branch[end].parameter < pt.parameter - .5
        @test maximum(branch[end].state) > maximum(pt.state)
    end
end

@testset "Spectral boundary values" begin
    @testset "Mapped grids and physical differentiation" begin
        check_derivatives(RationalChebyshevTB(9; L = 2), t -> 1/(t^2+4))
        check_derivatives(RationalChebyshevTB(7; L = 2, parity = :even), t -> 1/(t^2+4))
        check_derivatives(RationalChebyshevTB(7; L = 2, parity = :odd), t -> t/sqrt(t^2+4))
        check_derivatives(RationalChebyshevTL(7; L = 2), t -> 1/(t+2))
        check_derivatives(UltrasphericalBVP(8), t -> t^5)
        for parity in (:even, :full)
            b = RationalChebyshevTB(17; parity, L = 2)
            x = spectral_nodes(b)
            @test sum(spectral_quadrature_weights(b) ./ (4 .+ x.^2)) ≈ π/2
            @test parity === :full ? x ≈ -reverse(x) : minimum(x) > 0
        end
        @test_throws ArgumentError RationalChebyshevTB(3; parity = :none)
        @test_throws ArgumentError RationalChebyshevTL(0)
        @test_throws ArgumentError UltrasphericalBVP(5; domain = (1,1))
        @test_throws ArgumentError spectral_diff_matrix(UltrasphericalBVP(4), 5)
    end
    @testset "Solitary waves, kinks and the half-line" begin
        for n in (16, 32, 48, 64, 80)
            full, even = solitary_wave(:full, n), solitary_wave(:even, n)
            @test full.s.values[:,1:n÷2] ≈ even.s.values atol = 5e-13
            # A measured exponential envelope on this finite sequence.
            @test max(full.err, even.err) < 0.04 * exp(-0.38*(n-16))
            if n == 64
                @test even.s.tail_ratio < 1e-8
                continue_solitary(even.s)
            end
        end
        errors = kink.((8,16,24,32))
        @test all(errors[i+1] < errors[i]/100 for i in 1:3)
        @test last(errors) < 1e-12
        half_line()
    end
    @testset "Chebyshev normalization and ultraspherical operators" begin
        for grid in (:lobatto, :gauss)
            x = grid === :lobatto ? cospi.((0:8)/8) : cospi.((1:2:17)/18)
            y = @. 3 + 2x - (2x^2-1)
            a = chebyshev_coefficients(y; grid)
            @test a ≈ [3., 2., -1., zeros(6)...] atol = 2e-15
            @test chebyshev_values(a; grid) ≈ y
        end
        @test chebyshev_coefficients((-1.).^(0:8)) ≈ [zeros(8); 1]
        S = ultraspherical_convert(Float64, 4, 0)
        @test issparse(S)
        @test Matrix(S) == [1 0 -.5 0; 0 .5 0 -.5; 0 0 .5 0; 0 0 0 .5]
        @test Matrix(ultraspherical_convert(Float64, 4, 2)) ==
              [1 0 -1/2 0; 0 2/3 0 -2/5; 0 0 1/2 0; 0 0 0 2/5]
        for k in 1:4
            D = ultraspherical_diff(Float64, 8, k)
            @test issparse(D)
            @test Matrix(D) == [j-i == k ? 2^(k-1)*factorial(k-1)*(j-1) : 0
                                for i in 1:8, j in 1:8]
        end
        @test chebyshev_multiply([0.,1,2], 4) * [0.,0,1,0] == [1.,.5,0,.5]
        @test chebyshev_multiply([0.,0,0,0,1], 3) * [0.,0,1] == [0.,0,.5]
        b = UltrasphericalBVP(12; domain = (0., 1.))
        @test dot(spectral_quadrature_weights(b), spectral_nodes(b).^8) ≈ 1/9
        linear_problems()
        bratu_fold()
    end
    @testset "Auxiliary equations and parameter derivatives" begin
        b = UltrasphericalBVP(6)
        f(U,o,p,v) = vcat(vec(U) .- v[1] .* o.x, v[1]-p)
        prob = SpectralBVPProblem(f; n_aux = 1,
            param_jacobian = (U,o,p,v) -> [zeros(6); -1.])
        s = solve_spectral_bvp(prob, b, zeros(6), 2.; aux0 = [1.])
        @test s.converged && s.aux_params ≈ [2.]
        @test vec(s.values) ≈ 2 .* s.nodes
        z = build_zero_problem(prob, b)
        @test last(evaluate_jacobian(z, ones(7), 1.)) == [zeros(6); -1.]
        @test_throws DimensionMismatch solve_spectral_bvp(prob, b, zeros(5), 1.)
    end
end

function check_action(prob, disc, u, p; reference = nothing, atol = 1e-11)
    v = cos.(eachindex(u))
    μ = 0.7
    z = build_zero_problem(prob, disc; guess = reference)
    A, b = hbm_jacobian(prob, disc, u, p; reference)
    jv = evaluate_jvp(z, u, p, v, μ)
    uj, pj = ContinuationJet.(u, v, 2), ContinuationJet(p, μ, 2)
    rj = evaluate_residual(z, uj, pj)
    @test jet_coeff.(rj, 0) ≈ evaluate_residual(z, u, p) atol = 3e-14
    @test norm(A*v + μ*b - jv, Inf) < atol
    @test norm(jv - jet_coeff.(rj, 1), Inf) < atol
end

function duffing_folds()
    ζ, α, force = 0.05, 1., 0.08
    rhs(u, p, t) = [u[2], force*cos(p*t) - 2ζ*u[2] - u[1] - α*u[1]^3]
    jac(u, p, t) = [0 1; -1-3α*u[1]^2 -2ζ]
    dp(u, p, t) = ([0., -force*t*sin(p*t)], [0., -force*p*sin(p*t)])
    prob = HarmonicBalanceProblem(rhs; state_dim = 2, autonomous = false,
        omega_from_param = true, jacobian = jac, param_jacobian = dp, parameter_name = :omega)
    H, p = 5, 0.9
    disc = HarmonicBalanceDiscretization(H)
    # Seed the nonlinear orbit by solving the forced linear oscillator.
    a, b = zeros(2,H), zeros(2,H)
    response = force / (1 - p^2 + 2im*ζ*p)
    a[1,1], b[1,1] = real(response), -imag(response)
    a[2,1], b[2,1] = p*b[1,1], -p*a[1,1]
    s = solve_hbm(prob, disc, (zeros(2), a, b), p; tol = 1e-13)
    @test s.converged && s.omega == p
    u = pack_hbm(s.a0, s.acos, s.asin, p; free_omega = false)
    check_action(prob, disc, u, p)
    doubled = HarmonicBalanceDiscretization(H; n_samples = 2disc.n_samples)
    @test norm(hbm_residual(prob, doubled, u, p), Inf) < 1e-13
    z = build_zero_problem(prob, disc)
    @test z.parameter_name === :omega
    bounds = (0.88, 1.38)
    palc = continue_branch(z, u, p, PALC(; step = 0.025, max_step = 0.035,
        max_steps = 150, newton_tol = 1e-13, parameter_bounds = bounds))
    anm = continue_branch(z, u, p, ANM(; order = 18, tol = 1e-9, max_arcs = 35,
        polish_tol = 1e-13, parameter_bounds = bounds, samples_per_arc = 3))
    for branch in (palc, anm)
        @test branch.status === :boundary
        @test length(folds(branch)) == 2
        @test branch[end].parameter ≈ bounds[2]
        high, low = folds(branch)
        @test 1.12 < low.point.parameter < 1.14 < high.point.parameter < 1.18
        @test minimum(diff(parameters(branch))) < 0
    end
    for (f, g) in zip(folds(palc), folds(anm))
        @test abs(f.point.parameter - g.point.parameter) < 1e-10
        @test norm(f.point.state - g.point.state, Inf) < 1e-10
    end
    @test norm(palc[end].state - anm[end].state, Inf) < 1e-10
    @test 5anm.factorizations < palc.factorizations
end

function van_der_pol(phase_mode)
    rhs(u,p) = [u[2], p*(1-u[1]^2)*u[2] - u[1]]
    jac(u,p) = [0 1; -2p*u[1]*u[2]-1 p*(1-u[1]^2)]
    prob = HarmonicBalanceProblem(rhs; state_dim = 2, jacobian = jac, phase_mode)
    H = 17
    disc = HarmonicBalanceDiscretization(H)
    a, b = zeros(2,H), zeros(2,H)
    a[1,1], b[2,1] = 2., -2.
    x = pack_hbm(zeros(2), a, b, 1.)
    s = solve_hbm(prob, disc, x, 1.; tol = 1e-13)
    @test s.converged && s.tail_ratio < 5e-4
    @test 0.94 < s.omega < 0.95
    @test hbm_evaluate(s, 0.) ≈ hbm_evaluate(s, s.period) atol = 1e-13
    @test hbm_evaluate_derivative(s, .3)[1] ≈ hbm_evaluate(s, .3)[2] atol = 1e-12
    u = pack_hbm(s.a0, s.acos, s.asin, s.omega)
    check_action(prob, disc, u, 1.; reference = x, atol = 2e-9)
    if phase_mode === :sine_zero
        @test abs(s.asin[1,1]) < 1e-14
        exponents = sort(hill_floquet_exponents(prob, s); by = real)
        @test length(exponents) == 2
        @test maximum(abs ∘ imag, exponents) <= s.omega/2
        @test abs(exponents[2]) < 1e-11
        # The time-averaged trace of the linearization equals the sum of
        # the exponents. The mean square follows by orthogonality.
        mean_square = s.a0[1]^2 + (sum(abs2, s.acos[1,:]) + sum(abs2, s.asin[1,:]))/2
        @test real(exponents[1]) < -1
        @test abs(exponents[1] - (1 - mean_square)) < 5e-9
    else
        @test abs(dot(a, s.asin) - dot(b, s.acos)) < 1e-13
        @test_throws ArgumentError build_zero_problem(prob, disc)
    end
    return s.omega
end

function conservative_orbit()
    energy(u,p) = (u[1]^2 + u[2]^2)/2 + u[1]^4/4
    gradient(u,p) = [u[1] + u[1]^3, u[2]]
    field(u,p) = [u[2], -u[1] - u[1]^3]
    J(u,p) = [0 1; -1-3u[1]^2 0]
    unfolding = HamiltonianUnfolding(gradient; invariants = energy)
    prob = HarmonicBalanceProblem(field; state_dim = 2, jacobian = J, unfolding)
    H = 7
    disc = HarmonicBalanceDiscretization(H)
    a, b = zeros(2,H), zeros(2,H)
    a[1,1], b[2,1] = .45, -.5
    s = solve_hbm(prob, disc, (zeros(2), a, b, 1.08), .125)
    @test s.converged
    @test abs(only(s.aux_params)) < 1e-12
    @test abs(energy(hbm_evaluate(s, 0), .125) - .125) < 1e-11
    # A nonzero test coefficient also exercises the Hessian action.
    u = pack_hbm(s.a0, s.acos, s.asin, s.omega, [.03])
    check_action(prob, disc, u, .125)
end

function breather()
    # The periodic grid has eight sites spaced three length units apart.
    # Pin the fundamental cosine amplitude at the central site.
    d, H, amp = 8, 5, 0.7
    L(v) = (circshift(v, 1) + circshift(v, -1) - 2v)/9 - v
    A = hcat([L(v) for v in eachcol(Matrix{Float64}(I, d, d))]...)
    f(u,p) = u.^3
    J(u,p,v) = 3u.^2 .* v
    dense = PDEHarmonicBalanceProblem(A, f; state_dim = d,
        nonlinear_jacobian = (u,p) -> Diagonal(3u.^2), second_order = true,
        amplitude_from_param = true)
    op = PDEHarmonicBalanceProblem(L, f; state_dim = d, nonlinear_jacobian = J,
        second_order = true, amplitude_from_param = true)
    disc = HarmonicBalanceDiscretization(H)
    a = zeros(d, H)
    a[1,1], a[2,1], a[end,1] = amp, .2, .2
    s = solve_hbm(dense, disc, (zeros(d), a, zeros(d,H), .9), amp; tol = 1e-13)
    @test s.converged && s.residual_norm < 1e-13
    @test abs(only(s.aux_params)) < 1e-12
    @test 0.85 < s.omega < 0.95
    @test s.acos[1,1] ≈ amp
    @test 0 < s.acos[5,1] < s.acos[2,1] < amp/2
    @test s.acos[2:end,:] ≈ reverse(s.acos[2:end,:]; dims = 1)
    u = pack_hbm(s.a0, s.acos, s.asin, s.omega, s.aux_params)
    z = build_zero_problem(op, disc)
    @test norm(evaluate_residual(z, u, amp), Inf) < 1e-13
    v = cos.(eachindex(u))
    Ju, Jp = hbm_jacobian(dense, disc, u, amp)
    @test norm(evaluate_jvp(z, u, amp, v, 1.) - Ju*v - Jp, Inf) < 1e-12
    check_action(op, disc, u, amp)
    krylov = KrylovBordered(; restart = length(u)+1, maxiter = 400, rtol = 1e-11)
    method = PALC(; step = .02, max_steps = 3, linear_solver = krylov, newton_tol = 1e-10)
    branch = continue_branch(z, u, amp, method)
    @test branch.status === :max_steps && length(branch) == 4
    @test branch.factorizations == 0
    pt = branch[end]
    @test pt.parameter > amp + .04
    @test norm(evaluate_residual(z, pt.state, pt.parameter), Inf) < 1e-10
    s2 = solve_hbm(dense, disc, s, pt.parameter)
    @test s2.converged
    @test norm(pack_hbm(s2.a0, s2.acos, s2.asin, s2.omega, s2.aux_params) -
               pt.state, Inf) < 1e-9
end

@testset "Harmonic balance and Floquet stability" begin
    @testset "Fourier normalization and sampling" begin
        @test HarmonicBalanceDiscretization(3).n_samples == 14
        @test HarmonicBalanceDiscretization(3; oversample = 3).n_samples == 20
        @test_throws ArgumentError HarmonicBalanceDiscretization(3; n_samples = 6)
        @test_throws DimensionMismatch time_to_hbm(zeros(2, 4), 2)
        @test_throws DimensionMismatch unpack_hbm(ones(3), 1, 1)
        @test_throws ArgumentError HarmonicBalanceProblem(identity; state_dim = 1,
                                                         omega_from_param = true)
        for n in (7, 8, 15, 16)
            a = [1. 0 -1; .5 0 2.]
            b = [2. 1 0; 1. 0 -1.]
            y = hbm_to_time([.5, -.3], a, b, n)
            θ = 2π .* (0:n-1) ./ n
            @test y[1,:] ≈ 0.5 .+ cos.(θ) .- cos.(3θ) .+ 2sin.(θ) .+ sin.(2θ)
            @test y[2,:] ≈ -0.3 .+ 0.5cos.(θ) .+ 2cos.(3θ) .+ sin.(θ) .- sin.(3θ)
            q = time_to_hbm(y, 3)
            @test q.a0 ≈ [.5, -.3] && q.acos ≈ a && q.asin ≈ b
        end
        f = HarmonicBalanceProblem((u,p,t) -> [p*cos(t)-u[1]]; state_dim = 1, autonomous = false)
        d = HarmonicBalanceDiscretization(2)
        s = solve_hbm(f, d, zeros(5), 1.)
        @test s.converged && s.acos[1,1] ≈ .5 && s.asin[1,1] ≈ .5
        check_action(f, d, zeros(5), 1.; atol = 2e-9)
        pde = PDEHarmonicBalanceProblem(v -> -v, (u,p) -> p .* u.^2;
                                        state_dim = 2, phase_mode = :integral)
        x = sin.(1.:11.)
        x[end] = 1.
        check_action(pde, d, x, .6; reference = copy(x))
    end
    @testset "Forced Duffing folds" begin
        duffing_folds()
    end
    @testset "Free frequency, phase and unfolding" begin
        @test van_der_pol(:sine_zero) ≈ van_der_pol(:integral) atol = 1e-12
        conservative_orbit()
    end
    @testset "Periodic Klein–Gordon breather" begin
        breather()
    end
end

function check_precision(::Type{T}) where {T}
    b = RationalChebyshevTB(12; T, L = 2, parity = :even)
    x = spectral_nodes(b)
    y = (x.^2 .- 4) ./ (x.^2 .+ 4)
    D2 = spectral_diff_matrix(b, 2)
    @test eltype(x) === eltype(D2) === eltype(spectral_quadrature_weights(b)) === T
    @test norm(D2*y - 16*(4 .- 3x.^2) ./ (x.^2 .+ 4).^3, Inf) < 500eps(T)
    @test norm(spectral_coefficients(b, y) - T[0; 1; zeros(T, 10)], Inf) < 40eps(T)
    g = UltrasphericalBVP(9; T)
    z = spectral_nodes(g)
    @test eltype(chebyshev_coefficients(z)) === T
    @test norm(chebyshev_values(chebyshev_coefficients(z)) - z, Inf) < 50eps(T)
    @test eltype(ultraspherical_diff(T, 9, 3)) === T
    @test eltype(ultraspherical_convert(T, 9, 2)) === T
    B = [(-one(T)).^(0:8)'; ones(T,9)']
    a = ultraspherical_linear_bvp((0,0,1), 2, B, [1,1]; N = 9, T)
    @test eltype(a) === T
    @test norm(chebyshev_values(a) - z.^2, Inf) < 50eps(T)
    # A two-component input checks both layouts and both transform backends.
    u = T.(1:14)
    q = unpack_hbm(u, 2, 3; free_omega = false)
    samples = hbm_to_time(q.a0, q.acos, q.asin, 9)
    @test eltype(samples) === T
    v = pack_hbm(time_to_hbm(samples, 3)..., q.omega; free_omega = false)
    @test eltype(v) === T && norm(v - u, Inf) < 200eps(T)
    f(u,p,t) = [cos(t) - p*u[1]]
    prob = HarmonicBalanceProblem(f; state_dim = 1, autonomous = false,
        jacobian = (u,p,t) -> reshape([-p], 1, 1), param_jacobian = (u,p,t) -> -u)
    s = solve_hbm(prob, HarmonicBalanceDiscretization(2), zeros(T, 5), one(T))
    @test s.converged && s isa HBMSolution{T}
    @test abs(only(hbm_evaluate(s, 0)) - one(T)/2) < 50eps(T)
    @test abs(only(hbm_evaluate_derivative(s, 0)) - one(T)/2) < 50eps(T)
    μ = hill_floquet_exponents(prob, s)
    @test eltype(μ) === Complex{T} && abs(only(μ) + 1) < 100eps(T)
end

@testset "Generic precision" begin
    for T in (Float32, Float64, Double64, BigFloat)
        @testset "$T" begin
            check_precision(T)
        end
    end
end

end # module SpectralHBMTests
