# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module HomoclinicTests

using Test
using WaveOrbits
using WaveContinuation: ANM, HamiltonianUnfolding, MonitorFunction, PALC, ZeroProblem,
                        continue_branch, evaluate_jacobian, evaluate_residual,
                        ContinuationJet, jet_coeff, parameters, states
using LinearAlgebra: Diagonal, I, dot, norm
using DoubleFloats: Double64

function sample(f, disc, start, duration, p)
    grid = mesh_base_grid(disc.mesh; base_nodes = disc.base_nodes)
    Y = hcat((f(start + duration*t) for t in grid)...)
    return OrbitSegment(disc.mesh, Y, duration, p; base_nodes = disc.base_nodes)
end
packed(s) = pack_segment(s.values, s.period, s.aux_params; free_period = false)

# Re-evaluate each Gauss point on the returned, possibly concatenated mesh.
function check_defects(f, o; tol = 1e-10)
    s = o.segment
    @test s.converged
    @test s.residual_norm < tol
    m = collocation_degree(s.mesh)
    ops = collocation_matrices(eltype(s.values), m; base_nodes = s.base_nodes)
    err = zero(s.period)
    for (j, h) in enumerate(interval_lengths(s.mesh))
        V = s.values[:, (j-1)*m+1:j*m+1]
        U = V * ops.L'
        D = V * ops.D'
        for i in 1:m
            err = max(err, norm(D[:, i] - (h*s.period) * f(U[:, i], s.parameter), Inf))
        end
    end
    @test err < tol
    y = s.values[:, end] - o.u_plus
    @test norm(y - o.stable_basis * (o.stable_basis' * y)) < tol
    if o.kind in (:homoclinic, :heteroclinic, :multipulse)
        x = s.values[:, 1] - o.u_minus
        @test norm(x - o.unstable_basis * (o.unstable_basis' * x)) < tol
    end
end

# The rescaled Korteweg and de Vries (1895) solitary wave [@cite:Korteweg1895].
kdv(u, c) = [u[2], c*u[1] - 3u[1]^2/2]
kdv_jac(u, c) = [0 1; c-3u[1] 0]
kdv_param(u, c) = [zero(c), u[1]]
kdv_grad(u, c) = [-c*u[1] + 3u[1]^2/2, u[2]]
kdv_exact(x) = [sech(x/2)^2, -sech(x/2)^2*tanh(x/2)]
const planar = ReversibleSymmetry([1 0; 0 -1])
const full = HomoclinicProblem(kdv; state_dim = 2, half_length = 16,
    jacobian = kdv_jac, param_jacobian = kdv_param, parameter_name = :c,
    unfolding = HamiltonianUnfolding(kdv_grad))
const half = HomoclinicProblem(kdv; state_dim = 2, half_length = 16, reversibility = planar)

# The stationary kink in Nepomnyashchy, in Colinet (2010), p. 76 [@cite:Colinet2010].
front(u, p) = [u[2], u[1]^3 - u[1]]
kink(x) = [tanh(x/sqrt(2)), sech(x/sqrt(2))^2/sqrt(2)]

# The two reversals and the cubic equation in Doedel and Oldeman (2012),
# Chapter 26 [@cite:Doedel2012]. The quadratic nonlinearity is the strut
# model of Buffoni, Champneys and Toland (1996), (1.1) [@cite:Buffoni1996].
const R1 = ReversibleSymmetry(Diagonal([1., -1., 1., -1.]))
const R2 = ReversibleSymmetry(-R1.involution; name = :R2)
cubic(u, p) = [u[2], u[3], u[4], -p*u[3] - u[1] + u[1]^3]
cubic_jac(u, p) = [0 1 0 0; 0 0 1 0; 0 0 0 1; 3u[1]^2-1 0 -p 0]
quadratic(u, p) = [u[2], u[3], u[4], -p*u[3] - u[1] + u[1]^2]

# Return the first four derivatives starting with order zero of a modulated
# sech² seed. Setting the frequency to zero gives the unmodulated profile.
function bump(x; amplitude = 1.5, k = 0.65, ω = 0.0)
    t = tanh(k*x)
    s = amplitude * sech(k*x)^2 * cis(ω*x)
    a = im*ω - 2k*t
    b = -2k^2*(1-t^2)
    return real.(s .* [1, a, a^2+b, a^3+3a*b-2k*t*b])
end
packet(x) = bump(x; amplitude = 1.1, k = 0.45, ω = 0.8)
odd_seed(x) = packet(x-2) - packet(x+2)

# The canonical variables and equations (3), (26), (27) of Champneys and
# Groves (1997) [@cite:Champneys1997], at fixed wave speed a = 3.
const bflip = (sqrt(65.0) + 3)/4
function grad5(u, b)
    x, y, v, w = u
    return [-3x^2/2 - 3x + y^2/2, v - b*y + x*y, y, 15w/2]
end
function fifth(u, b)
    g = grad5(u, b)
    return [g[3], g[4], -g[1], -g[2]]
end
function exact5(t)
    k = sqrt(3*(2bflip+1)/4)
    x, y, v, w = bump(t; amplitude = 3*(bflip+1/2), k)
    return [x, y, -2w/15 + bflip*y - x*y, 2v/15]
end

function check_pulses(f, orbit, N)
    @test orbit isa ConnectingOrbit
    @test orbit.kind === :multipulse
    check_defects(f, orbit)
    info = orbit.segment.metadata
    multi = info.multisegment
    @test multi isa MultiSegmentOrbit
    @test multi.converged && length(multi.segments) == N+1
    @test norm(info.open_gaps, Inf) > 1e-10
    @test norm(info.gaps, Inf) < 1e-10
    @test length(info.separations) == N-1
    @test sum(s.period for s in multi.segments) ≈ orbit.segment.period
    for j in 1:N
        a = multi.segments[j].values[:, end]
        b = multi.segments[j+1].values[:, 1]
        @test norm(b - a - info.gaps[j]*info.lin_vector) < 1e-10
        @test norm(b - a) < 1e-10
        @test a[1] > 0.7
    end
    u = orbit.segment.values[1, :]
    @test count(i -> u[i-1] < u[i] > u[i+1] && u[i] > maximum(u)/2, 2:length(u)-1) == N
end

@testset "Homoclinic and heteroclinic connections" begin
    @testset "Schur spaces, dual projections and precision" begin
        for T in (Float32, Float64, Double64, BigFloat)
            A = T[2 3 1; 0 -2 1; 0 0 -1]
            e = asymptotic_eigenspace(A)
            @test eltype(e.eigvals) === Complex{T}
            @test (e.n_unstable, e.n_stable) == (1, 2)
            @test size(e.L_s) == (3, 2)
            @test size(e.L_u) == (3, 1)
            @test norm(e.stable_basis' * e.unstable_basis) > T(1)/4
            for (Q, L, kind) in ((e.unstable_basis, e.L_s, :unstable),
                                  (e.stable_basis, e.L_u, :stable))
                @test Q' * Q ≈ I
                @test L' * L ≈ I
                @test norm(L' * Q) < 100eps(T)
                @test norm(L' * A * Q) < 100eps(T)
                @test continue_schur_basis(A, -Q; kind) ≈ -Q
                prev = copy(Q)
                for j in 1:8
                    a = T(j)/10
                    U = T[cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]
                    next = continue_schur_basis(U*A*U', prev; kind)
                    @test eltype(next) === T
                    @test next * next' ≈ U*Q*Q'*U'
                    @test norm(next - prev) < T(1)/4
                    prev = next
                end
            end
            disc = CollocationDiscretization(12, 4; T)
            s = sample(kdv_exact, disc, zero(T), T(16), one(T))
            o = solve_connecting_orbit(half, s, one(T))
            @test o.segment.converged
            @test eltype(o.segment.values) === T
            @test o.segment.residual_norm < 256eps(T)^(T(3)/4)
            @test abs(o.segment.values[1, 1] - one(T)) < T(1)/100000
        end
        e = asymptotic_eigenspace(Diagonal([1.0, 0.001, -1.0]); threshold = 0.01)
        @test e.n_unstable == e.n_stable == 1
        @test_throws ArgumentError asymptotic_eigenspace([1 NaN; 0 -1])
        @test_throws ArgumentError continue_schur_basis([1 0; 0 -1], zeros(2,1); kind = :bad)
        @test_throws DimensionMismatch continue_schur_basis([1 0; 0 -1], zeros(2,2))
        @test_throws ArgumentError ReversibleSymmetry([2 0; 0 -1])
        for r in (R1, R2, ReversibleSymmetry([1 3; 0 -1]))
            F, G = fixed_subspace_basis(r), anti_fixed_subspace_basis(r)
            @test F' * F ≈ I
            @test G' * G ≈ I
            @test r.involution * F ≈ F
            @test transpose(r.involution) * G ≈ -G
            @test norm(G' * F, Inf) < 1e-13
        end
    end

    @testset "KdV full and half orbits, speed continuation and free variables" begin
        for (prob, M, start, duration) in ((full, 96, -16., 32.), (half, 48, 0., 16.))
            disc = CollocationDiscretization(M, 6)
            s = sample(kdv_exact, disc, start, duration, 1.)
            o = solve_connecting_orbit(prob, s, 1.)
            check_defects(kdv, o)
            @test maximum(abs, o.segment.values - s.values) < 1e-10
            @test o.segment.period == duration
            if prob === full
                @test abs(only(o.unfolding)) < 1e-12
                @test o.kind === :homoclinic
            else
                @test isempty(o.unfolding)
                @test o.kind === :reversible_R1
            end
            # A separate small grid keeps the dense bordered continuation tests inexpensive.
            coarse = CollocationDiscretization(M ÷ 4, 4)
            s0 = sample(kdv_exact, coarse, start, duration, 1.)
            o0 = solve_connecting_orbit(prob, s0, 1.)
            zp = build_zero_problem(prob, coarse; guess = s0)
            @test zp isa ZeroProblem
            z = packed(o0.segment)
            J, b = evaluate_jacobian(zp, z, 1.)
            @test size(J) == (length(z), length(z))
            @test norm(evaluate_residual(zp, z, 1.), Inf) < 1e-10
            jets = evaluate_residual(zp, ContinuationJet.(z, 2), ContinuationJet(1., 1., 2))
            @test jet_coeff.(jets, 1) ≈ b
            @test abs(jet_coeff(jets[end-(prob === full)], 1)) > 1e-8
            for method in (PALC(; step = 0.025, max_steps = 2, detect_folds = false),
                           ANM(; order = 4, max_arcs = 1, max_arc_step = 0.02,
                               pade = false, detect_folds = false))
                branch = continue_branch(zp, z, 1., method)
                c = last(parameters(branch))
                x = last(states(branch))
                @test c > 1
                @test norm(evaluate_residual(zp, x, c), Inf) < 1e-10
                @test abs(maximum(x[1:2:length(s0.values)]) - c) < 1e-4
            end
        end
        h = HomoclinicProblem(kdv; state_dim = 2, equilibrium = [0.00001, 0.],
            solve_equilibrium = true, free_half_length = true, half_length = 12.,
            reversibility = planar, monitors = [MonitorFunction(:height, (z,p) -> z[1])])
        d = CollocationDiscretization(28, 5; base_nodes = :equidistant)
        s = sample(kdv_exact, d, 0., 12., 1.)
        o = solve_connecting_orbit(h, s, 1.)
        @test o.segment.converged
        @test norm(o.u_minus) < 1e-11
        @test o.u_minus == o.u_plus
        @test abs(o.segment.period - 12) < 0.5
        @test norm(o.segment.values[:, end] - o.u_plus) ≈ norm(s.values[:, end] - h.equilibrium)
        zp = build_zero_problem(h, d; guess = s)
        @test only(zp.monitors).name === :height
        @test norm(evaluate_residual(zp, pack_segment(o.segment.values, o.segment.period,
                                                       o.segment.aux_params), 1.), Inf) < 1e-10
    end

    @testset "Kink with fixed and solved asymptotic states" begin
        disc = CollocationDiscretization(80, 6)
        s = sample(kink, disc, -12., 24., 1.)
        for solve in (false, true)
            pr = HeteroclinicProblem(front; state_dim = 2,
                u_minus = solve ? nothing : [-1., 0.], u_plus = solve ? nothing : [1., 0.],
                half_length = 12., solve_equilibria = solve)
            o = solve_connecting_orbit(pr, s, 1.)
            @test o.kind === :heteroclinic
            check_defects(front, o)
            @test maximum(abs, o.segment.values - s.values) < 1e-10
            @test norm(o.u_minus - [-1., 0.]) < 1e-11
            @test norm(o.u_plus - [1., 0.]) < 1e-11
            @test abs(o.segment.metadata.defect) < 1e-11
        end
    end

    @testset "AUTO rev and the two different double roots" begin
        # The characteristic equation is μ⁴ + P μ² + 1 = 0. The double
        # real roots are at P = −2 (Doedel and Oldeman, PDF page 245).
        # The double imaginary roots at P = +2 supply no decaying tail.
        A = cubic_jac(zeros(4), 2.)
        center = asymptotic_eigenspace(A; threshold = 1e-6)
        @test center.n_stable == center.n_unstable == 0
        @test all(μ -> abs(abs(imag(μ))-1) < 1e-6, center.eigvals)
        d = CollocationDiscretization(24, 4)
        for (rev, P, profile, kind) in ((R1, -2.05, bump, :reversible_R1),
                                        (R2, 1., odd_seed, :reversible_R2))
            pr = HomoclinicProblem(cubic; state_dim = 4, jacobian = cubic_jac,
                                   half_length = 20., reversibility = rev)
            seed = sample(profile, d, 0., 20., P)
            o = solve_connecting_orbit(pr, seed, P)
            check_defects(cubic, o)
            @test o.kind === kind
            @test maximum(abs, o.segment.values[1, :]) > 0.8
            @test norm(anti_fixed_subspace_basis(rev)' * o.segment.values[:, 1]) < 1e-11
            zp = build_zero_problem(pr, d; guess = seed)
            br = continue_branch(zp, packed(o.segment), P,
                PALC(; step = 0.08, max_steps = 3, detect_folds = false))
            @test last(parameters(br)) > P
            @test norm(evaluate_residual(zp, last(states(br)), last(parameters(br))), Inf) < 1e-10
            if rev === R1
                @test last(parameters(br)) > -2
                tests = map((first(parameters(br)), -2., last(parameters(br)))) do p
                    a = solve_connecting_orbit(pr, o.segment, p)
                    @test a.segment.converged
                    t = homoclinic_test_functions(pr, a)
                    @test abs(t.belyakov_unstable - t.belyakov_stable) < 1e-10
                    @test abs(t.belyakov_stable + p + 2) < 1e-10
                    t.belyakov_stable
                end
                @test tests[1] > 0
                @test abs(tests[2]) < 1e-12
                @test tests[3] < 0
            else
                @test abs(o.segment.values[2, 1]) > 0.1
            end
        end
    end

    @testset "Fifth-order KdV orbit flip, adjoint and Lin branches" begin
        @test 3*(2bflip+1)*(bflip-2)/5 ≈ 3
        h = HomoclinicProblem(fifth; state_dim = 4, half_length = 5.,
                              unfolding = HamiltonianUnfolding(grad5), parameter_name = :b)
        d = CollocationDiscretization(120, 8)
        s = sample(exact5, d, -5., 10., bflip)
        o = solve_connecting_orbit(h, s, bflip; tol = 1e-12)
        check_defects(fifth, o)
        @test maximum(abs, s.values - o.segment.values) < 1e-10
        @test abs(only(o.unfolding)) < 1e-12
        w = bounded_adjoint_solution(h, o)
        @test w isa VariationalOrbit
        @test w.kind === :adjoint && w.state === o.segment
        @test w.converged && w.residual_norm < 1e-10
        @test abs(w.multiplier) < 1e-10
        @test orbit_l2_norm(w.variation) ≈ 1
        @test norm(o.unstable_basis' * w.variation.values[:, 1]) < 1e-10
        @test norm(o.stable_basis' * w.variation.values[:, end]) < 1e-10
        # Conservation gives an independent adjoint along the true orbit.
        G = hcat((grad5(y, bflip) for y in eachcol(o.segment.values))...)
        G ./= sqrt(orbit_l2_dot(G, G, s.mesh))
        W = w.variation.values
        @test min(maximum(abs, W-G), maximum(abs, W+G)) < 1e-8
        tests = homoclinic_test_functions(h, o; adjoint = w)
        @test abs(tests.neutral_saddle) < 1e-10
        @test tests.saddle_node > 1
        @test tests.belyakov_stable > 0 && tests.belyakov_unstable > 0
        @test max(abs(tests.orbit_flip_unstable), abs(tests.orbit_flip_stable)) < 1e-7
        @test max(abs(tests.inclination_flip_unstable), abs(tests.inclination_flip_stable)) < 1e-3
        signs = map((bflip-0.002, bflip+0.002)) do b
            nearby = solve_connecting_orbit(h, o.segment, b; tol = 1e-12)
            @test nearby.segment.converged
            homoclinic_test_functions(h, nearby)
        end
        @test signs[1].orbit_flip_stable * signs[2].orbit_flip_stable < 0
        @test signs[1].orbit_flip_unstable * signs[2].orbit_flip_unstable < 0
        small = CollocationDiscretization(42, 6)
        for n in (2, 3)
            # The finite-time bound states lie off the exact flip curve.
            times = Float64[]
            for b in (2.32, 2.321)
                a = switch_multipulse(h, o, n, small; separations = fill(3.5, n-1),
                                      p = b, tol = 1e-12)
                check_pulses(fifth, a, n)
                @test abs(only(a.unfolding)) < 1e-12
                @test all(t -> abs(t-3.5) < 0.01, a.segment.metadata.separations)
                push!(times, first(a.segment.metadata.separations))
            end
            @test times[2] > times[1]
        end
    end

    @testset "Quadratic saddle-focus and the bound states 2(1), 2(2), 3(1,1)" begin
        h = HomoclinicProblem(quadratic; state_dim = 4, half_length = 25., reversibility = R1)
        d = CollocationDiscretization(50, 5)
        s = sample(bump, d, 0., 25., 1.)
        o = solve_connecting_orbit(h, s, 1.)
        check_defects(quadratic, o)
        @test o.segment.values[1, 1] > 1
        lin = LinMultiPulseProblem(h, o, 2)
        @test norm(lin.lin_vector) ≈ 1
        @test abs(dot(lin.section_normal, lin.lin_vector)) < 1e-12
        @test_throws ArgumentError LinMultiPulseProblem(h, o, 1)
        @test_throws ArgumentError LinMultiPulseProblem(h, o, 2; lin_vector = lin.section_normal)
        @test_throws DimensionMismatch lin_gap_problem(lin, d; separations = [5.,5.])
        @test_throws ArgumentError lin_gap_problem(lin, d; separations = [-1.])
        # Perturb a single scalar gap. Its only open residual is the vector jump.
        small = CollocationDiscretization(6, 3)
        z = lin_gap_problem(lin, small; separations = 5., return_guess = true)
        @test z.problem isa ZeroProblem
        a = z.initial_state
        b = copy(a)
        b[first(z.gaps)] += 0.125
        delta = evaluate_residual(z.problem, b, 1.) - evaluate_residual(z.problem, a, 1.)
        @test norm(delta) ≈ 0.125
        J, dp = evaluate_jacobian(z.problem, a, 1.)
        @test J * (b-a) ≈ delta
        @test norm(dp) > 0
        zc = lin_gap_problem(lin, small; separations = 5., return_guess = true, close_gaps = true)
        @test zc.initial_state[zc.times] == [5.]
        @test length(evaluate_residual(zc.problem, zc.initial_state, 1.)) == length(zc.initial_state)
        times = Float64[]
        for (N, separation, crossings) in ((2, 5., 0), (2, 8., 2), (3, 5., 0))
            result = switch_multipulse(h, o, N, d; separations = fill(separation, N-1))
            check_pulses(quadratic, result, N)
            info = result.segment.metadata
            @test all(t -> abs(t - separation) < 0.1, info.separations)
            for seg in info.multisegment.segments[2:end-1]
                u = seg.values[1, :]
                @test count(<(0), u[1:end-1] .* u[2:end]) == crossings
            end
            push!(times, first(info.separations))
        end
        @test times[2] - times[1] > 2
    end
end

end
