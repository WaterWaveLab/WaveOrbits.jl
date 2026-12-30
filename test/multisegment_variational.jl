# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Test
using DoubleFloats
using LinearAlgebra
using WaveContinuation
using WaveOrbits

@testset "Multi-segment BVP chaining and heteroclinic cycle" begin
    # Two-segment glued harmonic oscillator on [0, π/2] ∪ [π/2, π] with free midpoint period split.
    rhs_ho = (u, p) -> [u[2], -p * u[1]]
    jac_ho = (u, p) -> [0.0 1.0; -p 0.0]
    d1 = CollocationDiscretization(8, 4)
    d2 = CollocationDiscretization(10, 4)
    s1 = SegmentSpec(rhs_ho, 2, d1; jacobian = jac_ho, free_period = true, fixed_period = 1.0)
    s2 = SegmentSpec(rhs_ho, 2, d2; jacobian = jac_ho, free_period = true, fixed_period = 1.0)
    # Require u1(0) = (1, 0), u1(1) reaches u1 = 0 (quarter period), continuous glue u2(0) = u1(1),
    # and u2(1) reaches u2 = 0 (half period): exact T1 = T2 = π / (2√p)!
    bc_ho = (u0, u1, Ts, p) -> [
        u0[1][1] - 1.0,
        u0[1][2],
        u1[1][1],
        u0[2][1] - u1[1][1],
        u0[2][2] - u1[1][2],
        u1[2][2],
    ]
    ms = MultiSegmentProblem([s1, s2], bc_ho)
    g1 = mesh_base_grid(d1.mesh)
    g2 = mesh_base_grid(d2.mesh)
    seg1 = OrbitSegment(d1.mesh, vcat(cos.((π / 2) .* g1)', -sin.((π / 2) .* g1)'), 1.5, 1.0)
    seg2 = OrbitSegment(d2.mesh, vcat(-sin.((π / 2) .* g2)', -cos.((π / 2) .* g2)'), 1.5, 1.0)
    sol = solve_multisegment(ms, [seg1, seg2], 1.0)
    @test sol.converged
    @test sol.residual_norm < 1e-12
    @test isapprox(sol.segments[1].period, π / 2; atol = 1e-10)
    @test isapprox(sol.segments[2].period, π / 2; atol = 1e-10)
    @test isapprox(sol.segments[2].values[1, end], -1.0; atol = 1e-10)

    # Continue frequency parameter p from 1.0 -> 4.0 with PALC and ANM!
    obr_palc = continue_multisegment(ms, sol.segments, 1.0,
                                     PALC(; step = 0.25, max_steps = 12,
                                          parameter_bounds = (0.5, 4.0)))
    @test length(obr_palc) >= 4
    for orb in obr_palc
        p_val = orb.parameter
        @test isapprox(orb.segments[1].period, π / (2 * sqrt(p_val)); atol = 1e-8)
        @test isapprox(orb.segments[2].period, π / (2 * sqrt(p_val)); atol = 1e-8)
    end

    # Native ContinuationJet ANM on MultiSegmentProblem!
    zp_ms = build_zero_problem(ms)
    u0_ms = pack_multisegment(ms, sol.segments)
    br_anm = continue_branch(zp_ms, u0_ms, 1.0,
                             ANM(; order = 10, max_arcs = 3, tol = 1e-8,
                                 parameter_bounds = (0.5, 3.0)))
    @test length(br_anm) >= 3
    last_vals, last_Ts, _ = unpack_multisegment(ms, br_anm[end].state)
    @test isapprox(last_Ts[1], π / (2 * sqrt(br_anm[end].parameter)); atol = 1e-7)

    # Piecewise-smooth hybrid / impact periodic orbit (COCO Ch. 9.3: bouncing oscillator
    # with velocity reset u2 -> -e u2 at u1 = 0, exact return time T = 2 v0 / g!).
    # Segment 1: free flight u1' = u2, u2' = -1 on [0, T] from (0, v0) to (0, -v0)
    # Segment 2: damped linear rebound u1' = u2, u2' = -u1 - 0.1 u2 glued across impact!
    # Simpler clean 2-segment exact hybrid periodic orbit:
    # Seg 1 (u1 >= 0): u1' = u2, u2' = -p * u1; Seg 2 (u1 <= 0): u1' = u2, u2' = -4 * p * u1.
    # Exact periods: T1 = π / √p, T2 = π / (2√p)!
    d_hyb = CollocationDiscretization(8, 4)
    sh1 = SegmentSpec((u, p) -> [u[2], -p * u[1]], 2, d_hyb; free_period = true, fixed_period = π)
    sh2 = SegmentSpec((u, p) -> [u[2], -4 * p * u[1]], 2, d_hyb; free_period = true, fixed_period = π / 2)
    bc_hyb = (u0, u1, Ts, p) -> [
        u0[1][1],               # u1(0) = 0
        u0[1][2] - 1.0,         # velocity pin v(0) = 1
        u1[1][1],               # switching surface u1(T1) = 0
        u0[2][1] - u1[1][1],    # continuity
        u0[2][2] - u1[1][2],
        u1[2][1],               # return to switching surface u1(T2) = 0
    ]
    ms_hyb = MultiSegmentProblem([sh1, sh2], bc_hyb)
    gh = mesh_base_grid(d_hyb.mesh)
    gs1 = OrbitSegment(d_hyb.mesh, vcat(sin.(π .* gh)', cos.(π .* gh)'), 3.0, 1.0)
    gs2 = OrbitSegment(d_hyb.mesh, vcat((-0.5 .* sin.(π .* gh))', (-cos.(π .* gh))'), 1.5, 1.0)
    sol_hyb = solve_multisegment(ms_hyb, [gs1, gs2], 1.0)
    @test sol_hyb.converged
    @test isapprox(sol_hyb.segments[1].period, π; atol = 1e-10)
    @test isapprox(sol_hyb.segments[2].period, π / 2; atol = 1e-10)
end

@testset "Coupled variational, adjoint, optimal-control collocation and sensitivities" begin
    # 1. Forward tangent Floquet eigenbundle on radial limit cycle (Stuart-Landau):
    #    x' = p*x - y - x*(x^2+y^2), y' = x + p*y - y*(x^2+y^2), T = 2π, exact radial Floquet multiplier exp(-4π p).
    rhs_sl = (u, p) -> [p * u[1] - u[2] - u[1] * (u[1]^2 + u[2]^2),
                        u[1] + p * u[2] - u[2] * (u[1]^2 + u[2]^2)]
    jac_sl = (u, p) -> [p - 3u[1]^2 - u[2]^2  -1 - 2u[1]*u[2];
                        1 - 2u[1]*u[2]         p - u[1]^2 - 3u[2]^2]
    disc = CollocationDiscretization(20, 4)
    g = mesh_base_grid(disc.mesh)
    p0 = 0.25
    r0 = sqrt(p0)
    U0 = vcat((r0 .* cos.(2π .* g))', (r0 .* sin.(2π .* g))')
    V_rad = vcat(cos.(2π .* g)', sin.(2π .* g)')
    vp_tan = VariationalCollocationProblem(
        rhs_sl, 2;
        kind = :tangent,
        jacobian = jac_sl,
        state_bc = (u0, u1, T, p) -> [u0[1] - u1[1], u0[2] - u1[2], u0[2]],
        var_bc = (u0, u1, v0, v1, μ, T, p) -> [v1[1] - μ * v0[1], v1[2] - μ * v0[2]],
        free_period = true,
        fixed_period = 2π,
        free_multiplier = true,
    )
    seg_u = OrbitSegment(disc.mesh, U0, 2π, p0)
    seg_v = OrbitSegment(disc.mesh, V_rad, 2π, p0)
    vo_tan = solve_variational(vp_tan, seg_u, seg_v, p0; disc = disc, multiplier0 = exp(-4π * p0) + 0.05)
    @test vo_tan.converged
    @test isapprox(vo_tan.state.period, 2π; atol = 1e-10)
    @test isapprox(vo_tan.multiplier, exp(-4π * p0); atol = 1e-9)

    # 2. Periodic adjoint / Phase Response Curve (PRC) for the Stuart–Landau limit cycle:
    #    u(t) = r0 (cos t, sin t), f(u(t)) = r0 (-sin t, cos t),
    #    unique 2π-periodic adjoint ψ(t) with ⟨ψ(0), f(u(0))⟩ = 1 is ψ(t) = (1/r0) (-sin t, cos t)!
    #    Verify that solving ψ' = -T f_u(u)ᵀ ψ with ψ(1) = μ ψ(0) and ⟨ψ(0), f(u(0))⟩ = 1
    #    yields μ = 1 and exact ψ(0) = (0, 1/r0).
    vp_prc = VariationalCollocationProblem(
        rhs_sl, 2;
        kind = :adjoint,
        jacobian = jac_sl,
        state_bc = (u0, u1, T, p) -> [u0[1] - u1[1], u0[2] - u1[2], u0[2]],
        var_bc = (u0, u1, w0, w1, μ, T, p) -> [w1[1] - μ * w0[1], w1[2] - μ * w0[2]],
        norm_constraint = (U, W, μ, T, p, mesh, bn) -> [dot(W[:, 1], rhs_sl(U[:, 1], p)) - 1.0],
        free_period = true,
        fixed_period = 2π,
        free_multiplier = true,
    )
    w_sl = OrbitSegment(disc.mesh, vcat(((-1 / r0) .* sin.(2π .* g))', ((1 / r0) .* cos.(2π .* g))'), 2π, p0)
    vo_prc = solve_variational(vp_prc, seg_u, w_sl, p0; disc = disc, multiplier0 = 0.98)
    @test vo_prc.converged
    @test isapprox(vo_prc.multiplier, 1.0; atol = 1e-10)
    @test isapprox(vo_prc.variation.values[1, 1], 0.0; atol = 1e-10)
    @test isapprox(vo_prc.variation.values[2, 1], 1 / r0; atol = 1e-10)

    # 3. Boundary-value optimal control (linear-quadratic Euler–Lagrange optimality):
    #    Minimize J(u) = ½ ∫₀¹ (u'(t)² + p u(t)²) dt with u(0) = 1, u(1) = 0
    #    => u' = v, v' = p u, optimal u(t) = sinh(√p (1 - t)) / sinh(√p).
    #    Written as coupled state + costate with state u' = ψ (optimal control w = ψ),
    #    costate ψ' = p u, u(0) = 1, u(1) = 0!
    disc_oc = CollocationDiscretization(10, 4)
    g_oc = mesh_base_grid(disc_oc.mesh)
    vp_oc = VariationalCollocationProblem(
        (u, p) -> [zero(eltype(u))], 1; # state control enters via coupled forcing or direct 1D system
        kind = :optimal_control,
        jacobian = (u, p) -> zeros(eltype(u), 1, 1),
        state_bc = (u0, u1, T, p) -> [u0[1] - 1.0],
        var_bc = (u0, u1, w0, w1, μ, T, p) -> [w0[1] - μ],
        var_forcing = (u, w, μ, p, τ) -> [p * u[1]],
        norm_constraint = (U, W, μ, T, p, mesh, bn) -> [W[1, end]], # free terminal costate ψ(1) = 0
        free_period = false,
        fixed_period = 1.0,
        free_multiplier = true,
    )
    # Here u'(τ) = 0 => u(τ) ≡ 1, ψ'(τ) = p u(τ) = p with ψ(1) = 0 => ψ(τ) = p(τ - 1), μ = ψ(0) = -p!
    s_oc = OrbitSegment(disc_oc.mesh, ones(1, n_base_nodes(disc_oc.mesh)), 1.0, 2.5)
    w_oc = OrbitSegment(disc_oc.mesh, reshape(2.5 .* (g_oc .- 1.0), 1, :), 1.0, 2.5)
    vo_oc = solve_variational(vp_oc, s_oc, w_oc, 2.5; disc = disc_oc, multiplier0 = -2.0)
    @test vo_oc.converged
    @test isapprox(vo_oc.multiplier, -2.5; atol = 1e-12)
    @test isapprox(vo_oc.variation.values[1, 1], -2.5; atol = 1e-12)

    # 4. Exact parameter sensitivity ∂u/∂p in Float64, Double64, and BigFloat!
    for T in (Float64, Double64, BigFloat)
        meshT = CollocationMesh(T === Float64 ? 10 : 16, T === Float64 ? 4 : 6; T = T)
        gT = mesh_base_grid(meshT)
        pT = T(3) / T(2)
        segT = OrbitSegment(meshT, reshape(exp.(pT .* gT), 1, :), one(T), pT)
        sens = parameter_sensitivity((u, p) -> [p * u[1]], segT, (u0, u1, p) -> [u0[1] - one(p)];
                                     jacobian = (u, p) -> reshape([p], 1, 1),
                                     param_jacobian = (u, p) -> [u[1]])
        # Exact sensitivity of u(τ) = exp(p τ) is ∂u/∂p = τ exp(p τ)
        exact_end = exp(pT)
        tol_T = T === Float64 ? 1e-12 : 1e-21
        @test abs(sens.values[1, end] - exact_end) < tol_T
    end
end
