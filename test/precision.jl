# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Test
using DoubleFloats
using LinearAlgebra
using WaveContinuation
using WaveOrbits

@testset "Cross-precision and cross-engine verification (Float32, Float64, Double64, BigFloat)" begin
    # 1. Gauss-Legendre quadrature & Lagrange differentiation across all four precisions.
    for T in (Float32, Float64, Double64, BigFloat)
        for m in (2, 4, 6)
            c, w = gauss_legendre(T, m)
            exact = one(T) / T(2m)
            quad = sum(w[k] * c[k]^(2m - 1) for k in 1:m)
            @test abs(quad - exact) < T(500) * eps(T)
            ops = collocation_matrices(T, m)
            y = ops.sigma .^ m
            dy = T(m) .* (ops.c .^ (m - 1))
            @test maximum(abs, ops.D * y - dy) < T(1000) * eps(T)
        end
    end

    # 2. Generic-precision real Schur & subspace ordering for both real-saddle and saddle-focus Jacobians.
    for T in (Float32, Float64, Double64, BigFloat)
        for P_val in (T(-3), T(1))
            A = T[0 1 0 0; 0 0 1 0; 0 0 0 1; -1 0 -P_val 0]
            es = asymptotic_eigenspace(A)
            @test es.n_unstable == 2
            @test es.n_stable == 2
            @test maximum(abs, transpose(es.unstable_basis) * es.unstable_basis - I) < T(500) * eps(T)
            @test maximum(abs, transpose(es.stable_basis) * es.stable_basis - I) < T(500) * eps(T)
        end
    end

    # 3. Cross-check RationalChebyshevTB (:even) vs Reversible Homoclinic Gauss collocation
    #    on the exact KdV solitary wave u'' = c u - (3/2) u^2, u(x) = c sech^2(√c x / 2).
    c_kdv = 1.6
    u_exact = x -> c_kdv * sech(sqrt(c_kdv) * x / 2)^2
    basis = RationalChebyshevTB(32; L = 5.0, parity = :even)
    prob_spec = SpectralBVPProblem((U, ops, p) -> ops.D2 * U[1, :] .- p .* U[1, :] .+ 1.5 .* (U[1, :] .^ 2); state_dim = 1)
    x_s = spectral_nodes(basis)
    sol_spec = solve_spectral_bvp(prob_spec, basis, reshape(0.9 .* u_exact.(x_s), 1, :), c_kdv)
    @test sol_spec.converged
    @test abs(spectral_evaluate(sol_spec, 0.0)[1] - c_kdv) < 1e-12

    rev_kdv = ReversibleSymmetry(Diagonal([1.0, -1.0]); name = :R1)
    prob_hom = HomoclinicProblem((u, p) -> [u[2], p * u[1] - 1.5 * u[1]^2];
                                 state_dim = 2,
                                 jacobian = (u, p) -> [0.0 1.0; p - 3.0 * u[1] 0.0],
                                 equilibrium = [0.0, 0.0],
                                 half_length = 12.0,
                                 reversibility = rev_kdv)
    disc_hom = CollocationDiscretization(48, 5)
    g_h = mesh_base_grid(disc_hom.mesh)
    x_h = 12.0 .* g_h
    du_exact = x -> -c_kdv * sqrt(c_kdv) * sech(sqrt(c_kdv) * x / 2)^2 * tanh(sqrt(c_kdv) * x / 2)
    guess_h = OrbitSegment(disc_hom.mesh, vcat((0.9 .* u_exact.(x_h))', (0.9 .* du_exact.(x_h))'), 12.0, c_kdv)
    sol_hom = solve_connecting_orbit(prob_hom, guess_h, c_kdv; disc = disc_hom)
    @test sol_hom.segment.converged
    @test abs(sol_hom.segment.values[1, 1] - spectral_evaluate(sol_spec, 0.0)[1]) < 1e-9
    for x_chk in (0.5, 1.5, 3.0)
        @test abs(evaluate_orbit(sol_hom.segment, x_chk; physical = true)[1] - spectral_evaluate(sol_spec, x_chk)[1]) < 1e-9
    end

    # 4. Cross-check PeriodicOrbitProblem (Gauss collocation) vs HarmonicBalanceProblem (HBM)
    #    on the autonomous Van der Pol limit cycle at μ = 1.0 (period, amplitude, and Floquet exponent).
    rhs_vdp = (u, p) -> [u[2], p * (1 - u[1]^2) * u[2] - u[1]]
    jac_vdp = (u, p) -> [0.0 1.0; -2 * p * u[1] * u[2] - 1.0  p * (1 - u[1]^2)]
    p_vdp = 1.0
    disc_po = CollocationDiscretization(48, 4)
    g_po = mesh_base_grid(disc_po.mesh)
    po_prob = PeriodicOrbitProblem(rhs_vdp; state_dim = 2, jacobian = jac_vdp)
    po_guess = OrbitSegment(disc_po.mesh, vcat((2.0 .* cos.(2π .* g_po))', (-2.0 .* sin.(2π .* g_po))'), 6.66, p_vdp)
    po_sol = solve_orbit(po_prob, po_guess, p_vdp; disc = disc_po)
    @test po_sol.segment.converged

    hbm_prob = HarmonicBalanceProblem(rhs_vdp; state_dim = 2, jacobian = jac_vdp, autonomous = true)
    hbm_disc = HarmonicBalanceDiscretization(20)
    a0_g = zeros(2); ac_g = zeros(2, 20); as_g = zeros(2, 20)
    ac_g[1, 1] = 2.0; as_g[2, 1] = -2.0
    hbm_sol = solve_hbm(hbm_prob, hbm_disc, HBMSolution(20, a0_g, ac_g, as_g, 2π / 6.66, p_vdp), p_vdp)
    @test hbm_sol.converged
    @test abs(po_sol.segment.period - hbm_sol.period) < 1e-8

    # Compare non-trivial Floquet multiplier from periodic QR vs exp(μ_Hill * T) from Hill matrix!
    fl_coll = floquet_multipliers(po_prob, po_sol.segment)
    _, idx_triv = findmin(abs.(fl_coll .- 1.0))
    fl_nontriv = fl_coll[idx_triv == 1 ? 2 : 1]
    exps_hill = hill_floquet_exponents(hbm_prob, hbm_sol)
    _, idx_zero = findmin(abs.(exps_hill))
    exp_nontriv = exps_hill[idx_zero == 1 ? 2 : 1]
    @test abs(real(fl_nontriv) - real(exp(exp_nontriv * hbm_sol.period))) < 1e-6
end
