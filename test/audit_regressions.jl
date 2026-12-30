# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Test
using DoubleFloats
using LinearAlgebra
using WaveContinuation
using WaveOrbits

const _WO = WaveOrbits

@testset "Adversarial audit regressions and newcomer cross-checks" begin
    @testset "Types and generic Schur/nullspace edge cases" begin
        for T in (Double64, BigFloat)
            # Zero diagonal entries with tiny scale must not deflate to zero eigenvalues
            A_tiny = (eps(T) / T(2)) .* T[0 -1; 1 0]
            F_tiny = _WO._generic_real_schur(A_tiny)
            recon_err = norm(F_tiny.Z * F_tiny.T_mat * transpose(F_tiny.Z) - A_tiny) / norm(A_tiny)
            @test recon_err < T(200) * eps(T)
            @test isapprox(maximum(abs.(imag.(F_tiny.values))), eps(T) / T(2); rtol = T(1e-4))

            # Unbalanced 2x2 conjugate block must survive ordering threshold
            A_unbal = T[1 -inv(eps(T)); T(4) * eps(T) 1]
            ord = _WO._order_real_schur(A_unbal, v -> imag(v) > 0)
            @test ord.n_selected >= 1
            @test any(v -> abs(real(v) - one(T)) < T(1e-4) && abs(abs(imag(v)) - T(2)) < T(1e-4), ord.values)

            # Column-pivoted / transpose-QR null vector with zero leading column
            nv = _WO._generic_null_vector(T[0 1])
            @test all(isfinite, nv)
            @test abs(norm(nv) - one(T)) < T(100) * eps(T)
            @test abs(nv[2]) < T(100) * eps(T)
        end

        # Large-magnitude 2x2 block standardization must not overflow to NaN
        H_big = Double64[1e180 0; 1e180 -1e180]
        Z_big = Matrix{Double64}(I, 2, 2)
        _WO._standardize_2x2_block!(H_big, Z_big, 1)
        @test all(isfinite, H_big) && all(isfinite, Z_big)
    end

    @testset "Quadrature, Lagrange matrices, and segment evaluation edge cases" begin
        # Exact degree-2m L2 inner product and norm (m = 1 linear polynomial on [0, 1])
        seg_lin = OrbitSegment(CollocationMesh(1, 1), [-1.0 1.0], 1.0, 0.0)
        @test isapprox(orbit_l2_norm(seg_lin), 1.0 / sqrt(3.0); atol = 1e-14)
        @test isapprox(orbit_l2_dot([-1.0 1.0], [-1.0 1.0], CollocationMesh(1, 1)), 1.0 / 3.0; atol = 1e-14)

        # Exact match priority and constant-derivative cancellation in Lagrange matrices
        x_close = [0.0, eps(), 2 * eps()]
        E_close = lagrange_eval_matrix(x_close, x_close)
        @test norm(E_close - I, Inf) < 1e-14
        D_cancel = lagrange_diff_matrix([0.0, 0.5, 1.0], [1e-14])
        @test abs((D_cancel * ones(3))[1]) < 1e-12

        # Out-of-range and non-finite evaluation coordinates must error cleanly
        @test_throws Exception evaluate_orbit(seg_lin, -1.0)
        @test_throws Exception evaluate_orbit(seg_lin, Inf)
        @test_throws Exception evaluate_orbit(seg_lin, NaN)

        # Resampling onto a coarser mesh must not copy stale converged=true / residual_norm
        mesh_fine = CollocationMesh(1, 3)
        g_f = mesh_base_grid(mesh_fine)
        seg_cubic = OrbitSegment(mesh_fine, reshape(g_f .^ 3, 1, :), 1.0, 0.0;
                                 residual_norm = 4.44e-16, converged = true)
        seg_coarse = resample_segment(seg_cubic, CollocationMesh(1, 1))
        @test !seg_coarse.converged

        # Large-m Float32 Gauss-Legendre and Gauss-Lobatto nodes must stay finite
        c32, w32 = gauss_legendre(Float32, 8192)
        @test all(isfinite, c32) && all(isfinite, w32)
        @test c32[1] > 0.0f0 && c32[end] < 1.0f0
        cl32 = gauss_lobatto(Float32, 13000)
        @test all(isfinite, cl32) && all(>(0.0f0), diff(cl32))
    end

    @testset "Collocation condensation fallback, mesh monitor, and periodic QR" begin
        # Periodic QR must preserve conjugate pairs under extreme reciprocal scaling
        z_big = 2.0^300
        D_big = Diagonal([z_big, 1.0 / z_big])
        E_big = Diagonal([1.0 / z_big, z_big])
        R_rot = [0.0 -1.0; 1.0 0.0]
        muls_rec = _WO._col_periodic_qr([Matrix(D_big), Matrix(D_big), Matrix(E_big), Matrix(E_big), R_rot])
        @test length(muls_rec) == 2
        @test maximum(abs.(sort(real.(muls_rec)))) < 1e-10
        @test isapprox(sort(imag.(muls_rec)), [-1.0, 1.0]; atol = 1e-10)

        # Condensed linear solver fallback near a local Padé pole
        b_pole = OrbitBVPProblem((u, p) -> p .* u; state_dim = 1,
                                 bc = (u0, u1, p) -> u1,
                                 jacobian = (u, p) -> [p;;])
        d_pole = CollocationDiscretization(1, 3)
        x_pole = zeros(4)
        p_pole = 4.644370709252171
        rhs_pole = ones(4)
        J_pole = first(collocation_jacobian(b_pole, d_pole, x_pole, p_pole))
        sol_pole = solve_collocation_linear(b_pole, d_pole, x_pole, p_pole, rhs_pole)
        @test norm(J_pole * sol_pole - rhs_pole, Inf) < 1e-12

        # Float32 tiny interval underflow on constant orbit must not produce NaN
        s_const32 = OrbitSegment(CollocationMesh(Float32[0.0f0, 1.0f-6, 1.0f0], 8),
                                 ones(Float32, 1, 17), 1.0f0, 0.0f0)
        est32 = estimate_mesh_error(s_const32)
        @test isfinite(est32.max_error) && est32.max_error == 0.0f0
        ad32 = adapt_mesh(s_const32)
        @test all(isfinite, ad32.segment.values)

        # Convenience PeriodicOrbit forwarding for floquet_multipliers and monodromy_matrix
        po_sl = PeriodicOrbitProblem((u, p) -> [p * u[1] - u[2] - u[1] * (u[1]^2 + u[2]^2),
                                                u[1] + p * u[2] - u[2] * (u[1]^2 + u[2]^2)];
                                     state_dim = 2)
        mesh_sl = CollocationMesh(16, 4)
        g_sl = mesh_base_grid(mesh_sl)
        guess_sl = OrbitSegment(mesh_sl, vcat((0.5 .* cos.(2π .* g_sl))', (0.5 .* sin.(2π .* g_sl))'), 2π, 0.25)
        sol_sl = solve_orbit(po_sl, guess_sl, 0.25)
        @test sol_sl isa PeriodicOrbit
        fl_po = floquet_multipliers(po_sl, sol_sl)
        fl_seg = floquet_multipliers(po_sl, sol_sl.segment)
        @test fl_po ≈ fl_seg
        @test monodromy_matrix(po_sl, sol_sl) ≈ monodromy_matrix(po_sl, sol_sl.segment)
    end

    @testset "Spectral BVP and Harmonic Balance audit regressions" begin
        # CRITICAL: Hill mode selector must not reverse stability when real eigenvalues tie
        q_hill1 = HarmonicBalanceProblem((u, p, t) -> (2 * cos(t) - 0.2) .* u;
                                         state_dim = 1, autonomous = false,
                                         jacobian = (u, p, t) -> [2 * cos(t) - 0.2;;])
        d_hill1 = HarmonicBalanceDiscretization(1)
        s_hill1 = solve_hbm(q_hill1, d_hill1, zeros(3), 0.0)
        exps_h1 = hill_floquet_exponents(q_hill1, s_hill1)
        @test length(exps_h1) == 1
        @test real(exps_h1[1]) < 0.0
        @test isapprox(real(exps_h1[1]), -0.2; atol = 1e-8)

        # CRITICAL: 3D system with high natural frequency must not return -2 three times
        A_3d = [-2.0 0.0 0.0; 0.0 1.0 / 3.0 -4.0; 0.0 4.0 1.0 / 3.0]
        q_hill3 = HarmonicBalanceProblem((u, p, t) -> A_3d * u .+ [cos(t), 0.0, 0.0];
                                         state_dim = 3, autonomous = false,
                                         jacobian = (u, p, t) -> A_3d)
        d_hill3 = HarmonicBalanceDiscretization(1)
        u0_3d = zeros(3 * 3)
        s_hill3 = solve_hbm(q_hill3, d_hill3, u0_3d, 0.0)
        exps_h3 = hill_floquet_exponents(q_hill3, s_hill3)
        @test length(exps_h3) == 3
        @test count(e -> isapprox(real(e), -2.0; atol = 1e-6), exps_h3) == 1
        @test count(e -> isapprox(real(e), 1.0 / 3.0; atol = 1e-6), exps_h3) == 2

        # Hill calculation must preserve high-frequency sampling grid n_samples
        q_alias = HarmonicBalanceProblem((u, p, t) -> cos(6 * t) .* u;
                                         state_dim = 1, autonomous = false,
                                         jacobian = (u, p, t) -> [cos(6 * t);;])
        d_alias = HarmonicBalanceDiscretization(1; n_samples = 13)
        s_alias = solve_hbm(q_alias, d_alias, zeros(3), 0.0)
        @test s_alias.n_samples == 13
        exps_alias = hill_floquet_exponents(q_alias, s_alias)
        @test abs(real(exps_alias[1])) < 1e-10

        # HBM Newton line search must backtrack when a full step produces ω <= 0
        q_negw = HarmonicBalanceProblem((u, p) -> [u[2], -u[1]];
                                        state_dim = 2,
                                        unfolding = HamiltonianUnfolding((u, p) -> u))
        s_negw = solve_hbm(q_negw, HarmonicBalanceDiscretization(1),
                           [0.0, 0.0, 0.1, 0.0, 0.0, -0.1, 1.2, 0.0], 1.0)
        @test s_negw.converged && isapprox(s_negw.omega, 1.0; atol = 1e-10)

        # Float32 preservation in solve_hbm with 3-array guess and default omega
        q_f32 = HarmonicBalanceProblem((u, p) -> [u[2], -u[1]]; state_dim = 2, autonomous = false)
        s_f32 = solve_hbm(q_f32, HarmonicBalanceDiscretization(1),
                          (zeros(Float32, 2), Float32[1.0f0; 0.0f0;;], Float32[0.0f0; -1.0f0;;]), 1.0f0)
        @test s_f32 isa HBMSolution{Float32}

        # chebyshev_multiply on ContinuationJet
        jet_mul = chebyshev_multiply([ContinuationJet(1.0, 1.0, 1)], 1)
        @test size(jet_mul) == (1, 1)

        # ultraspherical_linear_bvp oversamples callable forcing to avoid N-point aliasing
        c_ali = ultraspherical_linear_bvp((identity, 1), x -> 4 * x^3 + x^5, ones(5), [1.0]; N = 5)
        @test maximum(abs, chebyshev_values(c_ali) .- spectral_nodes(UltrasphericalBVP(5)) .^ 4) < 1e-13

        # RationalChebyshevTL quadrature weights avoid overflow/underflow at extreme L
        w_huge = spectral_quadrature_weights(RationalChebyshevTL(2; L = 1e160))
        @test all(isfinite, w_huge) && all(>(0), w_huge)
        w_tiny = spectral_quadrature_weights(RationalChebyshevTL(2; L = 1e-170))
        @test all(isfinite, w_tiny) && all(>(0), w_tiny)

        # UltrasphericalBVP rejects Float32 narrow domains with colliding physical nodes
        @test_throws ArgumentError UltrasphericalBVP(8; domain = (1.0f8, 1.0f8 + 16.0f0), T = Float32)

        # Dense spectral_diff_matrix preserves constant nullspace on TL_32 Float32
        D4_tl32 = spectral_diff_matrix(RationalChebyshevTL(32; T = Float32), 4)
        @test norm(D4_tl32 * ones(Float32, 32), Inf) < 1.0f-1
    end

    @testset "Homoclinic, multi-segment, and variational audit regressions" begin
        # Mutable FD aliasing in homoclinic and variational/sensitivity
        h_alias = HomoclinicProblem((u, p) -> u; state_dim = 1)
        @test isapprox(_WO._ho_jac(h_alias, [2.0], 1.0)[1, 1], 1.0; atol = 1e-10)

        s_zero = OrbitSegment(CollocationMesh(1, 2), zeros(1, 3), 1.0, 0.0)
        w_alias = parameter_sensitivity((u, p) -> [0.0], s_zero, (a, b, p) -> a)
        @test w_alias.converged && maximum(abs, w_alias.values) < 1e-12

        # Excess BC rows in parameter_sensitivity must throw DimensionMismatch
        @test_throws DimensionMismatch parameter_sensitivity((u, p) -> [0.0], s_zero,
                                                             (a, b, p) -> [a[1] - p, b[1] - 2 * p])

        # Singular coarse mesh in parameter_sensitivity must report converged=false
        w_sing = parameter_sensitivity((u, p) -> [u[1]], s_zero,
                                       (a, b, p) -> [7 * b[1] - 19 * a[1] - p];
                                       jacobian = (u, p) -> ones(1, 1),
                                       param_jacobian = (u, p) -> [0.0])
        @test !w_sing.converged

        # Prescribed non-equilibrium and non-fixed reversible equilibrium must be rejected
        d_hom = CollocationDiscretization(12, 4)
        R_rev = ReversibleSymmetry([1.0 0.0; 0.0 -1.0])
        h_bad_eq = HomoclinicProblem((u, p) -> [u[2], u[1] - 1.0]; state_dim = 2,
                                     reversibility = R_rev, half_length = 3.0)
        @test_throws ArgumentError solve_connecting_orbit(h_bad_eq,
                                                          OrbitSegment(d_hom.mesh, zeros(2, 49), 3.0, 1.0),
                                                          1.0; disc = d_hom)

        # Non-hyperbolic Hamiltonian-Hopf equilibrium (AUTO rev at P = +2) must be rejected
        A_hh = [0.0 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 -2.0 0.0]
        h_hh = HomoclinicProblem((u, p) -> A_hh * u; state_dim = 4, jacobian = (u, p) -> A_hh,
                                 reversibility = ReversibleSymmetry(Diagonal([1.0, -1.0, 1.0, -1.0])),
                                 half_length = 5.0)
        d_hh = CollocationDiscretization(8, 3)
        @test_throws ArgumentError solve_connecting_orbit(h_hh,
                                                          OrbitSegment(d_hh.mesh, zeros(4, 25), 5.0, 2.0),
                                                          2.0; disc = d_hh)

        # Non-orthogonal involution R^2 = I must have anti_fixed_subspace_basis orthogonal to Fix(R)
        R_nonorth = ReversibleSymmetry([1.0 3.0; 0.0 -1.0])
        Q_fix = fixed_subspace_basis(R_nonorth)
        Q_anti = anti_fixed_subspace_basis(R_nonorth)
        @test norm(transpose(Q_anti) * Q_fix, Inf) < 1e-13

        # Float32 preservation in solve_multisegment and solve_variational
        d32 = CollocationDiscretization(2, 2; T = Float32)
        s32 = OrbitSegment(d32.mesh, zeros(Float32, 1, 5), 1.0f0, 1.0f0)
        ms32 = MultiSegmentProblem([SegmentSpec((u, p) -> [p], 1, d32)],
                                   (a, b, t, p) -> [a[1][1]])
        sol_ms32 = solve_multisegment(ms32, [s32], 1.0f0)
        @test sol_ms32 isa MultiSegmentOrbit{Float32} && sol_ms32.converged

        vp32 = VariationalCollocationProblem((u, p) -> [p], 1;
                                             kind = :tangent,
                                             state_bc = (u0, u1, T, p) -> [u0[1]],
                                             var_bc = (u0, u1, w0, w1, T, μ, p) -> [w0[1] - 1.0f0],
                                             free_multiplier = false, fixed_multiplier = 1.0f0)
        sol_vp32 = solve_variational(vp32, s32, OrbitSegment(d32.mesh, ones(Float32, 1, 5), 1.0f0, 1.0f0), 1.0f0; disc = d32)
        @test sol_vp32 isa VariationalOrbit{Float32} && sol_vp32.converged

        # coupling_jacobian must actually be called by multisegment_jacobian
        cj_called = Ref(false)
        ms_cj = MultiSegmentProblem([SegmentSpec((u, p) -> [p], 1, CollocationDiscretization(2, 2))],
                                    (a, b, t, p) -> [a[1][1]];
                                    coupling_jacobian = (a, b, t, p) -> begin
                                        cj_called[] = true
                                        return (([1.0;;],), ([0.0;;],), zeros(1, 0), [0.0])
                                    end)
        u_cj = pack_multisegment(ms_cj, [zeros(1, 5)], [1.0])
        multisegment_jacobian(ms_cj, u_cj, 1.0)
        @test cj_called[]

        # Non-square multi-segment system must be rejected even when initial residual = 0
        ms_nsq = MultiSegmentProblem([SegmentSpec((u, p) -> [0.0], 1, CollocationDiscretization(2, 2))],
                                     (a, b, t, p) -> Float64[])
        @test_throws DimensionMismatch solve_multisegment(ms_nsq, [OrbitSegment(CollocationMesh(2, 2), zeros(1, 5), 1.0, 0.0)], 0.0)
    end

    @testset "Independent newcomer checks: mKdV solitary wave and Rayleigh oscillator" begin
        # (a) mKdV u'' = c u - 2 u^3 at c = 2.0, exact u(x) = sqrt(2) sech(sqrt(2) x)
        c_mkdv = 2.0
        u_mkdv = x -> sqrt(c_mkdv) * sech(sqrt(c_mkdv) * x)
        du_mkdv = x -> -c_mkdv * sech(sqrt(c_mkdv) * x) * tanh(sqrt(c_mkdv) * x)
        b_mkdv = RationalChebyshevTB(48; L = 3.0, parity = :even)
        p_mkdv_spec = SpectralBVPProblem((U, op, c) -> op.D2 * vec(U) .- c .* vec(U) .+ 2.0 .* (vec(U) .^ 3); state_dim = 1)
        xs = spectral_nodes(b_mkdv)
        sol_mkdv_spec = solve_spectral_bvp(p_mkdv_spec, b_mkdv, reshape(1.2 .* sech.(1.1 .* xs), 1, :), c_mkdv; tol = 1e-13)
        @test sol_mkdv_spec.converged
        @test abs(only(spectral_evaluate(sol_mkdv_spec, 0.0)) - sqrt(c_mkdv)) < 1e-12

        p_mkdv_hom = HomoclinicProblem((u, c) -> [u[2], c * u[1] - 2.0 * u[1]^3];
                                       state_dim = 2,
                                       jacobian = (u, c) -> [0.0 1.0; c - 6.0 * u[1]^2 0.0],
                                       reversibility = ReversibleSymmetry([1.0 0.0; 0.0 -1.0]),
                                       half_length = 14.0)
        d_mkdv_hom = CollocationDiscretization(48, 6)
        xh = 14.0 .* mesh_base_grid(d_mkdv_hom.mesh)
        g_mkdv = OrbitSegment(d_mkdv_hom.mesh, vcat((1.2 .* sech.(1.1 .* xh))', (-1.32 .* sech.(1.1 .* xh) .* tanh.(1.1 .* xh))'), 14.0, c_mkdv)
        sol_mkdv_hom = solve_connecting_orbit(p_mkdv_hom, g_mkdv, c_mkdv; disc = d_mkdv_hom, tol = 1e-13)
        @test sol_mkdv_hom.segment.converged
        @test abs(sol_mkdv_hom.segment.values[1, 1] - only(spectral_evaluate(sol_mkdv_spec, 0.0))) < 1e-11

        # (b) Nonlinear Rayleigh oscillator x'' - mu(1 - (x')^2/3) x' + x = 0 at mu = 1.0
        rhs_ray = (u, μ) -> [u[2], μ * (1.0 - u[2]^2 / 3.0) * u[2] - u[1]]
        jac_ray = (u, μ) -> [0.0 1.0; -1.0  μ * (1.0 - u[2]^2)]
        po_ray = PeriodicOrbitProblem(rhs_ray; state_dim = 2, jacobian = jac_ray)
        d_ray = CollocationDiscretization(48, 5)
        g_ray = mesh_base_grid(d_ray.mesh)
        seg_ray0 = OrbitSegment(d_ray.mesh, vcat((2.0 .* sin.(2π .* g_ray))', (2.0 .* cos.(2π .* g_ray))'), 6.66, 1.0)
        sol_ray_po = solve_orbit(po_ray, seg_ray0, 1.0; disc = d_ray, tol = 1e-13)
        @test sol_ray_po.segment.converged

        hbm_ray = HarmonicBalanceProblem(rhs_ray; state_dim = 2, jacobian = jac_ray, autonomous = true)
        hd_ray = HarmonicBalanceDiscretization(21)
        ac_r = zeros(2, 21); as_r = zeros(2, 21)
        as_r[1, 1] = 2.0; ac_r[2, 1] = 2.0
        sol_ray_hbm = solve_hbm(hbm_ray, hd_ray, (zeros(2), ac_r, as_r, 2π / 6.66), 1.0; tol = 1e-13)
        @test sol_ray_hbm.converged
        @test abs(sol_ray_po.segment.period - sol_ray_hbm.period) < 1e-10
        fl_ray = floquet_multipliers(po_ray, sol_ray_po)
        exps_ray = hill_floquet_exponents(hbm_ray, sol_ray_hbm)
        muls_hill = exp.(sol_ray_hbm.period .* exps_ray)
        @test abs(minimum(abs.(fl_ray .- 1.0))) < 1e-10
        @test maximum(abs.(sort(real.(fl_ray)) .- sort(real.(muls_hill)))) < 1e-9
    end
end
