# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveOrbits
using Printf: @printf
using WaveContinuation: PALC, ANM, DirectBordered, continue_branch, HamiltonianUnfolding

# In the Hopf normal form of Kuznetsov (2023), the Stuart–Landau cycle
# has r² = p and unit angular speed.
# Its radial perturbation decays at rate 2p. Check both directions.
tp_sl(u, p) = (p - sum(abs2, u)) * u + [-u[2], u[1]]
tp_sl_jac(u, p) = [p-3u[1]^2-u[2]^2 -1-2u[1]*u[2]; 1-2u[1]*u[2] p-u[1]^2-3u[2]^2]
tp_cycle = PeriodicOrbitProblem(tp_sl; state_dim = 2, jacobian = tp_sl_jac)
function tp_circle(mesh, r, p)
    t = 2π * mesh_base_grid(mesh)
    OrbitSegment(mesh, r * [cos.(t)'; sin.(t)'], 2π, p)
end
tp_sol = solve_orbit(tp_cycle, tp_circle(CollocationMesh(24, 5), 0.5, 0.25), 0.25).segment
tp_rad = hypot.(eachrow(tp_sol.values)...)
tp_mult = sort(abs.(floquet_multipliers(tp_cycle, tp_sol)))
@assert tp_sol.converged && maximum(abs, tp_rad .- 0.5) < 1e-8
@assert abs(tp_sol.period - 2π) < 1e-10 && tp_mult ≈ [exp(-π), 1]
println("Stuart–Landau radius = ", round(tp_rad[1]; digits = 9),
        ", period = ", round(tp_sol.period; digits = 9),
        ", multipliers = ", round.(tp_mult; digits = 9))
##
# Differentiate Boyd's (2003) Bratu solution 2 log(cosh(k/2)/cosh(k(x−1/2)))
# to measure the breakpoint slope error; Gauss collocation predicts order
# 2m (Ascher, Mattheij and Russell, 1995, Section 5.4).
function tp_bratu(M, m)
    k = 1.8
    p = 2k^2 / cosh(k/2)^2
    mesh = CollocationMesh(M, m)
    prob = OrbitBVPProblem((u, p) -> [u[2], -p * exp(u[1])];
        state_dim = 2, bc = (a, b, p) -> [a[1], b[1]])
    seed = OrbitSegment(mesh, zeros(2, M*m+1), 1.0, p)
    sol = solve_orbit(prob, seed, p; tol = 2e-14)
    @assert sol.converged
    maximum(abs, sol.values[2, 1:m:end] + 2k * tanh.(k * (mesh.nodes .- 0.5)))
end
tp_orders = [log2(tp_bratu(8, m) / tp_bratu(16, m)) for m in 2:4]
@assert maximum(abs, tp_orders - [4, 6, 8]) < 0.15
println("Bratu endpoint orders for m = 2, 3, 4 are ", round.(tp_orders; digits = 2))

# Follow the Van der Pol oscillator of Hairer et al. (1993), Section I.16,
# with the tangent corrector of Allgower and Georg (2003) and the Taylor
# arcs of Cochelin (1994) on one shared phase section.
tp_rhs(u, p) = [u[2], p*(1-u[1]^2)*u[2] - u[1]]
tp_jac(u, p) = [0 1; -1-2p*u[1]*u[2] p*(1-u[1]^2)]
tp_vdp = PeriodicOrbitProblem(tp_rhs; state_dim = 2, jacobian = tp_jac,
    param_jacobian = (u, p) -> [0, (1-u[1]^2)*u[2]])
function tp_start(mesh, p)
    t = 2π * mesh_base_grid(mesh)
    seed = OrbitSegment(mesh, 2 * [cos.(t)'; -sin.(t)'], 2π, p)
    solve_orbit(tp_vdp, seed, p).segment
end
tp_disc = CollocationDiscretization(20, 4)
tp_seed = tp_start(tp_disc.mesh, 0.5)
tp_zp = build_zero_problem(tp_vdp, tp_disc; guess = tp_seed)
tp_u0 = pack_segment(tp_seed.values, tp_seed.period)
tp_opts = (; parameter_bounds = (0.4, 3.0), detect_folds = false, linear_solver = DirectBordered())
tp_palc = continue_branch(tp_zp, tp_u0, 0.5,
    PALC(; tp_opts..., step = 0.15, max_step = 0.3, max_steps = 40))
tp_anm = continue_branch(tp_zp, tp_u0, 0.5,
    ANM(; tp_opts..., order = 6, pade = false, tol = 1e-5, max_arcs = 40,
        max_arc_step = 0.4, samples_per_arc = 1))
@assert all(b -> b.status == :boundary && b[end].parameter ≈ 3, (tp_palc, tp_anm))
@assert abs(tp_palc[end].state[end] - tp_anm[end].state[end]) < 1e-6
println("Van der Pol periods at μ = 3 on 20 intervals, PALC and ANM = ",
        round.([tp_palc[end].state[end], tp_anm[end].state[end]]; digits = 6))
##
# A converged discrete cycle can miss a fast jump. The time-shift mode
# should be one, and the second multiplier should be strictly positive.
function tp_follow(seed, loads)
    for p in loads
        seed = solve_orbit(tp_vdp, seed, p).segment
        @assert seed.converged
    end
    seed
end
tp_coarse = tp_follow(tp_seed, 1.0:6.0)
tp_product(s) = sort(abs.(floquet_multipliers(tp_vdp, s; method = :monodromy)))
tp_raw = tp_product(tp_coarse)
@assert abs(last(tp_raw) - 1) > 0.1
println("Uniform M = 20 at μ = 6 gives T = ", round(tp_coarse.period; digits = 6),
        ", product multipliers = ", round.(tp_raw; sigdigits = 4))
##
# Redistribute the same 20 intervals twice (Ascher et al., 1995, Ch. 9).
# Use a finer grid to isolate loss in the matrix product from mesh error.
function tp_move(s, passes)
    for i in 1:passes
        s = solve_orbit(tp_vdp, adapt_mesh(s).segment, s.parameter).segment
        @assert s.converged
    end
    s
end
tp_moved = tp_move(tp_coarse, 2)
tp_ref = tp_move(solve_orbit(tp_vdp, tp_moved, 6.0;
    disc = CollocationDiscretization(320, 8)).segment, 3)
tp_gain = abs((tp_coarse.period - tp_ref.period) / (tp_moved.period - tp_ref.period))
tp_qr = sort(abs.(floquet_multipliers(tp_vdp, tp_ref; method = :periodic_qr)))
tp_direct = first(tp_product(tp_ref))
# The product of both multipliers equals exp(∫ tr J dt) by Liouville's
# formula (Kuznetsov, 2023, Eq. 1.17). Check even the smallest scale.
tp_area(s) = exp(s.parameter * s.period * orbit_integral((u, τ) -> 1-u[1]^2, s))
@assert n_intervals(tp_moved.mesh) == 20 && tp_gain > 100
@assert abs(last(tp_qr) - 1) < 1e-8 && 0 < first(tp_qr) < 1e-30
@assert abs(prod(tp_qr)/tp_area(tp_ref) - 1) < 1e-7
@assert tp_direct == 0 || tp_direct > 1e6 * first(tp_qr)
println("Adapted M = 20 reduces period error by ", round(Int, tp_gain),
        " times. Refined T = ", round(tp_ref.period; digits = 8))
@printf("Periodic QR multipliers = [%.4e, %.9f], small multiplier from product = %.3e\n",
        first(tp_qr), last(tp_qr), tp_direct)
##
# Pin the energy at a turning point. The added gradient coefficient must
# vanish on a conservative orbit (Muñoz-Almaraz et al., 2003).
function tp_pendulum(θ)
    energy = 1 - cos(θ)
    un = HamiltonianUnfolding((u, p) -> [sin(u[1]), u[2]];
        invariants = (u, p) -> 1 - cos(u[1]) + u[2]^2/2)
    prob = PeriodicOrbitProblem((u, p) -> [u[2], -sin(u[1])];
        state_dim = 2, jacobian = (u, p) -> [0 1; -cos(u[1]) 0],
        phase_condition = FixedComponentPhaseCondition(2, 0.0), unfolding = un)
    mesh = CollocationMesh(32, 5)
    t = 2π * mesh_base_grid(mesh)
    seed = OrbitSegment(mesh, θ * [cos.(t)'; -sin.(t)'], 2π, energy)
    sol = solve_orbit(prob, seed, energy; tol = 2e-14)
    @assert sol.segment.converged && abs(sol.segment.values[1, 1] - θ) < 1e-10
    x, w = gauss_legendre(48)
    exact = 2π * sum(w ./ sqrt.(1 .- sin(θ/2)^2 .* sinpi.(x/2).^2))
    (θ, sol.segment.period, exact, abs(only(sol.unfolding)))
end
tp_angle, tp_period, tp_exact, tp_unfold = tp_pendulum(1.0)
@assert abs(tp_period - tp_exact) < 1e-11 && tp_unfold < 1e-14
println("Pendulum amplitude = ", tp_angle, " rad, dimensionless period = ",
        round(tp_period; digits = 10), ", error vs 4K = ", round(abs(tp_period-tp_exact); sigdigits = 3),
        ", |λ| = ", round(tp_unfold; sigdigits = 3))
