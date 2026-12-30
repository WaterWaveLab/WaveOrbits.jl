# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveOrbits
using LinearAlgebra: Diagonal, I, dot
using WaveContinuation: PALC, ANM, KrylovBordered, continue_branch, folds

# Match the reflection symmetry to Boyd's whole-line map (1987).
# Use the pulse of Korteweg and de Vries (1895) and the Allen–Cahn
# kink given by Nepomnyashchy in Colinet (2010), p. 76.
function tsh_kdv(L, c = 1.6; N = 32)
    basis = RationalChebyshevTB(N; L, parity = :even, T = typeof(c))
    prob = SpectralBVPProblem((U, op, c) -> op.D2 * vec(U) - c * vec(U) + (3//2) * vec(U).^2)
    guess = (101c/100) .* sech.(sqrt(c) .* spectral_nodes(basis) ./ 2).^2
    tol = max(eps(c)^(3//4), 100eps(c))
    sol = solve_spectral_bvp(prob, basis, guess, c; tol)
    @assert sol.converged
    sol
end
tsh_crest_err(sol) = abs(only(spectral_evaluate(sol, 0)) - sol.parameter)
tsh_wave = tsh_kdv(5.0)
tsh_odd = RationalChebyshevTB(32; L = 5.0, parity = :odd)
tsh_kink = solve_spectral_bvp(SpectralBVPProblem((U, op, p) ->
    op.D2 * vec(U) + vec(U) - vec(U).^3), tsh_odd,
    1.01 * tanh.(spectral_nodes(tsh_odd)/sqrt(2)), 1.0)
@assert tsh_crest_err(tsh_wave) < 1e-13 && tsh_kink.converged
@assert abs(only(spectral_evaluate(tsh_kink, -1)) + tanh(1/sqrt(2))) < 1e-10

# On the half-line impose u(0) = 1 using Tₖ(−1) = (−1)ᵏ.
function tsh_half(U, op, p)
    u = vec(U)
    r = op.D2*u - u + p*exp.(-op.x)
    r[1] = dot((-1.0).^(0:23), spectral_coefficients(op.basis, u)) - 1
    r
end
tsh_tl = solve_spectral_bvp(SpectralBVPProblem(tsh_half),
    RationalChebyshevTL(24; L = 8.0), zeros(24), 1.0; tol = 1e-10)
tsh_half_err = maximum(abs, vec(tsh_tl.values) - (1 .+ tsh_tl.nodes/2).*exp.(-tsh_tl.nodes))
@assert tsh_tl.converged && tsh_half_err < 1e-8

# Check the normalization in Olver and Townsend (2013), Eq. (2.2).
# The constant mode takes 1/π, higher modes 2/π. Solve u″ = 2 with
# u(−1) = 1 and u(1) = 3 to recover 1 + x + x² = 1.5 T₀ + T₁ + 0.5 T₂.
tsh_B = [((-1.0).^(0:15))'; ones(16)']
tsh_coeff = ultraspherical_linear_bvp((0, 0, 1), x -> 2.0, tsh_B, [1.0, 3.0]; N = 16)
tsh_grid = spectral_nodes(UltrasphericalBVP(16))
@assert tsh_coeff ≈ [1.5; 1.0; 0.5; zeros(13)]
@assert chebyshev_coefficients(1 .+ tsh_grid .+ tsh_grid.^2) ≈ tsh_coeff
println("Even KdV crest = ", round(only(spectral_evaluate(tsh_wave, 0)); digits = 12),
        ", odd kink at x = −1 is ", round(only(spectral_evaluate(tsh_kink, -1)); digits = 7))
println("Half-line error = ", round(tsh_half_err; sigdigits = 3),
        ", first three Chebyshev coefficients = ", round.(tsh_coeff[1:3]; digits = 8))
##
# Continue a forced Duffing response through both turns with the same
# five harmonics and terminal frequency for both methods (Karkar, 2012).
function tsh_duffing()
    rhs(u, ω, t) = [u[2], 0.08cos(ω*t) - 0.1u[2] - u[1] - u[1]^3]
    jac(u, ω, t) = [0 1; -1-3u[1]^2 -0.1]
    dp(u, ω, t) = ([0, -0.08t*sin(ω*t)], [0, -0.08ω*sin(ω*t)])
    prob = HarmonicBalanceProblem(rhs; state_dim = 2, autonomous = false,
        omega_from_param = true, jacobian = jac, param_jacobian = dp)
    disc = HarmonicBalanceDiscretization(5)
    ω = 0.9
    response = 0.08 / (1 - ω^2 + 0.1im*ω)
    a, b = zeros(2, 5), zeros(2, 5)
    a[:, 1] = [real(response), -ω*imag(response)]
    b[:, 1] = [-imag(response), -ω*real(response)]
    seed = solve_hbm(prob, disc, (zeros(2), a, b), ω; tol = 1e-13)
    @assert seed.converged
    u = pack_hbm(seed.a0, seed.acos, seed.asin, ω; free_omega = false)
    z = build_zero_problem(prob, disc)
    bounds = (0.88, 1.38)
    palc = continue_branch(z, u, ω, PALC(; step = 0.025, max_step = 0.035,
        max_steps = 150, newton_tol = 1e-13, parameter_bounds = bounds))
    anm = continue_branch(z, u, ω, ANM(; order = 18, tol = 1e-9, max_arcs = 35,
        polish_tol = 1e-13, samples_per_arc = 3, parameter_bounds = bounds))
    @assert all(b -> b.status == :boundary && length(folds(b)) == 2, (palc, anm))
    palc, anm
end
tsh_palc, tsh_anm = tsh_duffing()
tsh_turns(branch) = sort([f.point.parameter for f in folds(branch)])
tsh_diff = maximum(abs, tsh_turns(tsh_palc) - tsh_turns(tsh_anm))
tsh_ratio = tsh_palc.factorizations / tsh_anm.factorizations
@assert tsh_diff < 1e-12 && tsh_ratio > 5
println("Duffing folds at ω = ", round.(tsh_turns(tsh_palc); digits = 8),
        ", difference = ", round(tsh_diff; sigdigits = 3),
        ", PALC/ANM factorization ratio = ", round(tsh_ratio; digits = 1))
##
# A short map undersamples the tails. An even cutoff can also hide an
# unresolved odd harmonic in an oscillator with half-period antisymmetry.
tsh_bad = tsh_kdv(2.5)
tsh_loss = tsh_crest_err(tsh_bad) / tsh_crest_err(tsh_wave)
@assert tsh_loss > 1000
tsh_rhs(u, p) = [u[2], p*(1-u[1]^2)*u[2] - u[1]]
tsh_jac(u, p) = [0 1; -1-2p*u[1]*u[2] p*(1-u[1]^2)]
tsh_vdp = HarmonicBalanceProblem(tsh_rhs; state_dim = 2, jacobian = tsh_jac)
function tsh_hbm(H)
    a, b = zeros(2, H), zeros(2, H)
    a[1, 1], b[2, 1] = 2, -2
    sol = solve_hbm(tsh_vdp, HarmonicBalanceDiscretization(H), (zeros(2), a, b, 1.0), 1.0)
    @assert sol.converged
    sol
end
tsh_two, tsh_three, tsh_twelve = tsh_hbm.((2, 3, 12))
@assert tsh_two.tail_ratio < 1e-12 && tsh_three.tail_ratio > 0.3 > tsh_twelve.tail_ratio
@assert abs(tsh_two.period - tsh_twelve.period) > 0.3
println("Changing L from 5 to 2.5 multiplies crest error by ", round(tsh_loss; sigdigits = 3))
println("Tail ratios for H = 2, 3, 12 are ",
        round.([tsh_two.tail_ratio, tsh_three.tail_ratio, tsh_twelve.tail_ratio]; sigdigits = 3))
##
# Compare the Hill and collocation return maps over one period.
tsh_fine = tsh_hbm(14)
tsh_hill = sort(abs.(exp.(tsh_fine.period * hill_floquet_exponents(tsh_vdp, tsh_fine))))
tsh_mesh = CollocationMesh(48, 5)
tsh_guess = OrbitSegment(tsh_mesh, reduce(hcat, [hbm_evaluate(tsh_fine, t*tsh_fine.period)
    for t in mesh_base_grid(tsh_mesh)]), tsh_fine.period, 1.0)
tsh_coll = PeriodicOrbitProblem(tsh_rhs; state_dim = 2, jacobian = tsh_jac)
tsh_orbit = solve_orbit(tsh_coll, tsh_guess, 1.0).segment
tsh_qr = sort(abs.(floquet_multipliers(tsh_coll, tsh_orbit)))
tsh_gap = maximum(abs, tsh_qr - tsh_hill)
@assert tsh_orbit.converged && tsh_gap < 1e-8 && tsh_fine.tail_ratio < tsh_twelve.tail_ratio
println("Restored L = 5 crest error = ", round(tsh_crest_err(tsh_wave); sigdigits = 3),
        ", H = 14 multipliers = ", round.(tsh_hill; sigdigits = 8),
        ", maximum difference from QR = ", round(tsh_gap; sigdigits = 3))
##
# A periodic eight-site discretization of uₜₜ = uₓₓ − u + u³ with Δx = 3.
# Pin the central amplitude, then compare matrix-free and direct solves.
function tsh_breather()
    lap(v) = (circshift(v, 1) + circshift(v, -1) - 2v)/9 - v
    force(u, p) = u.^3
    opts = (; state_dim = 8, second_order = true, amplitude_from_param = true)
    A = reduce(hcat, lap.(eachcol(Matrix{Float64}(I, 8, 8))))
    dense = PDEHarmonicBalanceProblem(A, force; opts...,
        nonlinear_jacobian = (u, p) -> Diagonal(3u.^2))
    op = PDEHarmonicBalanceProblem(lap, force; opts...,
        nonlinear_jacobian = (u, p, v) -> 3u.^2 .* v)
    disc = HarmonicBalanceDiscretization(5)
    a = zeros(8, 5)
    a[[1, 2, 8], 1] = [0.7, 0.2, 0.2]
    sol = solve_hbm(dense, disc, (zeros(8), a, zeros(8, 5), 0.9), 0.7; tol = 1e-13)
    pack(s) = pack_hbm(s.a0, s.acos, s.asin, s.omega, s.aux_params)
    krylov = KrylovBordered(; restart = length(pack(sol))+1, maxiter = 400, rtol = 1e-11)
    branch = continue_branch(build_zero_problem(op, disc), pack(sol), 0.7,
        PALC(; step = 0.02, max_steps = 1, linear_solver = krylov, newton_tol = 1e-10))
    ref = solve_hbm(dense, disc, sol, branch[end].parameter)
    @assert sol.converged && ref.converged && length(branch) == 2 && branch.factorizations == 0
    sol, maximum(abs, pack(ref) - branch[end].state)
end
tsh_kg, tsh_kg_err = tsh_breather()
@assert tsh_kg_err < 1e-9 && tsh_kg.acos[1, 1] ≈ 0.7
println("Klein–Gordon breather, Δx = 3, dimensionless period = ",
        round(tsh_kg.period; digits = 7), ", direct vs Krylov error = ",
        round(tsh_kg_err; sigdigits = 3))
