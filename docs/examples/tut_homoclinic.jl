# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveOrbits
using LinearAlgebra: Diagonal, dot, norm
using WaveContinuation: HamiltonianUnfolding

# Project the endpoint onto the decaying eigenspace (Beyn, 1990).
# Compare the entire state, including its derivative, with the exact wave.
th_kdv(u, c) = [u[2], c*u[1] - 3u[1]^2/2]
th_R = ReversibleSymmetry([1 0; 0 -1])
function th_sample(f, mesh, x0, duration, p)
    x = x0 .+ duration .* mesh_base_grid(mesh)
    OrbitSegment(mesh, reduce(hcat, f.(x)), duration, p)
end
function th_pulse(T, c = 1.0; M = 40, m = 6)
    mesh = CollocationMesh(M, m; T = typeof(c))
    exact(x) = c * sech(sqrt(c)*x/2)^2 * [one(c), -sqrt(c)*tanh(sqrt(c)*x/2)]
    seed = th_sample(exact, mesh, zero(c), T, c)
    prob = HomoclinicProblem(th_kdv; state_dim = 2, half_length = T, reversibility = th_R)
    sol = solve_connecting_orbit(prob, seed, c).segment
    @assert sol.converged
    (; sol, seed, err = maximum(abs, sol.values - seed.values))
end
function th_kink(T)
    exact(x) = [tanh(x/sqrt(2)), sech(x/sqrt(2))^2/sqrt(2)]
    seed = th_sample(exact, CollocationMesh(80, 6), -T, 2T, 1.0)
    prob = HeteroclinicProblem((u, p) -> [u[2], u[1]^3 - u[1]]; state_dim = 2,
        u_minus = [-1.0, 0.0], u_plus = [1.0, 0.0], half_length = T)
    sol = solve_connecting_orbit(prob, seed, 1.0).segment
    @assert sol.converged
    maximum(abs, sol.values - seed.values)
end
th_rates = [log(th_pulse(6.0).err/th_pulse(7.0).err), log(th_kink(6.0)/th_kink(7.0))]
@assert maximum(abs, th_rates - [2, 2sqrt(2)]) < 0.02
println("Measured projection decay rates for KdV and the Allen–Cahn kink = ",
        round.(th_rates; digits = 4), ", predicted = 2 and 2√2")
##
# The cubic strut in Doedel and Oldeman (2012), Chapter 26, has two
# reversals. Only R₁ keeps a localized crest at the double real root.
th_cubic(u, p) = [u[2], u[3], u[4], -p*u[3] - u[1] + u[1]^3]
th_A(u, p) = [0 1 0 0; 0 0 1 0; 0 0 0 1; 3u[1]^2-1 0 -p 0]
function th_bump(x, a, k, ω = 0.0)
    t = tanh(k*x)
    y = a*sech(k*x)^2 * cis(ω*x)
    v, w = im*ω - 2k*t, -2k^2*(1-t^2)
    real.(y .* [1, v, v^2+w, v^3+3v*w-2k*t*w])
end
function th_branch(odd, loads)
    orientation = odd ? -1 : 1
    rev = ReversibleSymmetry(Diagonal(orientation * [1, -1, 1, -1]); name = odd ? :R2 : :R1)
    prob = HomoclinicProblem(th_cubic; state_dim = 4, jacobian = th_A,
        half_length = 20.0, reversibility = rev)
    packet(x) = th_bump(x, 1.1, 0.45, 0.8)
    profile(x) = odd ? packet(x-2) - packet(x+2) : th_bump(x, 1.5, 0.65)
    seed = th_sample(profile, CollocationMesh(36, 5), 0.0, 20.0, first(loads))
    map(loads) do p
        orbit = solve_connecting_orbit(prob, seed, p)
        seed = orbit.segment
        @assert seed.converged && maximum(abs, seed.values[1, :]) > 0.5
        tests = homoclinic_test_functions(prob, orbit)
        @assert abs(tests.belyakov_stable + p + 2) < 1e-10
        (; p, sol = seed, belyakov = tests.belyakov_stable)
    end
end
th_even = th_branch(false, -2.2:0.1:-1.8)
th_odd = th_branch(true, 1.0:-0.1:-1.4)
@assert first(th_even).belyakov > 0 > last(th_even).belyakov
@assert abs(th_even[3].belyakov) < 1e-12 && all(q -> q.belyakov < 0, th_odd)
println("R₁ discriminant at P = −2.2, −2, −1.8 is ",
        round.([q.belyakov for q in th_even[1:2:end]]; digits = 5))
println("R₂ followed from P = 1 to ", last(th_odd).p, " on the saddle-focus side")
##
# Fixing u(T) = 0 cuts off the leading exponential. Reflection supplies
# u′(0) = 0 on the positive half, hence the same clamp at the other end.
function th_truncation(T)
    q = th_pulse(T)
    clamp_bc = (a, b, p) -> [a[2], b[1]]
    prob = OrbitBVPProblem(th_kdv; state_dim = 2, fixed_period = T, bc = clamp_bc)
    sol = solve_orbit(prob, q.seed, 1.0)
    @assert sol.converged
    (T, q.err, maximum(abs, sol.values - q.seed.values))
end
th_T, th_proj, th_clamp = th_truncation(6.0)
th_clamp_rate = log(th_clamp / last(th_truncation(7.0)))
@assert th_clamp > 300th_proj && abs(th_clamp_rate - 1) < 0.01
println("At T = 6 the clamped error is ", round(th_clamp; sigdigits = 4),
        " and the projection error is ", round(th_proj; sigdigits = 4),
        ". Clamped decay rate = ", round(th_clamp_rate; digits = 4))
##
# At a = 3 the orbit flip of Champneys and Groves (1997), Eqs. (26–27),
# fixes b. Use canonical momenta for the Hamiltonian gradient.
th_b = (sqrt(65.0) + 3)/4
function th_grad(u, b)
    x, y, v, w = u
    [-3x^2/2 - 3x + y^2/2, v - b*y + x*y, y, 15w/2]
end
function th_fifth(u, b)
    g = th_grad(u, b)
    [g[3], g[4], -g[1], -g[2]]
end
function th_exact(t)
    x, y, v, w = th_bump(t, 3*(th_b+1/2), sqrt(3*(2th_b+1)/4))
    [x, y, -2w/15 + th_b*y - x*y, 2v/15]
end
th_ham = HomoclinicProblem(th_fifth; state_dim = 4, half_length = 5.0,
    jacobian = (u, b) -> [0 1 0 0; 0 0 0 7.5; 3u[1]+3 -u[2] 0 0; -u[2] b-u[1] -1 0],
    unfolding = HamiltonianUnfolding(th_grad))
th_guess = th_sample(th_exact, CollocationMesh(120, 8), -5.0, 10.0, th_b)
th_flip = solve_connecting_orbit(th_ham, th_guess, th_b; tol = 1e-12)
th_adj = bounded_adjoint_solution(th_ham, th_flip)
th_lambda = abs(only(th_flip.unfolding))
th_err = maximum(abs, th_flip.segment.values[1, :] - th_guess.values[1, :])
th_tangent = reduce(hcat, [th_fifth(u, th_b) for u in eachcol(th_flip.segment.values)])
th_orth = abs(orbit_l2_dot(th_adj.variation.values, th_tangent, th_guess.mesh))
@assert th_flip.segment.converged && th_adj.converged && th_err < 1e-10
@assert th_lambda < 1e-13 && th_orth < 1e-11
println("Fifth-order KdV profile error = ", round(th_err; sigdigits = 3),
        ", |λ| = ", round(th_lambda; sigdigits = 3),
        ", absolute mean adjoint pairing = ", round(th_orth; sigdigits = 3))
##
# The test environment supplies Double64 for this precision check.
push!(LOAD_PATH, joinpath(pkgdir(WaveOrbits), "test"))
using DoubleFloats: Double64
pop!(LOAD_PATH)
th_initial = asymptotic_eigenspace(Double64[0 1; 1 0]).stable_basis
th_next = continue_schur_basis(Double64[0 1; 1.01 0], th_initial; kind = :stable)
th_high = th_pulse(Double64(16), one(Double64); M = 32, m = 7)
th_crest = abs(th_high.sol.values[1, 1] - 1)
@assert eltype(th_next) == Double64 && dot(th_next, th_initial) > 0.999
@assert abs(norm(th_next) - 1) < 1e-28 && th_crest < 1e-16
println("Double64 stable frame overlap = ", round(Float64(dot(th_next, th_initial)); digits = 7),
        ", dimensionless KdV crest error = ", round(Float64(th_crest); sigdigits = 4))
