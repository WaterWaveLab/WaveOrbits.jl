# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveOrbits
using WaveContinuation: evaluate_residual, evaluate_jacobian
using LinearAlgebra: Diagonal, norm, dot
using SparseArrays: sparse

# For the strut of Buffoni, Champneys and Toland (1996), Eq. (1.1),
# the stable roots at P = 1 are −1/2 ± i√3/2.
tm_field(u, p) = [u[2], u[3], u[4], -p*u[3] - u[1] + u[1]^2]
tm_jac(u, p) = [0 1 0 0; 0 0 1 0; 0 0 0 1; 2u[1]-1 0 -p 0]
tm_prob = HomoclinicProblem(tm_field; state_dim = 4, jacobian = tm_jac,
    half_length = 25.0, reversibility = ReversibleSymmetry(Diagonal([1, -1, 1, -1])))
function tm_bump(x)
    k = 0.65
    t = tanh(k*x)
    v, w = -2k*t, -2k^2*(1-t^2)
    1.5sech(k*x)^2 * [1, v, v^2+w, v^3+3v*w-2k*t*w]
end
tm_disc = CollocationDiscretization(50, 5)
tm_seed = OrbitSegment(tm_disc.mesh, reduce(hcat, tm_bump.(25mesh_base_grid(tm_disc.mesh))), 25.0, 1.0)
tm_one = solve_connecting_orbit(tm_prob, tm_seed, 1.0)
tm_adj = bounded_adjoint_solution(tm_prob, tm_one)
tm_roots = asymptotic_eigenspace(tm_jac(zeros(4), 1.0)).stable_eigvals
tm_Z = evaluate_orbit(tm_adj.variation, 0.5)
tm_lin = LinMultiPulseProblem(tm_prob, tm_one, 2; lin_vector = tm_Z)
@assert tm_one.segment.converged && tm_adj.converged && orbit_l2_norm(tm_adj.variation) ≈ 1
@assert norm(tm_lin.lin_vector) ≈ 1 && abs(dot(tm_lin.lin_vector, tm_lin.section_normal)) < 1e-12
@assert sort(tm_roots; by = imag) ≈ [-0.5-im*sqrt(3)/2, -0.5+im*sqrt(3)/2]
println("Primary crest = ", round(tm_one.segment.values[1, 1]; digits = 7),
        ", tail decay = ", -round(real(first(tm_roots)); digits = 5),
        ", tail frequency = ", round(abs(imag(first(tm_roots))); digits = 6),
        ", adjoint norm = ", round(orbit_l2_norm(tm_adj.variation); digits = 6))
##
# With the return time fixed, allow two scalar jumps parallel to Z.
# Solve the open problem before reading its first gap (Doedel and Oldeman,
# 2012, Chapter 27). Superposed initial samples have zero jump by design.
function tm_open(T, disc = CollocationDiscretization(20, 5))
    z = lin_gap_problem(tm_lin, disc; separations = T, return_guess = true)
    u = copy(z.initial_state)
    r = evaluate_residual(z.problem, u, 1.0)
    defect = maximum(abs, r[1:12*(n_base_nodes(disc.mesh)-1)])
    for i in 1:15
        norm(r, Inf) < 1e-11 && break
        J, _ = evaluate_jacobian(z.problem, u, 1.0)
        u -= sparse(J) \ r
        r = evaluate_residual(z.problem, u, 1.0)
    end
    @assert norm(r, Inf) < 1e-11
    (; T, gap = u[first(z.gaps)], defect)
end
tm_sweep = tm_open.(5.0:0.2:9.0)
tm_brackets = [(a.T, b.T) for (a, b) in zip(tm_sweep, tm_sweep[2:end]) if a.gap*b.gap < 0]
@assert tm_brackets == [(5.0, 5.2), (7.8, 8.0)]
println("Sign changes of the first Lin gap bracket two separations in ", tm_brackets)
##
# Adding shifted copies solves the isolated tails but leaves the quadratic
# cross term between pulses. Even after correcting the ODE the gap opens.
tm_miss = tm_open(5.6)
@assert tm_miss.defect > 0.1 && abs(tm_miss.gap) > 0.3
println("At separation 5.6 the initial stage defect is ", round(tm_miss.defect; digits = 5),
        " and the corrected gap is ", round(tm_miss.gap; digits = 5))
##
# Free each inner flight time; the residual checks the ODE on the join.
function tm_close(N, T)
    sol = switch_multipulse(tm_prob, tm_one, N, tm_disc; separations = fill(T, N-1), tol = 1e-12)
    info = sol.segment.metadata
    @assert sol.segment.converged && maximum(abs, info.gaps) < 1e-12
    @assert sol.segment.residual_norm < 1e-12
    sol.segment
end
tm_states = (tm_close(2, 5.0), tm_close(2, 8.0), tm_close(3, 5.0))
tm_times = [s.metadata.separations for s in tm_states]
tm_gap = maximum(maximum(abs, s.metadata.gaps) for s in tm_states)
@assert all(a < first(t) < b for ((a, b), t) in zip(tm_brackets, tm_times))
@assert length(last(tm_times)) == 2 && first(last(tm_times)) ≈ last(last(tm_times))
println("Separations for 2(1), 2(2), 3(1,1) = ", [round.(t; digits = 6) for t in tm_times])
println("Largest closed gap = ", round(tm_gap; sigdigits = 3), ", joined residual = ",
        round(maximum(s.residual_norm for s in tm_states); sigdigits = 3))
##
# Glue two harmonic half-cycles across x = 0, with speed one on entry.
# See Dankowicz and Schilder (2013), Chapters 9–10, for segment gluing.
function tm_hybrid(p)
    d = CollocationDiscretization(10, 4)
    spec(k) = SegmentSpec((u, p) -> [u[2], -k*p*u[1]], 2, d; free_period = true)
    glue(a, b, T, p) = [a[1][1], a[1][2]-1, b[1][1],
        a[2][1]-b[1][1], a[2][2]-b[1][2], b[2][1]]
    prob = MultiSegmentProblem([spec(1), spec(4)], glue)
    t = π * mesh_base_grid(d.mesh)
    left = OrbitSegment(d.mesh, [sin.(t)'/sqrt(p); cos.(t)'], 3/sqrt(p), p)
    right = OrbitSegment(d.mesh, [-sin.(t)'/(2sqrt(p)); -cos.(t)'], 1.5/sqrt(p), p)
    sol = solve_multisegment(prob, [left, right], p)
    @assert sol.converged && maximum(abs, [s.period for s in sol.segments] -
                                        [π, π/2]/sqrt(p)) < 1e-10
    sol.segments
end
tm_hyb = tm_hybrid(1.0)

# Normalize the Stuart–Landau phase response by ψ(0) ⋅ f(u(0)) = 1.
function tm_response()
    mesh = CollocationMesh(24, 5)
    t = 2π * mesh_base_grid(mesh)
    f(u, p) = (p - sum(abs2, u)) * u + [-u[2], u[1]]
    jac(u, p) = [p-3u[1]^2-u[2]^2 -1-2u[1]*u[2]; 1-2u[1]*u[2] p-u[1]^2-3u[2]^2]
    prob = VariationalCollocationProblem(f, 2; kind = :adjoint, jacobian = jac,
        state_bc = (a, b, T, p) -> [a-b; a[2]],
        var_bc = (a, b, v, w, μ, T, p) -> w - μ*v,
        norm_constraint = (U, W, μ, T, p, mesh, bn) -> [dot(W[:, 1], f(U[:, 1], p))-1],
        free_period = true, free_multiplier = true)
    cycle = OrbitSegment(mesh, 0.5 * [cos.(t)'; sin.(t)'], 2π, 0.25)
    exact = 2 * [-sin.(t)'; cos.(t)']
    guess = OrbitSegment(mesh, exact, 2π, 0.25)
    sol = solve_variational(prob, cycle, guess, 0.25; multiplier0 = 0.98)
    @assert sol.converged && abs(sol.multiplier-1) < 1e-10
    (; t, exact, values = sol.variation.values, err = maximum(abs, sol.variation.values - exact))
end
tm_prc = tm_response()

# For u′ = pu, u(0) = 1 the exact endpoint sensitivity is exp(p).
push!(LOAD_PATH, joinpath(pkgdir(WaveOrbits), "test"))
using DoubleFloats: Double64
pop!(LOAD_PATH)
function tm_sensitivity(T)
    mesh = CollocationMesh(16, 6; T)
    p = T(3)/2
    profile = reshape(exp.(p * mesh_base_grid(mesh)), 1, :)
    seg = OrbitSegment(mesh, profile, one(T), p)
    sens = parameter_sensitivity((u, p) -> [p*u[1]], seg, (a, b, p) -> [a[1]-one(p)];
        jacobian = (u, p) -> reshape([p], 1, 1), param_jacobian = (u, p) -> [u[1]])
    abs(sens.values[1, end] - exp(p))
end
tm_sens = tm_sensitivity(Double64)
@assert tm_prc.err < 1e-7 && tm_sens < 1e-21
println("Hybrid half-periods in dimensionless time = ",
        round.([s.period for s in tm_hyb]; digits = 8))
println("Maximum PRC error = ", round(tm_prc.err; sigdigits = 4),
        ", Double64 sensitivity error = ", round(Float64(tm_sens); sigdigits = 3))
