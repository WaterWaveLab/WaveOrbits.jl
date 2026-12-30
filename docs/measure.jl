# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Run from the package root. A single Julia process shares the compiled solvers
# and the computed orbits between the manual and the animation frames.
# julia --startup-file=no -O0 --project=. -e 'include("docs/measure.jl"); include("docs/measure_tutorials.jl")'

using Printf: @sprintf
using LinearAlgebra: cond, Diagonal, I
using WaveOrbits
using WaveContinuation: folds

# Keep the worked examples as the source of the initial conditions, numerical
# parameters, error definitions and independent checks used by the figures.
include("examples/tut_periodic.jl")
include("examples/tut_spectral_hbm.jl")
include("examples/tut_homoclinic.jl")
include("examples/tut_multipulse.jl")

const MEASURE_CREDIT = "# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)"
const MEASURE_NUMBERS = Dict{String,NamedTuple}()
const MEASURE_TYPES = (("Float32", Float32), ("Float64", Float64),
                       ("Double64", Double64), ("BigFloat", BigFloat))

function measure_csv(key, header, rows)
    data = collect(rows)
    width = length(split(header, ','))
    @assert !isempty(data)
    @assert all(row -> length(row) == width &&
        all(v -> v isa AbstractString ? !isempty(v) : isfinite(v), row), data) key
    mkpath(joinpath(@__DIR__, "data"))
    open(joinpath(@__DIR__, "data", key * ".csv"), "w") do io
        println(io, MEASURE_CREDIT)
        println(io, header)
        for row in data
            println(io, join(measure_cell.(row), ','))
        end
    end
    println(key, "  ", length(data), " rows")
end
measure_cell(x::Integer) = string(x)
measure_cell(x::AbstractFloat) = string(Float64(x))
measure_cell(s::AbstractString) = occursin(r"[,\n\r\"]", s) ?
    "\"" * replace(s, "\""=>"\"\"") * "\"" : s

measure_sci(x) = @sprintf("%.3e", Float64(x))
measure_number(key, value, digits = 0) = MEASURE_NUMBERS[key] = (; value, digits)
function measure_table(key, header, digits, rows)
    @assert length(header) == length(digits) && all(r -> length(r) == length(header), rows)
    MEASURE_NUMBERS[key] = (; header, digits, rows)
end

# WaterWaveDocs consumes finite JSON scalars and rectangular arrays.
function measure_json(s::AbstractString)
    @assert !any(iscntrl, s)
    "\"" * replace(s, "\\"=>"\\\\", "\""=>"\\\"") * "\""
end
function measure_json(x::Real)
    @assert isfinite(x)
    string(x)
end
measure_json(xs::Union{Tuple,AbstractVector}) = "[" * join(measure_json.(xs), ", ") * "]"
function measure_json(item::NamedTuple)
    props = (measure_json(string(k)) * ": " * measure_json(v) for (k, v) in pairs(item))
    "{" * join(props, ", ") * "}"
end
function measure_write_numbers()
    @assert length(MEASURE_NUMBERS) == 30
    open(joinpath(@__DIR__, "numbers.json"), "w") do io
        println(io, "{")
        names = sort!(collect(keys(MEASURE_NUMBERS)))
        for (j, name) in enumerate(names)
            item = MEASURE_NUMBERS[name]
            print(io, "  ", measure_json(name), ": ")
            if hasproperty(item, :rows)
                println(io, "{\n    \"header\": ", measure_json(item.header), ",")
                println(io, "    \"digits\": ", measure_json(item.digits), ",")
                println(io, "    \"rows\": [\n      ", join(measure_json.(item.rows), ",\n      "))
                print(io, "    ]\n  }")
            else
                print(io, measure_json(item))
            end
            println(io, j == length(names) ? "" : ",")
        end
        println(io, "}")
    end
end

# A single set of frames supplies the fine-grid period and Floquet check at μ = 3.
function measure_cycles()
    s = tp_start(CollocationMesh(80, 6), 0.2)
    map(0.2:0.2:5.0) do p
        s = tp_move(solve_orbit(tp_vdp, s, p).segment, 2)
        mul = sort(abs.(floquet_multipliers(tp_vdp, s)))
        # A visually resolved waveform can still lose relative accuracy in
        # the contracting direction. Refine that calculation independently.
        if abs(prod(mul)/tp_area(s) - 1) > 1e-7
            fine = solve_orbit(tp_vdp, s, p; disc = CollocationDiscretization(200, 8))
            resolved = tp_move(fine.segment, 3)
            mul = sort(abs.(floquet_multipliers(tp_vdp, resolved)))
        end
        @assert abs(prod(mul)/tp_area(s) - 1) < 1e-7
        @assert s.converged && 0 < mul[1] < 1 && abs(mul[2] - 1) < 1e-6
        (; s, mul)
    end
end

function measure_mesh_rows(s)
    base = mesh_base_grid(s.mesh)
    m = collocation_degree(s.mesh)
    [(τ, s.values[1, j], s.values[2, j], Int(iszero((j-1) % m))) for (j, τ) in enumerate(base)]
end

# Hold the mode count and mesh fixed to reveal the truncation floor.
function measure_precision(T)
    c, w = gauss_legendre(T, 6)
    quad = abs(sum(w .* c.^11) - one(T)/12)
    A = T[0 1 0 0; 0 0 1 0; 0 0 0 1; -1 0 -1 0]
    Q = asymptotic_eigenspace(A).stable_basis
    orth = maximum(abs, Q' * Q - I)
    @assert max(quad, orth) < 500eps(T)
    pulse = tsh_kdv(T(5), T(8)/5)
    (quad, orth, tsh_crest_err(pulse), tm_sensitivity(T))
end

# The first gap in the open Lin system is signed. Refine the sweep where
# the first gap changes rapidly and include both sign changes in the frames.
function measure_open_gaps()
    loads = [collect(4.95:0.025:5.2); collect(5.3:0.1:9.0)]
    rows = tm_open.(loads)
    @assert count(a.gap*b.gap < 0 for (a, b) in zip(rows, rows[2:end])) == 2
    rows
end

# A periodic lattice has no extra site at its repeated endpoint. Locate the
# pinned site at x = 0 and return the eight sites in increasing x order.
function measure_sites(fraction)
    t = fraction * tsh_kg.period
    u = hbm_evaluate(tsh_kg, t)
    [(3j, t, u[mod1(j+1, 8)]) for j in -4:3]
end

const MEASURE_CYCLES = measure_cycles()
const MEASURE_REV = th_branch(false, -3.0:0.1:1.2)
const MEASURE_GAPS = measure_open_gaps()
const MEASURE_ERRORS = [measure_precision(T) for (name, T) in MEASURE_TYPES]

function measure_collocation()
    hero = tp_move(solve_orbit(tp_vdp, tp_moved, 6.0;
        disc = CollocationDiscretization(120, 6)).segment, 3)
    measure_csv("hero_vdp_mesh", "tau,u1,u2,is_breakpoint", measure_mesh_rows(hero))
    cycle = only(filter(q -> q.s.parameter == 3, MEASURE_CYCLES))
    measure_number("vdpPeriodMu3", cycle.s.period, 6)
    measure_number("vdpTrivialFloquetErr", measure_sci(abs(last(cycle.mul) - 1)))
    measure_number("pendulumUnfoldAbs", measure_sci(tp_unfold))

    # Estimate the order from M = 8 and 16, before the degree-four errors
    # on the finest grid are affected by rounding.
    counts = (4, 8, 16, 32)
    errors = [tp_bratu(M, m) for m in 2:4, M in counts]
    measure_csv("collocation_conv", "m,M,h,err",
        ((m, M, 1/M, errors[m-1, j]) for m in 2:4 for (j, M) in enumerate(counts)))
    for m in 2:4
        measure_number("bratuOrderM$m", tp_orders[m-1], 2)
    end
    measure_table("collocation_convergence_table",
        ["Degree m", "M = 8", "M = 16", "M = 32", "Measured order"], [0, 0, 0, 0, 2],
        [(m, measure_sci.(errors[m-1, 2:end])..., tp_orders[m-1]) for m in 2:4])

    # Use v = δu′ to keep both variables of order one inside the layers.
    δ = 0.01
    layer = OrbitBVPProblem((u, p) -> [u[2]/p, (u[1]-1)/p]; state_dim = 2,
        bc = (a, b, p) -> [a[1], b[1]], jacobian = (u, p) -> [0 1/p; 1/p 0])
    mesh = CollocationMesh(32, 4)
    seed = OrbitSegment(mesh, zeros(2, n_base_nodes(mesh)), 1.0, δ)
    uniform = solve_orbit(layer, seed, δ)
    moved = uniform
    for pass in 1:3
        moved = solve_orbit(layer, adapt_mesh(moved).segment, δ)
        @assert moved.converged && n_intervals(moved.mesh) == 32
    end
    function samples(kind, s)
        map(0.0:0.0002:1.0) do x
            u = evaluate_orbit(s, x)[1]
            exact = 1 - cosh((x - 0.5)/δ) / cosh(0.5/δ)
            (kind, x, u, abs(u - exact))
        end
    end
    before, after = samples("uniform", uniform), samples("adapted", moved)
    gain = maximum(last, before) / maximum(last, after)
    @assert uniform.converged && gain > 1000
    measure_csv("bl_adaptation", "kind,x,u,err", [before; after])
    measure_number("blErrorReduction", gain)

    measure_table("precision_table",
        ["Precision", "Gauss quad", "Schur orth", "TB_n KdV", "Sensitivity"], zeros(Int, 5),
        [(name, measure_sci.(MEASURE_ERRORS[j])...) for (j, (name, T)) in enumerate(MEASURE_TYPES)])
end

# Compare the 2-norm condition numbers for u″ = f with homogeneous Dirichlet
# data. Eliminate both known endpoint samples in the Lobatto system. In the
# coefficient system keep the two boundary rows and right-scale mode k by
# 1/k for k ⩾ 2, as in the ultraspherical solver of Olver and Townsend (2013).
function measure_condition(N)
    D = ultraspherical_diff(Float64, N, 2)
    B = [((-1.0).^(0:N-1))'; ones(N)']
    scaled = [B; Matrix(D[1:N-2, :])] * Diagonal([1.0; 1.0; 1 ./ (2:N-1)])
    dense = spectral_diff_matrix(UltrasphericalBVP(N), 2)
    (N, cond(scaled), cond(dense[2:end-1, 2:end-1]))
end

function measure_spectral()
    measure_number("kdvSpecCrestErr", measure_sci(tsh_crest_err(tsh_wave)))
    measure_number("kdvSpecBadScaleErr", measure_sci(tsh_crest_err(tsh_bad)))
    coll = th_pulse(12.0, 1.6; M = 48, m = 6).sol
    crest_diff = abs(only(spectral_evaluate(tsh_wave, 0.0)) - coll.values[1, 1])
    @assert crest_diff < 1e-10
    measure_number("kdvSpecVsCollDiff", measure_sci(crest_diff))
    series = (("kdv_L5", tsh_wave, 0), ("kdv_L25", tsh_bad, 0), ("kink_odd", tsh_kink, 1))
    measure_csv("spectral_decay", "series,k,coeff_abs",
        ((name, 2(j-1)+parity, abs(c)) for (name, sol, parity) in series
            for (j, c) in enumerate(vec(sol.coefficients))))
    measure_csv("ultraspherical_cond", "N,cond_ultraspherical,cond_cheb_dense",
                measure_condition.((16, 32, 64, 128, 256)))
end

function measure_duffing_point(pt)
    q = unpack_hbm(pt.state, 2, 5; free_omega = false, fixed_omega = pt.parameter)
    (pt.parameter, hypot(q.acos[1, 1], q.asin[1, 1]))
end
function measure_hbm()
    low, high = tsh_turns(tsh_palc)
    measure_number("duffingFoldLow", low, 6)
    measure_number("duffingFoldHigh", high, 6)
    measure_number("duffingFoldDiff", measure_sci(tsh_diff))
    measure_number("duffingPalcFactors", tsh_palc.factorizations)
    measure_number("duffingAnmFactors", tsh_anm.factorizations)
    measure_number("duffingFactorRatio", tsh_ratio, 1)
    measure_number("vdpHillVsQrDiff", measure_sci(tsh_gap))
    measure_table("hbm_duffing_table",
        ["Method", "Steps or arcs", "Factorizations", "Lower fold ω", "Upper fold ω"], [0, 0, 0, 6, 6],
        [("PALC", length(tsh_palc)-1, tsh_palc.factorizations, low, high),
         ("ANM", length(tsh_anm.arcs), tsh_anm.factorizations, tsh_turns(tsh_anm)...)])
    measure_csv("duffing_palc", "omega,amp", measure_duffing_point.(tsh_palc.points))
    path = [(measure_duffing_point(pt)..., 0) for pt in tsh_anm.points]
    turns = [(measure_duffing_point(f.point)..., 1) for f in folds(tsh_anm)]
    measure_csv("duffing_anm", "omega,amp,is_fold", [path; turns])
    measure_csv("kg_breather", "x,t,u", (row for j in 0:96 for row in measure_sites(j/96)))
end

function measure_connections()
    critical = MEASURE_REV[argmin([abs(q.belyakov) for q in MEASURE_REV])]
    @assert abs(critical.belyakov) < 1e-11 && abs(critical.p+2) < 1e-11
    measure_number("revBelyakovP", critical.p, 4)
    measure_number("kdvOrbitFlipUnfold", measure_sci(th_lambda))
    measure_number("kdvOrbitFlipErr", measure_sci(th_err))
    # The odd crest drifts along the interval. Resolve its height between nodes.
    crest(q) = maximum(abs(evaluate_orbit(q.sol, t)[1]) for t in 0:0.0005:1)
    measure_csv("rev_branches", "branch,P,crest,belyakov",
        ((name, q.p, crest(q), q.belyakov) for (name, branch) in
            (("R1", MEASURE_REV), ("R2", reverse(th_odd))) for q in branch))
    s = th_flip.segment
    grid = mesh_base_grid(s.mesh)
    measure_csv("kdv_orbit_flip", "x,r_num,r_exact,adjoint_norm",
        ((s.period*(τ-0.5), s.values[1, j], th_guess.values[1, j],
          norm(th_adj.variation.values[:, j])) for (j, τ) in enumerate(grid)))
end

function measure_pulses()
    measure_number("linTwoPulseSep1", only(tm_times[1]), 6)
    measure_number("linTwoPulseSep2", only(tm_times[2]), 6)
    measure_number("linThreePulseSep", first(tm_times[3]), 6)
    measure_number("linGapResidual", measure_sci(tm_gap))
    names = ("2(1)", "2(2)", "3(1,1)")
    rows = map(names, tm_states) do name, s
        info = s.metadata
        times = join([@sprintf("%.6f", t) for t in info.separations], ", ")
        (name, length(info.separations)+1, times, measure_sci(maximum(abs, info.open_gaps)),
         measure_sci(s.residual_norm))
    end
    measure_table("multipulse_table",
        ["Bound state", "Pulses N", "Separations", "Open gap |ξ|", "Closed residual"],
        zeros(Int, 5), rows)
    measure_csv("lin_gap_sweep", "T1,xi1", ((q.T, q.gap) for q in MEASURE_GAPS))
    # The reversible primary contains a single half. Both bound states have
    # already been assembled from their full sets of collocation segments.
    profiles = (("1-pulse", tm_one.segment), ("2(1)", tm_states[1]), ("3(1,1)", tm_states[3]))
    measure_csv("hero_multipulse", "state,x,u",
        ((name, x, evaluate_orbit(s, name == "1-pulse" ? abs(x)/s.period : 0.5+x/s.period)[1])
            for (name, s) in profiles for x in -18.0:0.05:18.0))
    measure_csv("hybrid_cycle", "seg,tau,u1,u2",
        ((j, τ, evaluate_orbit(s, τ)...) for (j, s) in enumerate(tm_hyb) for τ in 0:0.005:1))
    measure_csv("stuart_landau_prc", "t,psi1_num,psi2_num,psi1_exact,psi2_exact",
        ((t, tm_prc.values[:, j]..., tm_prc.exact[:, j]...) for (j, t) in enumerate(tm_prc.t)))
    measure_number("prcMaxErr", measure_sci(tm_prc.err))
    measure_number("sensDouble64Err", measure_sci(tm_sens))
end

# The standalone animation driver uses the same checked solves but does
# not need to rewrite the manual tables or the fourteen figure datasets.
if abspath(PROGRAM_FILE) != joinpath(@__DIR__, "measure_tutorials.jl")
    measure_collocation()
    measure_spectral()
    measure_hbm()
    measure_connections()
    measure_pulses()
    measure_write_numbers()
end
