# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Run alone with julia --startup-file=no -O0 --project=. docs/measure_tutorials.jl
# or include immediately after measure.jl to reuse all the computed trajectories.
if !isdefined(@__MODULE__, :MEASURE_CYCLES)
    include("measure.jl")
end

function measure_periodic_frames()
    measure_csv("tut_periodic_branch", "frame,mu,period,floquet_nt,tau,u1,u2,is_bp",
        ((j, q.s.parameter, q.s.period, first(q.mul), row...)
         for (j, q) in enumerate(MEASURE_CYCLES) for row in measure_mesh_rows(q.s)))
    periods = tp_pendulum.(0.1:0.1:2.5)
    @assert all(row -> abs(row[2]-row[3]) < 1e-10 && row[4] < 1e-14, periods)
    measure_csv("tut_periodic_pendulum", "theta0,T_num,T_exact,unfolding_abs", periods)
end

function measure_spectral_frames()
    sweep = map(1.0:0.25:12.0) do L
        sol = tsh_kdv(L)
        (L, tsh_crest_err(sol), sol.tail_ratio)
    end
    measure_csv("tut_spectral_scale", "L,crest_err,tail_ratio", sweep)
    measure_csv("tut_hbm_breather_frames", "frame,t_frac,x,u",
        ((j+1, j/32, x, u) for j in 0:31 for (x, t, u) in measure_sites(j/32)))
end

function measure_connection_frames()
    measure_csv("tut_homoclinic_truncation", "T,err_proj,err_clamp", th_truncation.(4.0:0.5:11.0))
    # Both stable spatial roots of ν⁴ + Pν² + 1 = 0 remain negative in
    # real part across the Belyakov transition. They coincide at P = −2.
    function roots(p)
        δ = sqrt(complex(p^2-4))
        a, b = -sqrt((-p+δ)/2), -sqrt((-p-δ)/2)
        (real(a), imag(a), real(b), imag(b))
    end
    measure_csv("tut_homoclinic_rev_frames", "frame,P,re1,im1,re2,im2,x,u",
        ((j, q.p, roots(q.p)..., x, evaluate_orbit(q.sol, abs(x)/q.sol.period)[1])
            for (j, q) in enumerate(MEASURE_REV) for x in -12.0:0.05:12.0))
end

function measure_pulse_frames()
    # Show the two components of the superposition used to initialize Lin's
    # equations. Each gap is read from the corrected, open three-segment orbit.
    primary(x) = evaluate_orbit(tm_one.segment, abs(x)/tm_one.segment.period)[1]
    measure_csv("tut_multipulse_frames", "frame,T1,xi1,x,u_left,u_right",
        ((j, q.T, q.gap, x, primary(x+q.T/2), primary(x-q.T/2))
            for (j, q) in enumerate(MEASURE_GAPS) for x in -15.0:0.05:15.0))
    measure_csv("tut_multipulse_sens", "precision,err",
        ((name, last(MEASURE_ERRORS[j])) for (j, (name, T)) in enumerate(MEASURE_TYPES)))
end

measure_periodic_frames()
measure_spectral_frames()
measure_connection_frames()
measure_pulse_frames()
