# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using WaveOrbits

# The rescaled pulse of Korteweg and de Vries (1895) has height c.
# Boyd's even rational basis (1987) fixes its centre on the whole line.
first_c = 1.6
first_basis = RationalChebyshevTB(32; L = 5.0, parity = :even)
first_problem = SpectralBVPProblem((U, op, c) ->
    op.D2 * vec(U) - c * vec(U) + 1.5 * vec(U).^2)
first_guess = (1.01 * first_c) .* sech.(sqrt(first_c) .* spectral_nodes(first_basis) ./ 2).^2
first_wave = solve_spectral_bvp(first_problem, first_basis, first_guess, first_c; tol = 1e-13)
first_crest = only(spectral_evaluate(first_wave, 0.0))
first_err = abs(first_crest - first_c)
@assert first_wave.converged && first_err < 1e-12
println("KdV crest = ", first_crest, ", absolute error = ", first_err,
        ", tail_ratio = ", first_wave.tail_ratio)
