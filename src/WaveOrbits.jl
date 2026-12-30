# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

"""
    WaveOrbits

Boundary-value discretization, mesh adaptation, and numerical continuation of
continuous differential-equation orbits: periodic orbits, time-periodic PDE
breathers and standing waves, homoclinic solitary waves, heteroclinic fronts
and bores, reversible and Hamiltonian multi-pulse bound states, multi-segment
connecting orbits, and coupled variational or adjoint orbit problems.

`WaveOrbits` sits in Layer 0 directly above `WaterWaveBase` and
`WaveContinuation`, providing four complementary clean-room discretization
engines consumed seamlessly by `WaveContinuation.PALC` and
`WaveContinuation.ANM`:

- Adaptive piecewise-polynomial Gauss–Legendre orthogonal collocation with
  local stage condensation, mesh equidistribution, and periodic-QZ Floquet
  multipliers ([Ascher, Mattheij and Russell (1995)](@cite:Ascher1995b);
  [Doedel, Keller and Kernévez (1991)](@cite:Doedel1991a);
  [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapters 6–8;
  [Fairgrieve and Jepson (1991)](@cite:Fairgrieve1991)).
- Unbounded-domain rational Chebyshev (`TB_n` and `TL_n`) and finite-interval
  ultraspherical (`C^{(λ)}`) spectral boundary-value solvers
  ([Boyd (2001)](@cite:Boyd2001), Chapter 17;
  [Olver and Townsend (2013)](@cite:Olver2013)).
- Real Fourier Harmonic Balance (`HBM`) with Alternating Frequency–Time
  transforms supporting `FFTW`, extended precision, and native
  `ContinuationJet` Taylor arithmetic for ODEs and time-periodic PDE breathers
  ([Cochelin and Vergez (2009)](@cite:Cochelin2009);
  [Karkar (2012)](@cite:Karkar2012)).
- Asymptotic projection boundary conditions, smooth real Schur subspace
  continuation, `R₁`/`R₂` reversible reduction, Muñoz-Almaraz–Doedel
  Hamiltonian unfolding, codimension-two homoclinic degeneracy monitors,
  Lin's multi-pulse switching, and COCO-style multi-segment and variational
  collocation ([Beyn (1990)](@cite:BEYN1990);
  [Champneys, Kuznetsov and Sandstede (1996)](@cite:CHAMPNEYS1996);
  [Muñoz-Almaraz et al. (2003)](@cite:Munoz-Almaraz2003);
  [Oldeman, Champneys and Krauskopf (2003)](@cite:OLDEMAN2003);
  [Dankowicz and Schilder (2013)](@cite:Dankowicz2013), Chapters 9–10).

```jldoctest
julia> using WaveOrbits

julia> mesh = CollocationMesh(10, 4);

julia> (n_intervals(mesh), collocation_degree(mesh), n_base_nodes(mesh))
(10, 4, 41)
```
"""
module WaveOrbits

using AbstractFFTs: irfft, rfft
using FFTW: FFTW
using LinearAlgebra: Diagonal, I, Matrix, UpperTriangular, dot,
                     issuccess, lu, norm, ordschur, qr, schur, svd,
                     transpose
using SparseArrays: SparseMatrixCSC, spzeros, sparse
using WaterWaveBase: accumulator_precision
using WaveContinuation: ANM, ContinuationJet, EuclideanMetric,
                        HamiltonianUnfolding, MonitorFunction, PALC,
                        WaveBranch, WeightedMetric, ZeroProblem,
                        continue_branch, evaluate_jacobian, evaluate_residual,
                        jet_coeff, special_points

export AbstractOrbitProblem, AbstractOrbitDiscretization, AbstractOrbitSolution,
       AbstractSpectralBasis, AbstractPhaseCondition,
       AutoIntegralPhaseCondition, IntegralPhaseCondition,
       PoincarePhaseCondition, FixedComponentPhaseCondition,
       CollocationMesh, n_intervals, collocation_degree, n_base_nodes,
       interval_lengths, CollocationDiscretization,
       OrbitSegment, PeriodicOrbit, ConnectingOrbit, MultiSegmentOrbit,
       VariationalOrbit, SpectralOrbitSolution, HBMSolution, OrbitBranch,
       state_dimension, pack_segment, unpack_segment

include("types.jl")
include("quadrature.jl")
include("collocation.jl")
include("spectral_bvp.jl")
include("harmonic_balance.jl")
include("homoclinic.jl")
include("multisegment_variational.jl")

end
