# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Test
using LinearAlgebra
using WaveOrbits

const groups = [
    "collocation",
    "spectral_hbm",
    "homoclinic",
    "multisegment_variational",
    "precision",
    "audit_regressions",
    "readers",
]

const chosen = isempty(ARGS) ? groups : ARGS
issubset(chosen, groups) || error("Choose among " * join(groups, ", "))

@testset "WaveOrbits" begin
    for group in chosen
        @testset "$group" begin
            include(group * ".jl")
        end
    end
end
