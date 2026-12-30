# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module ReaderTests

using Aqua
using Documenter
using ExplicitImports
using LinearAlgebra: Diagonal
using Test
using WaterWaveTestSuite
using WaveOrbits

@testset "Aqua and ExplicitImports quality checks" begin
    Aqua.test_all(WaveOrbits; ambiguities = false)
    @test isempty(Test.detect_ambiguities(WaveOrbits))
    @test check_no_implicit_imports(WaveOrbits) === nothing
    @test check_no_stale_explicit_imports(WaveOrbits) === nothing
end

@testset "Every exported symbol has a docstring with an example" begin
    @test :CollocationMesh in names(WaveOrbits)
    @test :OrbitBVPProblem in names(WaveOrbits)
    @test :PeriodicOrbitProblem in names(WaveOrbits)
    @test :RationalChebyshevTB in names(WaveOrbits)
    @test :HarmonicBalanceProblem in names(WaveOrbits)
    @test :HomoclinicProblem in names(WaveOrbits)
    @test :MultiSegmentProblem in names(WaveOrbits)
    help = check_help(WaveOrbits)
    @test isempty(help.data.absent)
    @test passed(help)
end

@testset "Doctests across the entire module pass" begin
    @test mktempdir() do root
        mkdir(joinpath(root, "src"))
        format = Documenter.HTML(edit_link = nothing, disable_git = true)
        Documenter.makedocs(; root, format, sitename = "WaveOrbits",
                            remotes = nothing, doctest = :only,
                            modules = [WaveOrbits])
        true
    end
end

@testset "Compact one-line display of core types" begin
    mesh = CollocationMesh(6, 3)
    @test occursin("CollocationMesh", string(mesh))
    disc = CollocationDiscretization(mesh)
    @test occursin("CollocationDiscretization", string(disc))
    seg = OrbitSegment(mesh, zeros(2, n_base_nodes(mesh)), 2π, 1.0)
    @test occursin("OrbitSegment", string(seg))
    po = PeriodicOrbit(seg)
    @test occursin("PeriodicOrbit", string(po))
    tb = RationalChebyshevTB(16)
    @test occursin("RationalChebyshevTB", string(tb))
    hbm = HarmonicBalanceDiscretization(5)
    @test occursin("HarmonicBalanceDiscretization", string(hbm))
    rev = ReversibleSymmetry(Diagonal([1.0, -1.0]))
    @test occursin("ReversibleSymmetry", string(rev))
end

@testset "Runnable Julia blocks in repository guides" begin
    root = pkgdir(WaveOrbits)
    for page in ("README.md", "AGENTS.md")
        path = joinpath(root, page)
        isfile(path) || continue
        text = read(path, String)
        blocks = [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, text)
                  if !occursin("Pkg.", m[1])]
        isempty(blocks) && continue
        session = Module()
        for blk in blocks
            include_string(session, blk, page)
        end
        @test true
    end
end

end
