# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module CollocationTests

using Test: @test, @test_throws, @testset
using DoubleFloats: Double64
using LinearAlgebra: I, eigvals, norm
using SparseArrays: SparseMatrixCSC
using WaveContinuation: ANM, ContinuationJet, DirectBordered, HamiltonianUnfolding,
                        MonitorFunction, PALC, WeightedMetric, continue_branch,
                        evaluate_jacobian, evaluate_residual, jet_coeff,
                        monitor_values, parameters
using WaveOrbits

# The boundary values are those of Dankowicz and Schilder (2013),
# Chapter 8, Example 8.2. Direct substitution of the log-cosh profile
# fixes the parameter independently of either numerical solution.
function endpoint_orders()
    k = 1.8
    λ = 2k^2/cosh(k/2)^2
    bratu = OrbitBVPProblem((u,p) -> [u[2],-p*exp(u[1])];state_dim=2,
                            bc=(a,b,p) -> [a[1],b[1]])
    oscillator = OrbitBVPProblem((u,p) -> [p*u[2],-p*u[1]];state_dim=2,
                                 jacobian=(u,p) -> [0.0 p; -p 0.0],
                                 bc=(a,b,p) -> [a[1],b[1]-sin(p)])
    for m in 2:4
        errors = zeros(2,3)
        for (i,M) in enumerate((4,8,16))
            mesh = CollocationMesh(M,m)
            g = OrbitSegment(mesh,zeros(2,n_base_nodes(mesh)),1.0,λ)
            s = solve_orbit(bratu,g,λ)
            @test s.converged && s.residual_norm < 5e-13
            exact = -2k .* tanh.(k .* (mesh.nodes .- 0.5))
            errors[1,i] = maximum(abs,s.values[2,1:m:end] .- exact)
            o = solve_orbit(oscillator,g,5.0)
            @test o.converged && o.residual_norm < 5e-13
            errors[2,i] = maximum(abs,o.values[2,1:m:end] .- cos.(5 .* mesh.nodes))
        end
        for e in eachrow(errors)
            @test all(e .> 0)
            @test abs(log2(e[1]/e[2])-2m) < 0.2
            @test abs(log2(e[2]/e[3])-2m) < 0.08
        end
    end
end

function check_linearizations()
    mesh = CollocationMesh([0.,0.06,0.3,0.7,1.],3)
    d = CollocationDiscretization(mesh;base_nodes=:equidistant)
    x = sin.(1:28)
    x[end-1] = 1.25
    r = cos.(1:28)
    p = 0.5
    f(u,p,a,t) = [u[2], p*u[1]+a[1]+t]
    bc(a,b,T,p,c) = [a[1]-p,b[1]-1,c[1]-T]
    jb(a,b,T,p,c) = ([1. 0.;0. 0.;0. 0.],[0. 0.;1. 0.;0. 0.],
                      [0.,0.,-1.],[-1.,0.,0.],reshape([0.,0.,1.],3,1))
    int(u,t,p,a) = [u[1]+a[1]+p*t]
    kwargs = (;state_dim=2,free_period=true,n_aux=1,nonautonomous=true,bc,
               integral_constraints=int)
    b = OrbitBVPProblem(f;kwargs...,bc_jacobian=jb,
                        jacobian=(u,p,a,t) -> [0. 1.;p 0.],
                        param_jacobian=(u,p,a,t) -> [0.,u[1]])
    A,c = collocation_jacobian(b,d,x,p)
    Afd,cfd = collocation_jacobian(OrbitBVPProblem(f;kwargs...),d,x,p)
    @test A ≈ Afd atol=1e-10
    @test c ≈ cfd atol=1e-10
    @test A[end,end] ≈ 1 atol=1e-10
    @test c[end] ≈ 0.5 atol=1e-10
    ray = collocation_residual(b,d,ContinuationJet.(x,r,2),ContinuationJet(p,1.,2))
    @test jet_coeff.(ray,0) ≈ collocation_residual(b,d,x,p)
    @test jet_coeff.(ray,1) ≈ A*r+c atol=1e-9
    @test norm(jet_coeff.(ray,2)) > 0.01
    ref = A \ r
    for mode in (:condensed,:dense,:sparse)
        disc = CollocationDiscretization(mesh;linear_solver=mode,base_nodes=:equidistant)
        K, q = collocation_jacobian(b,disc,x,p)
        @test (K isa SparseMatrixCSC) == (mode === :sparse)
        @test K == A && q == c
        y = solve_collocation_linear(b,disc,x,p,r)
        @test norm(y-ref,Inf) <= 100eps()*max(1,norm(ref,Inf))
        @test norm(A*y-r,Inf) <= 100eps()*max(1,norm(r,Inf))
    end
    vals,period,aux = unpack_segment(x,2,13;n_aux=1)
    stages = condense_collocation_blocks(b,d,vals,period,p;aux)
    @test length(stages) == 4
    F = collocation_residual(b,d,x,p)
    for (j,block) in enumerate(stages)
        k = (j-1)*6
        v = block.stages*vcat(r[k+1:k+2],r[end-1:end],1.,1.)
        @test v[end-1:end] ≈ block.Φ*r[k+1:k+2]+block.Ψ*vcat(r[end-1:end],1.)+block.g
        cols = vcat(k+1:k+8,27:28)
        step = vcat(r[k+1:k+2],v,r[end-1:end])
        @test norm(A[k+1:k+6,cols]*step+c[k+1:k+6]+F[k+1:k+6],Inf) < 1e-13
    end
    @test_throws DimensionMismatch collocation_residual(b,d,x[1:end-1],p)
    @test_throws DimensionMismatch solve_collocation_linear(b,d,x,p,r[2:end])
    @test_throws ArgumentError OrbitBVPProblem(f;state_dim=0)
    @test_throws ArgumentError PeriodicOrbitProblem(f;state_dim=1,fixed_period=-1.)
end

function boundary_layer()
    # Use the scaled slope as the second component for equal physical scales.
    δ = 0.01
    b = OrbitBVPProblem((u,p) -> [u[2]/p,(u[1]-1)/p];state_dim=2,
                        jacobian=(u,p) -> [0. 1/p;1/p 0.],bc=(a,b,p) -> [a[1],b[1]])
    mesh = CollocationMesh(32,4)
    g = OrbitSegment(mesh,zeros(2,129),1.,δ)
    uniform = solve_orbit(b,g,δ)
    err(s) = maximum(abs(evaluate_orbit(s,t)[1] - (1-cosh((t-0.5)/δ)/cosh(0.5/δ)))
                     for t in range(0.,1.;length=5001))
    @test uniform.converged
    s = uniform
    for _ in 1:3
        moved = adapt_mesh(s)
        @test moved.error_estimate == maximum(moved.interval_errors)
        @test n_intervals(moved.mesh) == 32
        @test moved.segment.values[:,[1,end]] ≈ s.values[:,[1,end]] atol=1e-13
        s = solve_orbit(b,moved.segment,δ)
        @test s.converged
    end
    h = interval_lengths(s.mesh)
    @test maximum(h)/minimum(h) < 256.001
    @test maximum(abs,diff(log.(h))) <= log(3)+1e-10
    @test count(t -> min(t,1-t) <= 0.05,s.mesh.nodes) >= 14
    @test err(s) < err(uniform)/1000
    @test s.mesh_error < uniform.mesh_error/500
    @test n_intervals(adapt_mesh(s;tol=1e-18,max_intervals=40).mesh) == 40
    @test iszero(estimate_mesh_error(g).max_error)
    @test adapt_mesh(g).mesh.nodes ≈ mesh.nodes
    @test_throws ArgumentError adapt_mesh(g;smoothing=1.1)
    @test_throws ArgumentError adapt_mesh(g;tol=-1.)
    @test_throws ArgumentError adapt_mesh(g;min_intervals=5,max_intervals=3)
end

function bvp_continuation()
    # The integral of u' = p*t fixes the right endpoint to p/2.
    b = OrbitBVPProblem((u,p,t) -> [p*t];state_dim=1,nonautonomous=true,
                        bc=(a,b,p) -> [a[1]],monitors=[MonitorFunction(:endpoint,(x,p) -> x[end])])
    d = CollocationDiscretization(4,3)
    g = OrbitSegment(d.mesh,zeros(1,13),1.,0.)
    z = build_zero_problem(b,d)
    @test z.metric isa WeightedMetric
    @test z.metric.state_weights == segment_l2_weights(d.mesh)
    for m in (PALC(;step=0.1,max_steps=2),ANM(;order=5,pade=false,max_arcs=1,max_arc_step=0.1))
        br = continue_branch(z,zeros(13),0.,m)
        @test length(br) >= 2
        @test parameters(br)[end] > 0
        @test monitor_values(br,:endpoint) ≈ parameters(br)./2
        @test all(pt -> norm(evaluate_residual(z,pt.state,pt.parameter),Inf)<1e-12,br.points)
    end
    @test !solve_orbit(b,g,1.;maxiter=0).converged
    @test_throws DimensionMismatch solve_orbit(OrbitBVPProblem((u,p) -> u;state_dim=1),g,0.)
end


# In the Stuart–Landau normal form, the radial equation linearized at
# √μ has rate −2μ and the angle has unit speed.
function hopf_problem(;phase=AutoIntegralPhaseCondition())
    f(u,p) = [(p-u[1]^2-u[2]^2)*u[1]-u[2],(p-u[1]^2-u[2]^2)*u[2]+u[1]]
    J(u,p) = [p-3u[1]^2-u[2]^2 -1-2u[1]*u[2]; 1-2u[1]*u[2] p-u[1]^2-3u[2]^2]
    return PeriodicOrbitProblem(f;state_dim=2,phase_condition=phase,jacobian=J,
                                 param_jacobian=(u,p) -> u)
end

function circle(mesh::CollocationMesh{T},r,period,p;direction=1) where {T}
    θ = mesh_base_grid(mesh) .* (2*T(π))
    v = permutedims(hcat(r .* cos.(θ),direction*r .* sin.(θ)))
    return OrbitSegment(mesh,v,T(period),T(p))
end

function periodic_checks()
    b = hopf_problem()
    p = 0.25
    mesh = CollocationMesh(24,4)
    guess = circle(mesh,0.51,6.25,p)
    g = solve_orbit(b,guess,p)
    s = g.segment
    @test g isa PeriodicOrbit && s.converged
    @test s.values[:,1] ≈ s.values[:,end] atol=1e-14
    @test maximum(abs,sqrt.(sum(abs2,s.values;dims=1)) .- sqrt(p)) < 1e-9
    @test abs(s.period-2π) < 1e-10
    target = [exp(-4π*p),1.]
    for method in (:periodic_qr,:monodromy)
        μ = floquet_multipliers(b,s;method)
        @test sort(real.(μ)) ≈ target atol=2e-11
        @test maximum(abs,imag.(μ)) < 1e-13
    end
    d = CollocationDiscretization(mesh)
    links = condense_collocation_blocks(b,d,s.values,s.period,p)
    @test monodromy_matrix(b,s) ≈ foldl((P,a) -> a.Φ*P,links;init=Matrix{Float64}(I,2,2))
    @test_throws ArgumentError floquet_multipliers(b,s;method=:unknown)
    x = pack_segment(s.values,s.period)
    ref = build_integral_phase_condition(s)
    weights = segment_l2_weights(mesh)
    z = build_zero_problem(b,d;guess=s)
    @test z.metric.state_weights == vcat(repeat(weights;inner=2),1.)
    @test norm(evaluate_residual(z,x,p),Inf) < 1e-12
    @test evaluate_jacobian(z,x,p) == collocation_jacobian(b,d,x,p;phase_condition=ref)
    @test b.fixed_period == 2π
    # A lazy reference must remain fixed when the next evaluation moves phase.
    lazy_phase = build_zero_problem(b,d)
    evaluate_residual(lazy_phase,x,p)
    offset = pack_segment(circshift(s.values,(0,2)),s.period)
    @test abs(last(evaluate_residual(lazy_phase,offset,p))) > 0.05
    v = cos.(eachindex(x))
    for pc in (ref,PoincarePhaseCondition([0.5,0.],[0.,1.]),FixedComponentPhaseCondition(2,0.))
        A,c = collocation_jacobian(b,d,x,p;phase_condition=pc)
        jet = collocation_residual(b,d,ContinuationJet.(x,v,2),ContinuationJet(p,1.,2);
                                   phase_condition=pc)
        @test jet_coeff.(jet,1) ≈ A*v+c atol=5e-14
        @test solve_orbit(b,guess,p;phase_condition=pc).segment.converged
    end
    @test_throws DimensionMismatch collocation_residual(b,d,x,p;
                                                        phase_condition=FixedComponentPhaseCondition(3,0.))
    # The small multiplier is far below the roundoff of the large one.
    strong = solve_orbit(b,circle(CollocationMesh(80,4),sqrt(5.)*1.01,6.25,5.),5.).segment
    small = minimum(abs,floquet_multipliers(b,strong))
    @test strong.converged
    @test small ≈ exp(-20π) rtol=1e-6
end

function periodic_qr_checks()
    # Scaled scalar products stay finite despite a nonrepresentable prefix.
    factors = [i <= 400 ? [8. 0.;0. 0.125] : [0.125 0.;0. 8.] for i in 1:800]
    @test WaveOrbits._col_periodic_qr(factors) ≈ [1.,1.] atol=1e-14
    # A time-dependent field forces basis changes around the full cycle.
    function A(t)
        return [0.1 -2.0 t 0.3; 2.0 -0.3 1-t 0.1; -0.5 t -1.0 -0.2;
                0.1 0.2 1.5*t 0.7]
    end
    b = PeriodicOrbitProblem((u,p,t) -> A(t)*u;state_dim=4,free_period=false,
                             nonautonomous=true,jacobian=(u,p,t) -> A(t))
    s = OrbitSegment(CollocationMesh(12,3),zeros(4,37),1.,1.)
    ref = eigvals(monodromy_matrix(b,s))
    μ = floquet_multipliers(b,s)
    @test length(μ) == 4
    @test any(λ -> abs(imag(λ)) > 0.1,μ)
    @test all(λ -> minimum(abs,μ .- λ) < 2e-13,ref)
end

function generic_checks(::Type{T}) where {T}
    b = hopf_problem()
    mesh = CollocationMesh(12,4;T)
    p = T(1)/4
    g = circle(mesh,T(0.505),T(6.25),p)
    s = solve_orbit(b,g,p).segment
    x = pack_segment(s.values,s.period)
    d = CollocationDiscretization(mesh)
    ref = build_integral_phase_condition(s)
    @test s isa OrbitSegment{T} && s.converged
    @test s.residual_norm < 128eps(T)
    @test abs(s.period-2T(π)) < max(T(3e-9),T(80)*eps(T))
    @test eltype(estimate_mesh_error(s).interval_errors) === T
    @test adapt_mesh(s).segment isa OrbitSegment{T}
    A,c = collocation_jacobian(b,d,x,p;phase_condition=ref)
    @test eltype(A) === eltype(c) === T
    sparse_disc = CollocationDiscretization(mesh;linear_solver=:sparse)
    sparse_step = solve_collocation_linear(b,sparse_disc,x,p,c;phase_condition=ref)
    condensed = solve_collocation_linear(b,d,x,p,c;phase_condition=ref)
    @test eltype(sparse_step) === T
    @test norm(A*sparse_step-c,Inf) < 256eps(T)
    @test norm(sparse_step-condensed,Inf) < 2048eps(T)
    ray = collocation_residual(b,d,ContinuationJet.(x,1),ContinuationJet(p,one(T),1);
                               phase_condition=ref)
    @test eltype(ray) === ContinuationJet{T}
    @test jet_coeff.(ray,1) ≈ c atol=128eps(T)
    μ = floquet_multipliers(b,s)
    @test eltype(μ) === Complex{T}
    @test sort(real.(μ)) ≈ T[exp(-T(π)),1] atol=max(T(1e-9),T(160)*eps(T))
    @test eltype(monodromy_matrix(b,s)) === T
    # This rotating block also exercises the real Schur pair at extended precision.
    rotation = T[0 -1 0;1 0 0;0 0 -0.5]
    λ = WaveOrbits._col_periodic_qr(fill(rotation,3))
    @test sort(imag.(λ)) ≈ T[-1,0,1] atol=100eps(T)
    @test minimum(real,λ) ≈ -T(1)/8 atol=100eps(T)
end

function van_der_pol()
    # The oscillator follows Hairer, Nørsett and Wanner (1993), Section I.16.
    f(u,p) = [u[2],p*(1-u[1]^2)*u[2]-u[1]]
    jac(u,p) = [0. 1.; -1-2p*u[1]*u[2] p*(1-u[1]^2)]
    b = PeriodicOrbitProblem(f;state_dim=2,jacobian=jac,
                             param_jacobian=(u,p) -> [0.,(1-u[1]^2)*u[2]])
    g = circle(CollocationMesh(22,4),2.,2π,0.;direction=-1)
    for p in (1.,2.,3.)
        g = solve_orbit(b,g,p;adapt=p==3.,adapt_tol=0.001,max_adapt=2).segment
        @test g.converged
        @test maximum(abs,g.values[1,:]) > 1.9
    end
    @test g.metadata.mesh_adaptations > 0
    @test g.mesh_error < 0.001
    fine = solve_orbit(b,g,3.;disc=CollocationDiscretization(90,5)).segment
    @test fine.converged
    @test abs(g.period-fine.period) < 5e-5
    @test 8.85 < g.period < 8.87
    for m in (PALC(;step=0.04,max_steps=2,detect_folds=false,linear_solver=DirectBordered()),
              ANM(;order=5,pade=false,tol=1e-6,max_arcs=2,samples_per_arc=1,
                   max_arc_step=0.05,detect_folds=false,linear_solver=DirectBordered()))
        br = continue_orbit(b,g,3.,m;adapt_every=1,adapt_tol=1e-5,compute_floquet=true)
        @test br isa OrbitBranch
        @test br.branch.status === (m isa PALC ? :max_steps : :max_arcs)
        @test length(br) == length(br.branch) >= 3
        @test br.mesh_adaptations == 1
        @test first(br).segment.mesh.nodes != last(br).segment.mesh.nodes
        @test all(diff(parameters(br.branch)) .> 0)
        @test all(diff([pt.arclength for pt in br.branch.points]) .> 0)
        @test [pt.index for pt in br.branch.points] == collect(1:length(br))
        @test last(br).segment.period > g.period
        @test all(o -> o.segment.converged && o.segment.residual_norm < 1e-8,br)
        @test all(o -> minimum(abs,o.floquet_multipliers .- 1) < 0.001,br)
        if m isa ANM
            @test length(br.branch.arcs) == 2
            @test all(a -> a.order == 5 && a.representation === :taylor,br.branch.arcs)
        end
    end
end

function pendulum()
    # The energy integral gives a quarter-period by separation of variables
    # (Franklin, 2020, Section 5.3). Integrate directly after substituting
    # sin(θ/2) = sin(θ₀/2) sin(t), independently of the collocation mesh.
    c,w = gauss_legendre(40)
    K(m) = (π/2)*sum(w ./ sqrt.(1 .- m .* sinpi.(c ./ 2).^2))
    H(u,p) = 1-cos(u[1])+u[2]^2/2
    grad(u,p) = [sin(u[1]),u[2]]
    action(u,p,v,q) = [cos(u[1])*v[1],v[2]]
    uf = HamiltonianUnfolding(grad;invariants=H,hessian_actions=action,names=[:λ])
    rhs(u,p) = [u[2],-sin(u[1])]
    options = (;state_dim=2,jacobian=(u,p) -> [0. 1.;-cos(u[1]) 0.],
                param_jacobian=(u,p) -> zeros(eltype(u),2),
                phase_condition=FixedComponentPhaseCondition(2,0.),unfolding=uf)
    b = PeriodicOrbitProblem(rhs;options...)
    p = 1-cos(1.)
    g = circle(CollocationMesh(22,4),1.,2π,p;direction=-1)
    sol = solve_orbit(b,g,p)
    @test sol.segment.converged
    @test abs(only(sol.unfolding)) < 1e-12
    br = continue_orbit(b,sol.segment,p,PALC(;step=0.05,max_steps=3,linear_solver=DirectBordered()))
    @test length(br) == 4
    @test last(br).segment.parameter > p
    @test maximum(abs,monitor_values(br.branch,:λ)) < 1e-12
    for po in br
        s = po.segment
        θ₀ = s.values[1,1]
        @test abs(only(po.unfolding)) < 1e-12
        @test abs(s.values[2,1]) < 1e-12
        @test abs(H(s.values[:,1],0.)-s.parameter) < 1e-12
        @test abs(s.period-4K(sin(θ₀/2)^2)) < 5e-10
    end
    # A fixed monitor replaces the automatic energy pairing exactly once.
    mon = MonitorFunction(:amplitude,(x,p) -> x[1];active=false,target=1.)
    fixed = PeriodicOrbitProblem(rhs;options...,monitors=[mon])
    d = CollocationDiscretization(g.mesh)
    z = build_zero_problem(fixed,d;guess=g)
    x = pack_segment(g.values,g.period,[0.03])
    @test evaluate_residual(z,x,p) == collocation_residual(fixed,d,x,p)
    A,q = evaluate_jacobian(z,x,p)
    ray = collocation_residual(fixed,d,ContinuationJet.(x,x,1),ContinuationJet(p,1.,1))
    @test jet_coeff.(ray,1) ≈ A*x+q atol=5e-10
    @test solve_orbit(fixed,g,p).segment.period ≈ sol.segment.period atol=1e-11
end

@testset "Gauss collocation and periodic orbits" begin
    @testset "Mesh endpoint orders" begin
        endpoint_orders()
    end
    @testset "Linear solves, constraints and jets" begin
        check_linearizations()
    end
    @testset "Two thin layers at fixed interval count" begin
        boundary_layer()
    end
    @testset "Forced boundary problem and continuation" begin
        bvp_continuation()
    end
    @testset "Stuart–Landau orbit and phases" begin
        periodic_checks()
    end
    @testset "Cyclic QR, complex pairs and scaling" begin
        periodic_qr_checks()
    end
    @testset "Adaptive Van der Pol family" begin
        van_der_pol()
    end
    @testset "Conservative pendulum" begin
        pendulum()
    end
    @testset "Precision $T" for T in (Float32,Float64,Double64,BigFloat)
        generic_checks(T)
    end
end

end
