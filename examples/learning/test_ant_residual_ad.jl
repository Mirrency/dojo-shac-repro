using Test, LinearAlgebra, Dojo, DojoEnvironments
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__, "ant_dflex_compat.jl"))

@testset "Exact fixed-solution residual partials" begin
    @test isdefined(@__MODULE__, :ant_residual_partials_ad)
    if isdefined(@__MODULE__, :ant_residual_partials_ad)
        cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
            dampers=50.,springs=25.,contact_reward_weight=0.)
        env=ant_dflex_make_environment(cfg); y=ant_dflex_reset!(env,cfg)
        m=env.mechanism; u=zeros(Dojo.input_dimension(m))
        u[end]=.01
        opts=SolverOptions(fixed_barrier=2e-4,fixed_barrier_rtol=1e-11,
            fixed_barrier_btol=1e-11,max_iter=1000)
        Dojo.step_minimal_coordinates!(m,y,u;opts)
        before=copy(Dojo.get_maximal_state(m))
        D,G=ant_residual_partials_ad(m,y,u)
        w=Dojo.get_solution(m); h=1e-5
        function fixed(y1,u1)
            scratch=deepcopy(m)
            Dojo.set_maximal_state!(scratch,ant_kinematic_maximal!(scratch,y1))
            Dojo.set_input!(scratch,u1); Dojo.set_solution!(scratch,w)
            vcat(ant_negative_residual(scratch),Dojo.maximal_to_minimal(scratch,Dojo.get_next_state(scratch)))
        end
        for j in eachindex(y)
            d=zeros(length(y));d[j]=h
            fd=(fixed(y+d,u)-fixed(y-d,u))/(2h)
            ad=vcat(D[:,j],G[:,j]); k=argmax(abs.(ad-fd))
            @info "data partial" j error=norm(ad-fd,Inf) k ad=ad[k] fd=fd[k]
            @test isapprox(ad,fd;rtol=2e-6,atol=2e-8)
        end
        @test Dojo.get_solution(m)==w
        @test Dojo.get_maximal_state(m)==before
        S=ant_structured_sensitivity(m,D;exact=true)
        ant_exact_gradient_entries!(m)
        K=Dojo.full_matrix(m.system)
        Dojo.set_entries!(m)
        @test norm(K*S-D,Inf)<1e-8
        @test isapprox(S,K\D;rtol=2e-6,atol=1e-8)
        for j in eachindex(u)
            d=zeros(length(u));d[j]=h
            fd=(fixed(y,u+d)-fixed(y,u-d))/(2h)
            @test isapprox(vcat(D[:,length(y)+j],G[:,length(y)+j]),fd;rtol=2e-6,atol=2e-8)
        end
        # Independent derivative of the physical equations, not of set_entries!.
        function solution_map(wp)
            scratch=ant_residual_workspace(m,eltype(wp))
            Dojo.set_solution!(scratch,wp)
            -ant_negative_residual(scratch)
        end
        K_ad=ForwardDiff.jacobian(solution_map,w)
        @info "KKT residual audit" max_error=norm(K-K_ad,Inf)
        @test isapprox(K,K_ad;rtol=1e-10,atol=2e-10)
        if isdefined(Dojo,:paper_corrector_residual!)
            Dojo.paper_corrector_residual!(m)
            rhs=vcat((e.value for e in m.residual_entries)...)
            @test rhs ≈ ant_negative_residual(m)
        end
    end
end

@testset "Zero-angle coordinate derivatives" begin
    f(x)=Dojo.vector(Dojo.axis_angle_to_quaternion(x))
    g(x)=Dojo.rotation_vector(Quaternion(x...))
    @test ForwardDiff.jacobian(f,zeros(3)) ≈ vcat(zeros(1,3),.5Matrix{Float64}(I,3,3))
    @test ForwardDiff.jacobian(g,[1.,0.,0.,0.]) ≈ hcat(zeros(3),2Matrix{Float64}(I,3,3))
end
