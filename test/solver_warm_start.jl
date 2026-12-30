using Test, Dojo, LinearAlgebra
if !isdefined(@__MODULE__, :AntDFlexCompatConfig)
    include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))
end
@testset "Safe warm start and complete Newton trace" begin
    @test hasproperty(SolverOptions(), :warm_start)
    if hasproperty(SolverOptions(), :warm_start)
        cfg=AntDFlexCompatConfig(physics_substeps=1,timestep=.05,dampers=50.,springs=25.,action_scale=5.)
        env=ant_dflex_make_environment(cfg); state=ant_dflex_reset!(env,cfg);m=env.mechanism
        physical=copy(Dojo.get_maximal_state(m))
        m.contacts[1].impulses_dual[2]=[-1.,-1.,2.,3.]
        m.contacts[1].impulses[2]=[-1.,-2.,1.,1.]
        opts=SolverOptions(warm_start=true,warm_start_centering=1.)
        @test Dojo.prepare_warm_start!(m,opts)
        @test Dojo.get_maximal_state(m)==physical
        @test Dojo.central_violation(m)<1e-10
        for c in m.contacts
            for x in (c.impulses[2],c.impulses_dual[2])
                @test x[1]>0
                @test x[2]>norm(x[3:4])
            end
        end
        # Non-finite previous impulses must trigger a cold solve, not poison it.
        m.contacts[1].impulses[2]=fill(NaN,length(m.contacts[1].impulses[2]))
        tr=Any[];opts=SolverOptions(warm_start=true,trace=tr,trace_active_set=true,max_iter=1000)
        r=ant_checked_transition!(env,state,zeros(8);cfg,gradients=false,opts)
        @test r.max_residual<=opts.rtol
        @test any(e->e.phase==:warm_start_invalid,tr)
        events=filter(e->e.phase in (:corrector,:restoration_newton,:adaptive_newton),tr)
        @test !isempty(events)
        for e in events
            @test all(k->hasproperty(e,k),(:μ,:residual,:bilinear,:merit,:α,:alpha_effective,:backtracks,:active_set))
            @test 0<=e.alpha_effective<=e.α
        end
        # A deliberately tiny warm budget must roll back to the same cold path.
        cold=deepcopy(env);warm=deepcopy(env)
        x=r.state;u=fill(.05,8);trace=Any[]
        a=ant_checked_transition!(cold,x,u;cfg,gradients=false,opts=SolverOptions(max_iter=1000))
        b=ant_checked_transition!(warm,x,u;cfg,gradients=false,
            opts=SolverOptions(max_iter=1000,warm_start=true,warm_start_max_iter=1,trace=trace))
        @test any(e->e.phase==:warm_start_retry,trace)
        @test b.state≈a.state atol=1e-12
        @test b.max_full_residual<=1e-6
    end
end
