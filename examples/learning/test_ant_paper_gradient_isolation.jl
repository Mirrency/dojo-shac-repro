using Test, Dojo, DojoEnvironments
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__,"ant_dflex_compat.jl"))
@testset "Relaxed gradient numerical isolation" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.)
    env=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(env,cfg)
    opts=SolverOptions(rtol=1e-5,btol=1e-5,max_iter=1000,continuation_schedule=:paper,
        continuation_kappa_tol=1e-5,gradient_vjp_source=:auto,
        warm_start=false,restoration_strategy=:legacy,restoration_max_attempts=0)
    r=ant_checked_transition!(env,x,fill(.002,8);cfg,opts)
    @test !r.gradient_skipped
    @test isnan(r.gradient_vjp_relative_to_strict)
    m=env.mechanism;w=copy(Dojo.get_solution(m))
    @test_throws DomainError ant_structured_sensitivity(m,fill(NaN,length(w),1))
    @test Dojo.get_solution(m)==w
end
