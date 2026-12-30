using Test, Dojo, DojoEnvironments, LinearAlgebra
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))

@testset "Complete paper gradient path" begin
@testset "Paper snapshot keeps the complete state sensitivity" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        contact_reward_weight=0.,dampers=50.,springs=25.,active_set_gradient_policy=:skip)
    env=ant_dflex_make_environment(cfg); x=ant_dflex_reset!(env,cfg); a=fill(.002,8)
    opts=SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000,
        continuation_schedule=:paper,continuation_kappa_tol=1e-6,
        continuation_snapshots=Any[],continuation_snapshot_limit=32,
        gradient_vjp_source=:relaxed,gradient_vjp_mu=2e-7)
    base=deepcopy(env)
    r=ant_checked_transition!(env,x,a;cfg,opts)
    snap=ant_select_continuation_snapshot(opts.continuation_snapshots,2e-7)
    expected=ant_implicit_state_jacobian_at_snapshot!(base.mechanism,x,
        [zeros(6);ant_dflex_action(a;cfg)],snap)
    @test size(expected)==(28,28)
    @test r.A ≈ expected rtol=1e-10 atol=1e-10
    Dojo.restore_restoration_point!(base.mechanism,snap.state)
    @test snap.barrier ≈ Dojo.barrier_violation(base.mechanism) atol=1e-14
end

@testset "Bounded capture retains late converged roots" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,contact_reward_weight=0.,dampers=50.,springs=25.)
    env=ant_dflex_make_environment(cfg); x=ant_dflex_reset!(env,cfg)
    opts=SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000,
        continuation_schedule=:paper,continuation_kappa_tol=1e-6,
        continuation_snapshots=Any[],continuation_snapshot_limit=1,
        gradient_vjp_source=:relaxed,gradient_vjp_mu=2e-7)
    ant_checked_transition!(env,x,fill(.002,8);cfg,opts,gradients=false)
    @test length(opts.continuation_snapshots)==1
    @test only(opts.continuation_snapshots).converged
end

@testset "Relaxed contact cost uses the saved KKT system" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,reward_mode="ars_velocity_balanced",
        contact_reward_weight=3.,active_set_gradient_policy=:skip)
    base=ant_dflex_make_environment(cfg); x=ant_dflex_reset!(base,cfg)
    opts=SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000,
        continuation_schedule=:paper,continuation_kappa_tol=1e-6,
        gradient_vjp_source=:auto,continuation_snapshot_limit=32)
    with_grad=deepcopy(base); without_grad=deepcopy(base)
    a=fill(.002,8)
    r=ant_checked_transition!(with_grad,x,a;cfg,opts)
    f=ant_checked_transition!(without_grad,x,a;cfg,opts=deepcopy(opts),gradients=false)
    @test r.state ≈ f.state atol=1e-12
    @test r.contact_vjp_valid
    @test all(isfinite,r.contact_state_gradient)
    @test all(isfinite,r.contact_action_gradient)
end

@testset "Missing relaxed root is masked without a strict fallback" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.,active_set_gradient_policy=:skip)
    env=ant_dflex_make_environment(cfg); x=ant_dflex_reset!(env,cfg)
    opts=SolverOptions(rtol=1e-5,btol=1e-5,max_iter=1000,
        continuation_schedule=:paper,gradient_vjp_source=:relaxed,gradient_vjp_mu=2e-6,
        continuation_snapshots=Any[],continuation_snapshot_limit=0,trace=Any[])
    r=ant_checked_transition!(env,x,fill(.002,8);cfg,opts)
    @test r.strict_certificate_valid
    @test r.gradient_skipped && !r.active_set_vjp_valid
    @test r.vjp_reason==:no_converged_continuation_snapshot
    @test iszero(r.A) && iszero(r.B)
    @test any(e->e.phase==:vjp && e.gradient_skipped,opts.trace)
end

@testset "Snapshot belongs to the physical state and action being differentiated" begin
    good=(μ=1e-3,converged=true,physical_state=[1.,2.],inputs=[([0.],[1.])])
    stale=merge(good,(physical_state=[3.,4.],))
    wrong_action=merge(good,(inputs=[([0.],[2.])],))
    selected=ant_select_continuation_snapshot([stale,wrong_action,good],1e-3;
        physical_state=[1.,2.],inputs=[([0.],[1.])])
    @test selected==good
    @test ant_select_continuation_snapshot([stale,wrong_action],1e-3;
        physical_state=[1.,2.],inputs=[([0.],[1.])])===nothing
end

@testset "Two physical substeps compose relaxed A and B" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=2,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.,active_set_gradient_policy=:skip)
    halfcfg=AntDFlexCompatConfig(timestep=.025,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.,active_set_gradient_policy=:skip)
    base=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(base,cfg);a=fill(.002,8)
    options()=SolverOptions(rtol=1e-8,btol=1e-6,max_iter=1000,
        continuation_schedule=:paper,continuation_kappa_tol=1e-6,
        gradient_vjp_source=:auto,continuation_snapshot_limit=2)
    allsteps=ant_checked_transition!(deepcopy(base),x,a;cfg,opts=options())
    sequential=deepcopy(base)
    first=ant_checked_transition!(sequential,x,a;cfg=halfcfg,opts=options())
    second=ant_checked_transition!(sequential,first.state,a;cfg=halfcfg,opts=options())
    @test allsteps.state ≈ second.state atol=1e-12
    @test allsteps.A ≈ second.A*first.A rtol=1e-9 atol=1e-10
    @test allsteps.B ≈ second.A*first.B+second.B rtol=1e-9 atol=1e-10
end

@testset "Independent relaxed mode retains full A" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.,active_set_gradient_policy=:skip)
    env=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(env,cfg);a=fill(.002,8)
    opts=SolverOptions(gradient_vjp_source=:independent_relaxed,gradient_vjp_mu=1e-3,max_iter=1000)
    d=ant_independent_relaxed_vjp(env,x,a,cfg,opts,Dojo.restoration_point(env.mechanism))
    @test d.valid
    @test size(d.A)==(28,28)
    @test d.A ≈ ant_implicit_state_jacobian_at_snapshot!(env.mechanism,x,
        [zeros(6);ant_dflex_action(a;cfg)],d.snapshot) rtol=1e-10
end

end
