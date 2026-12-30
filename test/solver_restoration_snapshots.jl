using Test, Dojo, DojoEnvironments, LinearAlgebra
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__,"../examples/learning/ant_dflex_compat.jl"))

@testset "Consumed actuator inputs are identified by applied body impulses" begin
    good=(μ=1e-3,converged=true,physical_state=[1.],inputs=[([0.],[0.])],
        applied_impulses=[([0.,0.,0.],[1.,0.,0.])])
    stale=merge(good,(applied_impulses=[([0.,0.,0.],[2.,0.,0.])],))
    @test ant_select_continuation_snapshot([stale,good],1e-3;
        physical_state=[1.],inputs=good.inputs,applied_impulses=good.applied_impulses)==good
    @test ant_select_continuation_snapshot([stale],1e-3;
        physical_state=[1.],inputs=good.inputs,applied_impulses=good.applied_impulses)===nothing
end

@testset "Restoration roots retain their own positive-barrier certificate" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,dampers=50.,springs=25.)
    env=ant_dflex_make_environment(cfg);ant_dflex_reset!(env,cfg);m=env.mechanism
    Dojo.set_input!(m,zeros(14))
    rootopts=SolverOptions(fixed_barrier=2e-6,fixed_barrier_rtol=1e-10,fixed_barrier_btol=1e-10,max_iter=1000)
    @test Dojo.mehrotra!(m;opts=rootopts)==:success
    root=Dojo.restoration_point(m)
    for strategy in (:legacy,:adaptive)
        Dojo.restore_restoration_point!(m,root)
        opts=SolverOptions(rtol=1e-5,btol=1e-5,restoration_strategy=strategy,
            continuation_snapshots=Any[],gradient_vjp_mu=2e-6)
        @test Dojo.feasibility_restoration!(m;opts,μrestore=2e-6)
        selected=ant_select_continuation_snapshot(opts.continuation_snapshots,2e-6)
        @test selected!==nothing
        if selected!==nothing
            @test selected.converged && selected.μ>0
            @test selected.barrier<=opts.btol && selected.residual<=opts.rtol
            @test selected.physical_state ≈ Dojo.get_maximal_state(m)
        end
    end
    # A prepared fixed-mu stage can already satisfy its certificate before
    # taking any Newton iteration. Its root must still be available to VJP.
    Dojo.restore_restoration_point!(m,root)
    rootopts.continuation_snapshots=Any[]
    @test Dojo._fixed_barrier_core!(m;opts=rootopts,prepared=true)==:success
    @test any(s->s.converged && s.μ>0,rootopts.continuation_snapshots)

    # A diagnostic restoration may temporarily relax opts.btol. Such a point
    # must not inherit the relaxed threshold when certified for the VJP.
    opts=SolverOptions(rtol=1e-5,btol=1e-4,continuation_snapshots=Any[])
    Dojo._capture_continuation_snapshot!(opts,m;phase=:restoration_snapshot,
        residual=0.,barrier=5e-5,btol=1e-5)
    @test !only(opts.continuation_snapshots).converged
    @test only(opts.continuation_snapshots).btol==1e-5
end

@testset "Gradient refinement preserves forward and refuses an uncertified root" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,dampers=50.,springs=25.,
        contact_reward_weight=3.,reward_mode="ars_velocity_balanced",active_set_gradient_policy=:skip)
    base=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(base,cfg);a=fill(.002,8)
    opts=SolverOptions(rtol=1e-5,btol=1e-5,continuation_schedule=:paper,
        gradient_vjp_source=:auto,gradient_snapshot_refine=true,trace=Any[],
        continuation_snapshot_limit=0)
    env=deepcopy(base)
    r=ant_checked_transition!(env,x,a;cfg,opts)
    f=ant_checked_transition!(deepcopy(base),x,a;cfg,opts=deepcopy(opts),gradients=false)
    @test r.state==f.state
    @test r.gradient_vjp_snapshot_converged && !r.gradient_skipped
    @test r.gradient_vjp_snapshot_residual<=1e-11 && r.gradient_vjp_snapshot_barrier<=1e-11
    @test r.contact_vjp_valid && all(isfinite,r.A) && all(isfinite,r.B)
    @test any(e->e.phase==:vjp_snapshot_refinement && e.valid && !e.from_snapshot,opts.trace)
    m=env.mechanism;physical=Dojo.get_maximal_state(m);solution=Dojo.get_solution(m);mu=m.μ
    failed=ant_refine_continuation_snapshot!(m,nothing;opts,target_mu=1e-3,tolerance=1e-30,max_iter=1)
    @test !failed.valid && failed.snapshot===nothing
    @test Dojo.get_maximal_state(m)==physical && Dojo.get_solution(m)==solution && m.μ==mu
end
