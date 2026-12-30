using Test, Dojo, DojoEnvironments, LinearAlgebra
isdefined(@__MODULE__,:AntDFlexCompatConfig) || include(joinpath(@__DIR__,"../examples/learning/ant_dflex_compat.jl"))

@testset "Paper snapshot VJP finite differences at its own fixed kappa" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,contact_reward_weight=0.,active_set_gradient_policy=:skip)
    base=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(base,cfg);a=fill(.002,8)
    popts=SolverOptions(rtol=1e-10,btol=1e-6,max_iter=1000,
        continuation_schedule=:paper,continuation_kappa_tol=1e-6,
        gradient_vjp_source=:auto,continuation_snapshot_limit=32)
    r=ant_checked_transition!(deepcopy(base),x,a;cfg,opts=popts)
    mu=r.gradient_vjp_snapshot_mu
    fopts=SolverOptions(rtol=1e-10,btol=1e-6,max_iter=1000,fixed_barrier=mu,
        fixed_barrier_rtol=1e-11,fixed_barrier_btol=1e-11,restoration_strategy=:legacy)
    f(x,a)=ant_checked_transition!(deepcopy(base),x,a;cfg,opts=deepcopy(fopts),gradients=false).state
    h=1e-5;dx=collect(1.:28);dx/=norm(dx);da=collect(1.:8);da/=norm(da)
    for (name,ad,fd) in ((:state,r.A*dx,(f(x+h*dx,a)-f(x-h*dx,a))/(2h)),
                        (:action,r.B*da,(f(x,a+h*da)-f(x,a-h*da))/(2h)))
        err=norm(ad-fd)/max(norm(ad),norm(fd),1e-12)
        @info "Paper snapshot fixed-kappa FD" name mu err
        @test err<.005
    end
end

@testset "Relaxed contact VJP and strict clamp finite differences" begin
    cfg=AntDFlexCompatConfig(timestep=.05,physics_substeps=1,action_scale=5.,
        dampers=50.,springs=25.,reward_mode="ars_velocity_balanced",
        contact_reward_weight=3.,active_set_gradient_policy=:skip)
    base=ant_dflex_make_environment(cfg);x=ant_dflex_reset!(base,cfg);a=fill(.002,8)
    opts=SolverOptions(rtol=1e-10,btol=1e-6,max_iter=1000,
        fixed_barrier=1e-3,fixed_barrier_rtol=1e-11,fixed_barrier_btol=1e-11,
        gradient_vjp_source=:relaxed,gradient_vjp_mu=1e-3,
        continuation_snapshots=Any[],continuation_snapshot_limit=2)
    # Settle onto the ground so both contact derivatives are measurable;
    # an airborne impulse would make an absolute-tolerance action test trivial.
    settleopts=deepcopy(opts);settleopts.gradient_vjp_source=:strict
    for _ in 1:10
        x=ant_checked_transition!(base,x,zeros(8);cfg,opts=settleopts,gradients=false).state
    end
    r=ant_checked_transition!(deepcopy(base),x,a;cfg,opts=deepcopy(opts))
    @test r.contact_vjp_valid
    @test norm(r.contact_state_gradient)>1e-8
    @test norm(r.contact_action_gradient)>1e-10
    cost(x,a)=begin
        e=deepcopy(base)
        ant_checked_transition!(e,x,a;cfg,opts=deepcopy(opts),gradients=false)
        ant_contact_cost(e)
    end
    h=1e-5;dx=collect(1.:28);dx/=norm(dx);da=collect(1.:8);da/=norm(da)
    for (name,ad,fd) in ((:state,dot(r.contact_state_gradient,dx),(cost(x+h*dx,a)-cost(x-h*dx,a))/(2h)),
                        (:action,dot(r.contact_action_gradient,da),(cost(x,a+h*da)-cost(x,a-h*da))/(2h)))
        @info "Relaxed contact cost FD" name ad fd
        @test isapprox(ad,fd;rtol=.005,atol=1e-12)
    end
end
