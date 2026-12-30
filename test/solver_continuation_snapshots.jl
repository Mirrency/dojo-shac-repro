using Test, Dojo, DojoEnvironments

@testset "Continuation snapshots expose relaxed and final VJPs" begin
    fixture = include("fixtures/ant_barrier.jl")
    mechanism = get_environment(:ant_ars;
        timestep=fixture.timestep, input_scaling=fixture.input_scaling,
        horizon=1).mechanism
    Dojo.set_maximal_state!(mechanism, fixture.maximal_state)
    Dojo.set_input!(mechanism, fixture.input)
    snapshots = Any[]
    opts = SolverOptions(rtol=1e-8, btol=1e-6, max_iter=50,
        continuation_snapshots=snapshots, continuation_snapshot_limit=4)
    @test Dojo.mehrotra!(mechanism; opts) == :success
    @test !isempty(snapshots)
    @test all(s -> hasproperty(s, :μ) && hasproperty(s, :state) &&
        hasproperty(s, :residual) && hasproperty(s, :bilinear) &&
        hasproperty(s, :inputs) && hasproperty(s, :converged), snapshots)
    @test all(s -> s.μ >= 0 && isfinite(s.residual + s.bilinear), snapshots)

    final_solution = Dojo.get_solution(mechanism)
    relaxed = Dojo.get_minimal_gradients_at_snapshot(mechanism, first(snapshots))
    strict = Dojo.get_minimal_gradients!(mechanism)
    @test size(relaxed[1]) == size(strict[1])
    @test size(relaxed[2]) == size(strict[2])
    @test Dojo.get_solution(mechanism) == final_solution
    @test Dojo.residual_violation(mechanism) < opts.rtol
    cotangent = ones(size(strict[1], 1))
    relaxed_vjp = Dojo.get_minimal_vjp_at_snapshot(mechanism, first(snapshots), cotangent)
    strict_vjp = Dojo.get_minimal_vjp(mechanism, cotangent)
    @test length(relaxed_vjp.control) == size(strict[2], 2)
    @test length(strict_vjp.control) == size(strict[2], 2)
    @test Dojo.get_solution(mechanism) == final_solution
end

@testset "Relaxed snapshot selection requires a converged positive barrier point" begin
    if !isdefined(@__MODULE__, :ant_select_continuation_snapshot)
        include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))
    end
    snapshots = Any[
        (μ=1e-3, residual=1e-1, barrier=1e-1, converged=false),
        (μ=2e-4, residual=1e-8, barrier=1e-8, converged=true),
    ]
    selected = ant_select_continuation_snapshot(snapshots, 1e-3)
    @test selected !== nothing
    @test selected.μ == 2e-4
    @test ant_select_continuation_snapshot(
        [(μ=1e-3, residual=1e-1, barrier=1e-1, converged=false)], 1e-3) === nothing
end

@testset "Solver auto gradient source follows paper schedule" begin
    opts = SolverOptions(continuation_schedule=:paper,
        continuation_kappa_tol=1e-5, gradient_vjp_source=:auto)
    @test Dojo._validate_solver_options!(opts) === opts
    @test opts.gradient_vjp_source == :relaxed
    @test opts.gradient_vjp_mu ≈ 2e-6
    @test opts.continuation_snapshots !== nothing
end

@testset "Ant SHAC relaxed snapshot VJP mode" begin
    if !isdefined(@__MODULE__, :AntDFlexCompatConfig)
        include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))
    end
    cfg = AntDFlexCompatConfig(timestep=.05, physics_substeps=1,
        action_scale=5., dampers=50., springs=25., contact_reward_weight=0.0,
        active_set_gradient_policy=:skip)
    env = ant_dflex_make_environment(cfg)
    state = ant_dflex_reset!(env, cfg)
    snapshots = Any[]
    opts = SolverOptions(rtol=1e-8, btol=1e-6, max_iter=1000,
        restoration_strategy=:legacy, continuation_snapshots=snapshots,
        continuation_snapshot_limit=32, gradient_vjp_source=:relaxed,
        gradient_vjp_mu=1e-3)
    result = ant_checked_transition!(env, state, fill(.002, 8);
        cfg, gradients=true, opts)
    @test result.gradient_vjp_source == :relaxed
    # The production path does not form a strict endpoint comparison during
    # the relaxed rollout. Strict/relaxed comparisons are an offline diagnostic.
    @test all(isfinite, result.A) && all(isfinite, result.B)
    @test isnan(result.gradient_vjp_relative_to_strict)
    @test result.gradient_vjp_snapshot_converged && result.gradient_vjp_same_physical_step
    @test result.active_set_vjp_valid && !result.gradient_skipped
    @test result.max_residual <= opts.rtol
end

@testset "Independent relaxed VJP source is accepted" begin
    opts = SolverOptions(gradient_vjp_source=:independent_relaxed,
        gradient_vjp_mu=1e-3)
    @test Dojo._validate_solver_options!(opts) === opts
end

@testset "Independent relaxed VJP is used by one physical step" begin
    if !isdefined(@__MODULE__, :AntDFlexCompatConfig)
        include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))
    end
    cfg = AntDFlexCompatConfig(timestep=.05, physics_substeps=1,
        action_scale=5., dampers=50., springs=25., contact_reward_weight=0.0,
        active_set_gradient_policy=:skip)
    env = ant_dflex_make_environment(cfg)
    state = ant_dflex_reset!(env, cfg)
    opts = SolverOptions(rtol=1e-8, btol=1e-6, max_iter=1000,
        restoration_strategy=:legacy,
        gradient_vjp_source=:independent_relaxed, gradient_vjp_mu=1e-3)
    result = ant_checked_transition!(env, state, fill(.002, 8);
        cfg, gradients=true, opts)
    @test result.gradient_vjp_source == :independent_relaxed
    @test result.gradient_vjp_independent_valid
    @test result.independent_relaxed_solve_count == 1
    @test result.independent_relaxed_failures == 0
    @test result.active_set_vjp_valid
    @test all(isfinite, result.A) && all(isfinite, result.B)
end
