using Test, Dojo, DojoEnvironments

@testset "Fixed positive barrier is isolated" begin
    opts=SolverOptions()
    @test hasproperty(opts,:fixed_barrier)
    @test opts.fixed_barrier == 0.0
    @test opts.fixed_barrier_stages == 1
    @test opts.fixed_barrier_decay == 0.2
    @test opts.fixed_barrier_kkt_damping == 0.0
    @test opts.soc_step_fraction == 0.0
    @test opts.soc_scaling == :none
    @test opts.soc_scaling_diagnostic == false
    @test opts.trace_store_newton_events == true
    @test opts.action_homotopy_stages == 1
    @test opts.action_homotopy_start == 0.1
    @test opts.action_trust_region_adaptive == false
    @test opts.action_trust_region_initial == 0.1
    @test opts.action_trust_region_growth == 1.5
    @test opts.action_trust_region_shrink == 0.5
    @test opts.action_trust_region_state_restoration == false
    @test opts.action_trust_region_anchor_selection == :first_feasible
    @test isinf(opts.action_delta_limit)
    @test Dojo.barrier_violation(get_environment(:ant_ars;horizon=1).mechanism) >= 0
    m=get_environment(:ant_ars;horizon=1).mechanism
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(
        fixed_barrier=1e-3,action_trust_region_anchor_selection=:bad))
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(fixed_barrier=-1.0))
end

@testset "SOC scaling options and diagnostics" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(soc_scaling=:bad))
    trace=Any[]
    opts=SolverOptions(fixed_barrier=1e-3,max_iter=1,trace=trace,
        soc_scaling=:none,soc_scaling_diagnostic=true)
    Dojo.mehrotra!(m;opts)
    cones=filter(e->hasproperty(e,:phase) && e.phase==:cone_step_constraint,trace)
    @test !isempty(cones)
    c=first(cones)
    @test c.soc_scaling == :none
    @test hasproperty(c,:scaled_primal_soc_margin)
    @test c.soc_scaling_reason in (:ok, :primal_not_interior, :dual_not_interior,
        :scaling_not_spd, :scaling_failure)
end

@testset "SOC fraction and interior diagnostic knobs" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    @test Dojo.mehrotra!(m;opts=SolverOptions(fixed_barrier=1e-3,
        soc_step_fraction=0.8,restoration_interior_margin=1e-6,
        max_iter=2)) isa Symbol
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(
        fixed_barrier=1e-3,soc_step_fraction=0.0-1e-6))
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(
        fixed_barrier=1e-3,soc_step_fraction=1.1))
end

@testset "Adaptive action trust-region options" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(fixed_barrier=1e-3,
        action_trust_region_adaptive=true,action_trust_region_initial=0.0))
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(fixed_barrier=1e-3,
        action_trust_region_adaptive=true,action_trust_region_growth=1.0))
    @test_throws ArgumentError Dojo.mehrotra!(m;opts=SolverOptions(fixed_barrier=1e-3,
        action_trust_region_adaptive=true,action_trust_region_shrink=1.0))
end

@testset "Fixed barrier continuation and damping" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    trace=Any[]
    opts=SolverOptions(fixed_barrier=1e-3,fixed_barrier_stages=2,
        fixed_barrier_decay=0.5,fixed_barrier_kkt_damping=1e-8,
        max_iter=30,trace=trace)
    status=Dojo.mehrotra!(m;opts)
    @test status == :success
    @test m.μ == 5e-4
    @test Dojo.barrier_violation(m) <= opts.fixed_barrier_btol
    @test any(e->hasproperty(e,:phase) && e.phase==:fixed_barrier_stage,trace)
    @test any(e->hasproperty(e,:stage) && e.stage==2 && e.μ==5e-4,trace)
    @test any(e->hasproperty(e,:kkt_regularization) && e.kkt_regularization>=1e-8,trace)
end

@testset "Fixed barrier preserves warm start" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    opts=SolverOptions(fixed_barrier=1e-3,fixed_barrier_stages=2,
        fixed_barrier_decay=0.5,warm_start=true,max_iter=30,trace=Any[])
    @test Dojo.mehrotra!(m;opts) == :success
    empty!(opts.trace)
    @test Dojo.mehrotra!(m;opts) == :success
    @test any(e->hasproperty(e,:phase) && e.phase==:warm_start,opts.trace)
end

@testset "Fixed barrier uses relaxed certificate" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    trace=Any[]
    opts=SolverOptions(fixed_barrier=1e-3,max_iter=20,trace=trace)
    status=Dojo.mehrotra!(m;opts)
    @test status == :success
    @test m.μ == opts.fixed_barrier
    @test Dojo.barrier_violation(m) <= 1e-6
    @test Dojo.bilinear_violation(m) >= opts.fixed_barrier/2
    @test any(e->hasproperty(e,:phase) && e.phase==:fixed_barrier_newton,trace)
end

@testset "Line search records candidate diagnostics" begin
    m=get_environment(:ant_ars;horizon=1).mechanism
    trace=Any[]
    opts=SolverOptions(fixed_barrier=1e-3,max_iter=2,max_ls=3,trace=trace,
        trace_active_set=true)
    Dojo.mehrotra!(m;opts)
    candidates=filter(e->hasproperty(e,:phase) && e.phase==:line_search_candidate,trace)
    @test !isempty(candidates)
    e=first(candidates)
    for field in (:scale,:candidate_residual,:candidate_barrier,:candidate_merit,
                  :filter_step,:active_set_compatible,:accepted,:rejection_reason)
        @test hasproperty(e,field)
    end
    cones=filter(e->hasproperty(e,:phase) && e.phase==:cone_step_constraint,trace)
    @test !isempty(cones)
    c=first(cones)
    for field in (:constraint_name,:alpha_before,:alpha_after,:alpha_limit,
                  :limit_source,:primal_slack_min,:dual_slack_min,
                  :primal_soc_margin,:dual_soc_margin,
                  :primal_soc_margin_direction,:dual_soc_margin_direction,
                  :local_residual_norm,:local_complementarity_norm,
                  :kkt_block_norm,:kkt_rhs_norm,:kkt_direction_norm,
                  :complementarity_linearized_norm,
                  :complementarity_kkt_error_norm)
        @test hasproperty(c,field)
    end
end
