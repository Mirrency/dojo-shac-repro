using Test, Dojo
@testset "Adaptive restoration option" begin
    opts=SolverOptions()
    @test hasproperty(opts,:restoration_strategy)
    @test opts.restoration_strategy==:legacy_then_adaptive
    @test_throws ArgumentError Dojo._restoration_strategy(SolverOptions(restoration_strategy=:unknown))
    @test Dojo._restoration_strategy(SolverOptions(restoration_strategy=:legacy))==:legacy
end

# Native fixture uses the Ant task adapter only for environment construction;
# no trained networks, JLD2 snapshots, or result directories are required.
if !isdefined(@__MODULE__,:AntDFlexCompatConfig)
    include(joinpath(@__DIR__,"../examples/learning/ant_dflex_compat.jl"))
end
@testset "Ant friction stall retries from the same input" begin
    f=include(joinpath(@__DIR__,"fixtures/ant_restoration.jl"))
    env=ant_dflex_make_environment(f.config)
    opts=SolverOptions(rtol=1e-6,btol=1e-4,max_iter=1000,restoration_mu_decay=.3,restoration_strategy=:legacy)
    @test_throws AntSimulationError ant_checked_transition!(deepcopy(env),f.state,f.action;cfg=f.config,gradients=false,opts)
    trace=Any[];opts.restoration_strategy=:legacy_then_adaptive;opts.trace=trace;opts.trace_active_set=true
    result=ant_checked_transition!(deepcopy(env),f.state,f.action;cfg=f.config,gradients=false,opts)
    @test result.max_residual<=opts.rtol
    @test result.max_full_residual<=opts.rtol
    @test result.max_bilinear<=opts.btol
    @test count(e->e.phase==:solver_retry,trace)==1
    adaptive=filter(e->e.phase==:adaptive_newton,trace)
    @test !isempty(adaptive)
    @test all(e->hasproperty(e,:active_set)&&hasproperty(e,:alpha_effective),adaptive)
end
