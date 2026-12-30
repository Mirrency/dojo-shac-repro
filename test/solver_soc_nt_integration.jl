using Test, Dojo, DojoEnvironments, LinearAlgebra, SparseArrays

function run_soc_mode(mode; diagnostic=true)
    env=get_environment(:ant_ars;horizon=1)
    m=env.mechanism
    pattern=findnz(m.system.matrix_entries)[1:2]
    trace=Any[]
    opts=SolverOptions(fixed_barrier=1e-3,fixed_barrier_stages=1,
        soc_scaling=mode,soc_scaling_diagnostic=diagnostic,max_iter=3,trace=trace)
    status=Dojo.mehrotra!(m;opts)
    (;status,m,trace,pattern)
end

@testset "Local SOC NT integration" begin
    none=run_soc_mode(:none)
    nt=run_soc_mode(:nt)
    @test issparse(nt.m.system.matrix_entries)
    @test nt.pattern == findnz(nt.m.system.matrix_entries)[1:2]
    @test all(isfinite, nt.m.system.vector_entries[1].value)
    events=filter(e->hasproperty(e,:phase) && e.phase==:fixed_barrier_newton,nt.trace)
    @test !isempty(events)
    @test any(e->hasproperty(e,:soc_scaling_applied) && e.soc_scaling_applied,events)
    cones=filter(e->hasproperty(e,:phase) && e.phase==:cone_step_constraint,nt.trace)
    @test !isempty(cones)
    @test all(e->hasproperty(e,:soc_scaling),cones)
    @test all(e->!hasproperty(e,:soc_scaling_condition) || isfinite(e.soc_scaling_condition) ||
        e.soc_scaling_reason != :ok,cones)
    @test none.status isa Symbol
    @test nt.status isa Symbol
end

@testset "Default strict path is unchanged by NT opt-in" begin
    legacy=run_soc_mode(:none; diagnostic=false)
    explicit=run_soc_mode(:none; diagnostic=true)
    @test legacy.status == explicit.status
    @test length(legacy.trace) == length(explicit.trace)
    legacy_newton=filter(e->hasproperty(e,:phase) && e.phase==:fixed_barrier_newton,legacy.trace)
    explicit_newton=filter(e->hasproperty(e,:phase) && e.phase==:fixed_barrier_newton,explicit.trace)
    @test length(legacy_newton) == length(explicit_newton)
    for (a,b) in zip(legacy_newton,explicit_newton)
        @test a.residual_after == b.residual_after
        @test a.barrier_after == b.barrier_after
        @test a.α == b.α
    end
end
