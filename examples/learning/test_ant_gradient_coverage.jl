using Test
include(joinpath(@__DIR__,"validate_ant_gradient_coverage.jl"))

@testset "Gradient coverage separates models and certificates" begin
    @test coverage_options(0.).continuation_schedule==:paper
    @test coverage_options(1e-3).continuation_schedule==:legacy
    good=(ok=true,signature="free",near_switch=false)
    active=(ok=true,signature="contact",near_switch=false)
    @test coverage_classification(good,good,active)==:crossing
    @test coverage_classification(good,good,merge(good,(ok=false,)))==:solver_failure
    @test coverage_classification(good,good,merge(good,(near_switch=true,)))==:near_switch
    args=(true,true,[1.,2.],[1.,2.],.1,.1,.2,.2)
    @test !coverage_gate(0.,:crossing,args...).applicable
    @test coverage_gate(1e-3,:crossing,args...).passed
    @test !coverage_gate(1e-3,:within_active_set,false,args[2:end]...).passed
    @test !coverage_gate(1e-3,:within_active_set,true,false,args[3:end]...).passed
    @test !coverage_gate(1e-3,:within_active_set,true,true,[1.,2.],[2.,4.],.1,.1,.2,.2).passed
    @test !coverage_gate(1e-3,:within_active_set,true,true,[NaN,2.],[1.,2.],.1,.1,.2,.2).passed
end
