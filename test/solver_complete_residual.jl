using Test, Dojo
if !isdefined(@__MODULE__, :AntDFlexCompatConfig)
    include(joinpath(@__DIR__, "../examples/learning/ant_dflex_compat.jl"))
end

@testset "Complete equality certificate includes joint-limit gaps" begin
    cfg = AntDFlexCompatConfig(physics_substeps=1, timestep=.05,
        dampers=50., springs=25., action_scale=5.)
    env = ant_dflex_make_environment(cfg)
    state = ant_dflex_reset!(env, cfg)
    opts = SolverOptions(rtol=1e-6, btol=1e-4, max_iter=1000)
    m = env.mechanism
    Dojo.set_maximal_state!(m, Dojo.minimal_to_maximal(m, state))
    Dojo.set_input!(m, [zeros(6); zeros(8)])
    @test Dojo.mehrotra!(m; opts) == :success
    # A direct solver success is accepted only when the full equality rows
    # satisfy the same certificate; this fixture also checks the helper.
    @test isfinite(Dojo.complete_residual_violation(env.mechanism))
    @test Dojo.complete_residual_violation(env.mechanism) + 1e-15 >= Dojo.residual_violation(env.mechanism)
end
