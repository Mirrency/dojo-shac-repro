using Test, Dojo, DojoEnvironments

@testset "Affine predictor clears cached barrier residual" begin
    fixture = include("fixtures/ant_barrier.jl")
    mechanism = get_environment(:ant_ars;
        timestep=fixture.timestep, input_scaling=fixture.input_scaling,
        horizon=1).mechanism
    Dojo.set_maximal_state!(mechanism, fixture.maximal_state)
    Dojo.set_input!(mechanism, fixture.input)
    opts = SolverOptions(rtol=1e-8, btol=1e-6, max_iter=50)
    # A native constrained solve that stagnates when the affine predictor
    # reuses the preceding corrector's barrier residual.
    status = Dojo.mehrotra!(mechanism; opts)
    @test status == :success
    @test Dojo.residual_violation(mechanism) < opts.rtol
    @test Dojo.bilinear_violation(mechanism) < opts.btol
end
