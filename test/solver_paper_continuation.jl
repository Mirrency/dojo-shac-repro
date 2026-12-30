using Test
using Dojo

@testset "Paper continuation schedule" begin
    opts = SolverOptions(;
        continuation_schedule=:paper,
        rtol=1.0e-5,
        continuation_kappa_tol=1.0e-5,
        continuation_tau_min=0.95,
        continuation_tau_max_soc=0.99,
        line_search_mode=:paper)
    @test Dojo._validate_solver_options!(opts) === opts

    # Algorithm 2: sigma = clip(mu_aff / mu, 0, 1)^3 and
    # kappa = max(sigma * mu, kappa_tol / 5).
    p = Dojo._continuation_parameters(opts, 2.0e-3, 1.0e-3, 0.2, 0.1)
    @test p.sigma ≈ 0.125
    @test p.kappa_target ≈ 2.5e-4
    @test p.tau_ort ≈ 0.96
    @test p.tau_soc ≈ 0.96

    # A nearly affine centrality estimate is clipped to the unit interval.
    p2 = Dojo._continuation_parameters(opts, 1.0e-3, 2.0e-3, 10.0, 10.0)
    @test p2.sigma == 1.0
    @test p2.kappa_target ≈ 1.0e-3
    @test p2.tau_ort == 0.95
    @test p2.tau_soc == 0.95

    @test Dojo._continuation_stopping(opts, 9.9e-6, 9.9e-6)
    @test !Dojo._continuation_stopping(opts, 1.0e-5, 9.9e-6)
    @test !Dojo._continuation_stopping(opts, 9.9e-6, 1.0e-5)

    bad = SolverOptions(continuation_schedule=:invalid)
    @test_throws ArgumentError Dojo._validate_solver_options!(bad)
end

@testset "Paper forward acceptance is explicit" begin
    paper = SolverOptions(continuation_schedule=:paper, forward_acceptance=:paper)
    Dojo._validate_solver_options!(paper)
    @test paper.forward_acceptance == :paper
    strict = SolverOptions()
    Dojo._validate_solver_options!(strict)
    @test strict.forward_acceptance == :strict
    @test_throws ArgumentError Dojo._validate_solver_options!(SolverOptions(forward_acceptance=:relaxed))
    @test Dojo._forward_certificate_tolerances(paper) == (paper.rtol, paper.continuation_kappa_tol)
    @test Dojo._forward_certificate_tolerances(strict) == (strict.rtol, strict.btol)
end
