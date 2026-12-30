using Test
using BenchmarkTools

using LinearAlgebra
using Random
using SparseArrays
using StaticArrays
using FiniteDiff
using ForwardDiff
using Rotations

using Dojo
using DojoEnvironments

global REG = 1.0e-10

@testset "Warm start and trace" begin include("solver_warm_start.jl") end

@testset "SOC step" verbose=true begin include("solver_soc_step.jl") end
@testset "SOC scaling" verbose=true begin include("solver_soc_scaling.jl") end
@testset "Adaptive restoration" verbose=true begin include("solver_restoration_adaptive.jl") end
@testset "Strict restoration certificate" verbose=true begin include("solver_restoration_strict.jl") end
@testset "KKT regularization" verbose=true begin include("solver_kkt_regularization.jl") end
@testset "Complete equality residual" verbose=true begin include("solver_complete_residual.jl") end

@testset "Solver Barrier"                verbose=true begin include("solver_barrier.jl") end
@testset "Continuation snapshots"         verbose=true begin include("solver_continuation_snapshots.jl") end
@testset "Restoration snapshots"          verbose=true begin include("solver_restoration_snapshots.jl") end
@testset "Paper continuation schedule"     verbose=true begin include("solver_paper_continuation.jl") end
@testset "Paper line search"               verbose=true begin include("solver_paper_linesearch.jl") end
@testset "Paper gradient path"             verbose=true begin include("solver_paper_gradient_path.jl") end
@testset "Paper gradient finite differences" verbose=true begin include("solver_paper_gradient_fd.jl") end
@testset "Gradient coverage classification" verbose=true begin include("../examples/learning/test_ant_gradient_coverage.jl") end
@testset "Paper analytic cone search" verbose=true begin include("solver_paper_method.jl") end
@testset "Paper quaternion retraction" verbose=true begin include("solver_paper_quaternion.jl") end
@testset "Ant AD residual and graph KKT" verbose=true begin include("../examples/learning/test_ant_residual_ad.jl") end
@testset "Paper gradient numerical isolation" verbose=true begin include("../examples/learning/test_ant_paper_gradient_isolation.jl") end

@testset "Integrator"                    verbose=true begin include("integrator.jl") end
@testset "Minimal Coordinates"           verbose=true begin include("minimal.jl") end
@testset "Modified Rodrigues Parameters" verbose=true begin include("mrp.jl") end
@testset "Damper"                        verbose=true begin include("damper.jl") end
@testset "Jacobian (Solution Matrix)"    verbose=true begin include("jacobian.jl") end
@testset "Data"                          verbose=true begin include("data.jl") end
@testset "Collisions"                    verbose=true begin include("collisions.jl") end
@testset "Capsule-capsule reference"     verbose=true begin include("capsule_capsule.jl") end
@testset "Momentum"                      verbose=true begin include("momentum.jl") end
@testset "Energy"                        verbose=true begin include("energy.jl") end
@testset "Behavior"                      verbose=true begin include("behaviors.jl") end
@testset "Joint Limits"                  verbose=true begin include("joint_limits.jl") end
@testset "Impulse Map"                   verbose=true begin include("impulse_map.jl") end
@testset "Bodies"                        verbose=true begin include("bodies.jl") end
@testset "Mechanism (Miscellaneous)"     verbose=true begin include("mechanism.jl") end
@testset "Simulate"                      verbose=true begin include("simulate.jl") end
@testset "Visuals"                       verbose=true begin include("visuals.jl") end
@testset "Utilities"                     verbose=true begin include("utilities.jl") end
