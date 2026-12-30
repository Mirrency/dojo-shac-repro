using Test, Dojo, LinearAlgebra, StaticArrays

@testset "Controlled KKT regularization" begin
    opts = Dojo.SolverOptions()
    @test hasproperty(opts, :kkt_regularization)
    @test opts.kkt_regularization == 0.0
    @test hasproperty(opts, :kkt_regularization_growth)
    @test hasproperty(opts, :kkt_regularization_max)

    system = Dojo.System([0 1; 1 0], [2, 2])
    Dojo.get_entry(system, 1, 1).value = @SMatrix [2.0 0.25; 0.5 3.0]
    Dojo.get_entry(system, 2, 2).value = @SMatrix [4.0 0.75; 0.125 5.0]
    before = Dojo.full_matrix(system)
    Dojo._regularize_kkt_diagonal!(system, 1.0e-3)
    after = Dojo.full_matrix(system)
    @test after[1,1] ≈ before[1,1] + 1.0e-3
    @test after[2,2] ≈ before[2,2] + 1.0e-3
    @test after[3,3] ≈ before[3,3] + 1.0e-3
    @test after[4,4] ≈ before[4,4] + 1.0e-3
    @test after[1:2,3:4] == before[1:2,3:4]
    @test after[3:4,1:2] == before[3:4,1:2]

    @test Dojo._next_kkt_regularization(1.0e-6, 10.0, 1.0e-3; stalled=true) ≈ 1.0e-5
    @test Dojo._next_kkt_regularization(1.0e-6, 10.0, 1.0e-3; stalled=false) ≈ 1.0e-7
    @test Dojo._next_kkt_regularization(0.0, 10.0, 1.0e-3; stalled=true) == 0.0
    @test Dojo._next_kkt_regularization(1.0e-3, 10.0, 1.0e-3; stalled=true) ≈ 1.0e-3
end
