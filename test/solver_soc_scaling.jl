using Test, LinearAlgebra, StaticArrays, Dojo

@testset "SOC Jordan algebra" begin
    x=SVector(2.0,0.6,0.8)
    λ=Dojo.soc_eigenvalues(x)
    @test λ[1] ≈ 3.0
    @test λ[2] ≈ 1.0
    @test Dojo.soc_is_interior(x; margin=1e-8)
    @test !Dojo.soc_is_interior(SVector(1.0,1.0,0.0); margin=1e-8)
    @test !Dojo.soc_is_interior(SVector(0.5,0.6,0.0); margin=1e-8)
end

@testset "SOC Nesterov-Todd local scaling" begin
    s=SVector(1.8,0.3,0.2)
    γ=SVector(1.2,-0.1,0.25)
    nt=Dojo.soc_nt_scaling(s,γ; margin=1e-10)
    @test nt.valid
    @test norm(nt.W*nt.W*s-γ) < 1e-8
    @test norm(nt.W*s-nt.W_inv*γ) < 1e-8
    @test norm(nt.W_inv*nt.W_inv*γ-s) < 1e-8
    @test nt.condition_estimate >= 1
    @test !Dojo.soc_nt_scaling(SVector(1.0,1.0,0.0),γ).valid
    @test !Dojo.soc_nt_scaling(s,SVector(0.5,0.6,0.0)).valid
end

@testset "SOC scaling directional finite difference" begin
    s=SVector(1.8,0.3,0.2)
    γ=SVector(1.2,-0.1,0.25)
    nt=Dojo.soc_nt_scaling(s,γ)
    d=SVector(0.2,-0.1,0.05)
    h=1e-7
    lhs=nt.W*d
    rhs=(Dojo.soc_apply_scaling(nt.W,s+h*d)-Dojo.soc_apply_scaling(nt.W,s-h*d))/(2h)
    @test norm(lhs-rhs) < 1e-8
end
