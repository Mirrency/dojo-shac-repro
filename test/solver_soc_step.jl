using Test, Dojo, LinearAlgebra
using Dojo: SVector
@testset "SOC step stays feasible at physical scales" begin
    tau=.95
    for scale in (1.,1e-3,1e-6,1e-9)
        x=scale*SVector(1.,0.9,0.);d=scale*SVector(0.,1.,0.)
        a=Dojo.second_order_cone_step_length(x,d;τ=tau)
        @test a≈.095 rtol=1e-9 atol=1e-14
        @test (x+a*d)[1]>norm((x+a*d)[2:3])
    end
    # Captured dual friction variable of the failed right-back foot.
    x=SVector(.07936124942734377,.07492021024764209,.026175752274198858)
    d=SVector(.03971819650415728,.3113727750444445,1.6451692788980283)
    @test x[1]<norm(x[2:3])
    @test Dojo.second_order_cone_step_length(x,d;τ=tau)==0.
    @test Dojo.second_order_cone_step_length(SVector(1.,0.,0.),SVector(1.,.1,0.);τ=tau)==1.
    @test Dojo.second_order_cone_step_length(SVector(1.,0.,0.),zeros(SVector{3,Float64});τ=tau)==1.
end
