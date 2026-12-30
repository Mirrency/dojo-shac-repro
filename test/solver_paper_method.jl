using Test, Dojo, LinearAlgebra, Random

@testset "Paper analytic cone search and corrector" begin
    @test isdefined(Dojo,:paper_soc_step_length)
    @test isdefined(Dojo,:paper_corrector_residual!)
    if isdefined(Dojo,:paper_soc_step_length)
        rng=MersenneTwister(71)
        for scale in (1e-12,1e-6,1.,1e6), _ in 1:50
            v=randn(rng,2);x=scale.*[norm(v)+.01+rand(rng);v]
            d=scale.*randn(rng,3)
            for tau in (.95,.99,1.)
                a=Dojo.paper_soc_step_length(x,d;τ=tau)
                reference=Dojo.second_order_cone_step_length(x,d;τ=tau)
                @test isapprox(a,reference;atol=2e-12,rtol=2e-10)
                z=x+a*d
                @test z[1]>=norm(z[2:3])-1e-14*scale
            end
        end
    end
end
