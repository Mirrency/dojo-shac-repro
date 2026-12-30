using Test
using Dojo

@testset "Paper line-search acceptance" begin
    @test Dojo._paper_line_search_accepts(0.9, 1.1, 1.0, 1.0)
    @test Dojo._paper_line_search_accepts(1.1, 0.9, 1.0, 1.0)
    @test Dojo._paper_line_search_accepts(1.0, 1.0, 1.0, 1.0)
    @test !Dojo._paper_line_search_accepts(1.1, 1.1, 1.0, 1.0)
    @test !Dojo._paper_line_search_accepts(NaN, 0.9, 1.0, 1.0)
    @test !Dojo._paper_line_search_accepts(0.9, Inf, 1.0, 1.0)
end
