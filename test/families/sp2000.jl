# Tests specific to the SP family (`src/problems/sp2000.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(SP1(), [1.3, -2.2]) ≈
          [12.34, 39.29] rtol = 1e-12
end

@testset "SP1 source conventions" begin
    sp1 = SP1()
    @test isnothing(sp1.bounds)
    @test eval_f(sp1, [5 / 3, 7 / 3]) ≈ [8 / 9, 8 / 9]
end
