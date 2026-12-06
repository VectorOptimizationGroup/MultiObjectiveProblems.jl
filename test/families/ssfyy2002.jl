# Tests specific to the SSFYY family (`src/problems/ssfyy2002.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(SSFYY2(), [2.7]) ≈
          [21.829904997395, 1.69] rtol = 1e-12
end

@testset "SSFYY2 source conventions" begin
    ssfyy2 = SSFYY2()
    @test isnothing(ssfyy2.bounds)
    @test eval_f(ssfyy2, [0.0]) ≈ [0.0, 16.0]
end
