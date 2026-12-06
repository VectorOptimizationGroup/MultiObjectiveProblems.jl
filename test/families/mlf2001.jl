# Tests specific to the MLF family (`src/problems/mlf2001.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI; MLF2 is maximized there, so negated here.
@testset "Reference values" begin
    @test eval_f(MLF1(), [7.3]) ≈
          [1.160845987158, 0.71809581122521] rtol = 1e-12
    @test eval_f(MLF2(), [1.7, -2.4]) ≈
          [-4.4466415, -3.020544] rtol = 1e-12
end

@testset "MLF source conventions" begin
    mlf1 = MLF1()
    @test mlf1.bounds == ([0.0], [20.0])
    @test eval_f(mlf1, [0.0]) ≈ [0.0, 1.0]

    mlf2 = MLF2()
    @test isnothing(mlf2.bounds)

    # The implemented minimization objectives negate the source maximization
    # objectives, without changing the Pareto-optimal decision set.
    @test eval_f(mlf2, [1.0, 2.0]) ≈ -[4.66, 4.35]
end
