# Tests specific to the IM family (`src/problems/im1998.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(IM1(), [2.3, 1.4]) ≈
          [3.0331501776206, 4.08] rtol = 1e-12
end
