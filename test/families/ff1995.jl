# Tests specific to the FF family (`src/problems/ff1995.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(FF1(), [0.3, -0.6]) ≈
          [0.47795422323898, 0.985735766091] rtol = 1e-12
end
