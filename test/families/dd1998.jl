# Tests specific to the DD family (`src/problems/dd1998.jl`).

using Test
using MultiObjectiveProblems

# Das & Dennis (1998), Section 10.
@testset "Reference values" begin
    @test eval_f(DD1(), [0.4, -1.3, 2.1, 0.7, -0.9]) ≈
          [7.56, -2.05904] rtol = 1e-12
end
