# Tests specific to the IKK family (`src/problems/ikk2001.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(IKK1(), [12.5, -7.0]) ≈
          [156.25, 56.25, 49.0] rtol = 1e-12
end
