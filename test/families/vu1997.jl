# Tests specific to the VU family (`src/problems/vu1997.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(VU1(), [1.3, -2.2]) ≈
          [0.132802124834, 17.21] rtol = 1e-12
    @test eval_f(VU2(), [1.3, -2.2]) ≈
          [0.1, -3.71] rtol = 1e-12
end
