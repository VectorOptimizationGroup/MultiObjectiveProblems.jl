# Tests specific to the MHHM family (`src/problems/mhhm2000.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(MHHM1(), [0.37]) ≈
          [0.1849, 0.2304, 0.2809] rtol = 1e-12
    @test eval_f(MHHM2(), [0.37, 0.81]) ≈
          [0.229, 0.2425, 0.325] rtol = 1e-12
end
