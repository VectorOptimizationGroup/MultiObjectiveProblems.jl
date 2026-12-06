# Tests specific to the SLCDT family (`src/problems/slcdt2008.jl`).

using Test
using MultiObjectiveProblems

# Schütze et al. (2008), Eqs. (17) and (18).
@testset "Reference values" begin
    @test eval_f(SLCDT1(), [0.3, -0.45]) ≈
          [1.9899091114252, 1.2399091114252] rtol = 1e-12
    @test eval_f(SLCDT1(lambda = 0.0), [0.3, -0.45]) ≈
          [1.5055937104039, 0.75559371040392] rtol = 1e-12
    @test eval_f(SLCDT2(), [0.3, -0.8, 0.15, 0.55, -0.2, 0.7, -0.45, 0.05, 0.9, -0.6]) ≈
          [11.5101, 14.1216, 11.15950625] rtol = 1e-12
end
