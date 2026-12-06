# Tests specific to the MMR family (`src/problems/mmr2008.jl`).

using Test
using MultiObjectiveProblems

# Miglierina, Molho & Recchioni (2008), Tests 1-4, Eqs. (55)-(56), (60), (65).
@testset "Reference values" begin
    @test eval_f(MMR1(), [0.45, 0.23]) ≈
          [0.45, 2.4226737723603] rtol = 1e-12
    @test eval_f(MMR2(), [0.35, 0.62]) ≈
          [0.35, 6.9772612728087] rtol = 1e-12
    @test eval_f(MMR3(), [0.3, -0.45]) ≈
          [0.027, -0.421875] rtol = 1e-12
    @test eval_f(MMR4(), [1.3, 2.2, 0.7]) ≈
          [-8.8, -2.4] rtol = 1e-12
end
