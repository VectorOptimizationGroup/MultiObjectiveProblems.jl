# Tests specific to the AP family (`src/problems/ap2014.jl`).

using Test
using MultiObjectiveProblems

# Ansary & Panda (2014), Examples 1-4.
@testset "Reference values" begin
    @test eval_f(AP1(), [0.3, -1.4]) ≈
          [66.876825, 2.6269498103805, 1.4752030257285] rtol = 1e-12
    @test eval_f(AP2(), [2.5]) ≈
          [2.25, 2.25] rtol = 1e-12
    @test eval_f(AP3(), [-0.7, 1.6]) ≈
          [2.100825, 4.1221] rtol = 1e-12
    @test eval_f(AP4(), [0.3, -1.4, 2.2]) ≈
          [29.859566666667, 8.3329168666553, 1.5646386670426] rtol = 1e-12
end
