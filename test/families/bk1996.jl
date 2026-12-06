# Tests specific to the BK family (`src/problems/bk1996.jl`).

using Test
using MultiObjectiveProblems

# Binh & Korn (1996), Application 1.
@testset "Reference values" begin
    @test eval_f(BK1(), [1.5, -2.5]) ≈
          [8.5, 68.5] rtol = 1e-12
end
