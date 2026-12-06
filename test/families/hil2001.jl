# Tests specific to the Hil family (`src/problems/hil2001.jl`).

using Test
using MultiObjectiveProblems

# Hillermeier (2001), Example 4.1, Eq. (35).
@testset "Reference values" begin
    @test eval_f(Hil1(), [0.3, 0.65]) ≈
          [0.38625143067965, 0.75210751467201] rtol = 1e-12
end
