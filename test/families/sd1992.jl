# Tests specific to the SD family (`src/problems/sd1992.jl`).

using Test
using MultiObjectiveProblems

# Mita, Fukuda & Yamashita (2019), Appendix A, problem 5.
@testset "Reference values" begin
    @test eval_f(SD(), [1.5, 2.0, 1.8, 2.5]) ≈
          [10.874011537018, 5.1188952983432] rtol = 1e-12
end
