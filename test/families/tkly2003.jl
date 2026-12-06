# Tests specific to the TKLY family (`src/problems/tkly2003.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(TKLY1(), [0.45, 0.12, 0.8, 0.33]) ≈
          [0.45, 10.421017222809] rtol = 1e-12
end
