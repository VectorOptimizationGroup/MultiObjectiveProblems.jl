# Tests specific to the Far family (`src/problems/far2002.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI (the corrected transcription the constructor
# follows).
@testset "Reference values" begin
    @test eval_f(Far1(), [0.35, -0.55]) ≈
          [0.26415134971377, -0.40615899634631] rtol = 1e-12
end
