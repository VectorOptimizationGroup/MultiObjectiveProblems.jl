# Tests specific to the SK family (`src/problems/sk2002.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI; maximized there, so negated here.
@testset "Reference values" begin
    @test eval_f(SK1(), [1.3]) ≈
          [-30.4529, -11.86595] rtol = 1e-12
    @test eval_f(SK2(), [1.3, -2.2, 0.4, 3.1]) ≈
          [18.1, -0.50392157036934] rtol = 1e-12
end
