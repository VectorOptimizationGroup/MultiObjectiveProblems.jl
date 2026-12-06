# Tests specific to the KW family (`src/problems/kw2005.jl`).

using Test
using MultiObjectiveProblems

# Kim & de Weck (2005), Example 2, Eq. (14); maximized there, so negated here.
@testset "Reference values" begin
    @test eval_f(KW2(), [0.4, -0.7]) ≈
          [0.075616177975568, -1.1199531460741] rtol = 1e-12
end
