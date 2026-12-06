# Tests specific to the DGO family (`src/problems/dgo2000.jl`).

using Test
using MultiObjectiveProblems

# Dumitrescu, Grosan & Oltean (2000), Examples 1-3.
@testset "Reference values" begin
    @test eval_f(DGO0(), [1.3]) ≈
          [1.69, 0.49] rtol = 1e-12
    @test eval_f(DGO1(), [2.6]) ≈
          [0.51550137182146, -0.15774569414325] rtol = 1e-12
    @test eval_f(DGO2(), [-4.5]) ≈
          [20.25, 1.2057713659401] rtol = 1e-12
end
