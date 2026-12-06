# Tests specific to the FDS family (`src/problems/fds2009.jl`).

using Test
using MultiObjectiveProblems

# Fliege, Graña Drummond & Svaiter (2009), Eqs. (8.2)-(8.4).
@testset "Reference values" begin
    @test eval_f(FDS(nvar = 4), [0.3, -1.8, 1.15, 0.55]) ≈
          [63.692865234375, 6.006271096376, 2.17343887635] rtol = 1e-12
end

@testset "Dimension contracts" begin
    problem = FDS(nvar=6)
    @test problem.nvar == 6
    @test_throws ArgumentError FDS(nvar=0)
end
