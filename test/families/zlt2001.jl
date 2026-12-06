# Tests specific to the ZLT family (`src/problems/zlt2001.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(ZLT1(nvar = 4, nobj = 3), [0.3, -1.8, 2.15, 0.55]) ≈
          [8.655, 12.855, 4.955] rtol = 1e-12
end

@testset "Dimension contracts" begin
    for (n, m) in ((2, 2), (5, 3), (100, 2), (100, 3))
        problem = ZLT1(nvar = n, nobj = m)
        @test problem.nvar == n
        @test problem.nobj == m
        @test length(problem.bounds[1]) == n
        @test size(eval_jacobian(problem, zeros(n))) == (m, n)
    end
    @test_throws ArgumentError ZLT1(nobj=1)
    @test_throws ArgumentError ZLT1(nvar = 2, nobj = 3)
end
