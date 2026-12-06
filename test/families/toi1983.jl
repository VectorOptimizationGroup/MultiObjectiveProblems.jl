# Tests specific to the Toi family (`src/problems/toi1983.jl`).

using Test
using MultiObjectiveProblems

# Mita, Fukuda & Yamashita (2019), Appendix A, problems 8-11.
@testset "Reference values" begin
    @test eval_f(Toi4(), [0.3, -0.8, 1.15, 0.55]) ≈
          [1.73, 1.785] rtol = 1e-12
    @test eval_f(Toi8(nvar = 3), [0.3, -0.8, 0.15]) ≈
          [0.16, 3.92, 9.1875] rtol = 1e-12
    @test eval_f(Toi9(nvar = 4), [0.3, -0.8, 0.15, 0.55]) ≈
          [0.8, 5.11, 7.975, 0.1825] rtol = 1e-12
    @test eval_f(Toi10(nvar = 4), [0.3, -0.8, 0.15, 0.55]) ≈
          [82.45, 24.7325, 28.028125] rtol = 1e-12
end

@testset "Dimension contracts" begin
    for constructor in (Toi8, Toi9)
        problem = constructor(nvar=6)
        @test problem.nvar == 6
        @test problem.nobj == 6
        @test_throws MethodError constructor(nvar=6, nobj=6)
    end
    @test_throws ArgumentError Toi8(nvar=1)
    @test_throws ArgumentError Toi9(nvar=1)

    @test Toi8().nvar == 3
    @test Toi8().nobj == 3

    for n in (2, 4, 7)
        problem = Toi10(nvar=n)
        @test problem.nvar == n
        @test problem.nobj == n - 1
        @test length(problem.bounds[1]) == n
        @test size(eval_jacobian(problem, zeros(n))) == (n - 1, n)
    end
    @test_throws ArgumentError Toi10(nvar=1)
end
