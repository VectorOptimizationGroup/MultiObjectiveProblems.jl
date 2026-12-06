# Tests specific to the MGH family (`src/problems/mgh1981.jl`).

using Test
using MultiObjectiveProblems

# Mita, Fukuda & Yamashita (2019), Appendix A, problems 13-16; the Gaussian objectives
# are residuals, not squares.
@testset "Reference values" begin
    @test eval_f(MGH9(), [0.4, 1.1, 0.3]) ≈
          [
              0.00053256213961822, 0.0028569856805887, 0.010423386041757,
              0.027611040014012, 0.051675205110623, 0.063504511808946,
              0.039196094020484, -0.018217936745415, -0.070787951209464,
              -0.084099585378311, -0.062179516789754, -0.03219881018211,
              -0.012137316262299, -0.0033980335219051, -0.00075780208908453,
          ] rtol = 1e-12
    @test eval_f(MGH16(nobj = 5), [1.3, -2.2, 0.4, 0.6]) ≈
          [
              0.34300848281015, 1.231412684031, 3.4008925999062, 7.2300076258009,
              13.22488217438,
          ] rtol = 1e-12
    @test eval_f(MGH26(nvar = 4), [0.3, -0.8, 0.15, 0.55]) ≈
          [
              0.065435945159308, 3.3511105425404, 0.15281049929515, 0.32933353065341,
          ] rtol = 1e-12
    @test eval_f(MGH33(nvar = 10, nobj = 4), [
        0.3, -0.8, 0.15, 0.55, -0.2, 0.7, -0.45, 0.05, 0.9, -0.6,
    ]) ≈
          [8.41, 46.24, 114.49, 213.16] rtol = 1e-12
end

@testset "Dimension contracts" begin
    problem = MGH26(nvar=6)
    @test problem.nvar == 6
    @test problem.nobj == 6
    @test_throws MethodError MGH26(nvar=6, nobj=6)
    @test_throws ArgumentError MGH26(nvar=0)

    for m in (4, 5, 8)
        problem = MGH16(nobj=m)
        @test problem.nvar == 4
        @test problem.nobj == m
        @test size(eval_jacobian(problem, zeros(4))) == (m, 4)
    end
    @test_throws ArgumentError MGH16(nobj=3)

    for (n, m) in ((2, 2), (4, 3), (10, 4), (3, 7))
        problem = MGH33(nvar = n, nobj = m)
        @test problem.nvar == n
        @test problem.nobj == m
        @test length(problem.bounds[1]) == n
        @test size(eval_jacobian(problem, zeros(n))) == (m, n)
    end
    @test_throws ArgumentError MGH33(nvar=1)
    @test_throws ArgumentError MGH33(nobj=1)
end
