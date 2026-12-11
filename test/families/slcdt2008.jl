# Tests specific to the SLCDT family (`src/problems/slcdt2008.jl`).

using Test
using MultiObjectiveProblems

# Schütze et al. (2008), Eqs. (17) and (18).
@testset "Reference values" begin
    @test eval_f(SLCDT1(), [0.3, -0.45]) ≈
          [1.9899091114252, 1.2399091114252] rtol = 1e-12
    @test eval_f(SLCDT1(lambda = 0.0), [0.3, -0.45]) ≈
          [1.5055937104039, 0.75559371040392] rtol = 1e-12
    @test eval_f(SLCDT2(), [0.3, -0.8, 0.15, 0.55, -0.2, 0.7, -0.45, 0.05, 0.9, -0.6]) ≈
          [11.5101, 14.1216, 11.15950625] rtol = 1e-12
end

# The generic Hessian check builds only `SLCDT1()` (`lambda = 0.85`): check the
# Hessian with other values of `lambda` too.
@testset "SLCDT1 Hessian with other lambda" begin
    x = [0.3, -0.45]
    for lambda in (0.0, -2.0, 10.0), i in 1:2
        prob = SLCDT1(lambda = lambda)
        H = eval_hessian_row(prob, x, i)
        ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), H, x)
        @test ok
    end
end
