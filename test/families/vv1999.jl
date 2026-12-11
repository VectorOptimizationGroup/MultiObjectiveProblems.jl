# Tests specific to the VV family (`src/problems/vv1999.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table VIII; MOP3 is maximized there, so negated here.
@testset "Reference values" begin
    @test eval_f(MOP2(nvar = 4), [0.3, -0.2, 0.6, 0.1]) ≈
          [0.50341469620859, 0.8997411562772] rtol = 1e-12
    @test eval_f(MOP3(), [1.3, -2.2]) ≈
          [10.099151742457, 19.93] rtol = 1e-12
    @test eval_f(MOP5(), [1.3, -2.2]) ≈
          [3.5093164256785, 34.66125, 0.13119721839923] rtol = 1e-12
    @test eval_f(MOP6(), [0.35, 0.62]) ≈
          [0.35, 6.9772612728087] rtol = 1e-12
    @test eval_f(MOP7(), [13.5, -27.0]) ≈
          [121.125, 175.84375, 264.85613445378] rtol = 1e-12
end

# Points the generic Hessian check misses: the `exp(-r)` terms of MOP5 f3 need a
# small `r`, and MOP2 is barely checked at the sampled point (FEAT-003).
@testset "MOP Hessian spot checks" begin
    for (prob, x) in ((MOP5(), [1.3, -2.2]), (MOP5(), [0.4, 0.3]),
                      (MOP2(nvar = 4), [0.3, -0.2, 0.6, 0.1]),
                      (MOP2(nvar = 3), [0.1, 0.25, -0.3]))
        for i in 1:prob.nobj
            H = eval_hessian_row(prob, x, i)
            ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), H, x)
            @test ok
        end
    end
end
