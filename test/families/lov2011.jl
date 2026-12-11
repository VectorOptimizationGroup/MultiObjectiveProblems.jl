# Tests specific to the Lov family (`src/problems/lov2011.jl`).

using Test
using MultiObjectiveProblems

# Lovison (2011), Eqs. (4.1)-(4.6); Examples 1-5 are maximized there, so negated here.
@testset "Reference values" begin
    @test eval_f(Lov1(), [1.3, -2.2]) ≈
          [6.5177, 25.6138] rtol = 1e-12
    @test eval_f(Lov2(), [0.3, -0.45]) ≈
          [-0.45, 0.36692307692308] rtol = 1e-12
    @test eval_f(Lov3(), [0.65, -0.3]) ≈
          [0.5125, 28.6225] rtol = 1e-12
    @test eval_f(Lov4(), [1.3, -0.2]) ≈
          [4.0844915295564, 22.18] rtol = 1e-12
    @test eval_f(Lov5(), [0.3, -0.45, 0.6]) ≈
          [-1.1738933916697, -0.74962932295776] rtol = 1e-12
    @test eval_f(Lov6(), [0.27, 0.1, -0.05, 0.12, -0.15, 0.03]) ≈
          [0.27, 0.3122501692481] rtol = 1e-12
end

# Terms the generic Hessian check misses: the e₂ terms of Lov4 and the first
# Gaussian of Lov5 (n = 3, one sampled point).
@testset "Lov Hessian spot checks" begin
    for (prob, x) in ((Lov4(), [1.0, 1.0]), (Lov4(), [-1.0, 0.5]),
                      (Lov5(), [0.0, 0.15, 0.0]), (Lov5(), [0.1, 0.0, 0.1]))
        for i in 1:prob.nobj
            H = eval_hessian_row(prob, x, i)
            ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), H, x)
            @test ok
        end
    end
end
