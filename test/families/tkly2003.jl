# Tests specific to the TKLY family (`src/problems/tkly2003.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(TKLY1(), [0.45, 0.12, 0.8, 0.33]) ≈
          [0.45, 10.421017222809] rtol = 1e-12
end

# The generic Hessian check uses one sampled point for n > 2, which almost never
# reaches the narrow Gaussian of A (width 0.004 around 0.1): check there too.
@testset "TKLY Hessian spot checks" begin
    prob = TKLY1()
    for x in ([0.5, 0.1028, 0.5, 0.3], [0.3, 0.6, 0.0975, 0.104]), i in 1:prob.nobj
        H = eval_hessian_row(prob, x, i)
        ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), H, x)
        @test ok
    end
end
