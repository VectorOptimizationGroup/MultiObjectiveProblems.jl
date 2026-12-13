# Tests specific to the AP family (`src/problems/ap2014.jl`).

using Test
using MultiObjectiveProblems

# Ansary & Panda (2014), Examples 1-4.
@testset "Reference values" begin
    @test eval_f(AP1(), [0.3, -1.4]) ≈
          [66.876825, 2.6269498103805, 1.4752030257285] rtol = 1e-12
    @test eval_f(AP2(), [2.5]) ≈
          [2.25, 2.25] rtol = 1e-12
    @test eval_f(AP3(), [-0.7, 1.6]) ≈
          [2.100825, 4.1221] rtol = 1e-12
    @test eval_f(AP4(), [0.3, -1.4, 2.2]) ≈
          [29.859566666667, 8.3329168666553, 1.5646386670426] rtol = 1e-12
end

# The first objective of AP1, AP3 and AP4 is a sum of fourth powers: strictly
# convex, marked `:strictly_convex`, with a Hessian that vanishes at `x[i] = i`.
@testset "Strictly convex with a singular Hessian" begin
    for (prob, minimizer) in ((AP1(), [1.0, 2.0]), (AP3(), [1.0, 2.0]),
                              (AP4(), [1.0, 2.0, 3.0]))
        @test META[prob.name].strict_convexity[1] === :strictly_convex
        @test iszero(eval_hessian_row(prob, minimizer, 1))
        for j in 1:prob.nvar
            step = zeros(prob.nvar)
            step[j] = 0.5
            @test eval_f(prob, minimizer, 1) <
                  (eval_f(prob, minimizer .- step, 1) + eval_f(prob, minimizer .+ step, 1)) / 2
        end
    end
end
