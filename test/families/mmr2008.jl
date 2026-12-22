# Tests specific to the MMR family (`src/problems/mmr2008.jl`).

using Test
using MultiObjectiveProblems

# Miglierina, Molho & Recchioni (2008), Tests 1-4, Eqs. (55)-(56), (60), (65).
@testset "Reference values" begin
    @test eval_f(MMR1(), [0.45, 0.23]) ≈
          [0.45, 2.4226737723603] rtol = 1e-12
    @test eval_f(MMR2(), [0.35, 0.62]) ≈
          [0.35, 6.9772612728087] rtol = 1e-12
    @test eval_f(MMR3(), [0.3, -0.45]) ≈
          [0.027, -0.421875] rtol = 1e-12
    @test eval_f(MMR4(), [1.3, 2.2, 0.7]) ≈
          [-8.8, -2.4] rtol = 1e-12
end

# Test 5: objectives of `QV1`, n = 100, box [-5, 5]^n.
@testset "MMR5" begin
    prob = MMR5()
    @test (prob.name, prob.nvar, prob.nobj) == ("MMR5", 100, 2)
    @test prob.bounds == (fill(-5.0, 100), fill(5.0, 100))
    @test recommended_bounds("MMR5") == prob.bounds
    @test eval_f(MMR5(nvar = 4), [0.3, -1.8, 2.15, 0.55]) ≈
          [1.8978030213561, 1.8805110463146] rtol = 1e-12
    @test_throws ArgumentError MMR5(nvar = 0)
    error = try
        eval_jacobian_row(MMR5(nvar = 3), zeros(3), 1)
    catch exception
        exception
    end
    @test error isa DomainError
    @test occursin("MMR5 Jacobian row 1", sprint(showerror, error))
end

# `MMR2` is `MOP6` with its default `q = 4`.
@testset "MMR2 and MOP6" begin
    @test META["MMR2"].same_as == "MOP6"
    @test MMR2().bounds == MOP6().bounds
    for x in ([0.35, 0.62], [0.9, 0.05], [0.0, 1.0])
        @test eval_f(MMR2(), x) ≈ eval_f(MOP6(), x) rtol = 1e-14
        @test eval_jacobian(MMR2(), x) ≈ eval_jacobian(MOP6(), x) rtol = 1e-13
        @test all(eval_hessian(MMR2(), x) .≈ eval_hessian(MOP6(), x))
    end
end
