# Tests specific to the DGO family (`src/problems/dgo2000.jl`).

using Test
using MultiObjectiveProblems

# Dumitrescu, Grosan & Oltean (2000), Examples 1-3.
@testset "Reference values" begin
    @test eval_f(DGO0(), [1.3]) ≈
          [1.69, 0.49] rtol = 1e-12
    @test eval_f(DGO1(), [2.6]) ≈
          [0.51550137182146, -0.15774569414325] rtol = 1e-12
    @test eval_f(DGO2(), [-4.5]) ≈
          [20.25, 1.2057713659401] rtol = 1e-12
end

# DEC-022, R5: the second objective of DGO2 is not differentiable at the bounds
# x₁ = ±9, where f₂' = x₁ / √(81 - x₁²) and f₂'' = 81 / (81 - x₁²)^(3/2) diverge.
@testset "DGO Jacobian domain" begin
    prob = DGO2()
    for (boundary, inside) in ((9.0, prevfloat(9.0)), (-9.0, nextfloat(-9.0)))
        x = [boundary]

        @test eval_f(prob, x) == [81.0, 9.0]
        @test eval_jacobian_row(prob, x, 1) == [2 * boundary]

        error = try
            eval_jacobian_row(prob, x, 2)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("|x₁| < 9", sprint(showerror, error))

        @test_throws DomainError eval_jacobian(prob, x)
        @test_throws DomainError eval_jacobian_row(prob, Float32[boundary], 2)
        @test_throws DomainError eval_jacobian_row(prob, BigFloat[boundary], 2)

        @test all(isfinite, eval_jacobian(prob, [inside]))
    end
end

@testset "DGO Hessian domain" begin
    prob = DGO2()
    for (boundary, inside) in ((9.0, prevfloat(9.0)), (-9.0, nextfloat(-9.0)))
        x = [boundary]

        @test all(isfinite, eval_f(prob, x))
        @test eval_hessian_row(prob, x, 1) == fill(2.0, 1, 1)

        error = try
            eval_hessian_row(prob, x, 2)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("|x₁| < 9", sprint(showerror, error))

        @test_throws DomainError eval_hessian(prob, x)
        @test_throws DomainError eval_hessian_row(prob, Float32[boundary], 2)
        @test_throws DomainError eval_hessian_row(prob, BigFloat[boundary], 2)

        # One ulp inside: 81 - x₁² is evaluated as (9 - x₁)(9 + x₁), so the
        # large value 81 / (81 - x₁²)^(3/2) ≈ 1.4e22 keeps its accuracy.
        H = eval_hessian_row(prob, [inside], 2)[1, 1]
        exact = eval_hessian_row(prob, BigFloat[inside], 2)[1, 1]
        @test isfinite(H)
        @test isapprox(H, exact; rtol = 1e-14)
    end
end

# 81 - x₁² is computed as (9 - x₁)(9 + x₁): no cancellation next to the bounds.
@testset "DGO2 Jacobian near the bounds" begin
    for x1 in (prevfloat(9.0), nextfloat(-9.0), 9.0 - 1e-10, 9.0 - 1e-5)
        exact = setprecision(BigFloat, 256) do
            Float64(big(x1) / sqrt(big(81) - big(x1)^2))
        end
        @test eval_jacobian_row(DGO2(), [x1], 2)[1] ≈ exact rtol = 1e-14
    end
end
