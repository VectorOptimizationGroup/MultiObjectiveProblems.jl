# Tests specific to the LE family (`src/problems/le1997.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(LE1(), [1.3, -2.2]) ≈
          [1.2643407851746, 1.6781017752406] rtol = 1e-12
end

@testset "LE1 bounds and Jacobian domain" begin
    prob = LE1()
    origin = [0.0, 0.0]
    second_center = [0.5, 0.5]

    @test prob.bounds == (fill(-5.0, 2), fill(10.0, 2))
    @test eval_f(prob, origin) ≈ [0.0, 0.5^0.25]
    @test eval_f(prob, second_center) ≈ [0.5^0.125, 0.0]

    first_error = try
        eval_jacobian_row(prob, origin, 1)
        nothing
    catch exception
        exception
    end
    @test first_error isa DomainError
    @test occursin("(0, 0)", sprint(showerror, first_error))
    @test all(isfinite, eval_jacobian_row(prob, origin, 2))
    @test_throws DomainError eval_jacobian(prob, origin)

    second_error = try
        eval_jacobian_row(prob, second_center, 2)
        nothing
    catch exception
        exception
    end
    @test second_error isa DomainError
    @test occursin("(0.5, 0.5)", sprint(showerror, second_error))
    @test all(isfinite, eval_jacobian_row(prob, second_center, 1))
    @test_throws DomainError eval_jacobian(prob, second_center)

    @test all(isfinite, eval_jacobian(prob, [0.25, 0.25]))
end

@testset "LE1 Hessian domain" begin
    prob = LE1()
    origin = [0.0, 0.0]
    second_center = [0.5, 0.5]

    @test eval_f(prob, origin) ≈ [0.0, 0.5^0.25]
    @test eval_f(prob, second_center) ≈ [0.5^0.125, 0.0]

    first_error = try
        eval_hessian_row(prob, origin, 1)
        nothing
    catch exception
        exception
    end
    @test first_error isa DomainError
    @test occursin("(0, 0)", sprint(showerror, first_error))
    @test_throws DomainError eval_hessian_row(prob, [-0.0, 0.0], 1)
    @test all(isfinite, eval_hessian_row(prob, origin, 2))
    @test_throws DomainError eval_hessian(prob, origin)
    @test all(isfinite, eval_hessian_row(prob, [eps(Float64), 0.0], 1))

    second_error = try
        eval_hessian_row(prob, second_center, 2)
        nothing
    catch exception
        exception
    end
    @test second_error isa DomainError
    @test occursin("(0.5, 0.5)", sprint(showerror, second_error))
    @test all(isfinite, eval_hessian_row(prob, second_center, 1))
    @test_throws DomainError eval_hessian(prob, second_center)
    @test all(isfinite, eval_hessian_row(prob, [0.5 + eps(0.5), 0.5], 2))

    # Near the origin the squares of x underflow; the Hessian of f₁ is formed
    # from x scaled by its largest component, so it stays finite and accurate
    # where its true value is (H₁₁ = -0.1875 x₁^(-1.75), H₂₂ = 0.25 x₁^(-1.75)
    # on the x₁ axis), and an exactly zero entry stays zero.
    H = eval_hessian_row(prob, [1e-170, 0.0], 1)
    @test H[1, 1] ≈ Float64(-0.1875 * big(1e-170)^(-1.75)) rtol = 1e-14
    @test H[2, 2] ≈ Float64(0.25 * big(1e-170)^(-1.75)) rtol = 1e-14
    @test H[1, 2] == H[2, 1] == 0

    # At a subnormal distance the diagonal overflows, as its true value does
    # (about 1e565); the off-diagonal entry is zero, not NaN.
    H = eval_hessian_row(prob, [nextfloat(0.0), 0.0], 1)
    @test !any(isnan, H)
    @test H[1, 1] == -Inf && H[2, 2] == Inf
    @test H[1, 2] == H[2, 1] == 0

    # Float32: at x₁ = 1e-20 the true H₁₁ (about -1.9e34) is finite.
    H = eval_hessian_row(prob, Float32[1.0f-20, 0], 1)
    @test all(isfinite, H)
    @test H[1, 1] ≈ Float32(-0.1875 * big(1.0f-20)^(-1.75)) rtol = 1.0f-5
end

# The Jacobian scales y by max(|y₁|, |y₂|), as the Hessian does: finite and
# accurate next to the singular points, where y₁² + y₂² underflows.
@testset "LE1 Jacobian near the singular points" begin
    prob = LE1()
    exact(y, a) = setprecision(BigFloat, 1024) do
        b = big.(y)
        Float64.(2 * big(a) * (b[1]^2 + b[2]^2)^(big(a) - 1) .* b)
    end
    for y in ([1e-170, 0.0], [1e-170, 1e-171], [-3e-200, 2e-200], [5e-324, 0.0])
        @test eval_jacobian_row(prob, y, 1) ≈ exact(y, 1 / 8) rtol = 1e-14
    end
    for x in ([nextfloat(0.5), 0.5], [prevfloat(0.5), nextfloat(0.5)], [0.5 + 1e-15, 0.5])
        @test eval_jacobian_row(prob, x, 2) ≈ exact(x .- 0.5, 1 / 4) rtol = 1e-14
    end
    @test all(isfinite, eval_jacobian_row(prob, Float32[1f-30, 0], 1))
end
