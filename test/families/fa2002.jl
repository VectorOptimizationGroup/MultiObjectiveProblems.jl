# Tests specific to the FA family (`src/problems/fa2002.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(FA1(), [0.3, 0.8, 0.15]) ≈
          [0.71184365950044, 0.66804656142543, 0.053858757590603] rtol = 1e-12
end

@testset "FA1 Jacobian domain" begin
    prob = FA1()
    boundary = [0.0, 0.5, 0.5]

    @test eval_f(prob, boundary) == [0.0, 1.5, 1.5]
    @test eval_jacobian_row(prob, boundary, 1) ≈ [4 / (1 - exp(-4)), 0.0, 0.0]

    for row in (2, 3)
        error = try
            eval_jacobian_row(prob, boundary, row)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("x₁ > 0", sprint(showerror, error))
    end

    @test_throws DomainError eval_jacobian(prob, boundary)
    @test all(isfinite, eval_jacobian(prob, [eps(Float64), 0.5, 0.5]))
end

@testset "FA1 Hessian domain" begin
    prob = FA1()
    boundary = [0.0, 0.5, 0.5]

    @test eval_f(prob, boundary) == [0.0, 1.5, 1.5]
    H1 = eval_hessian_row(prob, boundary, 1)
    @test H1[1, 1] ≈ -16 / (1 - exp(-4))
    @test count(!iszero, H1) == 1

    for row in (2, 3)
        error = try
            eval_hessian_row(prob, boundary, row)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("x₁ > 0", sprint(showerror, error))
    end

    @test_throws DomainError eval_hessian(prob, boundary)
    @test all(all(isfinite, H) for H in eval_hessian(prob, [eps(Float64), 0.5, 0.5]))

    # Subnormal distance to x₁ = 0: H[1, 1] overflows, as its true value does
    # (about 1e484 for f₂ and 1e613 for f₃); the other entries are finite, and
    # the mixed entry keeps full precision (BigFloat reference of the same formula).
    x = [nextfloat(0.0), 0.5, 0.5]
    for (row, j, reference) in ((2, 2, -1.8537284279963313e161), (3, 3, -9.402341136076489e289))
        H = eval_hessian_row(prob, x, row)
        @test !any(isnan, H)
        @test H[1, 1] == Inf
        @test H[1, j] == H[j, 1]
        @test H[1, j] ≈ reference rtol = 1e-14
        @test isfinite(H[j, j]) && H[j, j] > 0
    end

    # Float32: at x₁ = 20 nextfloat(0f0) the true H[1, 3] of f₃ (about -1.6e38)
    # is finite although E^p / E exceeds floatmax(Float32).
    H = eval_hessian_row(prob, Float32[20 * nextfloat(0.0f0), 0.5, 0.5], 3)
    @test !any(isnan, H)
    @test isfinite(H[1, 3])
    @test H[1, 3] ≈ -1.566165f38 rtol = 1.0f-5
end
