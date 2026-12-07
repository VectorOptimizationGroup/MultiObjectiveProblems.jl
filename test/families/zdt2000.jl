# Tests specific to the ZDT family (`src/problems/zdt2000.jl`).

using Test
using MultiObjectiveProblems

# Zitzler, Deb & Thiele (2000), Eqs. (7)-(12).
@testset "Reference values" begin
    @test eval_f(ZDT1(nvar = 4), [0.3, 0.8, 0.15, 0.55]) ≈
          [0.3, 4.2154767421335] rtol = 1e-12
    @test eval_f(ZDT2(nvar = 4), [0.3, 0.8, 0.15, 0.55]) ≈
          [0.3, 5.4836363636364] rtol = 1e-12
    @test eval_f(ZDT3(nvar = 4), [0.35, 0.8, 0.15, 0.55]) ≈
          [0.35, 4.4625563074488] rtol = 1e-12
    @test eval_f(ZDT4(nvar = 4), [0.3, -1.2, 2.5, 0.7]) ≈
          [0.3, 41.671423791103] rtol = 1e-12
    @test eval_f(ZDT6(nvar = 4), [0.3, 0.8, 0.15, 0.55]) ≈
          [0.98757893788823, 8.4542366859349] rtol = 1e-12
end

@testset "ZDT Jacobian domain" begin
    for (constructor, n) in ((ZDT1, 4), (ZDT3, 4), (ZDT4, 4))
        prob = constructor(nvar=n)
        boundary = fill(0.5, n)
        boundary[1] = 0.0

        @test all(isfinite, eval_f(prob, boundary))
        @test eval_jacobian_row(prob, boundary, 1) == [1.0; zeros(n - 1)]

        error = try
            eval_jacobian_row(prob, boundary, 2)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("x₁ > 0", sprint(showerror, error))

        @test_throws DomainError eval_jacobian(prob, boundary)

        interior = copy(boundary)
        interior[1] = eps(Float64)
        @test all(isfinite, eval_jacobian(prob, interior))
    end

    prob = ZDT6(nvar = 4)
    boundary = zeros(4)
    boundary[1] = 0.5

    @test all(isfinite, eval_f(prob, boundary))
    @test all(isfinite, eval_jacobian_row(prob, boundary, 1))

    error = try
        eval_jacobian_row(prob, boundary, 2)
        nothing
    catch exception
        exception
    end
    @test error isa DomainError
    @test occursin("x₂ + ⋯ + xₙ > 0", sprint(showerror, error))

    @test_throws DomainError eval_jacobian(prob, boundary)

    interior = copy(boundary)
    interior[2] = eps(Float64)
    @test all(isfinite, eval_jacobian(prob, interior))

    # Subnormal distances to the singular sets: the true derivatives are finite.
    for constructor in (ZDT1, ZDT3, ZDT4)
        @test all(isfinite, eval_jacobian_row(constructor(nvar = 4), [nextfloat(0.0), 0.5, 0.5, 0.5], 2))
    end
    @test all(isfinite, eval_jacobian_row(ZDT6(nvar = 4), [0.3, nextfloat(0.0), 0.0, 0.0], 2))
end

@testset "ZDT Hessian domain" begin
    for (constructor, n) in ((ZDT1, 4), (ZDT3, 4), (ZDT4, 4))
        prob = constructor(nvar=n)
        boundary = fill(0.5, n)
        boundary[1] = 0.0

        @test all(isfinite, eval_f(prob, boundary))
        @test eval_hessian_row(prob, boundary, 1) == zeros(n, n)

        error = try
            eval_hessian_row(prob, boundary, 2)
            nothing
        catch exception
            exception
        end
        @test error isa DomainError
        @test occursin("x₁ > 0", sprint(showerror, error))

        @test_throws DomainError eval_hessian(prob, boundary)

        interior = copy(boundary)
        interior[1] = eps(Float64)
        @test all(all(isfinite, H) for H in eval_hessian(prob, interior))
    end

    prob = ZDT6(nvar = 4)
    boundary = zeros(4)
    boundary[1] = 0.5

    @test all(isfinite, eval_f(prob, boundary))
    @test all(isfinite, eval_hessian_row(prob, boundary, 1))

    error = try
        eval_hessian_row(prob, boundary, 2)
        nothing
    catch exception
        exception
    end
    @test error isa DomainError
    @test occursin("x₂ + ⋯ + xₙ > 0", sprint(showerror, error))

    @test_throws DomainError eval_hessian(prob, boundary)

    interior = copy(boundary)
    interior[2] = eps(Float64)
    @test all(all(isfinite, H) for H in eval_hessian(prob, interior))

    # Subnormal distances to the singular sets: the entries whose true value
    # is finite stay finite, and none is NaN.
    for constructor in (ZDT1, ZDT3, ZDT4)
        H = eval_hessian_row(constructor(nvar = 4), [nextfloat(0.0), 0.5, 0.5, 0.5], 2)
        @test !any(isnan, H)
        @test all(isfinite, H[2:end, :])
    end
    H = eval_hessian_row(ZDT6(nvar = 4), [0.0, nextfloat(0.0), 0.0, 0.0], 2)
    @test !any(isnan, H)
    @test H[1, :] == zeros(4)

    # ZDT2 has no singular set: finite Hessian on the face x₁ = 0.
    @test all(all(isfinite, H) for H in eval_hessian(ZDT2(nvar = 4), [0.0, 0.0, 0.5, 1.0]))
end
