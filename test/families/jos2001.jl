# Tests specific to the JOS family (`src/problems/jos2001.jl`).

using Test
using MultiObjectiveProblems

# Jin, Olhofer & Sendhoff (2001), F1 and F4, Eqs. (9)-(10) and (17)-(19).
@testset "Reference values" begin
    @test eval_f(JOS1(nvar = 4), [0.3, 0.8, 0.15, 0.55]) ≈
          [0.26375, 2.46375] rtol = 1e-12
    @test eval_f(JOS4(nvar = 4), [0.3, 0.8, 0.15, 0.55]) ≈
          [0.3, 2.8419675078025] rtol = 1e-12
end

@testset "Dimension contracts" begin
    problem = JOS1(nvar=6)
    @test problem.nvar == 6
    @test_throws ArgumentError JOS1(nvar=0)

    jos4 = JOS4(nvar = 6)
    @test jos4.nvar == 6
    @test_throws ArgumentError JOS4(nvar = 1)

    @test JOS1().nvar == 50
    @test JOS1().bounds == (zeros(50), ones(50))
    @test JOS4().nvar == 50
    @test JOS4().bounds == (zeros(50), ones(50))
end

@testset "JOS4 Jacobian domain" begin
    prob = JOS4(nvar = 3)
    boundary = [0.0, 0.5, 0.5]

    @test eval_f(prob, boundary) == [0.0, 5.5]
    @test eval_jacobian_row(prob, boundary, 1) == [1.0, 0.0, 0.0]

    error = try
        eval_jacobian_row(prob, boundary, 2)
        nothing
    catch exception
        exception
    end
    @test error isa DomainError
    @test occursin("x₁ > 0", sprint(showerror, error))

    @test_throws DomainError eval_jacobian(prob, boundary)
    @test all(isfinite, eval_jacobian(prob, [eps(Float64), 0.5, 0.5]))
end

@testset "JOS4 Hessian domain" begin
    prob = JOS4(nvar = 3)
    boundary = [0.0, 0.5, 0.5]

    @test eval_f(prob, boundary) == [0.0, 5.5]
    @test eval_hessian_row(prob, boundary, 1) == zeros(3, 3)

    error = try
        eval_hessian_row(prob, boundary, 2)
        nothing
    catch exception
        exception
    end
    @test error isa DomainError
    @test occursin("x₁ > 0", sprint(showerror, error))

    @test_throws DomainError eval_hessian(prob, boundary)
    @test all(all(isfinite, H) for H in eval_hessian(prob, [eps(Float64), 0.5, 0.5]))

    # At a subnormal x₁ only H₁₁ overflows (its true value exceeds floatmax);
    # the other entries stay finite, and none is NaN.
    H = eval_hessian_row(prob, [nextfloat(0.0), 0.5, 0.5], 2)
    @test H[1, 1] == Inf
    @test !any(isnan, H)
    @test all(isfinite, H[2:end, :])
end
