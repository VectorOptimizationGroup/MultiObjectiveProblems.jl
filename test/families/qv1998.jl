# Tests specific to the QV family (`src/problems/qv1998.jl`).

using Test
using MultiObjectiveProblems

# Huband et al. (2006), Table XVI.
@testset "Reference values" begin
    @test eval_f(QV1(nvar = 4), [0.3, -1.8, 2.15, 0.55]) ≈
          [1.8978030213561, 1.8805110463146] rtol = 1e-12
end

@testset "QV1 Jacobian domain" begin
    prob = QV1(nvar = 3)
    first_center = zeros(3)
    second_center = fill(1.5, 3)

    @test eval_f(prob, first_center)[1] == 0.0
    @test all(isfinite, eval_jacobian_row(prob, first_center, 2))

    first_error = try
        eval_jacobian_row(prob, first_center, 1)
        nothing
    catch exception
        exception
    end
    @test first_error isa DomainError
    @test occursin("first objective minimizer", sprint(showerror, first_error))
    @test_throws DomainError eval_jacobian(prob, first_center)

    @test eval_f(prob, second_center)[2] == 0.0
    @test all(isfinite, eval_jacobian_row(prob, second_center, 1))

    second_error = try
        eval_jacobian_row(prob, second_center, 2)
        nothing
    catch exception
        exception
    end
    @test second_error isa DomainError
    @test occursin("second objective minimizer", sprint(showerror, second_error))
    @test_throws DomainError eval_jacobian(prob, second_center)

    @test all(isfinite, eval_jacobian(prob, fill(0.75, 3)))
end

@testset "QV1 Hessian domain" begin
    prob = QV1(nvar = 3)
    first_center = zeros(3)
    second_center = fill(1.5, 3)

    @test eval_f(prob, first_center)[1] == 0.0
    @test all(isfinite, eval_hessian_row(prob, first_center, 2))

    first_error = try
        eval_hessian_row(prob, first_center, 1)
        nothing
    catch exception
        exception
    end
    @test first_error isa DomainError
    @test occursin("Hessian row 1", sprint(showerror, first_error))
    @test_throws DomainError eval_hessian_row(prob, [-0.0, 0.0, -0.0], 1)
    @test_throws DomainError eval_hessian(prob, first_center)
    @test all(isfinite, eval_hessian_row(prob, [eps(), 0.0, 0.0], 1))

    @test eval_f(prob, second_center)[2] == 0.0
    @test all(isfinite, eval_hessian_row(prob, second_center, 1))

    second_error = try
        eval_hessian_row(prob, second_center, 2)
        nothing
    catch exception
        exception
    end
    @test second_error isa DomainError
    @test occursin("Hessian row 2", sprint(showerror, second_error))
    @test_throws DomainError eval_hessian(prob, second_center)
    @test all(isfinite, eval_hessian_row(prob, [1.5 + eps(1.5), 1.5, 1.5], 2))

    # Near the singular points the Hessian matches its BigFloat value: no
    # cancellation in 10 - 10 cos(2 pi y) and no underflow of y^2.
    for (x, i) in (([1e-9, 0.0, 0.0], 1), ([1e-170, -1e-171, 0.0], 1),
                   ([1.5 + 1e-9, 1.5, 1.5], 2))
        H = eval_hessian_row(prob, x, i)
        @test all(isfinite, H)
        @test H ≈ Float64.(eval_hessian_row(prob, big.(x), i)) rtol = 1e-13
    end

    # One subnormal coordinate: the diagonal overflows (true values about
    # 1e485, with signs -, +, +); the zero entries stay zero (no NaN).
    H = eval_hessian_row(prob, [nextfloat(0.0), 0.0, 0.0], 1)
    @test !any(isnan, H)
    @test H[1, 1] == -Inf && H[2, 2] == Inf && H[3, 3] == Inf
    @test all(iszero, (H[1, 2], H[1, 3], H[2, 3]))

    x32 = Float32[1f-20, 0, 0]
    H32 = eval_hessian_row(prob, x32, 1)
    @test eltype(H32) == Float32
    @test all(isfinite, H32)
    @test H32 ≈ Float32.(eval_hessian_row(prob, big.(x32), 1)) rtol = 1e-5
end
