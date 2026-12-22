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

# f and the Jacobian use the rewrites of the Hessian (sinc, scaling by the
# largest component): accurate next to the minimizers, where
# y^2 - 10 cos(2 pi y) + 10 cancels.
@testset "QV1 near the minimizers" begin
    prob = QV1(nvar = 2)
    exact(x, c) = setprecision(BigFloat, 1024) do
        y = big.(x) .- big(c)
        s = sum(yi^2 + 20 * sinpi(yi)^2 for yi in y)
        f = (s / 2)^(big(1) / 4)
        g = [(s / 2)^(-big(3) / 4) / 8 * (2yi + 20 * big(π) * sinpi(2yi)) for yi in y]
        Float64(f), Float64.(g)
    end
    for (x, i, c) in (([1e-9, 0.0], 1, 0.0), ([1e-200, -3e-201], 1, 0.0),
                      ([1.5 + 4e-16, 1.5], 2, 1.5), ([1.5 - 1e-12, 1.5 + 2e-12], 2, 1.5))
        f, g = exact(x, c)
        @test eval_f(prob, x, i) ≈ f rtol = 1e-14
        @test eval_jacobian_row(prob, x, i) ≈ g rtol = 1e-14
    end
    @test eval_f(prob, [0.0, 0.0], 1) == 0
    @test eval_f(prob, [1.5, 1.5], 2) == 0
end

# `MMR5` shares the construction of `QV1`, so a change to it is checked here too.
@testset "MMR5 through the shared construction" begin
    x = [0.3, -1.8, 2.15, 0.55]
    qv1, mmr5 = QV1(nvar = 4), MMR5(nvar = 4)
    @test eval_f(mmr5, x) == eval_f(qv1, x)
    @test eval_jacobian(mmr5, x) == eval_jacobian(qv1, x)
    @test eval_hessian(mmr5, x) == eval_hessian(qv1, x)
    @test QV1().bounds == (fill(-5.12, 16), fill(5.12, 16))
end
