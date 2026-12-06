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
