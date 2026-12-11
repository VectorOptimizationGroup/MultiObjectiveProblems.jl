# Tests specific to the DTLZ family (`src/problems/dtlz2005.jl`).

using Test
using MultiObjectiveProblems

# Deb et al. (2005), Eqs. (6.18)-(6.22), and the authors' reference
# implementation for DTLZ5.
@testset "Reference values" begin
    @test eval_f(DTLZ1(k = 3, nobj = 4), [0.6, 0.35, 0.7, 0.2, 0.9, 0.45]) ≈
          [16.629375, 7.126875, 44.11875, 45.25] rtol = 1e-12
    @test eval_f(DTLZ2(k = 3, nobj = 4), [0.6, 0.35, 0.7, 0.2, 0.9, 0.45]) ≈
          [
              0.28497644948251, 0.55929777357594, 0.38466398073173, 1.0132937854546,
          ] rtol = 1e-12
    @test eval_f(DTLZ3(k = 3, nobj = 4), [0.6, 0.35, 0.7, 0.2, 0.9, 0.45]) ≈
          [
              51.477781792749, 101.03083534655, 69.485210092259, 183.04009497733,
          ] rtol = 1e-12
    @test eval_f(DTLZ4(k = 3, nobj = 4, alpha = 2.0), [
        0.6, 0.35, 0.7, 0.2, 0.9, 0.45,
    ]) ≈
          [
              0.74541721445916, 0.72235953474773, 0.20223740091445, 0.67112306071119,
          ] rtol = 1e-12
    @test eval_f(DTLZ4(k = 3, nobj = 4), [0.99, 0.995, 0.98, 0.2, 0.9, 0.45]) ≈
          [
              0.59690595246674, 0.12617695599438, 0.85593425031841, 0.68111340378649,
          ] rtol = 1e-12
    @test eval_f(DTLZ5(k = 3, nobj = 4), [0.6, 0.35, 0.7, 0.2, 0.9, 0.45]) ≈
          [
              0.36001390663363, 0.40876881561436, 0.495267601172, 1.0132937854546,
          ] rtol = 1e-12
end

@testset "Dimension contracts" begin
    for constructor in (DTLZ1, DTLZ2, DTLZ3, DTLZ4, DTLZ5)
        problem = constructor(k=4, nobj=5)
        @test problem.nvar == 8
        @test problem.nobj == 5
        k_error = try
            constructor(k=0)
            nothing
        catch error
            error
        end
        @test k_error isa ArgumentError
        @test occursin("k must be at least 1", sprint(showerror, k_error))
        @test_throws ArgumentError constructor(nobj=1)
    end

    dtlz4_default = DTLZ4()
    dtlz4_explicit = DTLZ4(k=10, nobj=3, alpha=100.0)
    x = fill(0.75, dtlz4_default.nvar)
    @test eval_f(dtlz4_default, x) == eval_f(dtlz4_explicit, x)
end

# DEC-022, R5: in DTLZ4, x[a]^alpha makes some derivatives undefined at the face
# x[a] = 0. Row i has cos(π x[a]^α/2) for a ≤ nobj - i and sin(π x[a]^α/2) for
# a = nobj - i + 1. At x[a] = 0, the Jacobian row diverges for α < 1/2
# (cosine) or α < 1 (sine); the Hessian row for α ∈ (0, 1) \ {1/2} (cosine)
# or α ∈ (0, 2) \ {1} (sine). The other values at the face are limits of
# 0·∞ products, evaluated without NaN (R3).
@testset "DTLZ4 Jacobian and Hessian domain" begin
    # nobj = 3, x[2] = 0: cosine factor of row 1, sine factor of row 2;
    # row 3 depends on x[1] only.
    face = [0.5, 0.0, 0.5, 0.5]
    rowthrows(f, prob, x, i) = try
        f(prob, x, i)
        false
    catch exception
        exception isa DomainError || rethrow()
        true
    end

    for (alpha, jacobian_rows, hessian_rows) in (
        (0.3, [1, 2], [1, 2]),
        (0.5, [2], [2]),
        (0.75, [2], [1, 2]),
        (1.0, Int[], Int[]),
        (1.5, Int[], [2]),
        (2.0, Int[], Int[]),
        (100.0, Int[], Int[]),
    )
        prob = DTLZ4(k = 2, nobj = 3, alpha = alpha)
        @test all(isfinite, eval_f(prob, face))
        for i in 1:3
            @test rowthrows(eval_jacobian_row, prob, face, i) == (i in jacobian_rows)
            @test rowthrows(eval_hessian_row, prob, face, i) == (i in hessian_rows)
            i in jacobian_rows || @test all(isfinite, eval_jacobian_row(prob, face, i))
            i in hessian_rows || @test all(isfinite, eval_hessian_row(prob, face, i))
        end
        if !isempty(hessian_rows)
            @test_throws DomainError eval_hessian(prob, face)
            @test_throws DomainError eval_hessian_row(prob, Float32.(face), hessian_rows[1])
            @test_throws DomainError eval_hessian_row(prob, BigFloat.(face), hessian_rows[1])
        end
        isempty(jacobian_rows) || @test_throws DomainError eval_jacobian(prob, face)

        inside = copy(face)
        inside[2] = eps(Float64)
        @test all(isfinite, eval_jacobian(prob, inside))
        @test all(H -> all(isfinite, H), eval_hessian(prob, inside))
    end

    error = try
        eval_hessian_row(DTLZ4(k = 2, nobj = 3, alpha = 0.75), face, 1)
        nothing
    catch exception
        exception
    end
    @test occursin("x[2] > 0", sprint(showerror, error))

    # Removable cases at the face: limits, not NaN. With α = 1/2,
    # ∂f₁/∂x₂ = -(1 + g) cos(π x₁^α/2) π²/8 and ∂²f₁/∂x₂² = (1 + g) cos(π x₁^α/2) π⁴/192.
    prob = DTLZ4(k = 2, nobj = 3, alpha = 0.5)
    c1 = (1 + 0.0) * cos(sqrt(0.5) * π / 2)
    @test eval_jacobian_row(prob, face, 1)[2] ≈ -c1 * π^2 / 8 rtol = 1e-14
    @test eval_hessian_row(prob, face, 1)[2, 2] ≈ c1 * π^4 / 192 rtol = 1e-14
end
