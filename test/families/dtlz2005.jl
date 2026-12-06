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
