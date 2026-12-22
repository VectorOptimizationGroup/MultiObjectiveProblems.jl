# Tests specific to the SLC family (`src/problems/slc2010.jl`).

using Test
using MultiObjectiveProblems

# Schütze, Lara, and Coello Coello (2010), Eq. (43), evaluated by hand.
@testset "SLC2 reference values" begin
    @test eval_f(SLC2(nvar = 3), [0.5, -0.5, 2.0]) == [3.3125, 11.3125]
    @test eval_f(SLC2(), zeros(10)) == [10.0, 10.0]
    @test eval_f(SLC2(), ones(10)) == [0.0, 52.0]
    @test eval_f(SLC2(), -ones(10)) == [52.0, 0.0]
end

@testset "SLC2 dimensions and bounds" begin
    prob = SLC2()
    @test (prob.nvar, prob.nobj) == (10, 2)
    @test isnothing(prob.bounds)
    @test SLC2(nvar = 2).nvar == 2
    @test SLC2(nvar = 100).nvar == 100
    @test_throws ArgumentError SLC2(nvar = 1)
    @test recommended_bounds(prob) == (fill(-100.0, 10), fill(100.0, 10))
end

# `SLC1` has the objectives of `SLCDT1` and no registered bounds.
@testset "SLC1" begin
    x = [0.3, -0.45]
    for lambda in (0.85, 0.0, 2.0)
        prob = lambda == 0.85 ? SLC1() : SLC1(lambda = lambda)
        slcdt1 = SLCDT1(lambda = lambda)
        @test prob.name == "SLC1"
        @test isnothing(prob.bounds)
        @test recommended_bounds(prob) == (fill(-5.0, 2), fill(5.0, 2))
        @test eval_f(prob, x) == eval_f(slcdt1, x)
        @test eval_jacobian(prob, x) == eval_jacobian(slcdt1, x)
        @test eval_hessian(prob, x) == eval_hessian(slcdt1, x)
    end
end
