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

# `SLC1` is an alias: it builds `SLCDT1`, with the same `lambda`.
@testset "SLC1 alias of SLCDT1" begin
    x = [0.3, -0.45]
    for lambda in (0.85, 0.0, 2.0)
        alias = lambda == 0.85 ? SLC1() : SLC1(lambda = lambda)
        prob = SLCDT1(lambda = lambda)
        @test alias.name == "SLCDT1"
        @test alias.bounds == prob.bounds
        @test eval_f(alias, x) == eval_f(prob, x)
        @test eval_jacobian(alias, x) == eval_jacobian(prob, x)
        @test eval_hessian(alias, x) == eval_hessian(prob, x)
    end
    @test !haskey(META, "SLC1")
end
