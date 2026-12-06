# Tests specific to the PNR family (`src/problems/pnr2006.jl`).

using Test
using MultiObjectiveProblems

@testset "PNR source conventions" begin
    pnr = PNR()
    @test isnothing(pnr.bounds)
    @test eval_f(pnr, [0.0, 0.0]) ≈ [20.0, 0.0]
end
