using Test
using MultiObjectiveProblems

function _interior_point(@nospecialize(prob), ::Type{T}) where {T <: AbstractFloat}
    lower, upper = recommended_bounds(prob)
    return [(T(lower[i]) + T(upper[i])) / T(2) for i in 1:prob.nvar]
end

# `prob` is not specialized on in these helpers: compiling them for each problem
# type, whose closures make it large, cost ~6 s per float type for `MGH9`.
function _test_objective_and_jacobian_types(@nospecialize(prob), ::Type{T}) where {T <: AbstractFloat}
    x = _interior_point(prob, T)

    values = MultiObjectiveProblems.eval_f(prob, x)
    @test eltype(values) === T
    @test length(values) == prob.nobj

    values_buffer = Vector{T}(undef, prob.nobj)
    @test MultiObjectiveProblems.eval_f!(values_buffer, prob, x) === values_buffer
    @test eltype(values_buffer) === T
    @test length(values_buffer) == prob.nobj

    value = MultiObjectiveProblems.eval_f(prob, x, 1)
    @test typeof(value) === T

    J = MultiObjectiveProblems.eval_jacobian(prob, x)
    @test eltype(J) === T
    @test size(J) == (prob.nobj, prob.nvar)

    J_buffer = Matrix{T}(undef, prob.nobj, prob.nvar)
    @test MultiObjectiveProblems.eval_jacobian!(J_buffer, prob, x) === J_buffer
    @test eltype(J_buffer) === T
    @test size(J_buffer) == (prob.nobj, prob.nvar)

    row = MultiObjectiveProblems.eval_jacobian_row(prob, x, 1)
    @test eltype(row) === T
    @test length(row) == prob.nvar

    row_buffer = Vector{T}(undef, prob.nvar)
    @test MultiObjectiveProblems.eval_jacobian_row!(row_buffer, prob, x, 1) === row_buffer
    @test eltype(row_buffer) === T
    @test length(row_buffer) == prob.nvar
end

function _test_hessian_types(@nospecialize(prob), ::Type{T}) where {T <: AbstractFloat}
    # Off-centre interior point: a Hessian row may throw a `DomainError` at a
    # singular point that sits at the centre of the box (QV1: `0ⁿ`, DEC-022 R2).
    lower, upper = recommended_bounds(prob)
    x = [T(lower[i]) + (T(upper[i]) - T(lower[i])) * T(0.375) for i in 1:prob.nvar]

    Hs = MultiObjectiveProblems.eval_hessian(prob, x)
    @test length(Hs) == prob.nobj
    @test all(H -> eltype(H) === T, Hs)
    @test all(H -> size(H) == (prob.nvar, prob.nvar), Hs)

    H = MultiObjectiveProblems.eval_hessian_row(prob, x, 1)
    @test eltype(H) === T
    @test size(H) == (prob.nvar, prob.nvar)

    Hs_buffer = [Matrix{T}(undef, prob.nvar, prob.nvar) for _ in 1:prob.nobj]
    @test MultiObjectiveProblems.eval_hessian!(Hs_buffer, prob, x) === Hs_buffer
    @test length(Hs_buffer) == prob.nobj
    @test all(H -> eltype(H) === T, Hs_buffer)
    @test all(H -> size(H) == (prob.nvar, prob.nvar), Hs_buffer)

    H_buffer = Matrix{T}(undef, prob.nvar, prob.nvar)
    @test MultiObjectiveProblems.eval_hessian_row!(H_buffer, prob, x, 1) === H_buffer
    @test eltype(H_buffer) === T
    @test size(H_buffer) == (prob.nvar, prob.nvar)
end

@testset "Numeric Type Contract" begin
    for T in (Float32, Float64)
        @testset "input type drives output type: $(T)" begin
            _test_objective_and_jacobian_types(ZDT1(nvar = 5), T)
            _test_objective_and_jacobian_types(DTLZ2(k = 3, nobj = 4), T)

            _test_objective_and_jacobian_types(AP1(), T)
        end
    end

    # Every problem of the selected families that registers Hessians, at its
    # default dimensions.
    @testset "Hessian types: $(name)" for name in
            TestUtils.selected_problems(filter_problems(has_hessian = true))
        prob = getfield(MultiObjectiveProblems, Symbol(name))()
        for T in (Float32, Float64, BigFloat)
            _test_hessian_types(prob, T)
        end
    end
end
