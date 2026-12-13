using Test
using Random
using MultiObjectiveProblems
using .TestUtils

const _FUNCTION_COLLECTION = Union{AbstractVector, Tuple}

function _test_function_collection(functions, expected_rows)
    @test functions isa _FUNCTION_COLLECTION
    @test length(functions) == expected_rows
    @test all(f -> f isa Function, functions)
end

function _test_derivative_collection(derivative, expected_rows)
    isnothing(derivative) && return
    _test_function_collection(derivative, expected_rows)
end

# `prob` is not specialized on: compiling these helpers for each problem type
# took two thirds of this suite's time.
function _test_problem_shape(@nospecialize(prob))
    @test prob.nvar >= 1
    @test prob.nobj >= 1
    _test_function_collection(prob.f, prob.nobj)

    if !isnothing(prob.bounds)
        @test prob.bounds isa Tuple
        @test length(prob.bounds) == 2
        lower, upper = prob.bounds
        @test length(lower) == prob.nvar
        @test length(upper) == prob.nvar
        @test all(bound -> bound isa Real, lower)
        @test all(bound -> bound isa Real, upper)
        @test all(lower .<= upper)
    end

    _test_derivative_collection(prob.jacobian, prob.nobj)
    _test_derivative_collection(prob.hessian, prob.nobj)

    @test prob.ncon == length(prob.c)
    _test_function_collection(prob.c, prob.ncon)
    @test prob.lcon isa _FUNCTION_COLLECTION
    @test prob.ucon isa _FUNCTION_COLLECTION
    @test length(prob.lcon) == prob.ncon
    @test length(prob.ucon) == prob.ncon
    @test all(bound -> bound isa Real, prob.lcon)
    @test all(bound -> bound isa Real, prob.ucon)
    @test all(prob.lcon .<= prob.ucon)
    _test_derivative_collection(prob.constraint_jacobian, prob.ncon)
    _test_derivative_collection(prob.constraint_hessian, prob.ncon)

    x = TestUtils.sample_x(prob)
    @test length(eval_f(prob, x)) == prob.nobj
    @test length(eval_c(prob, x)) == prob.ncon

    if !isnothing(prob.jacobian)
        @test size(eval_jacobian(prob, x)) == (prob.nobj, prob.nvar)
    end
    if !isnothing(prob.hessian)
        Hs = eval_hessian(prob, x)
        @test length(Hs) == prob.nobj
        @test all(H -> size(H) == (prob.nvar, prob.nvar), Hs)
    end
    if !isnothing(prob.constraint_jacobian)
        @test size(eval_constraint_jacobian(prob, x)) == (prob.ncon, prob.nvar)
    end
    if !isnothing(prob.constraint_hessian)
        Hs = eval_constraint_hessian(prob, x)
        @test length(Hs) == prob.ncon
        @test all(H -> size(H) == (prob.nvar, prob.nvar), Hs)
    end
end

function _test_default_metadata(@nospecialize(prob), meta)
    @test prob.name == meta.name
    @test prob.nvar == default_nvar(meta)
    @test prob.nobj == default_nobj(meta)
    @test meta.ncon_eq >= 0
    @test meta.ncon_ineq >= 0
    @test prob.ncon == meta.ncon_eq + meta.ncon_ineq
    @test count(i -> prob.lcon[i] == prob.ucon[i], 1:prob.ncon) == meta.ncon_eq
    @test count(i -> prob.lcon[i] != prob.ucon[i], 1:prob.ncon) == meta.ncon_ineq
    @test (!isnothing(prob.bounds)) == meta.has_bounds
    @test (!isnothing(prob.jacobian)) == meta.has_jacobian
    @test (!isnothing(prob.hessian)) == meta.has_hessian
    @test (!isnothing(prob.constraint_jacobian)) == meta.has_constraint_jacobian
    @test (!isnothing(prob.constraint_hessian)) == meta.has_constraint_hessian

    if prob.ncon == 0
        @test !meta.has_constraint_jacobian
        @test !meta.has_constraint_hessian
    end

    if !isnothing(meta.strict_convexity)
        @test length(meta.strict_convexity) == prob.nobj
        @test all(
            value -> value in (:strictly_convex, :not_strictly_convex),
            meta.strict_convexity,
        )
    end
end

# `:strictly_convex` is the mathematical property on the registered box, or on
# the whole space without bounds (see `ProblemMeta`). It does not require a
# registered or positive definite Hessian, so the check uses the definition:
# strict midpoint convexity on random pairs of the box of `recommended_bounds`,
# which is the registered box when there is one. `BigFloat` keeps the gap of the
# nearly linear AAS objectives above rounding. This is a necessary condition:
# it catches a wrong `:strictly_convex`, not a wrong `:not_strictly_convex`.
function _test_strict_convexity_marks(@nospecialize(prob), meta; pairs = 20)
    isnothing(meta.strict_convexity) && return
    lower, upper = recommended_bounds(prob)
    rng = Random.MersenneTwister(17)
    draw() = BigFloat[lower[j] + rand(rng) * (upper[j] - lower[j]) for j in 1:prob.nvar]
    for i in 1:prob.nobj
        meta.strict_convexity[i] === :strictly_convex || continue
        strict = true
        for _ in 1:pairs
            x, y = draw(), draw()
            midpoint = (x .+ y) ./ 2
            strict &= eval_f(prob, midpoint, i) < (eval_f(prob, x, i) + eval_f(prob, y, i)) / 2
        end
        @test strict
    end
end

# Problems of the families selected by `MO_FAMILIES` (all by default).
@testset "Problem definition contracts" begin
    for name in TestUtils.selected_problems()
        @testset "$name default" begin
            meta = META[name]
            @test meta.dimension isa AbstractDimensionSpec
            @test default_nvar(meta) >= 1
            @test default_nobj(meta) >= 1

            prob = getfield(MultiObjectiveProblems, Symbol(name))()
            _test_problem_shape(prob)
            _test_default_metadata(prob, meta)
            _test_strict_convexity_marks(prob, meta)
        end
    end

    for name in TestUtils.selected_problems()
        meta = META[name]
        meta.dimension isa FixedDimension && continue
        for n in TestUtils.dims()
            @testset "$name dimension=$n" begin
                _test_problem_shape(TestUtils.instantiate_with_dimension(name, n))
            end
        end
    end
end

@testset "Evaluation boundary checks" begin
    prob = AP1()
    x = zeros(prob.nvar)

    @test_throws DimensionMismatch eval_f(prob, zeros(prob.nvar - 1))
    @test_throws DimensionMismatch eval_f!(zeros(prob.nobj - 1), prob, x)
    @test_throws DimensionMismatch eval_jacobian!(zeros(prob.nobj, prob.nvar - 1), prob, x)
    @test_throws BoundsError eval_f(prob, x, 0)
    @test_throws BoundsError eval_f(prob, x, prob.nobj + 1)

    unconstrained = ZDT1()
    xu = fill(0.5, unconstrained.nvar)
    @test_throws BoundsError eval_c(unconstrained, xu, 1)
    @test_throws ErrorException eval_constraint_jacobian(unconstrained, xu)
    @test_throws ErrorException eval_constraint_hessian(unconstrained, xu)
end
