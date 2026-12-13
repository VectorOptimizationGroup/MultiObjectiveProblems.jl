using Test
using LinearAlgebra
using FiniteDiff
using MultiObjectiveProblems
using .TestUtils

# Fractions of the box at which the grid is placed: 1/(3+φ), 1 - 1/√3 and e - 2.
# They are irrational, and each lies at least 0.028/d from every fraction k/d
# with d ≤ 20. Quartiles and the centre are avoided on purpose: special points
# fall there (zeros of sin and cos over a period-sized box; x = 0 on symmetric
# boxes and |x| = 1 on [-2, 2], where x² = x⁴ = |x|), and a wrong Hessian term
# that vanishes there at every grid point passes. No two levels sum to 1, so
# x₁ + x₂ = 0 never occurs on a symmetric box.
const GRID_LEVELS = (1 / (3 + Base.MathConstants.golden), 1 - 1 / sqrt(3), ℯ - 2)

# A 3ⁿ grid at `GRID_LEVELS` of the box from `recommended_bounds` when n ≤ 2;
# one sampled point otherwise.
function grid_points(prob::MultiObjectiveProblem)
    prob.nvar <= 2 || return [TestUtils.sample_x(prob)]
    l, u = recommended_bounds(prob)
    levels = [[Float64(l[i]) + t * (Float64(u[i]) - Float64(l[i])) for t in GRID_LEVELS]
              for i in 1:prob.nvar]
    return [collect(p) for p in Iterators.product(levels...)]
end

# This check is light: it catches regressions. The heavy verification (every
# objective, every allowed dimension, faces, vertices and singular sets) was
# done outside the repository (see docs/src/guides/derivatives.md). Its cost is bounded by a general rule, not
# by problem: the extended-precision difference takes O(nvar²) objective
# evaluations in `BigFloat` per objective, so it is computed for every objective
# when `nobj <= 3`, and otherwise for the first, the middle and the last.
fd_objectives(nobj) = nobj <= 3 ? (1:nobj) : unique((1, cld(nobj, 2), nobj))

# Checks one objective Hessian at `x`: the buffer is pre-filled with `NaN`, so an
# entry the closure never writes is caught, and the result must be exactly
# symmetric; with `fd`, it must also agree with the extended-precision central
# difference. `prob` is not specialized on: compiling this function for each
# problem type would dominate the run time.
function check_hessian_row(@nospecialize(prob), name, x, k, i; fd = true)
    Hx = fill(NaN, prob.nvar, prob.nvar)
    MultiObjectiveProblems.eval_hessian_row!(Hx, prob, x, i)
    @test !any(isnan, Hx)
    @test issymmetric(Hx)
    fd || return
    fi = y -> MultiObjectiveProblems.eval_f(prob, y, i)
    ok, relerr = TestUtils.check_hessian(fi, Hx, x)
    @info "Hessian check" name=name n=prob.nvar obj=i point=k relerr=relerr
    @test ok
end

# Problems of the selected families.
@testset "Hessian: analytic vs FD" begin
    names = TestUtils.selected_problems(MultiObjectiveProblems.filter_problems(has_hessian=true))
    for name in names
        meta = MultiObjectiveProblems.META[name]
        variable = !(meta.dimension isa FixedDimension)
        Ns = variable ? TestUtils.dims() : ()

        if variable
            for n in Ns
                @testset "$(name) n=$(n)" begin
                    local prob
                    try
                        prob = TestUtils.instantiate_with_dimension(name, n)
                    catch e
                        @error "Failed to instantiate" name=name n=n error=e
                        @test false
                        continue
                    end
                    if isnothing(prob.hessian)
                        continue
                    end
                    sampled = fd_objectives(prob.nobj)
                    for (k, x) in enumerate(grid_points(prob)), i in 1:prob.nobj
                        check_hessian_row(prob, name, x, k, i; fd = i in sampled)
                    end
                end
            end
        else
            @testset "$(name) default" begin
                local prob
                try
                    prob = getfield(MultiObjectiveProblems, Symbol(name))()
                catch e
                    @error "Failed to instantiate" name=name error=e
                    @test false
                    continue
                end
                if isnothing(prob.hessian)
                    continue
                end
                sampled = fd_objectives(prob.nobj)
                for (k, x) in enumerate(grid_points(prob)), i in 1:prob.nobj
                    check_hessian_row(prob, name, x, k, i; fd = i in sampled)
                end
            end
        end
    end
end
