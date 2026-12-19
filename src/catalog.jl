"""
    META

Dictionary mapping each registered problem name to its static
[`ProblemMeta`](@ref MultiObjectiveProblems.ProblemMeta). Treat the dictionary and its
entries as read-only; use [`get_problem_names`](@ref) and
[`filter_problems`](@ref) to query the catalog.
"""
const META = Dict{String, ProblemMeta}()

"""
    get_problem_names() -> Vector{String}

Return the names of all problems registered in the catalog.

Read static metadata without constructing problem instances. The returned
vector is newly allocated, and its order is unspecified.

# Examples
```julia
using MultiObjectiveProblems

names = get_problem_names()
sort!(names)
```

See also [`filter_problems`](@ref).
"""
function get_problem_names()
    return collect(keys(META))
end

"""
    ALIASES

Dictionary mapping each alias of a catalog problem to `(name, kwargs)`: the
catalog name of the problem and the keyword arguments that its constructor
receives. Aliases are names under which other sources refer to a catalog
problem. They are resolved by [`get_problem`](@ref) and
[`recommended_bounds`](@ref), but they have no entry in `META` and are not
listed by [`get_problem_names`](@ref) or [`filter_problems`](@ref). Treat the
dictionary as read-only.

| Alias | Problem |
|:---|:---|
| `"LTDZ"` | `LTDZ1()` |
| `"MMR5"` | `QV1(nvar = 100)` |
| `"SLC1"` | `SLCDT1()` |
"""
const ALIASES = Dict{String, Tuple{String, NamedTuple}}(
    "LTDZ" => ("LTDZ1", NamedTuple()),
    "MMR5" => ("QV1", (nvar = 100,)),
    "SLC1" => ("SLCDT1", NamedTuple()),
)

"""
    get_problem(name::AbstractString; kwargs...) -> MultiObjectiveProblem

Construct the problem registered as `name`, passing `kwargs` to its
constructor.

`name` is a catalog name, as returned by [`get_problem_names`](@ref), or an
alias listed in [`ALIASES`](@ref MultiObjectiveProblems.ALIASES). An alias
supplies its own keyword arguments; those given in `kwargs` take precedence.
The returned problem carries the catalog name, also when it was requested by
an alias. An `ArgumentError` is thrown for an unknown name.

# Examples
```julia
using MultiObjectiveProblems

prob = get_problem("ZDT1"; nvar = 10)
prob = get_problem("MMR5")            # QV1(nvar = 100)
prob = get_problem("MMR5"; nvar = 200)
```

See also [`get_problem_names`](@ref), [`recommended_bounds`](@ref).
"""
function get_problem(name::AbstractString; kwargs...)
    problem_name, alias_kwargs = _resolve_name(name)
    constructor = getfield(@__MODULE__, Symbol(problem_name))
    return constructor(; alias_kwargs..., kwargs...)
end

# Catalog name and constructor keywords for a catalog name or an alias.
function _resolve_name(name::AbstractString)
    problem_name = String(name)
    haskey(META, problem_name) && return (problem_name, NamedTuple())
    haskey(ALIASES, problem_name) && return ALIASES[problem_name]
    throw(ArgumentError("Unknown problem name: $problem_name"))
end

# Boxes that an alias's own source assigns to it, returned by
# `recommended_bounds(alias)` instead of the bounds of the catalog problem. The
# problem returned by `get_problem(alias)` keeps the catalog bounds.
const _ALIAS_RECOMMENDED_BOUNDS = Dict{String, Tuple{Float64, Float64}}(
    "MMR5" => (-5.0, 5.0),  # Test 5 of MMR2008
)

# Finite boxes chosen by the package developers for the catalog problems whose
# formulation declares no variable bounds, as `(lower, upper)` limits applied
# to every variable. Each entry matches the working box documented on the
# corresponding family page. None of them is a bound of the problem.
const _RECOMMENDED_BOUNDS = Dict{String, Tuple{Float64, Float64}}(
    "DD1" => (-20.0, 20.0),
    "FF1" => (-1.0, 1.0),
    "Hil1" => (0.0, 1.0),
    "Lov1" => (-10.0, 10.0),
    "Lov2" => (-0.75, 0.75),
    "Lov3" => (-1.0, 1.0),
    "Lov4" => (-20.0, 20.0),
    "Lov5" => (-2.0, 2.0),
    "MLF2" => (-100.0, 100.0),
    "PNR" => (-2.0, 2.0),
    "SK1" => (-100.0, 100.0),
    "SK2" => (-10.0, 10.0),
    "SLC2" => (-100.0, 100.0),
    "SP1" => (-100.0, 100.0),
    "SSFYY2" => (-100.0, 100.0),
)

"""
    recommended_bounds(name::AbstractString) -> (lower, upper)
    recommended_bounds(prob::MultiObjectiveProblem) -> (lower, upper)

Return a finite box `(lower, upper)` as two independent vectors.

For problems with registered variable bounds, return those bounds. Otherwise,
return a working box recommended by the package developers, when available.
A recommended box is not part of the problem definition and does not guarantee
feasibility, well-defined evaluations throughout the box, or proximity to the
Pareto set.

The `name` method accepts a catalog name or an alias (see
[`get_problem`](@ref)) and uses the dimensions of `get_problem(name)`: the
default dimensions for a catalog name, and those of the alias otherwise. An
alias whose source gives its own box returns that box: `"MMR5"` returns
``[-5,5]^{100}``, the box of Test 5 of [MMR2008](@cite), although
`get_problem("MMR5")` keeps the bounds of `QV1`. The
`prob` method returns vectors compatible with `prob.nvar`. An `ArgumentError`
is thrown for an unknown name or when no box is available.

# Examples
```julia
using MultiObjectiveProblems

lower, upper = recommended_bounds("Hil1")
lower, upper = recommended_bounds(ZDT1(nvar = 10))
```

See also [`filter_problems`](@ref), [`MultiObjectiveProblem`](@ref).
"""
function recommended_bounds(name::AbstractString)
    prob = get_problem(name)
    limits = get(_ALIAS_RECOMMENDED_BOUNDS, String(name), nothing)
    isnothing(limits) && return recommended_bounds(prob)
    return (fill(limits[1], prob.nvar), fill(limits[2], prob.nvar))
end

function recommended_bounds(prob::MultiObjectiveProblem)
    isnothing(prob.bounds) || return (copy(prob.bounds[1]), copy(prob.bounds[2]))

    limits = get(_RECOMMENDED_BOUNDS, prob.name, nothing)
    isnothing(limits) && throw(
        ArgumentError("No recommended box is registered for problem: $(prob.name)")
    )

    return (fill(limits[1], prob.nvar), fill(limits[2], prob.nvar))
end

"""
    filter_problems(; <keyword arguments>) -> Vector{String}

Return the names of catalog problems satisfying all supplied criteria.

Read static metadata without constructing or evaluating problem instances.
The returned vector is newly allocated and sorted lexicographically. With no
criteria, return all catalog names; with no matches, return an empty vector.

For filters accepting `nothing`, this value disables the criterion. Boolean
filters set to `false` require the corresponding property to be false. All
numeric limits are inclusive; an interval with its minimum above its maximum
has no matches.

# Keyword arguments
- `name_pattern::Union{Nothing, AbstractString, Regex} = nothing`: match names
  using `occursin`. Strings specify literal, case-sensitive substrings;
  regular expressions follow their own flags. Use anchors for a full-name
  regular-expression match.
- `min_nvar::Int = 0`, `max_nvar::Int = typemax(Int)`: limits on the number of
  variables in the default instance.
- `min_nobj::Int = 0`, `max_nobj::Int = typemax(Int)`: limits on the number of
  objectives in the default instance. Dimension limits do not search other
  configurations supported by the constructors.
- `dimension_type::Union{Nothing, Type{<:AbstractDimensionSpec}} = nothing`:
  require `meta.dimension isa dimension_type`.
- `has_bounds::Union{Nothing, Bool} = nothing`: whether variable bounds are
  registered.
- `has_jacobian::Union{Nothing, Bool} = nothing`: whether an analytical
  objective Jacobian evaluator is registered.
- `has_hessian::Union{Nothing, Bool} = nothing`: whether an analytical
  objective Hessian evaluator is registered.
- `min_con_eq::Int = 0`, `max_con_eq::Int = typemax(Int)`: limits on the number
  of general equality constraints, excluding variable bounds.
- `min_con_ineq::Int = 0`, `max_con_ineq::Int = typemax(Int)`: limits on the
  number of general inequality constraints, excluding variable bounds.
- `has_constraint_jacobian::Union{Nothing, Bool} = nothing`: whether analytical
  first derivatives of the constraints are registered.
- `has_constraint_hessian::Union{Nothing, Bool} = nothing`: whether analytical
  second derivatives of the constraints are registered.
- `any_strictly_convex::Union{Nothing, Bool} = nothing`: whether at least one
  objective is marked strictly convex. With `false`, require none to be marked
  strictly convex.
- `all_strictly_convex::Union{Nothing, Bool} = nothing`: whether all objectives
  are marked strictly convex. With `false`, require at least one to be marked
  not strictly convex.

Derivative registration does not guarantee differentiability at every point
of a problem's domain. Consult the family documentation for restrictions.

Strict convexity is the mathematical property, judged for each objective of
the default instance on the registered box, or on the whole space when no
bounds are registered. It does not imply a positive definite Hessian; see
[`ProblemMeta`](@ref) for the definition. An objective marked not strictly
convex may still be convex. Problems with unavailable strict-convexity metadata
are excluded whenever either strict-convexity filter is requested, including
with `false`.

# Examples
```julia
using MultiObjectiveProblems

filter_problems(name_pattern = r"^ZDT", max_nvar = 10)
filter_problems(has_bounds = true, has_jacobian = true)
filter_problems(any_strictly_convex = true, all_strictly_convex = false)
```

See also [`get_problem_names`](@ref), [`ProblemMeta`](@ref),
[`default_nvar`](@ref), [`default_nobj`](@ref).
"""
function filter_problems(;
    name_pattern::Union{Nothing, AbstractString, Regex} = nothing,
    min_nvar::Int = 0,
    max_nvar::Int = typemax(Int),
    min_nobj::Int = 0,
    max_nobj::Int = typemax(Int),
    dimension_type::Union{Nothing, Type{<:AbstractDimensionSpec}} = nothing,
    has_bounds::Union{Nothing, Bool} = nothing,
    has_jacobian::Union{Nothing, Bool} = nothing,
    has_hessian::Union{Nothing, Bool} = nothing,
    min_con_eq::Int = 0,
    max_con_eq::Int = typemax(Int),
    min_con_ineq::Int = 0,
    max_con_ineq::Int = typemax(Int),
    has_constraint_jacobian::Union{Nothing, Bool} = nothing,
    has_constraint_hessian::Union{Nothing, Bool} = nothing,
    any_strictly_convex::Union{Nothing, Bool} = nothing,
    all_strictly_convex::Union{Nothing, Bool} = nothing
)
    names = String[]
    strict_convexity_requested =
        !isnothing(any_strictly_convex) || !isnothing(all_strictly_convex)

    for (pname, meta) in META
        if !isnothing(name_pattern) && !occursin(name_pattern, pname)
            continue
        end

        if !isnothing(dimension_type) && !(meta.dimension isa dimension_type)
            continue
        end

        # Numeric dimension filters refer to the default instance.
        nvar = default_nvar(meta)
        if !(min_nvar <= nvar <= max_nvar)
            continue
        end

        nobj = default_nobj(meta)
        if !(min_nobj <= nobj <= max_nobj)
            continue
        end

        if !isnothing(has_bounds) && (has_bounds != meta.has_bounds)
            continue
        end

        if !isnothing(has_jacobian) && (has_jacobian != meta.has_jacobian)
            continue
        end

        if !isnothing(has_hessian) && (has_hessian != meta.has_hessian)
            continue
        end

        if !(min_con_eq <= meta.ncon_eq <= max_con_eq)
            continue
        end

        if !(min_con_ineq <= meta.ncon_ineq <= max_con_ineq)
            continue
        end

        if !isnothing(has_constraint_jacobian) &&
           (has_constraint_jacobian != meta.has_constraint_jacobian)
            continue
        end

        if !isnothing(has_constraint_hessian) &&
           (has_constraint_hessian != meta.has_constraint_hessian)
            continue
        end

        # A requested strict-convexity predicate requires available information.
        strict_convexity_vec = meta.strict_convexity
        if strict_convexity_requested && isnothing(strict_convexity_vec)
            continue
        end

        if !isnothing(any_strictly_convex)
            has_strict = any(c -> c === :strictly_convex, strict_convexity_vec)
            if any_strictly_convex != has_strict
                continue
            end
        end

        if !isnothing(all_strictly_convex)
            all_strict = all(c -> c === :strictly_convex, strict_convexity_vec)
            if all_strictly_convex != all_strict
                continue
            end
        end

        push!(names, pname)
    end

    return sort!(names)
end
