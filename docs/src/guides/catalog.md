# Catalog and Metadata

This guide follows a benchmark-selection workflow: find candidates, interpret
their static metadata, and construct an instance for an experiment. For the
complete keyword list and function contracts, see [`filter_problems`](@ref)
and [`get_problem_names`](@ref) in the [API Reference](@ref).

## Select candidates for an experiment

Suppose an experiment needs a ZDT problem with variable bounds and an
analytical objective Jacobian. Query the catalog before constructing any
instances:

```jldoctest catalog_workflow
julia> using MultiObjectiveProblems

julia> candidates = filter_problems(
           name_pattern = r"^ZDT",
           has_bounds = true,
           has_jacobian = true,
       )
5-element Vector{String}:
 "ZDT1"
 "ZDT2"
 "ZDT3"
 "ZDT4"
 "ZDT6"
```

These names identify candidates to investigate. The query checks registered
properties; consult the [ZDT family page](../problems/zdt.md) for the
formulations, bounds, constructor parameters, and derivative-domain
restrictions before choosing one.

## Interpret the catalog defaults

Inspect the [`ProblemMeta`](@ref MultiObjectiveProblems.ProblemMeta) entry for `ZDT1` in `META`:

```jldoctest catalog_workflow
julia> meta = META["ZDT1"];

julia> typeof(meta.dimension)
VariableNvar

julia> default_nvar(meta)
30

julia> default_nobj(meta)
2
```

The default has 30 variables and two objectives. Its `VariableNvar`
specification means that the constructor can select a different number of
variables while keeping the objective count fixed.

If the experiment is limited to ten variables, adding a numeric filter
selects problems whose **default instances** meet that limit:

```jldoctest catalog_workflow
julia> small_defaults = filter_problems(
           name_pattern = r"^ZDT",
           has_bounds = true,
           has_jacobian = true,
           max_nvar = 10,
       )
2-element Vector{String}:
 "ZDT4"
 "ZDT6"
```

`ZDT1` is absent because its default has 30 variables. This does not rule out
using a smaller `ZDT1` instance: the catalog query does not search the
constructor's supported configurations.

## Construct the chosen instance

The [`ZDT1`](@ref) constructor accepts `nvar >= 2`, so it can still be used in the
ten-variable experiment:

```jldoctest catalog_workflow
julia> prob = ZDT1(nvar = 10);

julia> prob.nvar
10

julia> prob.nobj
2

julia> default_nvar(meta)
30
```

The constructed instance has ten variables and two objectives; the catalog
default remains 30 variables. Once constructed, each instance has fixed
`nvar` and `nobj` fields. Continue with [Evaluation and Derivatives](@ref) to
evaluate the chosen instance.

## Construct a problem by name

[`get_problem`](@ref) constructs a problem from its catalog name, passing any
keyword arguments to the constructor. Every name returned by
[`get_problem_names`](@ref) is accepted, and the problem carries that name:

```jldoctest catalog_workflow
julia> get_problem("ZDT1"; nvar = 10).nvar
10

julia> all(get_problem(name).name == name for name in get_problem_names())
true
```

## Problems that appear under more than one name

Different sources sometimes define the same problem under different names. The
catalog documents each name with its own entry, so **an experiment that runs
over all catalog names counts such a problem more than once**. The `same_as`
field of [`ProblemMeta`](@ref MultiObjectiveProblems.ProblemMeta) records these
repetitions:

```jldoctest catalog_workflow
julia> [name => META[name].same_as for name in filter_problems()
        if !isnothing(META[name].same_as)]
1-element Vector{Pair{String, String}}:
 "MMR2" => "MOP6"
```

To run each problem once, select the names with `unique = true`:

```jldoctest catalog_workflow
julia> names = filter_problems(unique = true);

julia> ("MMR2" in names, "MOP6" in names)
(false, true)
```

The mark refers to the default instances and requires the same dimensions,
objectives, variable bounds, and general constraints. The following problems
share their objectives but differ in the default dimensions or in the bounds.
They are different problems, are not marked, and are all kept by
`unique = true`:

| Problems | Difference |
|:---|:---|
| `QV1`, `MMR5` | default `nvar` 16 and 100; bounds ``[-5.12,5.12]^n`` and ``[-5,5]^n`` |
| `SLCDT1`, `SLC1` | bounds ``[-1.5,1.5]^2`` and none |
| `FDS` with `nvar = 3`, `AP4` | default `nvar` 5 and 3; bounds ``[-2,2]^n`` and ``[-10,10]^3`` |

## Obtain a box for an initial point

[`recommended_bounds`](@ref) returns a finite box that can be used to define a
sampling region. For a problem with registered variable bounds, it returns
those bounds. Otherwise, it returns a working box recommended by the package
developers; this box is not part of the problem definition and does not modify
`prob.bounds`.

A recommended working box specifies only coordinate intervals. It does not
guarantee that every point satisfies the problem constraints, admits
well-defined objective and derivative evaluations, or lies near the Pareto set.
These properties must be checked separately when required by an experiment.

```jldoctest catalog_workflow
julia> using Random

julia> bounded = ZDT1();

julia> recommended_bounds(bounded) == bounded.bounds
true

julia> prob = Lov5();

julia> isnothing(prob.bounds)
true

julia> lower, upper = recommended_bounds(prob)
([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0])

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> (length(x), length(values), all((lower .<= x) .& (x .<= upper)))
(3, 2, true)
```

Passing a problem name returns the box for the default dimensions. Passing an
instance returns vectors compatible with `prob.nvar`, including supported
non-default dimensions.

## Apply the workflow to other families

For a study that varies problem size, use the dimension specification to
identify which dimensions a family can change. The `dimension_type` keyword
of [`filter_problems`](@ref) selects one of these categories:

| Specification | Dimension choices |
|:--------------|:------------------|
| [`FixedDimension`](@ref) | `nvar` and `nobj` are fixed. |
| [`VariableNvar`](@ref) | Select `nvar`; `nobj` is fixed. |
| [`VariableNobj`](@ref) | Select `nobj`; `nvar` is fixed. |
| [`IndependentDimension`](@ref) | Select `nvar` and `nobj` independently. |
| [`ParametricDimension`](@ref) | Select `k` and `nobj`; `nvar = k + nobj - 1`. |
| [`CoupledDimension`](@ref) | Select `nvar`; `nobj` changes while `nvar - nobj` remains fixed. |

The family documentation gives the constructor syntax and admissible
parameter values for each candidate. A dimension category alone does not
specify which sizes are valid.

The strict-convexity filters use the mathematical definition, applied to each
objective of the default instance on the registered box, or on the whole space
when the problem registers no bounds. An objective marked strictly convex can
have a singular Hessian at some points, as ``x \mapsto x^4`` does at zero, or
no Hessian at all, so the mark is not a guarantee of positive definite
Hessians. An objective marked not strictly convex may still be convex.

Metadata availability also affects the selection of an experimental set.
A strict-convexity query excludes problems whose `meta.strict_convexity` is
`nothing`, even when requesting `false`. Such an exclusion reflects unavailable
information, rather than evidence about the objectives' convexity. Every
problem in the current catalog has this information. See
[`filter_problems`](@ref) for the precise predicates and
[`ProblemMeta`](@ref MultiObjectiveProblems.ProblemMeta) for the definition and
the metadata representation.
