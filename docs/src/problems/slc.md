# Schütze–Lara–Coello Coello (SLC)

This family comprises `SLC1` and `SLC2`, Examples 1 and 2 of the technical
report “The directed search method for unconstrained multi-objective
optimization problems” by Oliver Schütze, Adriana Lara, and Carlos A. Coello
Coello [SLC2010](@cite). Lucambio Pérez and Prudente use both problems under
these names [LP2018](@cite).

`SLC1` is an alias: Example 1 of the report is the first example of
Schütze, Laumanns, Coello Coello, Dellnitz, and Talbi [SLCDT2008](@cite),
implemented by [`SLCDT1`](@ref). `SLC2` is a catalog problem of its own.

## Overview

| Problem | Catalog problem | Default `nvar` | `nobj` | Registered bounds | Recommended working box |
|:---|:---|---:|---:|:---|:---|
| `SLC1` | `SLCDT1` | 2 | 2 | ``[-1.5,1.5]^2`` | — |
| `SLC2` | `SLC2` | 10 | 2 | none | ``[-100,100]^n`` |

`SLC1(; lambda)` returns `SLCDT1(; lambda)`, with the same default
``\lambda = 0.85``, the value used in the report; the returned problem is named
`SLCDT1`, and `SLC1` has no entry of its own in the catalog. The formulation,
bounds, derivatives, and metadata are those of the
[SLCDT family](slcdt.md). [`get_problem`](@ref) and
[`recommended_bounds`](@ref) also accept the name `"SLC1"`.

`SLC2(; nvar)` requires `nvar >= 2` and has `nobj = 2`. The default
`nvar = 10` is a dimension used in the numerical examples of the report, which
declares no bounds for this problem. [`recommended_bounds`](@ref) returns
``[-100,100]^n``, the region from which Lucambio Pérez and Prudente draw
their initial points [LP2018](@cite). This box is chosen by the package
developers for experiments that need a bounded region; it is not part of the
problem and is not stored in `prob.bounds`.

An analytical Jacobian and objective Hessians are registered for `SLC2`; both
objectives are smooth on the whole space. The Hessians are diagonal. The
catalog metadata classifies both objectives as strictly convex
(`:strictly_convex`). The Hessian of ``f_1`` is singular where ``x_1 = 1``,
and that of ``f_2`` where ``x_2 = -1``.

!!! note "Exponential term of Example 1"
    Equation (42) of the report prints the exponential term of both
    objectives as ``\lambda e^{(-x-y)^2}`` [SLC2010](@cite). We read it as a
    typographical error for ``\lambda e^{-(x-y)^2}``, the term of the same
    example in [SLCDT2008](@cite), where both sources attribute the example to
    a private communication of K. Witting and Hessel von Molo. `SLC1` therefore
    implements the formulation of [SLCDT2008](@cite).

    The code associated with [LP2018](@cite) uses the exponential term
    ``\lambda e^{-(x_1+x_2)^2}``. Values computed with that code are not
    reproduced by `SLC1`.

## Mathematical formulation

### SLC2

Let ``F:\mathbb{R}^n \to \mathbb{R}^2`` be defined by
``F(x)=(f_1(x),f_2(x))``, where ``n \geq 2``. The objectives are

```math
f_i(x) = \sum_{\substack{j=1\\ j\neq i}}^{n}\left(x_j-a_j^i\right)^2
         + \left(x_i-a_i^i\right)^4,
\qquad i = 1,2,
```

where

```math
\begin{aligned}
a^1 &= (1,1,\ldots,1),\\
a^2 &= (-1,-1,\ldots,-1),
\end{aligned}
```

and ``a^1,a^2 \in \mathbb{R}^n``. With ``n = 10``, these are the first two
objectives of `SLCDT2`, which adds a third objective to the same construction
[SLCDT2008](@cite).

## Usage

```jldoctest slc_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = SLC2(nvar = 100);

julia> isnothing(prob.bounds)
true

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[1]))
(2, (2, 100), 2, (100, 100))

julia> SLC1().name
"SLCDT1"
```

## Constructor reference

```@docs
MultiObjectiveProblems.SLC1
MultiObjectiveProblems.SLC2
```
