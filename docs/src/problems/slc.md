# Schütze–Lara–Coello Coello (SLC)

This family comprises `SLC1` and `SLC2`, Examples 1 and 2 of the technical
report “The directed search method for unconstrained multi-objective
optimization problems” by Oliver Schütze, Adriana Lara, and Carlos A. Coello
Coello [SLC2010](@cite).

!!! note "Relation to the SLCDT family"
    Both problems are related to those of Schütze, Laumanns, Coello Coello,
    Dellnitz, and Talbi [SLCDT2008](@cite), implemented by the
    [SLCDT family](slcdt.md). All four are separate catalog problems:

    - `SLC1` has the objectives of [`SLCDT1`](@ref) and no registered bounds.
    - `SLC2` has the first two objectives of [`SLCDT2`](@ref), accepts any
      number of variables ``n \geq 2`` instead of ``n = 10``, and has no
      registered bounds.

## Overview

| Problem | Default `nvar` | `nobj` | Registered bounds | Recommended working box |
|:---|---:|---:|:---|:---|
| `SLC1` | 2 | 2 | none | ``[-5,5]^2`` |
| `SLC2` | 10 | 2 | none | ``[-100,100]^n`` |

`SLC1(; lambda)` has fixed dimensions and takes the perturbation coefficient
``\lambda``, with default ``0.85``, the value used in the report. The report
states the problem without bounds and draws starting points from
``[-5,5]^2``, the box returned by [`recommended_bounds`](@ref); it is not part
of the problem and is not stored in `prob.bounds`.

`SLC2(; nvar)` requires `nvar >= 2` and has `nobj = 2`. The default
`nvar = 10` is a dimension used in the numerical examples of the report, which
declares no bounds for this problem. [`recommended_bounds`](@ref) returns
``[-100,100]^n``, a box recommended by the package developers for experiments
that need a bounded region; it is not part of the problem and is not stored in
`prob.bounds`.

Analytical Jacobians and objective Hessians are registered for both problems,
whose objectives are smooth on the whole space. The catalog metadata
classifies both objectives of `SLC1` as not strictly convex
(`:not_strictly_convex`) and both objectives of `SLC2` as strictly convex
(`:strictly_convex`). The Hessians of `SLC2` are diagonal; that of ``f_1`` is
singular where ``x_1 = 1``, and that of ``f_2`` where ``x_2 = -1``.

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

### SLC1

Let ``F:\mathbb{R}^2 \to \mathbb{R}^2`` be defined by
``F(x)=(f_1(x),f_2(x))``. The objectives are

```math
\begin{aligned}
f_1(x) &= \frac{1}{2}\left(\sqrt{1+(x_1+x_2)^2}+\sqrt{1+(x_1-x_2)^2}
+x_1-x_2\right)+\lambda e^{-(x_1-x_2)^2},\\
f_2(x) &= \frac{1}{2}\left(\sqrt{1+(x_1+x_2)^2}+\sqrt{1+(x_1-x_2)^2}
-x_1+x_2\right)+\lambda e^{-(x_1-x_2)^2}.
\end{aligned}
```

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
```

## Constructor reference

```@docs
MultiObjectiveProblems.SLC1
MultiObjectiveProblems.SLC2
```
