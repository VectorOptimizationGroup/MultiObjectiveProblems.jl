# Dumitrescu-Grosan-Oltean (DGO)

This family comprises the `DGO0`, `DGO1`, and `DGO2` constructors. The problems
are drawn from "A New Evolutionary Approach for Multiobjective Optimization"
[DGO2000](@cite).

The names `DGO1` and `DGO2` are common in later benchmark collections, but they
correspond to Examples 2 and 3 in the original paper. `DGO0` corresponds to
Example 1.

## Overview

All three constructors have `nvar = 1` and `nobj = 2`. Their componentwise
bounds are shown below.

| Problem | `nvar` | `nobj` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|
| `DGO0` | 1 | 2 | -4.0 | 6.0 |
| `DGO1` | 1 | 2 | -10.0 | 13.0 |
| `DGO2` | 1 | 2 | -9.0 | 9.0 |

Analytical Jacobians and objective Hessians are registered for all three
constructors. The catalog metadata classifies both objectives in `DGO0` and
`DGO2` as strictly convex (`:strictly_convex`) and both objectives in `DGO1` as
not strictly convex (`:not_strictly_convex`).

!!! warning "Jacobian and Hessian domain"
    In `DGO2`, the derivatives of ``f_2`` are undefined at the bounds
    ``x_1=\pm9``, although both objective values remain defined there. For
    ``|x_1|<9``,
    ``f_2'(x)=x_1/\sqrt{81-x_1^2}`` and
    ``f_2''(x)=81/(81-x_1^2)^{3/2}``; both diverge as ``|x_1|\uparrow9``,
    including one-sided variations within the box.

    Evaluating Jacobian row 2 or Hessian row 2 of `DGO2` at ``|x_1|=9``
    throws a `DomainError`, whereas row 1 remains available through
    `eval_jacobian_row(prob, x, 1)` and `eval_hessian_row(prob, x, 1)`. Full
    `eval_jacobian(prob, x)` and `eval_hessian(prob, x)` calls also throw.
    `DGO0` and `DGO1` have finite Jacobians and Hessians throughout their
    registered boxes.

## Mathematical formulations

The formulas below describe the objective functions implemented by the
constructors. For each problem, let ``F:\mathbb{R}^1 \to \mathbb{R}^2`` be
defined by ``F(x)=(f_1(x),f_2(x))``.

### DGO0

The objectives are

```math
\begin{aligned}
f_1(x) &= x_1^2,\\
f_2(x) &= (x_1 - 2)^2.
\end{aligned}
```

### DGO1

The objectives are

```math
\begin{aligned}
f_1(x) &= \sin(x_1),\\
f_2(x) &= \sin(x_1 + 0.7).
\end{aligned}
```

### DGO2

The objectives are

```math
\begin{aligned}
f_1(x) &= x_1^2,\\
f_2(x) &= 9 - \sqrt{81 - x_1^2}.
\end{aligned}
```

## Usage

```jldoctest dgo_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = DGO0();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> Hs = eval_hessian(prob, x);

julia> (length(values), size(J), length(Hs), size(Hs[1]))
(2, (2, 1), 2, (1, 1))
```

## Constructor reference

```@docs
MultiObjectiveProblems.DGO0
MultiObjectiveProblems.DGO1
MultiObjectiveProblems.DGO2
```
