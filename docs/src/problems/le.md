# Lis–Eiben (LE)

This family is represented by the `LE1` constructor. It implements Test 1 from
J. Lis and A. E. Eiben's “A multi-sexual genetic algorithm for multiobjective
optimization” [LE1997](@cite).

## Overview

`LE1` has `nvar = 2` and `nobj = 2`. The componentwise bounds are shown below.

| Problem | `nvar` | `nobj` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|
| `LE1` | 2 | 2 | -5.0 | 10.0 |

An analytical Jacobian and objective Hessians are registered. The catalog
metadata classifies both objectives as not strictly convex
(`:not_strictly_convex`).

!!! warning "Jacobian and Hessian domain"
    Both objective values are defined throughout ``[-5,10]^2``. The first
    objective is not differentiable at ``(0,0)``, and the second is not
    differentiable at ``(0.5,0.5)``. Consequently, Jacobian row 1 throws a
    `DomainError` at ``(0,0)``, whereas row 2 throws a `DomainError` at
    ``(0.5,0.5)``. The other row remains available at each point through
    `eval_jacobian_row`.

    The same holds for the Hessians. Near its singular point, the Hessian norm
    of ``f_1`` grows as ``\lVert x\rVert^{-7/4}`` and that of ``f_2`` as
    ``\lVert x-(\tfrac{1}{2},\tfrac{1}{2})\rVert^{-3/2}``. Hessian row 1 throws a
    `DomainError` at ``(0,0)`` and row 2 at ``(0.5,0.5)``; the other row
    remains available at each point through `eval_hessian_row`.

    A full `eval_jacobian(prob, x)` or `eval_hessian(prob, x)` call throws at
    either singular point. No positive tolerance is imposed: all other points
    are evaluated by the analytical formulas, subject to the range and
    precision of the input floating-point type. Very close to ``(0,0)`` the
    Hessian entries of ``f_1`` exceed the largest finite `Float64` value and
    are returned as `Inf` or `-Inf`.

## Mathematical formulation

The formulas below describe the objective functions implemented by the
constructor. Let ``F:[-5,10]^2\to\mathbb{R}^2`` be defined by
``F(x)=(f_1(x),f_2(x))``. The objectives are

```math
\begin{aligned}
f_1(x) &= \left(x_1^2+x_2^2\right)^{1/8},\\
f_2(x) &= \left((x_1-\tfrac{1}{2})^2
                    +(x_2-\tfrac{1}{2})^2\right)^{1/4}.
\end{aligned}
```

## Usage

```jldoctest le_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = LE1();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[2]))
(2, (2, 2), 2, (2, 2))
```

## Constructor reference

```@docs
MultiObjectiveProblems.LE1
```
