# Quagliarella–Vicini (QV)

This family is represented by the `QV1` constructor. Quagliarella and Vicini
introduced the problem in "Sub-population policies for a parallel
multiobjective genetic algorithm with applications to wing design"
[QV1998](@cite). Huband et al. later reproduced the same formulation and
parameter domain under the `QV1` name [Huband2006](@cite).

!!! note "MMR5"
    Test 5 of Miglierina, Molho, and Recchioni [MMR2008](@cite), named `MMR5`
    in later papers, has the objectives of `QV1` with ``n = 100`` and the box
    ``[-5,5]^{100}``. The catalog has no separate entry for it: the alias
    `"MMR5"` of [`get_problem`](@ref) returns `QV1(nvar = 100)`, whose bounds
    are those of `QV1`, and `recommended_bounds("MMR5")` returns the box
    ``[-5,5]^{100}`` of Test 5. See also the [MMR family](mmr.md).

## Overview

`QV1(; nvar)` requires `nvar >= 1` and has `nobj = 2`. The default
`n = 16` is the dimension used by Quagliarella and Vicini. The constructor
retains the componentwise domain specified in both sources.

| Problem | Default `nvar` | `nobj` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|
| `QV1` | 16 | 2 | -5.12 | 5.12 |

QV1 has no general equality or inequality constraints. An analytical Jacobian
and objective Hessians are registered. The catalog metadata classifies both
objectives as not strictly convex (`:not_strictly_convex`).

!!! warning "Jacobian and Hessian at the individual objective minimizers"
    The first objective is not differentiable at ``x=(0,\ldots,0)``, and the
    second is not differentiable at ``x=(1.5,\ldots,1.5)``. The registered
    analytical Jacobian is therefore valid only away from these two points.

    Consequently, Jacobian row 1 throws a `DomainError` at ``(0,\ldots,0)``,
    whereas row 2 throws a `DomainError` at ``(1.5,\ldots,1.5)``. The other row
    remains available at each point through `eval_jacobian_row`.

    The same holds for the Hessians. Near its singular point, the Hessian norm
    of each objective grows as ``\lVert x-(a_k,\ldots,a_k)\rVert^{-3/2}``.
    Hessian row 1 throws a `DomainError` at ``(0,\ldots,0)`` and row 2 at
    ``(1.5,\ldots,1.5)``; the other row remains available at each point
    through `eval_hessian_row`.

    A full `eval_jacobian(prob, x)` or `eval_hessian(prob, x)` call throws at
    either singular point. No positive tolerance is imposed: all other points
    are evaluated by the analytical formulas, subject to the range and
    precision of the input floating-point type. Very close to
    ``(0,\ldots,0)``, Hessian entries of ``f_1`` can exceed the largest finite
    value of the input type (`Float64` or `Float32`); such entries are returned
    as `Inf` or `-Inf`, and entries that are exactly zero remain zero.

## Mathematical formulation

Let ``F:[-5.12,5.12]^n\to\mathbb{R}^2`` be defined by
``F(x)=(f_1(x),f_2(x))``, where ``n\geq1``. The objectives are

```math
\begin{aligned}
f_1(x) &= \left[\frac{1}{n}\sum_{i=1}^{n}
\left(x_i^2-10\cos(2\pi x_i)+10\right)\right]^{1/4},\\
f_2(x) &= \left[\frac{1}{n}\sum_{i=1}^{n}
\left((x_i-1.5)^2-10\cos(2\pi(x_i-1.5))+10\right)\right]^{1/4}.
\end{aligned}
```

Equivalently, both objectives are instances of the shifted expression

```math
f_k(x)=\left[\frac{1}{n}\sum_{i=1}^{n}
\left((x_i-a_k)^2-10\cos(2\pi(x_i-a_k))+10\right)\right]^{1/4},
\qquad a_1=0,\quad a_2=1.5.
```

## Usage

```jldoctest qv_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = QV1();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[2]))
(2, (2, 16), 2, (16, 16))
```

## Constructor reference

```@docs
MultiObjectiveProblems.QV1
```
