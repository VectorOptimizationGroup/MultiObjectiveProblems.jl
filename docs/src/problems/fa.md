# Farhang-Mehr-Azarm (FA)

This family is represented by the `FA1` constructor. The problem is drawn from
"Diversity assessment of Pareto optimal solution sets: an entropy approach"
[FA2002](@cite).

## Overview

The constructor has `nvar = 3` and `nobj = 3`. The componentwise bounds are
shown below.

| Problem | `nvar` | `nobj` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|
| `FA1` | 3 | 3 | 0.0 | 1.0 |

Analytical Jacobians and objective Hessians are registered for the
constructor. The catalog metadata classifies all objectives in `FA1` as not
strictly convex (`:not_strictly_convex`).

!!! warning "Jacobian and Hessian domain"
    The objective values are defined throughout ``[0,1]^3``, including at
    ``x_1=0``. The registered analytical Jacobian and Hessians of ``f_2`` and
    ``f_3`` are defined only when ``x_1>0`` because their derivatives with
    respect to ``x_1`` contain powers of ``f_1(x)`` with negative exponents
    and are singular at ``x_1=0``.

    Consequently, `eval_jacobian(prob, x)` and Jacobian rows 2 and 3 throw a
    `DomainError` when ``x_1=0``. The first Jacobian row remains available there
    through `eval_jacobian_row(prob, x, 1)`.

    The same holds for the Hessians. With ``p=0.5`` for ``f_2`` and ``p=0.1``
    for ``f_3``, the second partial derivative with respect to ``x_1`` grows
    as a positive multiple of ``x_1^{p-2}`` (exponents ``-1.5`` and ``-1.9``)
    and the mixed one as ``x_1^{p-1}`` as ``x_1\downarrow0``. Hessian rows 2
    and 3 and a full `eval_hessian(prob, x)` call throw a `DomainError` when
    ``x_1=0``, whereas row 1, whose only nonzero entry is
    ``\partial^2 f_1/\partial x_1^2=-16e^{-4x_1}/(1-e^{-4})``, remains
    available through `eval_hessian_row(prob, x, 1)`.

    No positive tolerance is imposed: positive values are evaluated by the
    analytical formulas, subject to the range and precision of the input
    floating-point type. Very close to ``x_1=0`` the second derivative of
    ``f_2`` and ``f_3`` with respect to ``x_1`` exceeds the largest finite
    `Float64` value and is returned as `Inf`.

## Mathematical formulations

The formulas below describe the objective functions implemented by the
constructor. Let ``F:\mathbb{R}^3 \to \mathbb{R}^3`` be defined by
``F(x)=(f_1(x),f_2(x),f_3(x))``, where
``x = (x_1,x_2,x_3) \in \mathbb{R}^3``.

### FA1

The objectives are

```math
\begin{aligned}
f_1(x) &= \frac{1 - \exp(-4x_1)}{1 - \exp(-4)},\\
f_2(x) &= (x_2 + 1)\left(1 -
\left(\frac{f_1(x)}{x_2 + 1}\right)^{0.5}\right),\\
f_3(x) &= (x_3 + 1)\left(1 -
\left(\frac{f_1(x)}{x_3 + 1}\right)^{0.1}\right).
\end{aligned}
```

## Usage

```jldoctest fa_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = FA1();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[3]))
(3, (3, 3), 3, (3, 3))
```

## Constructor reference

```@docs
MultiObjectiveProblems.FA1
```
