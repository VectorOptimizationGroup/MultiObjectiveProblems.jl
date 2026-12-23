# Fliege–Drummond–Svaiter (FDS)

This family is represented by the `FDS` constructor. The scalable test problem
was introduced in "Newton's Method for Multiobjective Optimization"
[FDS2009](@cite).

!!! note "Relation to the AP family"
    With `nvar = 3`, `FDS` has the same objectives as [`AP4`](@ref). The bounds
    differ: ``[-2,2]^3`` for `FDS` and ``[-10,10]^3`` for `AP4`. They are
    separate catalog problems. See the [AP family](ap.md).

## Overview

`FDS(; nvar)` requires `nvar >= 1` and has `nobj = 3`; the default is
`n = 5`. Its componentwise bounds are shown below.

| Problem | `n` | `nvar` | `nobj` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|---:|
| `FDS` | 5 | 5 | 3 | -2.0 | 2.0 |

The objective functions in equations (8.2)–(8.4) of Fliege, Drummond, and
Svaiter are presented without explicit variable bounds. In their numerical
experiments, the authors sampled starting points from ``[-2,2]^n`` and used the
same interval as box constraints. The `FDS` constructor follows this experimental
specification.

An analytical Jacobian and objective Hessians are registered. The
catalog metadata classifies all three objectives as strictly convex
(`:strictly_convex`). The Hessian of ``f_1`` is singular where a term
``(x_i-i)^4`` vanishes, which in the box happens where ``x_1 = 1`` or
``x_2 = 2``.

## Mathematical formulation

The formulas below describe the objective functions implemented by the
constructor. Let ``F:\mathbb{R}^n \to \mathbb{R}^3`` be defined by
``F(x)=(f_1(x),f_2(x),f_3(x))``, where ``n \geq 1`` and
``x=(x_1,\ldots,x_n)\in[-2,2]^n``. The objectives are

```math
\begin{aligned}
f_1(x) &= \frac{1}{n^2}\sum_{i=1}^{n} i(x_i-i)^4,\\
f_2(x) &= \exp\left(\frac{1}{n}\sum_{i=1}^{n}x_i\right)
         + \lVert x\rVert_2^2,\\
f_3(x) &= \frac{1}{n(n+1)}\sum_{i=1}^{n}
          i(n-i+1)\exp(-x_i).
\end{aligned}
```

The registered objective Hessians are

```math
\begin{aligned}
\nabla^2 f_1(x) &= \operatorname{diag}\left(\frac{12\,i(x_i-i)^2}{n^2}\right)_{i=1}^{n},\\
\nabla^2 f_2(x) &= \frac{1}{n^2}\exp\left(\frac{1}{n}\sum_{i=1}^{n}x_i\right)
                   \mathbf{1}\mathbf{1}^{\top} + 2I_n,\\
\nabla^2 f_3(x) &= \operatorname{diag}\left(\frac{i(n-i+1)\exp(-x_i)}{n(n+1)}\right)_{i=1}^{n},
\end{aligned}
```

where ``\mathbf{1}\in\mathbb{R}^n`` is the vector of ones and ``I_n`` is the
``n\times n`` identity matrix.

## Usage

```jldoctest fds_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = FDS();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[1]))
(3, (3, 5), 3, (5, 5))
```

## Constructor reference

```@docs
MultiObjectiveProblems.FDS
```
