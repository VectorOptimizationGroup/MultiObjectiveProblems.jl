# Valenzuela-Rendón–Uresti-Charre (VU)

This family is represented by the `VU1` and `VU2` constructors. The problems are
the two test problems of “A nongenerational genetic algorithm for multiobjective
optimization” [VU1997](@cite), in the explicit form cataloged under the same
names in Table XVI of Huband et al. [Huband2006](@cite), because the original
text does not state them in a directly verifiable form.

## Overview

`VU1` and `VU2` have `nvar = 2` and `nobj = 2`. Their componentwise variable
bounds are shown below.

| Problem | `nvar` | `nobj` | Lower bounds | Upper bounds |
|:---|---:|---:|:---|:---|
| `VU1` | 2 | 2 | ``[-3, -3]`` | ``[3, 3]`` |
| `VU2` | 2 | 2 | ``[-3, -3]`` | ``[3, 3]`` |

Analytical Jacobians and objective Hessians are registered for both problems.
In `VU1`, the objective Hessians are

```math
\nabla^2 f_1(x) = -\frac{2}{D^2} I + \frac{8}{D^3} x x^\top,
\qquad D = x_1^2+x_2^2+1,
\qquad \nabla^2 f_2(x) = \operatorname{diag}(2, 6);
```

in `VU2`, they are the constant matrices ``\nabla^2 f_1 = 0`` and
``\nabla^2 f_2 = \operatorname{diag}(2, 0)``.

The catalog metadata classifies ``f_1`` of `VU1` as not strictly convex
(`:not_strictly_convex`) and ``f_2`` of `VU1` as strictly convex
(`:strictly_convex`). It classifies both objectives of `VU2` as not strictly
convex.

## Mathematical formulations

Let ``F:\mathbb{R}^2 \to \mathbb{R}^2`` be defined by ``F(x)=(f_1(x),f_2(x))``.

### VU1

The objectives are

```math
\begin{aligned}
f_1(x) &= \frac{1}{x_1^2+x_2^2+1},\\
f_2(x) &= x_1^2+3x_2^2+1.
\end{aligned}
```

### VU2

The objectives are

```math
\begin{aligned}
f_1(x) &= x_1+x_2+1,\\
f_2(x) &= x_1^2+2x_2-1.
\end{aligned}
```

## Usage

```jldoctest vu_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = VU1();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[1]))
(2, (2, 2), 2, (2, 2))
```

## Constructor reference

```@docs
MultiObjectiveProblems.VU1
MultiObjectiveProblems.VU2
```
