# Socha–Kisiel-Dorohinicki (SK)

This family is represented by the `SK1` and `SK2` constructors. Socha and
Kisiel-Dorohinicki used both problems as test cases in "Agent-based
evolutionary multiobjective optimisation" [SK2002](@cite). Huband et al. later
cataloged them under the `SK1` and `SK2` names in Table XVI
[Huband2006](@cite).

!!! warning "Optimization convention"
    Both problems are stated as maximization problems: Huband et al. list every
    objective of `SK1` and `SK2` with a `Max.` qualifier
    [Huband2006](@cite). MultiObjectiveProblems.jl follows its minimization convention by
    implementing the negative of each source objective. This preserves the
    Pareto-optimal decision set, while reflecting the Pareto front through the
    origin. Values in the source maximization convention are obtained as
    `-eval_f(prob, x)`.

!!! note "Corrected SK1 formulation"
    Huband et al. identify the second objective of `SK1` as containing a
    typographical error in [SK2002](@cite) and give the corrected formulation
    in Table XVI [Huband2006](@cite). `SK1` implements the corrected version.
    `SK2` requires no such correction.

## Overview

Both problems have fixed dimensions and are unconstrained.

| Problem | `nvar` | `nobj` | Registered bounds | Recommended working box |
|:---|---:|---:|:---|:---|
| `SK1` | 1 | 2 | None | ``[-100,100]`` |
| `SK2` | 4 | 2 | None | ``[-10,10]^4`` |

An analytical Jacobian and objective Hessians are registered for both problems.
The catalog metadata classifies both objectives of `SK1` as not
strictly convex (`:not_strictly_convex`); for `SK2` it classifies ``f_1`` as
strictly convex (`:strictly_convex`) and ``f_2`` as not strictly convex
(`:not_strictly_convex`).

## Mathematical formulations

The formulas below describe the minimization objectives implemented by the
constructors, that is, the negatives of the corrected source objectives.

### SK1

Let ``F:\mathbb{R}\to\mathbb{R}^2`` be the implemented minimization vector
``F(x)=(f_1(x),f_2(x))``, where ``x = (x_1)``. Its components are the quartic
polynomials

```math
\begin{aligned}
f_1(x) &= x_1^4 + 3x_1^3 - 10x_1^2 - 10x_1 - 10,\\
f_2(x) &= 0.5\,x_1^4 - 2x_1^3 - 10x_1^2 + 10x_1 - 5.
\end{aligned}
```

The registered objective Hessians are

```math
\begin{aligned}
\nabla^2 f_1(x) &= 12x_1^2 + 18x_1 - 20,\\
\nabla^2 f_2(x) &= 6x_1^2 - 12x_1 - 20.
\end{aligned}
```

### SK2

Let ``F:\mathbb{R}^4\to\mathbb{R}^2`` be the implemented minimization vector
``F(x)=(f_1(x),f_2(x))``, where ``x = (x_1,x_2,x_3,x_4)``. Its components are

```math
\begin{aligned}
f_1(x) &= (x_1-2)^2 + (x_2+3)^2 + (x_3-5)^2 + (x_4-4)^2 - 5,\\
f_2(x) &= -\frac{\sin(x_1)+\sin(x_2)+\sin(x_3)+\sin(x_4)}
              {1 + \dfrac{x_1^2+x_2^2+x_3^2+x_4^2}{100}}.
\end{aligned}
```

With ``N(x)=\sum_{k=1}^{4}\sin(x_k)`` and
``D(x)=1+\frac{1}{100}\sum_{k=1}^{4}x_k^2``, the registered objective Hessians
are ``\nabla^2 f_1(x)=2I_4`` and, for ``i,j=1,\ldots,4``,

```math
\left[\nabla^2 f_2(x)\right]_{ij}
= \delta_{ij}\left(\frac{\sin(x_i)}{D}+\frac{N}{50D^2}\right)
+ \frac{x_j\cos(x_i)+x_i\cos(x_j)}{50D^2}
- \frac{N x_i x_j}{1250D^3},
```

where ``\delta_{ij}`` is the Kronecker delta.

## Usage

```jldoctest sk_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = SK1();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> source_values = -values;  # values in the source maximization convention

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> prob2 = SK2();

julia> lower2, upper2 = recommended_bounds(prob2);

julia> α2 = rand(rng, prob2.nvar);

julia> y = lower2 .+ α2 .* (upper2 .- lower2);

julia> values2 = eval_f(prob2, y);

julia> J2 = eval_jacobian(prob2, y);

julia> H2 = eval_hessian(prob2, y);

julia> (length(values), size(J), length(source_values), length(values2), size(J2))
(2, (2, 1), 2, 2, (2, 4))

julia> (length(H), size(H[1]), length(H2), size(H2[2]))
(2, (1, 1), 2, (4, 4))
```

## Constructor reference

```@docs
MultiObjectiveProblems.SK1
MultiObjectiveProblems.SK2
```
