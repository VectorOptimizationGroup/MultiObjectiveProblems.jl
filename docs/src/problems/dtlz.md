# Deb–Thiele–Laumanns–Zitzler (DTLZ)

This family comprises `DTLZ1` through `DTLZ5`. These test problems are described
in Chapter 6, “Scalable Test Problems for Evolutionary Multiobjective
Optimization,” pages 105–145 of *Evolutionary Multiobjective Optimization:
Theoretical Advances and Applications* [DTLZ2005](@cite).

## Overview

For all five constructors, `k >= 1`, `nobj >= 2`, and `nvar = k + nobj - 1`.
The public keyword is `nobj` by package convention; the mathematical
formulation below retains the usual `m`, with `m = nobj`. Here, `k` is the
number of trailing variables `x_m, ..., x_n` used by `g(x)`; equivalently,
`k = nvar - m + 1`. The first `m - 1` variables
determine the objective trade-off, whereas these `k` variables determine
`g(x)`. Thus, `k` changes the number of decision variables without changing
the number of objectives. DTLZ4 additionally requires `alpha > 0`. The default
dimensions and componentwise bounds are shown below.

| Problem | `k` | `nobj` | `alpha` | `nvar` | Lower bound | Upper bound |
|:---|---:|---:|---:|---:|---:|---:|
| `DTLZ1` | 5 | 3 | — | 7 | 0.0 | 1.0 |
| `DTLZ2` | 10 | 3 | — | 12 | 0.0 | 1.0 |
| `DTLZ3` | 10 | 3 | — | 12 | 0.0 | 1.0 |
| `DTLZ4` | 10 | 3 | 100.0 | 12 | 0.0 | 1.0 |
| `DTLZ5` | 10 | 5 | — | 14 | 0.0 | 1.0 |

Analytical Jacobians and objective Hessians are registered for all five
constructors. The catalog metadata classifies every objective in `DTLZ1` through `DTLZ5`
as not strictly convex (`:not_strictly_convex`). This is distinct from
`nothing`, which indicates that strict-convexity information is not available
for a problem.

!!! warning "DTLZ4 Jacobian and Hessian domain"
    In `DTLZ4`, objective ``f_i`` contains
    ``\cos(\pi x_a^\alpha/2)`` for ``a \le m-i`` and
    ``\sin(\pi x_a^\alpha/2)`` for ``a = m-i+1``. On the face
    ``x_a = 0`` the objective values remain defined, but, depending on
    ``\alpha``, the one-sided derivatives in ``x_a`` diverge: near
    ``x_a = 0``, the cosine factor behaves as
    ``1 - (\pi^2/8)x_a^{2\alpha}`` and the sine factor as
    ``(\pi/2)x_a^\alpha``.

    | Factor in row ``i`` | Jacobian row throws at ``x_a = 0`` | Hessian row throws at ``x_a = 0`` |
    |:---|:---|:---|
    | cosine (``a \le m-i``) | ``\alpha < 1/2`` | ``\alpha < 1``, ``\alpha \ne 1/2`` |
    | sine (``a = m-i+1``) | ``\alpha < 1`` | ``\alpha < 2``, ``\alpha \ne 1`` |

    In those cases, `eval_jacobian_row(prob, x, i)` or
    `eval_hessian_row(prob, x, i)` throws a `DomainError`, and so do the full
    `eval_jacobian(prob, x)` and `eval_hessian(prob, x)` calls; the rows that
    do not involve a divergent derivative remain available. In the other
    cases, the derivatives at the face are the finite one-sided limits. The
    default ``\alpha = 100`` gives finite Jacobians and Hessians on the whole
    box, as do `DTLZ1`, `DTLZ2`, `DTLZ3` and `DTLZ5`.

## Mathematical formulations

The formulas below describe the objective functions implemented by the
constructors. For each problem, let ``F:\mathbb{R}^n \to \mathbb{R}^m`` be
defined by ``F(x)=(f_1(x),\ldots,f_m(x))``, where ``n = k + m - 1``.

### DTLZ1

The objectives are

```math
\begin{aligned}
f_1(x) &= \frac{1}{2}(1+g(x))x_1x_2\cdots x_{m-1},\\
f_2(x) &= \frac{1}{2}(1+g(x))x_1x_2\cdots x_{m-2}(1-x_{m-1}),\\
&\ \vdots\\
f_{m-1}(x) &= \frac{1}{2}(1+g(x))x_1(1-x_2),\\
f_m(x) &= \frac{1}{2}(1+g(x))(1-x_1).
\end{aligned}
```

where

```math
g(x) = 100\left[k + \sum_{r=m}^{n}
\left((x_r-0.5)^2-\cos\left(20\pi(x_r-0.5)\right)\right)\right].
```

### DTLZ2

The objectives are

```math
\begin{aligned}
f_1(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\cos\left(\frac{\pi x_2}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-1}}{2}\right),\\
f_2(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\cos\left(\frac{\pi x_2}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-2}}{2}\right)
\sin\left(\frac{\pi x_{m-1}}{2}\right),\\
&\ \vdots\\
f_{m-1}(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\sin\left(\frac{\pi x_2}{2}\right),\\
f_m(x) &= (1+g(x))\sin\left(\frac{\pi x_1}{2}\right).
\end{aligned}
```

where

```math
g(x) = \sum_{r=m}^{n}(x_r-0.5)^2.
```

### DTLZ3

The objectives are

```math
\begin{aligned}
f_1(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\cos\left(\frac{\pi x_2}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-1}}{2}\right),\\
f_2(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\cos\left(\frac{\pi x_2}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-2}}{2}\right)
\sin\left(\frac{\pi x_{m-1}}{2}\right),\\
&\ \vdots\\
f_{m-1}(x) &= (1+g(x))\cos\left(\frac{\pi x_1}{2}\right)
\sin\left(\frac{\pi x_2}{2}\right),\\
f_m(x) &= (1+g(x))\sin\left(\frac{\pi x_1}{2}\right).
\end{aligned}
```

where

```math
g(x) = 100\left[k + \sum_{r=m}^{n}
\left((x_r-0.5)^2-\cos\left(20\pi(x_r-0.5)\right)\right)\right].
```

### DTLZ4

The objectives are

```math
\begin{aligned}
f_1(x) &= (1+g(x))\cos\left(\frac{\pi x_1^\alpha}{2}\right)
\cos\left(\frac{\pi x_2^\alpha}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-1}^\alpha}{2}\right),\\
f_2(x) &= (1+g(x))\cos\left(\frac{\pi x_1^\alpha}{2}\right)
\cos\left(\frac{\pi x_2^\alpha}{2}\right)\cdots
\cos\left(\frac{\pi x_{m-2}^\alpha}{2}\right)
\sin\left(\frac{\pi x_{m-1}^\alpha}{2}\right),\\
&\ \vdots\\
f_{m-1}(x) &= (1+g(x))\cos\left(\frac{\pi x_1^\alpha}{2}\right)
\sin\left(\frac{\pi x_2^\alpha}{2}\right),\\
f_m(x) &= (1+g(x))\sin\left(\frac{\pi x_1^\alpha}{2}\right).
\end{aligned}
```

where

```math
g(x) = \sum_{r=m}^{n}(x_r-0.5)^2.
```

### DTLZ5

The objectives are

```math
\begin{aligned}
f_1(x) &= (1+g(x))\cos(\theta_1)\cos(\theta_2)\cdots
\cos(\theta_{m-1}),\\
f_2(x) &= (1+g(x))\cos(\theta_1)\cos(\theta_2)\cdots
\cos(\theta_{m-2})\sin(\theta_{m-1}),\\
&\ \vdots\\
f_{m-1}(x) &= (1+g(x))\cos(\theta_1)\sin(\theta_2),\\
f_m(x) &= (1+g(x))\sin(\theta_1).
\end{aligned}
```

where

```math
\theta_1 = \frac{\pi x_1}{2},
\qquad
\theta_j = \frac{\pi}{4(1+g(x))}\left(1+2g(x)x_j\right),
\quad j=2,\ldots,m-1,
```

and

```math
g(x) = \sum_{r=m}^{n}(x_r-0.5)^2.
```

!!! note "DTLZ5 angle convention"
    The technical report [DTLZ2001](@cite) and book chapter [DTLZ2005](@cite)
    combine an angular definition of ``\theta_j`` with the normalized form
    ``\cos(\pi\theta_j/2)``, mixing two angle conventions. This package follows
    the reference implementation distributed by the authors: ``\theta_j``
    denotes the angle itself, and the objectives use ``\cos(\theta_j)`` and
    ``\sin(\theta_j)``.

## Usage

```jldoctest dtlz_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = DTLZ2();

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> Hs = eval_hessian(prob, x);

julia> (length(values), size(J), length(Hs), size(Hs[1]))
(3, (3, 12), 3, (12, 12))
```

## Constructor reference

```@docs
MultiObjectiveProblems.DTLZ1
MultiObjectiveProblems.DTLZ2
MultiObjectiveProblems.DTLZ3
MultiObjectiveProblems.DTLZ4
MultiObjectiveProblems.DTLZ5
```
