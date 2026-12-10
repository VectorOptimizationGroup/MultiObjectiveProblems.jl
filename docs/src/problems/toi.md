# Toint (Toi)

The `Toi` names retain the numbering of four problems in the partially separable
test collection of Ph. L. Toint [Toi1983](@cite). In that source each numbered
problem is a single-objective, unconstrained problem whose objective is the sum
of *element functions*, listed individually in the problem description. Mita,
Fukuda, and Yamashita [Mita2019](@cite) report multiobjective formulations based
on four of these problems in Appendix A of their numerical study, taking the
element functions of a problem as the objectives of a vector-valued problem and
adding box constraints, since the originals are unconstrained. The constructors
in MultiObjectiveProblems.jl follow those formulations, and restore the variable dimension
of the original collection for `Toi8`, `Toi9`, and `Toi10`.

The two sources name the problems differently; the package keeps Toint's
numbering.

| Constructor | [Toi1983](@cite) | [Mita2019](@cite) |
|:---|:---|:---|
| `Toi4` | Problem 4 | Toint (TOI4) |
| `Toi8` | Problem 8, TRIDIA | TRIDIA |
| `Toi9` | Problem 9, Shifted TRIDIA | Shifted TRIDIA |
| `Toi10` | Problem 10, Rosenbrock | Rosenbrock |

## Overview

`Toi4` has fixed dimensions: it has two element functions in [Toi1983](@cite)
and therefore two objectives, matching the instance of [Mita2019](@cite).

`Toi8`, `Toi9`, and `Toi10` are stated for a variable dimension in
[Toi1983](@cite), and the constructors accept `nvar >= 2` and couple the
dimensions accordingly: `nobj = nvar` for `Toi8` and `Toi9`, and
`nobj = nvar - 1` for `Toi10`. Their defaults reproduce the instances
of [Mita2019](@cite), namely `nvar = 3` for `Toi8` and `nvar = 4` for the other two.

| Problem | Dimension behavior | Configurable parameters | Default `nvar` | Default `nobj` | Lower bound | Upper bound |
|:---|:---|:---|---:|---:|---:|---:|
| `Toi4` | Fixed | — | 4 | 2 | -2 | 5 |
| `Toi8` | Coupled | `nvar >= 2`, with `nobj = nvar` | 3 | 3 | -1 | 1 |
| `Toi9` | Coupled | `nvar >= 2`, with `nobj = nvar` | 4 | 4 | -1 | 1 |
| `Toi10` | Coupled | `nvar >= 2`, with `nobj = nvar - 1` | 4 | 3 | -2 | 2 |

Analytical Jacobians and objective Hessians are registered for all four
constructors. The objective Hessians of `Toi4`, `Toi8`, and `Toi9` are
constant. The catalog metadata classifies every objective in each default
instance as not strictly convex (`:not_strictly_convex`).

## Mathematical formulations

### Toi4

Let ``F:\mathbb{R}^4\to\mathbb{R}^2`` be defined by ``F(x)=(f_1(x),f_2(x))``. The objectives are

```math
\begin{aligned}
f_1(x) &= x_1^2+x_2^2+1,\\
f_2(x) &= 0.5\left[(x_1-x_2)^2+(x_3-x_4)^2\right]+1.
\end{aligned}
```

The registered objective Hessians are

```math
\nabla^2 f_1(x)=\begin{bmatrix}2&0&0&0\\0&2&0&0\\0&0&0&0\\0&0&0&0\end{bmatrix},
\qquad
\nabla^2 f_2(x)=\begin{bmatrix}1&-1&0&0\\-1&1&0&0\\0&0&1&-1\\0&0&-1&1\end{bmatrix}.
```

### Toi8 — TRIDIA

For ``n\geq2``, let ``F:\mathbb{R}^n\to\mathbb{R}^n`` be defined by
``F(x)=(f_1(x),\ldots,f_n(x))``. The objectives are

```math
\begin{aligned}
f_1(x) &= (2x_1-1)^2,\\
f_i(x) &= i(2x_{i-1}-x_i)^2,\qquad i=2,\ldots,n.
\end{aligned}
```

The registered objective Hessians are constant. The only nonzero entry of
``\nabla^2 f_1`` is ``[\nabla^2 f_1]_{11}=8``; for ``i=2,\ldots,n``, the only
nonzero entries of ``\nabla^2 f_i`` lie in rows and columns ``i-1`` and ``i``:

```math
\left[\nabla^2 f_i\right]_{i-1,i-1}=8i,\qquad
\left[\nabla^2 f_i\right]_{i-1,i}=\left[\nabla^2 f_i\right]_{i,i-1}=-4i,\qquad
\left[\nabla^2 f_i\right]_{ii}=2i.
```

### Toi9 — Shifted TRIDIA

For ``n\geq2``, let ``F:\mathbb{R}^n\to\mathbb{R}^n`` be defined by
``F(x)=(f_1(x),\ldots,f_n(x))``. The objectives are

```math
\begin{aligned}
f_1(x) &= (2x_1-1)^2+x_2^2,\\
f_i(x) &= i(2x_{i-1}-x_i)^2-(i-1)x_{i-1}^2+ix_i^2,\qquad i=2,\ldots,n-1,\\
f_n(x) &= n(2x_{n-1}-x_n)^2-(n-1)x_{n-1}^2.
\end{aligned}
```

The middle range is empty when ``n=2``, in which case ``F=(f_1,f_2)`` with
``f_2`` given by the last expression.

The registered objective Hessians are constant. The only nonzero entries of
``\nabla^2 f_1`` are ``[\nabla^2 f_1]_{11}=8`` and ``[\nabla^2 f_1]_{22}=2``;
for ``i=2,\ldots,n``, the only nonzero entries of ``\nabla^2 f_i`` lie in rows
and columns ``i-1`` and ``i``:

```math
\begin{aligned}
\left[\nabla^2 f_i\right]_{i-1,i-1}&=8i-2(i-1),&
\left[\nabla^2 f_i\right]_{i-1,i}=\left[\nabla^2 f_i\right]_{i,i-1}&=-4i,&
\left[\nabla^2 f_i\right]_{ii}&=4i,&& i=2,\ldots,n-1,\\
\left[\nabla^2 f_n\right]_{n-1,n-1}&=8n-2(n-1),&
\left[\nabla^2 f_n\right]_{n-1,n}=\left[\nabla^2 f_n\right]_{n,n-1}&=-4n,&
\left[\nabla^2 f_n\right]_{nn}&=2n.&&
\end{aligned}
```

### Toi10 — Rosenbrock

For ``n\geq2``, let ``F:\mathbb{R}^n\to\mathbb{R}^{n-1}`` be defined by
``F(x)=(f_1(x),\ldots,f_{n-1}(x))``. The objectives are

```math
f_i(x)=100\left(x_{i+1}-x_i^2\right)^2+\left(x_{i+1}-1\right)^2,
\qquad i=1,\ldots,n-1.
```

With ``d_i=x_{i+1}-x_i^2``, the only nonzero entries of the registered objective
Hessian ``\nabla^2 f_i`` lie in rows and columns ``i`` and ``i+1``:

```math
\left[\nabla^2 f_i\right]_{ii}=800x_i^2-400d_i,\qquad
\left[\nabla^2 f_i\right]_{i,i+1}=\left[\nabla^2 f_i\right]_{i+1,i}=-400x_i,\qquad
\left[\nabla^2 f_i\right]_{i+1,i+1}=202.
```

## Usage

```jldoctest toi_usage
julia> using MultiObjectiveProblems

julia> using Random

julia> prob = Toi9(nvar = 4);

julia> lower, upper = recommended_bounds(prob);

julia> rng = MersenneTwister(1234);

julia> α = rand(rng, prob.nvar);

julia> x = lower .+ α .* (upper .- lower);

julia> values = eval_f(prob, x);

julia> J = eval_jacobian(prob, x);

julia> H = eval_hessian(prob, x);

julia> (length(values), size(J), length(H), size(H[1]))
(4, (4, 4), 4, (4, 4))
```

## Constructor reference

```@docs
MultiObjectiveProblems.Toi4
MultiObjectiveProblems.Toi8
MultiObjectiveProblems.Toi9
MultiObjectiveProblems.Toi10
```
