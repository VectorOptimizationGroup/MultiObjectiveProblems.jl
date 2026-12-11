"""
    DGO0()

Construct the fixed one-variable, two-objective `DGO0` problem.

The variable is bounded in `[-4, 6]`. An analytical Jacobian and objective
Hessians are registered.
"""
function DGO0()
    meta = META["DGO0"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]^2
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return (x[1] - T(2))^2
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(2) * x[1]
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(2) * (x[1] - T(2))
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = T(2)
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = T(2)
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (fill(-4.0, n), fill(6.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    DGO1()

Construct the fixed one-variable, two-objective `DGO1` problem.

The variable is bounded in `[-10, 13]`. An analytical Jacobian and objective
Hessians are registered.
"""
function DGO1()
    meta = META["DGO1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return sin(x[1])
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return sin(x[1] + T(0.7))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = cos(x[1])
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = cos(x[1] + T(0.7))
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = -sin(x[1])
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = -sin(x[1] + T(0.7))
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (fill(-10.0, n), fill(13.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    DGO2()

Construct the fixed one-variable, two-objective `DGO2` problem.

The variable is bounded in `[-9, 9]`. An analytical Jacobian and objective
Hessians are registered. The second objective is not differentiable at the
bounds `x₁ = ±9`, where its derivatives diverge: there, the second Jacobian and
Hessian rows throw a `DomainError`. Objective values and the first rows remain
defined.
"""
function DGO2()
    meta = META["DGO2"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]^2
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return T(9) - sqrt(T(81) - x[1]^2)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(2) * x[1]
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        abs(x[1]) < T(9) || throw(DomainError(
            x[1],
            "DGO2 Jacobian row 2 requires |x₁| < 9; " *
            "its x₁ derivative is undefined at |x₁| = 9.",
        ))

        # 81 - x₁² as (9 - x₁)(9 + x₁), as in the Hessian: no cancellation near |x₁| = 9.
        grad[1] = x[1] / sqrt((T(9) - x[1]) * (T(9) + x[1]))
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = T(2)
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        abs(x[1]) < T(9) || throw(DomainError(
            x[1],
            "DGO2 Hessian row 2 requires |x₁| < 9; " *
            "its x₁ derivatives are undefined at |x₁| = 9.",
        ))

        # 81 - x₁² as (9 - x₁)(9 + x₁): no cancellation near |x₁| = 9.
        u = (T(9) - x[1]) * (T(9) + x[1])
        H[1, 1] = T(81) / (u * sqrt(u))
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (fill(-9.0, n), fill(9.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end