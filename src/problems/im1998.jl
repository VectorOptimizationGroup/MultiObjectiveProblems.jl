"""
    IM1()

Construct the fixed two-variable, two-objective `IM1` problem.

The first variable is bounded in `[1, 4]`, and the second in `[1, 2]`. An
analytical Jacobian and objective Hessians are registered.
"""
function IM1()
    meta = META["IM1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return T(2) * sqrt(x[1])
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1] * (one(T) - x[2]) + T(5)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = one(T) / sqrt(x[1])
        grad[2] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = one(T) - x[2]
        grad[2] = -x[1]
        return grad
    end

    # f1 = 2 sqrt(x1): H11 = -x1^(-3/2) / 2, singular only at x1 = 0, outside
    # the box (x1 >= 1); no guard, as for the Jacobian.
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = -one(T) / (T(2) * x[1] * sqrt(x[1]))
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        H[1, 1] = zero(T)
        H[1, 2] = -one(T)
        H[2, 1] = -one(T)
        H[2, 2] = zero(T)
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = ([1.0, 1.0], [4.0, 2.0]),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end
