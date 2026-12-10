"""
    SD()

Construct the fixed four-variable, two-objective `SD` problem.

The variables are bounded in `[1, 3] x [sqrt(2), 3]^2 x [1, 3]`, which keeps the
feasible set away from the poles of the second objective. An analytical Jacobian
and objective Hessians are registered.
"""
function SD()
    meta = META["SD"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return T(2) * x[1] + sqrt(T(2)) * (x[2] + x[3]) + x[4]
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sqrt2 = sqrt(T(2))
        return T(2) / x[1] + T(2) * sqrt2 / x[2] + T(2) * sqrt2 / x[3] + T(2) / x[4]
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(2)
        grad[2] = sqrt(T(2))
        grad[3] = sqrt(T(2))
        grad[4] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sqrt2 = sqrt(T(2))
        grad[1] = -T(2) / x[1]^2
        grad[2] = -T(2) * sqrt2 / x[2]^2
        grad[3] = -T(2) * sqrt2 / x[3]^2
        grad[4] = -T(2) / x[4]^2
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    # f2 = sum c_i / x_i: diagonal Hessian 2 c_i / x_i^3, singular only at the
    # poles x_i = 0, outside the box (x_i >= 1); no guard, as for the Jacobian.
    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sqrt2 = sqrt(T(2))
        fill!(H, zero(T))
        H[1, 1] = T(4) / x[1]^3
        H[2, 2] = T(4) * sqrt2 / x[2]^3
        H[3, 3] = T(4) * sqrt2 / x[3]^3
        H[4, 4] = T(4) / x[4]^3
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = ([1.0, sqrt(2.0), sqrt(2.0), 1.0], [3.0, 3.0, 3.0, 3.0]),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end