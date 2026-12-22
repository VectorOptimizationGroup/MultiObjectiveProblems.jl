"""
    MMR1()

Construct the fixed two-variable, two-objective `MMR1` problem.

The variables are bounded by `0.1 <= x[1] <= 1.0` and
`0.0 <= x[2] <= 1.0`. An analytical Jacobian and objective Hessians are
registered.
"""
function MMR1()
    meta = META["MMR1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        t1 = exp(-((x[2] - T(0.6)) / T(0.4))^2)
        t2 = exp(-((x[2] - T(0.2)) / T(0.04))^2)
        g = T(2) - T(0.8) * t1 - t2
        return g / x[1]
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = one(T)
        grad[2] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        t1 = exp(-((x[2] - T(0.6)) / T(0.4))^2)
        t2 = exp(-((x[2] - T(0.2)) / T(0.04))^2)
        g = T(2) - T(0.8) * t1 - t2
        grad[1] = -g / x[1]^2
        # Constants as in g: 2*0.8/0.4^2 (= 10) and 2/0.04^2 (= 1250).
        grad[2] = ((T(2) * T(0.8) / T(0.4) / T(0.4)) * t1 * (x[2] - T(0.6)) +
                   (T(2) / T(0.04) / T(0.04)) * t2 * (x[2] - T(0.2))) / x[1]
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    # f2 = g(x2) / x1. The derivatives of g keep the constants of `f`
    # (0.8, 0.4, 0.04), as the Jacobian does.
    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        u1 = (x[2] - T(0.6)) / T(0.4)
        u2 = (x[2] - T(0.2)) / T(0.04)
        t1 = exp(-u1^2)
        t2 = exp(-u2^2)
        g = T(2) - T(0.8) * t1 - t2
        dg = T(2) * T(0.8) * u1 * t1 / T(0.4) + T(2) * u2 * t2 / T(0.04)
        d2g = T(2) * T(0.8) * (one(T) - T(2) * u1^2) * t1 / T(0.4) / T(0.4) +
              T(2) * (one(T) - T(2) * u2^2) * t2 / T(0.04) / T(0.04)
        H[1, 1] = T(2) * g / x[1]^3
        H[1, 2] = -dg / x[1]^2
        H[2, 1] = H[1, 2]
        H[2, 2] = d2g / x[1]
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = ([0.1, 0.0], [1.0, 1.0]),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    MMR2()

Construct the fixed two-variable, two-objective `MMR2` problem.

The variables are bounded in `[0, 1]^2`. An analytical Jacobian and objective
Hessians are registered.
"""
function MMR2()
    meta = META["MMR2"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        a = one(T) + T(10) * x[2]
        faux = x[1] / a
        angle = T(8) * T(π) * x[1]
        return (one(T) - faux^2 - faux * sin(angle)) * a
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = one(T)
        grad[2] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a = one(T) + T(10) * x[2]
        faux = x[1] / a
        angle = T(8) * T(π) * x[1]
        sin_angle = sin(angle)
        cos_angle = cos(angle)

        grad[1] = a * (
            -T(2) * faux / a -
            sin_angle / a -
            T(8) * T(π) * faux * cos_angle
        )
        grad[2] = T(10) * (one(T) - faux^2 - faux * sin_angle) +
                  a * (T(20) * faux * x[1] / a^2 + T(10) * x[1] * sin_angle / a^2)
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    # f2 = a - x1^2 / a - x1 * sin(8 pi x1), with a = 1 + 10 x2.
    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a = one(T) + T(10) * x[2]
        faux = x[1] / a
        c = T(8) * T(π)
        angle = c * x[1]
        sin_angle = sin(angle)
        cos_angle = cos(angle)
        H[1, 1] = -T(2) / a - T(2) * c * cos_angle + c^2 * x[1] * sin_angle
        H[1, 2] = T(20) * faux / a
        H[2, 1] = H[1, 2]
        H[2, 2] = -T(200) * faux^2 / a
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    MMR3()

Construct the fixed two-variable, two-objective `MMR3` problem.

The variables are bounded in `[-1, 1]^2`. An analytical Jacobian and objective
Hessians are registered.
"""
function MMR3()
    meta = META["MMR3"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]^3
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return (x[2] - x[1])^3
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(3) * x[1]^2
        grad[2] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        t = (x[2] - x[1])^2
        grad[1] = -T(3) * t
        grad[2] = T(3) * t
        return grad
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = T(6) * x[1]
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s = T(6) * (x[2] - x[1])
        H[1, 1] = s
        H[1, 2] = -s
        H[2, 1] = H[1, 2]
        H[2, 2] = s
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (fill(-1.0, n), fill(1.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    MMR4()

Construct the fixed three-variable, two-objective `MMR4` problem.

The variables are bounded in `[0, 4]^3`. An analytical Jacobian and objective
Hessians are registered.
"""
function MMR4()
    meta = META["MMR4"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        den = T(2) * x[1] + x[2] + T(2) * x[3] + one(T)
        return x[1] - T(2) * x[2] - x[3] - T(36) / den
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return -T(3) * x[1] + x[2] - x[3]
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        t = (T(2) * x[1] + x[2] + T(2) * x[3] + one(T))^2
        grad[1] = one(T) + T(72) / t
        grad[2] = -T(2) + T(36) / t
        grad[3] = -one(T) + T(72) / t
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = -T(3)
        grad[2] = one(T)
        grad[3] = -one(T)
        return grad
    end

    # f1 = x1 - 2 x2 - x3 - 36 / den, den = w' x + 1 with w = (2, 1, 2):
    # the Hessian is -72 w w' / den^3.
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s = T(72) / (T(2) * x[1] + x[2] + T(2) * x[3] + one(T))^3
        H[1, 1] = -T(4) * s
        H[1, 2] = -T(2) * s
        H[1, 3] = -T(4) * s
        H[2, 2] = -s
        H[2, 3] = -T(2) * s
        H[3, 3] = -T(4) * s
        H[2, 1] = H[1, 2]
        H[3, 1] = H[1, 3]
        H[3, 2] = H[2, 3]
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (zeros(n), fill(4.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    MMR5(; nvar::Int = 100)

Construct the two-objective `MMR5` problem.

Requires `nvar >= 1`. Each variable is bounded in `[-5, 5]`. The objectives are
those of `QV1`. An analytical Jacobian and objective Hessians are registered.

The Jacobian and Hessian rows are undefined at `x == zeros(nvar)` (row 1) and
`x == fill(1.5, nvar)` (row 2). Evaluating the corresponding row throws a
`DomainError`; objective values and the other row remain defined.
"""
function MMR5(; nvar::Int = 100)
    n = nvar
    n >= 1 || throw(ArgumentError("nvar must be at least 1 for MMR5"))
    # Same objectives as `QV1` (`src/problems/qv1998.jl`), in another box.
    return _qv_problem(META["MMR5"].name, n, 5.0)
end
