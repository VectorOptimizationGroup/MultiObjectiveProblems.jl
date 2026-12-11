"""
    TKLY1()

Construct the fixed four-variable, two-objective `TKLY1` problem.

The first variable is bounded in `[0.1, 1]` and the remaining ones in
`[0, 1]`. An analytical Jacobian and objective Hessians are registered.
"""
function TKLY1()
    meta = META["TKLY1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    A = function (z::T) where {T <: AbstractFloat}
        u1 = (z - T(0.1)) / T(0.004)
        u2 = (z - T(0.9)) / T(0.4)
        return T(2) - exp(-u1^2) - T(0.8) * exp(-u2^2)
    end

    # Derivative of A, with the constants written as in A: 2/0.004 and
    # 2*0.8/0.4 (in Float64 they round to 500 and 4 exactly; in BigFloat the
    # literal 0.004 makes 2/0.004 differ from 500 by about 2e-17).
    dA = function (z::T) where {T <: AbstractFloat}
        u1 = (z - T(0.1)) / T(0.004)
        u2 = (z - T(0.9)) / T(0.4)
        return (T(2) / T(0.004)) * exp(-u1^2) * u1 +
               (T(2) * T(0.8) / T(0.4)) * exp(-u2^2) * u2
    end

    # First and second derivatives of A for the Hessian of f2, with the
    # constants as in A: du1/dz = 1/0.004 and du2/dz = 1/0.4. The first
    # derivative is recomputed here so that it shares the exponentials with
    # the second.
    dA_d2A = function (z::T) where {T <: AbstractFloat}
        u1 = (z - T(0.1)) / T(0.004)
        u2 = (z - T(0.9)) / T(0.4)
        e1 = exp(-u1^2)
        e2 = T(0.8) * exp(-u2^2)
        d1 = T(2) * e1 * u1 / T(0.004) + T(2) * e2 * u2 / T(0.4)
        d2 = T(2) * e1 * (one(T) - T(2) * u1^2) / T(0.004) / T(0.004) +
             T(2) * e2 * (one(T) - T(2) * u2^2) / T(0.4) / T(0.4)
        return d1, d2
    end

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return A(x[2]) * A(x[3]) * A(x[4]) / x[1]
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = one(T)
        grad[2] = zero(T)
        grad[3] = zero(T)
        grad[4] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a2 = A(x[2])
        a3 = A(x[3])
        a4 = A(x[4])
        numerator = a2 * a3 * a4
        grad[1] = -numerator / x[1]^2
        grad[2] = dA(x[2]) * a3 * a4 / x[1]
        grad[3] = a2 * dA(x[3]) * a4 / x[1]
        grad[4] = a2 * a3 * dA(x[4]) / x[1]
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    # f2 = A(x2) A(x3) A(x4) / x1: every entry is written.
    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a2 = A(x[2])
        a3 = A(x[3])
        a4 = A(x[4])
        d2, s2 = dA_d2A(x[2])
        d3, s3 = dA_d2A(x[3])
        d4, s4 = dA_d2A(x[4])
        x1 = x[1]
        numerator = a2 * a3 * a4
        H[1, 1] = T(2) * numerator / x1^3
        H[1, 2] = -d2 * a3 * a4 / x1^2
        H[2, 1] = H[1, 2]
        H[1, 3] = -a2 * d3 * a4 / x1^2
        H[3, 1] = H[1, 3]
        H[1, 4] = -a2 * a3 * d4 / x1^2
        H[4, 1] = H[1, 4]
        H[2, 2] = s2 * a3 * a4 / x1
        H[3, 3] = a2 * s3 * a4 / x1
        H[4, 4] = a2 * a3 * s4 / x1
        H[2, 3] = d2 * d3 * a4 / x1
        H[3, 2] = H[2, 3]
        H[2, 4] = d2 * a3 * d4 / x1
        H[4, 2] = H[2, 4]
        H[3, 4] = a2 * d3 * d4 / x1
        H[4, 3] = H[3, 4]
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = ([0.1, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end
