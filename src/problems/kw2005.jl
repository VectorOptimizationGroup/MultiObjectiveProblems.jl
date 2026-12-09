"""
    KW2()

Construct the fixed two-variable, two-objective `KW2` problem.

Kim and de Weck formulate Example 2 as maximizing `J(x)`; this constructor
minimizes `F(x) = -J(x)`. The Pareto-optimal decision set is preserved, while
reported objective values are sign-reversed. The variables are bounded in
`[-3, 3]^2`. An analytical Jacobian and objective Hessians are registered.
"""
function KW2()
    meta = META["KW2"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        term1 = -T(3) * (one(T) - x[1])^2 * exp(-x[1]^2 - (x[2] + one(T))^2)
        term2 = T(10) * (x[1] / T(5) - x[1]^3 - x[2]^5) * exp(-x[1]^2 - x[2]^2)
        term3 = T(3) * exp(-(x[1] + T(2))^2 - x[2]^2)
        term4 = -T(0.5) * (T(2) * x[1] + x[2])
        return term1 + term2 + term3 + term4
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        term1 = -T(3) * (one(T) + x[2])^2 * exp(-x[2]^2 - (one(T) - x[1])^2)
        term2 = T(10) * (-x[2] / T(5) + x[2]^3 + x[1]^5) * exp(-x[1]^2 - x[2]^2)
        term3 = T(3) * exp(-(T(2) - x[2])^2 - x[1]^2)
        return term1 + term2 + term3
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(6) * (one(T) - x[1]) * exp(-x[1]^2 - (x[2] + one(T))^2) +
                  T(6) * (one(T) - x[1])^2 * exp(-x[1]^2 - (x[2] + one(T))^2) * x[1] +
                  T(10) * (one(T) / T(5) - T(3) * x[1]^2) * exp(-x[1]^2 - x[2]^2) -
                  T(20) * (x[1] / T(5) - x[1]^3 - x[2]^5) * exp(-x[1]^2 - x[2]^2) * x[1] -
                  T(6) * exp(-(x[1] + T(2))^2 - x[2]^2) * (x[1] + T(2)) - one(T)

        grad[2] = T(6) * (one(T) - x[1])^2 * exp(-x[1]^2 - (x[2] + one(T))^2) * (x[2] + one(T)) -
                  T(50) * x[2]^4 * exp(-x[1]^2 - x[2]^2) -
                  T(10) * (x[1] / T(5) - x[1]^3 - x[2]^5) * exp(-x[1]^2 - x[2]^2) * T(2) * x[2] -
                  T(6) * exp(-(x[1] + T(2))^2 - x[2]^2) * x[2] - T(0.5)

        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = -T(6) * (one(T) + x[2])^2 * exp(-x[2]^2 - (one(T) - x[1])^2) * (one(T) - x[1]) +
                  T(50) * x[1]^4 * exp(-x[1]^2 - x[2]^2) -
                  T(20) * (-x[2] / T(5) + x[2]^3 + x[1]^5) * exp(-x[1]^2 - x[2]^2) * x[1] -
                  T(6) * exp(-(T(2) - x[2])^2 - x[1]^2) * x[1]

        grad[2] = -T(6) * (one(T) + x[2]) * exp(-x[2]^2 - (one(T) - x[1])^2) +
                  T(6) * (one(T) + x[2])^2 * exp(-x[2]^2 - (one(T) - x[1])^2) * x[2] +
                  T(10) * (-one(T) / T(5) + T(3) * x[2]^2) * exp(-x[1]^2 - x[2]^2) -
                  T(20) * (-x[2] / T(5) + x[2]^3 + x[1]^5) * exp(-x[1]^2 - x[2]^2) * x[2] +
                  T(6) * exp(-(T(2) - x[2])^2 - x[1]^2) * (T(2) - x[2])

        return grad
    end

    # Each objective is a sum of terms u(x) * exp(phi(x)), with u a polynomial
    # and phi a quadratic whose Hessian is -2I (the linear term of f1 has a zero
    # Hessian). The entries below are the derivatives of the gradient rows
    # above, term by term, grouped by exponential. q and r are the polynomial
    # factors of exp(-x1^2 - x2^2), q1 and r2 their derivatives; the other short
    # names (a, b, c, ...) are local to each closure.
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        ea = exp(-x[1]^2 - (x[2] + one(T))^2)
        eb = exp(-x[1]^2 - x[2]^2)
        ec = exp(-(x[1] + T(2))^2 - x[2]^2)

        a = one(T) - x[1]
        b = x[2] + one(T)
        c = x[1] + T(2)
        q = x[1] / T(5) - x[1]^3 - x[2]^5    # polynomial factor of eb
        q1 = one(T) / T(5) - T(3) * x[1]^2   # its derivative in x[1]

        H[1, 1] = (-T(6) - T(24) * a * x[1] + T(6) * a^2 - T(12) * a^2 * x[1]^2) * ea +
                  (-T(60) * x[1] - T(40) * x[1] * q1 - T(20) * q + T(40) * q * x[1]^2) * eb +
                  (-T(6) + T(12) * c^2) * ec

        H[1, 2] = (-T(12) * a * b - T(12) * a^2 * b * x[1]) * ea +
                  (-T(20) * x[2] * q1 + T(100) * x[1] * x[2]^4 + T(40) * q * x[1] * x[2]) * eb +
                  T(12) * c * x[2] * ec
        H[2, 1] = H[1, 2]

        H[2, 2] = (T(6) * a^2 - T(12) * a^2 * b^2) * ea +
                  (-T(200) * x[2]^3 + T(200) * x[2]^5 - T(20) * q + T(40) * q * x[2]^2) * eb +
                  (-T(6) + T(12) * x[2]^2) * ec
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        ed = exp(-x[2]^2 - (one(T) - x[1])^2)
        eb = exp(-x[1]^2 - x[2]^2)
        ef = exp(-(T(2) - x[2])^2 - x[1]^2)

        c = one(T) + x[2]
        d = one(T) - x[1]
        e = T(2) - x[2]
        r = -x[2] / T(5) + x[2]^3 + x[1]^5    # polynomial factor of eb
        r2 = -one(T) / T(5) + T(3) * x[2]^2   # its derivative in x[2]

        H[1, 1] = (T(6) * c^2 - T(12) * c^2 * d^2) * ed +
                  (T(200) * x[1]^3 - T(200) * x[1]^5 - T(20) * r + T(40) * r * x[1]^2) * eb +
                  (-T(6) + T(12) * x[1]^2) * ef

        H[1, 2] = (-T(12) * c * d + T(12) * c^2 * d * x[2]) * ed +
                  (-T(100) * x[1]^4 * x[2] - T(20) * x[1] * r2 + T(40) * r * x[1] * x[2]) * eb -
                  T(12) * x[1] * e * ef
        H[2, 1] = H[1, 2]

        H[2, 2] = (-T(6) + T(24) * c * x[2] + T(6) * c^2 - T(12) * c^2 * x[2]^2) * ed +
                  (T(60) * x[2] - T(40) * x[2] * r2 - T(20) * r + T(40) * r * x[2]^2) * eb +
                  (-T(6) + T(12) * e^2) * ef
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (fill(-3.0, n), fill(3.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end
