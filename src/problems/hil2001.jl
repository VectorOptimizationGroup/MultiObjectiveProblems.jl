"""
    Hil1()

Construct Hillermeier's fixed two-variable, two-objective academic problem.

The problem has no registered variable bounds. An analytical Jacobian and
objective Hessians are registered. The objectives are 1-periodic in each
variable, so `[0, 1]^2` covers one complete period; it is the square returned
by `recommended_bounds` and not a variable bound.
"""
function Hil1()
    meta = META["Hil1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * sin(T(2) * T(π) * x[1]) + T(25) * sin(T(2) * T(π) * x[2]))
        b = one(T) + T(0.5) * cos(T(2) * T(π) * x[1])
        return cos(a) * b
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * sin(T(2) * T(π) * x[1]) + T(25) * sin(T(2) * T(π) * x[2]))
        b = one(T) + T(0.5) * cos(T(2) * T(π) * x[1])
        return sin(a) * b
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * sin(T(2) * T(π) * x[1]) + T(25) * sin(T(2) * T(π) * x[2]))
        b = one(T) + T(0.5) * cos(T(2) * T(π) * x[1])

        grad[1] = -T(160) * T(π)^2 / T(360) * cos(T(2) * T(π) * x[1]) * sin(a) * b -
                  T(π) * sin(T(2) * T(π) * x[1]) * cos(a)
        grad[2] = -T(100) * T(π)^2 / T(360) * cos(T(2) * T(π) * x[2]) * sin(a) * b
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * sin(T(2) * T(π) * x[1]) + T(25) * sin(T(2) * T(π) * x[2]))
        b = one(T) + T(0.5) * cos(T(2) * T(π) * x[1])

        grad[1] = T(160) * T(π)^2 / T(360) * cos(T(2) * T(π) * x[1]) * cos(a) * b -
                  T(π) * sin(T(2) * T(π) * x[1]) * sin(a)
        grad[2] = T(100) * T(π)^2 / T(360) * cos(T(2) * T(π) * x[2]) * cos(a) * b
        return grad
    end

    # Hessians: with s_j = sin(2 pi x_j) and c_j = cos(2 pi x_j), the partial
    # derivatives of `a` are a1 = 160 pi^2 / 360 c1, a2 = 100 pi^2 / 360 c2,
    # a11 = -320 pi^3 / 360 s1, a22 = -200 pi^3 / 360 s2 and a12 = 0; those of
    # `b` are b1 = -pi s1 and b11 = -2 pi^2 c1 (`b` depends on x[1] only).
    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s1 = sin(T(2) * T(π) * x[1])
        c1 = cos(T(2) * T(π) * x[1])
        s2 = sin(T(2) * T(π) * x[2])
        c2 = cos(T(2) * T(π) * x[2])
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * s1 + T(25) * s2)
        b = one(T) + T(0.5) * c1
        a1 = T(160) * T(π)^2 / T(360) * c1
        a2 = T(100) * T(π)^2 / T(360) * c2
        a11 = -T(320) * T(π)^3 / T(360) * s1
        a22 = -T(200) * T(π)^3 / T(360) * s2
        b1 = -T(π) * s1
        b11 = -T(2) * T(π)^2 * c1
        ca = cos(a)
        sa = sin(a)

        h12 = -a2 * (ca * a1 * b + sa * b1)
        H[1, 1] = -ca * (a1^2 * b - b11) - sa * (a11 * b + T(2) * a1 * b1)
        H[1, 2] = h12
        H[2, 1] = h12
        H[2, 2] = -b * (ca * a2^2 + sa * a22)
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s1 = sin(T(2) * T(π) * x[1])
        c1 = cos(T(2) * T(π) * x[1])
        s2 = sin(T(2) * T(π) * x[2])
        c2 = cos(T(2) * T(π) * x[2])
        a = T(2) * T(π) / T(360) * (T(45) + T(40) * s1 + T(25) * s2)
        b = one(T) + T(0.5) * c1
        a1 = T(160) * T(π)^2 / T(360) * c1
        a2 = T(100) * T(π)^2 / T(360) * c2
        a11 = -T(320) * T(π)^3 / T(360) * s1
        a22 = -T(200) * T(π)^3 / T(360) * s2
        b1 = -T(π) * s1
        b11 = -T(2) * T(π)^2 * c1
        ca = cos(a)
        sa = sin(a)

        h12 = a2 * (ca * b1 - sa * a1 * b)
        H[1, 1] = -sa * (a1^2 * b - b11) + ca * (a11 * b + T(2) * a1 * b1)
        H[1, 2] = h12
        H[2, 1] = h12
        H[2, 2] = b * (ca * a22 - sa * a2^2)
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end
