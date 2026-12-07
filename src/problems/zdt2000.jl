"""
    ZDT1(; nvar::Int = 30)

Construct the two-objective `ZDT1` problem.

Requires `nvar >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.

At `x[1] == 0`, the second Jacobian and Hessian rows are undefined and their
evaluation throws a `DomainError`. Objective values and the first rows remain
defined.
"""
function ZDT1(; nvar::Int = 30)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for ZDT1"))
    meta = META["ZDT1"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = zero(T)
        @inbounds for i in 2:n
            s += x[i]
        end
        return one(T) + T(9) * s / T(n - 1)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        return gx * (one(T) - sqrt(x[1] / gx))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT1 Jacobian row 2 requires x₁ > 0; " *
            "its x₁ derivative is undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        grad[1] = -T(0.5) / sqrt_ratio
        dg_dxi = T(9) / T(n - 1)
        @inbounds for i in 2:n
            grad[i] = dg_dxi * (one(T) - T(0.5) * sqrt_ratio)
        end
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT1 Hessian row 2 requires x₁ > 0; " *
            "its x₁ derivatives are undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        dg_dxi = T(9) / T(n - 1)
        H[1, 1] = one(T) / (T(4) * x[1] * sqrt_ratio)
        h1i = -dg_dxi / (T(4) * gx * sqrt_ratio)
        hij = dg_dxi^2 * sqrt_ratio / (T(4) * gx)
        @inbounds for i in 2:n
            H[1, i] = h1i
            H[i, 1] = h1i
            for j in 2:n
                H[i, j] = hij
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end

"""
    ZDT2(; nvar::Int = 30)

Construct the two-objective `ZDT2` problem.

Requires `nvar >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function ZDT2(; nvar::Int = 30)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for ZDT2"))
    meta = META["ZDT2"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = zero(T)
        @inbounds for i in 2:n
            s += x[i]
        end
        return one(T) + T(9) * s / T(n - 1)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        return gx * (one(T) - (x[1] / gx)^2)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        ratio = x[1] / gx
        grad[1] = -T(2) * ratio
        dg_dxi = T(9) / T(n - 1)
        @inbounds for i in 2:n
            grad[i] = dg_dxi * (one(T) + ratio^2)
        end
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        ratio = x[1] / gx
        dg_dxi = T(9) / T(n - 1)
        H[1, 1] = -T(2) / gx
        h1i = T(2) * dg_dxi * ratio / gx
        hij = -T(2) * dg_dxi^2 * ratio^2 / gx
        @inbounds for i in 2:n
            H[1, i] = h1i
            H[i, 1] = h1i
            for j in 2:n
                H[i, j] = hij
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end

"""
    ZDT3(; nvar::Int = 30)

Construct the two-objective `ZDT3` problem.

Requires `nvar >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.

At `x[1] == 0`, the second Jacobian and Hessian rows are undefined and their
evaluation throws a `DomainError`. Objective values and the first rows remain
defined.
"""
function ZDT3(; nvar::Int = 30)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for ZDT3"))
    meta = META["ZDT3"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = zero(T)
        @inbounds for i in 2:n
            s += x[i]
        end
        return one(T) + T(9) * s / T(n - 1)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        ratio = x[1] / gx
        return gx * (one(T) - sqrt(ratio) - ratio * sin(T(10) * T(π) * x[1]))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT3 Jacobian row 2 requires x₁ > 0; " *
            "its x₁ derivative is undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        angle = T(10) * T(π) * x[1]
        grad[1] = -T(0.5) / sqrt_ratio - sin(angle) - T(10) * T(π) * x[1] * cos(angle)
        dg_dxi = T(9) / T(n - 1)
        @inbounds for i in 2:n
            grad[i] = dg_dxi * (one(T) - T(0.5) * sqrt_ratio)
        end
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT3 Hessian row 2 requires x₁ > 0; " *
            "its x₁ derivatives are undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        freq = T(10) * T(π)
        angle = freq * x[1]
        dg_dxi = T(9) / T(n - 1)
        H[1, 1] = one(T) / (T(4) * x[1] * sqrt_ratio) -
                  T(2) * freq * cos(angle) + freq^2 * x[1] * sin(angle)
        h1i = -dg_dxi / (T(4) * gx * sqrt_ratio)
        hij = dg_dxi^2 * sqrt_ratio / (T(4) * gx)
        @inbounds for i in 2:n
            H[1, i] = h1i
            H[i, 1] = h1i
            for j in 2:n
                H[i, j] = hij
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end

"""
    ZDT4(; nvar::Int = 10)

Construct the two-objective `ZDT4` problem.

Requires `nvar >= 2`. The first variable is bounded in `[0, 1]`;
the remaining variables are bounded in `[-5, 5]`.
An analytical Jacobian and objective Hessians are registered.

At `x[1] == 0`, the second Jacobian and Hessian rows are undefined and their
evaluation throws a `DomainError`. Objective values and the first rows remain
defined.
"""
function ZDT4(; nvar::Int = 10)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for ZDT4"))
    meta = META["ZDT4"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = zero(T)
        @inbounds for i in 2:n
            s += x[i]^2 - T(10) * cos(T(4) * T(π) * x[i])
        end
        return one(T) + T(10) * T(n - 1) + s
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        gx = g(x)
        return gx * (one(T) - sqrt(x[1] / gx))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT4 Jacobian row 2 requires x₁ > 0; " *
            "its x₁ derivative is undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        grad[1] = -T(0.5) / sqrt_ratio
        @inbounds for i in 2:n
            dg_dxi = T(2) * x[i] + T(40) * T(π) * sin(T(4) * T(π) * x[i])
            grad[i] = dg_dxi * (one(T) - T(0.5) * sqrt_ratio)
        end
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "ZDT4 Hessian row 2 requires x₁ > 0; " *
            "its x₁ derivatives are undefined at x₁ = 0.",
        ))

        gx = g(x)
        # √(x₁/g) as √x₁/√g: x₁/g underflows to zero for subnormal x₁.
        sqrt_ratio = sqrt(x[1]) / sqrt(gx)
        H[1, 1] = one(T) / (T(4) * x[1] * sqrt_ratio)
        c1i = -one(T) / (T(4) * gx * sqrt_ratio)
        cij = sqrt_ratio / (T(4) * gx)
        cii = one(T) - T(0.5) * sqrt_ratio
        @inbounds for i in 2:n
            dg_dxi = T(2) * x[i] + T(40) * T(π) * sin(T(4) * T(π) * x[i])
            H[1, i] = c1i * dg_dxi
            H[i, 1] = H[1, i]
            for j in 2:(i - 1)
                dg_dxj = T(2) * x[j] + T(40) * T(π) * sin(T(4) * T(π) * x[j])
                H[i, j] = cij * dg_dxi * dg_dxj
                H[j, i] = H[i, j]
            end
            d2g_dxi2 = T(2) + T(160) * T(π)^2 * cos(T(4) * T(π) * x[i])
            H[i, i] = cij * dg_dxi^2 + d2g_dxi2 * cii
        end
        return H
    end

    lower = fill(-5.0, n)
    upper = fill(5.0, n)
    lower[1] = 0.0
    upper[1] = 1.0

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (lower, upper),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end

"""
    ZDT6(; nvar::Int = 10)

Construct the two-objective `ZDT6` problem.

Requires `nvar >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.

When all variables except the first are zero, the second Jacobian and
Hessian rows are undefined and their evaluation throws a `DomainError`.
Objective values and the first rows remain defined.
"""
function ZDT6(; nvar::Int = 10)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for ZDT6"))
    meta = META["ZDT6"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return one(T) - exp(-T(4) * x[1]) * sin(T(6) * T(π) * x[1])^6
    end

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = zero(T)
        @inbounds for i in 2:n
            s += x[i]
        end
        return one(T) + T(9) * (s / T(n - 1))^T(0.25)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        f1x = f1(x)
        gx = g(x)
        return gx * (one(T) - (f1x / gx)^2)
    end

    df1_dx1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        angle = T(6) * T(π) * x[1]
        sin_term = sin(angle)
        cos_term = cos(angle)
        exp_term = exp(-T(4) * x[1])
        return T(4) * exp_term * sin_term^6 - T(36) * T(π) * exp_term * sin_term^5 * cos_term
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = df1_dx1(x)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x = zero(T)
        @inbounds for i in 2:n
            sum_x += x[i]
        end
        sum_x > zero(T) || throw(DomainError(
            sum_x,
            "ZDT6 Jacobian row 2 requires x₂ + ⋯ + xₙ > 0; " *
            "its x₂, ..., xₙ derivatives are undefined when that sum vanishes.",
        ))

        f1x = f1(x)
        gx = g(x)
        ratio = f1x / gx
        grad[1] = -T(2) * ratio * df1_dx1(x)

        # (9/4) μ^(-3/4) / (n - 1) with μ = sum_x / (n - 1), written from
        # sum_x: a subnormal sum would round μ to zero and give Inf.
        dg_dxi = T(9) * T(0.25) * sum_x^(-T(0.75)) * T(n - 1)^(-T(0.25))

        term = one(T) + ratio^2
        @inbounds for i in 2:n
            grad[i] = dg_dxi * term
        end
        return grad
    end

    d2f1_dx1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        angle = T(6) * T(π) * x[1]
        sin_term = sin(angle)
        cos_term = cos(angle)
        exp_term = exp(-T(4) * x[1])
        return exp_term * sin_term^4 * (
            -T(16) * sin_term^2 + T(288) * T(π) * sin_term * cos_term -
            T(1080) * T(π)^2 * cos_term^2 + T(216) * T(π)^2 * sin_term^2
        )
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = d2f1_dx1(x)
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x = zero(T)
        @inbounds for i in 2:n
            sum_x += x[i]
        end
        sum_x > zero(T) || throw(DomainError(
            sum_x,
            "ZDT6 Hessian row 2 requires x₂ + ⋯ + xₙ > 0; " *
            "its x₂, ..., xₙ derivatives are undefined when that sum vanishes.",
        ))

        f1x = f1(x)
        df1 = df1_dx1(x)
        gx = g(x)
        ratio = f1x / gx

        # dg/dxᵢ = (9/4) μ^(-3/4) / (n - 1), μ = sum_x / (n - 1), written from
        # sum_x: a subnormal sum would round μ to zero and turn the x₁ column
        # into Inf * 0 = NaN at x₁ = 0.
        dg_dxi = T(9) * T(0.25) * sum_x^(-T(0.75)) * T(n - 1)^(-T(0.25))
        d2g_dxidxj = -T(0.75) * dg_dxi / sum_x

        H[1, 1] = -T(2) * (df1^2 + f1x * d2f1_dx1(x)) / gx
        h1i = T(2) * dg_dxi * ratio * df1 / gx
        hij = d2g_dxidxj * (one(T) + ratio^2) - T(2) * dg_dxi^2 * ratio^2 / gx
        @inbounds for i in 2:n
            H[1, i] = h1i
            H[i, 1] = h1i
            for j in 2:n
                H[i, j] = hij
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n,
        m,
        (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end
