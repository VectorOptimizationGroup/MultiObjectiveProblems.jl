"""
    QV1(; nvar::Int = 16)

Construct the two-objective `QV1` problem.

Requires `nvar >= 1`. Each variable is bounded in `[-5.12, 5.12]`.
An analytical Jacobian and objective Hessians are registered.

The Jacobian and Hessian rows are undefined at `x == zeros(nvar)` (row 1) and
`x == fill(1.5, nvar)` (row 2). Evaluating the corresponding row throws a
`DomainError`; objective values and the other row remain defined.
"""
function QV1(; nvar::Int = 16)
    n = nvar
    n >= 1 || throw(ArgumentError("nvar must be at least 1 for QV1"))
    return _qv_problem(META["QV1"].name, n, 5.12)
end

# Construction shared by `QV1` and `MMR5` (`src/problems/mmr2008.jl`), with the
# bounds `[-limit, limit]^n`. The family test of `qv1998` also covers `MMR5`,
# since a change here only selects that family in CI.
function _qv_problem(name::String, n::Int, limit::Float64)
    m = 2

    # f = (s / n)^(1/4), s = sum_i g(y_i), g(y) = y^2 - 10 cos(2 pi y) + 10,
    # with y = x - c (c = 0 for f1, c = 1.5 for f2). f, the Jacobian and the
    # Hessian use the same rewrites, exact in exact arithmetic:
    # - 10 - 10 cos(2 pi y) = 20 sin(pi y)^2 = 20 pi^2 y^2 sinc(y)^2 and
    #   20 pi sin(2 pi y) = 40 pi^2 y sinc(2y), so no cancellation near y = 0
    #   (in Float64, 10 - 10 cos(2 pi y) is exactly zero for |y| < 1.7e-9 and a
    #   multiple of 1.8e-15 above);
    # - y is scaled by m = max_i |y_i| (v = y / m), with
    #   sigma = s / m^2 = sum_i v_i^2 (1 + 20 pi^2 sinc(y_i)^2) in [1, n(1 + 20 pi^2)],
    #   so no square that underflows near the minimizer is formed. Then
    #   f = (sigma / n)^(1/4) m^(1/2) (f = 0 at y = 0) and
    #   grad f = (sigma / n)^(-3/4) / (4n) * w * m^(-1/2), w = g'(y) / m = v .* (2 + 40 pi^2 sinc(2y)).
    qv1_scale = function (x::AbstractVector{T}, center::T) where {T <: AbstractFloat}
        k = T(10) * (T(2) * T(π))^2
        mx = zero(T)
        @inbounds for i in 1:n
            mx = max(mx, abs(x[i] - center))
        end
        σ = zero(T)
        iszero(mx) && return mx, σ
        @inbounds for i in 1:n
            y = x[i] - center
            σ += (y / mx)^2 * (one(T) + k / T(2) * sinc(y)^2)
        end
        return mx, σ
    end

    qv1_objective = function (x::AbstractVector{T}, center::T) where {T <: AbstractFloat}
        mx, σ = qv1_scale(x, center)
        iszero(mx) && return zero(T)
        return (σ / T(n))^T(0.25) * sqrt(mx)
    end

    # m^(-1/2) is applied as two factors m^(-1/4), after the bounded part.
    qv1_gradient! = function (grad::AbstractVector{T}, x::AbstractVector{T}, center::T) where {T <: AbstractFloat}
        k = T(10) * (T(2) * T(π))^2
        mx, σ = qv1_scale(x, center)
        c = (σ / T(n))^(-T(0.75)) / (T(4) * T(n))
        q = mx^(-T(0.25))
        @inbounds for i in 1:n
            y = x[i] - center
            grad[i] = c * ((y / mx) * (T(2) + k * sinc(T(2) * y))) * q * q
        end
        return grad
    end

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return qv1_objective(x, zero(T))
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return qv1_objective(x, T(1.5))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        all(iszero, x) && throw(DomainError(
            Tuple(x),
            "$name Jacobian row 1 is undefined at the first objective minimizer " *
            "(0, ..., 0).",
        ))
        return qv1_gradient!(grad, x, zero(T))
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        all(==(T(1.5)), x) && throw(DomainError(
            Tuple(x),
            "$name Jacobian row 2 is undefined at the second objective minimizer " *
            "(1.5, ..., 1.5).",
        ))
        return qv1_gradient!(grad, x, T(1.5))
    end

    # Hessian of f = (s / n)^(1/4), s = sum_i g(y_i), g(y) = y^2 - 10 cos(2 pi y) + 10,
    # with y = x - c (c = 0 for f1, c = 1.5 for f2):
    #   H = (s / n)^(-3/4) / (4n) * [diag(g''(y_i)) - (3/4) g'(y) g'(y)' / s],
    #   g'(y) = 2y + 20 pi sin(2 pi y),  g''(y) = 2 + 40 pi^2 cos(2 pi y).
    # Rewrites, exact in exact arithmetic:
    # - 10 - 10 cos(2 pi y) = 20 sin(pi y)^2 = 20 pi^2 y^2 sinc(y)^2 and
    #   20 pi sin(2 pi y) = 40 pi^2 y sinc(2y), so no cancellation near y = 0
    #   (in Float64, 10 - 10 cos(2 pi y) is exactly zero for |y| < 1.7e-9 and a
    #   multiple of 1.8e-15 above);
    # - y is scaled by m = max_i |y_i| > 0 (v = y / m): with
    #   sigma = s / m^2 = sum_i v_i^2 (1 + 20 pi^2 sinc(y_i)^2) in [1, n(1 + 20 pi^2)]
    #   and w = g'(y) / m = v .* (2 + 40 pi^2 sinc(2y)),
    #   H = (sigma / n)^(-3/4) / (4n) * [diag(g'') - (3/4) w w' / sigma] * m^(-3/2),
    #   so no square that underflows near the singular point is formed.
    # m^(-3/2) is applied as four factors m^(-3/8), each finite for every
    # positive m (also in Float16); the bounded part is multiplied first, so an
    # entry overflows only where its true value does, and an entry that is
    # exactly zero stays zero.
    qv1_hessian! = function (H::AbstractMatrix{T}, x::AbstractVector{T}, center::T) where {T <: AbstractFloat}
        twoπ = T(2) * T(π)
        k = T(10) * twoπ^2
        mx = zero(T)
        @inbounds for i in 1:n
            mx = max(mx, abs(x[i] - center))
        end

        w = Vector{T}(undef, n)
        σ = zero(T)
        @inbounds for i in 1:n
            y = x[i] - center
            v = y / mx
            σ += v^2 * (one(T) + k / T(2) * sinc(y)^2)
            w[i] = v * (T(2) + k * sinc(T(2) * y))
        end

        c = (σ / T(n))^(-T(0.75)) / (T(4) * T(n))
        q = mx^(-T(0.375))
        r = T(0.75) / σ
        @inbounds for j in 1:n
            for i in 1:j
                b = -r * w[i] * w[j]
                if i == j
                    b += T(2) + k * cos(twoπ * (x[i] - center))
                end
                h = c * b * q * q * q * q
                H[i, j] = h
                H[j, i] = h
            end
        end
        return H
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        all(iszero, x) && throw(DomainError(
            Tuple(x),
            "$name Hessian row 1 is undefined at the first objective minimizer " *
            "(0, ..., 0).",
        ))

        return qv1_hessian!(H, x, zero(T))
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        all(==(T(1.5)), x) && throw(DomainError(
            Tuple(x),
            "$name Hessian row 2 is undefined at the second objective minimizer " *
            "(1.5, ..., 1.5).",
        ))

        return qv1_hessian!(H, x, T(1.5))
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = name,
        bounds = (fill(-limit, n), fill(limit, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end
