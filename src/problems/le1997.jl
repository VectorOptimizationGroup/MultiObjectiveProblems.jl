"""
    LE1()

Construct the fixed two-variable, two-objective `LE1` problem.

The variables are bounded in `[-5, 10]^2`. An analytical Jacobian and
objective Hessians are registered. Both objective values are defined throughout
the box, but the first Jacobian and Hessian rows are undefined at `x == [0, 0]`
and the second at `x == [0.5, 0.5]`. Evaluating an undefined row throws a
`DomainError`.
"""
function LE1()
    meta = META["LE1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return (x[1]^2 + x[2]^2)^T(0.125)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return ((x[1] - T(0.5))^2 + (x[2] - T(0.5))^2)^T(0.25)
    end

    # Gradient of (y₁² + y₂²)^a (f1: y = x, a = 1/8; f2: y = x - 1/2, a = 1/4),
    # 2a s^(a - 1) y, with y scaled by m = max(|y₁|, |y₂|) > 0 as in the Hessian
    # below: s is never formed from squares that underflow near the singular
    # point. The factor m^(2a - 1) is applied as two factors m^((2a - 1) / 2),
    # after the bounded part, so an entry overflows only where its true value
    # does and a zero entry stays zero.
    le1_radial_gradient! = function (grad::AbstractVector{T}, y1::T, y2::T, a::T) where {T <: AbstractFloat}
        m = max(abs(y1), abs(y2))
        u1 = y1 / m
        u2 = y2 / m
        c = T(2) * a * (u1^2 + u2^2)^(a - one(T))
        q = m^((T(2) * a - one(T)) / T(2))
        grad[1] = c * u1 * q * q
        grad[2] = c * u2 * q * q
        return grad
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        iszero(x[1]) && iszero(x[2]) && throw(DomainError(
            (x[1], x[2]),
            "LE1 Jacobian row 1 is undefined at (0, 0).",
        ))

        return le1_radial_gradient!(grad, x[1], x[2], T(0.125))
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        half = T(0.5)
        x[1] == half && x[2] == half && throw(DomainError(
            (x[1], x[2]),
            "LE1 Jacobian row 2 is undefined at (0.5, 0.5).",
        ))

        return le1_radial_gradient!(grad, x[1] - T(0.5), x[2] - T(0.5), T(0.25))
    end

    # Hessian of (y₁² + y₂²)^a, the form of f1 (y = x, a = 1/8) and of f2
    # (y = x - 1/2, a = 1/4). With s = y₁² + y₂²,
    #   H = 2a s^(a - 2) [y₂² + (2a - 1) y₁²    2(a - 1) y₁ y₂
    #                     2(a - 1) y₁ y₂        y₁² + (2a - 1) y₂²].
    # y is scaled by m = max(|y₁|, |y₂|) > 0, so s is never formed from squares
    # that underflow near the singular point (0 * Inf = NaN there). The factor
    # m^(2a - 2) is applied as four factors m^((a - 1) / 2), each finite for
    # every positive m in Float32 and Float64; the bounded part is multiplied
    # first, so an entry overflows only where its true value does, and an
    # entry that is exactly zero stays zero. The constants derived from a are
    # exact binary fractions.
    le1_radial_hessian! = function (H::AbstractMatrix{T}, y1::T, y2::T, a::T) where {T <: AbstractFloat}
        m = max(abs(y1), abs(y2))
        u1 = y1 / m
        u2 = y2 / m
        c = T(2) * a * (u1^2 + u2^2)^(a - T(2))
        b = T(2) * a - one(T)
        q = m^((a - one(T)) / T(2))
        h12 = c * (T(2) * (a - one(T)) * u1 * u2) * q * q * q * q
        H[1, 1] = c * (u2^2 + b * u1^2) * q * q * q * q
        H[1, 2] = h12
        H[2, 1] = h12
        H[2, 2] = c * (u1^2 + b * u2^2) * q * q * q * q
        return H
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        iszero(x[1]) && iszero(x[2]) && throw(DomainError(
            (x[1], x[2]),
            "LE1 Hessian row 1 is undefined at (0, 0).",
        ))

        return le1_radial_hessian!(H, x[1], x[2], T(0.125))
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        half = T(0.5)
        x[1] == half && x[2] == half && throw(DomainError(
            (x[1], x[2]),
            "LE1 Hessian row 2 is undefined at (0.5, 0.5).",
        ))

        return le1_radial_hessian!(H, x[1] - T(0.5), x[2] - T(0.5), T(0.25))
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (fill(-5.0, n), fill(10.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end
