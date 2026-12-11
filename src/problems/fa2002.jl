"""
    FA1()

Construct the fixed three-variable, three-objective `FA1` problem.

The variables are bounded in `[0, 1]^3`. An analytical Jacobian and objective
Hessians are registered. The objective values are defined at `x[1] == 0`, but
the second and third Jacobian and Hessian rows are not; evaluating any of those
rows there throws a `DomainError`. The first Jacobian and Hessian rows remain
available at that boundary.
"""
function FA1()
    meta = META["FA1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    # 1 - exp(-4x₁) is computed as -expm1(-4x₁) in f, the Jacobian and the
    # Hessian: no cancellation for small x₁.
    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return -expm1(-T(4) * x[1]) / (one(T) - exp(-T(4)))
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        num = -expm1(-T(4) * x[1]) / (one(T) - exp(-T(4)))
        den = x[2] + one(T)
        return den * (one(T) - (num / den)^T(0.5))
    end

    f3 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        num = -expm1(-T(4) * x[1]) / (one(T) - exp(-T(4)))
        den = x[3] + one(T)
        return den * (one(T) - (num / den)^T(0.1))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(4) * exp(-T(4) * x[1]) / (one(T) - exp(-T(4)))
        grad[2] = zero(T)
        grad[3] = zero(T)
        return grad
    end

    check_jacobian_domain = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "FA1 Jacobian rows 2 and 3 require x₁ > 0; " *
            "their x₁ derivatives are undefined at x₁ = 0.",
        ))
        return nothing
    end

    # Gradient of f = d - d^(1 - p) * (E / K)^p (f2: j = 2, p = 0.5; f3: j = 3,
    # p = 0.1), in the form of the Hessian below: E = -expm1(-4x₁), powers of E
    # only, and the constants written from p as in f.
    fa1_power_gradient! = function (grad::AbstractVector{T}, x::AbstractVector{T},
                                    j::Int, p::T) where {T <: AbstractFloat}
        check_jacobian_domain(x)
        fill!(grad, zero(T))
        a = exp(-T(4) * x[1])
        E = -expm1(-T(4) * x[1])
        K = one(T) - exp(-T(4))
        d = x[j] + one(T)
        q = one(T) - p
        Ep = E^p
        grad[1] = -T(4) * p * a * d^q * K^(-p) * Ep / E
        grad[j] = one(T) - q * d^(-p) * K^(-p) * Ep
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        return fa1_power_gradient!(grad, x, 2, T(0.5))
    end

    df3_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        return fa1_power_gradient!(grad, x, 3, T(0.1))
    end

    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = -T(16) * exp(-T(4) * x[1]) / (one(T) - exp(-T(4)))
        return H
    end

    check_hessian_domain = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "FA1 Hessian rows 2 and 3 require x₁ > 0; " *
            "their x₁ derivatives are undefined at x₁ = 0.",
        ))
        return nothing
    end

    # Hessian of f = d - d^(1 - p) * (E / K)^p, the form of f2 (j = 2, p = 0.5)
    # and f3 (j = 3, p = 0.1), with E = 1 - exp(-4x₁), K = 1 - exp(-4) and
    # d = x[j] + 1. E is computed as -expm1(-4x₁), exact for tiny x₁, and the
    # ratio E / (K * d) is never formed: only powers of E, so a subnormal x₁ keeps
    # full precision. E^p / E replaces E^(p - 1), whose rounded exponent
    # (p - 1 in T) loses digits when log(E) is large. Each prefactor multiplies
    # E^p before the divisions by E, which E ≤ 1 can only increase, so an entry
    # overflows only where the true value does (also for subnormal x₁ in Float32).
    fa1_power_hessian! = function (H::AbstractMatrix{T}, x::AbstractVector{T},
                                   j::Int, p::T) where {T <: AbstractFloat}
        check_hessian_domain(x)
        fill!(H, zero(T))
        a = exp(-T(4) * x[1])
        E = -expm1(-T(4) * x[1])
        K = one(T) - exp(-T(4))
        d = x[j] + one(T)
        q = one(T) - p
        Ep = E^p
        H[1, 1] = T(16) * p * a * d^q * K^(-p) * (q * a + E) * Ep / E / E
        h1j = -T(4) * p * q * a * K^(-p) * d^(-p) * Ep / E
        H[1, j] = h1j
        H[j, 1] = h1j
        H[j, j] = p * q * Ep * K^(-p) * d^(-p - one(T))
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        return fa1_power_hessian!(H, x, 2, T(0.5))
    end

    d2f3_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        return fa1_power_hessian!(H, x, 3, T(0.1))
    end

    bounds = (fill(0.0, n), fill(1.0, n))

    return MultiObjectiveProblem(
        n, m, (f1, f2, f3);
        name = meta.name,
        bounds = bounds,
        jacobian = (df1_dx, df2_dx, df3_dx),
        hessian = (d2f1_dx2, d2f2_dx2, d2f3_dx2),
    )
end
