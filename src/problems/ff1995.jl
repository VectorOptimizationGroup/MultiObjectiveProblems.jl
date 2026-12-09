"""
    FF1()

Construct the fixed two-variable, two-objective `FF1` problem.

The problem has no explicit variable bounds. An analytical Jacobian and objective
Hessians are registered.
"""
function FF1()
    meta = META["FF1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return one(T) - exp(-((x[1] - one(T))^2 + (x[2] + one(T))^2))
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return one(T) - exp(-((x[1] + one(T))^2 + (x[2] - one(T))^2))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        exp_term = exp(-((x[1] - one(T))^2 + (x[2] + one(T))^2))
        grad[1] = T(2) * (x[1] - one(T)) * exp_term
        grad[2] = T(2) * (x[2] + one(T)) * exp_term
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        exp_term = exp(-((x[1] + one(T))^2 + (x[2] - one(T))^2))
        grad[1] = T(2) * (x[1] + one(T)) * exp_term
        grad[2] = T(2) * (x[2] - one(T)) * exp_term
        return grad
    end

    # Hessian of 1 - exp(-q), with s = (dq/dx1, dq/dx2) and the registered
    # gradient g = s * exp_term: H = 2 exp_term I - s g'. Forming g first keeps
    # H finite (zero) where exp_term underflows and s[i]^2 would overflow.
    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        exp_term = exp(-((x[1] - one(T))^2 + (x[2] + one(T))^2))
        s1 = T(2) * (x[1] - one(T))
        s2 = T(2) * (x[2] + one(T))
        g1 = s1 * exp_term
        g2 = s2 * exp_term
        H[1, 1] = T(2) * exp_term - s1 * g1
        H[2, 2] = T(2) * exp_term - s2 * g2
        h12 = -(s1 * g2)
        H[1, 2] = h12
        H[2, 1] = h12
        return H
    end

    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        exp_term = exp(-((x[1] + one(T))^2 + (x[2] - one(T))^2))
        s1 = T(2) * (x[1] + one(T))
        s2 = T(2) * (x[2] - one(T))
        g1 = s1 * exp_term
        g2 = s2 * exp_term
        H[1, 1] = T(2) * exp_term - s1 * g1
        H[2, 2] = T(2) * exp_term - s2 * g2
        h12 = -(s1 * g2)
        H[1, 2] = h12
        H[2, 1] = h12
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end
