"""
    JOS1(; nvar::Int = 50)

Construct the two-objective `JOS1` problem.

Requires `nvar >= 1`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function JOS1(; nvar::Int = 50)
    n = nvar
    n >= 1 || throw(ArgumentError("nvar must be at least 1 for JOS1"))
    meta = META["JOS1"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_squares = zero(T)
        for i in 1:n
            sum_squares += x[i]^2
        end
        return sum_squares / T(n)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_squares = zero(T)
        for i in 1:n
            sum_squares += (x[i] - T(2))^2
        end
        return sum_squares / T(n)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        for i in 1:n
            grad[i] = T(2) * x[i] / T(n)
        end
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        for i in 1:n
            grad[i] = T(2) * (x[i] - T(2)) / T(n)
        end
        return grad
    end

    # Both objectives have the Hessian (2/n)·I.
    hess_diag = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        for i in 1:n
            H[i, i] = T(2) / T(n)
        end
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (hess_diag, hess_diag),
    )
end

# In Jin et al.'s F-numbering, F2, F3, and F5 reproduce ZDT1, ZDT2,
# and ZDT3. Those formulations are exposed through the ZDT constructors.

"""
    JOS4(; nvar::Int = 50)

Construct the two-objective `JOS4` problem.

Requires `nvar >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.

At `x[1] == 0`, the second Jacobian and Hessian rows are undefined and their
evaluation throws a `DomainError`. Objective values and the first rows remain
defined.
"""
function JOS4(; nvar::Int = 50)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for JOS4"))
    meta = META["JOS4"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x2n = zero(T)
        for i in 2:n
            sum_x2n += x[i]
        end
        faux = one(T) + T(9) * sum_x2n / T(n - 1)
        t = x[1] / faux
        return faux * (one(T) - t^T(0.25) - t^T(4))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(grad, zero(T))
        grad[1] = one(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "JOS4 Jacobian row 2 requires x₁ > 0; " *
            "its x₁ derivative is undefined at x₁ = 0.",
        ))

        sum_x2n = zero(T)
        for i in 2:n
            sum_x2n += x[i]
        end
        faux = one(T) + T(9) * sum_x2n / T(n - 1)
        t = x[1] / faux

        grad[1] = -T(0.25) * t^T(-0.75) - T(4) * t^T(3)
        for i in 2:n
            grad[i] = T(9) / T(n - 1) * (one(T) - T(0.75) * t^T(0.25) + T(3) * t^T(4))
        end
        return grad
    end

    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        return H
    end

    # f₂ = g·ψ(t), ψ(t) = 1 − t^(1/4) − t⁴, t = x₁/g, ∂g/∂xᵢ = c = 9/(n − 1):
    # ∇²f₂ = (ψ''(t)/g)·w wᵀ, w = (1, −ct, …, −ct), ψ''(t) = (3/16)t^(−7/4) − 12t².
    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        x[1] > zero(T) || throw(DomainError(
            x[1],
            "JOS4 Hessian row 2 requires x₁ > 0; " *
            "its x₁ derivatives are undefined at x₁ = 0.",
        ))

        sum_x2n = zero(T)
        for i in 2:n
            sum_x2n += x[i]
        end
        faux = one(T) + T(9) * sum_x2n / T(n - 1)
        c = T(9) / T(n - 1)
        # t^(1/4) and t^(-1/4) from fourth roots of x₁ and g, without forming
        # t = x₁/g, which loses digits or underflows to zero for subnormal x₁.
        root_x1 = x[1]^T(0.25)
        root_g = faux^T(0.25)
        u = root_x1 / root_g
        w = root_g / root_x1
        k = T(3) / T(16)
        # (k/g)·w⁴ first: if w⁴ = g/x₁ overflows, so does the true H₁₁ ~ w⁷.
        H[1, 1] = k / faux * w^4 * w^3 - T(12) * u^8 / faux
        h1i = c * (T(12) * u^12 - k * w^3) / faux
        hij = c^2 * (k * u - T(12) * u^16) / faux
        for i in 2:n
            H[1, i] = h1i
            H[i, 1] = h1i
            for j in 2:n
                H[i, j] = hij
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (h1, h2),
    )
end
