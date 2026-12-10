"""
    FDS(; nvar::Int = 5)

Construct the three-objective `FDS` problem.

Requires `nvar >= 1`. Each variable is bounded in `[-2, 2]`.
An analytical Jacobian and objective Hessians are registered.
"""
function FDS(; nvar::Int = 5)
    n = nvar
    n >= 1 || throw(ArgumentError("nvar must be at least 1 for FDS"))
    meta = META["FDS"]
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_val = zero(T)
        for i in 1:n
            sum_val += T(i) * (x[i] - T(i))^4
        end
        return sum_val / (T(n)^2)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x = zero(T)
        norm2 = zero(T)
        for i in 1:n
            sum_x += x[i]
            norm2 += x[i]^2
        end
        return exp(sum_x / T(n)) + norm2
    end

    f3 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_val = zero(T)
        for i in 1:n
            sum_val += T(i) * T(n - i + 1) * exp(-x[i])
        end
        return sum_val / (T(n) * T(n + 1))
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        for i in 1:n
            grad[i] = T(4) * T(i) * (x[i] - T(i))^3 / (T(n)^2)
        end
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x = zero(T)
        for i in 1:n
            sum_x += x[i]
        end
        exp_term = exp(sum_x / T(n))
        for i in 1:n
            grad[i] = exp_term / T(n) + T(2) * x[i]
        end
        return grad
    end

    df3_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        for i in 1:n
            grad[i] = -T(i) * T(n - i + 1) * exp(-x[i]) / (T(n) * T(n + 1))
        end
        return grad
    end

    # Objective Hessians: f1 and f3 are separable (diagonal Hessians); f2 is
    # exp(sum(x) / n) times the all-ones matrix over n^2, plus 2I.
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        for i in 1:n
            H[i, i] = T(12) * T(i) * (x[i] - T(i))^2 / (T(n)^2)
        end
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_x = zero(T)
        for i in 1:n
            sum_x += x[i]
        end
        c = exp(sum_x / T(n)) / (T(n)^2)
        for j in 1:n, i in 1:n
            H[i, j] = c
        end
        for i in 1:n
            H[i, i] = c + T(2)
        end
        return H
    end

    d2f3_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        for i in 1:n
            H[i, i] = T(i) * T(n - i + 1) * exp(-x[i]) / (T(n) * T(n + 1))
        end
        return H
    end

    bounds = (fill(-2.0, n), fill(2.0, n))

    return MultiObjectiveProblem(
        n, m, (f1, f2, f3);
        name = meta.name,
        bounds = bounds,
        jacobian = (df1_dx, df2_dx, df3_dx),
        hessian = (d2f1_dx2, d2f2_dx2, d2f3_dx2),
    )
end
