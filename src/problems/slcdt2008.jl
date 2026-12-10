"""
    SLCDT1(; lambda::Real = 0.85)

Construct the fixed two-variable, two-objective `SLCDT1` problem, with
perturbation coefficient `lambda`.

The variables are bounded in `[-0.5, 0.5]^2` when `lambda == 0`, and in
`[-1.5, 1.5]^2` for every other value of `lambda` (including the default). An
analytical Jacobian and objective Hessians are registered.
"""
function SLCDT1(; lambda::Real = 0.85)
    meta = META["SLCDT1"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = x[1] + x[2]
        d = x[1] - x[2]
        return T(0.5) * (sqrt(one(T) + s^2) + sqrt(one(T) + d^2) + x[1] - x[2]) +
               T(lambda) * exp(-d^2)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = x[1] + x[2]
        d = x[1] - x[2]
        return T(0.5) * (sqrt(one(T) + s^2) + sqrt(one(T) + d^2) - x[1] + x[2]) +
               T(lambda) * exp(-d^2)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s = x[1] + x[2]
        d = x[1] - x[2]
        t1 = s / sqrt(one(T) + s^2)
        t2 = d / sqrt(one(T) + d^2)
        pert = -T(2) * T(lambda) * d * exp(-d^2)
        grad[1] = T(0.5) * (t1 + t2 + one(T)) + pert
        grad[2] = T(0.5) * (t1 - t2 - one(T)) - pert
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s = x[1] + x[2]
        d = x[1] - x[2]
        t1 = s / sqrt(one(T) + s^2)
        t2 = d / sqrt(one(T) + d^2)
        pert = -T(2) * T(lambda) * d * exp(-d^2)
        grad[1] = T(0.5) * (t1 + t2 - one(T)) + pert
        grad[2] = T(0.5) * (t1 - t2 + one(T)) - pert
        return grad
    end

    # f1 and f2 differ by a linear term, so they share one Hessian. With
    # s = x1 + x2 and d = x1 - x2, it is a [1 1; 1 1] + b [1 -1; -1 1], where
    # a = (1/2) / (1 + s^2)^(3/2) and b = (1/2) / (1 + d^2)^(3/2) plus the second
    # derivative of lambda exp(-d^2).
    d2f_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        s = x[1] + x[2]
        d = x[1] - x[2]
        qs = one(T) + s^2
        qd = one(T) + d^2
        a = T(0.5) / (qs * sqrt(qs))
        b = T(0.5) / (qd * sqrt(qd)) +
            T(2) * T(lambda) * (T(2) * d^2 - one(T)) * exp(-d^2)
        H[1, 1] = a + b
        H[1, 2] = a - b
        H[2, 1] = a - b
        H[2, 2] = a + b
        return H
    end

    lo, hi = lambda == 0 ? (-0.5, 0.5) : (-1.5, 1.5)

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (fill(lo, n), fill(hi, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f_dx2, d2f_dx2),
    )
end

"""
    SLCDT2()

Construct the fixed ten-variable, three-objective `SLCDT2` problem.

The variables are bounded in `[-1, 1]^10`. An analytical Jacobian and objective
Hessians are registered.
"""
function SLCDT2()
    meta = META["SLCDT2"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = (x[1] - one(T))^4
        @inbounds for i in 2:n
            s += (x[i] - one(T))^2
        end
        return s
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = (x[2] + one(T))^4
        @inbounds for i in 1:n
            if i != 2
                s += (x[i] + one(T))^2
            end
        end
        return s
    end

    f3 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = (x[3] - one(T))^4
        @inbounds for i in 1:n
            if i != 3
                alt = isodd(i) ? one(T) : -one(T)
                s += (x[i] - alt)^2
            end
        end
        return s
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(4) * (x[1] - one(T))^3
        @inbounds for i in 2:n
            grad[i] = T(2) * (x[i] - one(T))
        end
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        @inbounds for i in 1:n
            if i == 2
                grad[i] = T(4) * (x[i] + one(T))^3
            else
                grad[i] = T(2) * (x[i] + one(T))
            end
        end
        return grad
    end

    df3_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        @inbounds for i in 1:n
            if i == 3
                grad[i] = T(4) * (x[i] - one(T))^3
            else
                alt = isodd(i) ? one(T) : -one(T)
                grad[i] = T(2) * (x[i] - alt)
            end
        end
        return grad
    end

    # The objectives are separable: diagonal Hessians.
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = T(12) * (x[1] - one(T))^2
        @inbounds for i in 2:n
            H[i, i] = T(2)
        end
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        @inbounds for i in 1:n
            if i == 2
                H[i, i] = T(12) * (x[i] + one(T))^2
            else
                H[i, i] = T(2)
            end
        end
        return H
    end

    d2f3_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        @inbounds for i in 1:n
            if i == 3
                H[i, i] = T(12) * (x[i] - one(T))^2
            else
                H[i, i] = T(2)
            end
        end
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2, f3);
        name = meta.name,
        bounds = (fill(-1.0, n), fill(1.0, n)),
        jacobian = (df1_dx, df2_dx, df3_dx),
        hessian = (d2f1_dx2, d2f2_dx2, d2f3_dx2),
    )
end
