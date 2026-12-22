"""
    SLCDT1(; lambda::Real = 0.85)

Construct the fixed two-variable, two-objective `SLCDT1` problem, with
perturbation coefficient `lambda`.

The variables are bounded in `[-0.5, 0.5]^2` when `lambda == 0`, and in
`[-1.5, 1.5]^2` for every other value of `lambda` (including the default). An
analytical Jacobian and objective Hessians are registered.
"""
function SLCDT1(; lambda::Real = 0.85)
    lo, hi = lambda == 0 ? (-0.5, 0.5) : (-1.5, 1.5)
    return _slcdt1_problem(META["SLCDT1"].name, lambda, (fill(lo, 2), fill(hi, 2)))
end

# Construction shared by `SLCDT1` and `SLC1` (`src/problems/slc2010.jl`), which
# registers no bounds. The family test of `slcdt2008` also covers `SLC1`.
function _slcdt1_problem(name::String, lambda::Real, bounds)
    n, m = 2, 2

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

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = name,
        bounds = bounds,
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
    return _slc_problem(meta.name, n, Val(3), (fill(-1.0, n), fill(1.0, n)))
end

# Construction shared by `SLCDT2` (m = 3) and `SLC2` (m = 2, `src/problems/slc2010.jl`):
# for i = 1, ..., m,
#     f_i(x) = sum_{j != i} (x_j - a^i_j)^2 + (x_i - a^i_i)^4,
# with a^1 = (1, 1, ...), a^2 = (-1, -1, ...) and a^3 = (1, -1, 1, -1, ...).
# The family test of `slcdt2008` also covers `SLC2`, since a change here only
# selects that family in CI.
@inline function _slc_target(::Type{T}, i::Int, j::Int) where {T <: AbstractFloat}
    i == 1 && return one(T)
    i == 2 && return -one(T)
    return isodd(j) ? one(T) : -one(T)
end

function _slc_objective(i::Int, n::Int)
    return function (x::AbstractVector{T}) where {T <: AbstractFloat}
        s = (x[i] - _slc_target(T, i, i))^4
        @inbounds for j in 1:n
            if j != i
                s += (x[j] - _slc_target(T, i, j))^2
            end
        end
        return s
    end
end

function _slc_gradient(i::Int, n::Int)
    return function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        @inbounds for j in 1:n
            y = x[j] - _slc_target(T, i, j)
            grad[j] = j == i ? T(4) * y^3 : T(2) * y
        end
        return grad
    end
end

# The objectives are separable: diagonal Hessians.
function _slc_hessian(i::Int, n::Int)
    return function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        @inbounds for j in 1:n
            H[j, j] = T(2)
        end
        H[i, i] = T(12) * (x[i] - _slc_target(T, i, i))^2
        return H
    end
end

function _slc_problem(name::AbstractString, n::Int, ::Val{M}, bounds) where {M}
    return MultiObjectiveProblem(
        n, M, ntuple(i -> _slc_objective(i, n), Val(M));
        name = name,
        bounds = bounds,
        jacobian = ntuple(i -> _slc_gradient(i, n), Val(M)),
        hessian = ntuple(i -> _slc_hessian(i, n), Val(M)),
    )
end
