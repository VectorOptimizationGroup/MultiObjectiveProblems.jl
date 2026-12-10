# The names retain the numbering of the partially separable test problems of
# Toint (1983). Each objective is one element function of the corresponding
# single-objective problem, following the multiobjective adaptations of Mita,
# Fukuda, and Yamashita (2019), whose bounds the constructors adopt.

"""
    Toi4()

Construct the fixed four-variable, two-objective `Toi4` problem.

The variables are bounded in `[-2, 5]^4`. An analytical Jacobian and objective
Hessians are registered.
"""
function Toi4()
    meta = META["Toi4"]
    n = default_nvar(meta)
    m = default_nobj(meta)

    f1 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return x[1]^2 + x[2]^2 + one(T)
    end

    f2 = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        return T(0.5) * ((x[1] - x[2])^2 + (x[3] - x[4])^2) + one(T)
    end

    df1_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        grad[1] = T(2) * x[1]
        grad[2] = T(2) * x[2]
        grad[3] = zero(T)
        grad[4] = zero(T)
        return grad
    end

    df2_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        diff12 = x[1] - x[2]
        diff34 = x[3] - x[4]
        grad[1] = diff12
        grad[2] = -diff12
        grad[3] = diff34
        grad[4] = -diff34
        return grad
    end

    # Constant Hessians: diag(2, 2, 0, 0) and, from 0.5 * 2 = 1, two 2x2
    # blocks [1 -1; -1 1] on (x1, x2) and (x3, x4).
    d2f1_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = T(2)
        H[2, 2] = T(2)
        return H
    end

    d2f2_dx2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
        fill!(H, zero(T))
        H[1, 1] = one(T)
        H[1, 2] = -one(T)
        H[2, 1] = -one(T)
        H[2, 2] = one(T)
        H[3, 3] = one(T)
        H[3, 4] = -one(T)
        H[4, 3] = -one(T)
        H[4, 4] = one(T)
        return H
    end

    return MultiObjectiveProblem(
        n, m, (f1, f2);
        name = meta.name,
        bounds = (fill(-2.0, n), fill(5.0, n)),
        jacobian = (df1_dx, df2_dx),
        hessian = (d2f1_dx2, d2f2_dx2),
    )
end

"""
    Toi8(; nvar::Int = 3)

Construct the `Toi8` problem with `nobj = nvar`.

Requires `nvar >= 2`. Each variable is bounded in `[-1, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function Toi8(; nvar::Int = 3)
    nvar >= 2 || throw(ArgumentError("nvar must be at least 2 for Toi8"))
    n = nvar
    nobj = nvar
    m = nobj
    meta = META["Toi8"]

    f_list = Vector{Function}(undef, m)
    for idx in 1:m
        f_list[idx] = let idx = idx
            if idx == 1
                function (x::AbstractVector{T}) where {T <: AbstractFloat}
                    return (T(2) * x[1] - one(T))^2
                end
            else
                function (x::AbstractVector{T}) where {T <: AbstractFloat}
                    return T(idx) * (T(2) * x[idx - 1] - x[idx])^2
                end
            end
        end
    end

    jac_rows = Vector{Function}(undef, m)
    for idx in 1:m
        jac_rows[idx] = let idx = idx
            if idx == 1
                function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(grad, zero(T))
                    grad[1] = T(4) * (T(2) * x[1] - one(T))
                    return grad
                end
            else
                function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(grad, zero(T))
                    diff = T(2) * x[idx - 1] - x[idx]
                    grad[idx - 1] = T(4) * T(idx) * diff
                    grad[idx] = -T(2) * T(idx) * diff
                    return grad
                end
            end
        end
    end

    # Constant Hessians: f_1 has 8 at (1, 1); f_i, i >= 2, has the 2x2 block
    # i * [8 -4; -4 2] on (x[i-1], x[i]).
    hess_rows = Vector{Function}(undef, m)
    for idx in 1:m
        hess_rows[idx] = let idx = idx
            if idx == 1
                function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(H, zero(T))
                    H[1, 1] = T(8)
                    return H
                end
            else
                function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(H, zero(T))
                    off = -T(4) * T(idx)
                    H[idx - 1, idx - 1] = T(8) * T(idx)
                    H[idx - 1, idx] = off
                    H[idx, idx - 1] = off
                    H[idx, idx] = T(2) * T(idx)
                    return H
                end
            end
        end
    end

    return MultiObjectiveProblem(
        n, m, f_list;
        name = meta.name,
        bounds = (fill(-1.0, n), fill(1.0, n)),
        jacobian = jac_rows,
        hessian = hess_rows,
    )
end

"""
    Toi9(; nvar::Int = 4)

Construct the `Toi9` problem with `nobj = nvar`.

Requires `nvar >= 2`. Each variable is bounded in `[-1, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function Toi9(; nvar::Int = 4)
    nvar >= 2 || throw(ArgumentError("nvar must be at least 2 for Toi9"))
    n = nvar
    nobj = nvar
    m = nobj
    meta = META["Toi9"]

    f_list = Vector{Function}(undef, m)
    for idx in 1:m
        f_list[idx] = let idx = idx
            if idx == 1
                function (x::AbstractVector{T}) where {T <: AbstractFloat}
                    return (T(2) * x[1] - one(T))^2 + x[2]^2
                end
            elseif idx < n
                function (x::AbstractVector{T}) where {T <: AbstractFloat}
                    diff = T(2) * x[idx - 1] - x[idx]
                    return T(idx) * diff^2 - T(idx - 1) * x[idx - 1]^2 + T(idx) * x[idx]^2
                end
            else
                function (x::AbstractVector{T}) where {T <: AbstractFloat}
                    diff = T(2) * x[n - 1] - x[n]
                    return T(n) * diff^2 - T(n - 1) * x[n - 1]^2
                end
            end
        end
    end

    jac_rows = Vector{Function}(undef, m)
    for idx in 1:m
        jac_rows[idx] = let idx = idx
            if idx == 1
                function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(grad, zero(T))
                    grad[1] = T(4) * (T(2) * x[1] - one(T))
                    grad[2] = T(2) * x[2]
                    return grad
                end
            elseif idx < n
                function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(grad, zero(T))
                    diff = T(2) * x[idx - 1] - x[idx]
                    grad[idx - 1] = T(4) * T(idx) * diff - T(2) * T(idx - 1) * x[idx - 1]
                    grad[idx] = -T(2) * T(idx) * diff + T(2) * T(idx) * x[idx]
                    return grad
                end
            else
                function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(grad, zero(T))
                    diff = T(2) * x[n - 1] - x[n]
                    grad[n - 1] = T(4) * T(n) * diff - T(2) * T(n - 1) * x[n - 1]
                    grad[n] = -T(2) * T(n) * diff
                    return grad
                end
            end
        end
    end

    # Constant Hessians, with the three branches of `f_list`: f_1 is diag(8, 2)
    # on (x1, x2); f_i (1 < i < n) has the block [8i - 2(i-1) -4i; -4i 4i] and
    # f_n the block [8n - 2(n-1) -4n; -4n 2n] on (x[i-1], x[i]).
    hess_rows = Vector{Function}(undef, m)
    for idx in 1:m
        hess_rows[idx] = let idx = idx
            if idx == 1
                function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(H, zero(T))
                    H[1, 1] = T(8)
                    H[2, 2] = T(2)
                    return H
                end
            elseif idx < n
                function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(H, zero(T))
                    off = -T(4) * T(idx)
                    H[idx - 1, idx - 1] = T(8) * T(idx) - T(2) * T(idx - 1)
                    H[idx - 1, idx] = off
                    H[idx, idx - 1] = off
                    H[idx, idx] = T(4) * T(idx)
                    return H
                end
            else
                function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                    fill!(H, zero(T))
                    off = -T(4) * T(n)
                    H[n - 1, n - 1] = T(8) * T(n) - T(2) * T(n - 1)
                    H[n - 1, n] = off
                    H[n, n - 1] = off
                    H[n, n] = T(2) * T(n)
                    return H
                end
            end
        end
    end

    return MultiObjectiveProblem(
        n, m, f_list;
        name = meta.name,
        bounds = (fill(-1.0, n), fill(1.0, n)),
        jacobian = jac_rows,
        hessian = hess_rows,
    )
end

"""
    Toi10(; nvar::Int = 4)

Construct the `Toi10` problem with `nobj = nvar - 1`.

Requires `nvar >= 2`. Each variable is bounded in `[-2, 2]`.
An analytical Jacobian and objective Hessians are registered.
"""
function Toi10(; nvar::Int = 4)
    nvar >= 2 || throw(ArgumentError("nvar must be at least 2 for Toi10"))
    n = nvar
    meta = META["Toi10"]
    nobj = nvar - 1
    m = nobj

    f_rows = Vector{Function}(undef, m)
    for idx in 1:m
        f_rows[idx] = let idx = idx
            function (x::AbstractVector{T}) where {T <: AbstractFloat}
                diff = x[idx + 1] - x[idx]^2
                return T(100) * diff^2 + (x[idx + 1] - one(T))^2
            end
        end
    end

    jac_rows = Vector{Function}(undef, m)
    for idx in 1:m
        jac_rows[idx] = let idx = idx
            function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                fill!(grad, zero(T))
                diff = x[idx + 1] - x[idx]^2
                grad[idx] = -T(400) * diff * x[idx]
                grad[idx + 1] = T(200) * diff + T(2) * (x[idx + 1] - one(T))
                return grad
            end
        end
    end

    # f_i depends on (x[i], x[i+1]) only: with d = x[i+1] - x[i]^2, the block is
    # [800 x[i]^2 - 400 d  -400 x[i]; -400 x[i]  202].
    hess_rows = Vector{Function}(undef, m)
    for idx in 1:m
        hess_rows[idx] = let idx = idx
            function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
                fill!(H, zero(T))
                diff = x[idx + 1] - x[idx]^2
                off = -T(400) * x[idx]
                H[idx, idx] = T(800) * x[idx]^2 - T(400) * diff
                H[idx, idx + 1] = off
                H[idx + 1, idx] = off
                H[idx + 1, idx + 1] = T(200) + T(2)
                return H
            end
        end
    end

    return MultiObjectiveProblem(
        n, m, f_rows;
        name = meta.name,
        bounds = (fill(-2.0, n), fill(2.0, n)),
        jacobian = jac_rows,
        hessian = hess_rows,
    )
end
