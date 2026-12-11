# Derivatives of a product Φ = φ[1]⋯φ[p] of one-variable factors, given each
# factor's value φ[a] and first and second derivatives dφ[a], d2φ[a] with
# respect to its own variable. Writes ∂²Φ into H[1:p, 1:p] (both symmetric
# entries) and ∂Φ into D[1:p]; returns Φ. The products that leave out one or
# two factors are built from prefix and suffix products, never by division, so
# a vanishing factor (a box face) gives no 0/0 (DEC-021, DEC-022 R3).
function _dtlz_product_derivatives!(
    H::AbstractMatrix{T},
    D::AbstractVector{T},
    φ::AbstractVector{T},
    dφ::AbstractVector{T},
    d2φ::AbstractVector{T},
) where {T <: AbstractFloat}
    p = length(φ)
    pre = Vector{T}(undef, p + 1)   # pre[a] = φ[1]⋯φ[a-1]
    suf = Vector{T}(undef, p + 1)   # suf[a] = φ[a]⋯φ[p]
    pre[1] = one(T)
    for a in 1:p
        pre[a+1] = pre[a] * φ[a]
    end
    suf[p+1] = one(T)
    for a in p:-1:1
        suf[a] = φ[a] * suf[a+1]
    end
    for a in 1:p
        others = pre[a] * suf[a+1]
        D[a] = dφ[a] * others
        H[a, a] = d2φ[a] * others
        between = one(T)            # φ[a+1]⋯φ[b-1]
        for b in (a+1):p
            v = dφ[a] * dφ[b] * (pre[a] * between * suf[b+1])
            H[a, b] = v
            H[b, a] = v
            between *= φ[b]
        end
    end
    return pre[p+1]
end

# C(θ) = (sin θ - θ cos θ) / θ³, with C(0) = 1/3; by its series for θ ≤ 1,
# where the closed form cancels.
function _dtlz4_sinc_defect(θ::T) where {T <: AbstractFloat}
    if θ > one(T)
        return (sin(θ) - θ * cos(θ)) / θ^3
    end
    θ2 = θ * θ
    term = one(T) / T(3)              # k = 1: 2k θ^(2k-2) / (2k+1)!
    total = term
    k = 1
    while true
        term *= -θ2 * T(k + 1) / (T(k) * T(2k + 2) * T(2k + 3))
        k += 1
        abs(term) <= eps(T) * abs(total) && break
        total += term
    end
    return total
end

# Value and first and second derivatives of cos(x^α π/2) (`cosine = true`) or
# sin(x^α π/2) for x ≥ 0, written without the removable 0·∞ of the chain rule
# at x = 0 (DEC-022, R5 with R3). The callers throw before reaching the
# singular cases (cosine: α ∈ (0, 1) \ {1/2}; sine: α ∈ (0, 2) \ {1}).
function _dtlz4_factor(x::T, α::T, cosine::Bool) where {T <: AbstractFloat}
    θ = x^α * π / T(2)
    c = cos(θ)
    if cosine
        S = sinc(x^α / T(2))          # sin θ / θ
        d1 = -(π / T(2))^2 * α * x^(T(2) * α - one(T)) * S
        d2 = if α == T(0.5)
            (π / T(2))^4 * _dtlz4_sinc_defect(θ) / T(4)
        else
            -(π / T(2))^2 * α * x^(T(2) * α - T(2)) * (α * c + (α - one(T)) * S)
        end
        return c, d1, d2
    else
        s = sin(θ)
        dθ = π / T(2) * α * x^(α - one(T))
        d2θ = α == one(T) ? zero(T) : π / T(2) * α * (α - one(T)) * x^(α - T(2))
        return s, dθ * c, d2θ * c - dθ^2 * s
    end
end

# Hessian of objective i of DTLZ1-DTLZ4, f_i = s·(1 + g(tail))·Φ(head), with
# Φ = φ_1(x_1)⋯φ_p(x_p), p = m - 1 for i = 1 and p = m - i + 1 otherwise (the
# last factor being the sine or 1 - x factor), and g = Σ_{t ≥ m} γ(x_t).
# `factor(a)` returns (φ_a, φ_a', φ_a'') at x_a; `gder(xt)` returns (γ', γ'').
function _dtlz_separable_hessian!(
    H::AbstractMatrix{T},
    x::AbstractVector{T},
    m::Int,
    i::Int,
    s::T,
    gx::T,
    factor,
    gder,
) where {T <: AbstractFloat}
    fill!(H, zero(T))
    n = length(x)
    p = i == 1 ? m - 1 : m - i + 1
    φ = Vector{T}(undef, p)
    dφ = Vector{T}(undef, p)
    d2φ = Vector{T}(undef, p)
    D = Vector{T}(undef, p)
    for a in 1:p
        φ[a], dφ[a], d2φ[a] = factor(a)
    end
    Φ = _dtlz_product_derivatives!(view(H, 1:p, 1:p), D, φ, dφ, d2φ)
    scale = s * (one(T) + gx)
    for b in 1:p, a in 1:p
        H[a, b] *= scale
    end
    for t in m:n
        dγ, d2γ = gder(x[t])
        for a in 1:p
            v = s * dγ * D[a]
            H[a, t] = v
            H[t, a] = v
        end
        H[t, t] = s * d2γ * Φ
    end
    return H
end

"""
    DTLZ1(; k::Int = 5, nobj::Int = 3)

Construct the `DTLZ1` problem with `nvar = k + nobj - 1` (default: 7).

`k` counts the trailing variables in the auxiliary function `g`.
Requires `k >= 1` and `nobj >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function DTLZ1(; k::Int = 5, nobj::Int = 3)
    m = nobj
    k >= 1 || throw(ArgumentError("k must be at least 1"))
    nobj >= 2 || throw(ArgumentError("nobj must be at least 2"))

    n = k + m - 1
    meta = META["DTLZ1"]

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_term = zero(T)
        for i in m:n
            sum_term += (x[i] - T(0.5))^2 - cos(T(20) * π * (x[i] - T(0.5)))
        end
        return T(100) * (T(k) + sum_term)
    end

    objectives = Function[]

    for i in 1:m
        f_i = function (x::AbstractVector{T}) where {T <: AbstractFloat}
            gx = g(x)
            result = T(0.5) * (one(T) + gx)

            for j in 1:(m-i)
                result *= x[j]
            end

            if i > 1
                result *= (one(T) - x[m-i+1])
            end

            return result
        end
        push!(objectives, f_i)
    end

    gradients = Function[]

    for i in 1:m
        df_i_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(grad, zero(T))

            gx = g(x)

            prod_term = one(T)
            for j in 1:(m-i)
                prod_term *= x[j]
            end

            if i > 1
                prod_term *= (one(T) - x[m-i+1])
            end

            for j in 1:(m-i)
                other_prod = one(T)
                for l in 1:(m-i)
                    if l != j
                        other_prod *= x[l]
                    end
                end
                if i > 1
                    other_prod *= (one(T) - x[m-i+1])
                end
                grad[j] = T(0.5) * (one(T) + gx) * other_prod
            end

            if i > 1
                grad[m-i+1] = -T(0.5) * (one(T) + gx) * prod(view(x, 1:(m-i)); init = one(T))
            end

            for j in m:n
                dg_dx = T(100) * (T(2) * (x[j] - T(0.5)) + T(20) * π * sin(T(20) * π * (x[j] - T(0.5))))
                grad[j] = T(0.5) * dg_dx * prod_term
            end

            return grad
        end
        push!(gradients, df_i_dx)
    end

    hessians = Function[]

    for i in 1:m
        d2f_i = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            # Factors x_a (a ≤ m - i) and 1 - x_{m-i+1}: products, no division.
            factor = a -> a <= m - i ? (x[a], one(T), zero(T)) : (one(T) - x[a], -one(T), zero(T))
            gder = function (xt)
                arg = T(20) * π * (xt - T(0.5))
                dg = T(100) * (T(2) * (xt - T(0.5)) + T(20) * π * sin(arg))
                d2g = T(100) * (T(2) + T(20) * π * T(20) * π * cos(arg))
                return dg, d2g
            end
            return _dtlz_separable_hessian!(H, x, m, i, T(0.5), g(x), factor, gder)
        end
        push!(hessians, d2f_i)
    end

    return MultiObjectiveProblem(
        n,
        m,
        objectives;
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = gradients,
        hessian = hessians,
    )
end

"""
    DTLZ2(; k::Int = 10, nobj::Int = 3)

Construct the `DTLZ2` problem with `nvar = k + nobj - 1` (default: 12).

`k` counts the trailing variables in the auxiliary function `g`.
Requires `k >= 1` and `nobj >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function DTLZ2(; k::Int = 10, nobj::Int = 3)
    m = nobj
    k >= 1 || throw(ArgumentError("k must be at least 1"))
    nobj >= 2 || throw(ArgumentError("nobj must be at least 2"))

    n = k + m - 1
    meta = META["DTLZ2"]

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_term = zero(T)
        for i in m:n
            sum_term += (x[i] - T(0.5))^2
        end
        return sum_term
    end

    objectives = Function[]

    for i in 1:m
        f_i = function (x::AbstractVector{T}) where {T <: AbstractFloat}
            gx = g(x)
            result = one(T) + gx

            for j in 1:(m-i)
                result *= cos(x[j] * π / T(2))
            end

            if i > 1
                result *= sin(x[m-i+1] * π / T(2))
            end

            return result
        end
        push!(objectives, f_i)
    end

    gradients = Function[]

    for i in 1:m
        df_i_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(grad, zero(T))
            gx = g(x)

            prod_term = one(T)
            for j in 1:(m-i)
                prod_term *= cos(x[j] * π / T(2))
            end

            if i > 1
                prod_term *= sin(x[m-i+1] * π / T(2))
            end

            for j in 1:(m-i)
                other_prod = one(T)
                for l in 1:(m-i)
                    if l != j
                        other_prod *= cos(x[l] * π / T(2))
                    end
                end
                if i > 1
                    other_prod *= sin(x[m-i+1] * π / T(2))
                end
                grad[j] = (one(T) + gx) * (-(π / T(2))) * sin(x[j] * π / T(2)) * other_prod
            end

            if i > 1
                other_prod = one(T)
                for j in 1:(m-i)
                    other_prod *= cos(x[j] * π / T(2))
                end
                grad[m-i+1] = (one(T) + gx) * (π / T(2)) * cos(x[m-i+1] * π / T(2)) * other_prod
            end

            for j in m:n
                grad[j] = T(2) * (x[j] - T(0.5)) * prod_term
            end

            return grad
        end
        push!(gradients, df_i_dx)
    end

    hessians = Function[]

    for i in 1:m
        d2f_i = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            # Factors cos(x_a π/2) (a ≤ m - i) and sin(x_{m-i+1} π/2).
            factor = function (a)
                θ = x[a] * π / T(2)
                if a <= m - i
                    return cos(θ), -(π / T(2)) * sin(θ), -(π / T(2))^2 * cos(θ)
                else
                    return sin(θ), π / T(2) * cos(θ), -(π / T(2))^2 * sin(θ)
                end
            end
            gder = xt -> (T(2) * (xt - T(0.5)), T(2))
            return _dtlz_separable_hessian!(H, x, m, i, one(T), g(x), factor, gder)
        end
        push!(hessians, d2f_i)
    end

    return MultiObjectiveProblem(
        n,
        m,
        objectives;
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = gradients,
        hessian = hessians,
    )
end

"""
    DTLZ3(; k::Int = 10, nobj::Int = 3)

Construct the `DTLZ3` problem with `nvar = k + nobj - 1` (default: 12).

`k` counts the trailing variables in the auxiliary function `g`.
Requires `k >= 1` and `nobj >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function DTLZ3(; k::Int = 10, nobj::Int = 3)
    m = nobj
    k >= 1 || throw(ArgumentError("k must be at least 1"))
    nobj >= 2 || throw(ArgumentError("nobj must be at least 2"))

    n = k + m - 1
    meta = META["DTLZ3"]

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_term = zero(T)
        for i in m:n
            sum_term += (x[i] - T(0.5))^2 - cos(T(20) * π * (x[i] - T(0.5)))
        end
        return T(100) * (T(k) + sum_term)
    end

    objectives = Function[]

    for i in 1:m
        f_i = function (x::AbstractVector{T}) where {T <: AbstractFloat}
            gx = g(x)
            result = one(T) + gx

            for j in 1:(m-i)
                result *= cos(x[j] * π / T(2))
            end

            if i > 1
                result *= sin(x[m-i+1] * π / T(2))
            end

            return result
        end
        push!(objectives, f_i)
    end

    gradients = Function[]

    for i in 1:m
        df_i_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(grad, zero(T))
            gx = g(x)

            prod_term = one(T)
            for j in 1:(m-i)
                prod_term *= cos(x[j] * π / T(2))
            end

            if i > 1
                prod_term *= sin(x[m-i+1] * π / T(2))
            end

            for j in 1:(m-i)
                other_prod = one(T)
                for l in 1:(m-i)
                    if l != j
                        other_prod *= cos(x[l] * π / T(2))
                    end
                end
                if i > 1
                    other_prod *= sin(x[m-i+1] * π / T(2))
                end
                grad[j] = (one(T) + gx) * (-(π / T(2))) * sin(x[j] * π / T(2)) * other_prod
            end

            if i > 1
                other_prod = one(T)
                for j in 1:(m-i)
                    other_prod *= cos(x[j] * π / T(2))
                end
                grad[m-i+1] = (one(T) + gx) * (π / T(2)) * cos(x[m-i+1] * π / T(2)) * other_prod
            end

            for j in m:n
                dg_dx = T(100) * (T(2) * (x[j] - T(0.5)) + T(20) * π * sin(T(20) * π * (x[j] - T(0.5))))
                grad[j] = dg_dx * prod_term
            end

            return grad
        end
        push!(gradients, df_i_dx)
    end

    hessians = Function[]

    for i in 1:m
        d2f_i = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            # Factors cos(x_a π/2) (a ≤ m - i) and sin(x_{m-i+1} π/2).
            factor = function (a)
                θ = x[a] * π / T(2)
                if a <= m - i
                    return cos(θ), -(π / T(2)) * sin(θ), -(π / T(2))^2 * cos(θ)
                else
                    return sin(θ), π / T(2) * cos(θ), -(π / T(2))^2 * sin(θ)
                end
            end
            gder = function (xt)
                arg = T(20) * π * (xt - T(0.5))
                dg = T(100) * (T(2) * (xt - T(0.5)) + T(20) * π * sin(arg))
                d2g = T(100) * (T(2) + T(20) * π * T(20) * π * cos(arg))
                return dg, d2g
            end
            return _dtlz_separable_hessian!(H, x, m, i, one(T), g(x), factor, gder)
        end
        push!(hessians, d2f_i)
    end

    return MultiObjectiveProblem(
        n,
        m,
        objectives;
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = gradients,
        hessian = hessians,
    )
end

"""
    DTLZ4(; k::Int = 10, nobj::Int = 3, alpha::Real = 100.0)

Construct the `DTLZ4` problem with `nvar = k + nobj - 1` (default: 12).

`k` counts the trailing variables in the auxiliary function `g`.
Requires `k >= 1` and `nobj >= 2`, with angular exponent `alpha > 0`. Each
variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.

For `alpha < 2` and `alpha != 1`, some derivatives are undefined on the faces `x[a] == 0` of
the first `nobj - 1` variables; there, the affected rows throw a
`DomainError`, while objective values and the other rows remain defined. Row
`i` involves `cos(π x[a]^alpha / 2)` for `a <= nobj - i` and
`sin(π x[a]^alpha / 2)` for `a = nobj - i + 1`. At `x[a] == 0`, the
Jacobian row throws when `alpha < 1/2` (cosine factor) or `alpha < 1` (sine
factor); the Hessian row throws when `alpha < 1` and `alpha != 1/2` (cosine
factor) or `alpha < 2` and `alpha != 1` (sine factor). The default
`alpha = 100` is unaffected.
"""
function DTLZ4(; k::Int = 10, nobj::Int = 3, alpha::Real = 100.0)
    m = nobj
    k >= 1 || throw(ArgumentError("k must be at least 1"))
    nobj >= 2 || throw(ArgumentError("nobj must be at least 2"))
    @assert alpha > 0 "alpha must be positive"

    n = k + m - 1
    meta = META["DTLZ4"]

    g = function (x::AbstractVector{T}) where {T <: AbstractFloat}
        sum_term = zero(T)
        for i in m:n
            sum_term += (x[i] - T(0.5))^2
        end
        return sum_term
    end

    objectives = Function[]

    for i in 1:m
        f_i = function (x::AbstractVector{T}) where {T <: AbstractFloat}
            alpha_T = T(alpha)
            gx = g(x)
            result = one(T) + gx

            for j in 1:(m-i)
                result *= cos(x[j]^alpha_T * π / T(2))
            end

            if i > 1
                result *= sin(x[m-i+1]^alpha_T * π / T(2))
            end

            return result
        end
        push!(objectives, f_i)
    end

    gradients = Function[]

    for i in 1:m
        df_i_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(grad, zero(T))
            alpha_T = T(alpha)
            # DEC-022, R5: at x_a = 0 the derivative of cos(x_a^α π/2) diverges
            # for α < 1/2, and that of sin(x_a^α π/2) for α < 1.
            if alpha_T < T(0.5)
                for j in 1:(m-i)
                    iszero(x[j]) && throw(DomainError(
                        x[j],
                        "DTLZ4 Jacobian row $i requires x[$j] > 0 when alpha < 1/2; " *
                        "its x[$j] derivative is undefined at x[$j] = 0.",
                    ))
                end
            end
            if i > 1 && alpha_T < one(T) && iszero(x[m-i+1])
                throw(DomainError(
                    x[m-i+1],
                    "DTLZ4 Jacobian row $i requires x[$(m-i+1)] > 0 when alpha < 1; " *
                    "its x[$(m-i+1)] derivative is undefined at x[$(m-i+1)] = 0.",
                ))
            end
            gx = g(x)

            prod_term = one(T)
            for j in 1:(m-i)
                prod_term *= cos(x[j]^alpha_T * π / T(2))
            end

            if i > 1
                prod_term *= sin(x[m-i+1]^alpha_T * π / T(2))
            end

            for j in 1:(m-i)
                other_prod = one(T)
                for l in 1:(m-i)
                    if l != j
                        other_prod *= cos(x[l]^alpha_T * π / T(2))
                    end
                end
                if i > 1
                    other_prod *= sin(x[m-i+1]^alpha_T * π / T(2))
                end
                grad[j] = if iszero(x[j])
                    # DEC-022, R5 with R3: α x^(α-1) sin(x^α π/2) is 0·∞ at
                    # x = 0; its limit is π/4 for α = 1/2 and 0 for α > 1/2.
                    (one(T) + gx) * (-(π / T(2))) * (alpha_T == T(0.5) ? π / T(4) : zero(T)) * other_prod
                else
                    (one(T) + gx) * (-(π / T(2))) * alpha_T * x[j]^(alpha_T - one(T)) * sin(x[j]^alpha_T * π / T(2)) * other_prod
                end
            end

            if i > 1
                other_prod = one(T)
                for j in 1:(m-i)
                    other_prod *= cos(x[j]^alpha_T * π / T(2))
                end
                grad[m-i+1] = (one(T) + gx) * (π / T(2)) * alpha_T * x[m-i+1]^(alpha_T - one(T)) * cos(x[m-i+1]^alpha_T * π / T(2)) * other_prod
            end

            for j in m:n
                grad[j] = T(2) * (x[j] - T(0.5)) * prod_term
            end

            return grad
        end
        push!(gradients, df_i_dx)
    end

    hessians = Function[]

    for i in 1:m
        d2f_i = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            alpha_T = T(alpha)
            # DEC-022, R5: at x_a = 0 the second derivative of cos(x_a^α π/2)
            # diverges for α ∈ (0, 1) \ {1/2}, and that of sin(x_a^α π/2) for
            # α ∈ (0, 2) \ {1}.
            if alpha_T < one(T) && alpha_T != T(0.5)
                for j in 1:(m-i)
                    iszero(x[j]) && throw(DomainError(
                        x[j],
                        "DTLZ4 Hessian row $i requires x[$j] > 0 when alpha < 1 and alpha ≠ 1/2; " *
                        "its x[$j] derivatives are undefined at x[$j] = 0.",
                    ))
                end
            end
            if i > 1 && alpha_T < T(2) && alpha_T != one(T) && iszero(x[m-i+1])
                throw(DomainError(
                    x[m-i+1],
                    "DTLZ4 Hessian row $i requires x[$(m-i+1)] > 0 when alpha < 2 and alpha ≠ 1; " *
                    "its x[$(m-i+1)] derivatives are undefined at x[$(m-i+1)] = 0.",
                ))
            end
            factor = a -> _dtlz4_factor(x[a], alpha_T, a <= m - i)
            gder = xt -> (T(2) * (xt - T(0.5)), T(2))
            return _dtlz_separable_hessian!(H, x, m, i, one(T), g(x), factor, gder)
        end
        push!(hessians, d2f_i)
    end

    return MultiObjectiveProblem(
        n,
        m,
        objectives;
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = gradients,
        hessian = hessians,
    )
end

"""
    DTLZ5(; k::Int = 10, nobj::Int = 5)

Construct the `DTLZ5` problem with `nvar = k + nobj - 1` (default: 14).

`k` counts the trailing variables in the auxiliary function `g`.
Requires `k >= 1` and `nobj >= 2`. Each variable is bounded in `[0, 1]`.
An analytical Jacobian and objective Hessians are registered.
"""
function DTLZ5(; k::Int = 10, nobj::Int = 5)
    m = nobj
    k >= 1 || throw(ArgumentError("k must be at least 1"))
    nobj >= 2 || throw(ArgumentError("nobj must be at least 2"))

    n = k + m - 1
    meta = META["DTLZ5"]

    objectives = Function[]

    for ind in 1:m
        f_ind = function (x::AbstractVector{T}) where {T <: AbstractFloat}
            faux = zero(T)
            for i in m:n
                faux += (x[i] - T(0.5))^2
            end

            a = π / (T(4) * (one(T) + faux))

            f = one(T) + faux
            for i in 1:(m-ind)
                theta_i = i == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * faux * x[i])
                f *= cos(theta_i)
            end

            if ind > 1
                theta_i = m - ind + 1 == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * faux * x[m-ind+1])
                f *= sin(theta_i)
            end

            return f
        end
        push!(objectives, f_ind)
    end

    gradients = Function[]

    for ind in 1:m
        df_ind_dx = function (grad::AbstractVector{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(grad, zero(T))

            faux = zero(T)
            for i in m:n
                faux += (x[i] - T(0.5))^2
            end

            a = π / (T(4) * (one(T) + faux))
            b = a * T(2) * faux

            faux = one(T) + faux

            for i in 1:(m-ind)
                grad[i] = faux
            end

            for i in 1:(m-ind)
                for j in 1:(m-ind)
                    theta_j = j == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (faux - one(T)) * x[j])
                    if j == i
                        thetader_i = i == 1 ? π / T(2) : b
                        grad[i] = -grad[i] * thetader_i * sin(theta_j)
                    else
                        grad[i] *= cos(theta_j)
                    end
                end
                if ind > 1
                    theta_i = m - ind + 1 == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (faux - one(T)) * x[m-ind+1])
                    grad[i] *= sin(theta_i)
                end
            end

            if ind > 1
                idx = m - ind + 1
                theta_idx = idx == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (faux - one(T)) * x[idx])
                thetader_idx = idx == 1 ? π / T(2) : b
                grad[idx] = faux * thetader_idx * cos(theta_idx)
                for j in 1:(m-ind)
                    theta_j = j == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (faux - one(T)) * x[j])
                    grad[idx] *= cos(theta_j)
                end
            end

            one_plus_g = faux

            # For tail variables, account for both the direct `(1 + g)` factor
            # and the dependence of transformed angles on `g`.
            for i in m:n
                dg_dx = T(2) * (x[i] - T(0.5))

                cos_prod = one(T)
                for j in 1:(m-ind)
                    theta_j = j == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (one_plus_g - one(T)) * x[j])
                    cos_prod *= cos(theta_j)
                end

                sin_factor = one(T)
                if ind > 1
                    idx = m - ind + 1
                    theta_idx = idx == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * (one_plus_g - one(T)) * x[idx])
                    sin_factor = sin(theta_idx)
                end

                deriv = dg_dx * cos_prod * sin_factor

                sum_term = zero(T)
                for j in 2:(m-1)
                    if j <= m - ind
                        theta_j = a * (one(T) + T(2) * (one_plus_g - one(T)) * x[j])
                        dtheta = dg_dx * a * ( - (one(T) + T(2) * (one_plus_g - one(T)) * x[j]) / one_plus_g + T(2) * x[j] )
                        sum_term -= tan(theta_j) * dtheta
                    end
                end
                dcos_prod = cos_prod * sum_term

                dsin_factor = zero(T)
                if ind > 1
                    k_idx = m - ind + 1
                    if k_idx >= 2
                        theta_k = a * (one(T) + T(2) * (one_plus_g - one(T)) * x[k_idx])
                        dtheta_k = dg_dx * a * ( - (one(T) + T(2) * (one_plus_g - one(T)) * x[k_idx]) / one_plus_g + T(2) * x[k_idx] )
                        dsin_factor = cos(theta_k) * dtheta_k
                    end
                end

                deriv += one_plus_g * (dcos_prod * sin_factor + cos_prod * dsin_factor)
                grad[i] = deriv
            end

            return grad
        end
        push!(gradients, df_ind_dx)
    end

    # f = h Φ(θ), h = 1 + g, Φ = ∏ cos θ_j [· sin θ_{m-ind+1}], with θ_1 = x_1 π/2
    # and θ_j = π/(4h)(1 + 2g x_j) = (π/4)(2x_j + (1 - 2x_j)u), u = 1/h (j ≥ 2):
    # ∂θ_j/∂x_j = 2ag (the Jacobian's b) and ∂θ_j/∂x_t = -γ_j g'_t u², with
    # γ_j = (π/4)(1 - 2x_j). With D_j = ∂Φ/∂θ_j, D_ij = ∂²Φ/∂θ_i∂θ_j and
    # S₁ = Σ γ_j D_j, S₂ = Σ γ_i γ_j D_ij, W_a = Σ γ_j D_aj (sums over j ≥ 2):
    #   H_ab = h θ'_a θ'_b D_ab,
    #   H_at = g'_t (θ'_a D_a - u θ'_a W_a + [a ≥ 2] (π/2) u D_a),
    #   H_ts = 2δ_ts (Φ - S₁u) + g'_t g'_s S₂ u³.
    # Excluded products instead of Σ tan (no 0/0 where a cosine vanishes).
    hessians = Function[]

    for ind in 1:m
        d2f_ind = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: AbstractFloat}
            fill!(H, zero(T))
            p = ind == 1 ? m - 1 : m - ind + 1

            faux = zero(T)
            for i in m:n
                faux += (x[i] - T(0.5))^2
            end

            a = π / (T(4) * (one(T) + faux))
            h = one(T) + faux
            u = one(T) / h

            φ = Vector{T}(undef, p)
            dφ = Vector{T}(undef, p)
            d2φ = Vector{T}(undef, p)
            D = Vector{T}(undef, p)
            dθ = Vector{T}(undef, p)
            γ = Vector{T}(undef, p)
            for j in 1:p
                theta_j = j == 1 ? x[1] * π / T(2) : a * (one(T) + T(2) * faux * x[j])
                if j <= m - ind
                    φ[j], dφ[j], d2φ[j] = cos(theta_j), -sin(theta_j), -cos(theta_j)
                else
                    φ[j], dφ[j], d2φ[j] = sin(theta_j), cos(theta_j), -sin(theta_j)
                end
                dθ[j] = j == 1 ? π / T(2) : a * T(2) * faux
                γ[j] = j == 1 ? zero(T) : π / T(4) * (one(T) - T(2) * x[j])
            end

            Φ = _dtlz_product_derivatives!(view(H, 1:p, 1:p), D, φ, dφ, d2φ)

            V = Vector{T}(undef, p)
            S1 = zero(T)
            S2 = zero(T)
            for a_idx in 1:p
                W = zero(T)
                for j in 1:p
                    W += H[a_idx, j] * γ[j]
                end
                S1 += γ[a_idx] * D[a_idx]
                S2 += γ[a_idx] * W
                V[a_idx] = dθ[a_idx] * D[a_idx] - u * dθ[a_idx] * W +
                           (a_idx >= 2 ? π / T(2) * u * D[a_idx] : zero(T))
            end

            for b_idx in 1:p, a_idx in 1:b_idx
                v = H[a_idx, b_idx] * (h * dθ[a_idx] * dθ[b_idx])
                H[a_idx, b_idx] = v
                H[b_idx, a_idx] = v
            end

            for t in m:n
                dg_t = T(2) * (x[t] - T(0.5))
                for a_idx in 1:p
                    v = dg_t * V[a_idx]
                    H[a_idx, t] = v
                    H[t, a_idx] = v
                end
                for s in m:t
                    dg_s = T(2) * (x[s] - T(0.5))
                    v = dg_t * dg_s * S2 * u^3
                    if s == t
                        v += T(2) * (Φ - S1 * u)
                    end
                    H[t, s] = v
                    H[s, t] = v
                end
            end

            return H
        end
        push!(hessians, d2f_ind)
    end

    return MultiObjectiveProblem(
        n,
        m,
        objectives;
        name = meta.name,
        bounds = (zeros(n), ones(n)),
        jacobian = gradients,
        hessian = hessians,
    )
end
