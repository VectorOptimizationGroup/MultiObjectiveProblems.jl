# Battery self-test (phase 0): a synthetic problem, not part of the catalog,
# built with the package's own `MultiObjectiveProblem` constructor, whose first
# Hessian has a declared singular set. It exercises the exemption of points in
# S, the probe (expected rate -1/2: H₁₁ = 0.75/√x₁) and the DomainError check.
#
#   f₁(x) = x₁√x₁ + x₂²,  f₂(x) = (x₁ - 1)² + x₁x₂ + x₂²,  x ∈ [0, 1]².
#   S = {x₁ = 0}: ∇²f₁ undefined (R1 guard, DomainError in row 1 only).
function _selftest_build(M, kw)
    f1 = function (x::AbstractVector{T}) where {T <: Real}
        return x[1] * sqrt(x[1]) + x[2]^2
    end
    f2 = function (x::AbstractVector{T}) where {T <: Real}
        return (x[1] - one(T))^2 + x[1] * x[2] + x[2]^2
    end
    g1 = function (g::AbstractVector{T}, x::AbstractVector{T}) where {T <: Real}
        g[1] = T(1.5) * sqrt(x[1])
        g[2] = T(2) * x[2]
        return g
    end
    g2 = function (g::AbstractVector{T}, x::AbstractVector{T}) where {T <: Real}
        g[1] = T(2) * (x[1] - one(T)) + x[2]
        g[2] = x[1] + T(2) * x[2]
        return g
    end
    h1 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: Real}
        iszero(x[1]) && throw(DomainError(x[1], "Hessian of f1 undefined at x[1] = 0"))
        H[1, 1] = T(0.75) / sqrt(x[1])
        H[1, 2] = zero(T)
        H[2, 1] = zero(T)
        H[2, 2] = T(2)
        return H
    end
    h2 = function (H::AbstractMatrix{T}, x::AbstractVector{T}) where {T <: Real}
        H[1, 1] = T(2)
        H[1, 2] = one(T)
        H[2, 1] = one(T)
        H[2, 2] = T(2)
        return H
    end
    return M.MultiObjectiveProblem(2, 2, (f1, f2); name = "SELFTEST1",
        bounds = ([0.0, 0.0], [1.0, 1.0]), jacobian = (g1, g2), hessian = (h1, h2))
end

Family(
    name = "SELFTEST",
    problems = [ProblemSpec(
        name = "SELFTEST1",
        build = _selftest_build,
        special_points = inst -> [[0.0, 0.5], [0.0, 0.0]],
        singular = [SingularSet(
            name = "x1=0",
            rows = [1],
            contains = (x, inst) -> iszero(x[1]),
            bases = inst -> [[0.0, 0.5], [0.0, 0.25]],
            directions = (xS, inst) -> [[1.0, 0.0], [1.0, 0.5], [1.0, -0.5]],
        )],
        npoints = n -> 2_000,
    )],
    notes = "Synthetic self-test of the battery (not a catalog problem).",
)
