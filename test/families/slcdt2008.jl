# Tests specific to the SLCDT family (`src/problems/slcdt2008.jl`).

using Test
using MultiObjectiveProblems

# Schütze et al. (2008), Eqs. (17) and (18).
@testset "Reference values" begin
    @test eval_f(SLCDT1(), [0.3, -0.45]) ≈
          [1.9899091114252, 1.2399091114252] rtol = 1e-12
    @test eval_f(SLCDT1(lambda = 0.0), [0.3, -0.45]) ≈
          [1.5055937104039, 0.75559371040392] rtol = 1e-12
    @test eval_f(SLCDT2(), [0.3, -0.8, 0.15, 0.55, -0.2, 0.7, -0.45, 0.05, 0.9, -0.6]) ≈
          [11.5101, 14.1216, 11.15950625] rtol = 1e-12
end

# The generic Hessian check builds only `SLCDT1()` (`lambda = 0.85`): check the
# Hessian with other values of `lambda` too.
@testset "SLCDT1 Hessian with other lambda" begin
    x = [0.3, -0.45]
    for lambda in (0.0, -2.0, 10.0), i in 1:2
        prob = SLCDT1(lambda = lambda)
        H = eval_hessian_row(prob, x, i)
        ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), H, x)
        @test ok
    end
end

# Each SLCDT2 objective is a fourth power in `x[i]` plus squares in the other
# variables: strictly convex, marked `:strictly_convex`, with a Hessian that is
# singular on the face of the box where the fourth power vanishes.
@testset "SLCDT2 strictly convex with a singular Hessian" begin
    prob = SLCDT2()
    @test META["SLCDT2"].strict_convexity == fill(:strictly_convex, 3)
    for (i, face) in ((1, 1.0), (2, -1.0), (3, 1.0))
        x = fill(0.25, prob.nvar)
        x[i] = face
        H = eval_hessian_row(prob, x, i)
        @test H[i, i] == 0
        @test all(H[j, j] == 2 for j in 1:prob.nvar if j != i)
        step = zeros(prob.nvar)
        step[i] = 0.5
        y = x .- sign(face) .* 2 .* step
        @test eval_f(prob, x .- sign(face) .* step, i) <
              (eval_f(prob, x, i) + eval_f(prob, y, i)) / 2
    end
end

# `SLCDT2` is built by `_slc_problem`, shared with `SLC2`. Its objectives,
# Jacobian and Hessians must stay bit for bit those of the explicit
# implementation below (the one before the shared construction), in each
# floating-point type.
module SLCDT2Reference
f(x::AbstractVector{T}, i) where {T} = begin
    a(j) = i == 1 ? one(T) : i == 2 ? -one(T) : (isodd(j) ? one(T) : -one(T))
    if i == 1
        s = (x[1] - one(T))^4
        for j in 2:10
            s += (x[j] - one(T))^2
        end
    elseif i == 2
        s = (x[2] + one(T))^4
        for j in 1:10
            j != 2 && (s += (x[j] + one(T))^2)
        end
    else
        s = (x[3] - one(T))^4
        for j in 1:10
            j != 3 && (s += (x[j] - a(j))^2)
        end
    end
    s
end
grad(x::AbstractVector{T}, i) where {T} = [begin
        c = i == 1 ? one(T) : i == 2 ? -one(T) : (isodd(j) ? one(T) : -one(T))
        i == 2 ? (j == i ? T(4) * (x[j] + one(T))^3 : T(2) * (x[j] + one(T))) :
                 (j == i ? T(4) * (x[j] - c)^3 : T(2) * (x[j] - c))
    end for j in 1:10]
hess(x::AbstractVector{T}, i) where {T} = begin
    H = zeros(T, 10, 10)
    for j in 1:10
        H[j, j] = T(2)
    end
    H[i, i] = i == 2 ? T(12) * (x[i] + one(T))^2 : T(12) * (x[i] - one(T))^2
    H
end
end

@testset "SLCDT2 unchanged by the shared construction" begin
    prob = SLCDT2()
    @test (prob.nvar, prob.nobj, prob.name) == (10, 3, "SLCDT2")
    @test prob.bounds == (fill(-1.0, 10), fill(1.0, 10))
    rng = Random.MersenneTwister(2008)
    for T in (Float32, Float64, BigFloat), trial in 1:20
        x = T.(2 .* rand(rng, 10) .- 1)
        trial == 1 && (x[1:3] .= T[1, -1, 1])   # the singular faces
        trial == 2 && (x .= T.(-one(T)))
        for i in 1:3
            @test eval_f(prob, x, i) == SLCDT2Reference.f(x, i)
            @test eval_jacobian_row(prob, x, i) == SLCDT2Reference.grad(x, i)
            @test eval_hessian_row(prob, x, i) == SLCDT2Reference.hess(x, i)
        end
    end
end

# A change to the shared construction selects only this family in CI, so the
# derivatives of `SLC2` are checked here too.
@testset "SLC2 through the shared construction" begin
    for n in (2, 3, 10)
        prob = SLC2(nvar = n)
        x = [0.1 * mod(7j, 11) - 0.4 for j in 1:n]
        ok, _ = TestUtils.check_jacobian(y -> eval_f(prob, y), y -> eval_jacobian(prob, y), x)
        @test ok
        for i in 1:2
            ok, _ = TestUtils.check_hessian(y -> eval_f(prob, y, i), eval_hessian_row(prob, x, i), x)
            @test ok
        end
    end
    # The two objectives of `SLC2` with ten variables are the first two of `SLCDT2`.
    x = [0.3, -0.8, 0.15, 0.55, -0.2, 0.7, -0.45, 0.05, 0.9, -0.6]
    @test eval_f(SLC2(), x) == eval_f(SLCDT2(), x)[1:2]
end

# `SLC1` shares the construction of `SLCDT1`: same reference values, no bounds.
@testset "SLCDT1 bounds and SLC1 through the shared construction" begin
    @test SLCDT1().bounds == (fill(-1.5, 2), fill(1.5, 2))
    @test SLCDT1(lambda = 0.0).bounds == (fill(-0.5, 2), fill(0.5, 2))
    @test isnothing(SLC1().bounds)
    @test eval_f(SLC1(), [0.3, -0.45]) ≈ [1.9899091114252, 1.2399091114252] rtol = 1e-12
end
