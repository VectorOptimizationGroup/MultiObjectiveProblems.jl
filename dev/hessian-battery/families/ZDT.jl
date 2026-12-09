# Battery configuration: ZDT family (zdt2000.jl), FEAT-001 step 1.2 (phase-1 pilot).
#
# Singular sets (DEC-022, R2: the Hessian row throws where the Jacobian row
# already throws):
#   ZDT1, ZDT3, ZDT4: f2 at x1 = 0 (sqrt(x1 / g); H11 ~ x1^(-3/2), H1i ~ x1^(-1/2)).
#   ZDT6: f2 at x2 = ... = xn = 0 (mu^(1/4); Hij ~ mu^(-7/4), H1i ~ mu^(-3/4)).
#   ZDT2: none (g >= 1 in the box).
# Near S the true Hessian exceeds floatmax(Float64) (H11 for x1 < ~1e-206 in
# ZDT1/3/4; the x2..xn block for mu < ~1e-176 in ZDT6), so the closures return
# +-Inf there. Since step 1.6 the probe accepts +-Inf at S + 1 ulp
# (nextfloat(0.0)) in exactly those entries (BigFloat value beyond floatmax,
# same sign); before, its "every entry finite" check failed here (family note).
#
# Special points (not singular): zeros of factors and points near S at a
# distance where the 512-bit finite difference stays accurate (its step,
# ~1e-51, must stay far below the distance to S).
#   ZDT1: x1 = 1e-6, 1e-12; x2..xn = 0 (g = 1).
#   ZDT2: x1 = 0 (regular face; H1i = Hij = 0); x2..xn = 0.
#   ZDT3: zeros of sin and cos of 10 pi x1 (x1 = k / 20); x1 = 1e-6.
#   ZDT4: zeros of dg/dxi (xi = 0), of cos(4 pi xi) (xi = 1/8, 3/8) and of
#         d2g/dxi2 (xi = acos(-1 / (80 pi^2)) / (4 pi)); x1 = 1e-6.
#   ZDT6: zeros of f1' (x1 = k / 6, including x1 = 0); x2 = 1e-6, 1e-12 with
#         x3..xn = 0 (near S).

_tail(inst, v) = fill(Float64(v), inst.nvar - 1)

_zdt1_special(inst) = [vcat(1e-6, _tail(inst, 0.5)), vcat(1e-12, _tail(inst, 0.5)),
                       vcat(0.5, _tail(inst, 0.0)), vcat(1.0, _tail(inst, 0.0))]

_zdt2_special(inst) = [vcat(0.0, _tail(inst, 0.5)), vcat(0.0, _tail(inst, 0.0)),
                       vcat(0.5, _tail(inst, 0.0))]

_zdt3_special(inst) = vcat([vcat(k / 20, _tail(inst, 0.3)) for k in 1:20],
                           [vcat(1e-6, _tail(inst, 0.3)), vcat(0.35, _tail(inst, 0.0))])

const _ZDT4_D2G_ZERO = acos(-1 / (80 * pi^2)) / (4 * pi)

_zdt4_special(inst) = begin
    pts = Vector{Float64}[]
    for v in (0.0, 0.125, -0.125, 0.375, _ZDT4_D2G_ZERO, -_ZDT4_D2G_ZERO, 0.25, 0.5)
        push!(pts, vcat(0.5, _tail(inst, v)))
    end
    x = vcat(0.4, [isodd(i) ? 0.0 : _ZDT4_D2G_ZERO for i in 2:inst.nvar])
    push!(pts, x, vcat(1e-6, _tail(inst, 1.0)))
    pts
end

_zdt6_special(inst) = begin
    pts = Vector{Float64}[]
    for k in 0:6
        push!(pts, vcat(k / 6, _tail(inst, 0.5)))
    end
    for s in (1e-6, 1e-12), x1 in (0.0, 0.3, 0.5)
        x = zeros(inst.nvar); x[1] = x1; x[2] = s
        push!(pts, x)
    end
    pts
end

# S = {x1 = 0}: boundary face; paths with x1 increasing (x2..xn may leave the
# box for t <= 0.1, where f2 stays defined: g > 0).
_x1zero_set(tailvals) = SingularSet(
    name = "x1=0",
    rows = [2],
    contains = (x, inst) -> iszero(x[1]),
    bases = inst -> [vcat(0.0, _tail(inst, v)) for v in tailvals],
    directions = (xS, inst) -> begin
        n = inst.nvar
        d2 = zeros(n); d2[1] = 1.0; d2[2] = 0.5
        d3 = zeros(n); d3[1] = 1.0; d3[2:end] .= -0.5
        [vcat(1.0, zeros(n - 1)), d2, d3]
    end,
)

# S = {x2 = ... = xn = 0} of ZDT6 (in the box, sum = 0): one-sided paths
# (x2..xn >= 0).
_zdt6_set = SingularSet(
    name = "x2..xn=0",
    rows = [2],
    contains = (x, inst) -> all(iszero, @view x[2:end]),
    bases = inst -> [vcat(x1, _tail(inst, 0.0)) for x1 in (0.0, 0.3, 0.5, 1.0)],
    directions = (xS, inst) -> begin
        n = inst.nvar
        d1 = zeros(n); d1[2] = 1.0
        d2 = zeros(n); d2[2:end] .= 1.0
        d3 = zeros(n); d3[end] = 1.0; d3[1] = xS[1] < 0.5 ? 0.5 : -0.5
        [d1, d2, d3]
    end,
)

Family(
    name = "ZDT",
    problems = [
        ProblemSpec(name = "ZDT1", special_points = _zdt1_special,
            singular = [_x1zero_set((0.5, 0.0, 1.0))]),
        ProblemSpec(name = "ZDT2", special_points = _zdt2_special),
        ProblemSpec(name = "ZDT3", special_points = _zdt3_special,
            singular = [_x1zero_set((0.3, 0.0, 1.0))]),
        ProblemSpec(name = "ZDT4", special_points = _zdt4_special,
            singular = [_x1zero_set((0.5, 0.0, -2.0))]),
        ProblemSpec(name = "ZDT6", special_points = _zdt6_special,
            singular = [_zdt6_set]),
    ],
    notes = "R2 sets: x1 = 0 (ZDT1/3/4, row 2), x2..xn = 0 (ZDT6, row 2); ZDT2 smooth. " *
            "At the probe's S + 1 ulp point the true Hessian overflows Float64 (+-Inf accepted there).",
)
