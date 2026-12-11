# Battery configuration: JOS family (jos2001.jl), FEAT-001 step 3.6.
#
# JOS1: both Hessians (2/n)·I; no singular set.
# JOS4: f1 = x1 (zero Hessian). f2 = g·psi(t), psi(t) = 1 - t^(1/4) - t^4,
#   t = x1 / g: rank-one Hessian (psi''(t)/g)·w w', w = (1, -c t, ..., -c t).
#   Singular set (DEC-022, R2: the Hessian row throws where the Jacobian row
#   already throws): x1 = 0 (H11 ~ x1^(-7/4), H1i ~ x1^(-3/4)).
#   Near S, H11 exceeds floatmax(Float64) for x1 < ~1e-176, so the closure
#   returns +Inf there; the probe accepts it at S + 1 ulp (nextfloat(0.0)),
#   where H1i (~1e242) stays finite.
#
# Special points of JOS4 (not singular):
#   zeros of H: psi''(t) = 0 at t* = 2^(-8/5) (the whole Hessian vanishes), at
#     x1 = t*·g with x2..xn = 0 (g = 1) and = 0.1 (g = 1.9); e_64 is expected
#     above its threshold there (rel divides the Float64 rounding by a tiny
#     norm; battery README);
#   near S: x1 = 1e-6, 1e-12 with x2..xn = 0.5 and 0, at a distance where the
#     512-bit finite difference stays accurate.

_tail(inst, v) = fill(Float64(v), inst.nvar - 1)

const _JOS4_TSTAR = 2.0^(-8 / 5)

_jos4_special(inst) = [
    vcat(_JOS4_TSTAR, _tail(inst, 0.0)),
    vcat(_JOS4_TSTAR * 1.9, _tail(inst, 0.1)),
    vcat(1e-6, _tail(inst, 0.5)), vcat(1e-12, _tail(inst, 0.5)),
    vcat(1e-6, _tail(inst, 0.0)), vcat(1e-12, _tail(inst, 0.0)),
]

# S = {x1 = 0}: boundary face; paths with x1 increasing (x2..xn may leave the
# box for t <= 0.1, where f2 stays defined: g > 0).
_jos4_set = SingularSet(
    name = "x1=0",
    rows = [2],
    contains = (x, inst) -> iszero(x[1]),
    bases = inst -> [vcat(0.0, _tail(inst, v)) for v in (0.5, 0.0, 1.0)],
    directions = (xS, inst) -> begin
        n = inst.nvar
        d2 = zeros(n); d2[1] = 1.0; d2[2] = 0.5
        d3 = zeros(n); d3[1] = 1.0; d3[2:end] .= -0.5
        [vcat(1.0, zeros(n - 1)), d2, d3]
    end,
)

Family(
    name = "JOS",
    problems = [
        ProblemSpec(name = "JOS1"),
        ProblemSpec(name = "JOS4", special_points = _jos4_special,
            singular = [_jos4_set]),
    ],
    notes = "JOS1 smooth ((2/n)·I). JOS4: R2 set x1 = 0 (row 2); at S + 1 ulp only H11 " *
            "overflows Float64 (+Inf accepted). Zeros of the JOS4 Hessian (t = 2^(-8/5)) " *
            "among the special points: e_64 above threshold expected there.",
)
