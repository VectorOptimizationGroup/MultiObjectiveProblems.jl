# Battery configuration: FA family (fa2002.jl), FEAT-001 step 3.5.
#
# FA1 (n = 3, m = 3): f1 = E / K, with E = 1 - exp(-4 x1) and K = 1 - exp(-4)
# (smooth everywhere, H11 = -16 exp(-4 x1) / K); f2 and f3 = d - d^(1 - p) f1^p
# with d = x2 + 1 (p = 0.5) and d = x3 + 1 (p = 0.1).
#
# Singular set (DEC-022, R2: the Hessian rows throw where the Jacobian rows
# already throw): x1 = 0, rows 2 and 3 (f1^p; H11 ~ x1^(p - 2), i.e. rates
# -1.5 and -1.9; H1j ~ x1^(p - 1)). Outside the box: x1 < 0 (fractional power
# of a negative number; f itself throws, and the guard x1 > 0 throws first) and
# xj <= -1 (d <= 0): R4, no protection.
# At S + 1 ulp (x1 = nextfloat(0.0)) the true H11 of f2 and f3 exceeds
# floatmax(Float64) (about 1e484 and 1e613): +Inf accepted there by the probe of
# step 1.6; H12 (about -1.9e161) and H13 (about -9.4e289) stay finite.
#
# Special points (not singular): x1 = 1e-6, 1e-12 (near S, where the 512-bit
# finite difference stays accurate) and 1e-20 (1 - exp(-4 x1) rounds to 0 in
# Float64; the Hessian uses -expm1(-4 x1) and must stay finite and accurate),
# each with x2, x3 at the faces 0 and 1; x1 = 1 with d = 1 and 2.
_fa1_special(inst) = vcat(
    [[x1, x2, x3] for x1 in (1e-6, 1e-12, 1e-20) for (x2, x3) in ((0.0, 1.0), (1.0, 0.0), (0.5, 0.5))],
    [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
)

_fa1_x1zero = SingularSet(
    name = "x1=0",
    rows = [2, 3],
    contains = (x, inst) -> iszero(x[1]),
    bases = inst -> [[0.0, 0.5, 0.5], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
    directions = (xS, inst) -> [[1.0, 0.0, 0.0], [1.0, 0.5, -0.5], [1.0, -0.5, 0.5]],
)

Family(
    name = "FA",
    problems = [
        ProblemSpec(name = "FA1", special_points = _fa1_special, singular = [_fa1_x1zero]),
    ],
    notes = "R2 set x1 = 0 (rows 2 and 3, as the Jacobian). At the probe's S + 1 ulp point " *
            "the true H11 of f2 and f3 overflows Float64 (+Inf accepted there).",
)
