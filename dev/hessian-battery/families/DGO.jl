# Battery configuration: DGO family (dgo2000.jl), FEAT-001 step 3.4.
#
# DGO0: two quadratics (constant Hessians 2). DGO1: f1 = sin x, f2 = sin(x + 0.7)
# (Hessians -sin x, -sin(x + 0.7)); no singular set.
#
# DGO2: f1 = x^2 (Hessian 2); f2 = 9 - sqrt(81 - x^2), with
# f2' = x / sqrt(81 - x^2) and f2'' = 81 / (81 - x^2)^(3/2), both divergent at
# the bounds x = +-9 (DEC-022, R5): Jacobian and Hessian row 2 throw there.
# The singular set is the two vertices of the box; the probe walks inwards.
#
# Special points (not singular):
#   DGO1: zeros of the Hessians inside [-10, 13]: x = k pi (f1) and
#         x = k pi - 0.7 (f2). There the exact value is ~1e-16 or less and
#         rel uses the 1e-8 floor, so e_64 of f2 (whose argument x + 0.7 is
#         rounded) is expected above 1e-10 (README; MLF, SSFYY).
#   DGO2: points near the bounds (1e-3, 1e-6, 1e-10 inside, one ulp inside),
#         where 81 - x^2 is small; the Hessian evaluates it as (9 - x)(9 + x).

_dgo1_zeros() = vcat([k * pi for k in -3:4], [k * pi - 0.7 for k in -2:4])

_dgo2_near() = vcat([[s * (9.0 - d)] for s in (-1.0, 1.0) for d in (1e-3, 1e-6, 1e-10)],
                    [[prevfloat(9.0)], [nextfloat(-9.0)]])

_dgo2_set = SingularSet(
    name = "|x1|=9",
    rows = [2],
    contains = (x, inst) -> abs(x[1]) == 9.0,
    bases = inst -> [[9.0], [-9.0]],
    directions = (xS, inst) -> [[-sign(xS[1])]],
)

Family(
    name = "DGO",
    problems = [
        ProblemSpec(name = "DGO0"),
        ProblemSpec(name = "DGO1", special_points = inst -> [[x] for x in _dgo1_zeros()]),
        ProblemSpec(name = "DGO2", special_points = inst -> _dgo2_near(), singular = [_dgo2_set]),
    ],
    notes = "DGO2 row 2 throws at |x1| = 9 (R5, the box vertices). DGO1: zeros of the Hessians " *
            "as special points (e_64 above 1e-10 expected there, rel floor).",
)
