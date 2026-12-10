# Battery configuration: VU family (vu1997.jl), FEAT-001 step 2.11.
# VU1: f1 = 1/D with D = x1^2 + x2^2 + 1 >= 1, f2 = x1^2 + 3 x2^2 + 1.
#   Hessian of f1: -2/D^2 I + 8/D^3 x x' (never zero: its eigenvalue across x
#   is -2/D^2); f2 has the constant Hessian diag(2, 6).
# VU2: f1 = x1 + x2 + 1 (Hessian 0), f2 = x1^2 + 2 x2 - 1 (Hessian diag(2, 0),
#   singular: not strictly convex, INV-007).
# The only division is by D >= 1, so no singular set (DEC-022) in the box
# [-3, 3]^2 nor anywhere in R^2.
#
# Special points (not singular):
#   (0, 0): maximizer of VU1.f1 (Hessian -2I) and minimizer of VU1.f2;
#   the circle x1^2 + x2^2 = 1/3, where the eigenvalue of VU1.f1 along x is
#   zero (6 r^2 - 2 = 0): (1/sqrt(3), 0), (0, -1/sqrt(3)), (1/sqrt(6), 1/sqrt(6));
#   a zero of H11 of VU1.f1 off that circle, 6 x1^2 = 2 x2^2 + 2: (1, sqrt(2));
#   (1.3, -2.2): the reference point of Huband et al. (2006), Table XVI.
const _VU_R3 = 1 / sqrt(3)
const _VU_R6 = 1 / sqrt(6)

_vu_special(inst) = [
    [0.0, 0.0],
    [_VU_R3, 0.0], [0.0, -_VU_R3], [_VU_R6, _VU_R6],
    [1.0, sqrt(2.0)],
    [1.3, -2.2],
]

Family(
    name = "VU",
    problems = [
        ProblemSpec(name = "VU1", special_points = _vu_special),
        ProblemSpec(name = "VU2", special_points = _vu_special),
    ],
    notes = "Rational objective with denominator >= 1 (VU1.f1) and polynomials of degree <= 2: no singular set.",
)
