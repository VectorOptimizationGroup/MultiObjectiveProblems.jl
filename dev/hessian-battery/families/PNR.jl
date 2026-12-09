# Battery configuration: PNR family (pnr2006.jl), FEAT-001 step 2.7.
# PNR (Case 1 of TWO-ON-ONE): f1 = x1^4 + x2^4 - x1^2 + x2^2 - 10 x1 x2 + 20,
# f2 = x1^2 + x2^2. Polynomials, entire functions, so no singular set (DEC-022)
# in the recommended box [-2, 2]^2 nor anywhere in R^2 (no bounds are
# registered). Hessians: [12 x1^2 - 2, -10; -10, 12 x2^2 + 2] (never the zero
# matrix: the cross term is -10) and the constant 2I.
#
# Special points (not singular):
#   (0, 0): saddle of f1 and minimizer of f2;
#   the two minimizers of f1, +-(1.66207, 1.50415) (computed by Newton in BigFloat);
#   zeros of H11 (x1 = +-1/sqrt(6)) at several x2;
#   points of the curve det(H1) = 0, (12 x1^2 - 2)(12 x2^2 + 2) = 100, where H1
#   is singular (one on the face x2 = 2).
const _PNR_R6 = 1 / sqrt(6)

_pnr_special(inst) = [
    [0.0, 0.0],
    [1.6620676596577597, 1.5041505593790212], [-1.6620676596577597, -1.5041505593790212],
    [_PNR_R6, 0.0], [-_PNR_R6, 1.0], [_PNR_R6, -1.5],
    [0.8728715609439694, 1.0], [-0.8728715609439694, -1.0],
    [1.35400640077266, 0.5], [0.5773502691896257, 2.0],
]

Family(
    name = "PNR",
    problems = [
        ProblemSpec(name = "PNR", special_points = _pnr_special),
    ],
    notes = "Polynomial objectives (entire): no singular set.",
)
