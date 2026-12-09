# Battery configuration: FF family (ff1995.jl), FEAT-001 step 2.2.
# FF1: f_i = 1 - exp(-q_i) with q_i quadratic, entire functions, so no singular
# set (DEC-022) in the recommended box [-1, 1]^2 nor anywhere in R^2 (no bounds
# are registered). The Hessian is exp(-q_i) (2I - 4 v v'), v = x - centre_i,
# with eigenvalues 2 exp(-q_i) and (2 - 4|v|^2) exp(-q_i): never the zero matrix.
#
# Special points (not singular):
#   minimizers (1, -1) of f1 and (-1, 1) of f2 (also box vertices);
#   zeros of H11 and H22 ((x1 - 1)^2 = 1/2, (x2 + 1)^2 = 1/2 for f1; mirrored
#   for f2), alone and together, where H is singular or has a zero diagonal;
#   points of the Pareto set x2 = -x1.
const _R = 1 / sqrt(2)

_ff1_special(inst) = [
    [1.0, -1.0], [-1.0, 1.0],
    [1 - _R, -1.0], [1.0, -1 + _R], [1 - _R, -1 + _R],
    [-1 + _R, 1.0], [-1.0, 1 - _R], [-1 + _R, 1 - _R],
    [-0.5, 0.5], [0.5, -0.5], [0.25, -0.25],
]

Family(
    name = "FF",
    problems = [
        ProblemSpec(name = "FF1", special_points = _ff1_special),
    ],
    notes = "1 - exp(-quadratic) objectives (entire): no singular set.",
)
