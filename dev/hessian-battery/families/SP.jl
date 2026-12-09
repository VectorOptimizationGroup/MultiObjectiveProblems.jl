# Battery configuration: SP family (sp2000.jl), FEAT-001 step 2.8.
# SP1: f1 = (x1 - 1)^2 + (x1 - x2)^2, f2 = (x2 - 3)^2 + (x1 - x2)^2.
# Quadratics with constant Hessians [4 -2; -2 2] and [2 -2; -2 4] (eigenvalues
# 3 -+ sqrt(5), both positive, as `:strictly_convex` in META): entire
# functions, so no singular set (DEC-022) in the recommended box [-100, 100]^2
# nor anywhere in R^2 (no bounds are registered).
#
# Special points (not singular):
#   (1, 1) and (3, 3): minimizers of f1 and f2, the ends of the Pareto set;
#   (1.8, 2.2): the point of the Pareto set for equal weights;
#   (5/3, 7/3): the point of the "SP1 source conventions" test, f = (8/9, 8/9);
#   (1.3, -2.2): the reference point of Huband et al. (2006), Table XVI.
Family(
    name = "SP",
    problems = [
        ProblemSpec(name = "SP1", special_points = inst -> [
            [1.0, 1.0], [3.0, 3.0], [1.8, 2.2],
            [5 / 3, 7 / 3], [1.3, -2.2],
        ]),
    ],
    notes = "Quadratic objectives (constant positive definite Hessians): no singular set.",
)
