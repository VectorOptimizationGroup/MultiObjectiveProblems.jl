# Battery configuration: BK family (bk1996.jl), FEAT-001 step 2.1.
# Both objectives are quadratics (constant Hessian 2I): entire functions, so no
# singular set (DEC-022) in the box nor anywhere in R^2.
#
# Special points (not singular): the minimizers of each objective, (0, 0) for
# f1 and (5, 5) for f2 (gradient zero), both inside the box [-5, 10]^2.
Family(
    name = "BK",
    problems = [
        ProblemSpec(name = "BK1", special_points = inst -> [[0.0, 0.0], [5.0, 5.0]]),
    ],
    notes = "Quadratic objectives (constant Hessian 2I): no singular set.",
)
