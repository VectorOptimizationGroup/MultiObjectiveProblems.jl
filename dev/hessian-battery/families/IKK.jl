# Battery configuration: IKK family (ikk2001.jl), FEAT-001 step 2.5.
# IKK1: f1 = x1^2, f2 = (x1 - 20)^2, f3 = x2^2, quadratics in one variable each
# (constant diagonal Hessians of rank one, norm 2): entire functions, so no
# singular set (DEC-022) in the box [-50, 50]^2 nor anywhere in R^2.
#
# Special points (not singular): points of the Pareto set x1 in [0, 20], x2 = 0
# (its ends are the minimizers of f1 and f2), and points on the lines x1 = 0
# and x1 = 20, where the gradient of f1 or f2 vanishes, away from x2 = 0.
Family(
    name = "IKK",
    problems = [
        ProblemSpec(name = "IKK1", special_points = inst -> [
            [0.0, 0.0], [10.0, 0.0], [20.0, 0.0],
            [0.0, 30.0], [20.0, -30.0],
        ]),
    ],
    notes = "Quadratics in one variable each (constant rank-one Hessians): no singular set.",
)
