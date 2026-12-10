# Battery configuration: IM family (im1998.jl), FEAT-001 step 3.1.
#
# IM1: f1 = 2 sqrt(x1) (H11 = -x1^(-3/2) / 2), f2 = x1 (1 - x2) + 5 (constant
# Hessian [0 -1; -1 0]). The only non-smooth set is the branch point of the
# square root, x1 = 0 (f1 is not C^2 there and undefined for x1 < 0), at
# distance 1 from the box [1, 4] x [1, 2]: DEC-022, R4 (no guard, as for the
# Jacobian), so no singular set is declared.
#
# Special points (not singular): the face x1 = 1, nearest to x1 = 0, where
# |H11| is largest (1/2), and its corners.
Family(
    name = "IM",
    problems = [
        ProblemSpec(name = "IM1",
            special_points = inst -> [[1.0, 1.0], [1.0, 1.5], [1.0, 2.0],
                                      [nextfloat(1.0), 1.25], [4.0, 1.5]]),
    ],
    notes = "Branch point x1 = 0 of sqrt outside the box (R4): no singular set.",
)
