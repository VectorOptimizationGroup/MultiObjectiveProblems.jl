# Battery configuration: Lov family (lov2011.jl), FEAT-001 step 3.3.
#
# Lov1, Lov3: quadratics (constant Hessians). Lov4: f1 = |x|^2 plus two
# Gaussians (dense Hessian), f2 quadratic. Lov5: f1, f2 = -sqrt(2)/2 (+-x1 + h),
# h a sum of two Gaussians in R^3 (dense, smooth everywhere). None of them has a
# singular set.
#
# Lov2: f1 = x2 (zero Hessian), f2 = -(x2 - x1^3) / (x1 + 1). f2 itself, its
# gradient and its Hessian have a pole at x1 = -1, at distance 0.25 from the
# recommended box [-0.75, 0.75]^2 (no registered bounds): DEC-022, R4 (no guard,
# as for the Jacobian), so no singular set is declared.
#
# Lov6: f2 contains sqrt(x1), which has no derivatives at x1 = 0, at distance
# 0.1 from the registered box (x1 in [0.1, 0.425]): R4, no singular set.
#
# Special points (not singular): Lov2 on the face x1 = -0.75, nearest to the
# pole (largest |H11| at x2 = 0.75), one ulp inside it, and two points of the
# curve H11 = 0, 1 + x2 = (x1 + 1)^3: (0, 0) and (0.1, 0.331); Lov4 on x1 = 0
# and x2 = 0, where H12 = 0, and at or near the Gaussian centres (+-2, 0); Lov5 at both
# Gaussian centres (0, 0.15, 0) and (0, -1.1, 0); Lov6 on the face x1 = 0.1,
# nearest to x1 = 0, one ulp inside it, and at x1 = 0.425.
Family(
    name = "Lov",
    problems = [
        ProblemSpec(name = "Lov1"),
        ProblemSpec(name = "Lov2",
            special_points = inst -> [[-0.75, -0.75], [-0.75, 0.0], [-0.75, 0.75],
                                      [nextfloat(-0.75), 0.75],
                                      [0.0, 0.0], [0.1, 0.331]]),
        ProblemSpec(name = "Lov3"),
        ProblemSpec(name = "Lov4",
            special_points = inst -> [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0],
                                      [2.0, 0.0], [-2.0, 0.5], [2.0, -0.5]]),
        ProblemSpec(name = "Lov5",
            special_points = inst -> [[0.0, 0.15, 0.0], [0.0, -1.1, 0.0]]),
        ProblemSpec(name = "Lov6",
            special_points = inst -> [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                                      [nextfloat(0.1), 0.16, -0.16, 0.16, -0.16, 0.16],
                                      [0.1, -0.16, -0.16, -0.16, -0.16, -0.16],
                                      [0.425, 0.16, 0.16, 0.16, 0.16, 0.16]]),
    ],
    notes = "Lov2 pole x1 = -1 and Lov6 branch point x1 = 0 outside the box (R4): no singular set.",
)
