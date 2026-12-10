# Battery configuration: SD family (sd1992.jl), FEAT-001 step 3.2.
#
# SD: f1 = 2 x1 + sqrt(2) (x2 + x3) + x4 (affine, zero Hessian), f2 = sum c_i / x_i
# with c = (2, 2 sqrt(2), 2 sqrt(2), 2) (diagonal Hessian 2 c_i / x_i^3). The only
# non-smooth sets are the poles x_i = 0 of f2 (f itself is singular there), at
# distance 1 (x1, x4) or sqrt(2) (x2, x3) from the box
# [1, 3] x [sqrt(2), 3]^2 x [1, 3]: DEC-022, R4 (no guard, as for the Jacobian),
# so no singular set is declared.
#
# Special points (not singular): the lower vertex, nearest to the poles, where
# every |H_ii| of f2 is largest; one ulp inside it; the upper vertex, where the
# smallest eigenvalue of the f2 Hessian (4/27) is attained; a mixed vertex,
# whose diagonal entries have different scales.
Family(
    name = "SD",
    problems = [
        ProblemSpec(name = "SD",
            special_points = inst -> [[1.0, sqrt(2.0), sqrt(2.0), 1.0],
                                      [nextfloat(1.0), nextfloat(sqrt(2.0)),
                                       nextfloat(sqrt(2.0)), nextfloat(1.0)],
                                      [3.0, 3.0, 3.0, 3.0],
                                      [1.0, 3.0, sqrt(2.0), 3.0]]),
    ],
    notes = "Poles x_i = 0 of f2 outside the box (R4): no singular set.",
)
