# Battery configuration: SK family (sk2002.jl), FEAT-001 step 2.15.
#
# SK1 (n = 1, no bounds, recommended box [-100, 100]): quartic polynomials,
# f1'' = 12x^2 + 18x - 20 and f2'' = 6x^2 - 12x - 20. Entire: no singular set
# (DEC-022).
#
# SK2 (n = 4, no bounds, recommended box [-10, 10]^4): f1 = sum of squares minus
# 5 (Hessian 2I); f2 = -N/D with N = sum(sin(x_i)) and D = 1 + |x|^2/100 >= 1, a
# quotient of entire functions with a denominator that never vanishes: no
# singular set.
#
# Special points (not singular):
#   SK1: the origin, x = +-1, and the zeros of f1'' ((-18 +- sqrt(1284))/24) and
#   f2'' (1 +- sqrt(13/3)). At a zero of the scalar Hessian `rel` divides by
#   max(|H|, 1e-8), so e_64 there measures the absolute rounding error in
#   Float64 (same phenomenon as SSFYY2 and MLF1).
#   SK2: the origin (N = 0), the minimizer (2, -3, 5, 4) of f1, a point with
#   N = 0 away from the origin, points with cos(x_i) = 0, and a point on the
#   diagonal.
_sk1_special(inst) = [
    [0.0], [1.0], [-1.0],
    [(-18 + sqrt(1284.0)) / 24], [(-18 - sqrt(1284.0)) / 24],
    [1 + sqrt(13 / 3)], [1 - sqrt(13 / 3)],
]

_sk2_special(inst) = [
    [0.0, 0.0, 0.0, 0.0], [2.0, -3.0, 5.0, 4.0], [1.0, -1.0, 2.0, -2.0],
    [pi / 2, -pi / 2, 3pi / 2, 5pi / 2], [pi / 2, 0.0, 0.0, 0.0],
    [7.0, 7.0, 7.0, 7.0],
]

Family(
    name = "SK",
    problems = [
        ProblemSpec(name = "SK1", special_points = _sk1_special),
        ProblemSpec(name = "SK2", special_points = _sk2_special),
    ],
    notes = "Quartic polynomials (SK1); quadratic and sine sum over 1 + |x|^2/100 (SK2), entire: no singular set.",
)
