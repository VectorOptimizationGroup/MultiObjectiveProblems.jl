# Battery configuration: KW family (kw2005.jl), FEAT-001 step 2.6.
# Each objective is a sum of terms u(x) * exp(phi(x)), with u a polynomial and
# phi a quadratic (plus a linear term in f1): entire functions, so no singular
# set (DEC-022) in the box [-3, 3]^2 nor anywhere in R^2.
#
# Special points (not singular), all inside the box:
#   - the grid of zeros of the factors, x1 in {-2, -1/sqrt(15), 0, 1/sqrt(15), 1}
#     and x2 in {-1, -1/sqrt(15), 0, 1/sqrt(15), 2}: 1 - x1 and x2 + 1 (f1, f2),
#     x1 + 2 (f1), 2 - x2 (f2), x1 and x2, the derivatives 1/5 - 3 x1^2 (f1)
#     and -1/5 + 3 x2^2 (f2) of the polynomial factors of exp(-x1^2 - x2^2);
#     it holds the centres of the five exponentials, (0, -1), (0, 0), (-2, 0),
#     (1, 0) and (0, 2);
#   - zeros of those polynomial factors on the axes: x1 / 5 - x1^3 = 0
#     (x1 = +-1/sqrt(5), x2 = 0; f1) and -x2 / 5 + x2^3 = 0 (x2 = +-1/sqrt(5),
#     x1 = 0; f2).
const _KW2_S15 = 1 / sqrt(15)
const _KW2_S5 = 1 / sqrt(5)

_kw2_special(inst) = vcat(
    [[u, v] for u in (-2.0, -_KW2_S15, 0.0, _KW2_S15, 1.0)
            for v in (-1.0, -_KW2_S15, 0.0, _KW2_S15, 2.0)],
    [[_KW2_S5, 0.0], [-_KW2_S5, 0.0], [0.0, _KW2_S5], [0.0, -_KW2_S5]],
)

Family(
    name = "KW",
    problems = [
        ProblemSpec(name = "KW2", special_points = _kw2_special),
    ],
    notes = "Polynomials times exponentials of quadratics (entire functions): no singular set.",
)
