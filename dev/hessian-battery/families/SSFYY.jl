# Battery configuration: SSFYY family (ssfyy2002.jl), FEAT-001 step 2.9.
# SSFYY2 (n = 1): f1 = 10 + x^2 - 10 cos(pi x / 2), f2 = (x - 4)^2. Polynomial
# plus cosine of an affine map, and a quadratic: entire functions, so no
# singular set (DEC-022) in the recommended box [-100, 100] nor anywhere in R
# (no bounds are registered). Hessians: f1'' = 2 + (5 pi^2 / 2) cos(pi x / 2),
# with values in [2 - 5 pi^2 / 2, 2 + 5 pi^2 / 2], and the constant f2'' = 2.
#
# Special points (not singular):
#   x = 0: minimizer of f1, maximum of f1'' (cos = 1);
#   x = 4: minimizer of f2, also cos = 1;
#   x = +-1, 3: cos = 0 (f1'' = 2);
#   x = +-2: minimum of f1'' (cos = -1, f1 concave there);
#   zeros of f1'' (cos(pi x / 2) = -4 / (5 pi^2)), x = 4k +- r with
#   r = (2 / pi) acos(-4 / (5 pi^2)) ~ 1.0516, near the centre (k = 0, +-1) and
#   near the faces (k = +-24). At a zero of the scalar Hessian `rel` divides by
#   max(|H|, 1e-8), so e_64 there measures the absolute rounding error of the
#   argument pi x / 2 in Float64 (same phenomenon as MGH26 and ZDT6).
const _SSFYY2_R = 2 / pi * acos(-4 / (5 * pi^2))

_ssfyy2_special(inst) = vcat(
    [[v] for v in (0.0, 4.0, 1.0, -1.0, 3.0, 2.0, -2.0)],
    [[4k + s * _SSFYY2_R] for k in (0, 1, -1, 24, -24) for s in (1, -1)],
)

Family(
    name = "SSFYY",
    problems = [
        ProblemSpec(name = "SSFYY2", special_points = _ssfyy2_special),
    ],
    notes = "Polynomial plus cosine of an affine map, and a quadratic (entire): no singular set.",
)
