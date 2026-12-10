# Battery configuration: MMR family (mmr2008.jl), FEAT-001 step 2.14.
#
# Singular sets (DEC-022): only poles of the objectives themselves, all outside
# the registered boxes (= recommended_bounds), so R4 (no guard) and no singular
# set is declared here:
#   MMR1 f2 = g(x2) / x1: pole at x1 = 0 (box x1 >= 0.1);
#   MMR2 f2 = a - x1^2 / a - x1 sin(8 pi x1), a = 1 + 10 x2: pole at
#        x2 = -0.1 (box x2 >= 0);
#   MMR4 f1 = ... - 36 / D, D = 2 x1 + x2 + 2 x3 + 1: pole on D = 0 (D >= 1 in
#        the box [0, 4]^3).
# MMR3 (cubics) and the linear objectives are entire.
#
# Special points (not singular):
#   MMR1: x1 = 0.1 (face nearest the pole, largest Hessian) and x1 = 1, with
#         x2 = 0.2 (centre of the narrow Gaussian), 0.2 +- 0.04 / sqrt(2) (zeros
#         of 1 - 2 u2^2), 0.2 +- 0.12 (tail), 0.6 and 0.6 +- 0.4 / sqrt(2)
#         (the same for the wide Gaussian; both in the box);
#   MMR2: zeros of sin and cos of 8 pi x1 (x1 = k / 16), at x2 = 0, 0.5, 1;
#   MMR3: zeros of the Hessians: x1 = 0 (f1) and x2 = x1 (f2);
#   MMR4: none besides the box (D is smallest at the vertex 0).

const _MMR1_Z = [0.2, 0.2 + 0.04 / sqrt(2), 0.2 - 0.04 / sqrt(2), 0.32, 0.08,
                 0.6, 0.6 - 0.4 / sqrt(2), 0.6 + 0.4 / sqrt(2)]

_mmr1_special(inst) = [[x1, z] for x1 in (0.1, 1.0) for z in _MMR1_Z]

_mmr2_special(inst) = [[k / 16, x2] for k in 0:16 for x2 in (0.0, 0.5, 1.0)]

_mmr3_special(inst) = vcat([[0.0, v] for v in (-1.0, -0.5, 0.0, 0.3, 1.0)],
                           [[v, v] for v in (-1.0, -0.5, 0.3, 1.0)])

Family(
    name = "MMR",
    problems = [
        ProblemSpec(name = "MMR1", special_points = _mmr1_special),
        ProblemSpec(name = "MMR2", special_points = _mmr2_special),
        ProblemSpec(name = "MMR3", special_points = _mmr3_special),
        ProblemSpec(name = "MMR4"),
    ],
    notes = "Poles x1 = 0 (MMR1), x2 = -0.1 (MMR2) and 2x1 + x2 + 2x3 = -1 (MMR4) " *
            "outside the boxes (R4, no guard); MMR3 entire.",
)
