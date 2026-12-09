# Battery configuration: Hil family (hil2001.jl), FEAT-001 step 2.4.
# f1 = cos(a) b and f2 = sin(a) b, with a = 2 pi / 360 (45 + 40 sin(2 pi x1) +
# 25 sin(2 pi x2)) and b = 1 + 0.5 cos(2 pi x1): cos and sin of a sum of sines
# of affine maps, times a cosine of an affine map; entire functions, so no
# singular set (DEC-022) anywhere in R^2. No registered bounds; the box is
# recommended_bounds = [0, 1]^2, one full period in each variable.
#
# Special points (not singular):
#   - zeros of the trigonometric factors: x_j in {0, 1/4, 1/2, 3/4} zeroes
#     sin(2 pi x_j) (a11, a22, b1) or cos(2 pi x_j) (a1, a2, b11); the grid
#     includes H12 = 0 (x2 = 1/4, 3/4);
#   - zeros of sin(a) and cos(a): a ranges over [-pi/9, 11pi/18] (-20 to 110
#     degrees), so they are the curves a = 0 and a = pi/2; one pair of points on
#     each (a = 0: x1 = 3/4, sin(2 pi x2) = -1/5; a = pi/2: x1 = 1/4,
#     sin(2 pi x2) = 1/5).
const _HIL_ASIN = asin(0.2) / (2 * pi)

_hil_special(inst) = vcat(
    [[u, v] for u in (0.0, 0.25, 0.5, 0.75) for v in (0.0, 0.25, 0.5, 0.75)],
    [[0.75, 1 - _HIL_ASIN], [0.75, 0.5 + _HIL_ASIN],
     [0.25, _HIL_ASIN], [0.25, 0.5 - _HIL_ASIN]],
)

Family(
    name = "Hil",
    problems = [
        ProblemSpec(name = "Hil1", special_points = _hil_special),
    ],
    notes = "cos(a) b and sin(a) b with a, b sums of sines and cosines of affine maps (entire functions): no singular set.",
)
