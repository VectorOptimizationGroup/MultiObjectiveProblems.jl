# Battery configuration: MLF family (mlf2001.jl), FEAT-001 step 2.12.
#
# MLF1 (n = 1, box [0, 20]): f1 = (1 + x/20) sin x, f2 = (1 + x/20) cos x.
# Affine factor times sine/cosine: entire functions, no singular set (DEC-022).
# Hessians f1'' = cos x / 10 - (1 + x/20) sin x and
# f2'' = -sin x / 10 - (1 + x/20) cos x change sign in the box.
#
# MLF2 (n = 2, no bounds, recommended box [-100, 100]^2): quartic polynomials
# (Himmelblau-type), entire, no singular set; dense 2x2 Hessians, quadratic in x.
#
# Special points (not singular):
#   MLF1: multiples of pi/2 in the box, and the zeros of f1'' and f2'' in
#   (0, 20). At a zero of the scalar Hessian `rel` divides by max(|H|, 1e-8), so
#   e_64 there measures the absolute rounding error of sin/cos in Float64 (same
#   phenomenon as SSFYY2, MGH26 and ZDT6).
#   MLF2: the origin, (3, 2) (t1 = t2 = 0 for f1, Himmelblau minimizer), the
#   points (1.7, -2.4) and (1, 2) of the family tests, and a point on
#   x1 = -x2 (H12 = 0 for both objectives).

# Zeros in (0, 20) of a scalar function, by sign changes on a fine grid and bisection.
function _mlf_zeros(h)
    grid = range(0.0, 20.0; length = 20_001)
    roots = Float64[]
    for k in 1:length(grid)-1
        a, b = grid[k], grid[k+1]
        sign(h(a)) == sign(h(b)) && continue
        for _ in 1:200
            c = (a + b) / 2
            (c == a || c == b) && break
            sign(h(a)) == sign(h(c)) ? (a = c) : (b = c)
        end
        push!(roots, (a + b) / 2)
    end
    return roots
end

_mlf1_h1(x) = cos(x) / 10 - (1 + x / 20) * sin(x)
_mlf1_h2(x) = -sin(x) / 10 - (1 + x / 20) * cos(x)

_mlf1_special(inst) = vcat(
    [[k * pi / 2] for k in 0:12],
    [[r] for r in _mlf_zeros(_mlf1_h1)],
    [[r] for r in _mlf_zeros(_mlf1_h2)],
)

_mlf2_special(inst) = [[0.0, 0.0], [3.0, 2.0], [1.7, -2.4], [1.0, 2.0], [37.5, -37.5]]

Family(
    name = "MLF",
    problems = [
        ProblemSpec(name = "MLF1", special_points = _mlf1_special),
        ProblemSpec(name = "MLF2", special_points = _mlf2_special),
    ],
    notes = "Affine times sine/cosine (MLF1) and quartic polynomials (MLF2), entire: no singular set.",
)
