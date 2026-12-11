# Battery configuration: LE family (le1997.jl), FEAT-001 step 3.7.
#
# LE1 (n = 2, m = 2): f1 = (x1^2 + x2^2)^(1/8), f2 = ((x1 - 1/2)^2 + (x2 - 1/2)^2)^(1/4).
# Both are radial powers s^a of s = |y|^2 (y = x for f1, y = x - 1/2 for f2):
#   H = 2a s^(a - 2) [y2^2 + (2a - 1) y1^2, 2(a - 1) y1 y2; ..., y1^2 + (2a - 1) y2^2],
# so ||H|| ~ |y|^(2a - 2): rates -1.75 (f1) and -1.5 (f2).
#
# Singular sets (DEC-022, R2: the Hessian rows throw where the Jacobian rows
# already throw), both inside the box [-5, 10]^2:
#   f1 at (0, 0) (row 1); f2 at (0.5, 0.5) (row 2). Nothing else: s > 0 elsewhere.
# At S + 1 ulp the probe steps each coordinate with a nonzero direction
# component by one ulp: around the origin, (nextfloat(0.0), 0) or
# (nextfloat(0.0), nextfloat(0.0)), where the true H of f1 (about 1e565)
# exceeds floatmax(Float64) (+-Inf accepted there by the probe of step 1.6) and
# an exactly zero entry must stay 0 (no 0 * Inf = NaN: the closure scales y by
# its largest component); around (0.5, 0.5) the step is about 1e-16 and H of f2
# (about 1e24) is finite.
#
# Special points (not singular): each singular point itself (the other row is
# regular there); points near S at distances 1e-6, 1e-12 and 1e-20 from the
# origin and 1e-6, 1e-12 and 1e-15 from (0.5, 0.5) (representable offsets),
# where the 512-bit finite difference, whose step is about 1e-39, stays
# accurate (at 1e-30 its truncation error reached 5e-18 in a local trial);
# points on the axes through S (exactly zero off-diagonal entry); points near
# the zeros of the diagonal entries (y2^2 = (1 - 2a) y1^2, i.e. y2 / y1 =
# sqrt(3)/2 for f1 and 1/sqrt(2) for f2).
_le1_special(inst) = begin
    pts = Vector{Float64}[[0.0, 0.0], [0.5, 0.5]]
    for d in (1e-6, 1e-12, 1e-20)
        push!(pts, [d, 0.0], [-d, d])
    end
    for d in (1e-6, 1e-12, 1e-15)
        push!(pts, [0.5 + d, 0.5], [0.5 - d, 0.5 + d])
    end
    push!(pts, [3.0, 0.0], [0.0, -4.0], [0.5, 7.0], [-2.0, 0.5])
    push!(pts, [2.0, sqrt(3.0)], [sqrt(3.0), 2.0], [0.5 + 2.0, 0.5 + sqrt(2.0)], [0.5 - sqrt(2.0), 0.5 + 2.0])
    pts
end

_le1_dirs(xS, inst) = [[1.0, 0.0], [0.0, -1.0], [1.0, 1.0], [-1.0, 0.5]]

_le1_origin = SingularSet(
    name = "(0,0)",
    rows = [1],
    contains = (x, inst) -> iszero(x[1]) && iszero(x[2]),
    bases = inst -> [[0.0, 0.0]],
    directions = _le1_dirs,
)

_le1_center = SingularSet(
    name = "(0.5,0.5)",
    rows = [2],
    contains = (x, inst) -> x[1] == 0.5 && x[2] == 0.5,
    bases = inst -> [[0.5, 0.5]],
    directions = _le1_dirs,
)

Family(
    name = "LE",
    problems = [
        ProblemSpec(name = "LE1", special_points = _le1_special,
            singular = [_le1_origin, _le1_center]),
    ],
    notes = "R2 sets inside the box: (0, 0) for row 1 and (0.5, 0.5) for row 2, as the Jacobian. " *
            "At the probe's S + 1 ulp point around the origin the true H of f1 overflows Float64 " *
            "(+-Inf accepted there); zero entries must stay zero.",
)
