# Battery configuration: TKLY family (tkly2003.jl), FEAT-001 step 2.10.
#
# TKLY1: f1 = x1 (zero Hessian); f2 = A(x2) A(x3) A(x4) / x1, with
# A(z) = 2 - exp(-u1^2) - 0.8 exp(-u2^2), u1 = (z - 0.1) / 0.004,
# u2 = (z - 0.9) / 0.4: entire in x2..x4. The only singular set is x1 = 0
# (pole of f2), outside the box x1 >= 0.1 (DEC-022, R4: no guard), so no
# singular set is declared here.
#
# Special points (not singular), each at x1 = 0.1 (the face nearest x1 = 0,
# largest Hessian) and x1 = 1:
#   z = 0.1 (u1 = 0: narrow term of A' zero, of A'' largest);
#   z = 0.1 +- 0.004 / sqrt(2) (zeros of 1 - 2 u1^2: narrow term of A'' zero,
#       of A' largest);
#   z = 0.1 +- 0.012 (u1 = +-3, tail of the narrow Gaussian);
#   z = 0.9 (u2 = 0) and z = 0.9 - 0.4 / sqrt(2) (zero of 1 - 2 u2^2; the
#       other zero, 1.18, is outside the box).
# The narrow Gaussian matters only for |z - 0.1| < ~0.04, so random points
# reach it rarely: 10^4 random points instead of the default 10^3.

const _TKLY_Z = [0.1, 0.1 + 0.004 / sqrt(2), 0.1 - 0.004 / sqrt(2), 0.112, 0.088,
                 0.9, 0.9 - 0.4 / sqrt(2)]

_tkly_special(inst) = begin
    pts = Vector{Float64}[]
    for x1 in (0.1, 1.0)
        for z in _TKLY_Z
            push!(pts, [x1, z, 0.5, 0.3])   # one coordinate at a time
            push!(pts, [x1, 0.3, z, 0.1])
        end
        push!(pts, [x1, 0.1, 0.1, 0.1])
        push!(pts, [x1, _TKLY_Z[2], _TKLY_Z[3], 0.9])
        push!(pts, [x1, _TKLY_Z[2], _TKLY_Z[2], _TKLY_Z[3]])
    end
    pts
end

Family(
    name = "TKLY",
    problems = [
        ProblemSpec(name = "TKLY1", special_points = _tkly_special, npoints = n -> 10_000),
    ],
    notes = "f2 = A(x2)A(x3)A(x4)/x1: singular only at x1 = 0, outside the box " *
            "(R4, no guard); special points on the narrow Gaussian of A at z = 0.1.",
)
