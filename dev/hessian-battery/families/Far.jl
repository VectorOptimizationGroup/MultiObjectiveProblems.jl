# Battery configuration: Far family (far2002.jl), FEAT-001 step 2.3.
# Each objective is a sum of five terms w * exp(-a * (u^2 + v^2)), with (u, v)
# the offset of x from the term's centre: entire functions, so no singular set
# (DEC-022) in the box [-1, 1]^2 nor anywhere in R^2.
#
# Special points (not singular), all inside the box:
#   - the ten centres (zeros of u and v of a term: its gradient vanishes and its
#     Hessian is diagonal);
#   - the points at distance 1 / sqrt(2a) from each centre along each axis
#     (zeros of the factor 1 - 2a*u^2 or 1 - 2a*v^2 of the diagonal entries);
#   - the reference point (0.35, -0.55) of Huband et al. (2006), Table XVI.

const _FAR1_CENTRES = [
    (0.1, 0.0, 15.0), (0.6, 0.6, 20.0), (-0.6, 0.6, 20.0), (0.6, -0.6, 20.0), (-0.6, -0.6, 20.0),  # f1
    (0.0, 0.0, 20.0), (0.4, 0.6, 20.0), (-0.5, 0.7, 20.0), (0.5, -0.7, 20.0), (-0.4, -0.8, 20.0),  # f2
]

_far1_special(inst) = begin
    pts = Vector{Float64}[[0.35, -0.55]]
    for (p, q, a) in _FAR1_CENTRES
        r = 1 / sqrt(2a)
        push!(pts, [p, q], [p + r, q], [p - r, q], [p, q + r], [p, q - r])
    end
    pts
end

Family(
    name = "Far",
    problems = [
        ProblemSpec(name = "Far1", special_points = _far1_special),
    ],
    notes = "Sums of exponentials of quadratics (entire functions): no singular set.",
)
