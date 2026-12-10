# Battery configuration: LTDZ family (ltdz2002.jl), FEAT-001 step 2.16.
# LTDZ1 (Huband-corrected f3): with h = pi/2, a = h x1, b = h x2, c = 1 + x3,
# f1 = -3 + c cos(a) cos(b), f2 = -3 + c cos(a) sin(b), f3 = -3 + c sin(a).
# Products of a linear factor and sines/cosines of linear arguments: entire
# functions, so no singular set (DEC-022) in the box [0, 1]^3 nor anywhere in R^3.
#
# Special points (not singular), where sin or cos of a or b vanishes (x1, x2
# in {0, 1}; several Hessian entries are zero there), combined with x3 in
# {0, 0.5, 1}, plus x1 = x2 = 0.5 (a = b = pi/4, all entries of equal size).
_ltdz_special(inst) = begin
    pts = Vector{Float64}[]
    for x1 in (0.0, 0.5, 1.0), x2 in (0.0, 0.5, 1.0), x3 in (0.0, 0.5, 1.0)
        push!(pts, [x1, x2, x3])
    end
    for x3 in (0.0, 1.0)
        push!(pts, [0.0, 0.3, x3]); push!(pts, [1.0, 0.7, x3])
        push!(pts, [0.3, 0.0, x3]); push!(pts, [0.7, 1.0, x3])
    end
    pts
end

Family(
    name = "LTDZ",
    problems = [
        ProblemSpec(name = "LTDZ1", special_points = _ltdz_special),
    ],
    notes = "Products of cos/sin of linear arguments and 1 + x3: no singular set.",
)
