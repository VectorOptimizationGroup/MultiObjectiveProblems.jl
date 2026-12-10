# Battery configuration: SLCDT family (slcdt2008.jl), FEAT-001 step 2.17.
#
# Singular sets (DEC-022): none in R^n. SLCDT1 uses sqrt(1 + u^2) >= 1 (smooth
# everywhere) and exp; SLCDT2 is polynomial. No set is declared.
#
# SLCDT1 is run with lambda symbolic in the closures: default 0.85 (box
# [-1.5, 1.5]^2), lambda = 0 (the other case of the source, box [-0.5, 0.5]^2)
# and non-default values -2, 0.3 and 10 (box [-1.5, 1.5]^2).
#
# Special points (not singular):
#   SLCDT1: d = x1 - x2 = 0, +-1/sqrt(2) (zeros of 2 d^2 - 1 in the second
#           derivative of lambda exp(-d^2)) and s = x1 + x2 = 0, on lines
#           inside the box; for lambda > 0, points where H11 = H22 = a + b is
#           near zero lie on curves crossed by the random points;
#   SLCDT2: zeros of the quartic diagonal entries, x1 = 1, x2 = -1, x3 = 1
#           (faces of the box), separately and together.

const _SLCDT_R = 1 / sqrt(2)

_slcdt1_special(inst) = begin
    h = inst.hi[1]
    pts = Vector{Float64}[]
    for d in (0.0, _SLCDT_R, -_SLCDT_R), s in (0.0, 0.4 * h, -0.9 * h)
        x = [(s + d) / 2, (s - d) / 2]
        all(abs.(x) .<= h) && push!(pts, x)
    end
    pts
end

_slcdt2_special(inst) = begin
    pts = Vector{Float64}[]
    for v in (0.3, -0.6)
        x = fill(v, 10); x[1] = 1.0; push!(pts, x)
        x = fill(v, 10); x[2] = -1.0; push!(pts, x)
        x = fill(v, 10); x[3] = 1.0; push!(pts, x)
        x = fill(v, 10); x[1] = 1.0; x[2] = -1.0; x[3] = 1.0; push!(pts, x)
    end
    pts
end

Family(
    name = "SLCDT",
    problems = [
        ProblemSpec(name = "SLCDT1",
                    params = [NamedTuple(), (lambda = 0.0,), (lambda = -2.0,),
                              (lambda = 0.3,), (lambda = 10.0,)],
                    special_points = _slcdt1_special),
        ProblemSpec(name = "SLCDT2", special_points = _slcdt2_special),
    ],
    notes = "No singular set (sqrt(1 + u^2) smooth; exp; polynomials). " *
            "SLCDT1 with lambda in {0.85 (default), 0, -2, 0.3, 10}.",
)
