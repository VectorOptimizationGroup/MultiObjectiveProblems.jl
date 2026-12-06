# Battery configuration: MGH family (mgh1981.jl), FEAT-001 step 1.1 (phase-1 pilot).
# Every objective is built from exp, sin, cos and polynomials: entire functions,
# so no singular set (DEC-022) in the box nor anywhere in R^n.
#
# Dimensions: MGH9 fixed (3, 15); MGH16 nvar = 4, nobj in {4, 5, 10, ..., 100};
# MGH26 coupled nobj = nvar, with nvar = 1 (the smallest the constructor
# accepts, outside the automatic set) added to {2, 3, 4, 5, 10, 20, 30, 50}:
# nvar = 100 is left out (nobj = 100 objectives, each with a 512-bit DFf of
# ~8 s at n = 100, i.e. ~780 s of CPU per point and ~6 h of wall time on 12
# cores for the 366 points; n = 50 runs the same loop assembly);
# MGH33 independent (nvar or nobj varied with the other at its default 10).
#
# Special points (not singular): places where factors of the Hessian vanish or
# where its entries cancel.
#   MGH9:  z_i = t_i - x3 = 0 (x3 = t_i, t_i in {-2, ..., 2} inside the box) and
#          x2 = 0 (the exponential is 1); x2 * z^2 = 2 (H23 factor 1 - x2 z^2 / 2 = 0).
#   MGH26: x = 0 (residual h_i = 0, H = 2 g g').
#   MGH33: sum_j j x_j = 1 / i (residual zero) along the first coordinate.
_mgh9_special(inst) = begin
    pts = Vector{Float64}[]
    for t in -2.0:0.5:2.0
        push!(pts, [1.0, 1.0, t], [-1.5, 0.0, t])
    end
    push!(pts, [0.5, 0.0, 0.3])   # x2 = 0
    push!(pts, [1.0, 2.0, 1.0])   # x2 z^2 = 2 for i = 4 (t = 2)
    pts
end

_mgh26_special(inst) = [zeros(inst.nvar)]

_mgh33_special(inst) = begin
    n = inst.nvar
    pts = Vector{Float64}[]
    for i in (1, 2, inst.nobj)
        x = zeros(n)
        x[1] = 1.0 / i          # s = 1 * x1 = 1/i
        push!(pts, x)
    end
    pts
end

Family(
    name = "MGH",
    problems = [
        ProblemSpec(name = "MGH9", special_points = _mgh9_special),
        ProblemSpec(name = "MGH16"),
        ProblemSpec(name = "MGH26",
            dims = vcat([(nvar = 1,)], filter(d -> d.nvar <= 50, auto_dims("MGH26"))),
            special_points = _mgh26_special),
        ProblemSpec(name = "MGH33", special_points = _mgh33_special),
    ],
    notes = "Smooth (exp, sin, cos, polynomials): no singular set. MGH26 at nvar = 1, without nvar = 100 (cost).",
)
