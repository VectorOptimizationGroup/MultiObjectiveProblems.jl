# Battery configuration: FDS family (fds2009.jl), FEAT-001 step 2.20.
# f1 is a polynomial, f2 = exp(sum(x) / n) + ||x||^2 and f3 a weighted sum of
# exp(-x_i): entire functions, so no singular set (DEC-022) in the box
# [-2, 2]^n nor anywhere in R^n.
#
# Dimensions: every nvar of the automatic set {2, 3, 4, 5, 10, 20, 30, 50, 100}
# plus nvar = 1, the smallest the constructor accepts (outside the automatic
# set); nobj = 3 always.
#
# Special points (not singular):
#   x_i = i for i in {1, 2} (zeros of the diagonal of the f1 Hessian; x2 = 2 is
#   the upper face), alone and together, which makes the whole f1 Hessian zero
#   when n <= 2;
#   x = 0 (sum(x) = 0, exp factor of f2 equal to 1);
#   alternating coordinates x_i = (-1)^i * 2, and a point near x_i = i with an
#   offset of 1e-6.
_fds_special(inst) = begin
    n = inst.nvar
    pts = Vector{Float64}[]
    base(v) = fill(Float64(v), n)
    x = base(0.5); x[1] = 1.0; push!(pts, x)
    x = base(0.0); x[1] = 1.0; push!(pts, x)
    x = base(1.0 + 1e-6); push!(pts, x)
    if n >= 2
        x = base(-0.5); x[2] = 2.0; push!(pts, x)
        x = base(0.0); x[1] = 1.0; x[2] = 2.0; push!(pts, x)
        x = base(-1.0); x[1] = 1.0; x[2] = 2.0; push!(pts, x)
        x = base(0.3); x[1] = 1.0 - 1e-6; x[2] = 2.0 - 1e-6; push!(pts, x)
    end
    push!(pts, base(0.0))
    push!(pts, [isodd(i) ? -2.0 : 2.0 for i in 1:n])
    pts
end

Family(
    name = "FDS",
    problems = [
        ProblemSpec(name = "FDS",
            dims = vcat([(nvar = 1,)], auto_dims("FDS")),
            special_points = _fds_special),
    ],
    notes = "Smooth (polynomial, exp): no singular set. nvar = 1 added to the automatic set.",
)
