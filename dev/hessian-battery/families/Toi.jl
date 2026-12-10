# Battery configuration: Toi family (toi1983.jl), FEAT-001 step 2.19.
# Every objective is a polynomial of degree <= 4 in at most four variables
# (Toi4) or two consecutive variables (Toi8, Toi9, Toi10): entire functions, so
# no singular set (DEC-022) in the box nor anywhere in R^n. Toi4, Toi8 and Toi9
# have constant Hessians; Toi10 (Rosenbrock elements) has
# [800 x_i^2 - 400 d_i  -400 x_i; -400 x_i  202] with d_i = x_{i+1} - x_i^2,
# never zero (the (i+1, i+1) entry is 202).
#
# Dimensions: Toi4 fixed (4, 2); Toi8 and Toi9 coupled with nobj = nvar, Toi10
# with nobj = nvar - 1, all at nvar in {2, 3, 4, 5, 10, 20, 30, 50, 100}
# (auto_dims). The large dimensions catch index errors of the loop assembly;
# nvar = 2 is the case where the middle branch of Toi9 is empty.
#
# Special points (not singular):
#   Toi4:  the minimizer x = 0 of f1 and the points x1 = x2, x3 = x4 of the
#          minimizers of f2 (gradients vanish; Hessians are constant anyway).
#   Toi8:  x = 0, x_i = 1/2 for all i, and x = e_1 / 2 (f_1 = 0, the others
#          except f_2 equal to zero).
#   Toi9:  x = 0 and x_i = 1/2.
#   Toi10: x = 1 (the Rosenbrock minimizer, d_i = 0), x = 0, and
#          x = (0.5, 0.75, 1, ..., 1), on the curve x_2 = 3 x_1^2 where H_11 of
#          f_1 vanishes.
_toi4_special(inst) = [zeros(4), [1.0, 1.0, -1.0, -1.0], [0.3, 0.3, 2.0, 2.0]]

_toi8_special(inst) = begin
    n = inst.nvar
    e1 = zeros(n); e1[1] = 0.5
    [zeros(n), fill(0.5, n), e1]
end

_toi9_special(inst) = begin
    n = inst.nvar
    [zeros(n), fill(0.5, n)]
end

_toi10_special(inst) = begin
    n = inst.nvar
    a = ones(n); a[1] = 0.5; a[2] = 0.75
    [ones(n), zeros(n), a]
end

Family(
    name = "Toi",
    problems = [
        ProblemSpec(name = "Toi4", special_points = _toi4_special),
        ProblemSpec(name = "Toi8", special_points = _toi8_special),
        ProblemSpec(name = "Toi9", special_points = _toi9_special),
        ProblemSpec(name = "Toi10", special_points = _toi10_special),
    ],
    notes = "Polynomial objectives (constant Hessians except Toi10): no singular set.",
)
