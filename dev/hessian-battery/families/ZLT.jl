# Battery configuration: ZLT family (zlt2001.jl), FEAT-001 step 2.21.
# Every objective is a sum of squares with unit coefficients,
# f_j = (x_j - 1)^2 + sum_{i != j} x_i^2: a polynomial, so no singular set
# (DEC-022) in the box nor anywhere in R^n. Every Hessian is the constant 2I,
# assembled in a loop over n; the code has no branch on n, m or the objective.
#
# Dimensions (not auto_dims, for cost): auto_dims would add nvar = 100 with
# nobj in {2, ..., 100}; measured locally at n = 100, ADf 0.27 s and DFf 0.50 s
# per objective and point, ~3e4 s of local CPU for that block (~9 h of wall
# time on the remote machine with 2 workers). Kept:
#   nvar in {2, 3, 4, 5, 10, 20, 30, 50, 100} with nobj = 2 (the default);
#   nvar = 100, nobj = 3 (SPH-3, the other published instance);
#   nvar = 50, nobj in {3, 4, 5, 10, 20, 30, 50} (many objectives, with the
#   DFf sample of step 1.6 above 10; nvar = nobj = 50 shifts every coordinate);
#   nvar = nobj = 10.
# Left out: nvar = 100 with nobj in {4, 5, 10, 20, 30, 50, 100}.
#
# Special points (not singular): x = 0 and the minimizers e_1 and e_m of f_1
# and f_m (the ends of the Pareto set), where the gradients of those objectives
# vanish; the Hessian is constant anyway.
_zlt1_special(inst) = begin
    n, m = inst.nvar, inst.nobj
    e1 = zeros(n); e1[1] = 1.0
    em = zeros(n); em[m] = 1.0
    [zeros(n), e1, em]
end

_zlt1_dims = vcat(
    [(nvar = n, nobj = 2) for n in (2, 3, 4, 5, 10, 20, 30, 50, 100)],
    [(nvar = 100, nobj = 3)],
    [(nvar = 50, nobj = m) for m in (3, 4, 5, 10, 20, 30, 50)],
    [(nvar = 10, nobj = 10)],
)

Family(
    name = "ZLT",
    problems = [
        ProblemSpec(name = "ZLT1", dims = _zlt1_dims, special_points = _zlt1_special),
    ],
    notes = "Sum of squares (Hessian 2I): no singular set. Without nvar = 100 for nobj >= 4 (cost).",
)
