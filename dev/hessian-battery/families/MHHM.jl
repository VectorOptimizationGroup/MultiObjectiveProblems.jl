# Battery configuration: MHHM family (mhhm2000.jl), FEAT-001 step 2.13.
# Every objective is a quadratic (x - c)^2 (MHHM1, n = 1) or
# (x1 - a)^2 + (x2 - b)^2 (MHHM2, n = 2), with constant Hessian 2 or 2I:
# entire functions, so no singular set (DEC-022) in the box [0, 1]^n nor
# anywhere in R^n.
#
# Special points (not singular): the minimizer of each objective (gradient
# zero), all inside the box, and the reference points of Huband et al. (2006),
# Table XVI.
Family(
    name = "MHHM",
    problems = [
        ProblemSpec(name = "MHHM1",
            special_points = inst -> [[0.8], [0.85], [0.9], [0.37]]),
        ProblemSpec(name = "MHHM2",
            special_points = inst -> [[0.8, 0.6], [0.85, 0.7], [0.9, 0.6], [0.37, 0.81]]),
    ],
    notes = "Quadratic objectives (constant Hessian 2 or 2I): no singular set.",
)
