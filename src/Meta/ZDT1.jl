ZDT1_meta = ProblemMeta(
    dimension = VariableNvar(30, 2),
    name = "ZDT1",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
)
