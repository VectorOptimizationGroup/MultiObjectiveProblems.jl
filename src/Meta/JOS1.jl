JOS1_meta = ProblemMeta(
    dimension = VariableNvar(50, 2),
    name = "JOS1",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex],
)
