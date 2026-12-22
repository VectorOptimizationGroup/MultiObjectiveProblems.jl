MMR5_meta = ProblemMeta(
    dimension = VariableNvar(100, 2),
    name = "MMR5",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
)
