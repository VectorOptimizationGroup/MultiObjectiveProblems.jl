SLC2_meta = ProblemMeta(
    dimension = VariableNvar(10, 2),
    name = "SLC2",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex],
)
