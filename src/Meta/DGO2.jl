DGO2_meta = ProblemMeta(
    dimension = FixedDimension(1, 2),
    name = "DGO2",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex],
)
