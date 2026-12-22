SLC1_meta = ProblemMeta(
    dimension = FixedDimension(2, 2),
    name = "SLC1",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
)
