BK1_meta = ProblemMeta(
    dimension = FixedDimension(2, 2),
    name = "BK1",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex],
)
