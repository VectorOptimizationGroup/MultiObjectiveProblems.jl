AP4_meta = ProblemMeta(
    dimension = FixedDimension(3, 3),
    name = "AP4",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex, :strictly_convex],
)
