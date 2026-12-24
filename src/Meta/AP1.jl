AP1_meta = ProblemMeta(
    dimension = FixedDimension(2, 3),
    name = "AP1",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex, :strictly_convex],
)
