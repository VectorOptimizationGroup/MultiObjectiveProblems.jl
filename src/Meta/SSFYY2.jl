SSFYY2_meta = ProblemMeta(
    dimension = FixedDimension(1, 2),
    name = "SSFYY2",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:not_strictly_convex, :strictly_convex],
)
