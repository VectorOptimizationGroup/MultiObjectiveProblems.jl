SLCDT2_meta = ProblemMeta(
    dimension = FixedDimension(10, 3),
    name = "SLCDT2",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :strictly_convex, :strictly_convex],
)
