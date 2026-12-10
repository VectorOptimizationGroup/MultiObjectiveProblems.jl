Lov3_meta = ProblemMeta(
    dimension = FixedDimension(2, 2),
    name = "Lov3",
    has_bounds = false,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:strictly_convex, :not_strictly_convex],
)
