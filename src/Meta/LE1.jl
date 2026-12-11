LE1_meta = ProblemMeta(
    dimension = FixedDimension(2, 2),
    name = "LE1",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,   # Rows 1 and 2 undefined at (0, 0) and (0.5, 0.5), as the Jacobian
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
)
