MMR2_meta = ProblemMeta(
    dimension = FixedDimension(2, 2),
    name = "MMR2",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
    same_as = "MOP6",
)
