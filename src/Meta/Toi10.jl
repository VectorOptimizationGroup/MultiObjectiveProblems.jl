Toi10_meta = ProblemMeta(
    dimension = CoupledDimension(4, 3),
    name = "Toi10",
    has_bounds = true,
    has_jacobian = true,
    has_hessian = true,
    strict_convexity = fill(:not_strictly_convex, 3),
)
