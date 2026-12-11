QV1_meta = ProblemMeta(
    dimension = VariableNvar(16, 2),
    name = "QV1",              # Problem name (Quagliarella–Vicini)
    has_bounds = true,           # Box constraints present
    has_jacobian = true,         # Analytical Jacobian available
    has_hessian = true,          # Analytical objective Hessians available
    strict_convexity = [:not_strictly_convex, :not_strictly_convex],
)
