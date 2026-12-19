"""
    SLC1(; lambda::Real = 0.85)

Alias for `SLCDT1(; lambda)`. Schütze, Lara, and Coello Coello state this
problem as their Example 1; it is the first example of Schütze et al. (2008),
implemented by `SLCDT1`. The returned problem is named `SLCDT1`.
"""
SLC1(; lambda::Real = 0.85) = SLCDT1(; lambda = lambda)

"""
    SLC2(; nvar::Int = 10)

Construct the two-objective `SLC2` problem.

Requires `nvar >= 2`. The problem has no explicit variable bounds;
`[-100, 100]^nvar` is the box recommended by the package developers, not a
bound of the problem. An analytical Jacobian and objective Hessians are
registered.
"""
function SLC2(; nvar::Int = 10)
    n = nvar
    n >= 2 || throw(ArgumentError("nvar must be at least 2 for SLC2"))
    meta = META["SLC2"]
    # The objectives are the first two of the `SLCDT2` construction
    # (`src/problems/slcdt2008.jl`), with `n` variables and no bounds.
    return _slc_problem(meta.name, n, Val(2), nothing)
end
