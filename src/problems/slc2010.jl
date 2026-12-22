"""
    SLC1(; lambda::Real = 0.85)

Construct the fixed two-variable, two-objective `SLC1` problem, with
perturbation coefficient `lambda`.

The objectives are those of `SLCDT1`. The problem has no explicit variable
bounds; `recommended_bounds` returns `[-5, 5]^2`, which is not a bound of the
problem. An analytical Jacobian and objective Hessians are registered.
"""
function SLC1(; lambda::Real = 0.85)
    # Same objectives as `SLCDT1` (`src/problems/slcdt2008.jl`), without bounds.
    return _slcdt1_problem(META["SLC1"].name, lambda, nothing)
end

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
