# Battery configuration: AP family (ap2014.jl). Phase-0 validation of the
# battery against Hessians registered before FEAT-001. Smooth: no singular set.
Family(
    name = "AP",
    problems = [ProblemSpec(name = p) for p in ("AP1", "AP2", "AP3", "AP4")],
    notes = "Fixed dimensions; objectives are polynomials and exponentials (no singular set).",
)
