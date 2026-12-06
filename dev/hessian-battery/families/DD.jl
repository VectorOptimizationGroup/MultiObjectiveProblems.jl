# Battery configuration: DD family (dd1998.jl). Phase-0 validation; DD1 has no
# variable bounds, so points come from recommended_bounds ([-20, 20]^5).
# Objective Hessians only (the battery does not check constraint Hessians).
Family(
    name = "DD",
    problems = [ProblemSpec(name = "DD1")],
    notes = "Fixed dimension 5; f1 quadratic, f2 cubic in x4 - x5 (no singular set).",
)
