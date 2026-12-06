# Mutants used to validate the battery (phase 0). Each one is applied by the
# battery to a throwaway copy of src/ (first occurrence of `old`, which lies in
# AP1), never to the repository and never committed. `expect(summary)` states
# the metric that must catch it, from summary.toml.
const MUTANTS = Dict(m.name => m for m in [
    (name = "sign", file = "problems/ap2014.jl",
     old = "        H[1, 2] = c\n        H[2, 1] = c\n",
     new = "        H[1, 2] = -c\n        H[2, 1] = -c\n",
     what = "off-diagonal entries of ∇²f₂ with the sign flipped",
     expect = s -> s["flags"]["exact_fail"] > 0),
    (name = "missing_term", file = "problems/ap2014.jl",
     old = "H[1, 1] = c + T(2.0)", new = "H[1, 1] = c",
     what = "term T(2.0) dropped from H[1,1] of ∇²f₂",
     expect = s -> s["flags"]["exact_fail"] > 0),
    (name = "const_one_third", file = "problems/ap2014.jl",
     old = "H[2, 2] = one(T) / T(3.0) * exp(-x[2])", new = "H[2, 2] = T(1/3) * exp(-x[2])",
     what = "T(1/3) in place of one(T)/T(3.0) in ∇²f₃",
     expect = s -> s["flags"]["const_band"] > 0 && s["flags"]["exact_fail"] == 0),
    (name = "unwritten", file = "problems/ap2014.jl",
     old = "        H[2, 1] = c\n", new = "",
     what = "H[2,1] of ∇²f₂ never written (closure has no fill!)",
     expect = s -> any(k -> startswith(k, "unwritten"), keys(s["structural_failures"]))),
    (name = "asymmetric", file = "problems/ap2014.jl",
     old = "        H[2, 1] = c\n", new = "        H[2, 1] = c * (one(T) + eps(T))\n",
     what = "H[2,1] ≠ H[1,2] by one ulp in ∇²f₂",
     expect = s -> any(k -> startswith(k, "asym"), keys(s["structural_failures"]))),
    (name = "face_zero_over_zero", file = "problems/ap2014.jl",
     old = "H[1, 1] = T(3.0) * (x[1] - one(T))^2",
     new = "H[1, 1] = T(3.0) * (x[1] - one(T))^2 * (x[1] + T(10.0)) / (x[1] + T(10.0))",
     what = "∇²f₁ divided and multiplied by x₁ + 10, which vanishes on the face x₁ = -10 (0/0)",
     expect = s -> any(k -> startswith(k, "nonfinite"), keys(s["structural_failures"]))),
])
