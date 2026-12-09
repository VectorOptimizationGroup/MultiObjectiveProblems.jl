# Mutants used to validate the battery (phase 0; S + 1 ulp mutants since step
# 1.6). Each one is applied by the battery to a throwaway copy of src/ (first
# occurrence of `old`, which lies in the problem the mutant runs on), never to
# the repository and never committed. `family` and `problems` say what
# validate.jl runs; `expect(summary)` states the metric that must catch it,
# from summary.toml.

# caught only by the given probe failure kind: no flag, no structural, AD or task failure
_only_probe(s, kind) = keys(s["probe_failures"]) == Set([kind]) &&
    all(v == 0 for (k, v) in s["flags"] if k != "convexity_contradiction") &&
    isempty(s["structural_failures"]) && isempty(s["ad_copy_failures"]) && s["task_errors"] == 0

const MUTANTS = Dict(m.name => m for m in [
    (name = "sign", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "        H[1, 2] = c\n        H[2, 1] = c\n",
     new = "        H[1, 2] = -c\n        H[2, 1] = -c\n",
     what = "off-diagonal entries of ∇²f₂ with the sign flipped",
     expect = s -> s["flags"]["exact_fail"] > 0),
    (name = "missing_term", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "H[1, 1] = c + T(2.0)", new = "H[1, 1] = c",
     what = "term T(2.0) dropped from H[1,1] of ∇²f₂",
     expect = s -> s["flags"]["exact_fail"] > 0),
    (name = "const_one_third", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "H[2, 2] = one(T) / T(3.0) * exp(-x[2])", new = "H[2, 2] = T(1/3) * exp(-x[2])",
     what = "T(1/3) in place of one(T)/T(3.0) in ∇²f₃",
     expect = s -> s["flags"]["const_band"] > 0 && s["flags"]["exact_fail"] == 0),
    (name = "unwritten", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "        H[2, 1] = c\n", new = "",
     what = "H[2,1] of ∇²f₂ never written (closure has no fill!)",
     expect = s -> any(k -> startswith(k, "unwritten"), keys(s["structural_failures"]))),
    (name = "asymmetric", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "        H[2, 1] = c\n", new = "        H[2, 1] = c * (one(T) + eps(T))\n",
     what = "H[2,1] ≠ H[1,2] by one ulp in ∇²f₂",
     expect = s -> any(k -> startswith(k, "asym"), keys(s["structural_failures"]))),
    (name = "face_zero_over_zero", family = "AP", problems = "AP1", file = "problems/ap2014.jl",
     old = "H[1, 1] = T(3.0) * (x[1] - one(T))^2",
     new = "H[1, 1] = T(3.0) * (x[1] - one(T))^2 * (x[1] + T(10.0)) / (x[1] + T(10.0))",
     what = "∇²f₁ divided and multiplied by x₁ + 10, which vanishes on the face x₁ = -10 (0/0)",
     expect = s -> any(k -> startswith(k, "nonfinite"), keys(s["structural_failures"]))),
    # S + 1 ulp (step 1.6): no NaN; ±Inf only where the BigFloat value overflows
    (name = "ulp_nan", family = "ZDT", problems = "ZDT1", file = "problems/zdt2000.jl",
     old = "H[1, 1] = one(T) / (T(4) * x[1] * sqrt_ratio)",
     new = "H[1, 1] = x[1] * sqrt_ratio / (T(4) * (x[1] * sqrt_ratio)^2)",
     what = "H[1,1] of ∇²f₂ of ZDT1 as p/(4p²), p = x₁√(x₁/g): exact in real arithmetic, " *
            "but 0/0 = NaN at x₁ = nextfloat(0.0) (S + 1 ulp)",
     expect = s -> _only_probe(s, "probe_ulp_nan")),
    (name = "ulp_spurious_inf", family = "ZDT", problems = "ZDT1", file = "problems/zdt2000.jl",
     old = "h1i = -dg_dxi / (T(4) * gx * sqrt_ratio)",
     new = "h1i = -dg_dxi / (T(4) * gx * sqrt(x[1] / gx))",
     what = "H[1,i] of ∇²f₂ of ZDT1 with √(x₁/g), the form the ZDT review replaced: x₁/g underflows " *
            "to 0 at S + 1 ulp when g > 1, giving -Inf where the true value is about -1e161",
     expect = s -> _only_probe(s, "probe_ulp_inf")),
])
