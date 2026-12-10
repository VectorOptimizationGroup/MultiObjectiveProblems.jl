# Battery configuration: MOP family (vv1999.jl), FEAT-001 step 2.18.
#
# Singular sets (DEC-022): none in the boxes. The only divisions are 1 / (r + 1)
# in MOP5 f3 (r = x1^2 + x2^2 >= 0) and 1 / a in MOP6 f2, a = 1 + 10 x2 >= 1 in
# [0, 1]^2 (pole at x2 = -0.1, outside: R4). Everything else is built from exp,
# sin, cos and polynomials, and the only square root is the constant 1 / sqrt(n)
# of MOP2.
#
# Dimensions and parameters: MOP2 at nvar = 1 (the smallest the constructor
# accepts) plus the automatic set {2, 3, 4, 5, 10, 20, 30, 50, 100}; MOP6 at
# q = 4 (default), 1, 2 and 10.
#
# Special points (not singular):
#   MOP2: the minimizers +-a (a = 1 / sqrt(n)), the origin, zeros of entries
#         of exp(-s) (2I - 4uu') (u_1^2 = 1/2; u_1 = 0), and 24 seeded points
#         within ~0.6 of the segment between the minimizers. Uniform points in
#         [-4, 4]^n saturate exp(-s) for n >= 5 (s ~ 5.3 n), where the Hessian
#         is below the 1e-8 floor of `rel` (FEAT-003): these points keep the
#         metrics informative at every n.
#   MOP3: x_i in {-pi, -pi/2, 0, pi/2, pi} (zeros of sin and cos).
#   MOP5: r = 0; zeros of sin r and of 1 + 2 cos r, from small r up to r near
#         1800 (the corner of [-30, 30]^2), where the Float64 rounding of r
#         dominates e_64 (family note).
#   MOP6: x1 = k / (4q), k = 0..4q (zeros of sin and cos of 2 pi q x1), with
#         x2 in {0, 0.5, 1}.
#   MOP7: constant Hessians; nothing special.

using Random: Xoshiro, randn

_mop2_special(inst) = begin
    n = inst.nvar
    a = 1 / sqrt(n)
    pts = Vector{Float64}[fill(a, n), fill(-a, n), zeros(n)]
    for c in (a, -a)
        x = fill(c, n); x[1] = c + 1 / sqrt(2); push!(pts, x)   # u_1^2 = 1/2
        x = fill(c, n); x[1] = c; x[end] = c + 0.4; push!(pts, x)
    end
    rng = Xoshiro(20261210 + n)
    for k in 1:24
        t = -1.5 + 3 * (k - 1) / 23
        push!(pts, t .* a .+ (0.6 / sqrt(n)) .* randn(rng, n))
    end
    pts
end

_mop3_special(inst) = begin
    v = (-pi, -pi / 2, 0.0, pi / 2, pi)
    [[p, q] for p in v for q in v]
end

_mop5_special(inst) = begin
    pts = Vector{Float64}[[0.0, 0.0]]
    rs = Float64[]
    for k in (1, 2, 10, 100, 300, 572)          # sin r = 0, r = k pi (572 pi ~ 1797)
        push!(rs, k * pi)
    end
    for k in (0, 1, 50, 286)                    # 1 + 2 cos r = 0, r = 2 pi / 3 + 2 k pi
        push!(rs, 2pi / 3 + 2k * pi, 4pi / 3 + 2k * pi)
    end
    for r in rs
        c = sqrt(r / 2)
        push!(pts, [c, c], [sqrt(r), 0.0], [-c, c])
    end
    filter(x -> all(abs.(x) .<= 30), pts)
end

_mop6_special(inst) = begin
    q = get(inst.param, :q, 4)
    pts = Vector{Float64}[]
    for k in 0:(4q), x2 in (0.0, 0.5, 1.0)
        push!(pts, [k / (4q), x2])
    end
    pts
end

Family(
    name = "MOP",
    problems = [
        ProblemSpec(name = "MOP2",
            dims = vcat([(nvar = 1,)], auto_dims("MOP2")),
            special_points = _mop2_special),
        ProblemSpec(name = "MOP3", special_points = _mop3_special),
        ProblemSpec(name = "MOP5", special_points = _mop5_special),
        ProblemSpec(name = "MOP6",
            params = [NamedTuple(), (q = 1,), (q = 2,), (q = 10,)],
            special_points = _mop6_special),
        ProblemSpec(name = "MOP7"),
    ],
    notes = "No singular set in the boxes (MOP6 pole at x2 = -0.1 outside: R4). " *
            "MOP2 at nvar = 1 plus the automatic set; MOP6 at q in {4, 1, 2, 10}.",
)
