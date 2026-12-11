# Battery configuration: QV family (qv1998.jl), FEAT-001 step 3.8.
#
# QV1 (VariableNvar(16, 2)): f_k = (s / n)^(1/4), s = sum_i g(y_i),
# g(y) = y^2 - 10 cos(2 pi y) + 10, y = x - c_k (c_1 = 0, c_2 = 1.5);
#   H = (s / n)^(-3/4) / (4n) [diag(g'') - (3/4) g' g'^T / s],
# so ||H|| ~ |y|^(-3/2) near y = 0 (g ~ (1 + 20 pi^2) y^2).
#
# Singular sets (DEC-022, R2: the Hessian rows throw where the Jacobian rows
# already throw), both inside the box [-5.12, 5.12]^n:
#   f1 at 0^n (row 1); f2 at 1.5^n (row 2). Nothing else: g(y) = y^2 +
#   20 sin(pi y)^2 vanishes only at y = 0.
# The closure rewrites 10 - 10 cos(2 pi y) as 20 pi^2 y^2 sinc(y)^2 and scales y
# by its largest component; f (and the registered Jacobian) keep the cosine
# form, which cancels near y = 0: its relative error is about
# 10 eps / (198 y^2), also in BigFloat (256 bits: 5e-40 at |y| = 1e-20). The
# AD and finite-difference references are built from f, so the points near S
# stay at distances >= 1e-15 (reference error <= 5e-50). Along the probe paths
# (t down to 1e-40) the recorded e_exata grows for small t because of that
# reference, not of the Hessian.
# At S + 1 ulp around the origin the coordinates are subnormal and the true H
# of f1 (about 1e485) exceeds floatmax(Float64): +-Inf accepted there by the
# probe of step 1.6, zero entries must stay 0; around 1.5^n the step is about
# 2e-16 and H of f2 (about 1e23) is finite.
#
# Special points (not singular): each singular point itself (the other row is
# regular there); points at distances 1e-6, 1e-12 and 1e-15 from each centre
# along e_1 and along (1, -1, 1, -1, ...); one nonzero coordinate (exact zero
# off-diagonal entries); integer and half-integer y (sin(2 pi y) = 0, so
# g' = 2y and sinc(2y) vanishes; sinc(y) also vanishes for nonzero integers); zeros of g''
# (cos(2 pi y) = -1 / (20 pi^2)).
const _QV_D2G_ZERO = acos(-1 / (20 * pi^2)) / (2 * pi)

_qv1_alt(n) = [isodd(i) ? 1.0 : -1.0 for i in 1:n]

_qv1_special(inst) = begin
    n = inst.nvar
    pts = Vector{Float64}[zeros(n), fill(1.5, n)]
    for c in (0.0, 1.5), d in (1e-6, 1e-12, 1e-15)
        e1 = fill(c, n); e1[1] = c + d
        push!(pts, e1, c .+ d .* _qv1_alt(n))
    end
    x = zeros(n); x[1] = 3.0; push!(pts, x)
    x = fill(1.5, n); x[end] = -2.25; push!(pts, x)
    push!(pts, [Float64(mod(i, 11) - 5) for i in 1:n])          # integers in [-5, 5]
    push!(pts, [(mod(i, 9) - 4) + 0.5 for i in 1:n])            # half-integers in [-3.5, 4.5]
    push!(pts, fill(_QV_D2G_ZERO, n), fill(1.5 - _QV_D2G_ZERO, n))
    push!(pts, _QV_D2G_ZERO .* _qv1_alt(n))
    pts
end

_qv1_dirs(xS, inst) = begin
    n = inst.nvar
    d1 = zeros(n); d1[1] = 1.0
    d2 = zeros(n); d2[end] = -1.0
    d3 = ones(n)
    d4 = fill(0.5, n); d4[1] = -1.0
    [d1, d2, d3, d4]
end

_qv1_origin = SingularSet(
    name = "0^n",
    rows = [1],
    contains = (x, inst) -> all(iszero, x),
    bases = inst -> [zeros(inst.nvar)],
    directions = _qv1_dirs,
)

_qv1_center = SingularSet(
    name = "1.5^n",
    rows = [2],
    contains = (x, inst) -> all(==(1.5), x),
    bases = inst -> [fill(1.5, inst.nvar)],
    directions = _qv1_dirs,
)

Family(
    name = "QV",
    problems = [
        # n = 100 left out (decision asked in the family note): a run at
        # --scale 0.01 estimated 3.5 h of wall time with 3 workers, over the
        # 2 h budget, almost all of it at n = 100 (about 320 structural points,
        # cost ~ n^3 per point). n = 1 added (allowed by the constructor).
        ProblemSpec(name = "QV1", special_points = _qv1_special,
            dims = vcat([(nvar = 1,)], filter(d -> d.nvar <= 50, auto_dims("QV1"))),
            singular = [_qv1_origin, _qv1_center]),
    ],
    notes = "R2 sets inside the box: 0^n for row 1 and 1.5^n for row 2, as the Jacobian. " *
            "At the probe's S + 1 ulp point around the origin the true H of f1 overflows Float64 " *
            "(+-Inf accepted there); zero entries must stay zero. The probe's e_exata at small t " *
            "reflects the cancellation of f's cosine form in the BigFloat reference. " *
            "nvar = 1 added; nvar = 100 left out (cost).",
)
