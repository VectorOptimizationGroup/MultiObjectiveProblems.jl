# Battery configuration: DTLZ family (dtlz2005.jl), FEAT-001 step 4.1.
#
# f_i = s (1 + g(tail)) Φ_i(head), Φ_i a product of one-variable factors
# (DTLZ1: x_a and 1 - x_a; DTLZ2/3: cos and sin of x_a π/2; DTLZ4: of x_a^α π/2;
# DTLZ5: of angles that also depend on g). Hessians from products that leave
# one or two factors out, never by division (DEC-021, DEC-022 R3).
#
# Singular sets: only DTLZ4 with alpha < 2, alpha != 1 (DEC-022, R5), at the
# faces x_a = 0 of the head variables a = 1..m-1. Row i has the cosine factor
# of x_a for a <= m - i and the sine factor for a = m - i + 1; the Hessian row
# throws for alpha in (0, 1) \ {1/2} (cosine) or (0, 2) \ {1} (sine).
# The other values at those faces (cosine with alpha = 1/2 or >= 1; sine with
# alpha = 1 or >= 2) are limits written without 0·Inf. There ForwardDiff on
# f still meets 0·Inf (x^alpha at 0 for alpha in {1/2, 1, 3/2}) and the
# central difference leaves the box (x^alpha of a negative number for
# non-integer alpha): the oracles fail at those faces, not the Hessian
# (family note; checked separately against the limit from inside).
#
# Dimensions (cost, decision asked in the family note): the default
# alpha = 100 and DTLZ1/2/3/5 run every automatic dimension with
# nvar <= 30 and nobj <= 10; nvar in {50, 100} and nobj in {20, 30, 50} are
# left out (measured locally: ~15 s of CPU per point for DTLZ3 at nvar = 50,
# ~46 s at nvar = 100 before the battery overhead, i.e. several hours on the
# 2 workers allowed). The other alpha values run a reduced set.
#
# Special points (not singular): zeros of factors and of derivatives.
#   head: x_a = 1 (cos(π/2) and 1 - x vanish), x_a = 1/2 (γ_a = 0 in DTLZ5);
#   tail: x_t = 1/2 (g' = 0; g = 0 in DTLZ2/4/5 when the whole tail is 1/2),
#         DTLZ1/3 zero of g'' (cos(20π(x - 1/2)) = -1/(200π²)), x_t = 0.45
#         (cos(20π(x - 1/2)) = -1, sin = 0);
#   DTLZ4: x_a = 1e-6, 1e-12 near the faces.

const _DTLZ_MAXN = 30
const _DTLZ_MAXM = 10
const _DTLZ_D2G_ZERO = 0.5 + acos(-1 / (200 * pi^2)) / (20 * pi)

_dtlz_dims(name) = filter(d -> d.k + d.nobj - 1 <= _DTLZ_MAXN && d.nobj <= _DTLZ_MAXM, auto_dims(name))

function _dtlz_point(inst, head, tail)
    m, n = inst.nobj, inst.nvar
    return vcat(fill(Float64(head), m - 1), fill(Float64(tail), n - m + 1))
end

function _dtlz_special(inst; d2g = false, near0 = false)
    m, n = inst.nobj, inst.nvar
    pts = Vector{Float64}[]
    for tail in (0.5, 0.3, 0.0, 1.0)
        push!(pts, _dtlz_point(inst, 0.3, tail))
    end
    push!(pts, _dtlz_point(inst, 1.0, 0.3), _dtlz_point(inst, 0.5, 0.5), _dtlz_point(inst, 0.5, 0.3))
    for a in 1:(m-1)
        x = _dtlz_point(inst, 0.3, 0.3)
        x[a] = 1.0
        push!(pts, x)
        if near0
            for s in (1e-6, 1e-12)
                y = _dtlz_point(inst, 0.3, 0.3)
                y[a] = s
                push!(pts, y)
            end
        end
    end
    if d2g
        push!(pts, _dtlz_point(inst, 0.3, _DTLZ_D2G_ZERO), _dtlz_point(inst, 0.3, 0.45),
              vcat(fill(0.3, m - 1), [isodd(t) ? _DTLZ_D2G_ZERO : 0.5 for t in m:n]))
    end
    return pts
end

# DTLZ4 regime of alpha at x_a = 0
_cos_singular(α) = α < 1 && α != 0.5
_sin_singular(α) = α < 2 && α != 1

# Singular sets of DTLZ4 for one nobj m and one alpha: S_a = {x_a = 0}.
function _dtlz4_sets(ms, α)
    sets = SingularSet[]
    for m in ms, a in 1:(m-1)
        rows = vcat(_cos_singular(α) ? collect(1:(m-a)) : Int[], _sin_singular(α) ? [m - a + 1] : Int[])
        isempty(rows) && continue
        push!(sets, SingularSet(
            name = "x$(a)=0 (nobj=$(m))",
            rows = rows,
            contains = (x, inst) -> iszero(x[a]),
            applies = inst -> inst.nobj == m,
            bases = inst -> begin
                b1 = _dtlz_point(inst, 0.5, 0.5); b1[a] = 0.0
                b2 = _dtlz_point(inst, 0.7, 0.3); b2[a] = 0.0
                [b1, b2]
            end,
            # one-sided (x_a >= 0); the last coordinate is in the tail
            directions = (xS, inst) -> begin
                n = inst.nvar
                d1 = zeros(n); d1[a] = 1.0
                d2 = copy(d1); d2[n] = 0.5
                d3 = copy(d1); d3[n] = -0.5
                [d1, d2, d3]
            end,
        ))
    end
    return sets
end

const _DTLZ4_ALPHAS = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
# reduced set for the non-default alpha values: nvar in {2, 4, 5, 12}, nobj in {2, 3, 5, 10}
const _DTLZ4_ALPHA_DIMS = [(k = 1, nobj = 2), (k = 2, nobj = 3), (k = 3, nobj = 3), (k = 10, nobj = 3),
                           (k = 1, nobj = 5), (k = 10, nobj = 5), (k = 3, nobj = 10)]

_dtlz4_alpha_spec(α) = ProblemSpec(
    name = "DTLZ4",
    dims = _DTLZ4_ALPHA_DIMS,
    params = [(alpha = α,)],
    special_points = inst -> _dtlz_special(inst; near0 = true),
    singular = _dtlz4_sets(unique(d.nobj for d in _DTLZ4_ALPHA_DIMS), α),
)

Family(
    name = "DTLZ",
    problems = vcat(
        [
            ProblemSpec(name = "DTLZ1", dims = _dtlz_dims("DTLZ1"),
                special_points = inst -> _dtlz_special(inst; d2g = true)),
            ProblemSpec(name = "DTLZ2", dims = _dtlz_dims("DTLZ2"),
                special_points = inst -> _dtlz_special(inst)),
            ProblemSpec(name = "DTLZ3", dims = _dtlz_dims("DTLZ3"),
                special_points = inst -> _dtlz_special(inst; d2g = true)),
            ProblemSpec(name = "DTLZ4", dims = _dtlz_dims("DTLZ4"),
                special_points = inst -> _dtlz_special(inst; near0 = true)),
            ProblemSpec(name = "DTLZ5", dims = _dtlz_dims("DTLZ5"),
                special_points = inst -> _dtlz_special(inst)),
        ],
        [_dtlz4_alpha_spec(α) for α in _DTLZ4_ALPHAS],
    ),
    notes = "DTLZ4 with alpha < 2, alpha != 1: rows throw at x_a = 0 (R5). Oracles (ForwardDiff, " *
            "central difference) fail at the regular faces x_a = 0 of alpha in {0.5, 1, 1.5}. " *
            "Dimensions nvar <= $(_DTLZ_MAXN), nobj <= $(_DTLZ_MAXM) (cost); other alpha on a reduced set.",
)
