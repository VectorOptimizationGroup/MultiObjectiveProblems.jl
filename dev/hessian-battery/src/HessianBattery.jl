"""
    HessianBattery

Heavy verification of the analytical objective Hessians registered in
MultiObjectiveProblems.jl, run outside `Pkg.test()` and CI (FEAT-001 of the
package's research memory). See `dev/hessian-battery/README.md`.

Oracles at each point `x` (sampled in `Float64`, so `BigFloat.(x)` is exact):

- `Hbig`: analytical Hessian in `BigFloat` (256 bits), from the package;
- `ADf`:  `ForwardDiff.hessian` of `fᵢ` on the generated AD copy of `src/`;
- `ADg`:  `ForwardDiff.jacobian` of the analytical gradient on the AD copy;
- `DFf`:  central-difference Hessian of `fᵢ` in `BigFloat` (512 bits); with
  `nobj > 10`, only on objectives 1, ⌈m/2⌉, m and 2 more drawn by the seed;
- `H64`, `H32`: analytical Hessian in `Float64` and `Float32`.

While it runs, `progress.txt` in the output directory is rewritten periodically.
"""
module HessianBattery

using Distributed
using LinearAlgebra
using Random
using Printf
using Dates
using SHA
using Statistics
using TOML
using ForwardDiff
using FiniteDiff
import MultiObjectiveProblems

const MOP = MultiObjectiveProblems

export Family, ProblemSpec, SingularSet, auto_dims, named_build

# ---------------------------------------------------------------------------
# Thresholds (FEAT-001, bateria-local.md; initial values, calibrated in phase 1)
# ---------------------------------------------------------------------------

const ATOL_REL = 1e-8          # floor of the relative-error denominator (TestUtils)
const TH_EXACT = 1e-40         # e_exata/e_grad ≤ this: exact formula
const TH_CONST = 1e-12         # in (TH_EXACT, TH_CONST]: constant written differently
const TH_DF = 1e-30            # e_df
const TH_64 = 1e-10            # e_64 (the CI RTOL)
const DIM_SET = (2, 3, 4, 5, 10, 20, 30, 50, 100)
const BIG_PREC = 256
const DF_PREC = 512
# nobj above this: DFf only on objectives 1, ⌈m/2⌉, m and DF_SAMPLE_EXTRA more
# drawn by the seed; Hbig, ADf, ADg and the structural checks on every objective
# (retrospective of the phase-1 pilots, decision 5)
const DF_SAMPLE_ABOVE = 10
const DF_SAMPLE_EXTRA = 2

# ---------------------------------------------------------------------------
# Family configuration
# ---------------------------------------------------------------------------

"""
    SingularSet(; name, rows, contains, bases, directions, applies = inst -> true)

A set `S` where some objective Hessians are not defined (DEC-022).

- `rows`: objectives whose Hessian must throw `DomainError` at points of `S`;
- `contains(x, inst)`: whether `x` (`Float64`) lies in `S`; points in `S` are
  exempt from the non-finite/exception checks for the objectives in `rows`;
- `bases(inst)`: base points in `S ∩ box`;
- `directions(xS, inst)`: at least 3 directions for the paths `xS + t d`
  (both sides when `S` is interior);
- `applies(inst)`: whether the set exists for this instance (dimension, parameters).
"""
Base.@kwdef struct SingularSet
    name::String
    rows::Vector{Int}
    contains::Function
    bases::Function
    directions::Function
    applies::Function = inst -> true
end

"""
    ProblemSpec(; name, build, dims, params, special_points, singular, npoints, meta_name)

One problem of a family.

- `build(M, kw)`: construct the problem from module `M` (the package under
  test or its AD copy) with keyword arguments `kw` (dimension and parameters);
  default: `getfield(M, Symbol(name))(; kw...)`;
- `dims`: dimension keyword sets; default from the `AbstractDimensionSpec`;
- `params`: parameter keyword sets, the default first (`NamedTuple()`);
- `special_points(inst)`: zeros of factors, denominators and root arguments in
  the box (structural points);
- `npoints(n)`: random points per (dimension, parameter); default 10⁴/10³/10².
"""
Base.@kwdef struct ProblemSpec
    name::String
    meta_name::Union{Nothing, String} = haskey(MOP.META, name) ? name : nothing
    build::Function = named_build(name)
    dims::Vector = isnothing(meta_name) ? [NamedTuple()] : auto_dims(meta_name)
    params::Vector = [NamedTuple()]
    special_points::Function = inst -> Vector{Float64}[]
    singular::Vector{SingularSet} = SingularSet[]
    npoints::Function = default_npoints
end

Base.@kwdef struct Family
    name::String
    problems::Vector{ProblemSpec}
    notes::String = ""
end

named_build(name::AbstractString) = (M, kw) -> getfield(M, Symbol(name))(; kw...)

default_npoints(n) = n <= 3 ? 10_000 : n <= 10 ? 1_000 : 100

_dimset(default) = sort(unique([collect(DIM_SET); default]))

"""
    auto_dims(name) -> Vector{NamedTuple}

Every dimension allowed by the problem's `AbstractDimensionSpec` within
`{2, 3, 4, 5, 10, 20, 30, 50, 100}`, plus the default. Configurations the
constructor rejects are reported, not counted as failures.
"""
auto_dims(name::AbstractString) = auto_dims(MOP.META[name].dimension)
auto_dims(::MOP.FixedDimension) = [NamedTuple()]
auto_dims(s::MOP.VariableNvar) = [(nvar = n,) for n in _dimset(s.default_nvar)]
auto_dims(s::MOP.VariableNobj) = [(nobj = m,) for m in _dimset(s.default_nobj)]
auto_dims(s::MOP.CoupledDimension) = [(nvar = n,) for n in _dimset(s.default_nvar)]
function auto_dims(s::MOP.IndependentDimension)
    a = [(nvar = n, nobj = s.default_nobj) for n in _dimset(s.default_nvar)]
    b = [(nvar = s.default_nvar, nobj = m) for m in _dimset(s.default_nobj)]
    return unique(vcat(a, b))
end
function auto_dims(s::MOP.ParametricDimension)
    k0, m0 = s.default_k, s.default_nobj
    a = [(k = n - m0 + 1, nobj = m0) for n in _dimset(k0 + m0 - 1) if n - m0 + 1 >= 1]
    b = [(k = k0, nobj = m) for m in _dimset(m0) if k0 + m - 1 <= maximum(DIM_SET)]
    return unique(vcat(a, b))
end

# ---------------------------------------------------------------------------
# Modules under test (set on every process)
# ---------------------------------------------------------------------------

const PMOD = Ref{Module}(MOP)     # package under test (or a mutant copy)
const AMOD = Ref{Module}(MOP)     # AD copy (T <: Real)
const FAMILY = Ref{Any}(nothing)
const INSTANCES = Dict{Tuple{Int, Int, Int}, Any}()

function _include_module(file::AbstractString, modname::Symbol)
    # the binding is created by `include`, in a newer world (Julia 1.12 semantics)
    Base.invokelatest(isdefined, Main, modname) || Base.include(Main, file)
    return Base.invokelatest(getfield, Main, modname)
end

"""
    worker_init(cfg)

Load the AD copy, the optional mutant copy and the family on this process.
`cfg` is a `NamedTuple` with `family`, `ad_file` and `mut_file` (or `nothing`).
"""
function worker_init(cfg)
    setprecision(BigFloat, BIG_PREC)
    AMOD[] = _include_module(cfg.ad_file, :MultiObjectiveProblemsAD)
    PMOD[] = isnothing(cfg.mut_file) ? MOP : _include_module(cfg.mut_file, :MultiObjectiveProblemsMUT)
    FAMILY[] = Base.invokelatest(load_family, cfg.family)
    empty!(INSTANCES)
    return (pid = getpid(), host = gethostname())
end

load_family(path::AbstractString) = Base.include(HessianBattery, path)

# ---------------------------------------------------------------------------
# AD copy and mutants
# ---------------------------------------------------------------------------

_files(dir) = sort([relpath(joinpath(r, f), dir) for (r, _, fs) in walkdir(dir) for f in fs])

function tree_sha256(dir)
    ctx = SHA.SHA256_CTX()
    for f in _files(dir)
        SHA.update!(ctx, Vector{UInt8}(replace(f, '\\' => '/')))
        SHA.update!(ctx, SHA.sha256(read(joinpath(dir, f))))
    end
    return bytes2hex(SHA.digest!(ctx))
end

"""
    make_copy(src, dest, modname; real = false, mutant = nothing) -> NamedTuple

Copy `src/` to `dest/`, rename the module (whole-word substitution of
`MultiObjectiveProblems`) and, with `real = true`, replace every
`T <: AbstractFloat` by `T <: Real` in one scripted pass. `mutant` is a
`NamedTuple` `(file, old, new)` applied to the first occurrence of `old`.
No manual edits: a closure that fails with `Dual` is a finding, not a patch.
"""
function make_copy(src::AbstractString, dest::AbstractString, modname::AbstractString;
                   real::Bool = false, mutant = nothing)
    isdir(dest) && rm(dest; recursive = true)
    mkpath(dest)
    n_mod = 0
    n_real = 0
    for f in _files(src)
        text = read(joinpath(src, f), String)
        if endswith(f, ".jl")
            n_mod += count(r"\bMultiObjectiveProblems\b", text)
            text = replace(text, r"\bMultiObjectiveProblems\b" => modname)
            if real
                n_real += count("T <: AbstractFloat", text)
                text = replace(text, "T <: AbstractFloat" => "T <: Real")
            end
        end
        if !isnothing(mutant) && replace(f, '\\' => '/') == mutant.file
            occursin(mutant.old, text) || error("mutant text not found in $(mutant.file)")
            text = replace(text, mutant.old => mutant.new; count = 1)
        end
        out = joinpath(dest, f == "MultiObjectiveProblems.jl" ? "$(modname).jl" : f)
        mkpath(dirname(out))
        write(out, text)
    end
    remaining = real ? sum(count("AbstractFloat", read(joinpath(dest, f), String)) for f in _files(dest)) : 0
    return (dir = dest, file = joinpath(dest, "$(modname).jl"), n_module_renames = n_mod,
            n_real_substitutions = n_real, abstractfloat_remaining = remaining,
            sha256 = tree_sha256(dest))
end

# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------

struct Instance
    spec::ProblemSpec
    dim::NamedTuple
    param::NamedTuple
    label::String
    prob::Any
    probA::Any
    nvar::Int
    nobj::Int
    lo::Vector{Float64}
    hi::Vector{Float64}
    is_default::Bool
    df_objs::Vector{Int}      # objectives checked against DFf (all when nobj ≤ DF_SAMPLE_ABOVE)
end

_kwstr(nt::NamedTuple) = isempty(nt) ? "" : join(["$(k)=$(v)" for (k, v) in pairs(nt)], ",")

function instance_label(spec, dim, param)
    parts = filter(!isempty, [_kwstr(dim), _kwstr(param)])
    return isempty(parts) ? spec.name : "$(spec.name)($(join(parts, ';')))"
end

function build_instance(fam::Family, ip::Int, id::Int, ipar::Int)
    spec = fam.problems[ip]
    dim, param = spec.dims[id], spec.params[ipar]
    kw = merge(dim, param)
    prob = spec.build(PMOD[], kw)
    probA = spec.build(AMOD[], kw)
    lo, hi = PMOD[].recommended_bounds(prob)
    is_default = ipar == 1 && _is_default_dim(spec, prob)
    label = instance_label(spec, dim, param)
    return Instance(spec, dim, param, label, prob, probA,
                    prob.nvar, prob.nobj, Float64.(lo), Float64.(hi), is_default,
                    df_objectives(prob.nobj, "$(fam.name)|$(label)"))
end

"""
    df_objectives(m, seedstr) -> Vector{Int}

Objectives whose Hessian is compared with the 512-bit finite difference `DFf`:
all of them when `m ≤ 10`; otherwise 1, ⌈m/2⌉, m and `DF_SAMPLE_EXTRA` more,
distinct, drawn from the others by an FNV hash of `seedstr` (deterministic and
stable across Julia versions). `DFf` makes O(n²) evaluations of `fᵢ` in 512
bits and dominates the cost when `nobj` grows with `n`.
"""
function df_objectives(m::Int, seedstr::AbstractString)
    m <= DF_SAMPLE_ABOVE && return collect(1:m)
    chosen = unique([1, cld(m, 2), m])
    rest = setdiff(1:m, chosen)
    for k in 1:DF_SAMPLE_EXTRA
        h = stable_seed("$(seedstr)|dfobj|$(k)")
        push!(chosen, popat!(rest, Int(h % UInt64(length(rest))) + 1))
    end
    return sort(chosen)
end

function _is_default_dim(spec, prob)
    isnothing(spec.meta_name) && return true
    meta = MOP.META[spec.meta_name]
    return prob.nvar == MOP.default_nvar(meta) && prob.nobj == MOP.default_nobj(meta)
end

function get_instance(ip, id, ipar)
    get!(INSTANCES, (ip, id, ipar)) do
        build_instance(FAMILY[], ip, id, ipar)
    end
end

# ---------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------

function stable_seed(s::AbstractString)
    h = UInt64(0xcbf29ce484222325)          # FNV-1a, stable across Julia versions
    for b in codeunits(s)
        h = (h ⊻ b) * UInt64(0x100000001b3)
    end
    return h
end

_uniform(rng, lo, hi) = [lo[i] + rand(rng) * (hi[i] - lo[i]) for i in eachindex(lo)]
_inbox(x, lo, hi) = all(lo .<= x .<= hi)

function random_points(inst::Instance, count::Int, famname)
    rng = Xoshiro(stable_seed("$(famname)|$(inst.label)|random"))
    return [_uniform(rng, inst.lo, inst.hi) for _ in 1:count]
end

"""
Structural points: centre, vertices (all if 2ⁿ ≤ 1024, else a sample of 64),
points on every face (one coordinate at a bound, the others random) and the
family's special points inside the box.
"""
function structural_points(inst::Instance, famname)
    n, lo, hi = inst.nvar, inst.lo, inst.hi
    rng = Xoshiro(stable_seed("$(famname)|$(inst.label)|structural"))
    pts = Tuple{Symbol, Vector{Float64}}[]
    push!(pts, (:center, (lo .+ hi) ./ 2))
    if 2.0^n <= 1024
        for bits in 0:(2^n - 1)
            push!(pts, (:vertex, [((bits >> (i - 1)) & 1) == 1 ? hi[i] : lo[i] for i in 1:n]))
        end
    else
        for _ in 1:64
            push!(pts, (:vertex, [rand(rng, Bool) ? hi[i] : lo[i] for i in 1:n]))
        end
    end
    per_face = n <= 10 ? 3 : 1
    for i in 1:n, side in (lo, hi), _ in 1:per_face
        x = _uniform(rng, lo, hi)
        x[i] = side[i]
        push!(pts, (:face, x))
    end
    for x in inst.spec.special_points(inst)
        _inbox(x, lo, hi) && push!(pts, (:special, Float64.(x)))
    end
    return pts
end

batch_size(n) = n <= 3 ? 500 : n <= 10 ? 50 : n <= 30 ? 10 : 2

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

relerr(A, B) = Float64(norm(A - B) / max(norm(B), ATOL_REL))

function _call_row(prob, M, x::AbstractVector{T}, i, fillval) where {T}
    n = length(x)
    H = fill(T(fillval), n, n)
    Base.invokelatest(M.eval_hessian_row!, H, prob, x, i)
    return H
end

"""
Evaluate objective `i`'s analytical Hessian in type `T` at `x`, with buffers
pre-filled with `NaN` and with zero. Returns `(H, unwritten, err)`.
"""
function analytic(prob, M, x::AbstractVector{T}, i) where {T}
    try
        Hn = _call_row(prob, M, x, i, NaN)
        Hz = _call_row(prob, M, x, i, 0)
        Ha = Base.invokelatest(M.eval_hessian_row, prob, x, i)
        unwritten = count(k -> isnan(Hn[k]) && !isnan(Hz[k]), eachindex(Hn))
        typeok = eltype(Ha) === T && eltype(Hn) === T
        return (H = Hz, unwritten = unwritten, typeok = typeok, err = nothing)
    catch e
        return (H = nothing, unwritten = 0, typeok = true, err = e)
    end
end

issym_exact(H) = all(isequal(H[a, b], H[b, a]) for a in axes(H, 1), b in axes(H, 2) if a < b)
allfinite(H) = all(isfinite, H)

function ad_hessian(inst, x::Vector{BigFloat}, i)
    A, pA = AMOD[], inst.probA
    f = y -> Base.invokelatest(A.eval_f, pA, y, i)
    return ForwardDiff.hessian(f, x)
end

function ad_gradjac(inst, x::Vector{BigFloat}, i)
    A, pA = AMOD[], inst.probA
    g! = (g, y) -> Base.invokelatest(A.eval_jacobian_row!, g, pA, y, i)
    return ForwardDiff.jacobian(g!, zeros(BigFloat, length(x)), x)
end

function df_hessian(inst, x::Vector{Float64}, i)
    P, p = PMOD[], inst.prob
    return setprecision(BigFloat, DF_PREC) do
        x5 = BigFloat.(x)
        f = y -> Base.invokelatest(P.eval_f, p, y, i)
        FiniteDiff.finite_difference_hessian(f, x5, Val(:hcentral))
    end
end

_errstr(e) = first(sprint(showerror, e), 600)

in_singular(inst, x, i) =
    any(s -> i in s.rows && s.applies(inst) && s.contains(x, inst), inst.spec.singular)

"""
Run every check at one point. Returns per-objective metric tuples and a list
of `(kind, message)` structural failures.
"""
function check_point(inst::Instance, x::Vector{Float64}, origin::Symbol)
    P = PMOD[]
    prob = inst.prob
    xb = BigFloat.(x)
    x32 = Float32.(x)
    out = Vector{Any}(undef, inst.nobj)
    fails = Tuple{Symbol, String}[]
    where_ = "$(origin) x=$(x)"
    for i in 1:inst.nobj
        sing = in_singular(inst, x, i)
        rb = analytic(prob, P, xb, i)
        r64 = analytic(prob, P, x, i)
        r32 = analytic(prob, P, x32, i)
        if sing
            out[i] = (singular = true,)
            continue
        end
        bad = false
        for (tag, r) in (("big", rb), ("64", r64), ("32", r32))
            if !isnothing(r.err)
                tag == "32" && r.err isa DomainError && continue  # reported below as Float32 note
                push!(fails, (Symbol("exception$(tag)"), "obj $i: $(_errstr(r.err)) at $where_"))
                bad = true
                continue
            end
            r.unwritten > 0 && push!(fails, (Symbol("unwritten$(tag)"), "obj $i: $(r.unwritten) entries at $where_"))
            r.typeok || push!(fails, (:type, "obj $i ($tag) at $where_"))
            if tag != "32"
                issym_exact(r.H) || push!(fails, (Symbol("asym$(tag)"), "obj $i at $where_"))
                if !allfinite(r.H)
                    push!(fails, (Symbol("nonfinite$(tag)"), "obj $i at $where_"))
                    bad = true
                end
            end
        end
        if bad
            out[i] = (singular = false, failed = true)
            continue
        end
        local ADf, ADg
        try
            ADf = ad_hessian(inst, xb, i)
            ADg = ad_gradjac(inst, xb, i)
        catch e
            push!(fails, (:ad_copy, "obj $i: $(_errstr(e)) at $where_"))
            out[i] = (singular = false, failed = true)
            continue
        end
        DFf = nothing                     # objectives outside the DFf sample (nobj > 10)
        if i in inst.df_objs
            try
                DFf = df_hessian(inst, x, i)
            catch e
                push!(fails, (:oracle_df, "obj $i: $(_errstr(e)) at $where_"))
                out[i] = (singular = false, failed = true)
                continue
            end
        end
        if !(allfinite(ADf) && allfinite(ADg) && (isnothing(DFf) || allfinite(DFf)))
            push!(fails, (:oracle_nonfinite, "obj $i at $where_"))
            out[i] = (singular = false, failed = true)
            continue
        end
        Hb = rb.H
        r32ref = analytic(prob, P, BigFloat.(x32), i)
        e32 = if isnothing(r32.err) && allfinite(r32.H) && isnothing(r32ref.err)
            relerr(BigFloat.(r32.H), r32ref.H)
        else
            NaN
        end
        mineig = NaN
        if inst.is_default && _strict_convex(inst, i)
            mineig = minimum(eigvals(Symmetric(Float64.(Hb))))
        end
        out[i] = (singular = false, failed = false,
                  e_exata = relerr(Hb, ADf), e_grad = relerr(Hb, ADg),
                  e_df = isnothing(DFf) ? NaN : relerr(Hb, DFf), e_64 = relerr(BigFloat.(r64.H), ADf),
                  e_32 = e32, mineig = mineig, normH = Float64(norm(Hb)), x = x)
    end
    return out, fails
end

function _strict_convex(inst, i)
    isnothing(inst.spec.meta_name) && return false
    sc = MOP.META[inst.spec.meta_name].strict_convexity
    return !isnothing(sc) && length(sc) >= i && sc[i] === :strictly_convex
end

# ---------------------------------------------------------------------------
# Tasks (run on workers)
# ---------------------------------------------------------------------------

"""
    run_task(task) -> NamedTuple

`task.kind` is `:points` (a batch of `(origin, x)`), `:sanity` (AD copy against
the package, bit for bit in `Float64`) or `:probe` (one singular set).
"""
run_task(task) = Base.invokelatest(_run_task, task)

function _run_task(task)
    t0 = time()
    inst = get_instance(task.ip, task.id, task.ipar)
    res = if task.kind === :points
        _task_points(inst, task.points)
    elseif task.kind === :sanity
        _task_sanity(inst, task.points)
    else
        _task_probe(inst, task.iset)
    end
    return merge(res, (key = (task.ip, task.id, task.ipar), label = inst.label, kind = task.kind,
                       seconds = time() - t0, pid = getpid(), npts = length(task.points)))
end

function _task_points(inst, points)
    metrics = [Dict{Symbol, Vector{Float64}}() for _ in 1:inst.nobj]
    worst = [Dict{Symbol, Tuple{Float64, Vector{Float64}}}() for _ in 1:inst.nobj]
    nsing = zeros(Int, inst.nobj)
    nfail = zeros(Int, inst.nobj)
    fails = Tuple{Symbol, String}[]
    for (origin, x) in points
        out, f = check_point(inst, x, origin)
        append!(fails, f)
        for i in 1:inst.nobj
            r = out[i]
            if r.singular
                nsing[i] += 1
            elseif r.failed
                nfail[i] += 1
            else
                for k in (:e_exata, :e_grad, :e_df, :e_64, :e_32, :mineig)
                    v = getfield(r, k)
                    isnan(v) && continue
                    push!(get!(metrics[i], k, Float64[]), v)
                    cmp = k === :mineig ? -v : v
                    w = get(worst[i], k, (-Inf, Float64[]))
                    cmp > w[1] && (worst[i][k] = (cmp, r.x))
                end
            end
        end
    end
    return (metrics = metrics, worst = worst, nsing = nsing, nfail = nfail, fails = fails,
            nobj = inst.nobj, nvar = inst.nvar)
end

function _task_sanity(inst, points)
    P, A = PMOD[], AMOD[]
    fails = Tuple{Symbol, String}[]
    for (_, x) in points
        fP = Base.invokelatest(P.eval_f, inst.prob, x)
        fA = Base.invokelatest(A.eval_f, inst.probA, x)
        all(isequal.(fP, fA)) || push!(fails, (:ad_sanity_f, "x=$(x)"))
        if !isnothing(inst.prob.jacobian)
            JP = Base.invokelatest(P.eval_jacobian, inst.prob, x)
            JA = Base.invokelatest(A.eval_jacobian, inst.probA, x)
            all(isequal.(JP, JA)) || push!(fails, (:ad_sanity_jac, "x=$(x)"))
        end
    end
    return (fails = fails, nobj = inst.nobj, nvar = inst.nvar)
end

function _fit_rate(ts, ns)
    ok = [k for k in eachindex(ns) if isfinite(ns[k]) && ns[k] > 0]
    length(ok) < 3 && return NaN
    ok = ok[max(1, end - 19):end]                 # asymptotic tail (smallest t)
    lx = log10.(ts[ok]); ly = log10.(ns[ok])
    mx, my = mean(lx), mean(ly)
    return sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2)
end

function _throws_domain(prob, M, x, i)
    try
        H = Base.invokelatest(M.eval_hessian_row, prob, x, i)
        return (:value, allfinite(H))
    catch e
        return e isa DomainError ? (:domain, false) : (:other, false)
    end
end

_ulp_step(xi, di) = di > 0 ? nextfloat(xi) : di < 0 ? prevfloat(xi) : xi

"""
    ulp_check(prob, M, x, i) -> (status, n_overflow, msg)

Check of objective `i`'s Hessian at `x` = S + 1 ulp (retrospective of the
phase-1 pilots, decision 2(b); it replaces "every entry finite"): no exception,
no `NaN`, and `±Inf` only in entries whose value in `BigFloat` (the analytical
Hessian at the same, exactly representable point) exceeds `floatmax` of the
type in magnitude, with the same sign. Close to `S` the true Hessian can exceed
`floatmax(Float64)` (ZDT: `x₁^(-3/2)` at `x₁ = nextfloat(0.0)`), and `±Inf` is
then the correctly rounded value. `status` is `:ok`, `:exception`, `:nan`,
`:inf` (an `Inf` where the `BigFloat` value is representable, or of the wrong
sign) or `:big` (the `BigFloat` reference itself failed); `n_overflow` counts
the `Inf` entries justified by overflow.
"""
function ulp_check(prob, M, x::AbstractVector{T}, i) where {T <: AbstractFloat}
    H = try
        Base.invokelatest(M.eval_hessian_row, prob, x, i)
    catch e
        return (:exception, 0, _errstr(e))
    end
    nnan = count(isnan, H)
    nnan > 0 && return (:nan, 0, "$(nnan) NaN entries, first at $(Tuple(findfirst(isnan, H)))")
    infs = findall(isinf, H)
    isempty(infs) && return (:ok, 0, "")
    Hb = try
        Base.invokelatest(M.eval_hessian_row, prob, BigFloat.(x), i)
    catch e
        return (:big, 0, "BigFloat reference: $(_errstr(e))")
    end
    fmax = BigFloat(floatmax(T))
    bad = [k for k in infs if !(abs(Hb[k]) > fmax && signbit(Hb[k]) == signbit(H[k]))]
    if !isempty(bad)
        k = first(bad)
        return (:inf, length(infs) - length(bad),
                "$(length(bad)) Inf entries where the BigFloat value is representable or of the other sign; " *
                "first $(Tuple(k)): $(H[k]) vs BigFloat " * @sprintf("%.4e", Hb[k]))
    end
    return (:ok, length(infs), "")
end

function _task_probe(inst, iset)
    S = inst.spec.singular[iset]
    P = PMOD[]
    rows = Dict{String, Any}[]
    fails = Tuple{Symbol, String}[]
    total_overflow = 0
    S.applies(inst) || return (probe = rows, fails = fails, set = S.name, nobj = inst.nobj, nvar = inst.nvar,
                               ulp_overflow = 0)
    for xS in S.bases(inst)
        xS = Float64.(xS)
        # rows expected to throw at xS: every declared set containing xS
        predicted = sort(unique(vcat([s.rows for s in inst.spec.singular
                                      if s.applies(inst) && s.contains(xS, inst)]...)))
        at_S = Dict{String, Any}()
        for (tag, xx) in (("64", xS), ("big", BigFloat.(xS)))
            thrown = Int[]
            for i in 1:inst.nobj
                kind, fin = _throws_domain(inst.prob, P, xx, i)
                kind === :domain && push!(thrown, i)
                kind === :other && push!(fails, (:probe_other_exception, "$(S.name) obj $i ($tag) at xS=$(xS)"))
                kind === :value && !fin && !(i in predicted) &&
                    push!(fails, (:probe_nonfinite_unpredicted, "$(S.name) obj $i ($tag) at xS=$(xS)"))
            end
            thrown == predicted ||
                push!(fails, (:probe_rows, "$(S.name) ($tag) at xS=$(xS): thrown $(thrown), predicted $(predicted)"))
            at_S[tag] = thrown
        end
        for d in S.directions(xS, inst)
            d = Float64.(d)
            # S + 1 ulp in Float64: no exception, no NaN, ±Inf only by true overflow
            x1 = _ulp_step.(xS, d)
            ulp_ok = true
            n_overflow = 0
            for i in 1:inst.nobj
                status, nov, msg = ulp_check(inst.prob, P, x1, i)
                n_overflow += nov
                total_overflow += nov
                if status !== :ok
                    ulp_ok = false
                    push!(fails, (Symbol("probe_ulp_$(status)"), "$(S.name) obj $i: $(msg) at xS+ulp=$(x1)"))
                end
            end
            for i in S.rows
                ts = BigFloat[]; ns = Float64[]; es = Float64[]
                for k in 1:40
                    t = BigFloat(10)^(-k)
                    xt = BigFloat.(xS) .+ t .* BigFloat.(d)
                    r = analytic(inst.prob, P, xt, i)
                    nH = isnothing(r.err) ? Float64(norm(r.H)) : NaN
                    e = NaN
                    if isnothing(r.err) && allfinite(r.H)
                        try
                            e = relerr(r.H, ad_hessian(inst, xt, i))
                        catch
                        end
                    end
                    push!(ts, t); push!(ns, nH); push!(es, e)
                end
                push!(rows, Dict{String, Any}(
                    "set" => S.name, "obj" => i, "xS" => xS, "d" => d,
                    "normH" => ns, "e_exata" => es, "rate" => _fit_rate(Float64.(ts), ns),
                    "max_e_exata" => maximum(filter(!isnan, es); init = 0.0),
                    "thrown_at_S_64" => at_S["64"], "thrown_at_S_big" => at_S["big"],
                    "predicted" => predicted, "ulp_ok" => ulp_ok, "ulp_overflow_entries" => n_overflow))
            end
        end
    end
    return (probe = rows, fails = fails, set = S.name, nobj = inst.nobj, nvar = inst.nvar,
            ulp_overflow = total_overflow)
end

# ---------------------------------------------------------------------------
# Driver (master)
# ---------------------------------------------------------------------------

function _git(repo, args...)
    try
        return strip(read(Cmd(`git -C $repo $args`), String))
    catch
        return "unknown"
    end
end

"""
    plan_tasks(fam, famname; scale, problems) -> (tasks, instances_info, rejected)

Build every instance on the master (constructor rejections are recorded) and
cut its points into batches for the dynamic queue.
"""
function plan_tasks(fam::Family; scale = 1.0, problems = nothing)
    tasks = NamedTuple[]
    info = Dict{Tuple{Int, Int, Int}, Any}()
    rejected = Dict{String, String}[]
    for (ip, spec) in enumerate(fam.problems)
        !isnothing(problems) && !(spec.name in problems) && continue
        for id in eachindex(spec.dims), ipar in eachindex(spec.params)
            local inst
            try
                inst = Base.invokelatest(build_instance, fam, ip, id, ipar)
            catch e
                push!(rejected, Dict("problem" => spec.name, "dim" => _kwstr(spec.dims[id]),
                                     "param" => _kwstr(spec.params[ipar]), "error" => _errstr(e)))
                continue
            end
            n = inst.nvar
            npts = max(1, round(Int, spec.npoints(n) * scale))
            rpts = [(:random, x) for x in random_points(inst, npts, fam.name)]
            spts = structural_points(inst, fam.name)
            info[(ip, id, ipar)] = (label = inst.label, nvar = n, nobj = inst.nobj,
                                    lo = inst.lo, hi = inst.hi, n_random = length(rpts),
                                    n_structural = length(spts), is_default = inst.is_default,
                                    problem = spec.name, dim = _kwstr(spec.dims[id]),
                                    param = _kwstr(spec.params[ipar]), df_objectives = inst.df_objs)
            allpts = vcat(spts, rpts)
            B = batch_size(n)
            # cost model of a task, for the progress estimate only: per point and
            # objective, ADf + ADg = 1 and DFf = 4 (DFf was ~80 % in phase 0), times n³
            n3 = Float64(max(n, 1))^3
            wpt = (inst.nobj + 4 * length(inst.df_objs)) * n3
            for chunk in Iterators.partition(allpts, B)
                push!(tasks, (kind = :points, ip = ip, id = id, ipar = ipar, iset = 0,
                              points = collect(chunk), w = length(chunk) * wpt))
            end
            push!(tasks, (kind = :sanity, ip = ip, id = id, ipar = ipar, iset = 0,
                          points = rpts[1:min(20, end)], w = min(20, length(rpts)) * 0.1 * n3))
            for (iset, S) in enumerate(spec.singular)
                # 40 values of t per path and row, one ADf each (½ unit)
                npaths = S.applies(inst) ? sum(xS -> length(S.directions(Float64.(xS), inst)), S.bases(inst); init = 0) : 0
                push!(tasks, (kind = :probe, ip = ip, id = id, ipar = ipar, iset = iset,
                              points = Tuple{Symbol, Vector{Float64}}[],
                              w = 40 * 0.5 * max(npaths, 1) * length(S.rows) * n3))
            end
        end
    end
    # largest problems first, so the dynamic queue ends balanced
    sort!(tasks; by = t -> -info[(t.ip, t.id, t.ipar)].nvar)
    return tasks, info, rejected
end

function _rss_kb(pid)
    f = "/proc/$(pid)/status"
    isfile(f) || return 0
    for l in eachline(f)
        startswith(l, "VmRSS:") && return parse(Int, split(l)[2])
    end
    return 0
end

# ---------------------------------------------------------------------------
# Progress file (retrospective of the phase-1 pilots, decision 2(a)): the run
# log only shows the queue at the end, so `progress.txt` in the output
# directory is rewritten every `progress` seconds while the run lasts.
# ---------------------------------------------------------------------------

Base.@kwdef mutable struct Progress
    path::String
    family::String = "?"
    commit::String = "?"
    nworkers::Int = 0                  # 0 = in-process
    state::String = "starting"
    t_start::Float64 = time()
    t_queue::Float64 = NaN
    ntasks::Int = 0
    wtotal::Float64 = 0.0
    ndone::Int = 0
    wdone::Float64 = 0.0
    # per instance: total and done weight, CPU seconds of done tasks, problem name
    inst_w::Dict{Any, Float64} = Dict{Any, Float64}()
    inst_wdone::Dict{Any, Float64} = Dict{Any, Float64}()
    inst_sec::Dict{Any, Float64} = Dict{Any, Float64}()
    inst_problem::Dict{Any, String} = Dict{Any, String}()
    fails::Dict{String, Int} = Dict{String, Int}()
    errors::Int = 0
    exceed::Dict{String, Int} = Dict("e_exata" => 0, "e_grad" => 0, "e_df" => 0, "e_64" => 0,
                                     "convexity" => 0)
    master::Int = getpid()
    pids::Vector{Int} = Int[]
    peak::Dict{Int, Int} = Dict{Int, Int}()
    rss_limit_gb::Real = 0
    killed::Vector{String} = String[]
    verdict::String = ""
end

_hms(s) = isfinite(s) ? @sprintf("%02d:%02d:%02d", floor(Int, s / 3600), floor(Int, s / 60) % 60, floor(Int, s) % 60) : "unknown"
_stamp(t) = Libc.strftime("%Y-%m-%dT%H:%M:%S", t)      # local time

"""
Count, for the progress file, the failures carried by one task result: failure
kinds, task errors, and points above the thresholds (the verdict itself is
computed at the end from the aggregated maxima).
"""
function progress_update!(p::Progress, r, t)
    p.ndone += 1
    p.wdone += t.w
    key = (t.ip, t.id, t.ipar)
    p.inst_wdone[key] = get(p.inst_wdone, key, 0.0) + t.w
    p.inst_sec[key] = get(p.inst_sec, key, 0.0) + r.seconds
    if r.kind === :error
        p.errors += 1
        return p
    end
    for (k, _) in r.fails
        p.fails[string(k)] = get(p.fails, string(k), 0) + 1
    end
    if r.kind === :points
        for m in r.metrics
            p.exceed["e_exata"] += count(>(TH_EXACT), get(m, :e_exata, Float64[]))
            p.exceed["e_grad"] += count(>(TH_EXACT), get(m, :e_grad, Float64[]))
            p.exceed["e_df"] += count(>(TH_DF), get(m, :e_df, Float64[]))
            p.exceed["e_64"] += count(>(TH_64), get(m, :e_64, Float64[]))
            p.exceed["convexity"] += count(<(-1e-10), get(m, :mineig, Float64[]))
        end
    end
    return p
end

# Remaining CPU seconds: the weight left in each instance times the CPU seconds
# per unit of weight measured on its done tasks (else on the done tasks of the
# same problem, else on all done tasks). The cost model gives the shape (n³,
# objectives, DFf sample); the measured rate absorbs what it misses (the cost
# of fᵢ, compilation).
function _remaining_cpu(p::Progress)
    wd = sum(values(p.inst_wdone); init = 0.0)
    wd > 0 || return NaN
    global_rate = sum(values(p.inst_sec); init = 0.0) / wd
    prob_w, prob_s = Dict{String, Float64}(), Dict{String, Float64}()
    for (k, w) in p.inst_wdone
        pr = p.inst_problem[k]
        prob_w[pr] = get(prob_w, pr, 0.0) + w
        prob_s[pr] = get(prob_s, pr, 0.0) + p.inst_sec[k]
    end
    rem = 0.0
    for (k, W) in p.inst_w
        w = get(p.inst_wdone, k, 0.0)
        left = W - w
        left > 0 || continue
        pr = p.inst_problem[k]
        rate = w > 0 ? p.inst_sec[k] / w : get(prob_w, pr, 0.0) > 0 ? prob_s[pr] / prob_w[pr] : global_rate
        rem += left * rate
    end
    return rem
end

function write_progress(p::Progress)
    t = time()
    io = IOBuffer()
    println(io, "# Hessian battery progress (rewritten periodically; see README)")
    println(io, "state: ", p.state, isempty(p.verdict) ? "" : " ($(p.verdict))")
    println(io, "family: ", p.family, "  commit: ", p.commit, "  workers: ", p.nworkers)
    println(io, "updated: ", _stamp(t), "  started: ", _stamp(p.t_start))
    elapsed = t - p.t_start
    if p.ntasks > 0
        fw = p.wtotal > 0 ? p.wdone / p.wtotal : 0.0
        ft = p.ndone / p.ntasks
        q = t - p.t_queue
        println(io, @sprintf("tasks: %d/%d (%.1f %%); work by the cost model: %.1f %%", p.ndone, p.ntasks, 100ft, 100fw))
        println(io, "elapsed: ", _hms(elapsed), "  (queue ", _hms(q), ")")
        if p.state == "running" && p.ndone > 0
            eta = _remaining_cpu(p) / max(p.nworkers, 1)
            println(io, "eta (measured rate per instance): ", _hms(eta), "  -> finish ~ ", _stamp(t + eta))
            eta = q * (1 / ft - 1)
            println(io, "eta (task count): ", _hms(eta), "  -> finish ~ ", _stamp(t + eta))
        end
    else
        println(io, "elapsed: ", _hms(elapsed))
    end
    peak = isempty(p.peak) ? (0, 0) : findmax(p.peak)
    println(io, "rss peak MiB: ", peak[1] > 0 ? "max $(peak[1] ÷ 1024) (pid $(peak[2]))" :
                isempty(p.peak) ? "not sampled yet" : "not measured (no /proc)",
            "; limit ", round(Int, p.rss_limit_gb * 1024), "; killed: ", isempty(p.killed) ? "none" : join(p.killed, ", "))
    nf = sum(values(p.fails); init = 0) + p.errors + sum(v for (k, v) in p.exceed if k != "convexity")
    if nf == 0 && isempty(p.killed)
        println(io, "failures so far: none")
    else
        println(io, "failures so far:")
        isempty(p.fails) || println(io, "  checks: ", join(["$k=$v" for (k, v) in sort(collect(p.fails))], ", "))
        p.errors > 0 && println(io, "  task errors: ", p.errors)
    end
    println(io, "points above threshold: e_exata>", TH_EXACT, " ", p.exceed["e_exata"], ", e_grad>", TH_EXACT, " ",
            p.exceed["e_grad"], ", e_df>", TH_DF, " ", p.exceed["e_df"], ", e_64>", TH_64, " ", p.exceed["e_64"],
            "; convexity (reported only) ", p.exceed["convexity"])
    println(io, "pids: master ", p.master, isempty(p.pids) ? "" : "; workers " * join(sort(p.pids), ","))
    tmp = p.path * ".tmp"
    write(tmp, String(take!(io)))
    mv(tmp, p.path; force = true)
    return nothing
end

function _safe_write_progress(p)
    try
        write_progress(p)
    catch e
        @warn "progress.txt not written" exception = e
    end
end

"""
    run_battery(; family, out, nworkers, pin, scale, mutant, problems, heap_gb, rss_limit_gb, progress)

Entry point used by `run.jl`. Writes `report.json`, `report.md` and
`summary.toml` to `out`, and `progress.txt` there every `progress` seconds
while it runs.
"""
function run_battery(; family::AbstractString, out::AbstractString, nworkers::Int = 1,
                     pin = nothing, scale = 1.0, mutant = nothing, problems = nothing,
                     heap_gb = 4, rss_limit_gb = 16, julia = Base.julia_cmd().exec[1],
                     progress = 30)
    setprecision(BigFloat, BIG_PREC)
    t_start = time()
    mkpath(out)
    repo = normpath(joinpath(pkgdir(MOP)))
    prog = Progress(path = joinpath(out, "progress.txt"), t_start = t_start,
                    family = splitext(basename(family))[1], commit = _git(repo, "rev-parse", "--short=7", "HEAD"),
                    nworkers = nworkers, rss_limit_gb = rss_limit_gb)
    _safe_write_progress(prog)
    src = joinpath(repo, "src")
    work = joinpath(out, "work")
    ad = make_copy(src, joinpath(work, "ad"), "MultiObjectiveProblemsAD"; real = true)
    mut = isnothing(mutant) ? nothing :
          make_copy(src, joinpath(work, "mut"), "MultiObjectiveProblemsMUT"; mutant = mutant)
    cfg = (family = abspath(family), ad_file = ad.file, mut_file = isnothing(mut) ? nothing : mut.file)

    # workers: one process per physical core, JULIA_NUM_THREADS=1
    proj = dirname(@__DIR__)
    flags = `--project=$proj --heap-size-hint=$(heap_gb)G`
    env = ["JULIA_NUM_THREADS" => "1", "OPENBLAS_NUM_THREADS" => "1", "OMP_NUM_THREADS" => "1"]
    if nworkers > 0
        if isnothing(pin)
            addprocs(nworkers; exeflags = flags, env = env)
        else
            for c in pin[1:nworkers]
                addprocs(1; exename = `taskset -c $c $julia`, exeflags = flags, env = env)
            end
        end
    end
    ws = nworkers > 0 ? workers() : [myid()]
    Distributed.remotecall_eval(Main, ws, :(using HessianBattery))
    winfo = [remotecall_fetch((c) -> Base.invokelatest(HessianBattery.worker_init, c), w, cfg) for w in ws]
    worker_init(cfg)                       # master builds instances to plan the points
    fam = FAMILY[]
    prog.state = "planning"
    _safe_write_progress(prog)
    # the family closures were defined after this method was compiled
    tasks, info, rejected = Base.invokelatest(plan_tasks, fam; scale = scale, problems = problems)
    @info "battery" family = fam.name tasks = length(tasks) instances = length(info) workers = length(ws)

    # RSS watchdog (Linux): peak per worker; a worker above the limit is killed
    peak = Dict{Int, Int}()
    killed = String[]
    done = Ref(false)
    pids = Dict(w.pid => w for w in winfo)
    watchdog = @async while !done[]
        for p in keys(pids)
            r = _rss_kb(p)
            peak[p] = max(get(peak, p, 0), r)
            if r > rss_limit_gb * 1024^2
                push!(killed, "pid $p at $(r ÷ 1024) MiB")
                try run(`kill -9 $p`) catch end
            end
        end
        sleep(10)
    end

    ndone = Ref(0)
    t_queue = time()
    prog.family, prog.state, prog.t_queue = fam.name, "running", t_queue
    prog.ntasks, prog.wtotal = length(tasks), sum(t -> t.w, tasks; init = 0.0)
    for t in tasks
        key = (t.ip, t.id, t.ipar)
        prog.inst_w[key] = get(prog.inst_w, key, 0.0) + t.w
        prog.inst_problem[key] = info[key].problem
    end
    prog.pids = [p for p in keys(pids) if p != getpid()]
    prog.peak, prog.killed = peak, killed
    _safe_write_progress(prog)
    reporter = @async while !done[]
        sleep(progress)
        done[] || _safe_write_progress(prog)
    end
    f = t -> begin
        r = try
            nworkers > 0 ? remotecall_fetch(HessianBattery.run_task, default_worker_pool(), t) : run_task(t)
        catch e
            (key = (t.ip, t.id, t.ipar), kind = :error, error = _errstr(e), seconds = 0.0,
             label = info[(t.ip, t.id, t.ipar)].label, pid = 0, npts = length(t.points))
        end
        ndone[] += 1
        progress_update!(prog, r, t)
        if ndone[] % max(1, length(tasks) ÷ 20) == 0
            @info @sprintf("%d/%d tasks, %.0f s", ndone[], length(tasks), time() - t_queue)
        end
        r
    end
    results = asyncmap(f, tasks; ntasks = length(ws))
    done[] = true
    wall = time() - t_start
    prog.state = "aggregating"
    _safe_write_progress(prog)
    nworkers > 0 && rmprocs(workers())

    meta = Dict{String, Any}(
        "family" => fam.name, "family_file" => cfg.family, "notes" => fam.notes,
        "commit" => _git(repo, "rev-parse", "HEAD"),
        "dirty" => !isempty(_git(repo, "status", "--porcelain", "--untracked-files=no", "--", "src")),
        "host" => gethostname(), "julia" => string(VERSION),
        "cpu" => Sys.cpu_info()[1].model, "cpu_threads" => Sys.CPU_THREADS,
        "workers" => length(ws), "pin" => isnothing(pin) ? nothing : string(pin),
        "scale" => scale, "wall_seconds" => wall, "queue_seconds" => time() - t_queue,
        "started" => string(unix2datetime(t_start)), "mutant" => isnothing(mutant) ? nothing : string(mutant.name),
        "ad_copy" => Dict("module_renames" => ad.n_module_renames,
                          "real_substitutions" => ad.n_real_substitutions,
                          "abstractfloat_remaining" => ad.abstractfloat_remaining,
                          "sha256" => ad.sha256),
        "mutant_copy_sha256" => isnothing(mut) ? nothing : mut.sha256,
        "rss_peak_mib" => Dict(string(k) => v ÷ 1024 for (k, v) in peak),
        "rss_killed" => killed, "heap_size_hint_gb" => heap_gb, "rss_limit_gb" => rss_limit_gb,
        "thresholds" => Dict("exact" => TH_EXACT, "const" => TH_CONST, "df" => TH_DF, "e64" => TH_64,
                             "atol_rel" => ATOL_REL, "big_precision" => BIG_PREC, "df_precision" => DF_PREC),
    )
    rep = aggregate(results, info, rejected, meta)
    write_json(joinpath(out, "report.json"), rep)
    write(joinpath(out, "report.md"), report_md(rep))
    open(joinpath(out, "summary.toml"), "w") do io
        TOML.print(io, Dict("pass" => rep["pass"], "probe_ok" => rep["probe_ok"],
            "flags" => rep["flags"], "structural_failures" => rep["structural_failures"],
            "probe_failures" => rep["probe_failures"], "ulp_overflow_entries" => rep["ulp_overflow_entries"],
            "ad_copy_failures" => rep["ad_copy_failures"], "task_errors" => length(rep["task_errors"]),
            "wall_seconds" => meta["wall_seconds"], "cpu_seconds" => rep["cpu_seconds"],
            "workers" => meta["workers"], "commit" => meta["commit"], "host" => meta["host"],
            "seconds_by_problem" => rep["seconds_by_problem"], "df_sampled" => rep["df_sampled"]))
    end
    rm(work; recursive = true, force = true)
    prog.state, prog.verdict = "finished", rep["pass"] ? "PASS" : "FAIL"
    _safe_write_progress(prog)
    return rep
end

# ---------------------------------------------------------------------------
# Aggregation and report
# ---------------------------------------------------------------------------

_p99(v) = isempty(v) ? NaN : quantile(v, 0.99)
_max(v) = isempty(v) ? NaN : maximum(v)

function aggregate(results, info, rejected, meta)
    inst = Dict{Tuple{Int, Int, Int}, Dict{String, Any}}()
    fails = Dict{String, Vector{String}}()
    failcount = Dict{String, Int}()
    probes = Dict{String, Any}[]
    errors = String[]
    time_by_problem = Dict{String, Float64}()
    ulp_overflow = 0             # Inf entries at S + 1 ulp justified by a true overflow
    for (key, inf) in info
        inst[key] = Dict{String, Any}("label" => inf.label, "problem" => inf.problem, "dim" => inf.dim,
            "param" => inf.param, "nvar" => inf.nvar, "nobj" => inf.nobj,
            "n_random" => inf.n_random, "n_structural" => inf.n_structural,
            "is_default" => inf.is_default, "seconds" => 0.0,
            "df_objectives" => inf.df_objectives, "df_sampled" => length(inf.df_objectives) < inf.nobj,
            "objectives" => [Dict{String, Any}("metrics" => Dict{Symbol, Vector{Float64}}(),
                                               "worst" => Dict{Symbol, Any}(),
                                               "singular_points" => 0, "failed_points" => 0)
                             for _ in 1:inf.nobj])
    end
    addfail(k, msg) = begin
        failcount[k] = get(failcount, k, 0) + 1
        v = get!(fails, k, String[])
        length(v) < 20 && push!(v, msg)
    end
    for r in results
        if r.kind === :error
            push!(errors, "$(r.label): $(r.error)")
            continue
        end
        I = inst[r.key]
        I["seconds"] += r.seconds
        time_by_problem[I["problem"]] = get(time_by_problem, I["problem"], 0.0) + r.seconds
        for (k, m) in r.fails
            addfail(string(k), "$(r.label): $m")
        end
        if r.kind === :points
            for i in 1:r.nobj
                O = I["objectives"][i]
                O["singular_points"] += r.nsing[i]
                O["failed_points"] += r.nfail[i]
                for (k, v) in r.metrics[i]
                    append!(get!(O["metrics"], k, Float64[]), v)
                end
                for (k, w) in r.worst[i]
                    old = get(O["worst"], k, (-Inf, Float64[]))
                    w[1] > old[1] && (O["worst"][k] = w)
                end
            end
        elseif r.kind === :probe
            ulp_overflow += r.ulp_overflow
            for row in r.probe
                row["instance"] = r.label
                push!(probes, row)
            end
        end
    end
    # per-objective summaries and verdicts
    flags = Dict{String, Int}("exact_fail" => 0, "const_band" => 0, "grad_fail" => 0,
                              "grad_const_band" => 0, "df_fail" => 0, "e64_fail" => 0,
                              "grad_incoherent" => 0, "convexity_contradiction" => 0)
    rows = Dict{String, Any}[]
    for key in sort(collect(keys(inst)))
        I = inst[key]
        for (i, O) in enumerate(I["objectives"])
            m = O["metrics"]
            s = Dict{String, Any}("instance" => I["label"], "obj" => i,
                "points" => length(get(m, :e_exata, Float64[])),
                "df_points" => length(get(m, :e_df, Float64[])), "df" => i in I["df_objectives"],
                "singular_points" => O["singular_points"], "failed_points" => O["failed_points"])
            for k in (:e_exata, :e_grad, :e_df, :e_64, :e_32)
                v = get(m, k, Float64[])
                s["max_$(k)"] = _max(v)
                s["p99_$(k)"] = _p99(v)
                w = get(O["worst"], k, nothing)
                s["argmax_$(k)"] = isnothing(w) ? nothing : w[2]
            end
            mev = get(m, :mineig, Float64[])
            s["min_eigenvalue"] = isempty(mev) ? nothing : minimum(mev)
            ee, eg = s["max_e_exata"], s["max_e_grad"]
            ee > TH_CONST && (flags["exact_fail"] += 1)
            TH_EXACT < ee <= TH_CONST && (flags["const_band"] += 1)
            eg > TH_CONST && (flags["grad_fail"] += 1)
            TH_EXACT < eg <= TH_CONST && (flags["grad_const_band"] += 1)
            s["max_e_df"] > TH_DF && (flags["df_fail"] += 1)
            s["max_e_64"] > TH_64 && (flags["e64_fail"] += 1)
            # Hessian/Jacobian incoherence: exact against f but not against the gradient (or vice versa)
            (ee <= TH_EXACT) != (eg <= TH_EXACT) && (flags["grad_incoherent"] += 1)
            if !isempty(mev) && minimum(mev) < -1e-10
                flags["convexity_contradiction"] += 1
            end
            push!(rows, s)
        end
    end
    probe_ok = !any(k -> startswith(k, "probe"), keys(failcount))
    probe_fails = Dict(k => v for (k, v) in failcount if startswith(k, "probe"))
    structural = Dict(k => v for (k, v) in failcount if !startswith(k, "probe") && !startswith(k, "ad_"))
    ad_fails = Dict(k => v for (k, v) in failcount if startswith(k, "ad_"))
    pass = all(v == 0 for (k, v) in flags if k != "convexity_contradiction") &&
           isempty(structural) && isempty(ad_fails) && probe_ok && isempty(errors) &&
           isempty(meta["rss_killed"])
    instances = [Dict{String, Any}(k => v for (k, v) in I if k != "objectives") for I in values(inst)]
    sort!(instances; by = d -> d["label"])
    # nobj > 10: objectives checked against DFf, and those that actually got an e_df
    df_sampled = Dict{String, Any}()
    for I in instances
        I["df_sampled"] || continue
        got = [s["obj"] for s in rows if s["instance"] == I["label"] && s["df_points"] > 0]
        df_sampled[I["label"]] = Dict("nobj" => I["nobj"], "objectives" => I["df_objectives"],
                                      "with_e_df" => sort(got))
    end
    return Dict{String, Any}("meta" => meta, "pass" => pass, "flags" => flags,
        "structural_failures" => structural, "ad_copy_failures" => ad_fails,
        "probe_failures" => probe_fails, "ulp_overflow_entries" => ulp_overflow,
        "df_sampled" => df_sampled,
        "failure_examples" => fails, "probe_ok" => probe_ok, "probe" => probes,
        "task_errors" => errors, "rejected_configurations" => rejected,
        "instances" => instances, "objectives" => rows,
        "seconds_by_problem" => time_by_problem,
        "cpu_seconds" => sum(values(time_by_problem); init = 0.0))
end

_fmt(x::Nothing) = "—"
_fmt(x::AbstractFloat) = isnan(x) ? "—" : @sprintf("%.1e", x)
_fmt(x) = string(x)

function report_md(rep)
    m = rep["meta"]
    io = IOBuffer()
    println(io, "# Hessian battery — $(m["family"])\n")
    println(io, "- Verdict: **$(rep["pass"] ? "PASS" : "FAIL")**")
    println(io, "- Commit: `$(m["commit"])`$(m["dirty"] ? " (src/ dirty)" : "")",
            isnothing(m["mutant"]) ? "" : "; mutant `$(m["mutant"])`")
    println(io, "- Host: $(m["host"]) ($(m["cpu"]), $(m["cpu_threads"]) threads); Julia $(m["julia"])")
    println(io, @sprintf("- Workers: %d (pin %s); wall %.1f s; CPU in tasks %.1f s; scale %s",
                         m["workers"], something(m["pin"], "none"), m["wall_seconds"], rep["cpu_seconds"], m["scale"]))
    a = m["ad_copy"]
    println(io, "- AD copy: $(a["real_substitutions"]) `T <: AbstractFloat` → `T <: Real`, ",
            "$(a["module_renames"]) module renames, $(a["abstractfloat_remaining"]) `AbstractFloat` left; sha256 `$(a["sha256"])`")
    println(io, "- RSS peak (MiB) by pid: $(m["rss_peak_mib"]); killed: $(isempty(m["rss_killed"]) ? "none" : m["rss_killed"])")
    println(io, "- Thresholds: e_exata/e_grad ≤ $(TH_EXACT) exact, ≤ $(TH_CONST) constant; e_df ≤ $(TH_DF); e_64 ≤ $(TH_64)\n")
    println(io, "## Flags\n")
    for (k, v) in sort(collect(rep["flags"])); println(io, "- $k: $v"); end
    println(io, "\n## Structural failures\n")
    isempty(rep["structural_failures"]) && println(io, "None.")
    for (k, v) in sort(collect(rep["structural_failures"]))
        println(io, "- `$k`: $v")
        for e in first(rep["failure_examples"][k], 3); println(io, "  - $(first(e, 400))"); end
    end
    println(io, "\n## AD copy failures\n")
    isempty(rep["ad_copy_failures"]) && println(io, "None.")
    for (k, v) in sort(collect(rep["ad_copy_failures"]))
        println(io, "- `$k`: $v")
        for e in first(rep["failure_examples"][k], 3); println(io, "  - $(first(e, 400))"); end
    end
    isempty(rep["task_errors"]) || println(io, "\n## Task errors\n\n", join(["- " * e for e in rep["task_errors"]], "\n"))
    println(io, "\n## Metrics (max / p99 over regular points)\n")
    println(io, "| Instance | obj | pts | sing. | e_exata | e_grad | e_df | e_64 | e_32 (max) | min eig |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in rep["objectives"]
        pr(k) = "$(_fmt(s["max_$k"])) / $(_fmt(s["p99_$k"]))"
        println(io, "| $(s["instance"]) | $(s["obj"]) | $(s["points"]) | $(s["singular_points"]) | ",
                "$(pr("e_exata")) | $(pr("e_grad")) | $(pr("e_df")) | $(pr("e_64")) | $(_fmt(s["max_e_32"])) | $(_fmt(s["min_eigenvalue"])) |")
    end
    println(io, "\n## Singular-set probe\n")
    if isempty(rep["probe"])
        println(io, "No singular set declared.")
    else
        println(io, "| Instance | set | obj | xS | d | rate | ‖H‖ at t=1e-1, 1e-10, 1e-40 | max e_exata | thrown at S (64/big) | predicted | S+ulp ok (Inf by overflow) |")
        println(io, "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for p in rep["probe"]
            nH = p["normH"]
            println(io, "| $(p["instance"]) | $(p["set"]) | $(p["obj"]) | $(p["xS"]) | $(p["d"]) | ",
                    @sprintf("%.3f", p["rate"]), " | $(_fmt(nH[1])), $(_fmt(nH[10])), $(_fmt(nH[40])) | ",
                    "$(_fmt(p["max_e_exata"])) | $(p["thrown_at_S_64"])/$(p["thrown_at_S_big"]) | $(p["predicted"]) | ",
                    "$(p["ulp_ok"]) ($(p["ulp_overflow_entries"])) |")
        end
        println(io, "\nS + 1 ulp (`Float64`): no exception and no `NaN`; `±Inf` only in entries whose `BigFloat` value ",
                "exceeds `floatmax(Float64)` in magnitude, with the same sign (true overflow; ",
                "$(rep["ulp_overflow_entries"]) such entries).")
        if rep["probe_ok"]
            println(io, "\nProbe failures: none.")
        else
            println(io, "\nProbe failures:\n")
            for (k, v) in sort(collect(rep["probe_failures"]))
                println(io, "- `$k`: $v")
                for e in first(rep["failure_examples"][k], 3); println(io, "  - $(first(e, 400))"); end
            end
        end
    end
    println(io, "\n## Instances\n")
    println(io, "| Instance | nvar | nobj | random | structural | default | DFf objectives | CPU s |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- | --- |")
    for I in rep["instances"]
        dfo = I["df_sampled"] ? join(I["df_objectives"], ", ") : "all"
        println(io, "| $(I["label"]) | $(I["nvar"]) | $(I["nobj"]) | $(I["n_random"]) | $(I["n_structural"]) | $(I["is_default"]) | ",
                "$dfo | ", @sprintf("%.1f", I["seconds"]), " |")
    end
    println(io, "\nWith nobj > $(DF_SAMPLE_ABOVE), `DFf` (hence `e_df`) only on objectives 1, ⌈m/2⌉, m and ",
            "$(DF_SAMPLE_EXTRA) more drawn by the seed (column above; `—` in the metrics table); `Hbig`, `ADf`, `ADg` ",
            "and the structural checks on every objective.")
    if !isempty(rep["rejected_configurations"])
        println(io, "\nRejected by the constructor (not failures):\n")
        for r in rep["rejected_configurations"]
            println(io, "- $(r["problem"]) $(r["dim"]) $(r["param"]): $(first(r["error"], 160))")
        end
    end
    println(io, "\nConvexity check: minimum sampled eigenvalue of `Hbig` for objectives marked ",
            "`:strictly_convex` in `META` (default instance); a negative value contradicts the metadata ",
            "(reported only, $(rep["flags"]["convexity_contradiction"]) contradictions).")
    println(io, "\n`e_32` compares `H32` at `Float32.(x)` with `Hbig` at the same rounded point.")
    return String(take!(io))
end

# Minimal JSON writer (no dependency)
_json(io, x::Nothing) = print(io, "null")
_json(io, x::Bool) = print(io, x ? "true" : "false")
_json(io, x::Integer) = print(io, x)
_json(io, x::AbstractFloat) = isfinite(x) ? print(io, repr(Float64(x))) : print(io, "\"", x, "\"")
_json(io, x::Symbol) = _json(io, string(x))
function _json(io, s::AbstractString)
    print(io, '"')
    for c in s
        c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") :
        c == '\n' ? print(io, "\\n") : c < ' ' ? print(io, "\\u", string(UInt16(c); base = 16, pad = 4)) : print(io, c)
    end
    print(io, '"')
end
function _json(io, v::Union{AbstractVector, Tuple})
    print(io, '[')
    for (k, x) in enumerate(v); k > 1 && print(io, ','); _json(io, x); end
    print(io, ']')
end
function _json(io, d::AbstractDict)
    print(io, '{')
    for (k, (key, x)) in enumerate(sort(collect(d); by = p -> string(p[1])))
        k > 1 && print(io, ',')
        _json(io, string(key)); print(io, ':'); _json(io, x)
    end
    print(io, '}')
end
_json(io, x::NamedTuple) = _json(io, Dict(string(k) => v for (k, v) in pairs(x)))
_json(io, x) = _json(io, string(x))
write_json(path, x) = open(io -> (_json(io, x); println(io)), path, "w")

end # module
