# Hessian battery

Heavy verification of the registered analytical objective Hessians. It runs
outside `Pkg.test()`, CI and the package module, normally on a remote machine,
and has its own environment (`Project.toml`; the package enters through
`[sources]`, so Julia ≥ 1.11).

## What it checks

At every point `x` (sampled in `Float64`, so `BigFloat.(x)` is exact), for each
objective `fᵢ`:

| Oracle | Computation |
| --- | --- |
| `H64`, `H32` | analytical Hessian in `Float64` / `Float32` |
| `Hbig` | analytical Hessian in `BigFloat` (256 bits), from the package |
| `ADf` | `ForwardDiff.hessian(fᵢ)` on a generated copy of `src/`, in `BigFloat` |
| `ADg` | `ForwardDiff.jacobian` of the analytical gradient on that copy, in `BigFloat` |
| `DFf` | central-difference Hessian of `fᵢ` (`FiniteDiff`, `Val(:hcentral)`) in `BigFloat` (512 bits) |

Metrics, with `rel(A, B) = ‖A − B‖ / max(‖B‖, 1e−8)`:

| Metric | Threshold |
| --- | --- |
| `e_exata = rel(Hbig, ADf)` | ≤ 1e−40 exact; (1e−40, 1e−12] constant written differently from `f`; > 1e−12 error |
| `e_grad = rel(Hbig, ADg)` | same bands; a different band from `e_exata` means Hessian and Jacobian disagree |
| `e_df = rel(Hbig, DFf)` | ≤ 1e−30 |
| `e_64 = rel(H64, ADf)` | ≤ 1e−10 (the CI tolerance) |
| `e_32` | reported only: `H32` at `Float32.(x)` against `Hbig` at the same rounded point |

Structural checks: exact symmetry (`Float64`, `BigFloat`); every entry written
(buffers pre-filled with `NaN` and with zero); output type equal to the input
type; no `NaN`, `Inf` or exception at regular points; every one found lies in
a declared singular set. Points: uniform in `recommended_bounds` (fixed seed),
centre, vertices, points on every face, family special points. Dimensions:
every one allowed by the `AbstractDimensionSpec` in
`{2, 3, 4, 5, 10, 20, 30, 50, 100}` plus the default.

Singular sets declared by a family are probed: rows that throw `DomainError`
exactly at `S` (only the declared ones), finiteness one ulp away, and
`‖Hbig(xS + t d)‖` with `e_exata` for `t = 10⁻¹ … 10⁻⁴⁰`, with the fitted
exponent of `t`. The minimum sampled eigenvalue of objectives marked
`:strictly_convex` in `META` is reported (never enforced).

The AD copy is regenerated at every run: `src/` copied, the module renamed
(`MultiObjectiveProblemsAD`), and `T <: AbstractFloat` replaced by
`T <: Real` in one scripted pass, with no manual edits. `eval_f` and the
Jacobian of the copy must equal the package's bit for bit in `Float64`. The
report records the number of substitutions and the sha256 of the copy.

## Files

| Path | Role |
| --- | --- |
| `src/HessianBattery.jl` | the battery (one tool for every family) |
| `run.jl` | entry point for one family |
| `families/<FAM>.jl` | family configuration, written by the family agent |
| `families/SELFTEST.jl` | synthetic problem with a singular set (self-test) |
| `mutants.jl`, `validate.jl` | validation of the battery against mutants |
| `timing.jl` | oracle cost per point as a function of `n` (budget extrapolation) |
| `remote/run_remote.sh` | remote recipe (clone, depot in the tree, one worker per core) |
| `results/` | reports (git-ignored) |

## Running

```bash
julia --project=dev/hessian-battery -e 'using Pkg; Pkg.instantiate()'
julia --project=dev/hessian-battery dev/hessian-battery/run.jl AP --workers 4
julia --project=dev/hessian-battery dev/hessian-battery/validate.jl --workers 4
```

Options of `run.jl`: `--workers N`, `--pin 0-11` (Linux, `taskset`),
`--scale S` (random points × S), `--problems A,B`, `--out DIR`, `--heap GB`
(`--heap-size-hint` per worker), `--rss-limit GB` (a worker above it is
killed and the run fails), `--mutant NAME` (validation only). Work is cut into
tasks (instance × batch of points, AD sanity, probe) served by a dynamic queue.
Outputs: `report.json`, `report.md` and `summary.toml` in `results/<FAM>/<commit7>/`.

Remotely, on the machine:

```bash
bash run_remote.sh <commit> <FAM|validate> /dev/shm/hess-<FAM>-<commit7>
```

## Family configuration

A family file evaluates to a `Family`:

```julia
Family(name = "ZDT", problems = [
    ProblemSpec(name = "ZDT1",
        special_points = inst -> [...],             # zeros of factors in the box
        singular = [SingularSet(name = "x1=0", rows = [2],
            contains = (x, inst) -> iszero(x[1]),
            bases = inst -> [...], directions = (xS, inst) -> [...])]),
])
```

`ProblemSpec` also takes `dims` (default from the dimension spec), `params`
(parameter keyword sets, default first), `build` and `npoints(n)` (default
10⁴ if `n ≤ 3`, 10³ if `n ≤ 10`, 10² otherwise). Changes to the battery itself
go back to the researcher for approval.
