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
| `DFf` | central-difference Hessian of `fᵢ` (`FiniteDiff`, `Val(:hcentral)`) in `BigFloat` (512 bits); with `nobj > 10`, only on a sample of objectives (below) |

Metrics, with `rel(A, B) = ‖A − B‖ / max(‖B‖, 1e−8)`:

| Metric | Threshold |
| --- | --- |
| `e_exata = rel(Hbig, ADf)` | ≤ 1e−40 exact; (1e−40, 1e−12] constant written differently from `f`; > 1e−12 error |
| `e_grad = rel(Hbig, ADg)` | same bands; a different band from `e_exata` means Hessian and Jacobian disagree |
| `e_df = rel(Hbig, DFf)` | ≤ 1e−30 |
| `e_64 = rel(H64, ADf)` | ≤ 1e−10 (the CI tolerance) |
| `e_32` | reported only: `H32` at `Float32.(x)` against `Hbig` at the same rounded point |

`rel` amplifies near zeros of H: when `‖ADf‖` is small (but above the floor
1e−8), the rounding of `H64` is divided by it, so `e_64` grows although every
entry is accurate in absolute terms. MGH26 (3.3e−13 at a zero of the scalar
Hessian, n = 1) and ZDT6 (near a zero of `sin`) show this. A high `e_64` there
is not an error when `e_exata` is small (≤ 1e−40): explain it in the family
note, as for a large argument (MOP5) or cancellation.

Structural checks: exact symmetry (`Float64`, `BigFloat`); every entry written
(buffers pre-filled with `NaN` and with zero); output type equal to the input
type; no `NaN`, `Inf` or exception at regular points; every one found lies in
a declared singular set. Points: uniform in `recommended_bounds` (fixed seed),
centre, vertices, points on every face, family special points. Dimensions:
every one allowed by the `AbstractDimensionSpec` in
`{2, 3, 4, 5, 10, 20, 30, 50, 100}` plus the default.

Singular sets declared by a family are probed: rows that throw `DomainError`
exactly at `S` (only the declared ones); one ulp away (`Float64`), no
exception, no `NaN`, and `±Inf` only in entries whose `BigFloat` value exceeds
`floatmax(Float64)` in magnitude, with the same sign (a true overflow, as
`x₁^(-3/2)` at `x₁ = nextfloat(0.0)` in ZDT; an `Inf` where the `BigFloat` value
is representable fails); and `‖Hbig(xS + t d)‖` with `e_exata` for
`t = 10⁻¹ … 10⁻⁴⁰`, with the fitted exponent of `t`. The minimum sampled eigenvalue of objectives marked
`:strictly_convex` in `META` is reported (never enforced).

**Many objectives.** `DFf` makes O(n²) evaluations of `fᵢ` in 512 bits and
dominated the pilots' cost (with `nobj ∝ n`, an instance grows as ~n⁴). With
`nobj = m > 10`, `DFf` (hence `e_df`) runs only on objectives 1, ⌈m/2⌉, m and
2 more, distinct, drawn by an FNV hash of `<family>|<instance>` (deterministic,
stable across Julia versions); `Hbig`, `ADf`, `ADg` and every structural check
still run on all objectives. The report lists the sampled objectives of each
instance (column "DFf objectives"; `summary.toml`, `df_sampled`). To
extrapolate a budget: per point, `m·(ADf + ADg) + min(m, 5)·DFf` when `m > 10`
(costs per objective from `timing.jl` or a `--scale 0.01` run).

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
| `mutants.jl`, `validate.jl` | validation of the battery: clean runs, mutants, S + 1 ulp and `DFf` sample checks |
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
`--scale S` (random points × S), `--problems A,B`, `--out DIR` (absolute
path), `--heap GB` (`--heap-size-hint` per worker), `--rss-limit GB` (a worker
above it is killed and the run fails), `--progress S` (seconds between
rewrites of `progress.txt`, default 30), `--mutant NAME` (validation only).
Work is cut into tasks (instance × batch of points, AD sanity, probe) served
by a dynamic queue. Outputs: `report.json`, `report.md` and `summary.toml` in
`results/<FAM>/<commit7>/`.

**Progress.** While the run lasts, `progress.txt` in the output directory is
rewritten every `--progress` seconds: state (`starting`, `planning`,
`running`, `aggregating`, `finished` with the verdict), tasks done and total,
elapsed time, two estimates of the end, peak RSS, failures so far (check
failures by kind, task errors, points above each threshold) and the pids. The
first estimate takes the work left in each instance, by a cost model (points ×
(objectives + 4 × objectives with `DFf`) × n³), times the CPU seconds per unit
measured on the instance's done tasks (else on its problem's, else on all),
divided by the workers; the second, by task count, is cruder (the queue starts
with the largest instances). Early on, a problem without done tasks borrows the
rate of others, so the first estimate can be far off when the cost of `fᵢ`
differs between problems (ZDT4's cosines against ZDT1's sums: 2 min estimated
after 36 s, 40 min real, locally); it holds once every problem has done tasks.
Both include compilation in the first tasks. `validate.jl` writes its own `progress.txt` (runs done) in its output
root; each run has its own in its subdirectory.

## Remote run

`remote/run_remote.sh <commit> <FAM|validate> <ROOT> [options]` runs on the
remote machine: it clones the package into `ROOT/pkg` (unless already there),
keeps the depot in `ROOT/depot`, pins one worker per physical core (`CPUS`
overrides, e.g. `CPUS=0,1,2` for 3 workers) and writes:

- `ROOT/pid`: its own pid; `kill $(cat ROOT/pid)` stops the run (the script
  sends TERM to the Julia master and to all its descendants, KILL after 30 s).
  While that pid is alive, a second `run_remote.sh` on the same ROOT refuses
  to start;
- `ROOT/done`: the exit code, written at the end, also on failure or stop
  (0: the run finished; the verdict is in the report; 143: stopped);
- `ROOT/provenance.txt` (commit, host, Julia, CPUs, start and end) and the
  outputs in `ROOT/results/<FAM>/` (validation: `ROOT/results/validation/`).

Recipe (`J`: the jump host; `H`: the machine; `R`: the absolute ROOT, e.g.
`/dev/shm/hess-<FAM>-<commit7>`). Clone in one `ssh` call and launch in
another, with `ssh -n` (no stdin) and `setsid nohup` (without `setsid` the
command does not start once the `ssh` session closes). Launch with nothing
chained before the `&` (`cd R && setsid … &` backgrounds a subshell that keeps
the `ssh` channel open, so `ssh` hangs), and never repeat a launch whose `ssh`
failed or hung: read `R/pid` and `R/run.log` first.

```bash
ssh -n -J J H "git clone -q https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl.git R/pkg && git -C R/pkg checkout -q --detach <commit>"
ssh -n -J J H "setsid nohup bash R/pkg/dev/hessian-battery/remote/run_remote.sh <commit> <FAM> R > R/run.log 2>&1 < /dev/null & disown"
ssh -n -J J H "cat R/results/<FAM>/progress.txt"          # follow (every few minutes)
ssh -n -J J H "test -f R/done && cat R/done || echo running"   # wait for done
ssh -n -J J H 'kill $(cat R/pid)'                          # stop, if needed; then wait for done
```

Never use `pkill -f`/`pgrep -f` with a pattern: it matches the `ssh`/`bash`
command that carries it (and other agents may run `julia` under the same
account). Bring files back with `ssh … "base64 -w0 <file>" > local.b64`, decode
and compare `sha256sum` (`scp -J` hangs on Windows). If `ssh -J` drops during
the key exchange, retry after 30 s.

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
