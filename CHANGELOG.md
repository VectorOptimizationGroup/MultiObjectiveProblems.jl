# Changelog

Notable user-visible changes to MultiObjectiveProblems.jl are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and releases follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- SLC family (`src/problems/slc2010.jl`), from Examples 1 and 2 of Schütze,
  Lara, and Coello Coello, technical report TR-OS-2010-01 (2010):
  - `SLC2(; nvar = 10)`: two objectives, `nvar >= 2`, no registered bounds;
    `recommended_bounds` returns `[-100, 100]^nvar`. Analytical Jacobian and
    objective Hessians; both objectives `:strictly_convex`, so it is also
    returned by `filter_problems` with `any_strictly_convex = true` or
    `all_strictly_convex = true` (counts below, before `SLC2`).
  - `SLC1(; lambda = 0.85)`: the objectives of `SLCDT1`, no registered bounds;
    `recommended_bounds` returns `[-5, 5]^2`.
- `MMR5(; nvar = 100)`, Test 5 of Miglierina, Molho, and Recchioni (2008): the
  objectives of `QV1` in the box `[-5, 5]^nvar`. The catalog now has 76
  problems.
- `get_problem(name; kwargs...)` constructs a problem from its catalog name,
  passing `kwargs` to the constructor. For an unknown name, the error suggests
  similar catalog names: `"LTDZ"` suggests `"LTDZ1"`.
- `ProblemMeta` has a field `same_as`: the name of another catalog problem with
  the same default instance, or `nothing`. `MMR2` is marked as the same problem
  as `MOP6`; both were already in the catalog.
- `filter_problems(unique = true)` returns repeated problems under one name.

### Changed

- `AP1`, `AP2`, `AP3` and `AP4` no longer register variable bounds: the source
  states the four problems without bounds. `prob.bounds` is now `nothing` and
  `has_bounds` is `false`; `recommended_bounds` returns the former boxes
  (`[-10, 10]^n` for `AP1` and `AP4`, `[-100, 100]^n` for `AP2` and `AP3`).
  `filter_problems(has_bounds = false)` now also returns these four problems.
- `recommended_bounds(prob)` applies a recommended working box to every
  variable of `prob`, so it also works at non-default dimensions. Results for
  the existing problems are unchanged.
- `SLCDT2` is built by a construction shared with `SLC2`; its values,
  Jacobian and Hessians are unchanged, bit for bit.
- Strict-convexity metadata now follows a stated definition, written in the
  docstring of `ProblemMeta`: an objective is marked `:strictly_convex` when it
  is strictly convex, in the mathematical sense, on the registered box of the
  default instance, or on the whole space when no bounds are registered. The
  mark does not imply a positive definite Hessian. Marks corrected:
  - `AP1`, `AP3`, `AP4`: the first objective, a sum of fourth powers, is now
    `:strictly_convex`.
  - `SLCDT2`: all three objectives are now `:strictly_convex`.
  - `AAS1`, `AAS2`: both objectives are now `:strictly_convex`; the metadata
    was unavailable (`nothing`).

  `filter_problems(any_strictly_convex = true)` now also returns `AAS1`,
  `AAS2`, `AP3` and `SLCDT2` (28 problems, was 24), and
  `filter_problems(all_strictly_convex = true)` also returns `AAS1`, `AAS2`,
  `AP1`, `AP4` and `SLCDT2` (17, was 12). With `any_strictly_convex = false`,
  `AP3` and `SLCDT2` are no longer returned; with `all_strictly_convex = false`,
  `AP1`, `AP4` and `SLCDT2` are no longer returned. Every problem now has
  strict-convexity metadata.

## [0.1.2] - 2026-12-13

### Added

- Analytical objective Hessians for every problem in the catalog except `AAS1`
  and `AAS2` (66 new problems; 71 of 73 now register one), so
  `filter_problems(has_hessian = false)` returns only `AAS1` and `AAS2`. Each
  was checked against `BigFloat` finite differences and automatic
  differentiation. Where a second derivative diverges, the Hessian row throws a
  `DomainError`:
  - `ZDT1`, `ZDT3`, `ZDT4`: row 2 at `x[1] == 0`; `ZDT6`: row 2 where
    `x[2:end]` sums to zero.
  - `DGO2`: row 2 at `abs(x[1]) == 9`.
  - `FA1`: rows 2 and 3 at `x[1] == 0`.
  - `JOS4`: row 2 at `x[1] == 0`.
  - `LE1`: row 1 at `x == [0, 0]`, row 2 at `x == [0.5, 0.5]`.
  - `QV1`: row 1 at `x == zeros(nvar)`, row 2 at `x == fill(1.5, nvar)`.
  - `DTLZ4` with `alpha < 2`: a row at `x[a] == 0` where the second derivative
    of its factor in `x[a]` diverges (see the family page).

### Changed

- `DGO2`: the second Jacobian row throws a `DomainError` at `abs(x[1]) == 9`,
  the bounds, where the derivative of the second objective diverges; it
  returned `Inf` or `-Inf`. It also throws for `abs(x[1]) > 9`, where the
  objective already throws, and for `x[1] = NaN`, where it returned `NaN`. It
  now computes `81 - x[1]^2` as `(9 - x[1]) * (9 + x[1])`, which removes a
  cancellation near the bounds (6 % at `prevfloat(9.0)`); elsewhere it changes
  only by rounding. Objective values and the first row are unchanged.
- `DTLZ4`: at `x[a] == 0` with `alpha < 1`, the Jacobian returned `NaN` or
  `Inf`. A row now throws a `DomainError` where its derivative diverges
  (`alpha < 1/2` for cosine factors, `alpha < 1` for sine factors) and returns
  the finite one-sided limit otherwise. Objective values and the Jacobian at
  `x[a] > 0` are unchanged.

### Fixed

- `ZDT1`, `ZDT3`, `ZDT4`: the second Jacobian row returned `-Inf` for subnormal
  `x[1] > 0`, and `ZDT6` returned `Inf` when `x[2:end]` had a subnormal sum,
  where the true derivatives are finite; other results change only by rounding.
- `DD1`: in `BigFloat`, the gradient and Hessian of the second objective
  differed from the implemented objective by about 6e-17 (relative), because
  their constants were rounded separately; they are now exact. `Float32` and
  `Float64` results are unchanged.
- `TKLY1`: the Jacobian of the second objective wrote the constants `2/0.004`
  and `2*0.8/0.4` as `500` and `4`; in `BigFloat` the first differs from the
  objective by about `2e-17`. Results in `Float64` are unchanged; in `Float32`
  they change by about one ulp.
- `MMR1`: the Jacobian of the second objective wrote `2*0.8/0.4^2` and
  `2/0.04^2` as `10` and `1250`, which differ from the objective in the last
  bits in `BigFloat`. Results in `Float64` and `Float32` are unchanged.
- `FA1`: the objectives and the Jacobian computed `1 - exp(-4x[1])`, which
  cancels for small `x[1]`: below about `1e-17` (in `Float64`) the objectives
  were flat and rows 2 and 3 of the Jacobian returned `-Inf` where the true
  derivatives are finite. They now use `-expm1(-4x[1])`, and the Jacobian of
  the third objective writes its constants from the exponent `0.1` as the
  objective does (`0.9` and `0.4` differed from it in `BigFloat`). Elsewhere
  results change only by rounding.
- `LE1`: the Jacobian formed `y[1]^2 + y[2]^2`, which underflows next to the
  singular points (`(0, 0)` for the first objective, `(0.5, 0.5)` for the
  second) and gave `Inf` or `NaN` where the true derivatives are finite (for
  example at `[1e-170, 0]`). It now scales `y` by its largest component, as the
  Hessian does; elsewhere results change only by rounding.
- `QV1`: the objectives and the Jacobian computed
  `y^2 - 10 cos(2 pi y) + 10`, which cancels near the minimizers: in `Float64`
  the objective was exactly zero for `maximum(abs, y) < 1.7e-9` and the
  Jacobian returned `Inf` and `NaN` there (for example at `[1e-9, 0]`), where
  the true values are finite. Both now write `10 - 10 cos(2 pi y)` as
  `20 pi^2 y^2 sinc(y)^2` and scale `y` by its largest component, as the
  Hessian does; elsewhere results change only by rounding.
- `DTLZ2`, `DTLZ3`, `DTLZ4`: the Jacobian computed `-pi / 2` as `(-pi) / T(2)`,
  where `-pi` is a `Float64`, so in `BigFloat` (and `Float32`) the factor
  differed from the `pi / 2` of the objectives by about `1e-17` (relative). It
  is now `-(pi / T(2))`. Results in `Float64` are unchanged.

## [0.1.1] - 2026-11-17

### Added

- Analytical Jacobians for `AAS1` and `AAS2`, so every problem in the catalog
  now registers one; `filter_problems(has_jacobian = true)` includes both.

### Changed

- Installation instructions use the registered package,
  `Pkg.add("MultiObjectiveProblems")`; installing from GitHub is documented as
  the development version.

### Fixed

- `DTLZ1` Jacobian: `NaN` on the box faces `x[m-i+1] = 1`.

## [0.1.0] - 2026-10-12

### Added

- A curated catalog of 73 multiobjective benchmark problems with consistent
  allocating and in-place evaluation APIs.
- Registered analytical Jacobians, selected analytical Hessians, constraint
  evaluation, dimension metadata, catalog filters, and recommended finite
  working boxes.
- Source-traceable family documentation and executable examples.
- Exported problem type `MultiObjectiveProblem`, returned by every benchmark
  constructor, and metadata type `ProblemMeta`.

[Unreleased]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/releases/tag/v0.1.0
