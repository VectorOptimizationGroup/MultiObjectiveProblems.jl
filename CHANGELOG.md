# Changelog

Notable user-visible changes to MultiObjectiveProblems.jl are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and releases follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Analytical objective Hessians for `MGH9`, `MGH16`, `MGH26` and `MGH33`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `ZDT1`, `ZDT2`, `ZDT3`, `ZDT4` and `ZDT6`;
  `filter_problems(has_hessian = true)` includes them. As with the Jacobian,
  the second Hessian row throws a `DomainError` at `x[1] == 0` (`ZDT1`,
  `ZDT3`, `ZDT4`) and where `x[2:end]` sums to zero (`ZDT6`).
- Analytical objective Hessians for `BK1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `FF1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `Far1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `IKK1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `SP1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `VU1` and `VU2`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `MHHM1` and `MHHM2`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `LTDZ1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `Hil1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `KW2`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `PNR`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `SSFYY2`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `TKLY1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `MLF1` and `MLF2`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `MMR1`, `MMR2`, `MMR3` and `MMR4`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `SK1` and `SK2`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `SLCDT1` and `SLCDT2`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `MOP2`, `MOP3`, `MOP5`, `MOP6` and `MOP7`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `Toi4`, `Toi8`, `Toi9` and `Toi10`;
  `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `FDS`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `ZLT1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `IM1`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `SD`; `filter_problems(has_hessian = true)`
  includes it.
- Analytical objective Hessians for `Lov1`, `Lov2`, `Lov3`, `Lov4`, `Lov5` and
  `Lov6`; `filter_problems(has_hessian = true)` includes them.
- Analytical objective Hessians for `DGO0`, `DGO1` and `DGO2`;
  `filter_problems(has_hessian = true)` includes them. The second Hessian row
  of `DGO2` throws a `DomainError` at `abs(x[1]) == 9`.
- Analytical objective Hessians for `FA1`; `filter_problems(has_hessian = true)`
  includes it. As with the Jacobian, Hessian rows 2 and 3 throw a `DomainError`
  at `x[1] == 0`.
- Analytical objective Hessians for `JOS1` and `JOS4`;
  `filter_problems(has_hessian = true)` includes them. As with the Jacobian,
  the second Hessian row of `JOS4` throws a `DomainError` at `x[1] == 0`.
- Analytical objective Hessians for `LE1`; `filter_problems(has_hessian = true)`
  includes it. As with the Jacobian, Hessian row 1 throws a `DomainError` at
  `x == [0, 0]` and row 2 at `x == [0.5, 0.5]`.
- Analytical objective Hessians for `QV1`; `filter_problems(has_hessian = true)`
  includes it. As with the Jacobian, Hessian row 1 throws a `DomainError` at
  `x == zeros(nvar)` and row 2 at `x == fill(1.5, nvar)`.
- Analytical objective Hessians for `DTLZ1`, `DTLZ2`, `DTLZ3`, `DTLZ4` and
  `DTLZ5`; `filter_problems(has_hessian = true)` includes them. In `DTLZ4` with
  `alpha < 2`, a Hessian row throws a `DomainError` at `x[a] == 0` where the
  second derivative of its factor in `x[a]` diverges (see the family page).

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

[Unreleased]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl/releases/tag/v0.1.0
