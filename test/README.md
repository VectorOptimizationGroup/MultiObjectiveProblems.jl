# Test suite

## Running

```bash
julia --project -e 'using Pkg; Pkg.test()'                       # every family, dimensions {5, 10}
MO_FAST=0 julia --project -e 'using Pkg; Pkg.test()'             # every family, dimensions {5, 10, 20, 30, 50}
MO_FAMILIES=mgh1981 julia --project -e 'using Pkg; Pkg.test()'   # the core and one family
MO_FAMILIES=mgh1981,zdt2000 julia --project -e 'using Pkg; Pkg.test()'
```

`MO_FAMILIES` unset, empty or `all` selects every family; otherwise it is a
comma-separated list of family stems (in PowerShell: `$env:MO_FAMILIES = "mgh1981"`).
An unknown stem is an error.

A single suite, with [TestEnv.jl](https://github.com/JuliaTesting/TestEnv.jl):

```julia
using TestEnv; TestEnv.activate()
using Test, MultiObjectiveProblems
include("test/TestUtils.jl")
include("test/families/mgh1981.jl")
```

## Core and families

A *family* is one source file `src/problems/<stem>.jl`, with the `src/Meta/<P>.jl`
of its problems and its own tests in `test/families/<stem>.jl`. The map from
problem to family is computed from the file that defines each constructor
(`TestUtils.FAMILY_OF`), not kept by hand. Suites marked *selected* sweep only
the problems of the selected families; the others always run.

Evidence: *structural* (shapes and metadata agree), *finite differences*
(derivative vs. the implemented function), *reference value* (compared with a
value obtained independently of the implementation).

| Suite | Checks | Evidence | Runs for |
| --- | --- | --- | --- |
| `contracts/problem_definitions.jl` | every problem against its `META` entry, at its default size and at each swept dimension | structural | selected |
| same file, "Evaluation boundary checks" | argument checks of the evaluation API | reference value | always |
| `interface/numeric_type_contract.jl` | output float type follows the input, for allocating, in-place and per-row evaluators: objectives and Jacobians on fixed fixtures, Hessians for every problem that registers them | structural | always (fixtures); selected (Hessians) |
| `jacobians/analytic_vs_fd.jl` | every registered Jacobian | finite differences | selected |
| `hessians/H_analytic_vs_fd.jl` | every registered Hessian, lightly (below) | finite differences | selected |
| `constraints/evaluation.jl` | constraint API | reference value | always |
| `catalog/listings.jl` | `filter_problems`, `recommended_bounds`, metadata | reference value | always |
| `catalog/names.jl` | every catalog name builds a problem with that name, every exported constructor is in the catalog, `same_as` marks exactly the equal default instances, `filter_problems(unique = true)` | structural | always |
| `selection/family_map.jl` | every problem in exactly one family, every family with a test file, `MO_FAMILIES` parsing, and the CI script's map equal to `FAMILY_OF` | structural | always |
| `families/<stem>.jl` | one objective value per problem from the family's source; the family's own conventions (sign of maximization objectives, corrected formulas, bounds), dimension keywords, `DomainError` where a derivative row is undefined, kinks | reference value | its family |

Test helpers that take a problem declare `@nospecialize(prob)`. Each problem has
its own type (tuples of closures), and compiling the helpers for every type cost
more than the checks: locally, "Problem definition contracts" went from 70 s to
22 s, and the Hessian types of `MGH9` from 22 s to 5 s.

## Selection in CI

The `Select tests` job of `.github/workflows/CI.yml` runs
`.github/scripts/select_tests.py` on the changed paths and passes the result to
the seven test jobs as `MO_FAMILIES`.

| Changed path | Selects |
| --- | --- |
| `src/problems/<stem>.jl`, `test/families/<stem>.jl`, `src/Meta/<P>.jl` (the family that defines `P`) | that family |
| the rest of `src/` and `test/` (`TestUtils.jl`, `runtests.jl`, the other suites, `test/Project.toml`), `Project.toml`, `.github/workflows/CI.yml`, `.github/scripts/` | every family |
| `docs/`, `dev/`, any `*.md`, `LICENSE`, `CITATION.cff`, `.gitignore`, `documentation.yml`, `TagBot.yml` | nothing: the test jobs are skipped |
| anything else, or a family path whose family or problem is not in the tree | every family |

- Push to `main`: the paths of `before..sha`; every family when `before` is null
  or not in the clone. Tags: every family.
- Pull request: the paths of `base...HEAD`.
- Manual run (`gh workflow run CI.yml --ref <branch> -f families=<value>`, or
  "Run workflow" in the Actions tab): `all`, a list of stems, or empty for the
  paths changed since the merge base with `main` (every family when there are none).
- Coverage is uploaded to Codecov only when every family is tested.
- The job summary of `Select tests` lists each changed path with its category.
- The script's own tests: `python .github/scripts/test_select_tests.py`.

## Derivative checks

The reference is a central difference in `BigFloat` (256 bits); in `Float64`
its own error exceeds the tolerance. Criterion:
`norm(A - B) / max(norm(B), 1e-8) <= 1e-10`.

Derivatives are compared at a reproducible pseudo-random point in the box
given by `recommended_bounds` (`TestUtils.sample_x`). For Hessians with
`n ≤ 2`, a grid of three points per coordinate in that box is used instead,
at the irrational fractions 1/(3+φ), 1 − 1/√3 and e − 2 of each side. The
quartiles and the centre are avoided: zeros of `sin` and `cos` over a
period-sized box, `x = 0` and `|x| = 1` fall there, and a wrong Hessian term
that vanishes at every grid point would pass.

The Hessian check catches regressions; it is not the verification. At each
point, every objective Hessian is evaluated into a `NaN`-filled buffer and must
be fully written and exactly symmetric. The `BigFloat` difference, which takes
O(n²) objective evaluations per objective, is compared for every objective when
`nobj ≤ 3`, and otherwise for the first, the middle and the last (a general
rule, never a list of problems). The other objectives, other points and
dimensions, faces, vertices and singular sets are left to the battery below.

## Heavy verification

The CI checks above are deliberately light: they catch regressions. The heavy
verification done once when the Hessians were registered (`BigFloat` finite
differences, automatic differentiation, faces, vertices and singular sets,
every allowed dimension) ran outside `Pkg.test()` and CI and is not part of
the repository; the documentation page
[Derivatives: Origin and Verification](../docs/src/guides/derivatives.md)
describes it.
