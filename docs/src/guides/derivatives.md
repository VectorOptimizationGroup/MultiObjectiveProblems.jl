# Derivatives: Origin and Verification

This page explains where the registered analytical objective Hessians come
from and how they were checked. Every problem registers an analytical
Jacobian, and every problem except `AAS1` and `AAS2` registers analytical
objective Hessians (see [Evaluation and Derivatives](@ref)).

## Origin

L. F. Prudente pioneered the analytical Hessians of these benchmarks. His
Fortran file `myproblem.f90`, published with the Newton-type methods of
[GLP2022](@citet) in the repository
[lfprudente/newtonMOP](https://github.com/lfprudente/newtonMOP), implements
objectives, gradients and Hessians for most problems of this catalog.

The Julia Hessians were derived from the formulations documented in each
family page and implemented with the help of AI coding agents (Claude Code).
The Fortran file served as a cross-check wherever it has a block for the
problem, not as the reference: where the two disagreed, the formulation of the
package decided. Ten problems have no Hessian block in the Fortran file
(`AAS1`, `AAS2`, `DGO0`, `DTLZ1`–`DTLZ5`, `MHHM1`, `MMR2`); for those, the
derivation stands on the verification below alone.

## Verification

Because the implementation was produced with agents, each Hessian was verified
independently of the derivation, once, when it was registered. For every
problem, at thousands of points (uniform in the recommended box, its centre,
vertices and faces, and points specific to the family) and in a range of
allowed dimensions up to 100, the analytical Hessian evaluated in `BigFloat` (256 bits)
was compared with

- the Hessian of the objective by automatic differentiation (`ForwardDiff`),
- the Jacobian of the analytical gradient by automatic differentiation, and
- the central finite-difference Hessian of the objective in `BigFloat`
  (512 bits).

Automatic differentiation had to agree to a relative error of `1e-40`, that
is, up to `BigFloat` rounding; finite differences to `1e-30`; and the
`Float64` Hessian to `1e-10`. The same run checked that every Hessian is
exactly symmetric, writes every entry of the output buffer, returns the input
element type, and has no `NaN`, `Inf` or exception at regular points. Before
it was used, the procedure was run on Hessians with deliberately planted
errors, and it caught each of them.

Apart from points where the reference computations themselves could not
produce finite values (on faces of `DTLZ4`, where a finite difference leaves
the box), the only reported deviations are in `Float64` at points where the
Hessian is close to zero: the relative error is then large although every entry is
accurate in absolute terms. The verification also found Jacobians and
objectives that lost accuracy or returned `Inf` or `NaN` near singular points
or in `BigFloat`; they were corrected in version 0.1.2 (see the changelog).

## Points where a derivative diverges

Where a first or second derivative diverges, usually on the boundary of the
box, the corresponding Jacobian or Hessian row throws a `DomainError` instead
of returning `Inf` or `NaN`. The verification checked that these rows throw
exactly on the documented sets and that one unit in the last place away they
return finite values or a true overflow. Each family page lists these sets.

## What the test suite checks

The verification above was too heavy for continuous integration and is not
part of the repository. The test suite runs a lighter check on every change:
each registered Hessian is compared with a central finite-difference Hessian
in `BigFloat`, its buffer is checked to be fully written and exactly
symmetric, and its element type is checked in `Float32`, `Float64` and
`BigFloat`.
