using Test
using Random
using LinearAlgebra

using MultiObjectiveProblems

# `MO_FAST=1` tests representative dimensions; `MO_FAST=0` tests the full set.
# `MO_FAMILIES` selects families (stems of `src/problems/*.jl`); empty or `all`
# selects every family. See `test/README.md`.

include(joinpath(@__DIR__, "TestUtils.jl"))

@info "Test selection" MO_FAST = get(ENV, "MO_FAST", "1") families =
    TestUtils.full_selection() ? "all" : join(TestUtils.selected_families(), ",")

# Core: suites that sweep the catalog restrict themselves to the selected
# families; the others always run.
include(joinpath(@__DIR__, "contracts", "problem_definitions.jl"))
include(joinpath(@__DIR__, "interface", "numeric_type_contract.jl"))
include(joinpath(@__DIR__, "jacobians", "analytic_vs_fd.jl"))
include(joinpath(@__DIR__, "hessians", "H_analytic_vs_fd.jl"))
include(joinpath(@__DIR__, "constraints", "evaluation.jl"))
include(joinpath(@__DIR__, "catalog", "listings.jl"))
include(joinpath(@__DIR__, "catalog", "aliases.jl"))
include(joinpath(@__DIR__, "selection", "family_map.jl"))

# Families: the tests specific to each selected family.
@testset "Family $(stem)" for stem in TestUtils.selected_families()
    include(joinpath(@__DIR__, "families", "$(stem).jl"))
end
