using Test
using MultiObjectiveProblems

# Same objective values, Jacobian and bounds: `a` and `b` are the same problem.
function same_problem(@nospecialize(a), @nospecialize(b))
    (a.name, a.nvar, a.nobj, a.bounds) == (b.name, b.nvar, b.nobj, b.bounds) ||
        return false
    x = [0.1 * mod(7i, 11) - 0.4 for i in 1:a.nvar]
    return eval_f(a, x) == eval_f(b, x) && eval_jacobian(a, x) == eval_jacobian(b, x)
end

@testset "Catalog aliases" begin
    names = get_problem_names()

    @testset "Table" begin
        @test MultiObjectiveProblems.ALIASES == Dict(
            "LTDZ" => ("LTDZ1", NamedTuple()),
            "MMR5" => ("QV1", (nvar = 100,)),
            "SLC1" => ("SLCDT1", NamedTuple()),
        )
        for (alias, (target, kwargs)) in MultiObjectiveProblems.ALIASES
            # An alias names a catalog problem, never another alias, and is
            # not itself in the catalog.
            @test haskey(META, target)
            @test !haskey(META, alias)
            @test !haskey(MultiObjectiveProblems.ALIASES, target)
            @test alias ∉ names
            @test isempty(filter_problems(name_pattern = Regex("^$(alias)\$")))
        end
        # The catalog sweeps count each problem once.
        @test length(names) == length(META)
        @test filter_problems() == sort(collect(keys(META)))
    end

    @testset "get_problem" begin
        # Every catalog name builds its own problem.
        for name in names
            @test get_problem(name).name == name
        end
        @test same_problem(get_problem("ZDT1"; nvar = 10), ZDT1(nvar = 10))

        @test same_problem(get_problem("SLC1"), SLCDT1())
        @test same_problem(get_problem("SLC1"; lambda = 0.0), SLCDT1(lambda = 0.0))
        @test same_problem(get_problem("LTDZ"), LTDZ1())

        mmr5 = get_problem("MMR5")
        @test same_problem(mmr5, QV1(nvar = 100))
        @test mmr5.name == "QV1"
        @test mmr5.nvar == 100
        # Keywords given by the caller take precedence over those of the alias.
        @test get_problem("MMR5"; nvar = 200).nvar == 200

        @test_throws ArgumentError get_problem("missing")
        @test_throws ArgumentError get_problem("slc1")
    end

    @testset "recommended_bounds by name" begin
        @test recommended_bounds("SLC1") == recommended_bounds(SLCDT1())
        # MMR5 takes the box of its own source, not the bounds of QV1.
        @test recommended_bounds("MMR5") == (fill(-5.0, 100), fill(5.0, 100))
        @test get_problem("MMR5").bounds == QV1(nvar = 100).bounds
        @test recommended_bounds("LTDZ") == recommended_bounds("LTDZ1")
        @test_throws ArgumentError recommended_bounds("slc1")
    end
end
