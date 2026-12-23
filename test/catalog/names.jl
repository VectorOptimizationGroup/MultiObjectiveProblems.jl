using Test
using Random
using MultiObjectiveProblems

@testset "Catalog names" begin
    names = sort(get_problem_names())

    # Every listed name has metadata and builds a problem that carries it.
    @testset "get_problem" begin
        @test names == sort(collect(keys(META))) == filter_problems()
        for name in names
            @test META[name].name == name
            @test get_problem(name).name == name
        end
        @test get_problem("ZDT1"; nvar = 10).nvar == 10
        @test get_problem("MMR5"; nvar = 200).nvar == 200
        @test get_problem(SubString("ZDT1", 1, 4)).name == "ZDT1"
        @test_throws ArgumentError get_problem("missing")
        @test_throws ArgumentError get_problem("slc1")
        @test_throws ArgumentError get_problem("LTDZ")
        @test_throws ArgumentError recommended_bounds("slc1")
    end

    @testset "Suggestions for an unknown name" begin
        message(name) = try
            get_problem(name)
            ""
        catch error
            sprint(showerror, error)
        end
        @test endswith(message("LTDZ"), "Unknown problem name: \"LTDZ\". Did you mean \"LTDZ1\"?")
        @test endswith(message("slc1"), "Did you mean \"SLC1\"?")
        @test endswith(message("Toi"), "Did you mean \"Toi10\", \"Toi4\", \"Toi8\" or \"Toi9\"?")
        for name in ("missing", "", "1")   # no match, or too many
            @test endswith(message(name), "See `get_problem_names()` for the valid names.")
        end
    end

    # Every exported constructor is in the catalog, except `LTDZ`, a shortcut for
    # `LTDZ1`: only `LTDZ1` is a catalog name.
    @testset "Exported constructors" begin
        constructors = filter(Base.names(MultiObjectiveProblems)) do name
            object = getfield(MultiObjectiveProblems, name)
            object isa Function && isuppercase(first(string(name)))
        end
        @test sort(string.(constructors)) == sort(["LTDZ"; names])
    end

    # `same_as` marks exactly the pairs of equal default instances: same
    # dimensions, bounds and objective values. A new duplicate fails here until
    # it is marked. Problems equal up to a change of variables, a scaling or an
    # order of the objectives are not detected.
    @testset "same_as" begin
        rng = Random.MersenneTwister(2026)
        groups = Dict{Any, Vector{String}}()
        for name in names
            prob = get_problem(name)
            push!(get!(groups, (prob.nvar, prob.nobj, prob.ncon, prob.bounds), String[]), name)
        end
        found = Set{Pair{String, String}}()
        for ((nvar, _, _, bounds), group) in groups
            length(group) > 1 || continue
            lower, upper = something(bounds, (zeros(nvar), ones(nvar)))
            points = [lower .+ (0.05 .+ 0.9 .* rand(rng, nvar)) .* (upper .- lower) for _ in 1:5]
            values = Dict(name => reduce(vcat, [eval_f(get_problem(name), x) for x in points])
                          for name in group)
            for a in group, b in group
                a < b && isapprox(values[a], values[b]; rtol = 1e-10) && push!(found, a => b)
            end
        end
        marked = Set(minmax(name, META[name].same_as)[1] => minmax(name, META[name].same_as)[2]
                     for name in names if !isnothing(META[name].same_as))
        @test found == marked == Set(["MMR2" => "MOP6"])
        for name in names
            target = META[name].same_as
            isnothing(target) && continue
            @test isnothing(META[target].same_as)
        end
    end

    @testset "filter_problems(unique = true)" begin
        @test filter_problems(unique = true) == setdiff(names, ["MMR2"])
        @test filter_problems(unique = false) == names
        # `MOP6` is not selected, so `MMR2` is not a repetition.
        @test filter_problems(name_pattern = r"^MMR", unique = true) ==
              ["MMR1", "MMR2", "MMR3", "MMR4", "MMR5"]
    end
end
