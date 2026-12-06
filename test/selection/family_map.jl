using Test
using MultiObjectiveProblems
using .TestUtils

# A Python that runs: on Windows `python3` may be a stub that only opens the store.
function _python()
    for candidate in ("python3", "python")
        exe = Sys.which(candidate)
        isnothing(exe) && continue
        success(pipeline(`$exe --version`; stdout = devnull, stderr = devnull)) && return exe
    end
    return nothing
end

# The problem -> family map behind `MO_FAMILIES` and the CI test selection.
@testset "Family map" begin
    meta_names = sort([splitext(file)[1] for file in readdir(joinpath(TestUtils.SRC, "Meta"))
                       if endswith(file, ".jl")])

    # Each `src/Meta/<P>.jl` registers the problem `P`, and `META` holds nothing else.
    @test meta_names == sort(collect(keys(META)))
    @test all(name -> getfield(MultiObjectiveProblems, Symbol(name, "_meta")).name == name,
              meta_names)

    # Each problem falls in exactly one family: a single `src/problems` file
    # defines every method of its constructor.
    unmapped = [name => TestUtils.constructor_files(name) for name in meta_names
                if isnothing(TestUtils.FAMILY_OF[name])]
    @test isempty(unmapped)

    # Each family has problems and a test file, and each test file is a family.
    @test sort(unique(values(TestUtils.FAMILY_OF))) == TestUtils.FAMILIES
    family_tests = sort([splitext(file)[1]
                         for file in readdir(joinpath(@__DIR__, "..", "families"))
                         if endswith(file, ".jl")])
    @test family_tests == TestUtils.FAMILIES

    @test TestUtils.parse_families("") == TestUtils.FAMILIES
    @test TestUtils.parse_families("all") == TestUtils.FAMILIES
    @test TestUtils.parse_families(" zdt2000 , mgh1981,") == ["mgh1981", "zdt2000"]
    @test_throws ArgumentError TestUtils.parse_families("zdt")

    # The CI selection script reads the map from the source text; it must agree.
    script = joinpath(pkgdir(MultiObjectiveProblems), ".github", "scripts", "select_tests.py")
    python = _python()
    if isnothing(python) || !isfile(script)
        @warn "No Python or no selection script: the CI map is not compared" script
        @test_skip false
    else
        ci_map = Dict(Pair(split(line, '\t')...) for line in
                      eachline(`$python $script --print-map`))
        @test ci_map == Dict(name => TestUtils.FAMILY_OF[name] for name in meta_names)
    end
end
