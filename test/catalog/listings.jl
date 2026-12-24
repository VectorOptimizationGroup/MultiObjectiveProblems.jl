using Test
using MultiObjectiveProblems

@testset "Catalog Listings" begin
    names = MultiObjectiveProblems.get_problem_names()
    # Some known problems are registered
    for expected in ("AP1", "DTLZ1", "LTDZ1", "MOP2", "ZDT1", "ZDT6")
        @test expected in names
    end
    @test "LTDZ" ∉ names

    @testset "Name matching and combined criteria" begin
        @test filter_problems() == sort(names)
        @test filter_problems(name_pattern="ZDT") ==
              ["ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6"]
        @test filter_problems(name_pattern=SubString("_ZDT_", 2, 4)) ==
              filter_problems(name_pattern="ZDT")
        @test isempty(filter_problems(name_pattern="zdt"))
        @test filter_problems(name_pattern=r"^zdt"i) ==
              filter_problems(name_pattern="ZDT")
        @test isempty(filter_problems(name_pattern="ZDT."))
        @test filter_problems(name_pattern=r"^ZDT.$") ==
              filter_problems(name_pattern="ZDT")
        @test filter_problems(name_pattern=r"^ZDT1$") == ["ZDT1"]
        @test filter_problems(name_pattern=r"^ZDT", max_nvar=10) == ["ZDT4", "ZDT6"]
        @test isempty(filter_problems(min_nvar=5, max_nvar=4))
        @test filter_problems(name_pattern=r"^AP3$", any_strictly_convex=true,
                              all_strictly_convex=false) == ["AP3"]
        @test isempty(filter_problems(any_strictly_convex=false,
                                     all_strictly_convex=true))
    end

    meta = MultiObjectiveProblems.META["AAS1"]
    @test meta isa MultiObjectiveProblems.ProblemMeta
    @test meta.name == "AAS1"
    @test meta.has_hessian == false
    @test meta.ncon_eq == 0
    @test meta.ncon_ineq == 0
    @test hasmethod(default_nvar, Tuple{MultiObjectiveProblems.ProblemMeta})
    @test hasmethod(default_nobj, Tuple{MultiObjectiveProblems.ProblemMeta})
    @test !hasmethod(default_nvar, Tuple{FixedDimension})
    @test !hasmethod(default_nobj, Tuple{FixedDimension})

    variable_nobj_meta = MultiObjectiveProblems.ProblemMeta(
        dimension = VariableNobj(4, 5),
        name = "VariableNobj fixture",
    )
    @test default_nvar(variable_nobj_meta) == 4
    @test default_nobj(variable_nobj_meta) == 5

    independent_meta = MultiObjectiveProblems.ProblemMeta(
        dimension = IndependentDimension(10, 4),
        name = "IndependentDimension fixture",
    )
    @test default_nvar(independent_meta) == 10
    @test default_nobj(independent_meta) == 4

    # Filters must be deterministic (sorted)
    strict_any = MultiObjectiveProblems.filter_problems(any_strictly_convex=true)
    @test issorted(strict_any)
    @test "AP1" in strict_any
    @test "FDS" in strict_any
    @test "ZDT1" ∉ strict_any

    strict_none = MultiObjectiveProblems.filter_problems(any_strictly_convex=false)
    @test "ZDT1" in strict_none
    @test "AP3" ∉ strict_none

    strict_all = MultiObjectiveProblems.filter_problems(all_strictly_convex=true)
    @test "AP2" in strict_all
    @test "AP3" ∉ strict_all

    # The strict-convexity marks follow the mathematical definition (see
    # `ProblemMeta`), so these lists include objectives whose Hessian is
    # singular at some points (AP1, AP3, AP4, FDS, SLCDT2) or is not registered
    # (AAS1, AAS2). Update them when the catalog changes.
    @test strict_any == [
        "AAS1", "AAS2", "AP1", "AP2", "AP3", "AP4", "BK1", "DD1", "DGO0", "DGO2",
        "FDS", "JOS1", "Lov1", "Lov3", "Lov4", "MHHM1", "MHHM2", "MOP3", "MOP5",
        "MOP7", "PNR", "SD", "SK2", "SLC2", "SLCDT2", "SP1", "SSFYY2", "VU1",
        "ZLT1",
    ]
    @test strict_all == [
        "AAS1", "AAS2", "AP1", "AP2", "AP4", "BK1", "DGO0", "DGO2", "FDS", "JOS1",
        "Lov1", "MHHM1", "MHHM2", "MOP7", "SLC2", "SLCDT2", "SP1", "ZLT1",
    ]
    @test length(strict_none) == length(META) - length(strict_any)

    expected_parametric = Set(["DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "DTLZ5"])
    expected_coupled = Set(["MGH26", "Toi8", "Toi9", "Toi10"])
    expected_variable = Set(["FDS", "JOS1", "JOS4", "MMR5", "MOP2", "QV1", "SLC2",
                             "ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6"])
    @test Set(filter_problems(dimension_type=ParametricDimension)) == expected_parametric
    @test Set(filter_problems(dimension_type=CoupledDimension)) == expected_coupled
    @test Set(filter_problems(dimension_type=VariableNvar)) == expected_variable
    @test filter_problems(dimension_type=VariableNobj) == ["MGH16"]
    @test filter_problems(dimension_type=IndependentDimension) == ["MGH33", "ZLT1"]
    @test all(name -> META[name].dimension isa FixedDimension,
              filter_problems(dimension_type=FixedDimension))

    @test filter_problems(min_con_eq=1) == ["DD1"]
    @test filter_problems(min_con_ineq=1) == ["DD1"]
    @test filter_problems(has_bounds=false) ==
          ["AP1", "AP2", "AP3", "AP4", "DD1", "FF1", "Hil1", "Lov1", "Lov2", "Lov3",
           "Lov4", "Lov5", "MLF2", "PNR", "SK1", "SK2", "SLC1", "SLC2", "SP1", "SSFYY2"]
    @test filter_problems(has_constraint_jacobian=true) == ["DD1"]
    @test filter_problems(has_jacobian=false) == String[]
    @test filter_problems(has_hessian=false) == ["AAS1", "AAS2"]
    @test filter_problems(has_constraint_hessian=true) == ["DD1"]

    recommended = (
        ("DD1", -20.0, 20.0, 5),
        ("FF1", -1.0, 1.0, 2),
        ("Hil1", 0.0, 1.0, 2),
        ("Lov1", -10.0, 10.0, 2),
        ("Lov2", -0.75, 0.75, 2),
        ("Lov3", -1.0, 1.0, 2),
        ("Lov4", -20.0, 20.0, 2),
        ("Lov5", -2.0, 2.0, 3),
        ("MLF2", -100.0, 100.0, 2),
        ("PNR", -2.0, 2.0, 2),
        ("SK1", -100.0, 100.0, 1),
        ("SK2", -10.0, 10.0, 4),
        ("SLC1", -5.0, 5.0, 2),
        ("SLC2", -100.0, 100.0, 10),
        ("SP1", -100.0, 100.0, 2),
        ("SSFYY2", -100.0, 100.0, 1),
    )
    for (name, lower_value, upper_value, nvar) in recommended
        @test recommended_bounds(name) ==
              (fill(lower_value, nvar), fill(upper_value, nvar))
    end
    @test recommended_bounds("ZDT1") == ZDT1().bounds
    lower, upper = recommended_bounds("PNR")
    lower[1] = 99.0
    upper[1] = -99.0
    @test recommended_bounds("PNR") == (fill(-2.0, 2), fill(2.0, 2))
    @test_throws ArgumentError recommended_bounds("missing")

    @test recommended_bounds(ZDT1(nvar = 10)) == (zeros(10), ones(10))
    @test recommended_bounds(DD1()) == (fill(-20.0, 5), fill(20.0, 5))
    instance = ZDT1(nvar = 5)
    instance_lower, instance_upper = recommended_bounds(instance)
    instance_lower[1] = 99.0
    instance_upper[1] = -99.0
    @test instance.bounds == (zeros(5), ones(5))
    unbounded_lower, unbounded_upper = recommended_bounds(Hil1())
    unbounded_lower[1] = 99.0
    unbounded_upper[1] = -99.0
    @test recommended_bounds(Hil1()) == (zeros(2), ones(2))
    # A recommended box applies to every variable, also at non-default dimensions.
    @test recommended_bounds(SLC2(nvar = 100)) == (fill(-100.0, 100), fill(100.0, 100))

    @test META["AAS1"].strict_convexity == fill(:strictly_convex, 2)
    @test META["AAS2"].strict_convexity == fill(:strictly_convex, 2)
    @test META["AP1"].strict_convexity == fill(:strictly_convex, 3)
    @test META["AP3"].strict_convexity == [:strictly_convex, :not_strictly_convex]
    @test META["AP4"].strict_convexity == fill(:strictly_convex, 3)
    @test META["SLCDT1"].strict_convexity == fill(:not_strictly_convex, 2)
    @test META["SLCDT2"].strict_convexity == fill(:strictly_convex, 3)
    @test META["ZDT1"].strict_convexity == [:not_strictly_convex, :not_strictly_convex]
    @test META["DTLZ1"].strict_convexity == fill(:not_strictly_convex, 3)
    @test META["DTLZ5"].strict_convexity == fill(:not_strictly_convex, 5)
    @test META["MHHM1"].strict_convexity == fill(:strictly_convex, 3)
    @test META["MMR2"].strict_convexity == [:not_strictly_convex, :not_strictly_convex]

    @test META["DTLZ1"].dimension.default_k == 5
    @test META["DTLZ1"].dimension.default_nobj == 3
    @test META["DTLZ2"].dimension.default_k == 10
    @test META["DTLZ2"].dimension.default_nobj == 3
    @test META["DTLZ3"].dimension.default_k == 10
    @test META["DTLZ3"].dimension.default_nobj == 3
    @test META["DTLZ4"].dimension.default_k == 10
    @test META["DTLZ4"].dimension.default_nobj == 3
    @test META["DTLZ5"].dimension.default_k == 10
    @test META["DTLZ5"].dimension.default_nobj == 5
    @test META["Toi10"].dimension.default_nvar == 4
    @test default_nvar(META["Toi10"]) == 4
    @test default_nobj(META["Toi10"]) == 3

    zdt1_nvar = default_nvar(META["ZDT1"])
    by_default_nvar = filter_problems(min_nvar=zdt1_nvar, max_nvar=zdt1_nvar)
    @test "ZDT1" in by_default_nvar
    @test all(name -> default_nvar(META[name]) == zdt1_nvar, by_default_nvar)

    dtlz5_nobj = default_nobj(META["DTLZ5"])
    by_default_nobj = filter_problems(min_nobj=dtlz5_nobj, max_nobj=dtlz5_nobj)
    @test "DTLZ5" in by_default_nobj
    @test all(name -> default_nobj(META[name]) == dtlz5_nobj, by_default_nobj)

    # No catalog problem lacks strict-convexity metadata, so the exclusion of
    # `nothing` is exercised with a temporary entry.
    @test all(problem_meta -> !isnothing(problem_meta.strict_convexity), values(META))
    fixture = MultiObjectiveProblems.ProblemMeta(
        dimension = FixedDimension(1, 1),
        name = "NoStrictConvexityFixture",
    )
    @test isnothing(fixture.strict_convexity)
    META[fixture.name] = fixture
    try
        @test fixture.name in filter_problems()
        for convexity_filter in (
            (; any_strictly_convex=true),
            (; any_strictly_convex=false),
            (; all_strictly_convex=true),
            (; all_strictly_convex=false),
        )
            @test fixture.name ∉ filter_problems(; convexity_filter...)
        end
    finally
        delete!(META, fixture.name)
    end
    @test !haskey(META, fixture.name)
end
