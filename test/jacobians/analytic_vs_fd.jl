using Test
using MultiObjectiveProblems
using .TestUtils

# Problems of the selected families; the family-specific Jacobian tests (domain
# guards, kinks) are in `test/families/`.
@testset "Jacobian: analytic vs FD" begin
    names = TestUtils.selected_problems(MultiObjectiveProblems.filter_problems(has_jacobian=true))
    for name in names
        meta = MultiObjectiveProblems.META[name]
        variable = !(meta.dimension isa FixedDimension)
        Ns = variable ? TestUtils.dims() : ()

        if variable
            for n in Ns
                @testset "$(name) n=$(n)" begin
                local prob
                try
                    prob = TestUtils.instantiate_with_dimension(name, n)
                catch e
                    @error "Failed to instantiate" name=name n=n error=e
                    @test false
                    continue
                end
                    if isnothing(prob.jacobian)
                        continue
                    end
                    x = TestUtils.sample_x(prob)
                    f = y -> MultiObjectiveProblems.eval_f(prob, y)
                    J = y -> MultiObjectiveProblems.eval_jacobian(prob, y)
                    ok, err = TestUtils.check_jacobian(f, J, x)
                    @info "Jacobian check" name=name n=prob.nvar relerr=err
                    @test ok
                end
            end
        else
            @testset "$(name) default" begin
                local prob
                try
                    prob = getfield(MultiObjectiveProblems, Symbol(name))()
                catch e
                    @error "Failed to instantiate" name=name error=e
                    @test false
                    continue
                end
                if isnothing(prob.jacobian)
                    continue
                end
                x = TestUtils.sample_x(prob)
                f = y -> MultiObjectiveProblems.eval_f(prob, y)
                J = y -> MultiObjectiveProblems.eval_jacobian(prob, y)
                ok, err = TestUtils.check_jacobian(f, J, x)
                @info "Jacobian check" name=name n=prob.nvar relerr=err
                @test ok
            end
        end
    end
end
