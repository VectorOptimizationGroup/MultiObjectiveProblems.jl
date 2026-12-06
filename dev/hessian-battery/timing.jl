# Cost per point of the battery oracles as a function of n, for extrapolating
# the budget of a family (phase 0). Uses ZDT1(nvar = n), whose f and Jacobian
# are registered; the analytical Hessian is cheap next to the oracles.
#   julia --project=dev/hessian-battery dev/hessian-battery/timing.jl [n...]
using HessianBattery, ForwardDiff, FiniteDiff, Printf
import MultiObjectiveProblems as MOP
const HB = HessianBattery
ad = HB.make_copy(joinpath(pkgdir(MOP), "src"), mktempdir(), "MultiObjectiveProblemsAD"; real = true)
A = HB._include_module(ad.file, :MultiObjectiveProblemsAD)
setprecision(BigFloat, 256)
ns = isempty(ARGS) ? [2, 5, 10, 30, 50, 100] : parse.(Int, ARGS)
println("n  ADf_s  ADg_s  DFf_s  per_point_per_objective_s")
for n in ns
    p = MOP.ZDT1(nvar = n)
    pA = Base.invokelatest(A.ZDT1; nvar = n)
    x = fill(0.3, n); xb = BigFloat.(x)
    fA = y -> Base.invokelatest(A.eval_f, pA, y, 2)
    g! = (g, y) -> Base.invokelatest(A.eval_jacobian_row!, g, pA, y, 2)
    f5 = y -> MOP.eval_f(p, y, 2)
    run1() = (ForwardDiff.hessian(fA, xb); ForwardDiff.jacobian(g!, zeros(BigFloat, n), xb);
              setprecision(BigFloat, 512) do; FiniteDiff.finite_difference_hessian(f5, BigFloat.(x), Val(:hcentral)); end)
    run1()
    t1 = minimum(@elapsed(ForwardDiff.hessian(fA, xb)) for _ in 1:3)
    t2 = minimum(@elapsed(ForwardDiff.jacobian(g!, zeros(BigFloat, n), xb)) for _ in 1:3)
    t3 = minimum(@elapsed(setprecision(() -> FiniteDiff.finite_difference_hessian(f5, BigFloat.(x), Val(:hcentral)),
                                       BigFloat, 512)) for _ in 1:3)
    @printf("%d  %.4f  %.4f  %.4f  %.4f\n", n, t1, t2, t3, t1 + t2 + t3)
end
