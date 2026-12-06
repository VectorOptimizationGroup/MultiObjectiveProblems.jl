# Phase-0 validation of the battery: clean runs on the Hessians registered
# before FEAT-001 (AP, DD) and on the synthetic self-test, then every mutant of
# mutants.jl on AP1. Each run is a separate process (one mutant per module).
#
#   julia --project=dev/hessian-battery dev/hessian-battery/validate.jl [--workers N] [--pin 0-11]
#         [--scale S] [--mutant-scale S]
using TOML
using Printf
import MultiObjectiveProblems
include(joinpath(@__DIR__, "mutants.jl"))

function main(args)
    opts = Dict(args[k][3:end] => args[k + 1] for k in 1:2:length(args))
    here = @__DIR__
    julia = Base.julia_cmd().exec[1]
    repo = pkgdir(MultiObjectiveProblems)
    commit7 = strip(read(`git -C $repo rev-parse --short=7 HEAD`, String))
    common = String[]
    haskey(opts, "workers") && append!(common, ["--workers", opts["workers"]])
    haskey(opts, "pin") && append!(common, ["--pin", opts["pin"]])
    root = get(opts, "out", joinpath(here, "results", "validation", commit7))
    runs = Any[]
    function go(label, fam, extra, expect)
        out = joinpath(root, label)
        t0 = time()
        cmd = `$julia --project=$here $(joinpath(here, "run.jl")) $fam $common $extra --out $out`
        ok_run = success(pipeline(cmd; stdout = joinpath(root, "$label.log"), stderr = joinpath(root, "$label.log"), append = false))
        s = ok_run ? TOML.parsefile(joinpath(out, "summary.toml")) : Dict{String, Any}()
        caught = ok_run && expect(s)
        push!(runs, (label = label, ran = ok_run, ok = caught, wall = time() - t0, summary = s))
        println(rpad(label, 28), ok_run ? (caught ? "OK" : "UNEXPECTED") : "RUN FAILED",
                @sprintf("  %.0f s", time() - t0))
    end
    mkpath(root)
    scale = get(opts, "scale", "1")
    mscale = get(opts, "mutant-scale", "0.05")
    go("clean-AP", "AP", ["--scale", scale], s -> s["pass"])
    go("clean-SELFTEST", "SELFTEST", ["--scale", scale], s -> s["pass"])
    # DD1, finding of phase 0: ∇²f₂ uses T(0.06) where f₂ has T(0.01)·d³, a
    # constant written differently (relative 5.8e-17, invisible in Float64). The
    # battery must flag exactly that: constant band in e_exata (and e_df), the
    # gradient coherent with the Hessian, nothing else.
    go("clean-DD", "DD", ["--scale", scale], s -> begin
        f = s["flags"]
        f["const_band"] == 1 && f["exact_fail"] == 0 && f["grad_fail"] == 0 &&
            f["grad_const_band"] == 0 && f["e64_fail"] == 0 &&
            isempty(s["structural_failures"]) && isempty(s["ad_copy_failures"]) && s["probe_ok"]
    end)
    for (name, m) in sort(collect(MUTANTS); by = first)
        go("mutant-$name", "AP", ["--scale", mscale, "--problems", "AP1", "--mutant", name], m.expect)
    end
    io = IOBuffer()
    println(io, "# Battery validation — commit $commit7\n")
    println(io, "| Run | Result | Wall s | Flags / failures |")
    println(io, "| --- | --- | --- | --- |")
    for r in runs
        s = r.summary
        detail = isempty(s) ? "run failed (see log)" :
                 "pass=$(s["pass"]); flags $(filter(p -> p[2] > 0, s["flags"])); structural $(s["structural_failures"]); probe_ok=$(s["probe_ok"])"
        println(io, "| $(r.label) | $(r.ok ? "expected" : "UNEXPECTED") | $(round(Int, r.wall)) | $detail |")
    end
    println(io, "\nMutants:\n")
    for (name, m) in sort(collect(MUTANTS); by = first)
        println(io, "- `$name`: $(m.what)")
    end
    write(joinpath(root, "validation.md"), String(take!(io)))
    allok = all(r -> r.ok, runs)
    println(allok ? "VALIDATION OK" : "VALIDATION FAILED", "  ", joinpath(root, "validation.md"))
    exit(allok ? 0 : 1)
end

main(ARGS)
