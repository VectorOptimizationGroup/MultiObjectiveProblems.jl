# Validation of the battery (phase 0, extended in step 1.6): clean runs on the
# Hessians registered before FEAT-001 (AP, DD) and on the synthetic self-test;
# a reduced clean ZDT1 run, whose Hessian truly overflows Float64 at S + 1 ulp
# (the probe must accept it); a reduced MGH16 run with nobj up to 100 (the DFf
# sample); then every mutant of mutants.jl. Each run is a separate process (one
# mutant per module). `progress.txt` in the output root lists the runs done.
#
#   julia --project=dev/hessian-battery dev/hessian-battery/validate.jl [--workers N] [--pin 0-11]
#         [--scale S] [--mutant-scale S] [--out DIR]
using TOML
using Printf
import MultiObjectiveProblems
include(joinpath(@__DIR__, "mutants.jl"))

# nobj > 10: DFf on 1, ⌈m/2⌉, m and 2 more, distinct; e_df exactly on those
function df_sample_ok(s)
    d = get(s, "df_sampled", Dict{String, Any}())
    isempty(d) && return false
    return all(values(d)) do v
        m, objs = v["nobj"], v["objectives"]
        m > 10 && length(objs) == 5 && allunique(objs) && all(o -> 1 <= o <= m, objs) &&
            issubset([1, cld(m, 2), m], objs) && v["with_e_df"] == objs
    end
end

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
    scale = get(opts, "scale", "1")
    mscale = get(opts, "mutant-scale", "0.05")
    plan = Any[
        ("clean-AP", "AP", ["--scale", scale], s -> s["pass"]),
        ("clean-SELFTEST", "SELFTEST", ["--scale", scale], s -> s["pass"]),
        # DD1: since the constants of ∇f₂ and ∇²f₂ are written as in f₂ (T(3)·T(0.01),
        # T(6)·T(0.01)), the Hessian is exact in BigFloat as well.
        ("clean-DD", "DD", ["--scale", scale], s -> s["pass"]),
        # ZDT1: ±Inf at S + 1 ulp where the true H₁₁ ~ x₁^(-3/2) overflows; must pass
        ("clean-ZDT1", "ZDT", ["--scale", mscale, "--problems", "ZDT1"],
         s -> s["pass"] && s["ulp_overflow_entries"] > 0),
        # MGH16: nobj ∈ {4, 5, 10, 20, 30, 50, 100}; DFf sample when nobj > 10
        ("sample-MGH16", "MGH", ["--scale", mscale, "--problems", "MGH16"],
         s -> s["pass"] && df_sample_ok(s)),
    ]
    for (name, m) in sort(collect(MUTANTS); by = first)
        push!(plan, ("mutant-$name", m.family, ["--scale", mscale, "--problems", m.problems, "--mutant", name], m.expect))
    end
    runs = Any[]
    t_all = time()
    mkpath(root)
    function progress(current)
        io = IOBuffer()
        println(io, "# Battery validation progress — commit $commit7")
        println(io, "updated: ", Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
        println(io, "runs: $(length(runs))/$(length(plan)); elapsed ", round(Int, time() - t_all), " s")
        isnothing(current) || println(io, "current: $current (its own progress.txt in $(joinpath(root, current)))")
        for r in runs
            println(io, rpad(r.label, 28), r.ran ? (r.ok ? "expected" : "UNEXPECTED") : "RUN FAILED",
                    "  ", round(Int, r.wall), " s")
        end
        write(joinpath(root, "progress.txt.tmp"), String(take!(io)))
        mv(joinpath(root, "progress.txt.tmp"), joinpath(root, "progress.txt"); force = true)
    end
    for (label, fam, extra, expect) in plan
        progress(label)
        out = joinpath(root, label)
        t0 = time()
        cmd = `$julia --project=$here $(joinpath(here, "run.jl")) $fam $common $extra --out $out`
        ok_run = success(pipeline(cmd; stdout = joinpath(root, "$label.log"), stderr = joinpath(root, "$label.log"), append = false))
        s = ok_run ? TOML.parsefile(joinpath(out, "summary.toml")) : Dict{String, Any}()
        caught = ok_run && expect(s)
        push!(runs, (label = label, ran = ok_run, ok = caught, wall = time() - t0, summary = s))
        println(rpad(label, 28), ok_run ? (caught ? "OK" : "UNEXPECTED") : "RUN FAILED",
                @sprintf("  %.0f s", time() - t0))
        flush(stdout)
    end
    progress(nothing)
    io = IOBuffer()
    println(io, "# Battery validation — commit $commit7\n")
    println(io, "| Run | Result | Wall s | Flags / failures |")
    println(io, "| --- | --- | --- | --- |")
    for r in runs
        s = r.summary
        detail = isempty(s) ? "run failed (see log)" :
                 "pass=$(s["pass"]); flags $(filter(p -> p[2] > 0, s["flags"])); structural $(s["structural_failures"]); " *
                 "probe_ok=$(s["probe_ok"]) $(s["probe_failures"]); S+ulp overflow entries $(s["ulp_overflow_entries"])"
        isempty(s) || isempty(s["df_sampled"]) ||
            (detail *= "; DFf sample " * join(["$k: $(v["objectives"])" for (k, v) in sort(collect(s["df_sampled"]); by = first)], ", "))
        println(io, "| $(r.label) | $(r.ok ? "expected" : "UNEXPECTED") | $(round(Int, r.wall)) | $detail |")
    end
    println(io, "\nMutants:\n")
    for (name, m) in sort(collect(MUTANTS); by = first)
        println(io, "- `$name` ($(m.problems)): $(m.what)")
    end
    write(joinpath(root, "validation.md"), String(take!(io)))
    allok = all(r -> r.ok, runs)
    println(allok ? "VALIDATION OK" : "VALIDATION FAILED", "  ", joinpath(root, "validation.md"))
    exit(allok ? 0 : 1)
end

main(ARGS)
