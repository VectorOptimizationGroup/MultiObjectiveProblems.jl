# Hessian battery entry point (FEAT-001). Outside Pkg.test() and CI.
#
#   julia --project=dev/hessian-battery dev/hessian-battery/run.jl FAMILY [options]
#
# FAMILY is a name (families/<FAMILY>.jl) or a path. Options:
#   --workers N        worker processes (one per physical core; default 0 = in-process)
#   --pin 0-11         pin worker k to CPU k of this list with taskset (Linux)
#   --scale S          multiply the number of random points (default 1)
#   --problems A,B     restrict to these problems of the family
#   --mutant NAME      apply mutant NAME from mutants.jl to a copy of src/ (validation only)
#   --out DIR          output directory (default results/<FAMILY>/<commit7>[-<mutant>])
#   --heap GB          --heap-size-hint of each worker (default 4)
#   --rss-limit GB     kill a worker whose RSS exceeds this (default 16)
#   --progress S       rewrite DIR/progress.txt every S seconds (default 30)
using HessianBattery
import MultiObjectiveProblems

function parse_cpus(s)
    out = Int[]
    for part in split(s, ',')
        if occursin('-', part)
            a, b = parse.(Int, split(part, '-'))
            append!(out, a:b)
        else
            push!(out, parse(Int, part))
        end
    end
    return out
end

function main(args)
    isempty(args) && error("usage: run.jl FAMILY [options]")
    fam = args[1]
    opts = Dict{String, String}()
    k = 2
    while k <= length(args)
        startswith(args[k], "--") || error("bad option $(args[k])")
        opts[args[k][3:end]] = args[k + 1]
        k += 2
    end
    here = @__DIR__
    famfile = isfile(fam) ? fam : joinpath(here, "families", "$(fam).jl")
    isfile(famfile) || error("family file not found: $famfile")
    famname = splitext(basename(famfile))[1]
    mutant = nothing
    if haskey(opts, "mutant")
        include(joinpath(here, "mutants.jl"))
        mutant = MUTANTS[opts["mutant"]]
    end
    repo = pkgdir(MultiObjectiveProblems)
    commit7 = strip(read(`git -C $repo rev-parse --short=7 HEAD`, String))
    tag = isnothing(mutant) ? commit7 : "$(commit7)-mutant-$(mutant.name)"
    out = get(opts, "out", joinpath(here, "results", famname, tag))
    problems = haskey(opts, "problems") ? String.(split(opts["problems"], ',')) : nothing
    rep = HessianBattery.run_battery(;
        family = famfile, out = out,
        nworkers = parse(Int, get(opts, "workers", "0")),
        pin = haskey(opts, "pin") ? parse_cpus(opts["pin"]) : nothing,
        scale = parse(Float64, get(opts, "scale", "1")),
        mutant = mutant, problems = problems,
        heap_gb = parse(Int, get(opts, "heap", "4")),
        rss_limit_gb = parse(Int, get(opts, "rss-limit", "16")),
        progress = parse(Float64, get(opts, "progress", "30")))
    println("verdict: ", rep["pass"] ? "PASS" : "FAIL", "  report: ", joinpath(out, "report.md"))
    return rep
end

main(ARGS)
