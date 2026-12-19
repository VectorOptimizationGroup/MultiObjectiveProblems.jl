using Documenter
using DocumenterCitations
using MultiObjectiveProblems

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib");
    style = :numeric,
)

makedocs(
    sitename = "MultiObjectiveProblems.jl",
    modules = [MultiObjectiveProblems],
    plugins = [bib],
    checkdocs = :exports,
    format = Documenter.HTML(
        prettyurls = true,
        edit_link = nothing,
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => [
            "Installation" => "installation.md",
            "Quick Start" => "quickstart.md",
        ],
        "Guides" => [
            "Evaluation and Derivatives" => "guides/evaluation.md",
            "Catalog and Metadata" => "guides/catalog.md",
            "Derivatives: Origin and Verification" => "guides/derivatives.md",
        ],
        "Problem Families" => [
            "Overview" => "problems/index.md",
            "AAS" => "problems/aas.md",
            "AP" => "problems/ap.md",
            "BK" => "problems/bk.md",
            "DD" => "problems/dd.md",
            "DGO" => "problems/dgo.md",
            "DTLZ" => "problems/dtlz.md",
            "FA" => "problems/fa.md",
            "Far" => "problems/far.md",
            "FDS" => "problems/fds.md",
            "FF" => "problems/ff.md",
            "Hil" => "problems/hil.md",
            "IKK" => "problems/ikk.md",
            "IM" => "problems/im.md",
            "JOS" => "problems/jos.md",
            "KW" => "problems/kw.md",
            "LE" => "problems/le.md",
            "Lov" => "problems/lov.md",
            "LTDZ" => "problems/ltdz.md",
            "MGH" => "problems/mgh.md",
            "MHHM" => "problems/mhhm.md",
            "MLF" => "problems/mlf.md",
            "MMR" => "problems/mmr.md",
            "PNR" => "problems/pnr.md",
            "QV" => "problems/qv.md",
            "SD" => "problems/sd.md",
            "SK" => "problems/sk.md",
            "SLC" => "problems/slc.md",
            "SLCDT" => "problems/slcdt.md",
            "SP" => "problems/sp.md",
            "SSFYY" => "problems/ssfyy.md",
            "TKLY" => "problems/tkly.md",
            "Toi" => "problems/toi.md",
            "VU" => "problems/vu.md",
            "VV" => "problems/vv.md",
            "ZDT" => "problems/zdt.md",
            "ZLT" => "problems/zlt.md",
        ],
        "API Reference" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(
    repo = "github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl.git",
    devbranch = "main",
)
