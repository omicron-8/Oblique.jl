# Builds the documentation into docs/build:
#
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # once
#     julia --project=docs docs/make.jl
#
# The docs environment holds Documenter, DocumenterCitations and Oblique (by
# path); open docs/build/index.html in a browser. On GitHub Actions
# (.github/workflows/docs.yml) the build is also published to the gh-pages
# branch, which GitHub Pages serves; a local build publishes nothing.

using Documenter, DocumenterCitations, Oblique

const BIBLIOGRAPHY = CitationBibliography(joinpath(@__DIR__, "src", "references.bib");
                                          style = :authoryear)

const PAGES = [
  "Home" => "index.md",
  "Getting started" => ["getting-started/running.md", "getting-started/first-run.md",
                        "getting-started/anatomy.md", "getting-started/examples.md"],
  "Guide" => [
    "The problem" => ["guide/compressible.md", "guide/chemistry.md", "guide/finite-volume.md",
                      "guide/finite-difference.md", "guide/incompressible.md", "guide/low-mach.md",
                      "guide/heat.md", "guide/burgers.md"],
    "The grid"    => ["guide/meshes.md", "guide/boundaries.md", "guide/bodies.md",
                      "guide/adaptation.md"],
    "The run"     => ["guide/running.md", "guide/turbulence.md", "guide/marching.md",
                      "guide/linear-solvers.md",
                      "guide/fields.md", "guide/output.md"],
    "guide/parallel.md",
  ],
  "Methods" => ["methods/finite-volume.md", "methods/fluxes.md", "methods/reconstruction.md",
                "methods/boundaries.md", "methods/transport.md", "methods/chemistry.md", "methods/subgrid.md", "methods/wall-models.md",
                "methods/finite-difference.md",
                "methods/time.md", "methods/incompressible.md", "methods/low-mach.md",
                "methods/solvers.md",
                "methods/embedded.md", "methods/adaptation.md"],
  "API reference" => ["Overview" => "api/index.md", "api/problem.md", "api/spaces.md", "api/grids.md",
                      "api/boundaries.md", "api/bodies.md", "api/adaptation.md", "api/run.md",
                      "api/solvers.md", "api/output.md", "api/parallel.md"],
  "Developer guide" => ["developer/architecture.md", "developer/meshes.md",
                        "developer/execution.md", "developer/parallel.md", "developer/io.md",
                        "developer/adding-a-physics.md", "developer/testing.md"],
  "References" => "references.md",
]

makedocs(; sitename = "Oblique", modules = [Oblique], pages = PAGES, plugins = [BIBLIOGRAPHY],
         format = Documenter.HTML(; prettyurls = false, mathengine = Documenter.KaTeX(),
                                  edit_link = nothing, repolink = "https://github.com/omicron-8/Oblique.jl", inventory_version = "dev",
                                  size_threshold_warn = 400_000,
                                  size_threshold = 800_000),
         remotes = nothing, doctest = false, checkdocs = :public,
         warnonly = false)

if get(ENV, "GITHUB_ACTIONS", "false") == "true"
  deploydocs(; repo = "github.com/omicron-8/Oblique.jl.git", devbranch = "main",
             push_preview = false)
end
