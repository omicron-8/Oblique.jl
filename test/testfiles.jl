# The unit suite's files and groups, which test/runtests.jl runs in one process
# and test/shardtests.jl spreads over several. It loads nothing.
#
# An entry names a file, 'execution', or a share of one, 'execution:2/3': the
# second of every three of its top-level testsets, counted in the file's order
# ('@asfunction' in unit/common.jl). The shares 1/n to n/n together run the file
# once.

# The files bottom up by the layer of 'src' each tests, after the tree as a whole,
# so the first file to fail is the lowest layer that is broken.
const TEST_FILES = [
  "sourceTree",                                          # the tree as a whole
  "utilities",                                           # utility
  "geometry",                                            # geometry
  "execution", "deviceViews",                            # backends
  "parallel",                                            # parallel
  "linearSolvers", "stiff",                              # solvers
  "grids", "polyMesh", "fluentMesh", "blockMesh", "cellOrdering", "meshQuality", "octree", "octreeParallel",   # meshes
  "cutCells", "cutCellsParallel",
  "gradients", "boundaries", "nonReflecting",            # space
  "euler", "fluxes", "quadratic", "pointValueFD", "viscous", "subgrid", "scalars", "diffusion", "cutCellsDiffusion",  # physics
  "importedMeshes", "ducts", "gradedBox", "burgers", "incompressible", "lowMach", "convectiveOutlet", "kEquation",
  "lagrangianAverage", "wallModels", "conjugateWall", "recycling", "multigrid",
  "output", "restart", "turbulence", "mechanisms", "mixture", "kineticTheory", "kinetics", "kineticsFlow", "reactor", "frozenMixture", "mixtureTransport",
  "thermallyPerfect", "doubleFlux",   # io
  "integrator", "fields", "split", "detonation", "reviewFixes"]    # time

# 'core' is the quick group, run with test/reference/compare.jl after every
# change: the unit checks whose failure the reference cases would not name. The
# rest is covered end to end by those cases and runs in 'all'.
# 'threads' is what test/threadtests.jl runs at more than one thread: every other
# file runs its loops through SerialExec, which starts no thread. 'mpi' is the
# decomposition logic on LoopbackComm; test/mpitests.jl adds the transport. 'gpu'
# is what can be said about a device without one; test/gputests.jl runs on one.
const TEST_GROUPS = Dict(
  "all"     => TEST_FILES,
  "core"    => ["sourceTree", "utilities", "geometry", "linearSolvers", "stiff", "grids", "polyMesh",
                "fluentMesh", "blockMesh", "cellOrdering", "meshQuality", "gradients", "boundaries", "nonReflecting", "fluxes", "quadratic",
                "pointValueFD", "viscous", "subgrid", "scalars", "diffusion",
                "importedMeshes", "ducts", "gradedBox", "burgers",
                "incompressible", "lowMach", "convectiveOutlet", "kEquation", "lagrangianAverage", "wallModels", "conjugateWall",
                "recycling", "multigrid",
                "restart", "turbulence", "mechanisms", "mixture", "kineticTheory", "kinetics",
                "integrator", "fields",
                "reviewFixes"],
  "threads" => ["execution"],
  "mpi"     => ["parallel", "octreeParallel", "cutCellsParallel"],
  "gpu"     => ["deviceViews"])

# A file's name and its share (k, n) from an entry.
function testShare(entry)
  name, share = occursin(':', entry) ? split(entry, ':'; limit = 2) : (entry, "1/1")
  k, n = parse.(Int, split(share, '/'))
  (name in TEST_FILES && 1 <= k <= n) ||
    error("OBLIQUE_TEST_GROUP: '", entry, "' is neither a file (", join(TEST_FILES, ", "),
          ") nor a share of one, as 'execution:1/2'.")
  return String(name), (k, n)
end

# The entries a comma-separated list of groups, files and shares names, each once.
function selectTestFiles(spec)
  entries = String[]
  for s in strip.(split(spec, ','))
    if haskey(TEST_GROUPS, s)
      append!(entries, TEST_GROUPS[s])
    elseif s in TEST_FILES || occursin(':', s)
      testShare(s)
      push!(entries, s)
    else
      error("OBLIQUE_TEST_GROUP: '", s, "' is neither a group (",
            join(sort!(collect(keys(TEST_GROUPS))), ", "), ") nor a file (",
            join(TEST_FILES, ", "), ").")
    end
  end
  return unique(entries)
end
