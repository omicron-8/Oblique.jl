# Oblique test suite.
#
#   julia --project=. -e 'using Pkg; Pkg.test()'                     # via Pkg
#   julia --project=. test/runtests.jl                               # every file
#   OBLIQUE_TEST_GROUP=core julia --project=. test/runtests.jl       # a group
#   OBLIQUE_TEST_GROUP=grids,octree julia --project=. test/runtests.jl  # files, or groups and files
#   OBLIQUE_TEST_GROUP=execution:1/2 julia --project=. test/runtests.jl # a share of a file
#   julia --project=. test/shardtests.jl                             # the same files in several processes
#
# Small grids and short runs, one file per subsystem in test/unit. It complements
# the examples: the examples are the physics regression, these are the unit-level
# checks plus the scheme combinations no example covers (MUSCLMidpoint,
# Richtmyer, LaxFlux).
#
# Most of the time is compilation, which the '@testset' summary does not show.
# Each file is compiled when it is included, so the time printed as each file
# finishes is close to what it costs. '@asfunction' in unit/common.jl states the
# rule every new testset follows to keep compilation from growing.
#
# Several tests assert that a routine does NOT allocate per cell or per face.
# The bounds are deliberately loose: the point is to catch an allocation that
# scales with the grid, not to pin an exact byte count.

using Oblique
using Test, LinearAlgebra, SparseArrays

# The files, their order and their groups.
include(joinpath(@__DIR__, "testfiles.jl"))
include(joinpath(@__DIR__, "unit", "common.jl"))

@testset "Oblique" begin
  for entry in selectTestFiles(get(ENV, "OBLIQUE_TEST_GROUP", "all"))
    runTestFile(entry)
  end
end
