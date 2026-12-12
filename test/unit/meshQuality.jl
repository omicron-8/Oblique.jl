# A mesh's quality ('src/meshes/meshQuality.jl'): checkMesh's figures on every
# OpenFOAM fixture, the ideal ones on the box and a uniform tree, and the same
# figures from a decomposed mesh as from the whole.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# What checkMesh reported of a fixture's quality, NaN where it did not.
function checkMeshQuality(name)
  log = read(joinpath(foamFixture(name), "checkMesh.log"), String)
  num(r) = (m = match(r, log); m === nothing ? NaN : parse(Float64, m.captures[1]))
  return (nonOrthogonality = num(r"non-orthogonality Max: (\S+)"),
          nonOrthogonalityMean = num(r"non-orthogonality Max: \S+ average: (\S+)"),
          skewness = num(r"Max skewness = (\S+)"),
          aspectRatio = num(r"Max aspect ratio = (\S+)"),
          volumeRatio = num(r"Face volume ratio : minimum: (\S+)"),
          volumeRatioMean = num(r"Face volume ratio : minimum: \S+\s+average: (\S+)"),
          minVolume = num(r"Min volume = (\S+?)\.\s"),
          maxVolume = num(r"Max volume = (\S+?)\.\s"),
          totalVolume = num(r"Total volume = (\S+?)\.\s"))
end

# Two figures alike to the digits checkMesh prints, or both at round-off of
# zero, where checkMesh's angle from an arccosine is 1e-6 degrees at most.
agrees(mine, theirs; zero = 1.0e-12) =
  isnan(theirs) || abs(mine - theirs) <= max(1.0e-12 * abs(theirs), zero)

@asfunction @testset "meshQuality: checkMesh's figures on every fixture" begin
  # Every fixture with a report: the non-orthogonality's largest angle and the
  # angle of its mean cosine, the largest skewness and aspect ratio, the
  # smallest and the mean volume ratio and the volumes, in 2D the areas times
  # the thickness. The statistics but skewness are over the internal faces and
  # one side of each cyclic pair, which checkMesh counts once.
  names = [n for n in sort(readdir(FOAM_FIXTURES)) if isfile(joinpath(foamFixture(n), "checkMesh.log"))]
  @test length(names) == 17
  @testset "$name" for name in names
    g = Oblique.readPolyMesh(foamFixture(name))
    q = Oblique.meshQuality(g)
    r = checkMeshQuality(name)
    h = g.dim == 2 ? foamThickness(name) : 1.0
    @test q.cells == length(Oblique.ownedCells(g))
    @test agrees(q.nonOrthogonality, r.nonOrthogonality; zero = 1.0e-5)
    @test agrees(q.nonOrthogonalityMean, r.nonOrthogonalityMean; zero = 1.0e-5)
    @test agrees(q.skewness, r.skewness)
    @test agrees(q.aspectRatio, r.aspectRatio)
    @test agrees(q.volumeRatio, r.volumeRatio)
    @test agrees(q.volumeRatioMean, r.volumeRatioMean)
    @test agrees(q.minVolume * h, r.minVolume) && agrees(q.maxVolume * h, r.maxVolume)
    @test agrees(q.totalVolume * h, r.totalVolume)
  end
end

@asfunction @testset "meshQuality: the box and a uniform tree are ideal" begin
  # Square and cubic cells: every face orthogonal and every volume ratio one
  # exactly, every aspect ratio one exactly, and the skewness at round-off; a
  # tree refined in one quarter has its coarse-fine faces' volume ratio a
  # quarter exactly, and skewness there.
  for g in (Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]),
            Oblique.CartesianGrid([4, 4, 4], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3),
            Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2))
    q = Oblique.meshQuality(g)
    @test q.nonOrthogonality == 0.0 && q.nonOrthogonalityMean == 0.0
    @test q.aspectRatio == 1.0
    @test q.volumeRatio == 1.0 && q.volumeRatioMean == 1.0
    @test q.skewness <= 1.0e-14
    @test q.totalVolume ≈ 1.0
  end
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> x[1] < 0.5 && x[2] < 0.5)
  q = Oblique.meshQuality(tree)
  @test q.volumeRatio == 0.25
  @test q.skewness > 0.1
  @test q.nonOrthogonality > 0
  @test occursin("face volume ratio  min 0.25", sprint(show, MIME"text/plain"(), q))
end

@asfunction @testset "meshQuality: decomposed, the whole mesh's figures" begin
  # On 4 ranks through LoopbackComm, a collective: the worst figures and the
  # places they are at the whole mesh's exactly, the counts too, and the means
  # and total volume to round-off; on polyhedra, and on periodic polyhedra,
  # whose cyclic faces each rank counts once with the whole.
  for name in ("dualCube8", "cyclicCube8")
    gg = Oblique.readPolyMesh(foamFixture(name))
    q0 = Oblique.meshQuality(gg)
    grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, 4); haloDepth = 2)
    qs = Vector{Any}(undef, 4)
    Oblique.lockstep(world) do r
      qs[r] = Oblique.meshQuality(grids[r])
    end
    for q in qs
      @test (q.cells, q.faces) == (q0.cells, q0.faces)
      @test (q.nonOrthogonality, q.skewness, q.aspectRatio, q.volumeRatio, q.minVolume, q.maxVolume) ==
            (q0.nonOrthogonality, q0.skewness, q0.aspectRatio, q0.volumeRatio, q0.minVolume, q0.maxVolume)
      @test (q.nonOrthogonalAt, q.skewAt, q.aspectAt, q.volumeRatioAt) ==
            (q0.nonOrthogonalAt, q0.skewAt, q0.aspectAt, q0.volumeRatioAt)
      @test isapprox(q.nonOrthogonalityMean, q0.nonOrthogonalityMean; rtol = 1.0e-13)
      @test isapprox(q.volumeRatioMean, q0.volumeRatioMean; rtol = 1.0e-13)
      @test isapprox(q.totalVolume, q0.totalVolume; rtol = 1.0e-13)
    end
  end
end
