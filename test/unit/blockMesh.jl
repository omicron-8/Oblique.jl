# The block mesher ('src/meshes/blockMesh.jl'): meshes of blocks made as
# OpenFOAM's blockMesh makes them, against the box, the structured importer,
# the duct's front end, OpenFOAM's own blockMesh meshes in test/data/openfoam
# and the forward step's tutorial mesh, and the descriptions it refuses.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const FORWARD_STEP_MESH = normpath(joinpath(@__DIR__, "..", "..", "examples", "meshes", "forwardStep"))

# The forward step's three blocks, as OpenFOAM's tutorial states them, at 'n'
# cells a unit length.
function forwardStepBlocks(n = 80)
  v = [0.0 0.0; 0.6 0.0; 0.0 0.2; 0.6 0.2; 3.0 0.2; 0.0 1.0; 0.6 1.0; 3.0 1.0]
  return Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 4, 3), (6n ÷ 10, 2n ÷ 10)),
                           Oblique.MeshBlock((3, 4, 7, 6), (6n ÷ 10, 8n ÷ 10)),
                           Oblique.MeshBlock((4, 5, 8, 7), (24n ÷ 10, 8n ÷ 10))];
                       patches = [:inlet    => [(1, 3), (3, 6)],
                                  :outlet   => [(5, 8)],
                                  :bottom   => [(1, 2)],
                                  :top      => [(6, 7), (7, 8)],
                                  :obstacle => [(2, 4), (4, 5)]])
end

# The points of a lattice, one row each, the first axis fastest.
latticeCorners(axes...) = permutedims(reduce(hcat, [collect(p) for p in Iterators.product(axes...)]))

# The largest imbalance of a cell's area vectors, each out of it, over the sum
# of its faces' areas.
function worstOpenCell(g)
  worst = 0.0
  for c = 1 : g.nInteriorCells
    s, mags = zeros(g.dim), 0.0
    for i = 1 : Oblique.nCellFaces(g, c)
      f, sg = Oblique.cellFace(g, c, i)
      s .+= sg .* g.faceArea[f] .* view(g.faceNormal, f, :)
      mags += g.faceArea[f]
    end
    worst = max(worst, maximum(abs, s) / mags)
  end
  return worst
end

# Each cell's centroid and volume, one row each, sorted, for meshes that hold
# the same cells in another order.
sortedCells(g) = sortslices([g.cellCentroid[1:g.nInteriorCells, :] g.cellVolume[1:g.nInteriorCells]];
                            dims = 1)

@asfunction @testset "blockMesh: an edge's division" begin
  # One section: the cells a geometric progression whose last is 'ratio' times
  # its first, uniform at a ratio of one, and read from the other end the
  # division by the inverse ratio.
  for n in (1, 2, 7, 40), R in (1.0, 4.0, 0.2)
    lam = Oblique.gradedDivision(Oblique.Grading(R), n)
    h   = diff(lam)
    @test lam[1] == 0.0 && lam[end] == 1.0
    @test all(>(0), h)
    n > 1 && @test isapprox(h[end] / h[1], R; rtol = 1.0e-12)
    n > 2 && @test maximum(abs, h[2:end] ./ h[1:end-1] .- R^(1 / (n - 1))) <= 1.0e-12
    @test maximum(abs, lam .- Oblique.reversedDivision(Oblique.gradedDivision(Oblique.Grading(1 / R), n))) <=
          1.0e-15
  end
  @test Oblique.gradedDivision(Oblique.Grading(1.0), 8) == [i / 8 for i = 0:8]

  # Several sections: each its share of the length and of the cells, graded
  # within itself, the fractions relative.
  g = Oblique.Grading([(1, 1, 4), (1, 1, 0.25)])
  @test g.sections == [(0.5, 0.5, 4.0), (0.5, 0.5, 0.25)]
  lam = Oblique.gradedDivision(g, 20)
  h   = diff(lam)
  @test isapprox(lam[11], 0.5; atol = 1.0e-15) && isapprox(lam[21], 1.0; atol = 1.0e-15)
  @test isapprox(h[10] / h[1], 4.0; rtol = 1.0e-12) && isapprox(h[20] / h[11], 0.25; rtol = 1.0e-12)
  @test maximum(abs, lam .+ reverse(lam) .- 1) <= 1.0e-15

  # OpenFOAM's rounding: a section's cells its fraction rounded, the largest
  # share, the first of equals, taking what rounding leaves.
  three = Oblique.Grading([(1, 1, 1), (1, 1, 1), (1, 1, 1)])
  h = diff(Oblique.gradedDivision(three, 10))
  @test all(x -> isapprox(x, 1 / 12; rtol = 1.0e-12), h[1:4])
  @test all(x -> isapprox(x, 1 / 9; rtol = 1.0e-12), h[5:10])
  @test Oblique.gradedDivision(three, 2) == [0.0, 0.5, 1.0]        # fewer cells than sections

  @test occursin("positive", refusalOf(() -> Oblique.Grading(0.0)))
  @test occursin("positive", refusalOf(() -> Oblique.Grading([(0, 1, 1)])))
  @test occursin("(length, cells, ratio)", refusalOf(() -> Oblique.Grading([(1, 1)])))
  @test occursin("one section", refusalOf(() -> Oblique.Grading([])))
  @test occursin("gets none of 10",
                 refusalOf(() -> Oblique.gradedDivision(Oblique.Grading([(1, 0.01, 1), (1, 0.99, 1)]), 10)))
end

@asfunction @testset "blockMesh: one block is the box" begin
  # One block of uniform cells is the box of the same cells in 1D, 2D and 3D:
  # every cell's volume and centroid to round-off, in the box's order, and its
  # boundary the one group no patch names.
  for (x0, x1, n) in (([0.5], [2.0], (12,)), ([0.0, -1.0], [2.0, 0.5], (8, 6)),
                      ([0.0, 0.0, 0.0], [1.0, 2.0, 0.5], (4, 6, 3)))
    D   = length(x0)
    g   = Oblique.UnstructGrid(Oblique.BlockMesh(boxCorners(x0, x1), [Oblique.MeshBlock(Tuple(1:2^D), n)]))
    box = Oblique.CartesianGrid(collect(n), x0, x1)
    own = Oblique.ownedCells(box)
    @test g.nInteriorCells == length(own) == prod(n)
    @test maximum(abs(g.cellVolume[c] - Oblique.cellVolume(box, b)) for (c, b) in enumerate(own)) <=
          1.0e-14 * maximum(g.cellVolume)
    @test maximum(maximum(abs, g.cellCentroid[c, :] .- Oblique.cellCentroid(box, b))
                  for (c, b) in enumerate(own)) <= 1.0e-14 * maximum(abs, [x0; x1])
    @test collect(keys(g.boundaryGroup)) == [:defaultFaces]
    @test length(g.boundaryGroup[:defaultFaces].bface) ==
          sum(2 * prod(n[a] for a = 1:D if a != d; init = 1) for d = 1:D)
    @test worstOpenCell(g) <= 1.0e-15
  end
end

@asfunction @testset "blockMesh: a 2D block is the structured importer's" begin
  # A graded block with its corners moved: the importer given the same points
  # makes the same cells bit for bit, and the same faces.
  v    = [0.0 0.0; 2.0 0.3; 2.5 1.8; -0.2 1.0]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 3, 4), (7, 5);
                                         grading = (3.0, [(1, 1, 2), (1, 1, 0.5)]))])
  g  = Oblique.UnstructGrid(mesh)
  vc = [g.vertCoord[i + (j - 1) * 8, d] for i = 1:8, j = 1:6, d = 1:2]
  h  = Oblique.UnstructGrid(vc)
  n  = g.nInteriorCells
  @test n == h.nInteriorCells == 35
  @test g.cellVolume[1:n] == h.cellVolume[1:n]
  @test g.cellCentroid[1:n, :] == h.cellCentroid[1:n, :]
  faceRows(m) = sortslices([m.faceCentroid m.faceArea]; dims = 1)
  @test faceRows(g) == faceRows(h)
  @test worstOpenCell(g) <= 1.0e-15
end

@asfunction @testset "blockMesh: a 1D mesh is the duct's" begin
  # Two graded 1D blocks end to end hand the builder the lists that
  # 'UnstructGrid(x; area)' does for their points: the grids equal in every
  # array, with a section and without.
  mesh = Oblique.BlockMesh([0.0, 1.0, 3.0],
                       [Oblique.MeshBlock((1, 2), 10; grading = 4.0),
                        Oblique.MeshBlock((2, 3), 16; grading = [(1, 1, 0.5), (1, 1, 2)])];
                       patches = [:left => [1], :right => [3]])
  for area in (nothing, x -> 1 + (x - 1)^2)
    g = Oblique.UnstructGrid(mesh; area = area)
    x = g.vertCoord[:, 1]
    @test length(x) == 27 && issorted(x)
    @test sameGrid(g, Oblique.UnstructGrid(x; area = area))
  end
end

@asfunction @testset "blockMesh: OpenFOAM's blockMesh meshes" begin
  # The fixtures' blockMeshDicts and the forward step's stated here, their
  # corners counted from 1: each grid the one read from OpenFOAM's files cell by
  # cell, volumes and centroids to round-off, and each patch the same faces in
  # the same order. OpenFOAM wrote the forward step's points to twelve
  # significant digits or so, which is the tolerance.
  boxSides = [(1, 5, 8, 4), (2, 3, 7, 6), (1, 2, 6, 5), (4, 8, 7, 3), (1, 4, 3, 2), (5, 6, 7, 8)]
  cases = [
    ("cavity2D",
     Oblique.BlockMesh(0.1 .* [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0], [Oblique.MeshBlock((1, 2, 3, 4), (20, 20))];
                   patches = [:movingWall => [(4, 3)], :fixedWalls => [(1, 4), (3, 2), (2, 1)]]),
     foamFixture("cavity2D")),
    ("box3D",
     Oblique.BlockMesh(boxCorners([0.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                   [Oblique.MeshBlock(Tuple(1:8), (8, 6, 5); grading = (2, 0.5, 3))];
                   patches = [n => [s] for (n, s) in zip((:xmin, :xmax, :ymin, :ymax, :zmin, :zmax),
                                                         boxSides)]),
     foamFixture("box3D")),
    ("uniformBox3D",
     Oblique.BlockMesh(boxCorners([0.0, 0.0, 0.0], [1.5, 1.25, 1.0]), [Oblique.MeshBlock(Tuple(1:8), (6, 5, 4))];
                   patches = [n => [s] for (n, s) in zip((:left, :right, :bottom, :top, :front, :back),
                                                         boxSides)]),
     foamFixture("uniformBox3D")),
    ("forwardStep", forwardStepBlocks(80), FORWARD_STEP_MESH)]
  @testset "$name" for (name, mesh, dir) in cases
    g, f = Oblique.UnstructGrid(mesh), Oblique.readPolyMesh(dir)
    n = f.nInteriorCells
    L = maximum(abs, f.vertCoord)
    @test g.nInteriorCells == n
    @test maximum(abs.(g.cellVolume[1:n] .- f.cellVolume[1:n])) <= 1.0e-11 * maximum(f.cellVolume)
    @test maximum(abs.(g.cellCentroid[1:n, :] .- f.cellCentroid[1:n, :])) <= 1.0e-11 * L
    @test collect(keys(g.boundaryGroup)) == collect(keys(f.boundaryGroup))
    for (pname, group) in f.boundaryGroup
      mine = g.boundaryGroup[pname]
      @test length(mine.bface) == length(group.bface)
      @test maximum(abs.(g.faceCentroid[collect(mine.bface), :] .-
                         f.faceCentroid[collect(group.bface), :])) <= 1.0e-11 * L
    end
    @test worstOpenCell(g) <= 1.0e-15
  end
end

# The 24 rotations of a cube, as signed permutations of its axes.
function cubeRotations()
  rotations = Matrix{Int}[]
  for p in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)),
      s in Iterators.product((-1, 1), (-1, 1), (-1, 1))
    R = zeros(Int, 3, 3)
    for a = 1:3
      R[a, p[a]] = s[a]
    end
    round(Int, det(R)) == 1 && push!(rotations, R)
  end
  return rotations
end

# A block's corners listed from another of its corners: the corner at local
# place k becomes the one 'R' carries it to, so the block keeps its handedness.
function rotatedCorners(corners, R)
  D = size(R, 1)
  place(k) = 2 .* collect(Oblique._cornerBits(Val(D), k)) .- 1
  return ntuple(k -> corners[findfirst(m -> place(m) == R * place(k), 1:2^D)], 2^D)
end

@asfunction @testset "blockMesh: blocks join in every orientation" begin
  # Two blocks side by side, the second listed from each of its corners in turn
  # (four ways in 2D, the cube's 24 rotations in 3D), and four blocks in 2D each
  # turned its own way: the cells of the one block over the same box, and its
  # count of internal faces.
  one2 = Oblique.UnstructGrid(Oblique.BlockMesh(boxCorners([0.0, 0.0], [2.0, 1.0]),
                                        [Oblique.MeshBlock((1, 2, 3, 4), (4, 2))]))
  v2   = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0; 2.0 0.0; 2.0 1.0]
  turns2 = [[0 -1; 1 0]^q for q = 0:3]
  for R in turns2
    g = Oblique.UnstructGrid(Oblique.BlockMesh(v2, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2)),
                                            Oblique.MeshBlock(rotatedCorners((2, 5, 6, 3), R), (2, 2))]))
    @test maximum(abs, sortedCells(g) .- sortedCells(one2)) <= 1.0e-15
    @test g.nInternalFaces == one2.nInternalFaces
  end
  v4 = latticeCorners((0.0, 1.0, 2.0), (0.0, 0.5, 1.0))        # corner (i, j) is i + 3(j - 1)
  c(i, j) = i + 3 * (j - 1)
  quads = [(c(i, j), c(i + 1, j), c(i + 1, j + 1), c(i, j + 1)) for j = 1:2 for i = 1:2]
  # a block turned a quarter runs its first axis along the short side
  g4 = Oblique.UnstructGrid(Oblique.BlockMesh(v4, [Oblique.MeshBlock(rotatedCorners(q, turns2[k]),
                                                         isodd(k) ? (2, 1) : (1, 2))
                                           for (k, q) in enumerate(quads)]))
  @test maximum(abs, sortedCells(g4) .- sortedCells(one2)) <= 1.0e-15
  @test g4.nInternalFaces == one2.nInternalFaces

  one3 = Oblique.UnstructGrid(Oblique.BlockMesh(boxCorners([0.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                                        [Oblique.MeshBlock(Tuple(1:8), (4, 2, 2))]))
  v3    = [boxCorners([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]); boxCorners([1.0, 0.0, 0.0], [2.0, 1.0, 1.0])]
  right = (2, 10, 11, 3, 6, 14, 15, 7)       # the second cube's corners, its left face the first's right
  @test v3[[right...], :] == boxCorners([1.0, 0.0, 0.0], [2.0, 1.0, 1.0])
  rotations = cubeRotations()
  @test length(rotations) == 24
  same = 0
  for R in rotations
    g = Oblique.UnstructGrid(Oblique.BlockMesh(v3, [Oblique.MeshBlock(Tuple(1:8), (2, 2, 2)),
                                            Oblique.MeshBlock(rotatedCorners(right, R), (2, 2, 2))]))
    same += maximum(abs, sortedCells(g) .- sortedCells(one3)) <= 1.0e-15 &&
            g.nInternalFaces == one3.nInternalFaces && worstOpenCell(g) <= 1.0e-15
  end
  @test same == 24
end

@asfunction @testset "blockMesh: skewed blocks are closed and fill their box" begin
  # The eight blocks of a unit cube whose shared corner is moved, OpenFOAM's
  # 'dualCube8' before the dual: every hexahedron closed, every face's normal
  # from L to R, and the cells' volumes summing to the cube's.
  v = latticeCorners((0.0, 0.5, 1.0), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
  v[14, :] = [0.58, 0.44, 0.53]
  c(i, j, k) = i + 3 * (j - 1) + 9 * (k - 1)
  blocks = [Oblique.MeshBlock((c(i, j, k), c(i + 1, j, k), c(i + 1, j + 1, k), c(i, j + 1, k),
                           c(i, j, k + 1), c(i + 1, j, k + 1), c(i + 1, j + 1, k + 1), c(i, j + 1, k + 1)),
                          (4, 4, 4)) for k = 1:2 for j = 1:2 for i = 1:2]
  g = Oblique.UnstructGrid(Oblique.BlockMesh(v, blocks))
  @test g.nInteriorCells == 512
  @test isapprox(sum(g.cellVolume[1:512]), 1.0; rtol = 1.0e-14)
  @test worstOpenCell(g) <= 1.0e-15
  @test all(f -> dot(view(g.faceNormal, f, :),
                     view(g.cellCentroid, g.RCell[f], :) - view(g.cellCentroid, g.LCell[f], :)) > 0,
            1:g.nFaces)
  @test length(g.boundaryGroup[:defaultFaces].bface) == 6 * 64
end

@asfunction @testset "blockMesh: what a description must be" begin
  sq = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
  two = [sq; 2.0 0.0; 2.0 1.0]                                  # two squares sharing corners 2 and 3
  @test occursin("repeat one", refusalOf(() -> Oblique.MeshBlock((1, 2, 2, 3), (2, 2))))
  @test occursin("has 4 corners", refusalOf(() -> Oblique.MeshBlock((1, 2, 3), (2, 2))))
  @test occursin("not all positive", refusalOf(() -> Oblique.MeshBlock((1, 2, 3, 4), (2, 0))))
  @test occursin("for each of its axes",
                 refusalOf(() -> Oblique.MeshBlock((1, 2, 3, 4), (2, 2); grading = (1, 2, 3))))
  @test occursin("neither", refusalOf(() -> Oblique.MeshBlock((1, 2, 3, 4), (2, 2); grading = "x")))
  @test occursin("names corner 9", refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 9), (2, 2))])))
  @test occursin("is 2D and the corners are 3D",
                 refusalOf(() -> Oblique.BlockMesh([sq zeros(4)], [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))])))
  @test occursin("no blocks", refusalOf(() -> Oblique.BlockMesh(sq, Oblique.MeshBlock{2,4}[])))

  # Blocks sharing an edge divide it alike: the same count, and the same
  # grading read from one end, which a block running the other way states as
  # the inverse ratio.
  @test occursin("divide it into 4 and 3 cells",
                 refusalOf(() -> Oblique.BlockMesh(two, [Oblique.MeshBlock((1, 2, 3, 4), (2, 4)),
                                                     Oblique.MeshBlock((2, 5, 6, 3), (2, 3))])))
  @test occursin("grade it differently",
                 refusalOf(() -> Oblique.BlockMesh(two, [Oblique.MeshBlock((1, 2, 3, 4), (2, 4); grading = (1, 2)),
                                                     Oblique.MeshBlock((2, 5, 6, 3), (2, 4); grading = (1, 3))])))
  @test occursin("grade it differently",
                 refusalOf(() -> Oblique.BlockMesh(two, [Oblique.MeshBlock((1, 2, 3, 4), (2, 4); grading = (1, 2)),
                                                     Oblique.MeshBlock((3, 2, 5, 6), (4, 2); grading = (2, 1))])))
  joined = Oblique.UnstructGrid(Oblique.BlockMesh(two, [Oblique.MeshBlock((1, 2, 3, 4), (2, 4); grading = (1, 2)),
                                                Oblique.MeshBlock((3, 2, 5, 6), (4, 2); grading = (0.5, 1))]))
  @test joined.nInteriorCells == 16 && worstOpenCell(joined) <= 1.0e-15

  # A side joins two blocks at most, and two blocks are not one block twice.
  three = [sq; 0.5 -1.0; 0.0 -1.0; 0.5 2.0; 0.0 2.0]
  @test occursin("belongs to blocks 1, 2 and 3",
                 refusalOf(() -> Oblique.BlockMesh(three, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2)),
                                                       Oblique.MeshBlock((2, 1, 5, 6), (2, 2)),
                                                       Oblique.MeshBlock((1, 2, 7, 8), (2, 2))])))
  @test occursin("have the same corners",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2)),
                                                    Oblique.MeshBlock((2, 3, 4, 1), (2, 2))])))

  # A patch names boundary sides of blocks, each once, and not the default
  # group's name.
  @test occursin("which is no block's",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))];
                                               patches = [:wall => [(1, 3)]])))
  @test occursin("lies between blocks 1 and 2",
                 refusalOf(() -> Oblique.BlockMesh(two, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2)),
                                                     Oblique.MeshBlock((2, 5, 6, 3), (2, 2))];
                                               patches = [:wall => [(2, 3)]])))
  @test occursin("is named by :a and by :b",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))];
                                               patches = [:a => [(1, 2)], :b => [(2, 1)]])))
  @test occursin("two patches are named :a",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))];
                                               patches = [:a => [(1, 2)], :a => [(2, 3)]])))
  @test occursin("give 'defaultPatch' another name",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))];
                                               patches = [:defaultFaces => [(1, 2)]])))
  @test occursin("is two corners",
                 refusalOf(() -> Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))];
                                               patches = [:a => [(1, 2, 3)]])))

  # Blocks meant to join share their corners. Two boundary sides in one place
  # are refused unless both are named, the two faces of a wall.
  apart = [sq; 1.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 1.0]
  apartBlocks = [Oblique.MeshBlock((1, 2, 3, 4), (2, 2)), Oblique.MeshBlock((5, 6, 7, 8), (2, 2))]
  @test occursin("touch along a side",
                 refusalOf(() -> Oblique.BlockMesh(apart, apartBlocks; patches = [:a => [(2, 3)]])))
  wall = Oblique.UnstructGrid(Oblique.BlockMesh(apart, apartBlocks;
                                        patches = [:a => [(2, 3)], :b => [(5, 8)]]))
  @test wall.nInternalFaces == 8 && length(wall.boundaryGroup[:a].bface) == 2
  @test wall.faceCentroid[collect(wall.boundaryGroup[:a].bface), :] ==
        wall.faceCentroid[collect(wall.boundaryGroup[:b].bface), :]

  # A block runs as blockMesh's blocks run, and every cell has a volume.
  @test occursin("inside out: its corners (1, 4, 3, 2) run clockwise",
                 refusalOf(() -> Oblique.UnstructGrid(Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 4, 3, 2), (2, 2))]))))
  @test occursin("left-handed",
                 refusalOf(() -> Oblique.UnstructGrid(Oblique.BlockMesh(boxCorners(zeros(3), ones(3)),
                                                                [Oblique.MeshBlock((1, 4, 3, 2, 5, 8, 7, 6), (2, 2, 2))]))))
  @test occursin("against the axis",
                 refusalOf(() -> Oblique.UnstructGrid(Oblique.BlockMesh([1.0, 0.0], [Oblique.MeshBlock((1, 2), 4)]))))
  @test occursin("has no volume",
                 refusalOf(() -> Oblique.UnstructGrid(Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 4, 3), (2, 2))]))))
end

@asfunction @testset "blockMesh: the summary" begin
  # The description prints its blocks and the faces each group will hold, the
  # grid's own counts.
  mesh = forwardStepBlocks(80)
  text = sprint(show, MIME"text/plain"(), mesh)
  @test occursin("2D BlockMesh: 8 corners, 3 blocks, 16128 cells", text)
  @test occursin("block 3: corners (4, 5, 8, 7), 192 x 64 cells", text)
  @test occursin(":defaultFaces, 0 faces", text)
  g = Oblique.UnstructGrid(mesh)
  for (name, group) in g.boundaryGroup
    @test occursin(string(":", name, ", ", length(group.bface), " faces"), text)
  end
  @test sprint(show, mesh) == "BlockMesh(2D, 3 blocks, 16128 cells)"
  partial = Oblique.BlockMesh(mesh.corners, mesh.blocks; patches = mesh.patches[1:2])
  @test occursin(":defaultFaces, 496 faces, which no patch names", sprint(show, MIME"text/plain"(), partial))
  graded = Oblique.BlockMesh([0.0, 1.0], [Oblique.MeshBlock((1, 2), 8; grading = [(1, 1, 2), (1, 1, 0.5)])])
  @test occursin("grading ([(0.5, 0.5, 2.0), (0.5, 0.5, 0.5)])", sprint(show, MIME"text/plain"(), graded))
end

@asfunction @testset "blockMesh: a group no condition is attached to is refused" begin
  # The default group, like any group, takes a condition before its ghosts are
  # filled, the first 'sync!', which names the group without one; a run built
  # only to look at its data needs none.
  mesh = Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0], [Oblique.MeshBlock((1, 2, 3, 4), (4, 4))];
                       patches = [:inlet => [(4, 1)]])
  g = Oblique.UnstructGrid(mesh)
  Oblique.setBC!(g, :inlet, Oblique.SlipWall())
  integ = testRun(eulerProblem(2), Oblique.EulerExplicit(), g)
  @test occursin("The boundary :defaultFaces has no condition; attach one with setBC!(grid, :defaultFaces",
                 refusalOf(() -> Oblique.sync!(integ)))
  Oblique.setBC!(g, :defaultFaces, Oblique.SlipWall())
  integ = testRun(eulerProblem(2), Oblique.EulerExplicit(), g)
  for c = 1 : g.nCells
    Oblique.setConservedFromPrimitive!(integ.problem.physics, integ.U, c, 1.0, [0.0, 0.0], 300.0, Float64[])
  end
  Oblique.sync!(integ)
  @test all(isfinite, integ.V)
end

@asfunction @testset "blockMesh: a run decomposed and restarted bit for bit" begin
  # A blast in the forward step's three blocks, every side a slip wall: the run
  # on 2 and 3 ranks, cut by bisection, equals the serial one on every owned
  # cell, and stopped, written, rebuilt from the description, read and
  # continued it ends on the uninterrupted run.
  scheme  = Oblique.MUSCLHancock()
  problem = eulerProblem(2)
  function blast(g; callbacks = ())
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    integ   = testRun(problem, scheme, g; cfl = 0.4, callbacks = callbacks)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      rho, p = hypot(x[1] - 0.4, x[2] - 0.5) < 0.2 ? (4.0, 4.0e5) : (1.0, 1.0e5)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], p / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  mesh = forwardStepBlocks(10)
  tEnd = 1.5e-3
  gg     = Oblique.UnstructGrid(mesh)
  serial = blast(gg)
  tS     = Oblique.solve!(serial, tEnd)
  @test serial.step > 5
  ref = Dict(Oblique.domainCellId(gg, c) => serial.U[c, :] for c in Oblique.ownedCells(gg))
  for nR in (2, 3)
    owner = Oblique.bisectionPartition(gg, nR)
    grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = Oblique.haloDepth(problem, scheme))
    integs = Vector{Any}(undef, nR)
    times  = zeros(nR)
    Oblique.lockstep(world) do r
      integs[r] = blast(grids[r])
      times[r]  = Oblique.solve!(integs[r], tEnd)
    end
    @test all(==(tS), times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
  mktempdir() do dir
    half = blast(Oblique.UnstructGrid(mesh); callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(half, tEnd / 2)
    n    = Oblique.latestRestartStep(dir)
    cont = blast(Oblique.UnstructGrid(mesh))
    Oblique.readRestart!(cont, dir, n)
    @test cont.U == half.U
    @test Oblique.solve!(cont, tEnd) === tS
    @test cont.U == serial.U
  end
end

# The quarter annulus of 'curved2D', radii 0.5 and 1, 'n' cells along each
# arc and 'm' across, graded 'g' across and 'h' along.
function quarterAnnulus(n = 16, m = 12; g = 3, h = 1)
  c45 = 0.70710678118654757
  return Oblique.BlockMesh([0.5 0.0; 1.0 0.0; 0.0 1.0; 0.0 0.5], [Oblique.MeshBlock((1, 2, 3, 4), (m, n); grading = (g, h))];
                       edges = [Oblique.ArcEdge(2, 3, (c45, c45)),
                                Oblique.ArcEdge(4, 1, (0.35355339059327379, 0.35355339059327379))],
                       patches = [:inner => [(1, 4)], :outer => [(2, 3)], :bottom => [(1, 2)],
                                  :left => [(4, 3)]])
end

# The cylinder of 'cylinder_incompressible_2D.jl', unit diameter at the centre
# of a box 64 diameters square: a ring of four blocks, their inner edges arcs,
# out to a square of four diameters, and eight blocks from it to the box.
function cylinderBlocks(; nr = 6, nt = 8, nOut = 6, nWake = 10)
  c, r, a = 32.0, 0.5, 2.0
  x = [0.0, c - a, c + a, 64.0]
  p(i, j) = i + 4 * (j - 1)
  s = r / sqrt(2)
  v = [[x[i] for j = 1:4 for i = 1:4] [x[j] for j = 1:4 for i = 1:4];
       c+s c-s; c+s c+s; c-s c+s; c-s c-s]
  ring  = (17, 18, 19, 20)
  outer = (p(3, 2), p(3, 3), p(2, 3), p(2, 2))
  nxt(k) = k % 4 + 1
  nx, ny = (nOut, nt, nWake), (nOut, nt, nOut)
  gx, gy = (1 / 20, 1, 6), (1 / 20, 1, 20)
  blocks = [[Oblique.MeshBlock((ring[k], outer[k], outer[nxt(k)], ring[nxt(k)]), (nr, nt); grading = (8.0, 1))
             for k = 1:4];
            [Oblique.MeshBlock((p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)), (nx[i], ny[j]);
                           grading = (gx[i], gy[j])) for j = 1:3 for i = 1:3 if (i, j) != (2, 2)]]
  return Oblique.BlockMesh(v, blocks;
    edges   = [Oblique.ArcEdge(ring[k], ring[nxt(k)], (c + r * cos((k - 1) * pi / 2), c + r * sin((k - 1) * pi / 2)))
               for k = 1:4],
    patches = [:left     => [(p(1, j), p(1, j + 1)) for j = 1:3],
               :right    => [(p(4, j), p(4, j + 1)) for j = 1:3],
               :bottom   => [(p(i, 1), p(i + 1, 1)) for i = 1:3],
               :top      => [(p(i, 4), p(i + 1, 4)) for i = 1:3],
               :cylinder => [(ring[k], ring[nxt(k)]) for k = 1:4]])
end

@asfunction @testset "blockMesh: arcs, polylines and curves" begin
  # An arc's points on its circle, at the angles its division gives, the long
  # way round when its point says so, and in 3D in its plane; a polyline's at
  # its division of the length along it; a curve's at its own parameter, from
  # whichever end it is stated.
  mesh  = quarterAnnulus(16, 12; h = 3)
  edges = Oblique._edgePoints(mesh, Oblique._edgeDivisions(mesh))
  E     = edges[(2, 3)]
  angle = [atan(p[2], p[1]) for p in E.points]
  @test maximum(p -> abs(hypot(p...) - 1), E.points) <= 1.0e-15
  @test maximum(abs, angle ./ (pi / 2) .- Oblique.gradedDivision(Oblique.Grading(3), 16)) <= 1.0e-15
  inner = edges[(1, 4)]                                   # stated from 4 to 1
  @test maximum(p -> abs(hypot(p...) - 0.5), inner.points) <= 1.0e-15
  @test inner.points[1] == [0.5, 0.0] && inner.points[end] == [0.0, 0.5]

  sq = Oblique.BlockMesh([1.0 0.0; 0.0 -1.0; 1.0 -1.0; 2.0 -1.0], [Oblique.MeshBlock((1, 2, 3, 4), (2, 2))])
  long = Oblique._curvePoints(sq, Oblique.ArcEdge(1, 2, (-1.0, 0.0)), range(0, 1; length = 7))
  @test maximum(p -> abs(hypot(p...) - 1), long) <= 1.0e-15
  @test maximum(k -> abs(mod(atan(long[k][2], long[k][1]), 2pi) - (k - 1) * pi / 4), 2:6) <= 1.0e-14

  tilted = Oblique.BlockMesh(boxCorners([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), [Oblique.MeshBlock(Tuple(1:8), (2, 2, 2))])
  arc3   = Oblique._curvePoints(tilted, Oblique.ArcEdge(1, 7, (0.9, 0.2, 0.6)), range(0, 1; length = 9))
  centre, _, _, theta = Oblique._arcFrame(tilted, Oblique.ArcEdge(1, 7, (0.9, 0.2, 0.6)))
  normal = Oblique._cross([0.9, 0.2, 0.6], [1.0, 1.0, 1.0])
  @test maximum(p -> abs(norm(p - centre) - norm(centre)), arc3) <= 1.0e-14
  @test maximum(p -> abs(dot(p, normal)), arc3) <= 1.0e-14
  @test 0 < theta < pi

  # a polyline's points at the fractions of its length its own points stand
  # at, and half way between them, are its points and its segments' midpoints
  line   = Oblique.PolyLineEdge(1, 3, [0.0 -0.5; 0.5 -0.8])
  vertex = [[1.0, 0.0], [0.0, -0.5], [0.5, -0.8], [1.0, -1.0]]
  at     = cumsum([0.0; [norm(vertex[k + 1] - vertex[k]) for k = 1:3]]) ./
           sum(norm(vertex[k + 1] - vertex[k]) for k = 1:3)
  @test all(isapprox.(Oblique._curvePoints(sq, line, at), vertex; atol = 1.0e-15))
  @test all(isapprox.(Oblique._curvePoints(sq, line, (at[1:3] .+ at[2:4]) ./ 2),
                      [(vertex[k] + vertex[k + 1]) / 2 for k = 1:3]; atol = 1.0e-15))

  bow(s) = (s, 0.1 * sin(pi * s))
  flat = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
  lam  = Oblique.gradedDivision(Oblique.Grading(2), 8)
  for e in (Oblique.CurveEdge(1, 2, bow), Oblique.CurveEdge(2, 1, s -> bow(1 - s)))
    m = Oblique.BlockMesh(flat, [Oblique.MeshBlock((1, 2, 3, 4), (8, 2); grading = (2, 1))]; edges = [e])
    P = Oblique._edgePoints(m, Oblique._edgeDivisions(m))[(1, 2)]
    @test all(i -> P.points[i + 1] ≈ collect(bow(lam[i + 1])), 1:7)
  end
end

@asfunction @testset "blockMesh: curved blocks as blockMesh makes them" begin
  # OpenFOAM's curved fixtures stated here: each grid the one read from
  # OpenFOAM's files cell by cell, volumes and centroids to round-off, and each
  # patch the same faces in the same order. blockMesh's weighting of the edges
  # is this transfinite interpolation written another way, so the interior
  # agrees to round-off too.
  bump = Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 2.0 0.0; 3.0 0.0; 0.0 1.0; 1.0 1.0; 2.0 1.0; 3.0 1.0],
                       [Oblique.MeshBlock((1, 2, 6, 5), (10, 12); grading = (1, 4)),
                        Oblique.MeshBlock((2, 3, 7, 6), (16, 12); grading = (1, 4)),
                        Oblique.MeshBlock((3, 4, 8, 7), (10, 12); grading = (1, 4))];
                       edges = [Oblique.ArcEdge(2, 3, (1.5, 0.1))],
                       patches = [:inlet => [(1, 5)], :outlet => [(4, 8)],
                                  :bottom => [(1, 2), (2, 3), (3, 4)], :top => [(5, 6), (6, 7), (7, 8)]])
  poly = Oblique.BlockMesh([0.0 0.0; 2.0 0.0; 2.0 1.5; 0.0 1.5],
                       [Oblique.MeshBlock((1, 2, 3, 4), (12, 10); grading = ([(0.5, 0.5, 4), (0.5, 0.5, 0.25)], 2))];
                       edges = [Oblique.PolyLineEdge(1, 2, [0.5 -0.1; 1.0 0.05; 1.5 -0.05]),
                                Oblique.ArcEdge(4, 1, (-0.3, 0.75))],
                       patches = [:bottom => [(1, 2)], :right => [(2, 3)], :top => [(3, 4)], :left => [(4, 1)]])
  # skewed3D: dualCube8's eight blocks with its patch of every outer side, read
  # from the fixture's own dictionary, and the two arcs
  dict  = read(joinpath(foamFixture("skewed3D"), "system", "blockMeshDict"), String)
  walls = [Tuple(parse.(Int, split(m.captures[1])) .+ 1)
           for m in eachmatch(r"\((\d+ \d+ \d+ \d+)\)", dict[first(findfirst("boundary", dict)):end])]
  v = latticeCorners((0.0, 0.5, 1.0), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
  v[14, :] = [0.58, 0.44, 0.53]
  c(i, j, k) = i + 3 * (j - 1) + 9 * (k - 1)
  skewed = Oblique.BlockMesh(v, [Oblique.MeshBlock((c(i, j, k), c(i + 1, j, k), c(i + 1, j + 1, k), c(i, j + 1, k),
                                            c(i, j, k + 1), c(i + 1, j, k + 1), c(i + 1, j + 1, k + 1),
                                            c(i, j + 1, k + 1)), (4, 4, 4)) for k = 1:2 for j = 1:2 for i = 1:2];
                         edges = [Oblique.ArcEdge(1, 2, (0.25, -0.05, 0.0)), Oblique.ArcEdge(5, 14, (0.56, 0.49, 0.265))],
                         patches = [:walls => walls])
  @test length(walls) == 24
  @testset "$name" for (name, mesh) in (("curved2D", quarterAnnulus()), ("bump2D", bump),
                                         ("polyLine2D", poly), ("skewed3D", skewed))
    g, f = Oblique.UnstructGrid(mesh), Oblique.readPolyMesh(foamFixture(name))
    n = f.nInteriorCells
    L = maximum(abs, f.vertCoord)
    @test g.nInteriorCells == n
    @test maximum(abs.(g.cellVolume[1:n] .- f.cellVolume[1:n])) <= 1.0e-13 * maximum(f.cellVolume)
    @test maximum(abs.(g.cellCentroid[1:n, :] .- f.cellCentroid[1:n, :])) <= 1.0e-13 * L
    @test collect(keys(g.boundaryGroup)) == collect(keys(f.boundaryGroup))
    for (pname, group) in f.boundaryGroup
      mine = g.boundaryGroup[pname]
      @test length(mine.bface) == length(group.bface)
      @test maximum(abs.(g.faceCentroid[collect(mine.bface), :] .-
                         f.faceCentroid[collect(group.bface), :])) <= 1.0e-13 * L
    end
    @test worstOpenCell(g) <= 1.0e-15
  end
end

@asfunction @testset "blockMesh: a curved boundary converges at second order" begin
  # The quarter annulus's cells are polygons inscribed in its arcs: their area
  # falls short of the annulus's by the segments, as the square of the cells
  # along the arc.
  exact = pi * (1.0 - 0.25) / 4
  short = [exact - sum(Oblique.UnstructGrid(quarterAnnulus(n, n; g = 1)).cellVolume[1:n^2]) for n in (8, 16, 32)]
  @test all(>(0), short)
  @test all(k -> isapprox(log2(short[k] / short[k + 1]), 2.0; atol = 0.02), 1:2)
end

@asfunction @testset "blockMesh: a uniform stream on the cylinder's blocks" begin
  # Every cell of the twelve blocks round the cylinder is closed, so a uniform
  # stream with every side open to it stays uniform to round-off: under Euler,
  # each side a zero gradient, and under PISO, the stream entering through
  # every side but the outlet, the body's included, the pressure solved
  # directly.
  mesh = cylinderBlocks()
  g = Oblique.UnstructGrid(mesh)
  @test g.nInteriorCells == 4 * 6 * 8 + 24 * 20 - 64
  @test worstOpenCell(g) <= 1.0e-15
  ring = [p for f in g.boundaryGroup[:cylinder].bface for p in Oblique.entries(g.faceVerts, f)]
  @test maximum(p -> abs(hypot(g.vertCoord[p, 1] - 32, g.vertCoord[p, 2] - 32) - 0.5), ring) <= 1.0e-14

  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.Zerograd())
  end
  integ   = testRun(eulerProblem(2), Oblique.MUSCLHancock(), g; cfl = 0.4)
  physics = integ.problem.physics
  for c = 1 : g.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [80.0, 30.0], 300.0, Float64[])
  end
  Oblique.sync!(integ)
  U0 = copy(integ.U)
  for _ = 1:10
    Oblique.step!(integ, Inf)
  end
  @test maximum(abs.(integ.U .- U0) ./ maximum(abs.(U0); dims = 1)) <= 1.0e-13

  h = Oblique.UnstructGrid(mesh)
  for s in (:left, :top, :bottom, :cylinder)
    Oblique.setBC!(h, s, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  end
  Oblique.setBC!(h, :right, Oblique.PressureOutlet(pressure = 0.0))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.02),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  piso = Oblique.init(problem, Oblique.PISO(pressureSolver = Oblique.DirectLU(), momentumSolver = Oblique.DirectLU()), h;
                  ws = Oblique.Workspace(200 * h.nCells), control = Oblique.StepControl(cfl = 1.0))
  for c = 1 : h.nCells
    piso.U[c, 1], piso.U[c, 2], piso.U[c, 3] = 1.0, 0.0, 0.0
  end
  Oblique.sync!(piso)
  for _ = 1:5
    Oblique.step!(piso, Inf)
  end
  own = Oblique.ownedCells(h)
  @test maximum(abs.(piso.U[own, 1] .- 1.0)) <= 1.0e-12
  @test maximum(abs.(piso.U[own, 2])) <= 1.0e-12
  @test maximum(abs.(piso.U[own, 3])) <= 1.0e-12
end

@asfunction @testset "blockMesh: what a curved edge must be" begin
  sq = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
  oneBlock(edges) = () -> Oblique.UnstructGrid(Oblique.BlockMesh(sq, [Oblique.MeshBlock((1, 2, 3, 4), (4, 4))];
                                                         edges = edges))
  @test occursin("on the line through its corners", refusalOf(oneBlock([Oblique.ArcEdge(1, 2, (0.5, 0.0))])))
  @test occursin("is stated twice",
                 refusalOf(oneBlock([Oblique.ArcEdge(1, 2, (0.5, -0.1)), Oblique.ArcEdge(2, 1, (0.5, -0.2))])))
  @test occursin("no block joins by an edge", refusalOf(oneBlock([Oblique.ArcEdge(1, 3, (0.6, 0.4))])))
  @test occursin("coordinates in a 2D mesh", refusalOf(oneBlock([Oblique.ArcEdge(1, 2, (0.5, -0.1, 0.0))])))
  @test occursin("coordinates in a 2D mesh", refusalOf(oneBlock([Oblique.PolyLineEdge(1, 2, [0.5 -0.1 0.0])])))
  @test occursin("coincide", refusalOf(oneBlock([Oblique.PolyLineEdge(1, 2, [0.5 -0.1; 0.5 -0.1])])))
  @test occursin("starts at its corner a", refusalOf(oneBlock([Oblique.CurveEdge(1, 2, s -> (s, 0.1))])))
  @test occursin("has no volume", refusalOf(oneBlock([Oblique.ArcEdge(1, 2, (0.5, 1.5))])))
  text = sprint(show, MIME"text/plain"(), quarterAnnulus())
  @test occursin("the arc from corner 2 to corner 3 through (0.7071067811865476, 0.7071067811865476)", text)
  @test occursin("1 block, 192 cells", text)
end

# OpenFOAM's 'cyclic2D': the unit square in 8 x 6 cells, each side periodic
# with its opposite.
cyclicSquareBlocks() =
  Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0], [Oblique.MeshBlock((1, 2, 3, 4), (8, 6))];
                patches = [:left => [(1, 4)], :right => [(2, 3)], :bottom => [(1, 2)], :top => [(4, 3)]],
                periodic = [(:left, :right), (:bottom, :top)])

# A channel two long and one high, periodic along its length, its cells graded
# towards both walls: 'n' across, 2n along.
periodicChannel(n) =
  Oblique.BlockMesh([0.0 0.0; 2.0 0.0; 2.0 1.0; 0.0 1.0],
                [Oblique.MeshBlock((1, 2, 3, 4), (2n, n); grading = (1, [(1, 1, 3), (1, 1, 1 / 3)]))];
                patches = [:inlet => [(1, 4)], :outlet => [(2, 3)], :walls => [(1, 2), (4, 3)]],
                periodic = [(:inlet, :outlet)])

# A pulse of density in a gas moving obliquely, at first order, each step
# landing on the same time.
function periodicPulse(grid; steps = 12)
  integ   = testRun(eulerProblem(2; flux = Oblique.RoeFlux()), Oblique.EulerExplicit(), grid;
                    endPolicy = Oblique.LandOnEnd())
  physics = integ.problem.physics
  for c = 1 : grid.nCells
    x   = Oblique.cellCentroid(grid, c)
    rho = 1.2 * (1 + 0.2 * sin(2pi * x[1]) * cos(2pi * x[2]))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [30.0, -10.0], 1.0e5 / (287.0 * 1.2),
                                   Float64[])
  end
  Oblique.sync!(integ)
  for n = 1 : steps
    Oblique.step!(integ, n * 4.0e-5)
  end
  Oblique.sync!(integ)
  return integ
end

@asfunction @testset "blockMesh: periodic pairs are OpenFOAM's cyclic patches" begin
  # The square OpenFOAM made periodic both ways, stated here: the one-rank
  # piece of the same periodic mesh, its paired groups empty and saying
  # 'Periodic', its cells OpenFOAM's, and a pulse run across both pairs the
  # read mesh's to round-off.
  mesh = cyclicSquareBlocks()
  text = sprint(show, MIME"text/plain"(), mesh)
  @test occursin(":left, 6 faces, periodic with :right", text) &&
        occursin(":top, 8 faces, periodic with :bottom", text)
  g, f = Oblique.UnstructGrid(mesh), Oblique.readPolyMesh(foamFixture("cyclic2D"))
  @test all(s -> isempty(g.boundaryGroup[s].bface) && g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic,
            (:left, :right, :bottom, :top))
  own = Oblique.ownedCells(g)
  @test own == Oblique.ownedCells(f) && length(own) == 48
  @test maximum(abs.(g.cellCentroid[own, :] .- f.cellCentroid[own, :])) <= 1.0e-14
  @test maximum(abs.(g.cellVolume[own] .- f.cellVolume[own])) <= 1.0e-14
  a, b = periodicPulse(g), periodicPulse(f)
  @test a.t == b.t
  @test maximum(abs.(a.U[own, :] .- b.U[own, :]) ./ maximum(abs.(b.U[own, :]); dims = 1)) <= 1.0e-13
end

@asfunction @testset "blockMesh: a periodic channel graded to its walls" begin
  # The decaying shear mode u = sin(pi y) exp(-nu pi^2 t) between the walls of a
  # channel periodic along its length, graded towards both in two sections: an
  # exact solution with no convection and no pressure, which PISO with BDF2
  # follows at second order on the graded mesh, with no transverse velocity.
  # From 8 cells across, where neighbours differ in size by 44%, the order is
  # 1.77; from 16, 1.92; a uniform channel's is 1.97 from 8.
  mu, T = 0.1, 0.5 / (0.1 * pi^2)
  exact(y, t) = sin(pi * y) * exp(-mu * pi^2 * t)
  function decay(n)
    g = Oblique.UnstructGrid(periodicChannel(n))
    Oblique.setBC!(g, :walls, Oblique.NoSlipWall())
    integ = pisoRun(g, pisoProblem(mu = mu, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                   faceGradient = Oblique.Corrected());
                    scheme = directPISO(timeDerivative = Oblique.BDF2()), cfl = 1.0, maxStep = T / 100)
    fill!(integ.U, 0.0)
    for c = 1 : g.nCells
      integ.U[c, 1] = exact(Oblique.cellCentroid(g, c)[2], 0.0)
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, T)
    own = Oblique.ownedCells(g)
    return maximum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(g, c)[2], T)) for c in own) / exact(0.5, T),
           maximum(abs(integ.U[c, 2]) for c in own)
  end
  (e1, v1), (e2, v2) = decay(16), decay(32)
  @test 1.8 <= log2(e1 / e2) <= 2.2
  @test e2 < 5.0e-3
  @test max(v1, v2) <= 1.0e-10
end

@asfunction @testset "blockMesh: a periodic mesh decomposed bit for bit" begin
  # The pulse across the periodic square on 2 and 4 ranks, cut by bisection:
  # the one-rank run on every owned cell, bit for bit.
  gg  = Oblique.UnstructGrid(cyclicSquareBlocks())
  one = periodicPulse(gg)
  ref = Dict(Oblique.domainCellId(gg, c) => one.U[c, :] for c in Oblique.ownedCells(gg))
  for nR in (2, 4)
    grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = 2)
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = periodicPulse(grids[r])
    end
    @test all(i -> i.t == one.t, integs)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
end

@asfunction @testset "blockMesh: what a periodic pair must be" begin
  sq    = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
  sides = [:left => [(1, 4)], :right => [(2, 3)], :bottom => [(1, 2)], :top => [(4, 3)]]
  square(periodic; corners = sq, cells = (4, 4)) =
    () -> Oblique.UnstructGrid(Oblique.BlockMesh(corners, [Oblique.MeshBlock((1, 2, 3, 4), cells)];
                                         patches = sides, periodic = periodic))
  @test occursin("which is not a patch", refusalOf(square([(:left, :east)])))
  @test occursin("which is not a patch", refusalOf(square([(:left, :defaultFaces)])))
  @test occursin("paired periodically twice", refusalOf(square([(:left, :right), (:right, :top)])))
  @test occursin("paired periodically twice", refusalOf(square([(:left, :left)])))
  @test occursin("have 4 and 2 faces", refusalOf(square([(:left, :bottom)]; cells = (2, 4))))
  @test occursin("not one translation apart",
                 refusalOf(square([(:left, :right)]; corners = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.5])))
  @test occursin("not one translation apart", refusalOf(square([(:left, :bottom)])))
  @test occursin("a 1D mesh has no periodic pairing",
                 refusalOf(() -> Oblique.BlockMesh([0.0, 1.0], [Oblique.MeshBlock((1, 2), 4)];
                                               patches = [:a => [1], :b => [2]], periodic = [(:a, :b)])))
end
