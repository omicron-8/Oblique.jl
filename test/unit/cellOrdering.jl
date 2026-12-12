# The orders of an unstructured mesh's cells: a renumbered mesh is the given
# one cell by cell and face by face, every list in its order, and each order is
# the one it says it is. That a run on it is the given order's bit for bit is in
# importedMeshes.jl.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const ORDERINGS = (Oblique.MortonOrder(), Oblique.ReverseCuthillMcKee())

# 1:n shuffled: k to k times about 0.618 n, modulo n, a permutation for a
# multiplier prime to n, which puts neighbours far apart.
shuffled(n) = (a = first(a for a in round(Int, 0.618n):n if gcd(a, n) == 1);
               [mod((k - 1) * a, n) + 1 for k = 1:n])

# A mesh's lists with its cells and internal faces shuffled. Each face keeps
# its owner and its points, so its geometry is the given one's.
function shuffledMeshLists(l)
  nI  = length(l.neighbour)
  p   = shuffled(maximum(l.owner))
  q   = vcat(shuffled(nI), nI+1 : length(l.owner))
  return (points = l.points, faces = Oblique.CSRList([collect(Oblique.entries(l.faces, f)) for f in q]),
          owner = p[l.owner[q]], neighbour = p[l.neighbour[q[1:nI]]], patches = l.patches)
end

listsGrid(l, order = Oblique.GivenOrder()) =
  Oblique.UnstructGrid(l.points, l.faces, l.owner, l.neighbour, l.patches; cellOrder = order)

boxMeshLists(n) = Oblique.blockMeshLists(Oblique.BlockMesh(boxCorners(zeros(length(n)), ones(length(n))),
                                                           [Oblique.MeshBlock(Tuple(1:2^length(n)), n)]))

# A duct of 'n' cells as lists, its cells numbered by 'p' and its internal
# faces in the order 'q'.
function ductLists(n, p, q)
  faces = [[k + 1] for k in q]                       # internal face k at point k + 1
  return (points = reshape(collect(range(0.0, 1.0; length = n + 1)), :, 1),
          faces = Oblique.CSRList(vcat(faces, [[1], [n + 1]])),
          owner = vcat([p[k] for k in q], [p[1], p[n]]), neighbour = [p[k + 1] for k in q],
          patches = [:left => n : n, :right => n + 1 : n + 1])
end

# Whether a renumbered mesh's quality is the given one's: its largest and
# smallest figures the same, and its means and total volume to round-off, their
# sums running over the cells and faces in the new order. Where two cells or
# faces tie for the worst, the one named may differ, so the places are not
# compared.
function sameQuality(q0, q1)
  extremes = (:cells, :faces, :nonOrthogonality, :skewness, :aspectRatio, :volumeRatio, :minVolume, :maxVolume)
  sums     = (:nonOrthogonalityMean, :volumeRatioMean, :totalVolume)
  return all(f -> getfield(q0, f) === getfield(q1, f), extremes) &&
         all(f -> isapprox(getfield(q0, f), getfield(q1, f); rtol = 1.0e-13), sums)
end

# Whether 'g1', renumbered, is 'g0' cell by cell and face by face: each cell's
# geometry and points bit for bit and its faces and stencils the same in the
# same order, each face's geometry, points and sides, each group's faces in
# their order, the ghosts and boundary faces in their places, and the internal
# faces in the order of their cells' new numbers.
function sameMeshRenumbered(g0, g1)
  n, nI = g0.nInteriorCells, g0.nInternalFaces
  (g1.nCells, g1.nInteriorCells, g1.nFaces, g1.nInternalFaces) ==
    (g0.nCells, n, g0.nFaces, nI) || return false
  old = [c <= n ? Int(Oblique.domainCellId(g1, c)) : c for c = 1:g1.nCells]
  sort(old[1:n]) == 1:n || return false
  all(c -> Oblique.domainCellId(g1, c) == -1, n+1 : g1.nCells) || return false
  given = Dict((g0.LCell[f], g0.RCell[f]) => f for f = 1:nI)
  oldFace = [f <= nI ? get(given, (old[g1.LCell[f]], old[g1.RCell[f]]), 0) : f for f = 1:g1.nFaces]
  sort(oldFace) == 1:g0.nFaces || return false
  for f = 1 : g1.nFaces
    f0 = oldFace[f]
    old[g1.LCell[f]] == g0.LCell[f0] && old[g1.RCell[f]] == g0.RCell[f0] || return false
    g1.faceArea[f] === g0.faceArea[f0] || return false
    g1.faceNormal[f, :] == g0.faceNormal[f0, :] && g1.faceCentroid[f, :] == g0.faceCentroid[f0, :] ||
      return false
    Oblique.entries(g1.faceVerts, f) == Oblique.entries(g0.faceVerts, f0) || return false
  end
  for c = 1 : g1.nCells
    c0 = old[c]
    g1.cellVolume[c] === g0.cellVolume[c0] && g1.cellCentroid[c, :] == g0.cellCentroid[c0, :] ||
      return false
    Oblique.entries(g1.cellVerts, c) == Oblique.entries(g0.cellVerts, c0) || return false
    oldFace[Oblique.entries(g1.cellFaces, c)] == Oblique.entries(g0.cellFaces, c0) || return false
    for s = 1 : g0.nStencils
      old[Oblique.entries(g1.stencil[s], c)] == Oblique.entries(g0.stencil[s], c0) || return false
    end
  end
  collect(keys(g1.boundaryGroup)) == collect(keys(g0.boundaryGroup)) || return false
  for (name, b0) in g0.boundaryGroup
    b1 = g1.boundaryGroup[name]
    oldFace[b1.bface] == b0.bface && old[b1.bcell] == b0.bcell && b1.gcell == b0.gcell &&
      b1.dx == b0.dx || return false
  end
  key(f) = (min(g1.LCell[f], g1.RCell[f]), max(g1.LCell[f], g1.RCell[f]))
  return issorted(1:nI; by = key)
end

# The largest gap in number between the two cells of an internal face.
meshBandwidth(g) = maximum(abs(g.LCell[f] - g.RCell[f]) for f = 1:g.nInternalFaces)

@asfunction @testset "cell orders: a renumbered mesh is the given one, cell by cell" begin
  # The builder renumbers the mesh it built, so nothing about a cell or a face
  # changes but its number: the geometry is the given order's bit for bit, and
  # a cell's faces and stencils keep their order, so a sum over them adds the
  # same terms in the same order; its quality is the given one's. Through each
  # reader and the blocks.
  meshes = [("OpenFOAM's polyhedra", o -> Oblique.readPolyMesh(foamFixture("polyhedra3D"); cellOrder = o)),
            ("OpenFOAM's prisms", o -> Oblique.readPolyMesh(foamFixture("prisms3D"); cellOrder = o)),
            ("OpenFOAM's polygons, 2D", o -> Oblique.readPolyMesh(foamFixture("polygons2D"); cellOrder = o)),
            ("two blocks", o -> Oblique.UnstructGrid(Oblique.BlockMesh(
                 [0.0 0.0; 1.0 0.0; 2.0 0.0; 0.0 1.0; 1.0 1.2; 2.0 1.0],
                 [Oblique.MeshBlock((1, 2, 5, 4), (6, 5)), Oblique.MeshBlock((2, 3, 6, 5), (4, 5))]);
                 cellOrder = o)),
            ("a shuffled box", o -> listsGrid(shuffledMeshLists(boxMeshLists((5, 4, 3))), o))]
  for (name, build) in meshes, order in ORDERINGS
    @testset "$name, $(nameof(typeof(order)))" begin
      g0, g1 = build(Oblique.GivenOrder()), build(order)
      @test sameMeshRenumbered(g0, g1)
      @test sameQuality(Oblique.meshQuality(g0), Oblique.meshQuality(g1))
    end
  end
  g = Oblique.readPolyMesh(foamFixture("polyhedra3D"); cellOrder = Oblique.GivenOrder())
  @test all(c -> Oblique.domainCellId(g, c) == c, 1:g.nInteriorCells)
end

@asfunction @testset "cell orders: Morton's is the curve, Cuthill and McKee's a band" begin
  # On a box of 2^3 cells a side whose cells are shuffled, Morton's order is
  # the box's own Morton codes, and reverse Cuthill-McKee keeps the cells
  # across a face within two planes of each other, where the shuffle scatters
  # them over the box. Along a shuffled duct both are its line, Morton's from
  # its left end.
  box = shuffledMeshLists(boxMeshLists((8, 8, 8)))
  g = listsGrid(box, Oblique.MortonOrder())
  ijk(c) = Oblique.SmallVec(d -> floor(Int64, 8 * Oblique.cellCentroid(g, c)[d]), Val(3))
  @test all(c -> Oblique.mortonEncode(ijk(c), 3) == c - 1, 1:g.nInteriorCells)
  @test meshBandwidth(listsGrid(box)) > 400
  @test meshBandwidth(listsGrid(box, Oblique.ReverseCuthillMcKee())) <= 2 * 8^2

  n    = 40
  duct = ductLists(n, shuffled(n), shuffled(n - 1))
  x(g) = [Oblique.cellCentroid(g, c)[1] for c = 1:g.nInteriorCells]
  @test !issorted(x(listsGrid(duct))) && !issorted(reverse(x(listsGrid(duct))))
  @test issorted(x(listsGrid(duct, Oblique.MortonOrder())))
  rcm = x(listsGrid(duct, Oblique.ReverseCuthillMcKee()))
  @test issorted(rcm) || issorted(reverse(rcm))
  @test sameMeshRenumbered(listsGrid(duct), listsGrid(duct, Oblique.ReverseCuthillMcKee()))

  # Two pieces with no face between them are each numbered whole.
  two = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0;
                                                2.0 0.0; 3.0 0.0; 3.0 1.0; 2.0 1.0],
                                               [Oblique.MeshBlock((1, 2, 3, 4), (3, 3)),
                                                Oblique.MeshBlock((5, 6, 7, 8), (3, 3))]);
                             cellOrder = Oblique.ReverseCuthillMcKee())
  left = [Oblique.cellCentroid(two, c)[1] < 1.5 for c = 1:two.nInteriorCells]
  @test left == vcat(fill(left[1], 9), fill(!left[1], 9))
end
