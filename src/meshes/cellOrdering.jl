# The order of an unstructured mesh's cells and faces. The builder makes the
# mesh in the order it is given and then renumbers it, so every cell's and
# face's geometry is the given order's bit for bit, and every list a cell or a
# group holds, its faces, its stencils, keeps its order under the new numbers:
# a sum over a cell's faces or stencil adds the same terms in the same order.
# The internal faces follow their cells; the boundary faces and their ghosts
# keep their places.

"""
    CellOrdering

How `UnstructGrid` and the mesh readers number an unstructured mesh's cells,
the keyword `cellOrder`: `GivenOrder()`, `MortonOrder()` or
`ReverseCuthillMcKee()`.
"""
abstract type CellOrdering end

"""
    GivenOrder()

The cells and faces in the order the lists or the file give them, the default.
"""
struct GivenOrder <: CellOrdering end

"""
    MortonOrder()

The cells along a Morton curve through their centroids, in a cube around the
mesh's points, and the internal faces by their cells' new numbers. Cells near
each other in space are near each other in memory, so a loop over the faces
reads its cells' states from a few stretches of memory where a mesher's order
may scatter them. Each cell keeps its geometry and its lists bit for bit;
`domainCellId` names it by its given number. See [Choosing a cell order](@ref)
in the guide.
"""
struct MortonOrder <: CellOrdering end

"""
    ReverseCuthillMcKee()

The cells by reverse Cuthill-McKee on their faces [Cuthill1969](@cite): from a
pseudo-peripheral cell of each connected piece [GeorgeLiu1979](@cite), each
cell's unnumbered neighbours in order of their face counts, the whole order
then reversed. It keeps the cells across a face close in number, the bandwidth
of an operator on the mesh, and the internal faces follow their cells' new
numbers. Each cell keeps its geometry and its lists bit for bit;
`domainCellId` names it by its given number.
"""
struct ReverseCuthillMcKee <: CellOrdering end

# The mesh, its groups and its pairing renumbered by the order. The given order
# changes nothing.
renumbered(::GivenOrder, mesh::FaceBasedMesh, groups, pairing) = (mesh, groups, pairing)

function renumbered(order::CellOrdering, mesh::FaceBasedMesh, groups, pairing)
  n        = mesh.nInteriorCells
  interior = newCellNumbers(order, mesh)
  newCell  = vcat(interior, n+1 : mesh.nCells)     # the ghosts keep their places
  newFace  = newFaceNumbers(mesh, newCell)
  return renumberedMesh(mesh, newCell, newFace), renumberedGroups(groups, newCell, newFace),
         renumberedPairing(pairing, newCell, newFace)
end

# The new number of each interior cell: its place along a Morton curve through
# the centroids, the cube from the points' least corner with their largest
# extent cut into 2^b cells a side, and ties in the given order. A box of 2^k
# cells a side comes out in the order of its cells' own Morton codes.
function newCellNumbers(::MortonOrder, mesh::FaceBasedMesh{D}) where {D}
  n    = mesh.nInteriorCells
  x, p = mesh.cellCentroid, mesh.vertCoord
  lo   = [minimum(view(p, :, d)) for d = 1:D]
  span = maximum(d -> maximum(view(p, :, d)) - lo[d], 1:D)
  (n == 0 || !(span > 0)) && return collect(1:n)
  nBits = min(63 ÷ D, 31)
  top   = (Int64(1) << nBits) - 1
  scale = (Int64(1) << nBits) / span
  key = Vector{Int64}(undef, n)
  for c = 1 : n
    ijk    = SmallVec(d -> clamp(floor(Int64, (x[c, d] - lo[d]) * scale), Int64(0), top), Val(D))
    key[c] = mortonEncode(ijk, nBits)
  end
  return invperm(sortperm(key))       # stable: equal keys in the given order
end

# Reverse Cuthill-McKee on the interior cells, adjacent across a face (the
# face stencil): each connected piece from a pseudo-peripheral cell, found as
# George and Liu find it, a cell's unnumbered neighbours taken by their degree
# and then their number, and the whole order reversed.
function newCellNumbers(::ReverseCuthillMcKee, mesh::FaceBasedMesh)
  n      = mesh.nInteriorCells
  adj    = mesh.stencil[1]
  degree = [nEntries(adj, c) for c = 1:n]
  order  = Int[]
  placed = falses(n)
  level  = fill(-1, n)
  piece  = Int[]
  for seed = 1 : n
    placed[seed] && continue
    start = pseudoPeripheralCell!(level, piece, adj, degree, seed)
    push!(order, start)
    placed[start] = true
    k = length(order)
    while k <= length(order)
      c = order[k]
      next = length(order) + 1
      for nbr in entries(adj, c)
        placed[nbr] && continue
        placed[nbr] = true
        push!(order, nbr)
      end
      sort!(view(order, next:length(order)); by = q -> (degree[q], q))
      k += 1
    end
  end
  reverse!(order)
  return invperm(order)
end

# A pseudo-peripheral cell of the piece holding 'seed': from the piece's cell
# of least degree, the cell of least degree on the last level of a
# breadth-first search, as long as that lengthens the search. 'level' is -1
# outside a search and comes back so; 'piece' is scratch.
function pseudoPeripheralCell!(level, piece, adj, degree, seed)
  levelsFrom!(level, piece, adj, seed)
  start = argmin(c -> (degree[c], c), piece)
  resetLevels!(level, piece)
  depth = levelsFrom!(level, piece, adj, start)
  while true
    far  = argmin(c -> (degree[c], c), (c for c in piece if level[c] == depth))
    resetLevels!(level, piece)
    d = levelsFrom!(level, piece, adj, far)
    if d > depth
      start, depth = far, d
    else
      resetLevels!(level, piece)
      return start
    end
  end
end

# The breadth-first levels from 'root' into 'level', the cells reached into
# 'piece' in the order reached; returns the deepest level.
function levelsFrom!(level, piece, adj, root)
  empty!(piece)
  push!(piece, root)
  level[root] = 0
  k = 1
  while k <= length(piece)
    c = piece[k]
    for nbr in entries(adj, c)
      level[nbr] == -1 || continue
      level[nbr] = level[c] + 1
      push!(piece, nbr)
    end
    k += 1
  end
  return level[piece[end]]
end

function resetLevels!(level, piece)
  for c in piece
    level[c] = -1
  end
  return
end

# The internal faces by the smaller and then the larger new number of their
# two cells, ties in the given order; the boundary faces keep their places.
function newFaceNumbers(mesh::FaceBasedMesh, newCell)
  nI   = mesh.nInternalFaces
  key  = [(min(newCell[mesh.LCell[f]], newCell[mesh.RCell[f]]),
           max(newCell[mesh.LCell[f]], newCell[mesh.RCell[f]])) for f = 1:nI]
  return vcat(invperm(sortperm(key)), nI+1 : mesh.nFaces)
end

# Every array of the mesh moved to the new numbers: a cell's or a face's row
# to its new place, and each cell or face it names renamed, a list's entries
# in their order. The points keep theirs. An interior cell's global identity
# is its given number.
function renumberedMesh(mesh::FaceBasedMesh, newCell, newFace)
  oldCell, oldFace = invperm(newCell), invperm(newFace)
  moved(list, old, new) =
    CSRList([new === nothing ? collect(entries(list, i)) : [new[e] for e in entries(list, i)]
             for i in old])
  return withFields(mesh;
    cellType      = mesh.cellType[oldCell],
    RCell         = [newCell[mesh.RCell[f]] for f in oldFace],
    LCell         = [newCell[mesh.LCell[f]] for f in oldFace],
    stencil       = map(s -> moved(s, oldCell, newCell), mesh.stencil),
    cellVerts     = moved(mesh.cellVerts, oldCell, nothing),
    cellFaces     = moved(mesh.cellFaces, oldCell, newFace),
    faceVerts     = moved(mesh.faceVerts, oldFace, nothing),
    faceArea      = mesh.faceArea[oldFace],
    faceNormal    = mesh.faceNormal[oldFace, :],
    faceCentroid  = mesh.faceCentroid[oldFace, :],
    cellVolume    = mesh.cellVolume[oldCell],
    cellCentroid  = mesh.cellCentroid[oldCell, :],
    hasBoundary   = mesh.hasBoundary[oldCell],
    needsGradient = mesh.needsGradient[oldCell],
    domainCell    = mesh.domainCell[oldCell])
end

# Each group's faces in their order, their cells and faces renamed.
renumberedGroups(groups, newCell, newFace) =
  [name => BoundaryFaces(g.nf, newCell[g.bcell], newCell[g.gcell], copy(g.normalDirection),
                         newFace[g.bface], copy(g.dx)) for (name, g) in groups]

# The pairing on the new numbers: each cell's and face's record moved to its
# new place, the cells and faces it names renamed, a stencil's nodes in their
# order.
function renumberedPairing(pairing, newCell, newFace)
  oldCell, oldFace = invperm(newCell), invperm(newFace)
  renamed(new, i) = i == 0 ? 0 : new[i]
  stencils = [[[(Int64(newCell[c]), k) for (c, k) in kind[oc]] for oc in oldCell[1:length(kind)]]
              for kind in pairing.stencils]
  return PeriodicPairing(pairing.names, pairing.translation,
                         [renamed(newCell, pairing.image[c]) for c in oldCell],
                         pairing.across[oldCell],
                         [renamed(newFace, pairing.seam[f]) for f in oldFace],
                         pairing.offset[oldFace], stencils)
end
