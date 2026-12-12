
# Static octree decomposition. Build the complete tree, distribute its leaves
# along the Morton curve, then rebuild each rank's owned and halo leaves with
# '_octreeFromLeaves'. Every rank sees the complete source tree during setup,
# so peer halos need no handshake.
#
# Local layout: [owned + halo in Morton order | ghost]. Owned and halo leaves
# remain interleaved because the builder requires Morton order.

"""
    mortonPartition(grid::OctreeGrid, nRanks)

An octree's owner list from an equal cut of its leaves' Morton curve, each cut
moved to the nearest boundary between sibling groups, since a group can
coarsen only on one rank. The pieces are compact, nearby leaves on the curve
being nearby in space.
"""
mortonPartition(grid::OctreeGrid, nRanks::Integer) =
  siblingAligned(grid, blockPartition(grid, nRanks))


# Check whether two consecutive leaves have the same parent. Siblings form a
# contiguous run in Morton order.
@inline function _sameParent(grid::OctreeGrid{D}, a::Integer, b::Integer) where {D}
  grid.cellLevel[a] == grid.cellLevel[b] || return false
  grid.cellLevel[a] == 0 && return false          # the root has no parent
  for d = 1:D
    grid.cellIJK[a,d] >> 1 == grid.cellIJK[b,d] >> 1 || return false
  end
  return true
end

"""
    siblingAligned(tree::OctreeGrid, owner) -> owner

'owner' with every group of leaves sharing a parent given to one rank: the one
owning the first leaf of the group.

A regrid may coarsen a node only if all '2^D' children agree, so a rank holding
some of them cannot answer -- and the failure is silent, that node simply never
coarsening on that rank count. Cheap because siblings are consecutive in Morton
order: a group is a run of the leaf array, so this is one pass moving a cut by
at most '2^D - 1' cells, and a contiguous split stays contiguous (so
'mortonPartition' still hands every rank one interval of the curve).

Idempotent, and applicable to any partitioner's output:
'siblingAligned(tree, bisectionPartition(tree, n))'.
"""
function siblingAligned(grid::OctreeGrid, owner::AbstractVector)
  grid = partitionSource(grid)
  n = grid.nInteriorCells
  length(owner) == n ||
    error("owner has ", length(owner), " entries but the tree has ", n, " leaves")

  out   = Int64.(owner)
  start = 1
  for c = 2:n
    _sameParent(grid, c-1, c) || (start = c)
    out[c] = out[start]
  end
  return out
end

"""
    isSiblingAligned(tree::OctreeGrid, owner) -> Bool

Does 'owner' keep every group of leaves sharing a parent on one rank? See
'siblingAligned', which is how to make it true.
"""
function isSiblingAligned(grid::OctreeGrid, owner::AbstractVector)
  grid = partitionSource(grid)
  for c = 2:grid.nInteriorCells
    _sameParent(grid, c-1, c) && owner[c] != owner[c-1] && return false
  end
  return true
end


"""
    partitionedOctreeGrid(tree, owner, rank; haloDepth, comm = SerialComm(),
                          nRanks = maximum(owner) + 1)

This rank's piece of an octree cut by `owner`, one rank from 0 per leaf: the
leaves it owns and `haloDepth` layers of leaves around them. `tree` is the whole
tree, built on every rank. `owner` must keep each group of siblings on one
rank, as `mortonPartition`'s does; any partitioner of `partitionedUnstructGrid`
serves through it. With one rank the piece is the tree cell for cell. The
boundary conditions are the driver's, every side present on every rank:

```julia
using Oblique, MPI
comm = Oblique.MPIComm()
tree = Oblique.OctreeGrid(x0, x1; level, maxLevel, refine)
grid = Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, Oblique.nRanks(comm)),
                                 Oblique.myRank(comm);
                                 haloDepth = Oblique.haloDepth(problem, scheme), comm = comm)
```
"""
function partitionedOctreeGrid(whole::OctreeGrid{D}, owner::AbstractVector, rank::Integer;
                               haloDepth::Integer, comm::Communicator = SerialComm(),
                               nRanks::Integer = maximum(owner) + 1,
                               recipe = nothing,
                               periodic = Tuple(whole.periodic)) where {D}
  gg    = partitionSource(whole)
  wraps = Tuple(Bool.(collect(periodic)))
  nIntG = gg.nInteriorCells
  length(owner) == nIntG ||
    error("owner has ", length(owner), " entries but the tree has ", nIntG, " leaves")
  0 <= rank < nRanks || error("rank $rank outside 0:$(nRanks-1)")
  haloDepth >= 1 || error("haloDepth must be >= 1")
  # Reject a split sibling group because it would silently prevent coarsening.
  isSiblingAligned(gg, owner) ||
    error("the owner array splits a group of sibling leaves across ranks. A regrid ",
          "may only coarsen a node all of whose 2^D children agree, so a rank has to ",
          "hold all of them; the split silently disables coarsening there otherwise. ",
          "Pass the partition through siblingAligned(tree, owner) -- ",
          "mortonPartition already does.")

  any(wraps) && return _periodicOctreePiece(gg, owner, rank, haloDepth, comm, nRanks, recipe,
                                            wraps)

  # Use the same halo selection as globalIdHaloNeighbours so send and receive
  # lists stay aligned.
  ownedG = [c for c = 1:nIntG if owner[c] == rank]
  isempty(ownedG) && error("rank $rank owns no cells; the partition is degenerate")
  haloG = haloCellsOf(gg, owner, rank, haloDepth)

  # Merge owned and halo leaves in the Morton order required by the builder.
  globalOf = sort!(vcat(ownedG, haloG))

  leaves = Tuple{Int64,NTuple{D,Int64}}[
    (gg.cellLevel[c], ntuple(d -> gg.cellIJK[c,d], Val(D))) for c in globalOf]
  ownedLeaf = Bool[owner[c] == rank for c in globalOf]

  localOf = zeros(Int64, nIntG)
  for (l, gcell) in enumerate(globalOf)
    localOf[gcell] = Int64(l)
  end
  part = Partition(comm, Int64(rank), Int64(nRanks),
                   globalIdHaloNeighbours(gg, owner, rank, haloDepth, nRanks, localOf,
                                          haloG, ownedG),
                   Int64(haloDepth), Int64[])

  # Geometry uses global (x0, rootSize, ijk, level), so it remains bit-identical
  # to the serial tree, and a cell's global identity is its leaf's. A regrid's
  # repartition passes the grid's recipe, so the piece is built with its body.
  return buildOctree(Val(D), leaves, Int(gg.maxLevel), gg.x0, gg.x1;
                     owned = ownedLeaf, partition = part, recipe = recipe)
end

# The whole tree an octree's pieces are cut from: the grid itself, or for a
# periodic grid, which is its one-rank piece, its leaves of the root box built
# again without the copies. A piece of more ranks is refused.
function partitionSource(grid::OctreeGrid{D}) where {D}
  any(grid.periodic) || isDecomposed(grid) ||
    return grid
  nRanks(grid) == 1 && any(grid.periodic) ||
    error("partitionedOctreeGrid needs the global tree, and was given a grid that ",
          "is already decomposed over ", nRanks(grid), " ranks.")
  leaves = Tuple{Int64,NTuple{D,Int64}}[]
  for c = 1:grid.nInteriorCells
    ijk = ntuple(d -> grid.cellIJK[c,d], Val(D))
    _inRoot(ijk, grid.cellLevel[c]) && push!(leaves, (grid.cellLevel[c], ijk))
  end
  return buildOctree(Val(D), leaves, Int(grid.maxLevel), grid.x0, grid.x1)
end

# Rank r's piece of a periodic tree: the leaves it owns, and its halo of nodes,
# leaves moved by a whole number of root boxes along the periodic axes, found
# by closure over the tree's faces and its stencils across the periodic sides
# ('haloNodesOf'). The leaves of the root box come first, in Morton order, and
# the copies after them at their moved coordinates, whose geometry is therefore
# the moved geometry; a copy's identity is its leaf's.
function _periodicOctreePiece(gg::OctreeGrid{D}, owner, rank, haloDepth, comm, nRanks, recipe,
                              wraps::NTuple{D,Bool}) where {D}
  pairing = _octreePairing(gg, wraps)
  zero    = zeros(Int64, D)
  ownedN  = MeshNode[(Int64(c), zero) for c = 1:gg.nInteriorCells if owner[c] == rank]
  isempty(ownedN) && error("rank $rank owns no cells; the partition is degenerate")
  haloN   = haloNodesOf(gg, pairing, owner, rank, haloDepth)

  inRoot = sort!([c for (c, k) in Iterators.flatten((ownedN, haloN)) if iszero(k)])
  copies = MeshNode[nd for nd in haloN if !iszero(nd[2])]
  leaves = Tuple{Int64,NTuple{D,Int64}}[
    (gg.cellLevel[c], ntuple(d -> gg.cellIJK[c,d], Val(D))) for c in inRoot]
  for (c, k) in copies
    all(s -> abs(s) <= 1, k) ||
      error("the tree is too coarse for a halo of ", haloDepth, " across its periodic ",
            "sides: the halo reaches more than one root box. Raise the tree's level.")
    l = gg.cellLevel[c]
    push!(leaves, (l, ntuple(d -> gg.cellIJK[c,d] + k[d] * (Int64(1) << l), Val(D))))
  end
  ownedLeaf = vcat(Bool[owner[c] == rank for c in inRoot], falses(length(copies)))

  localOf = Dict{MeshNode,Int64}()
  for (l, c) in enumerate(inRoot)
    localOf[(c, zero)] = l
  end
  for (j, nd) in enumerate(copies)
    localOf[nd] = length(inRoot) + j
  end
  part = Partition(comm, Int64(rank), Int64(nRanks),
                   nodeHaloNeighbours(gg, pairing, owner, rank, haloDepth, nRanks, localOf, haloN),
                   Int64(haloDepth), Int64[])
  return buildOctree(Val(D), leaves, Int(gg.maxLevel), gg.x0, gg.x1;
                     owned = ownedLeaf, partition = part, recipe = recipe, periodic = wraps)
end

# A periodic tree's pairing, for closure over its nodes: each leaf's neighbours
# across its faces and at its corners, as nodes, a region beyond a periodic
# side being the one across from it, moved by a root box along that axis.
function _octreePairing(gg::OctreeGrid{D}, periodic::NTuple{D,Bool}) where {D}
  n      = gg.nInteriorCells
  level(c) = Int(gg.cellLevel[c])
  ijkOf(c) = ntuple(d -> gg.cellIJK[c,d], Val(D))
  leafOf = Dict{Int64,Int64}(_leafKey(ijkOf(c), level(c), Val(D)) => Int64(c) for c = 1:n)
  maxLevel = Int(gg.maxLevel)

  # The region at nijk, level L, taken back into the root box, and by how many
  # root boxes it was moved; nothing beyond a side that is not periodic.
  function across(nijk, L)
    lim = Int64(1) << L
    any(d -> !periodic[d] && (nijk[d] < 0 || nijk[d] >= lim), 1:D) && return nothing
    return ntuple(d -> mod(nijk[d], lim), Val(D)), Int64[fld(nijk[d], lim) for d = 1:D]
  end

  cornerOffsets = NTuple{D,Int64}[]
  for i = 0 : 3^D - 1
    t = ntuple(d -> Int64((i ÷ 3^(d-1)) % 3 - 1), Val(D))
    all(x -> x != 0, t) && push!(cornerOffsets, t)
  end

  face, corner = ([MeshNode[] for _ = 1:n] for _ = 1:2)
  buf = Int64[]
  for c = 1:n
    L, ijk = level(c), ijkOf(c)
    for d = 1:D, high in (false, true)
      a = across(ntuple(k -> k == d ? ijk[k] + (high ? 1 : -1) : ijk[k], Val(D)), L)
      a === nothing && continue
      region, shift = a
      empty!(buf)
      _leavesCovering!(buf, leafOf, region, L, maxLevel, Val(D))
      for nb in buf
        _touchesRegionFace(level(nb), gg.cellIJK[nb,d], L, region[d], high) || continue
        (Int64(nb), shift) in face[c] || push!(face[c], (Int64(nb), shift))
      end
    end
    for off in cornerOffsets
      a = across(ntuple(d -> ijk[d] + off[d], Val(D)), L)
      a === nothing && continue
      region, shift = a
      empty!(buf)
      _leavesCovering!(buf, leafOf, region, L, maxLevel, Val(D))
      for nb in buf
        (Int64(nb), shift) in corner[c] || push!(corner[c], (Int64(nb), shift))
      end
    end
  end
  wide  = [vcat(face[c], corner[c]) for c = 1:n]
  names = Symbol[name for d = 1:D if periodic[d] for name in _octreeSideNames[2d-1:2d]]
  translation = [[k == d ? gg.rootSize[d] : 0.0 for k = 1:D] for d = 1:D]
  return PeriodicPairing(names, translation, zeros(Int64, gg.nCells), zeros(Int64, gg.nCells),
                         zeros(Int64, gg.nFaces), zeros(Int64, gg.nFaces), [face, corner, wide])
end


"""
    loopbackOctreeGrids(global, owner; haloDepth)

Every rank of an octree decomposition, in one process and wired to one another
through a shared 'LoopbackWorld'. The counterpart of 'loopbackGrids' and
'loopbackUnstructGrids'.
"""
function loopbackOctreeGrids(gg::OctreeGrid, owner::AbstractVector; haloDepth::Integer)
  n     = Int(maximum(owner)) + 1
  world = LoopbackWorld(n)
  grids = [partitionedOctreeGrid(gg, owner, r; haloDepth = haloDepth,
                                 comm = LoopbackComm(world, r), nRanks = n)
           for r = 0:n-1]
  for r = 1:n
    world.grids[r] = grids[r]
  end
  return grids, world
end
