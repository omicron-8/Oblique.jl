
# Local layout: [owned | halo | ghost], each block in ascending global order.
# Owned cells are advanced, halo cells carry exchanged neighbour states, and
# ghosts store physical boundary conditions.
#
# Keep a face only when both cells are local. The outer halo may therefore have
# incomplete stencils, but gradients are restricted to cells whose stencils are
# complete. Preserve global order so sums match serial bit for bit.
#
# Recompute halo slopes locally. Exchanging them would add traffic and another
# synchronisation point; only U is exchanged.

# Three partitioners: predictable, geometric, and externally supplied.

"""
    blockPartition(grid, nRanks)

An owner list of contiguous blocks of the cells' order, one rank from 0 per
cell. On an unstructured grid built from structured vertices the blocks are
slabs; on an octree, whose leaves are in Morton order, they are the usual
equal cut of the curve, which `mortonPartition` takes.
"""
function blockPartition(grid::FaceBasedGrid, nRanks::Integer)
  n     = partitionSource(grid).nInteriorCells
  owner = Vector{Int64}(undef, n)
  for c = 1:n
    owner[c] = min(nRanks - 1, ((c - 1) * nRanks) ÷ n)
  end
  return owner
end

"""
    bisectionPartition(grid, nRanks)

An owner list by recursive coordinate bisection: the cells split across their
longest axis in the proportion the two halves of the rank range need, then
each half again. The pieces come out compact, and a halo's cost grows with a
piece's surface. Any rank count.
"""
function bisectionPartition(grid::FaceBasedGrid{D}, nRanks::Integer) where {D}
  mesh  = partitionSource(grid)
  n     = mesh.nInteriorCells
  owner = Vector{Int64}(undef, n)

  function recurse(cells::Vector{Int}, rank0::Int, nR::Int)
    if nR == 1
      for c in cells
        owner[c] = rank0
      end
      return
    end

    # Longest axis of this set's bounding box.
    axis, best = 1, -Inf
    for d = 1:D
      lo =  Inf
      hi = -Inf
      for c in cells
        x  = cellCentroid(mesh, c)[d]
        lo = min(lo, x)
        hi = max(hi, x)
      end
      hi - lo > best && (best = hi - lo; axis = d)
    end

    # Break coordinate ties by cell id so the split is deterministic.
    sort!(cells, by = c -> (cellCentroid(mesh, c)[axis], c))

    nLo = nR ÷ 2
    cut = round(Int, length(cells) * nLo / nR)
    recurse(cells[1:cut],     rank0,       nLo)
    recurse(cells[cut+1:end], rank0 + nLo, nR - nLo)
    return
  end

  recurse(collect(1:n), 0, Int(nRanks))
  return owner
end

"""
    readPartition(file, nCells)

An owner list read from a file of one rank from 0 per cell, a line each: the
way a partitioner such as METIS is used without depending on it.
"""
function readPartition(filename::AbstractString, nInteriorCells::Integer)
  owner = Int64[]
  for line in eachline(filename)
    s = strip(line)
    (isempty(s) || startswith(s, "#")) && continue
    push!(owner, parse(Int64, s))
  end
  length(owner) == nInteriorCells ||
    error("partition file ", filename, " has ", length(owner), " entries, ",
          "but the mesh has ", nInteriorCells, " interior cells")
  return owner
end


# Cells reachable in one step through faces or any stored stencil kind. This
# keeps halo construction independent of the equation's selected stencil.
function adjacentCells!(buf::Vector{Int}, grid::FaceBasedGrid, cell::Integer)
  empty!(buf)
  for i = 1:nCellFaces(grid, cell)
    nbr, _, _ = cellFaceGeom(grid, cell, i)
    push!(buf, nbr)
  end
  for s = 1:grid.nStencils
    for nbr in entries(grid.stencil[s], cell)
      push!(buf, nbr)
    end
  end
  return buf
end

# Closure distance from the seed set up to 'depth'. -1 means farther away.
# Do not traverse ghost cells across physical boundaries.
function closureLayers(grid::FaceBasedGrid, seed::AbstractVector{Bool}, depth::Integer)
  nInt  = grid.nInteriorCells
  layer = fill(-1, grid.nCells)
  front = Int[]
  buf   = Int[]

  for c = 1:nInt
    if seed[c]
      layer[c] = 0
      push!(front, c)
    end
  end

  for d = 1:depth
    nxt = Int[]
    for c in front
      for nbr in adjacentCells!(buf, grid, c)
        nbr <= nInt        || continue
        layer[nbr] == -1   || continue
        layer[nbr] = d
        push!(nxt, nbr)
      end
    end
    front = nxt
    isempty(front) && break
  end

  return layer
end

# Sorted halo cells held by rank r. Recompute peer closures from the shared
# serial mesh instead of adding a setup handshake.
function haloCellsOf(grid::FaceBasedGrid, owner::AbstractVector, rank::Integer,
                     haloDepth::Integer)
  seed  = [owner[c] == rank for c = 1:grid.nInteriorCells]
  layer = closureLayers(grid, seed, haloDepth)
  return [c for c = 1:grid.nInteriorCells if 1 <= layer[c] <= haloDepth]
end


# Partitioned unstructured grid.

# A periodic piece's own record: the mesh it was cut from, whose recipe is its
# pairing, and each of the piece's cells' shifts.
struct PeriodicPiece{G}
  source :: G
  shift  :: Vector{Vector{Int64}}
end

# The mesh an unstructured grid's pieces are cut from: the grid itself, or the
# periodic mesh a periodic piece was cut from.
partitionSource(grid::FaceBasedGrid) = grid
partitionSource(grid::UnstructGrid) =
  grid.recipe isa PeriodicPiece ? grid.recipe.source : grid

meshPairing(grid::UnstructGrid) =
  grid.recipe isa PeriodicPairing ? grid.recipe : PeriodicPairing(grid.nCells, grid.nFaces)

# The node a cell of the mesh stands for, seen from shift k: itself, or for a
# paired face's ghost its image moved by the pair; 'nothing' for a condition's
# ghost.
@inline function _nodeOf(gg, pairing, nbr, k)
  nbr <= gg.nInteriorCells && return (Int64(nbr), k)
  pairing.image[nbr] != 0 && return (pairing.image[nbr], _shifted(k, pairing.across[nbr]))
  return nothing
end

# Stencil kind s of cell c as nodes relative to the cell: the mesh's own, or
# on a periodic mesh the pairing's, which reaches across its sides.
_stencilNodes(gg, pairing, s, c, zero) =
  isempty(pairing.stencils) ? ((Int64(nbr), zero) for nbr in entries(gg.stencil[s], c)) :
                              pairing.stencils[s][c]

# The nodes one closure step from node (c, k): across its faces and through
# every stored stencil kind, so the halo does not depend on the equation's.
function adjacentNodes!(buf::Vector{MeshNode}, gg, pairing, c::Integer, k)
  empty!(buf)
  for i = 1:nCellFaces(gg, c)
    nd = _nodeOf(gg, pairing, cellFaceGeom(gg, c, i)[1], k)
    nd === nothing || push!(buf, nd)
  end
  zero = zeros(Int64, length(k))
  for s = 1:gg.nStencils, (nbr, rel) in _stencilNodes(gg, pairing, s, c, zero)
    push!(buf, (nbr, iszero(rel) ? k : k + rel))
  end
  return buf
end

# Rank r's halo in node order: every node within 'haloDepth' closure steps of
# the cells it owns and not one of them, a copy of its own cell across a
# periodic side included. Every rank computes every other's from the same
# mesh, so send and receive lists agree with no handshake.
function haloNodesOf(gg, pairing, owner, rank::Integer, haloDepth::Integer)
  zero  = zeros(Int64, length(pairing.translation))
  front = MeshNode[(Int64(c), zero) for c = 1:gg.nInteriorCells if owner[c] == rank]
  seen  = Set{MeshNode}(front)
  halo  = MeshNode[]
  buf   = MeshNode[]
  for _ = 1:haloDepth
    next = MeshNode[]
    for (c, k) in front
      for nd in adjacentNodes!(buf, gg, pairing, c, k)
        nd in seen && continue
        push!(seen, nd)
        push!(next, nd)
        push!(halo, nd)
      end
    end
    front = next
    isempty(front) && break
  end
  return sort!(halo)
end

"""
    partitionedUnstructGrid(grid, owner, rank; haloDepth, comm = SerialComm(),
                            nRanks = maximum(owner) + 1)

This rank's piece of an unstructured grid cut by `owner`, one rank from 0 per
cell: the cells it owns and `haloDepth` layers of the cells around them, the
halo filled by exchange. Every rank holds the whole grid while it cuts its
piece. With one rank it is the grid renumbered by identity, so a decomposed run
equals the serial one bit for bit. A periodic grid's pieces reach across a
paired side through their halo. The boundary conditions are the driver's, set
by name, every group present on every rank.
"""
function partitionedUnstructGrid(whole::UnstructGrid{D}, owner::AbstractVector, rank::Integer;
                                 haloDepth::Integer, comm::Communicator = SerialComm(),
                                 nRanks::Integer = maximum(owner) + 1) where {D}
  gg      = partitionSource(whole)
  pairing = meshPairing(gg)
  nIntG   = gg.nInteriorCells
  length(owner) == nIntG ||
    error("owner has ", length(owner), " entries but the mesh has ", nIntG, " interior cells")
  0 <= rank < nRanks || error("rank $rank outside 0:$(nRanks-1)")
  haloDepth >= 1 || error("haloDepth must be >= 1")

  # --- Local cells: [owned | halo | ghost], each block in node order ---
  P    = length(pairing.translation)
  zero = zeros(Int64, P)
  ownedN = MeshNode[(Int64(c), zero) for c = 1:nIntG if owner[c] == rank]
  haloN  = haloNodesOf(gg, pairing, owner, rank, haloDepth)
  isempty(ownedN) && error("rank $rank owns no cells; the partition is degenerate")

  shiftsOf = Dict{Int64,Vector{Vector{Int64}}}()
  for (c, k) in Iterators.flatten((ownedN, haloN))
    push!(get!(shiftsOf, c, Vector{Int64}[]), k)
  end
  foreach(sort!, values(shiftsOf))
  noShifts = Vector{Int64}[]

  # A condition's ghost for every local cell beside it; a paired face has none.
  ghostN = MeshNode[]
  for f = 1:gg.nFaces
    cL, cR = LCell(gg, f), RCell(gg, f)
    gh, re = isGhost(gg, cL) ? (cL, cR) : isGhost(gg, cR) ? (cR, cL) : (0, 0)
    (gh == 0 || pairing.image[gh] != 0) && continue
    for k in get(shiftsOf, re, noShifts)
      push!(ghostN, (Int64(gh), k))
    end
  end
  sort!(unique!(ghostN))

  nodes   = vcat(ownedN, haloN, ghostN)
  localOf = Dict{MeshNode,Int64}(nd => l for (l, nd) in enumerate(nodes))
  nOwned  = length(ownedN)
  nReal   = nOwned + length(haloN)
  nCells  = length(nodes)
  cellType = [l <= nOwned ? INTERIOR : l <= nReal ? HALO : GHOST for l = 1:nCells]

  # --- Faces ---
  # Each face of the mesh at each shift where both its cells are local, a
  # paired face as the seam of its pair's first patch, between a cell and the
  # copy of its partner's. The faces an owned cell reads come first, so a face
  # loop stops at nComputed, and each block is in the mesh's order, so every
  # cell's and every group's face list keeps its order, the serial summation
  # order.
  computedN, skippedN = MeshNode[], MeshNode[]
  ends = Dict{MeshNode,Tuple{Int64,Int64}}()
  for f = 1:gg.nFaces
    cL, cR = LCell(gg, f), RCell(gg, f)
    if pairing.seam[f] != 0
      pairing.seam[f] == f || continue
      for k in get(shiftsOf, cR, noShifts)
        l = get(localOf, (pairing.image[cL], _shifted(k, pairing.across[cL])), 0)
        l == 0 && continue
        r = localOf[(Int64(cR), k)]
        ends[(Int64(f), k)] = (l, r)
        push!(l <= nOwned || r <= nOwned ? computedN : skippedN, (Int64(f), k))
      end
    else
      for k in get(shiftsOf, isGhost(gg, cL) ? cR : cL, noShifts)
        l, r = get(localOf, (Int64(cL), k), 0), get(localOf, (Int64(cR), k), 0)
        (l == 0 || r == 0) && continue
        ends[(Int64(f), k)] = (l, r)
        push!(l <= nOwned || r <= nOwned ? computedN : skippedN, (Int64(f), k))
      end
    end
  end
  faceN     = vcat(computedN, skippedN)
  nComputed = length(computedN)
  nFaces    = length(faceN)
  faceOf    = Dict{MeshNode,Int64}(fk => l for (l, fk) in enumerate(faceN))

  # --- Vertices in the mesh's order ---
  vertN = MeshNode[]
  for l = 1:nReal, v in entries(gg.cellVerts, nodes[l][1])
    push!(vertN, (Int64(v), nodes[l][2]))
  end
  sort!(unique!(vertN))
  vertOf = Dict{MeshNode,Int64}(vk => l for (l, vk) in enumerate(vertN))

  # --- Geometry, a copy's moved by its shift ---
  translation(k, d) = sum(k[p] * pairing.translation[p][d] for p = 1:P if k[p] != 0; init = 0.0)
  moved(x, k, d) = iszero(k) ? x : x + translation(k, d)

  L = Vector{Int64}(undef, nFaces)
  R = Vector{Int64}(undef, nFaces)
  faceArea     = Vector{Float64}(undef, nFaces)
  faceNormal   = Matrix{Float64}(undef, nFaces, D)
  faceCentroid = Matrix{Float64}(undef, nFaces, D)
  for (l, (f, k)) in enumerate(faceN)
    L[l], R[l] = ends[(f, k)]
    faceArea[l] = gg.faceArea[f]
    for d = 1:D
      faceNormal[l, d]   = gg.faceNormal[f, d]
      faceCentroid[l, d] = moved(gg.faceCentroid[f, d], k, d)
    end
  end

  vertCoord = Matrix{Float64}(undef, length(vertN), D)
  for (l, (v, k)) in enumerate(vertN), d = 1:D
    vertCoord[l, d] = moved(gg.vertCoord[v, d], k, d)
  end

  # The face a cell of the mesh reads as f, at the cell's shift k.
  faceAt(f, k) = pairing.seam[f] == 0 ? (Int64(f), k) :
                 (pairing.seam[f], pairing.offset[f] == 0 ? k : _shifted(k, pairing.offset[f]))

  cellVolume   = Vector{Float64}(undef, nCells)
  cellCentroid = Matrix{Float64}(undef, nCells, D)
  cellVerts    = [Int[] for _ = 1:nCells]
  cellFaces    = [Int[] for _ = 1:nCells]
  stencilData  = [[Int[] for _ = 1:nCells] for _ = 1:gg.nStencils]
  for (l, (c, k)) in enumerate(nodes)
    cellVolume[l] = gg.cellVolume[c]
    for d = 1:D
      cellCentroid[l, d] = moved(gg.cellCentroid[c, d], k, d)
    end
    for v in entries(gg.cellVerts, c)
      push!(cellVerts[l], vertOf[(Int64(v), k)])
    end
    for f in entries(gg.cellFaces, c)
      lf = get(faceOf, faceAt(f, k), 0)
      lf != 0 && push!(cellFaces[l], lf)
    end
    l <= nReal || continue
    for s = 1:gg.nStencils, (nbr, rel) in _stencilNodes(gg, pairing, s, c, zero)
      ln = get(localOf, (nbr, iszero(rel) ? k : k + rel), 0)
      ln != 0 && push!(stencilData[s][l], ln)
    end
  end

  # --- Boundary groups ---
  # Keep named groups even when empty. Partition seams receive no group and do
  # not appear as physical boundaries to limiters, nor does a periodic pair.
  boundaryGroup = Pair{Symbol,BoundaryFaces}[]
  for (name, gGroup) in gg.boundaryGroup
    if name in pairing.names
      push!(boundaryGroup, name => BoundaryFaces())
      continue
    end
    keep = [(ib, k) for ib = 1:gGroup.nf for k in get(shiftsOf, gGroup.bcell[ib], noShifts)
            if haskey(faceOf, (Int64(gGroup.bface[ib]), k))]
    push!(boundaryGroup, name => BoundaryFaces(length(keep),
            [localOf[(Int64(gGroup.bcell[ib]), k)] for (ib, k) in keep],
            [localOf[(Int64(gGroup.gcell[ib]), k)] for (ib, k) in keep],
            [gGroup.normalDirection[ib]             for (ib, k) in keep],
            [faceOf[(Int64(gGroup.bface[ib]), k)]   for (ib, k) in keep],
            [gGroup.dx[ib]                          for (ib, k) in keep]))
  end

  # --- Grid ---
  nBoundaryFaces = count(l -> cellType[L[l]] == GHOST || cellType[R[l]] == GHOST, 1:nFaces)
  mesh = UnstructMeshH{D}(
    nCells          = nCells,
    nInteriorCells  = nReal,          # owned + halo: every cell with real state
    nFaces          = nFaces,
    nComputedFaces  = nComputed,
    nVerts          = length(vertN),
    cellType        = cellType,

    nBoundaryCells  = nCells - nReal,
    nBoundaryFaces  = nBoundaryFaces,
    nInternalFaces  = nFaces - nBoundaryFaces,
    nBoundaryGroups = length(boundaryGroup),

    nStencils       = gg.nStencils,

    RCell           = R,
    LCell           = L,

    stencil         = ntuple(s -> CSRList(stencilData[s]), 3),
    cellVerts       = CSRList(cellVerts),
    cellFaces       = CSRList(cellFaces),
    faceVerts       = CSRList([[vertOf[(Int64(v), k)] for v in entries(gg.faceVerts, f)]
                               for (f, k) in faceN]),

    vertCoord       = vertCoord,
    faceArea        = faceArea,
    faceNormal      = faceNormal,
    faceCentroid    = faceCentroid,
    cellVolume      = cellVolume,
    cellCentroid    = cellCentroid,

    hasBoundary     = fill(false, nCells),     # derived below
    needsGradient   = fill(false, nCells),

    # Global identity, a copy's its cell's, with -1 for ghosts.
    domainCell      = [l <= nReal ? domainCellId(gg, nodes[l][1]) : Int64(-1) for l = 1:nCells],
  )

  # --- Partition ---
  part = Partition(comm, Int64(rank), Int64(nRanks),
                   nodeHaloNeighbours(gg, pairing, owner, rank, haloDepth, nRanks, localOf, haloN),
                   Int64(haloDepth), Int64[])

  # hasBoundary comes from the physical groups only, never partition seams. A
  # duct's piece keeps the section the whole duct was built with.
  grid = Domain(withCellMasks(mesh, boundaryGroup), boundaryGroup; partition = part,
                recipe = P == 0 ? ductSection(gg) : PeriodicPiece(gg, [k for (_, k) in nodes]))
  for name in pairing.names
    setBC!(grid, name, Periodic())
  end
  return grid
end

# Send and receive lists in node order: from rank s, this rank's halo copies of
# the cells s owns; to it, the cells this rank owns that s's halo copies. Both
# ranks enumerate the same nodes, so the lists agree without a handshake. A
# periodic piece is among its own neighbours when its halo copies its cells.
function nodeHaloNeighbours(gg, pairing, owner, rank, haloDepth, nRanks, localOf, haloN)
  zero = zeros(Int64, length(pairing.translation))
  out  = HaloNeighbour[]
  for s = 0:nRanks-1
    recvN = [nd for nd in haloN if owner[nd[1]] == s]
    sHalo = s == rank ? haloN : haloNodesOf(gg, pairing, owner, s, haloDepth)
    sendN = [nd for nd in sHalo if owner[nd[1]] == rank]
    (isempty(recvN) && isempty(sendN)) && continue
    push!(out, HaloNeighbour(Int64(s), [localOf[(c, zero)] for (c, _) in sendN],
                             [localOf[nd] for nd in recvN]))
  end
  return out
end

# Send and receive lists in global cell order. Both ranks enumerate the same
# halo/owned intersection, so lists agree without a handshake. The octree
# partitioner reuses this grid-independent construction.
function globalIdHaloNeighbours(gg, owner, rank, haloDepth, nRanks, localOf, haloG, ownedG)
  ownedSet = Set(ownedG)

  out = HaloNeighbour[]
  for s = 0:nRanks-1
    s == rank && continue

    recvG = sort!([c for c in haloG if owner[c] == s])

    # Owned cells requested by rank s: its halo intersected with mine.
    sHalo = haloCellsOf(gg, owner, s, haloDepth)
    sendG = sort!([c for c in sHalo if c in ownedSet])

    (isempty(recvG) && isempty(sendG)) && continue
    push!(out, HaloNeighbour(Int64(s),
                             [localOf[c] for c in sendG],
                             [localOf[c] for c in recvG]))
  end
  return out
end

"""
    loopbackUnstructGrids(global, owner; haloDepth)

Every rank of an unstructured decomposition, in one process and wired to one
another through a shared 'LoopbackWorld'. The counterpart of 'loopbackGrids'.
"""
function loopbackUnstructGrids(gg::UnstructGrid, owner::AbstractVector; haloDepth::Integer)
  n     = Int(maximum(owner)) + 1
  world = LoopbackWorld(n)
  grids = [partitionedUnstructGrid(gg, owner, r; haloDepth = haloDepth,
                                   comm = LoopbackComm(world, r), nRanks = n)
           for r = 0:n-1]
  for r = 1:n
    world.grids[r] = grids[r]
  end
  return grids, world
end
