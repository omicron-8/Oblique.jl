# A decomposed OpenFOAM case read rank by rank: each rank reads its own
# 'processor<N>' piece, and no rank holds the whole mesh. A piece's addressing
# files give each of its points, faces and cells its number in the whole mesh,
# so a rank renumbers its piece in the whole mesh's order and computes its own
# cells as the whole mesh's builder computes them, in the same order. The
# ranks then send one another the cells their halos need, and each rank cuts
# its grid from the cells it holds as 'partitionedUnstructGrid' cuts it from
# the whole mesh.

# A processor's piece in the whole mesh's order: its points, faces and cells
# each ascending in the whole mesh's numbers, a face's points as the whole mesh
# orients them, out of its owner. The internal faces come first, those on a
# processor patch among them, a cell across a processor patch being 0; then
# the faces of each physical patch in turn, in 'patches'.
struct PolyMeshPiece
  dir     :: String
  dim     :: Int
  mesh    :: PolyMeshData
  cellId  :: Vector{Int64}     # each cell's number in the whole mesh, from 1
  faceId  :: Vector{Int64}
  pointId :: Vector{Int64}
end

# One of a cell's faces as its owner sends the cell. The face's owner carries
# its points and geometry; its other cell names it only.
struct FaceRecord
  id       :: Int64             # in the whole mesh, from 1
  owns     :: Bool              # the cell is the face's owner
  group    :: Int64             # its boundary group, or 0 for an internal face
  points   :: Vector{Int64}     # a 3D face's points as the whole mesh orients them, a 2D face's edge
  area     :: Float64
  normal   :: Vector{Float64}   # from L to R, as the builder stores it
  centroid :: Vector{Float64}
end

# A cell as its owner sends it, in the whole mesh's numbers.
struct CellRecord
  id       :: Int64
  rank     :: Int64                    # its owner
  volume   :: Float64
  centroid :: Vector{Float64}
  points   :: Vector{Int64}            # in the order the builder lists them
  coords   :: Matrix{Float64}          # (point, D)
  holders  :: Vector{Vector{Int64}}    # per point, every rank owning a cell at it
  faces    :: Vector{FaceRecord}       # in the whole mesh's order
end

"""
    readDecomposedPolyMesh(case; haloDepth, comm = SerialComm(), dim = nothing)

This rank's piece of a case OpenFOAM's `decomposePar` cut, read from the rank's
own `processor<N>` directory: the grid `partitionedUnstructGrid` cuts from the
whole mesh by OpenFOAM's owner of each cell, bit for bit, with no rank holding
the whole mesh. The run has as many ranks as the case has pieces, and every
rank calls it together. A periodic case is refused; read it whole with
`readPolyMesh`.
"""
function readDecomposedPolyMesh(case::AbstractString; haloDepth::Integer,
                                comm::Communicator = SerialComm(),
                                dim::Union{Nothing,Integer} = nothing)
  rank, nR = myRank(comm), nRanks(comm)
  haloDepth >= 1 || error("haloDepth must be >= 1")
  piece = _collectively(() -> _readPiece(case, rank, nR, dim), comm)

  # The pieces tile the whole mesh's cells, each once.
  nCells, largest = globalSum(comm, length(piece.cellId)), globalMax(comm, maximum(piece.cellId))
  nCells == largest ||
    error("OpenFOAM mesh: ", case, ": the pieces hold ", nCells, " cells, numbered up to ",
          largest, " in the whole mesh.")

  extents = piece.dim == 2 ? _reducedExtents(comm, _emptyExtents(piece.mesh)) : nothing
  owned, shared, names = _collectively(() -> _pieceCells(piece, rank, extents), comm)
  holders = _sharedPointHolders(comm, shared)
  for r in owned, (i, p) in enumerate(r.points)
    append!(r.holders[i], get(holders, p, [rank]))
  end

  known = _haloCells(comm, owned, haloDepth, piece.dim)
  fragment, owner = _fragmentGrid(known, names, piece.dim)
  return partitionedUnstructGrid(fragment, owner, rank; haloDepth = haloDepth, comm = comm,
                                 nRanks = nR)
end

"""
    loopbackDecomposedPolyMesh(case; haloDepth, dim = nothing)

Every rank's grid of a decomposed case, in one process and wired to one another
through a shared 'LoopbackWorld'. The counterpart of 'loopbackUnstructGrids'.
"""
function loopbackDecomposedPolyMesh(case::AbstractString; haloDepth::Integer,
                                    dim::Union{Nothing,Integer} = nothing)
  n     = _pieceCount(case)
  world = LoopbackWorld(n)
  grids = Vector{Any}(nothing, n)
  lockstep(world) do r
    grids[r] = readDecomposedPolyMesh(case; haloDepth = haloDepth, dim = dim,
                                      comm = LoopbackComm(world, r - 1))
  end
  grids = [g for g in grids]
  for r = 1:n
    world.grids[r] = grids[r]
  end
  return grids, world
end

# Run 'f' on every rank, and raise on every rank if it raised on any, so that a
# refusal on one rank is not a hang on the others.
function _collectively(f, comm)
  result, failure = nothing, nothing
  try
    result = f()
  catch e
    failure = e
  end
  if globalOr(comm, failure !== nothing)
    failure === nothing && error("OpenFOAM mesh: another rank refused its piece.")
    throw(failure)
  end
  return result
end

# The case's pieces, 'processor0' on.
function _pieceCount(case)
  n = 0
  while isdir(joinpath(case, "processor$n"))
    n += 1
  end
  n > 0 || error("OpenFOAM mesh: ", case, " holds no 'processor0' piece; is it decomposed?")
  return n
end

# ------------------------------------------------------------- the piece ---

# This rank's piece, renumbered in the whole mesh's order. A flipped face is
# OpenFOAM's 'reverseFace' of the whole mesh's, which keeps its first point and
# reverses the rest, so reversing it again gives the whole mesh's points in its
# own order.
function _readPiece(case, rank, nR, dim)
  nPieces = _pieceCount(case)
  nPieces == nR ||
    error("OpenFOAM mesh: ", case, " is decomposed into ", nPieces, " pieces, and the run has ",
          nR, " rank", nR == 1 ? "" : "s", "; each rank reads its own.")
  m   = readPolyMeshData(joinpath(case, "processor$rank"))
  dir = joinpath(case, "processor$rank", "constant", "polyMesh")
  bad(msg...) = error("OpenFOAM mesh: ", dir, ": ", msg...)
  labels(name) = _readLabels!(_openFoamFile(dir, name, ("labelList",)))
  cellId, faceId, pointId = labels("cellProcAddressing") .+ 1, labels("faceProcAddressing"),
                            labels("pointProcAddressing") .+ 1
  for (name, n, N) in (("cellProcAddressing", length(cellId), m.nCells),
                       ("faceProcAddressing", length(faceId), length(m.faces)),
                       ("pointProcAddressing", length(pointId), size(m.points, 1)))
    n == N || bad("'", name, "' lists ", n, " entries for ", N, ".")
  end
  m.nCells > 0 || bad("the piece holds no cells.")
  for p in m.patches
    p.type === :cyclic &&
      bad("patch '", p.name, "' is cyclic; a periodic case is read whole, by readPolyMesh, ",
          "and cut by partitionedUnstructGrid.")
    p.type === :processor && !(0 <= p.neighbProcNo < nR && p.myProcNo == rank) &&
      bad("processor patch '", p.name, "' joins ranks ", p.myProcNo, " and ", p.neighbProcNo, ".")
  end
  D = _polyMeshDimension(m, dir, dim)

  pointOrder = sortperm(pointId)
  cellOrder  = sortperm(cellId)
  faceOrder  = sortperm(abs.(faceId))
  newPoint, newCell = invperm(pointOrder), invperm(cellOrder)
  patchOf = zeros(Int, length(m.faces))
  for (j, p) in enumerate(m.patches)
    patchOf[p.start : p.start + p.nFaces - 1] .= j
  end
  physical = [j for (j, p) in enumerate(m.patches) if p.type !== :processor]
  groupOf  = zeros(Int, length(m.patches))
  groupOf[physical] = 1 : length(physical)

  faces, owner, neighbour, patch = Vector{Int}[], Int[], Int[], Int[]
  for lf in faceOrder
    pts = [newPoint[p] for p in entries(m.faces, lf)]
    flipped = faceId[lf] < 0
    flipped && reverse!(view(pts, 2:length(pts)))
    o, nb, j = newCell[m.owner[lf]], 0, patchOf[lf]
    if j == 0
      nb = newCell[m.neighbour[lf]]
      flipped && ((o, nb) = (nb, o))
    elseif m.patches[j].type === :processor
      flipped && ((o, nb) = (0, o))
    else
      flipped && bad("face ", lf - 1, " of patch '", m.patches[j].name, "' is flipped.")
    end
    push!(faces, pts)
    push!(owner, o)
    push!(neighbour, nb)
    push!(patch, j == 0 ? 0 : groupOf[j])
  end
  issorted(patch) ||
    bad("its faces, in the whole mesh's order, are not the internal faces and then each ",
        "patch's in turn.")
  nInternal = count(==(0), patch)
  patches = PolyPatch[]
  for (g, j) in enumerate(physical)
    p = m.patches[j]
    push!(patches, PolyPatch(p.name, p.type, count(<(g), patch) + 1, count(==(g), patch),
                             p.neighbourPatch, p.separation, -1, -1))
  end
  mesh = PolyMeshData(m.points[pointOrder, :], CSRList(faces), owner, neighbour[1:nInternal],
                      m.nCells, patches)
  return PolyMeshPiece(dir, D, mesh, cellId[cellOrder], abs.(faceId[faceOrder]),
                       pointId[pointOrder])
end

# The collapse's extents over every rank, so each decides as the whole mesh would.
function _reducedExtents(comm, e)
  for a = 1:3
    e.pointMin[a] = globalMin(comm, e.pointMin[a])
    e.pointMax[a] = globalMax(comm, e.pointMax[a])
    e.sideMin[a]  = globalMin(comm, e.sideMin[a])
    e.sideMax[a]  = globalMax(comm, e.sideMax[a])
    e.flat[a]     = globalMax(comm, e.flat[a])
  end
  return e
end

# The cells this rank owns, as the builder computes them from the whole mesh:
# each face's geometry from its points, a 3D cell's from its faces in the
# whole mesh's order and a 2D cell's from its polygon. A 2D face's geometry
# needs its owner's polygon, so a face across a processor patch is the
# owner's rank's to compute and send. Returns the cells' records, the points on
# a processor patch, and the boundary groups' names in the file's order.
function _pieceCells(piece::PolyMeshPiece, rank, extents)
  m, D  = piece.mesh, piece.dim
  nInt  = length(m.neighbour)
  patchOf = zeros(Int, length(m.faces))
  for (j, p) in enumerate(m.patches)
    patchOf[p.start : p.start + p.nFaces - 1] .= j
  end
  if D == 3
    pts, faces, owner = m.points, m.faces, m.owner
    faceOf, pointId   = 1 : length(m.faces), piece.pointId
  else
    c = _collapse2D(m, piece.dir, extents)
    pts, faces, owner = c.points, c.faces, c.owner
    faceOf, pointId   = c.kept, piece.pointId[c.keep]
  end
  # The boundary groups are the patches but the 'empty' ones a 2D mesh drops.
  groupOf, names = zeros(Int, length(m.patches)), Symbol[]
  for (j, p) in enumerate(m.patches)
    p.type === :empty && continue
    push!(names, p.name)
    groupOf[j] = length(names)
  end
  nF = length(owner)
  neighbour = [faceOf[f] <= nInt ? m.neighbour[faceOf[f]] : 0 for f = 1:nF]
  group     = [patchOf[faceOf[f]] == 0 ? 0 : groupOf[patchOf[faceOf[f]]] for f = 1:nF]

  cellFaces = [Int[] for _ = 1:m.nCells]
  owns, neighbours = [Int[] for _ = 1:m.nCells], [Int[] for _ = 1:m.nCells]
  for f = 1:nF
    owner[f]     == 0 || (push!(cellFaces[owner[f]], f); push!(owns[owner[f]], f))
    neighbour[f] == 0 || (push!(cellFaces[neighbour[f]], f); push!(neighbours[neighbour[f]], f))
  end
  for c = 1:m.nCells
    sort!(cellFaces[c])
  end

  area, areaVector = zeros(nF), zeros(nF, D)
  normal, centroid = zeros(nF, D), zeros(nF, D)
  volume, cellCentroid = zeros(m.nCells), zeros(m.nCells, D)
  cellPoints = Vector{Vector{Int}}(undef, m.nCells)
  if D == 3
    for f = 1:nF
      S, cf = _faceGeometry(pts, faces, f)
      _storeFaceGeometry!(area, normal, centroid, areaVector, f, S, cf, group[f] == 0)
    end
    for c = 1:m.nCells
      volume[c], cen = _polyhedronGeometry(areaVector, centroid, owns[c], neighbours[c],
                                           piece.cellId[c])
      cellCentroid[c, :] = cen
      cellPoints[c] = _polyhedronPoints(faces, cellFaces[c])
      _checkClosedCell(areaVector, owner, cellFaces[c], c, volume[c])
    end
  else
    anticlockwise = trues(m.nCells)
    for c = 1:m.nCells
      cellPoints[c] = _chainedPolygon(pts, faces, cellFaces[c], piece.cellId[c])
      volume[c], cen, anticlockwise[c] = _polygonAreaCentroid(pts, cellPoints[c])
      cellCentroid[c, 1], cellCentroid[c, 2] = cen
    end
    for f = 1:nF
      owner[f] == 0 && continue
      S, cf = _edgeGeometry(pts, faces, f, cellPoints[owner[f]], anticlockwise[owner[f]])
      _storeFaceGeometry!(area, normal, centroid, areaVector, f, S, cf, group[f] == 0)
    end
  end

  records = CellRecord[]
  for c = 1:m.nCells
    faceRecords = FaceRecord[]
    for f in cellFaces[c]
      mine = owner[f] == c
      push!(faceRecords, FaceRecord(piece.faceId[faceOf[f]], mine, group[f],
                                    mine ? pointId[collect(entries(faces, f))] : Int64[],
                                    mine ? area[f] : 0.0,
                                    mine ? normal[f, :] : Float64[],
                                    mine ? centroid[f, :] : Float64[]))
    end
    push!(records, CellRecord(piece.cellId[c], rank, volume[c], cellCentroid[c, :],
                              pointId[cellPoints[c]], pts[cellPoints[c], :],
                              [Int64[] for _ in cellPoints[c]], faceRecords))
  end
  shared = Int64[]
  for f = 1:nInt
    (owner[f] == 0 || neighbour[f] == 0) && append!(shared, pointId[collect(entries(faces, f))])
  end
  return records, sort!(unique!(shared)), names
end

# --------------------------------------------------------------- the halo ---

# Every rank owning a cell at each of this rank's points on a processor patch.
# A point is shared only there, OpenFOAM's coupled points being those, so each
# such point has a home rank, its number modulo the rank count, which hears
# from every rank holding it and tells each of them who the others are.
function _sharedPointHolders(comm, points::Vector{Int64})
  nR = nRanks(comm)
  toHome = [Int64[] for _ = 1:nR]
  for p in points
    push!(toHome[mod(p, nR) + 1], p)
  end
  heard = allToAll(comm, toHome)
  holders = Dict{Int64,Vector{Int64}}()
  for s = 1:nR, p in heard[s]
    push!(get!(holders, p, Int64[]), s - 1)
  end
  replies = [Int64[] for _ = 1:nR]
  for s = 1:nR, p in heard[s]
    push!(replies[s], length(holders[p]))
    append!(replies[s], holders[p])
  end
  answers = allToAll(comm, replies)
  out = Dict{Int64,Vector{Int64}}()
  for s = 1:nR
    k = 1
    for p in toHome[s]
      n = answers[s][k]
      out[p] = answers[s][k+1 : k+n]
      k += n + 1
    end
  end
  return out
end

# The cells within 'haloDepth' closure steps of this rank's, the halo of
# 'partitionedUnstructGrid', where a step is to a cell sharing a point. Each
# layer asks about the points of the last layer's cells not asked about
# before, each point of every rank holding a cell at it, and every rank sends
# the cells it owns at the points it is asked about. A cell sharing a point
# asked about at an earlier layer was found then, so the new cells are the
# layer.
function _haloCells(comm, owned::Vector{CellRecord}, haloDepth, D)
  rank, nR = myRank(comm), nRanks(comm)
  known = Dict{Int64,CellRecord}(r.id => r for r in owned)
  cellsAt = Dict{Int64,Vector{Int}}()
  for (i, r) in enumerate(owned), p in r.points
    push!(get!(cellsAt, p, Int[]), i)
  end
  asked = Set{Int64}()
  front = owned
  for _ = 1:haloDepth
    questions = [Int64[] for _ = 1:nR]
    for r in front, (i, p) in enumerate(r.points)
      p in asked && continue
      push!(asked, p)
      for h in r.holders[i]
        h == rank || push!(questions[h + 1], p)
      end
    end
    wanted = allToAll(comm, questions)
    ints, floats = [Int64[] for _ = 1:nR], [Float64[] for _ = 1:nR]
    for s = 1:nR
      for i in sort!(unique!([i for p in wanted[s] for i in get(cellsAt, p, Int[])]))
        _packCell!(ints[s], floats[s], owned[i])
      end
    end
    gotInts, gotFloats = allToAll(comm, ints), allToAll(comm, floats)
    next = CellRecord[]
    for s = 1:nR, r in _unpackCells(gotInts[s], gotFloats[s], D)
      haskey(known, r.id) && continue
      known[r.id] = r
      push!(next, r)
    end
    front = next
  end
  return known
end

function _packCell!(ints, floats, r::CellRecord)
  push!(ints, r.id, r.rank, length(r.points))
  for (i, p) in enumerate(r.points)
    push!(ints, p, length(r.holders[i]))
    append!(ints, r.holders[i])
  end
  push!(ints, length(r.faces))
  for fr in r.faces
    push!(ints, fr.id, fr.owns, fr.group, length(fr.points))
    append!(ints, fr.points)
  end
  push!(floats, r.volume)
  append!(floats, r.centroid)
  for i in axes(r.coords, 1)
    append!(floats, view(r.coords, i, :))
  end
  for fr in r.faces
    fr.owns || continue
    push!(floats, fr.area)
    append!(floats, fr.normal)
    append!(floats, fr.centroid)
  end
  return
end

function _unpackCells(ints, floats, D)
  out  = CellRecord[]
  i, j = 1, 1
  while i <= length(ints)
    id, rank, nP = ints[i], ints[i+1], ints[i+2]
    i += 3
    points, holders = Vector{Int64}(undef, nP), Vector{Vector{Int64}}(undef, nP)
    for k = 1:nP
      points[k], n = ints[i], ints[i+1]
      holders[k] = ints[i+2 : i+1+n]
      i += 2 + n
    end
    nF = ints[i]
    i += 1
    volume, centroid = floats[j], floats[j+1 : j+D]
    j += 1 + D
    coords = Matrix{Float64}(undef, nP, D)
    for k = 1:nP, d = 1:D
      coords[k, d] = floats[j]
      j += 1
    end
    faces = FaceRecord[]
    for _ = 1:nF
      fid, owns, group, np = ints[i], ints[i+1] == 1, ints[i+2], ints[i+3]
      pts = ints[i+4 : i+3+np]
      i += 4 + np
      if owns
        push!(faces, FaceRecord(fid, true, group, pts, floats[j], floats[j+1 : j+D],
                                floats[j+1+D : j+2D]))
        j += 1 + 2D
      else
        push!(faces, FaceRecord(fid, false, group, pts, 0.0, Float64[], Float64[]))
      end
    end
    push!(out, CellRecord(id, rank, volume, centroid, points, coords, holders, faces))
  end
  return out
end

# ----------------------------------------------------------- the fragment ---

# The whole mesh restricted to the cells this rank holds, numbered in the
# whole mesh's order with each cell's identity its number there: a face where
# both its cells are held or it is on the boundary, a ghost for each boundary
# face, and stencils from the connectivity, which for a cell whose
# neighbourhood is held are the whole mesh's and for the outermost the whole
# mesh's restricted. 'partitionedUnstructGrid' cuts from it what it would cut
# from the whole mesh, and the owner of each of its cells.
function _fragmentGrid(known::Dict{Int64,CellRecord}, names, D)
  records = sort!(collect(values(known)), by = r -> r.id)
  n = length(records)
  ownerOf     = Dict{Int64,Tuple{Int,FaceRecord}}()
  neighbourOf = Dict{Int64,Int}()
  for (c, r) in enumerate(records), fr in r.faces
    fr.owns ? (ownerOf[fr.id] = (c, fr)) : (neighbourOf[fr.id] = c)
  end
  kept = sort!([f for (f, (_, fr)) in ownerOf if fr.group != 0 || haskey(neighbourOf, f)])
  nF   = length(kept)
  nBoundary = count(f -> ownerOf[f][2].group != 0, kept)
  nCells    = n + nBoundary

  points = sort!(unique!([p for r in records for p in r.points]))
  pointOf = Dict(p => k for (k, p) in enumerate(points))
  vertCoord = zeros(length(points), D)
  for r in records, (k, p) in enumerate(r.points), d = 1:D
    vertCoord[pointOf[p], d] = r.coords[k, d]
  end

  L, R = zeros(Int64, nF), zeros(Int64, nF)
  faceArea, faceNormal, faceCentroid = zeros(nF), zeros(nF, D), zeros(nF, D)
  faceVerts  = Vector{Vector{Int}}(undef, nF)
  groupFaces = [Int[] for _ in names]
  ghost = n
  for (k, f) in enumerate(kept)
    c, fr = ownerOf[f]
    if fr.group == 0
      L[k], R[k] = c, neighbourOf[f]
    else
      ghost += 1
      L[k], R[k] = ghost, c
      push!(groupFaces[fr.group], k)
    end
    faceArea[k] = fr.area
    faceNormal[k, :], faceCentroid[k, :] = fr.normal, fr.centroid
    faceVerts[k] = [pointOf[p] for p in (D == 3 && fr.group != 0 ? reverse(fr.points) : fr.points)]
  end
  cellFaces = [Int[] for _ = 1:nCells]
  for k = 1:nF
    push!(cellFaces[L[k]], k)
    push!(cellFaces[R[k]], k)
  end
  cellVerts    = [c <= n ? [pointOf[p] for p in records[c].points] : Int[] for c = 1:nCells]
  cellVolume   = zeros(nCells)
  cellCentroid = zeros(nCells, D)
  for (c, r) in enumerate(records)
    cellVolume[c] = r.volume
    cellCentroid[c, :] = r.centroid
  end
  groups = _boundaryGroups!(cellVolume, cellCentroid, L, R, faceNormal, faceCentroid,
                            [names[g] => groupFaces[g] for g in eachindex(names)])

  cellType = fill(GHOST, nCells)
  cellType[1:n] .= INTERIOR
  mesh = UnstructMeshH{D}(
    nCells          = nCells,
    nInteriorCells  = n,
    nFaces          = nF,
    nComputedFaces  = nF,
    nVerts          = length(points),
    cellType        = cellType,

    nBoundaryCells  = nBoundary,
    nBoundaryFaces  = nBoundary,
    nInternalFaces  = nF - nBoundary,
    nBoundaryGroups = length(groups),

    RCell           = R,
    LCell           = L,

    stencil         = _connectivityStencils(L, R, cellFaces, cellVerts, n),
    cellVerts       = CSRList(cellVerts),
    cellFaces       = CSRList(cellFaces),
    faceVerts       = CSRList(faceVerts),

    vertCoord       = vertCoord,
    faceArea        = faceArea,
    faceNormal      = faceNormal,
    faceCentroid    = faceCentroid,
    cellVolume      = cellVolume,
    cellCentroid    = cellCentroid,

    hasBoundary     = fill(false, nCells),
    needsGradient   = fill(false, nCells),

    domainCell      = [c <= n ? records[c].id : Int64(-1) for c = 1:nCells],
  )
  return Domain(withCellMasks(mesh, groups), groups), [r.rank for r in records]
end
