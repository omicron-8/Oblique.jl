
"""
    CartesianDecomposition(N, x0, x1; nRanks, haloDepth, procs = nothing, periodic = nothing,
                           grading = nothing)

The cut of the box `CartesianGrid(N, x0, x1; periodic, grading)` into `nRanks`
pieces, each its owned cells grown by `haloDepth` layers of halo. `procs`, the
ranks along each axis, is chosen to minimise the halo's surface unless given.
Every rank derives every piece from it, so no rank builds the whole box;
`partitionedGrid(dec, rank)` builds one. A periodic side is reached across
through the halo, even at one rank.
"""
struct CartesianDecomposition{D}
  N         :: SmallVec{D,Int64}     # global interior cells per direction
  x0        :: SmallVec{D,Float64}
  x1        :: SmallVec{D,Float64}
  procs     :: SmallVec{D,Int64}     # ranks per direction
  haloDepth :: Int64
  periodic  :: SmallVec{D,Bool}      # wrap instead of ending at a boundary
  faces     :: NTuple{D,Union{Nothing,Vector{Float64}}}   # a graded axis's faces, or nothing
end

@inline nRanksOf(dec::CartesianDecomposition) = prod(dec.procs)

# Global cell spacing used to build each local grid with identical geometry,
# NaN along a graded axis, as the box's builder has it.
@inline globalSpacing(dec::CartesianDecomposition{D}) where {D} =
  SmallVec(d -> dec.faces[d] === nothing ? (dec.x1[d] - dec.x0[d]) / dec.N[d] : NaN, Val(D))

# Choose the processor grid that minimises halo surface area. Brute force is
# inexpensive because D is at most three and rank counts are small.
function balancedProcs(nRanks::Integer, N::SmallVec{D,Int64}) where {D}
  best     = ntuple(d -> d == 1 ? Int64(nRanks) : Int64(1), Val(D))
  bestCost = Inf

  function cost(p)
    any(p[d] > N[d] for d = 1:D) && return Inf     # more ranks than cells
    local_n = ntuple(d -> N[d] / p[d], Val(D))
    # Halo surface of one block, excluding the constant depth factor.
    return sum(prod(local_n[k] for k = 1:D if k != d; init = 1.0) for d = 1:D)
  end

  function recurse(d, remaining, chosen)
    if d == D
      p = (chosen..., Int64(remaining))
      c = cost(p)
      if c < bestCost
        bestCost = c
        best     = p
      end
      return
    end
    for f = 1:remaining
      remaining % f == 0 || continue
      recurse(d + 1, remaining ÷ f, (chosen..., Int64(f)))
    end
  end
  recurse(1, Int64(nRanks), ())

  return SmallVec(best)
end

# haloDepth has no default because it belongs to the scheme. Pass haloDepth(problem, scheme).
# 'grading' is 'CartesianGrid''s.
function CartesianDecomposition(N, x0, x1; nRanks::Integer, procs = nothing,
                                haloDepth::Integer, periodic = nothing, grading = nothing)
  D  = length(N)
  Ns = SmallVec(Int64.(collect(N)))
  p  = procs === nothing ? balancedProcs(nRanks, Ns) : SmallVec(Int64.(collect(procs)))

  prod(p) == nRanks ||
    error("procs $(Tuple(p)) multiplies to $(prod(p)), not nRanks = $nRanks")
  all(p[d] <= Ns[d] for d = 1:D) ||
    error("decomposition $(Tuple(p)) has more ranks than cells in some direction of $(Tuple(Ns))")
  haloDepth >= 0 || error("haloDepth must be >= 0")

  # A halo may reach only through the adjacent rank. Reject depths larger than
  # a neighbour's owned extent.
  for d = 1:D
    p[d] > 1 && Ns[d] ÷ p[d] < haloDepth &&
      error("direction ", d, " splits ", Ns[d], " cells over ", p[d], " ranks, ",
            "leaving ", Ns[d] ÷ p[d], " cells per rank, which is less than the halo ",
            "depth of ", haloDepth, ". A halo must not reach past its neighbour.")
  end

  per = periodic === nothing ? SmallVec(ntuple(d -> false, D)) :
                               SmallVec(Bool.(collect(periodic)))
  # Prevent periodic halos from wrapping far enough to duplicate a cell.
  for d = 1:D
    per[d] && 2*haloDepth > Ns[d] &&
      error("periodic direction ", d, " has ", Ns[d], " cells but a halo of ",
            haloDepth, " on each side; it must not wrap past itself")
  end

  faces = boxAxisFaces(grading, Ns, x0, x1, "CartesianDecomposition")
  return CartesianDecomposition{D}(Ns, SmallVec(Float64.(collect(x0))),
                                   SmallVec(Float64.(collect(x1))),
                                   p, Int64(haloDepth), per, faces)
end


# Rank numbering is column-major with direction one fastest, matching cell indices.
@inline function rankCoords(dec::CartesianDecomposition{D}, rank::Integer) where {D}
  r = Int64(rank)
  return SmallVec(Val(D)) do d
    stride = prod(dec.procs[k] for k = 1:d-1; init = 1)
    (r ÷ stride) % dec.procs[d]
  end
end

@inline function rankOfCoords(dec::CartesianDecomposition{D}, coords) where {D}
  r = 0
  for d = 1:D
    stride = prod(dec.procs[k] for k = 1:d-1; init = 1)
    r += coords[d] * stride
  end
  return r
end

# Return one-based bounds for an even split; early pieces receive one extra item.
@inline function splitRange(n::Integer, p::Integer, i::Integer)
  base = n ÷ p
  rem  = n % p
  lo   = i * base + min(i, rem) + 1
  hi   = lo + base - 1 + (i < rem ? 1 : 0)
  return lo, hi
end

# Global interior-cell bounds owned by this rank.
@inline function ownedBox(dec::CartesianDecomposition{D}, rank::Integer) where {D}
  rc = rankCoords(dec, rank)
  lo = SmallVec(d -> splitRange(dec.N[d], dec.procs[d], rc[d])[1], Val(D))
  hi = SmallVec(d -> splitRange(dec.N[d], dec.procs[d], rc[d])[2], Val(D))
  return lo, hi
end

# Grow the owned box by haloDepth and clip it at physical boundaries.
@inline function haloBox(dec::CartesianDecomposition{D}, rank::Integer) where {D}
  olo, ohi = ownedBox(dec, rank)
  # Let periodic boxes extend beyond the domain; domainCellId wraps identity.
  lo = SmallVec(d -> dec.periodic[d] ? olo[d] - dec.haloDepth : max(1,        olo[d] - dec.haloDepth), Val(D))
  hi = SmallVec(d -> dec.periodic[d] ? ohi[d] + dec.haloDepth : min(dec.N[d], ohi[d] + dec.haloDepth), Val(D))
  return lo, hi
end

# Whether this rank touches a physical boundary on one side. Periodic sides are seams.
@inline atDomainEdge(dec, rank, d, high::Bool) =
  dec.periodic[d] ? false :
  (high ? ownedBox(dec, rank)[2][d] == dec.N[d] : ownedBox(dec, rank)[1][d] == 1)


# All 3^D - 1 neighbour offsets, including diagonals required by gradients.
function neighbourOffsets(::Val{D}) where {D}
  offs = NTuple{D,Int}[]
  for i = 0 : 3^D - 1
    t = ntuple(d -> (i ÷ 3^(d-1)) % 3 - 1, Val(D))
    all(==(0), t) || push!(offs, t)
  end
  return offs
end

# Enumerate a box intersection in global IJK order so both ranks build matching lists.
function boxIntersection(aLo, aHi, bLo, bHi, ::Val{D}) where {D}
  lo = ntuple(d -> max(aLo[d], bLo[d]), Val(D))
  hi = ntuple(d -> min(aHi[d], bHi[d]), Val(D))
  any(hi[d] < lo[d] for d = 1:D) && return NTuple{D,Int}[]

  cells = NTuple{D,Int}[]
  idx   = collect(lo)
  n     = prod(hi[d] - lo[d] + 1 for d = 1:D)
  for _ = 1:n
    push!(cells, ntuple(d -> idx[d], Val(D)))
    for d = 1:D                      # odometer, direction 1 fastest
      idx[d] += 1
      idx[d] <= hi[d] && break
      idx[d] = lo[d]
    end
  end
  return cells
end

# Convert a global interior index to a local index, including the ghost-ring offset.
@inline function localCellIndex(gridShapeLocal, hLo, gijk, ::Val{D}) where {D}
  ijk = SmallVec(d -> gijk[d] - hLo[d] + 2, Val(D))     # +1 for 1-based, +1 for the ghost ring
  return indexOfIJK(gridShapeLocal, ijk)
end

# Map a neighbour box into this rank's frame. Periodic crossings carry a
# whole-domain shift; nonperiodic crossings return nothing.
function neighbourInFrame(dec::CartesianDecomposition{D}, rc, off) where {D}
  nc    = zeros(Int, D)
  shift = zeros(Int, D)
  for d = 1:D
    w = rc[d] + off[d]
    if 0 <= w < dec.procs[d]
      nc[d] = w
    elseif dec.periodic[d]
      nc[d]    = mod(w, dec.procs[d])
      shift[d] = w < 0 ? -dec.N[d] : dec.N[d]
    else
      return nothing
    end
  end
  return nc, shift
end

function haloNeighbours(dec::CartesianDecomposition{D}, rank::Integer,
                        shapeOf, hLoOf) where {D}
  rc               = rankCoords(dec, rank)
  myOwnLo, myOwnHi = ownedBox(dec, rank)
  myHalLo, myHalHi = haloBox(dec, rank)
  myShape          = shapeOf(rank)

  # Accumulate per rank because periodic offsets may name the same neighbour.
  recvOf = Dict{Int, Vector{Tuple{NTuple{D,Int},Int}}}()   # rank -> (domain key, local cell)
  sendOf = Dict{Int, Vector{Tuple{NTuple{D,Int},Int}}}()

  # Wrap a global index to the zero-based domain cell it represents.
  key(g) = ntuple(d -> mod(g[d] - 1, dec.N[d]), Val(D))

  for off in neighbourOffsets(Val(D))
    nb = neighbourInFrame(dec, rc, off)
    nb === nothing && continue
    nc, shift = nb
    s = rankOfCoords(dec, nc)

    sOwnLo, sOwnHi = ownedBox(dec, s)
    sHalLo, sHalHi = haloBox(dec, s)
    shifted(lo, hi) = (ntuple(d -> lo[d] + shift[d], Val(D)),
                       ntuple(d -> hi[d] + shift[d], Val(D)))

    sOwnLoF, sOwnHiF = shifted(sOwnLo, sOwnHi)
    sHalLoF, sHalHiF = shifted(sHalLo, sHalHi)

    for g in boxIntersection(myHalLo, myHalHi, sOwnLoF, sOwnHiF, Val(D))
      push!(get!(recvOf, s, Tuple{NTuple{D,Int},Int}[]),
            (key(g), localCellIndex(myShape, myHalLo, g, Val(D))))
    end
    for g in boxIntersection(myOwnLo, myOwnHi, sHalLoF, sHalHiF, Val(D))
      push!(get!(sendOf, s, Tuple{NTuple{D,Int},Int}[]),
            (key(g), localCellIndex(myShape, myHalLo, g, Val(D))))
    end
  end

  # Order by domain cell so both ranks agree even when several offsets meet.
  out = HaloNeighbour[]
  for s in sort!(collect(union(keys(recvOf), keys(sendOf))))
    rv = sort!(get(recvOf, s, Tuple{NTuple{D,Int},Int}[]), by = first)
    sd = sort!(get(sendOf, s, Tuple{NTuple{D,Int},Int}[]), by = first)
    push!(out, HaloNeighbour(s, [c for (_, c) in sd], [c for (_, c) in rv]))
  end
  return out
end


# Partitioned Cartesian grid.

"""
    partitionedGrid(dec, rank; comm = SerialComm())

This rank's piece of a decomposed box: an ordinary box over its owned cells
grown by `dec.haloDepth` layers of halo, its geometry evaluated at the global
indices so it is the whole box's bit for bit. No rank builds the whole box.
With one rank and no periodic axis it is `CartesianGrid(N, x0, x1)`.
"""
function partitionedGrid(dec::CartesianDecomposition{D}, rank::Integer;
                         comm::Communicator = SerialComm()) where {D}

  0 <= rank < nRanksOf(dec) || error("rank $rank outside 0:$(nRanksOf(dec)-1)")

  dx       = globalSpacing(dec)
  hLo, hHi = haloBox(dec, rank)
  oLo, oHi = ownedBox(dec, rank)

  # Derive local coordinates from global x0 and spacing for bit-identical
  # geometry. A graded axis reaches past each end as far as a halo and the
  # ghost beyond it.
  axes  = boxAxes(dec.faces, dec.periodic, dec.haloDepth + BOX_AXIS_PAD)
  nLoc  = [hHi[d] - hLo[d] + 1 for d = 1:D]
  x0Loc = [axisFacePosition(axes[d], dec.x0[d], dx[d], hLo[d] - 1) for d = 1:D]
  x1Loc = [axisFacePosition(axes[d], dec.x0[d], dx[d], hHi[d])     for d = 1:D]

  box, sides = _cartesianBox(nLoc, x0Loc, x1Loc, axes)

  # --- Ownership ---
  # Mark cells outside the owned sub-box as halo cells.
  shape    = gridShape(box)
  cellType = copy(box.cellType)
  for c = 1:box.nCells
    isGhost(box, c) && continue
    ijk = ijkOfIndex(shape, c)
    owned = true
    for d = 1:D
      # Convert the local cell index, including ghosts, to a global interior index.
      g = ijk[d] + hLo[d] - 2
      owned &= (oLo[d] <= g <= oHi[d])
    end
    cellType[c] = owned ? INTERIOR : HALO
  end

  # --- Boundary groups ---
  # Keep physical groups by name and give partition interfaces separate
  # Zerograd groups. Leave absent physical groups empty for driver compatibility.
  groups     = copy(sides)
  interfaces = Symbol[]
  sideNames  = boxSideNames(D)
  for d = 1:D, (k, high) in enumerate((false, true))
    name = sideNames[2*(d-1) + k]
    i = findfirst(g -> first(g) === name, groups)
    i === nothing && continue
    atDomainEdge(dec, rank, d, high) && continue      # a real boundary, leave it

    # The same faces under a new name, and the physical name left empty.
    iname = Symbol("interface_", name)
    push!(groups, iname => last(groups[i]))
    groups[i] = name => BoundaryFaces()
    push!(interfaces, iname)
  end
  # --- Geometry ---
  # Use global spacing and indices so local geometry matches serial bit for bit.
  mesh = withFields(box;
                    C_dx            = dx,
                    C_faceArea      = prod(dx) ./ dx,
                    C_cellVolume    = prod(dx),
                    S_x0            = dec.x0,
                    S_x1            = dec.x1,
                    S_length        = dec.x1 - dec.x0,
                    S_ijkOffset     = SmallVec(d -> hLo[d] - 1, Val(D)),
                    S_globalN       = dec.N,
                    S_ownedLo       = oLo,
                    S_ownedHi       = oHi,
                    cellType        = cellType,
                    nBoundaryGroups = length(groups))
  boundarySpacing!((last(g) for g in groups), mesh)

  # --- Partition ---
  shapeOf(r) = gridShape(partitionedShape(dec, r))
  hLoOf(r)   = haloBox(dec, r)[1]
  part = Partition(comm, Int64(rank), nRanksOf(dec), haloNeighbours(dec, rank, shapeOf, hLoOf),
                   dec.haloDepth, Int64[])

  grid = Domain(withCellMasks(mesh, groups), groups; partition = part)
  for iname in interfaces
    setBC!(grid, iname, Zerograd())
  end
  # A periodic side is a seam the halo crosses, its group empty, and it says
  # so as the serial box's does.
  for d = 1:D
    dec.periodic[d] || continue
    setBC!(grid, sideNames[2d-1], Periodic())
    setBC!(grid, sideNames[2d],   Periodic())
  end
  return grid
end

# Local grid shape used to translate cells into a neighbour's numbering.
struct _ShapeOnly{D}
  S_N :: SmallVec{D,Int64}
end
@inline gridShape(s::_ShapeOnly) = s.S_N

function partitionedShape(dec::CartesianDecomposition{D}, rank::Integer) where {D}
  hLo, hHi = haloBox(dec, rank)
  return _ShapeOnly{D}(SmallVec(d -> hHi[d] - hLo[d] + 1 + 2, Val(D)))   # + ghost ring
end


# Build all ranks against a shared LoopbackWorld for dependency-free tests.
function loopbackGrids(dec::CartesianDecomposition)
  n     = nRanksOf(dec)
  world = LoopbackWorld(n)
  grids = [partitionedGrid(dec, r; comm = LoopbackComm(world, r)) for r = 0:n-1]
  for r = 1:n
    world.grids[r] = grids[r]
  end
  return grids, world
end
