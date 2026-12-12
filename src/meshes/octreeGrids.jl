
# OctreeGrid: a quad/octree mesh.
# Geometry is not stored: a cell is a box fixed by its integer coordinate and
# level, so centroid, size, volume and vertices are arithmetic. What is stored
# per face is which axis it is normal to and which cell it belongs to.
#

# Tree identity.
# A cell is identified by the pair (Morton code, level), not the code alone
# (leading zeros are lost, so code 0 means different cells at different
# levels); packed into one Int64 by a sentinel bit above the code's used bits.
# An identity, not an ordering -- use octreeSortKey for that.
#
@inline octreeId(code::Integer, level::Integer, ::Val{D}) where {D} =
  (Int64(1) << (D * level)) | Int64(code)

@inline octreeSortKey(code::Integer, level::Integer, maxLevel::Integer, ::Val{D}) where {D} =
  Int64(code) << (D * (maxLevel - level))

# Integer coordinate at a given level -> the packed identity. The coordinate is
# 0-based and runs 0 : 2^level - 1 in each direction.
@inline function octreeKey(ijk::NTuple{D,Int64}, level::Integer, ::Val{D}) where {D}
  return octreeId(mortonEncode(SmallVec(ijk), Int(level)), level, Val(D))
end

# Inverse of octreeId: the highest set bit is the sentinel, its position / D
# is the level, and the code is what remains below it. This is what lets a
# restart file store an octree as a sorted list of 8-byte keys.
function octreeUnkey(id::Integer, ::Val{D}) where {D}
  i = Int64(id)
  i > 0 || error("octreeUnkey: ", id, " is not a cell identity.")
  b = 63 - leading_zeros(i)                 # position of the sentinel bit
  b % D == 0 || error("octreeUnkey: ", id, " does not name a level in ", D, "D.")
  level = b ÷ D
  code  = i & ((Int64(1) << b) - 1)
  return (Tuple(mortonDecode(code, Val(D), level)), level)
end

# Whether a leaf's coordinate lies in the root box: true for every leaf of a
# tree, and false for a copy across a periodic side.
@inline _inRoot(ijk::NTuple{D,Int64}, level::Integer) where {D} =
  all(d -> 0 <= ijk[d] < (Int64(1) << level), 1:D)

# A leaf's key in a lookup: its identity in the root box, and for a copy across
# a periodic side, which lies within one root box of it, a negative key of the
# coordinate moved one root box up, two levels' bits deeper.
@inline function _leafKey(ijk::NTuple{D,Int64}, level::Integer, ::Val{D}) where {D}
  _inRoot(ijk, level) && return octreeKey(ijk, level, Val(D))
  n = Int64(1) << level
  return -octreeKey(ntuple(d -> ijk[d] + n, Val(D)), level + 2, Val(D))
end

# The i:th child's coordinate, i = 0 : 2^D-1. Bit d-1 of i selects the low or
# high half in direction d, which is precisely the Morton digit -- so visiting
# children in increasing i is a depth-first traversal in Morton order.
@inline octreeChild(ijk::NTuple{D,Int64}, i::Integer, ::Val{D}) where {D} =
  ntuple(d -> 2*ijk[d] + ((Int64(i) >> (d-1)) & 1), Val(D))


# Grid storage.

# The mesh, which is what a loop reads. Immutable, with its containers as type
# parameters, so the same mesh over a device's storage substitutes with no
# accessor rewritten; an edit builds a new one.
@kwdef struct OctreeMesh{D,TC,TB,TI,TM,TL,TG,TP,TH} <: FaceBasedMesh{D}
  dim               :: Int64 = D
  nCells            :: Int64        # interior + ghost
  nInteriorCells    :: Int64
  nFaces            :: Int64
  nComputedFaces    :: Int64        # faces with an owned cell, numbered first

  cellType          :: TC

  nBoundaryCells    :: Int64
  nBoundaryFaces    :: Int64
  nInternalFaces    :: Int64
  nBoundaryGroups   :: Int64
  nWallFaces        :: Int64 = 0    # embedded wall faces, last in their block of faces
  nStencils         :: Int64 = 3    # stored stencil kinds; see STENCIL_KINDS in grid.jl

  RCell             :: TI
  LCell             :: TI

  # CSR connectivity; a coarse cell facing refined neighbours has more than
  # 2*D faces. NTuple and not Vector so it stays device-transferable.
  stencil           :: NTuple{3,TL}
  cellFaces         :: TL

  # --- Tree ---
  maxLevel          :: Int64
  x0                :: SmallVec{D,Float64}
  x1                :: SmallVec{D,Float64}
  rootSize          :: SmallVec{D,Float64}      # x1 - x0, the level-0 cell
  periodic          :: SmallVec{D,Bool}         # axes whose sides the halo pairs

  cellLevel         :: TI
  cellIJK           :: TM              # (cell, d), 0-based, at the cell's OWN level.
                                       # A ghost sits one cell outside (coordinate
                                       # -1 or 2^level), deliberately out of range,
                                       # and so does a copy across a periodic side.

  # A face belongs to the finer of the two cells it separates; which
  # side of the owner it's on needs no storage since the owner is L exactly
  # when the face is on the owner's high side.
  faceAxis          :: TI
  faceOwner         :: TI

  hasBoundary       :: TB
  needsGradient     :: TB
  domainCell        :: TI

  # An embedded body, or the empty stand-in for a grid with none. The recipe
  # that produced it is the domain's 'recipe'; a regrid rebuilds from it rather
  # than remapping it.
  cut               :: TG

  patches           :: TP = emptyPatches()   # see grid.jl
  halo              :: TH = emptyHalo()      # see parallel.jl
end

const OctreeGridView = OctreeMesh
launchConverted!(OctreeMesh)

# The host spelling, which every builder produces.
const OctreeMeshH{D} = OctreeMesh{D,Vector{CellType},Vector{Bool},Vector{Int64},
                                  Matrix{Int64},CSRListH,CutGeometryH{D},BoundaryPatchesH,
                                  HaloListsH}

const OctreeGrid{D} = Domain{D,<:OctreeMesh{D}}

# Sentinel faceAxis for embedded wall faces, whose normals are not axis-aligned.
const WALL_FACE = 0

@inline nWallFaces(grid::OctreeGrid) = grid.nWallFaces

@inline isWallFace(grid::OctreeGridView, face::Int) = grid.faceAxis[face] == WALL_FACE


# Derived geometry.

# 2^-level from its exponent bits. Multiplying by it is exact, so it gives the
# bits a division by 2^level gives, without a division.
@inline levelScale(level::Integer) = reinterpret(Float64, (1023 - Int64(level)) << 52)

"""
    cellSize(grid::OctreeGrid, c)

An octree cell's width along each axis, a `SmallVec`: the root box's divided by
`2^level`, exact in its bits, so a uniform tree's cells are the box's.
"""
@inline function cellSize(grid::OctreeGridView{D}, cell::Int) where {D}
  rootSize, s = grid.rootSize, levelScale(grid.cellLevel[cell])
  return SmallVec(d -> rootSize[d] * s, Val(D))
end

# A leaf's second moments: h_d^2/12 along each axis, nothing across. A cut
# cell's are its uncut box's.
@inline function cellSecondMoment(grid::OctreeGridView{D}, cell::Int) where {D}
  h = cellSize(grid, cell)
  return SmallVec(k -> k <= D ? h[k] * h[k] / 12 : 0.0, Val(momentEntries(Val(D))))
end

# A leaf face's second moments: h_d^2/12 along each axis it spans, nothing
# across. A cut face's are its uncut face's, and a wall face has none.
@inline function faceSecondMoment(grid::OctreeGridView{D}, face::Int) where {D}
  NM = Val(momentEntries(Val(D)))
  grid.faceAxis[face] == WALL_FACE && return SmallVec(k -> 0.0, NM)
  e = faceExtent(grid, face)
  return SmallVec(k -> k <= D ? e[k] * e[k] / 12 : 0.0, NM)
end

@inline function cellLowCorner(grid::OctreeGridView{D}, cell::Int) where {D}
  x0, rootSize, s, ijk = grid.x0, grid.rootSize, levelScale(grid.cellLevel[cell]), grid.cellIJK
  return SmallVec(d -> x0[d] + ijk[cell,d] * (rootSize[d] * s), Val(D))
end

# x0 + (ijk + 1/2)*h, matching CartesianGrid on a uniform tree.
@inline function cellCentroid(grid::OctreeGridView{D}, cell::Int) where {D}
  x0, rootSize, s, ijk = grid.x0, grid.rootSize, levelScale(grid.cellLevel[cell]), grid.cellIJK
  return SmallVec(Val(D)) do d
    h = rootSize[d] * s
    return x0[d] + (ijk[cell,d] + 0.5) * h
  end
end

# Centroid of a leaf identified by (level, ijk), even before a grid holds it.
@inline function leafCentroid(grid::OctreeGrid{D}, level::Integer,
                              ijk::NTuple{D,Int64}) where {D}
  s = levelScale(level)
  return SmallVec(Val(D)) do d
    h = grid.rootSize[d] * s
    return grid.x0[d] + (ijk[d] + 0.5) * h
  end
end

# The i:th corner of that same leaf, in the bit order 'cellVertex' produces.
@inline function leafVertex(grid::OctreeGrid{D}, level::Integer,
                            ijk::NTuple{D,Int64}, i::Int) where {D}
  s = levelScale(level)
  return SmallVec(Val(D)) do d
    h = grid.rootSize[d] * s
    return grid.x0[d] + (ijk[d] + (((i-1) >> (d-1)) & 1)) * h
  end
end

# Uncut box volume used for mesh-level checks and time scales.
@inline function cellVolumeUncut(grid::OctreeGridView{D}, cell::Int) where {D}
  v = 1.0
  h = cellSize(grid, cell)
  for d = 1:D
    v *= h[d]
  end
  return v
end

@inline isCutCell(grid::OctreeGridView, cell::Integer) = grid.cut.cutIndex[cell] > 0

# Fluid volume used by the residual.
@inline function cellVolume(grid::OctreeGridView{D}, cell::Int) where {D}
  k = grid.cut.cutIndex[cell]
  k == 0 && return cellVolumeUncut(grid, cell)
  k <  0 && return 0.0                       # covered: no fluid in it at all
  return grid.cut.cutVolume[k]
end

# Test face or corner adjacency exactly in integer coordinates.
# both boxes written at the finer level are runs of cells per axis that
# overlap, abut, or are apart; a shared face abuts in exactly one direction, a
# shared corner in all of them. 3D edge contact is deliberately not adjacency
# -- the grid's stencil never looks for it.
#
# Distinct from the stencil (which is asymmetric at a coarse-fine interface,
# see '_leavesCovering!'): this predicate is symmetric, which the regrid's
# buffer needs since only a "pull" against the halo is evaluable.
@inline function cellsAdjacent(grid::OctreeGrid{D}, a::Integer, b::Integer) where {D}
  La, Lb = Int(grid.cellLevel[a]), Int(grid.cellLevel[b])
  L      = max(La, Lb)
  nAbut  = 0
  for d = 1:D
    a0 = grid.cellIJK[a,d] << (L - La); a1 = a0 + (Int64(1) << (L - La))
    b0 = grid.cellIJK[b,d] << (L - Lb); b1 = b0 + (Int64(1) << (L - Lb))
    (a0 <= b1 && b0 <= a1) || return false          # apart in this direction
    (a1 == b0 || b1 == a0) && (nAbut += 1)
  end
  return nAbut == 1 || nAbut == D
end

# Matrix form for diagnostics and output; solver loops use singular accessors.
function cellCentroids(grid::OctreeGrid{D}) where {D}
  C = zeros(Float64, grid.nCells, D)
  for c = 1:grid.nCells
    p = cellCentroid(grid, c)
    for d = 1:D
      C[c,d] = p[d]
    end
  end
  return C
end

@inline nCellVerts(grid::OctreeGridView{D}, cell::Int) where {D} = 1 << D

# Vertex corners use the bit order required by VTK_PIXEL and VTK_VOXEL.
@inline function cellVertex(grid::OctreeGridView{D}, cell::Int, i::Int) where {D}
  x0, rootSize, s, ijk = grid.x0, grid.rootSize, levelScale(grid.cellLevel[cell]), grid.cellIJK
  return SmallVec(Val(D)) do d
    h = rootSize[d] * s
    return x0[d] + (ijk[cell,d] + (((i-1) >> (d-1)) & 1)) * h
  end
end

function cellVertexes(grid::OctreeGrid{D}, cell::Int) where {D}
  nv = nCellVerts(grid, cell)
  V  = zeros(Float64, nv, D)
  for i = 1:nv
    p = cellVertex(grid, cell, i)
    for d = 1:D
      V[i,d] = p[d]
    end
  end
  return V
end

@inline RCell(grid::OctreeGridView, face::Int) = grid.RCell[face]
@inline LCell(grid::OctreeGridView, face::Int) = grid.LCell[face]

@inline faceDirection(grid::OctreeGridView, face::Int) = grid.faceAxis[face]

# Owner-cell cross section. Fine subfaces sum to the coarse face area.
@inline function faceAreaUncut(grid::OctreeGridView{D}, face::Int) where {D}
  h = cellSize(grid, grid.faceOwner[face])
  d = grid.faceAxis[face]
  a = 1.0
  for k = 1:D
    k == d || (a *= h[k])
  end
  return a
end

# Fluid aperture of a face. Embedded wall faces always use stored geometry.
@inline function faceArea(grid::OctreeGridView{D}, face::Int) where {D}
  k = grid.cut.faceCutIndex[face]
  k == 0 && return faceAreaUncut(grid, face)
  return grid.cut.faceArea[k]
end

# Owner centre shifted half a cell along the face normal.
@inline function faceCentroid(grid::OctreeGridView{D}, face::Int) where {D}
  # A wall face's centroid is where the surface is; a cut face keeps the
  # centroid of the part the fluid sees, since the whole face can lie in the solid.
  if grid.faceAxis[face] == WALL_FACE
    return wallCentroid(grid.cut, grid.cut.cutIndex[grid.faceOwner[face]])
  end
  k = grid.cut.faceCutIndex[face]
  fc = grid.cut.faceCentroid
  k == 0 || return SmallVec(d -> fc[k,d], Val(D))

  own  = grid.faceOwner[face]
  d    = grid.faceAxis[face]
  high = grid.LCell[face] == own
  x0, rootSize, s, ijk = grid.x0, grid.rootSize, levelScale(grid.cellLevel[own]), grid.cellIJK
  return SmallVec(Val(D)) do k
    h = rootSize[k] * s
    c = x0[k] + (ijk[own,k] + 0.5) * h
    return k == d ? (high ? c + 0.5*h : c - 0.5*h) : c
  end
end

# Face side lengths, with zero in the normal direction. Use the owner's size so
# coarse-fine subfaces report the fine extent.
@inline function faceExtent(grid::OctreeGridView{D}, face::Int) where {D}
  h = cellSize(grid, grid.faceOwner[face])
  d = grid.faceAxis[face]
  return SmallVec(k -> k == d ? 0.0 : h[k], Val(D))
end

# Face normals point L -> R, with L on the low-coordinate side,
# (ghosts included, as in CartesianGrid), so the normal is +e_d with nothing
# to store -- except a wall face, whose normal is the level set's.
@inline function faceNormal(grid::OctreeGridView{D}, face::Int) where {D}
  d = grid.faceAxis[face]
  d == WALL_FACE &&
    return wallNormal(grid.cut, grid.cut.cutIndex[grid.faceOwner[face]])
  return SmallVec(k -> k == d ? 1.0 : 0.0, Val(D))
end

# Normal centroid separation as half the sum of the two cell sizes.
# cell sizes (exact for a conforming face) rather than a centroid difference.
# No doubling at a boundary face, unlike UnstructGrid: a ghost here is
# mirrored a full cell beyond the face, as on a CartesianGrid.
@inline function faceDistance(grid::OctreeGridView{D}, face::Int) where {D}
  d = grid.faceAxis[face]
  if d == WALL_FACE
    # Twice the distance from the cut cell's fluid centroid to the wall plane
    # (a ghost is mirrored as everywhere else); stored rather than taken from
    # the box centroid, which would be zero for a cell the body cuts through
    # the middle. Can be very small on a sliver.
    return 2.0 * wallDistance(grid.cut, grid.cut.cutIndex[grid.faceOwner[face]])
  end
  return 0.5 * (cellSize(grid, grid.LCell[face])[d] + cellSize(grid, grid.RCell[face])[d])
end

# At an embedded wall a cut cell small enough for state redistribution to merge
# holds its neighbourhood's value rather than its own sliver's, so its wall is
# read from at least half its uncut size, not from the sliver's centroid: twice
# a distance that a degenerate cell takes to zero would make a one-sided wall
# gradient, and the flux through the wall, unbounded.
@inline function gradientDistance(grid::OctreeGridView{D}, face::Int) where {D}
  d = faceDistance(grid, face)
  grid.faceAxis[face] == WALL_FACE || return d
  return max(d, SRD_MERGE_FRACTION * minimum(cellSize(grid, grid.faceOwner[face])))
end

function deltaX!(grid::OctreeGridView{D}, dx,
                exec::ExecutionBackend = SerialExec()) where {D}
  # Finest edge length of each cell for the time-step reduction.
  forEachCell(exec, 1:grid.nCells) do c
    dx[c] = minimum(cellSize(grid, c))
  end
  return
end

# Every decomposed piece carries the global root/domain box.
@inline domainBox(grid::OctreeGrid) = (grid.x0, grid.x1)

# Packed (Morton code, level) identity; ghosts have none.
@inline domainCellId(grid::OctreeGrid, c::Integer) = grid.domainCell[c]

# The leaves of the root box, which a grid holds before any copy across a
# periodic side.
function _nRootLeaves(grid::OctreeGrid{D}) where {D}
  for c = 1:grid.nInteriorCells
    _inRoot(ntuple(d -> grid.cellIJK[c,d], Val(D)), grid.cellLevel[c]) || return c - 1
  end
  return grid.nInteriorCells
end

# Canonical ordering key used by the stored leaf order.
@inline function mortonId(grid::OctreeGrid{D}, c::Integer) where {D}
  isGhost(grid, c) && return Int64(-1)
  ijk  = ntuple(d -> grid.cellIJK[c,d], Val(D))
  code = mortonEncode(SmallVec(ijk), Int(grid.cellLevel[c]))
  return octreeSortKey(code, grid.cellLevel[c], grid.maxLevel, Val(D))
end

# A mesh face is axis-aligned and takes the component swap; only a wall face
# has an arbitrary normal and needs a basis. The two are different types, so a
# face loop splits into two concrete branches.
@inline function faceFrame(grid::OctreeGridView{D}, f::Int) where {D}
  d = grid.faceAxis[f]
  d == WALL_FACE && return BasisFrame(normalBasis(faceNormal(grid, f), Val(D)))
  return AxisFrame(d)
end


# Build the leaf set.

# Refine depth-first in Morton-digit order so leaves need no final sort.
function _octreeLeaves(::Val{D}, baseLevel::Int, maxLevel::Int, refine,
                       x0::SmallVec{D,Float64}, rootSize::SmallVec{D,Float64}) where {D}
  leaves = Tuple{Int64,NTuple{D,Int64}}[]

  function rec(l::Int, ijk::NTuple{D,Int64})
    split = l < baseLevel
    if !split && l < maxLevel && refine !== nothing
      s      = levelScale(l)
      centre = SmallVec(d -> x0[d] + (ijk[d] + 0.5) * (rootSize[d] * s), Val(D))
      split  = refine(centre, l)::Bool
    end

    if split
      for i = 0 : (1 << D) - 1
        rec(l + 1, octreeChild(ijk, i, Val(D)))
      end
    else
      push!(leaves, (Int64(l), ijk))
    end
    return
  end

  rec(0, ntuple(d -> Int64(0), Val(D)))
  return leaves
end

# Every leaf overlapping the region named by (ijk, level): itself a leaf, or
# inside a coarser leaf, or refined (recurse into its 2^D children) -- checked
# in that order, cheapest case first.
function _leavesCovering!(out::Vector{Int64}, leafOf::Dict{Int64,Int64},
                          ijk::NTuple{D,Int64}, level::Int, maxLevel::Int,
                          ::Val{D}) where {D}
  c = get(leafOf, _leafKey(ijk, level, Val(D)), 0)
  if c != 0
    push!(out, c)
    return
  end

  for l = level-1 : -1 : 0
    up = ntuple(d -> ijk[d] >> (level - l), Val(D))
    a  = get(leafOf, _leafKey(up, l, Val(D)), 0)
    if a != 0
      push!(out, a)
      return
    end
  end

  level < maxLevel || return          # nothing there at all
  for i = 0 : (1 << D) - 1
    _leavesCovering!(out, leafOf, octreeChild(ijk, i, Val(D)), level + 1, maxLevel, Val(D))
  end
  return
end

# Of the leaves '_leavesCovering!' found in a neighbour region, which actually
# share a face with the asking cell? The region is a whole box, so when
# refined only the layer against the shared plane touches it -- the rest is
# behind and touches nothing. 'high' is which side the region lies on; 2:1
# balance is a statement about faces, not about the whole neighbour region.
@inline function _touchesRegionFace(nbLevel::Int, nbIJKd::Int64, level::Int,
                                    regionIJKd::Int64, high::Bool)
  s = nbLevel - level
  s >= 0 || return true               # coarser than the region: it is the face
  return high ? nbIJKd == regionIJKd << s :
                nbIJKd == ((regionIJKd + 1) << s) - 1
end


# Enforce 2:1 balance.
# The refinement criterion is advisory: a leaf whose face
# neighbourhood is more than one level finer is split, to a fixed point (not
# one sweep, since splitting puts a finer cell next to the leaf's own
# neighbours, which may now face a two-level jump). Only ever adds
# refinement, and cannot exceed maxLevel. '_touchesRegionFace' narrows this to
# leaves actually sharing the face, so the fixed point stays local to what a
# rank owns; '_balanceTargets!' (octreeRegrid.jl) is the same rule per cell. On
# a periodic axis the region beyond a side is the one across from it.
function _balanceLeaves(leaves::Vector{Tuple{Int64,NTuple{D,Int64}}},
                        maxLevel::Int, ::Val{D};
                        periodic::NTuple{D,Bool} = ntuple(d -> false, Val(D))) where {D}
  nAdded = 0
  nSweep = 0
  buf    = Int64[]

  while true
    leafOf = Dict{Int64,Int64}()
    for (c, (l, ijk)) in enumerate(leaves)
      leafOf[octreeKey(ijk, Int(l), Val(D))] = Int64(c)
    end

    split = falses(length(leaves))
    for (c, (l, ijk)) in enumerate(leaves)
      L   = Int(l)
      lim = Int64(1) << L

      for d = 1:D, step in (Int64(-1), Int64(1))
        nijk = ntuple(k -> k == d ? ijk[k] + step : ijk[k], Val(D))
        if nijk[d] < 0 || nijk[d] >= lim
          periodic[d] || continue                        # outside: a boundary face
          nijk = ntuple(k -> k == d ? mod(nijk[k], lim) : nijk[k], Val(D))
        end

        empty!(buf)
        _leavesCovering!(buf, leafOf, nijk, L, maxLevel, Val(D))
        if any(nb -> Int(leaves[nb][1]) > L + 1 &&
                     _touchesRegionFace(Int(leaves[nb][1]), leaves[nb][2][d], L,
                                        nijk[d], step == 1), buf)
          split[c] = true
          break                       # a fused for-loop, so this leaves both
        end
      end
    end

    nMarked = count(split)
    nMarked == 0 && return (leaves, nAdded, nSweep)

    # Children replace their parent in place, occupying its slot in Morton
    # order, so the list comes out sorted again with no sort.
    next = Tuple{Int64,NTuple{D,Int64}}[]
    sizehint!(next, length(leaves) + ((1 << D) - 1) * nMarked)
    for (c, (l, ijk)) in enumerate(leaves)
      if split[c]
        for i = 0 : (1 << D) - 1
          push!(next, (Int64(l) + 1, octreeChild(ijk, i, Val(D))))
        end
      else
        push!(next, (Int64(l), ijk))
      end
    end

    leaves  = next
    nAdded += ((1 << D) - 1) * nMarked
    nSweep += 1
  end
end


# Octree constructor.

const _octreeSideNames = (:left, :right, :bottom, :top, :front, :back)

"""
    OctreeGrid(x0, x1; level, maxLevel = level, refine = nothing, verbose = false,
               periodic = nothing, haloDepth = 2)

A quadtree or octree of the box from `x0` to `x1`, uniform at `level`, `2^level`
cells along every axis, its geometry then the box's of the same cells bit for
bit. With `refine`, cells are refined further, up to `maxLevel`, wherever
`refine(centroid, level)` is true, giving coarse-fine faces: a coarse cell
beside finer ones has a face for each.

`refine` is advisory. The tree is 2:1 balanced, neighbouring leaves differing
by at most one level, by refining further until that holds, so the mesh is
never coarser than asked; `verbose` reports what the balance added. A cell is
asked about at its centroid, so a feature smaller than a coarse cell can fall
between centroids: test the region a cell covers when the feature can be that
small. Build it with the finest level an adaptation may reach.

`periodic` is one `Bool` per axis: an axis that wraps pairs its two sides,
which the tree reaches across through a halo `haloDepth` deep, the paired
groups empty and saying `Periodic()`.
"""
function OctreeGrid(x0, x1; level::Integer, maxLevel::Integer = level, refine = nothing,
                    verbose::Bool = false, periodic = nothing, haloDepth::Integer = 2)
  D = length(x0)
  D == length(x1) || error("x0 and x1 must have the same length")
  1 <= D <= 3 || error("OctreeGrid supports 1, 2 or 3 dimensions, got $D")
  0 <= level <= maxLevel || error("need 0 <= level <= maxLevel, got $level and $maxLevel")
  wraps = periodic === nothing ? ntuple(d -> false, D) : Tuple(Bool.(collect(periodic)))
  length(wraps) == D || error("periodic has ", length(wraps), " entries for ", D, " axes")
  extra = any(wraps) ? 2 : 0                     # a copy's lookup key, '_leafKey'
  D * (maxLevel + extra) < 62 ||
    error("maxLevel $maxLevel overflows an Int64 Morton code in $D dimensions",
          any(wraps) ? " for a periodic tree, whose copies take two levels more" : "")

  return _buildOctree(Val(D), Int(level), Int(maxLevel), refine,
                      SmallVec(Float64.(collect(x0))), SmallVec(Float64.(collect(x1))),
                      verbose; periodic = wraps, haloDepth = Int(haloDepth))
end

function _buildOctree(::Val{D}, baseLevel::Int, maxLevel::Int, refine,
                      x0::SmallVec{D,Float64}, x1::SmallVec{D,Float64},
                      verbose::Bool = false;
                      periodic::NTuple{D,Bool} = ntuple(d -> false, Val(D)),
                      haloDepth::Int = 2) where {D}

  rootSize = SmallVec(d -> x1[d] - x0[d], Val(D))
  all(rootSize[d] > 0 for d = 1:D) || error("x1 must be strictly greater than x0 in every direction")

  # Build requested leaves in Morton order, then balance them.
  requested = _octreeLeaves(Val(D), baseLevel, maxLevel, refine, x0, rootSize)
  leaves, nAdded, nSweep = _balanceLeaves(requested, maxLevel, Val(D); periodic = periodic)

  verbose && println("octree: criterion asked for ", length(requested), " cells; 2:1 balance ",
                     nAdded == 0 ? "needed none" :
                       string("added ", nAdded, " in ", nSweep, " sweeps"),
                     " -> ", length(leaves), " cells")

  tree = buildOctree(Val(D), leaves, maxLevel, x0, x1)
  any(periodic) || return tree
  return partitionedOctreeGrid(tree, zeros(Int64, length(leaves)), 0; haloDepth = haloDepth,
                               periodic = periodic)
end

"""
    buildOctree(Val(D), leaves, maxLevel, x0, x1; owned, partition, recipe)

Every octree mesh is built here, and nothing changes it afterwards: the
constructor, a rank's piece of a decomposition, a regrid, a repartition, a
restart and an embedded body all come this way, so none of them can diverge.
The stages, in order:

  1. the leaves, 2:1 balanced and in Morton order, and which of them this rank
     owns ('owned', nothing for all);
  2. faces, ghosts, boundary groups and stencils ('_octreeConnectivity'), with
     the halo lists of 'partition';
  3. to 8. with an embedded body ('recipe'), its embedding ('_embedBody',
     cutGrid.jl): halo layers, classification, cut geometry, covered cells and
     wall faces, stencils without covered cells, and the redistribution's
     neighbourhoods;
  9. the faces an owned cell reads numbered first ('_computedFacesFirst'), and
     the mesh and its domain.

The embedding exchanges and reduces, so on a decomposed grid every rank builds
its piece at once, with the same body.
"""
function buildOctree(::Val{D}, leaves::Vector{Tuple{Int64,NTuple{D,Int64}}}, maxLevel::Int,
                     x0::SmallVec{D,Float64}, x1::SmallVec{D,Float64};
                     owned::Union{Nothing,AbstractVector{Bool}} = nothing,
                     partition::Partition = emptyPartition(), recipe = nothing,
                     periodic::NTuple{D,Bool} = ntuple(d -> false, Val(D))) where {D}
  parts = _octreeConnectivity(Val(D), leaves, maxLevel, x0, x1, owned, periodic)
  recipe === nothing &&
    return _octreeDomain(Val(D), _computedFacesFirst(parts), partition, nothing)
  # The embedding reads the leaves' mesh face by face, so it keeps their order.
  bare  = _octreeDomain(Val(D), parts, partition, nothing)
  return _octreeDomain(Val(D), _computedFacesFirst(_embedBody(bare, parts, recipe)),
                       partition, recipe)
end

# Stage 2: everything a leaf set implies -- faces, ghosts, boundary groups and
# stencils -- as the parts of its mesh.
#
# 'owned' builds one rank's piece: a missing neighbour is either outside
# the root box (a physical boundary, mirrored ghost) or inside it but not
# local (a seam -- legal for a halo cell, an internal error for an owned one,
# whose face neighbourhood is local by construction). A seam gets no
# face, ghost or boundary group, so it never looks like a boundary. On a
# periodic axis nothing is outside: the region beyond a side is a copy's, the
# leaves after the root box's, or a seam.
function _octreeConnectivity(::Val{D}, leaves::Vector{Tuple{Int64,NTuple{D,Int64}}},
                             maxLevel::Int, x0::SmallVec{D,Float64},
                             x1::SmallVec{D,Float64},
                             owned::Union{Nothing,AbstractVector{Bool}},
                             periodic::NTuple{D,Bool}) where {D}

  rootSize  = SmallVec(d -> x1[d] - x0[d], Val(D))
  nInterior = length(leaves)
  nInterior > 0 || error("the octree has no leaves")

  owned === nothing || length(owned) == nInterior ||
    error("the owned mask has ", length(owned), " entries for ", nInterior, " leaves")
  isOwnedLeaf(c) = owned === nothing || owned[c]

  nRoot = count(((l, ijk),) -> _inRoot(ijk, l), leaves)
  all(c -> _inRoot(leaves[c][2], leaves[c][1]) == (c <= nRoot), 1:nInterior) ||
    error("internal error: a copy across a periodic side comes before a leaf of the root box")
  keys_ = [octreeSortKey(mortonEncode(SmallVec(ijk), Int(l)), l, maxLevel, Val(D))
           for (l, ijk) in view(leaves, 1:nRoot)]
  issorted(keys_) ||
    error("internal error: depth-first refinement did not produce Morton order")

  leafOf = Dict{Int64,Int64}()
  for (c, (l, ijk)) in enumerate(leaves)
    leafOf[_leafKey(ijk, Int(l), Val(D))] = Int64(c)
  end

  # Per-cell tree data; append ghosts while finding boundary faces.
  cellLevel = Int64[l for (l, _) in leaves]
  cellIJK   = Matrix{Int64}(undef, nInterior, D)
  for (c, (_, ijk)) in enumerate(leaves), d = 1:D
    cellIJK[c,d] = ijk[d]
  end

  # --- faces: generated once, by the cell on its fine side (same-level ties go
  # to the low side), so each face is visited exactly once with no dedup pass.
  # Interior and boundary faces are accumulated separately then concatenated,
  # for the [ interior | boundary ] ordering the other grids use.
  Lint, Rint, axInt, ownInt = Int64[], Int64[], Int64[], Int64[]
  Lbnd, Rbnd, axBnd, ownBnd = Int64[], Int64[], Int64[], Int64[]
  bndSide  = Int64[]                       # 2*(d-1) + (high ? 2 : 1)
  bndCell  = Int64[]                       # the interior cell
  bndGhost = Int64[]                       # its ghost, numbered below

  ghostLevel = Int64[]
  ghostIJK   = Vector{NTuple{D,Int64}}()

  nbrBuf = Int64[]

  for c = 1:nInterior
    L   = Int(cellLevel[c])
    ijk = ntuple(d -> cellIJK[c,d], Val(D))
    lim = Int64(1) << L

    for d = 1:D, high in (false, true)
      step = high ? Int64(1) : Int64(-1)
      nijk = ntuple(k -> k == d ? ijk[k] + step : ijk[k], Val(D))

      if (nijk[d] < 0 || nijk[d] >= lim) && !periodic[d]
        # Outside the domain: a boundary face, and a mirrored ghost cell for it.
        push!(ghostLevel, Int64(L))
        push!(ghostIJK, nijk)
        g = nInterior + length(ghostLevel)          # final index; ghosts come last

        push!(Lbnd, high ? Int64(c) : g)
        push!(Rbnd, high ? g : Int64(c))
        push!(axBnd, Int64(d))
        push!(ownBnd, Int64(c))
        push!(bndSide, 2*(d-1) + (high ? 2 : 1))
        push!(bndCell, Int64(c))
        push!(bndGhost, g)
        continue
      end

      empty!(nbrBuf)
      _leavesCovering!(nbrBuf, leafOf, nijk, L, maxLevel, Val(D))

      if isempty(nbrBuf)
        # Inside the root box, covered by no leaf this grid holds: a seam.
        isOwnedLeaf(c) &&
          error("internal error: no leaf covers a neighbour region of cell ", c)
        continue
      end

      if Int(cellLevel[nbrBuf[1]]) > L
        # Refined neighbourhood: those cells are the fine side, each generating
        # its own sub-face (bounded to one level finer by 2:1 balance). Tested
        # by level and not count -- a local piece may hold only some of a
        # refined region's leaves, and a count of one would wrongly read as a
        # conforming neighbour. Only leaves that touch this cell are asked
        # ('_touchesRegionFace'); the rest generates faces with its own neighbours.
        for nb in nbrBuf
          _touchesRegionFace(Int(cellLevel[nb]), cellIJK[nb,d], L, nijk[d], high) || continue
          cellLevel[nb] == L + 1 ||
            error("internal error: 2:1 balance violated after enforcement -- cell ", c,
                  " at level ", L, " faces a neighbour at level ", cellLevel[nb], ".")
        end
        continue
      end

      nb = nbrBuf[1]
      Int(cellLevel[nb]) >= L - 1 ||
        error("internal error: 2:1 balance violated after enforcement -- cell ", c,
              " at level ", L, " faces a neighbour at level ", cellLevel[nb], ".")

      # Same level: only the low side generates. Coarser neighbour: this cell is
      # the fine side, so it generates from either side.
      Int(cellLevel[nb]) == L && high && continue

      push!(Lint, high ? Int64(c) : nb)
      push!(Rint, high ? nb : Int64(c))
      push!(axInt, Int64(d))
      push!(ownInt, Int64(c))
    end
  end

  nGhost         = length(ghostLevel)
  nCells         = nInterior + nGhost
  nInternalFaces = length(Lint)
  nBoundaryFaces = length(Lbnd)
  nFaces         = nInternalFaces + nBoundaryFaces

  LCellV    = vcat(Lint, Lbnd)
  RCellV    = vcat(Rint, Rbnd)
  faceAxis  = vcat(axInt, axBnd)
  faceOwner = vcat(ownInt, ownBnd)

  # Mirror ghost cells one cell beyond their boundary face.
  cellLevelAll = vcat(cellLevel, ghostLevel)
  cellIJKAll   = Matrix{Int64}(undef, nCells, D)
  cellIJKAll[1:nInterior, :] = cellIJK
  for (i, ijk) in enumerate(ghostIJK), d = 1:D
    cellIJKAll[nInterior + i, d] = ijk[d]
  end

  # A leaf held but not owned is HALO: carries state, takes part in
  # reconstruction and stencils, but is neither advanced, reduced nor output.
  cellType = fill(GHOST, nCells)
  for c = 1:nInterior
    cellType[c] = isOwnedLeaf(c) ? INTERIOR : HALO
  end

  # Cell-to-face map.
  cellFacesList = [Int64[] for _ = 1:nCells]
  for f = 1:nFaces
    push!(cellFacesList[LCellV[f]], f)
    push!(cellFacesList[RCellV[f]], f)
  end

  # --- boundary groups: a physical side of a HALO cell gets an entry too, so a
  # rank fills the same ghosts and builds the same slope a serial run would;
  # only a seam gets none. A group's bcell may therefore be a halo cell, which
  # collectGhostRows! expects and skips (boundaries.jl).
  nSides   = 2*D
  perSide  = [Int64[] for _ = 1:nSides]
  for (i, s) in enumerate(bndSide)
    push!(perSide[s], Int64(i))
  end

  boundaryGroup = Pair{Symbol,BoundaryFaces}[]
  for s = 1:nSides
    name  = _octreeSideNames[s]
    idxs  = perSide[s]
    group = BoundaryFaces(length(idxs))
    d     = (s + 1) >> 1
    high  = iseven(s)
    for (ib, i) in enumerate(idxs)
      b = bndCell[i]
      group.bcell[ib] = b
      group.gcell[ib] = bndGhost[i]
      group.bface[ib] = nInternalFaces + i
      # +e_d always: into the domain on the low side, out of it on the high side
      group.normalDirection[ib] = high ? -1 : 1
      group.dx[ib] = rootSize[d] * levelScale(cellLevel[b])
    end
    push!(boundaryGroup, name => group)
  end

  # --- stencils: 1 face neighbours (from the face list, so a coarse cell
  # facing refined neighbours gets all of them), 2 corner neighbours (every
  # offset component +/-1), 3 their union (read by the multidimensional
  # limiters). Ghosts excluded, matching UnstructGrid: a boundary-condition
  # slot must not enter a least-squares gradient.
  stencilData = [Int64[] for _ = 1:3, _ = 1:nCells]

  cornerOffsets = NTuple{D,Int64}[]
  for i = 0 : 3^D - 1
    t = ntuple(d -> Int64((i ÷ 3^(d-1)) % 3 - 1), Val(D))
    all(x -> x != 0, t) && push!(cornerOffsets, t)
  end

  for c = 1:nInterior
    L   = Int(cellLevel[c])
    ijk = ntuple(d -> cellIJK[c,d], Val(D))
    lim = Int64(1) << L

    for f in cellFacesList[c]
      nb = LCellV[f] + RCellV[f] - c
      nb <= nInterior && push!(stencilData[1, c], Int64(nb))
    end

    for off in cornerOffsets
      nijk = ntuple(d -> ijk[d] + off[d], Val(D))
      any(d -> !periodic[d] && (nijk[d] < 0 || nijk[d] >= lim), 1:D) && continue
      empty!(nbrBuf)
      _leavesCovering!(nbrBuf, leafOf, nijk, L, maxLevel, Val(D))
      for nb in nbrBuf
        nb <= nInterior && push!(stencilData[2, c], Int64(nb))
      end
    end

    append!(stencilData[3, c], stencilData[1, c])
    append!(stencilData[3, c], stencilData[2, c])
  end

  domainCell = fill(Int64(-1), nCells)
  for c = 1:nInterior
    ijk = ntuple(d -> cellIJKAll[c,d], Val(D))
    lim = Int64(1) << cellLevelAll[c]
    domainCell[c] = octreeKey(ntuple(d -> mod(ijk[d], lim), Val(D)), Int(cellLevelAll[c]), Val(D))
  end

  return (nCells         = nCells,
          nInteriorCells = nInterior,
          nFaces         = nFaces,
          nComputedFaces = nFaces,         # in generation order, until stage 9
          cellType       = cellType,
          nBoundaryCells = nGhost,
          nBoundaryFaces = nBoundaryFaces,
          nInternalFaces = nInternalFaces,
          nWallFaces     = 0,
          RCell          = RCellV,
          LCell          = LCellV,
          stencil        = ntuple(s -> CSRList(view(stencilData, s, :)), 3),
          cellFaces      = CSRList(cellFacesList),
          maxLevel       = maxLevel,
          x0             = x0,
          x1             = x1,
          rootSize       = rootSize,
          periodic       = SmallVec(periodic),
          cellLevel      = cellLevelAll,
          cellIJK        = cellIJKAll,
          faceAxis       = faceAxis,
          faceOwner      = faceOwner,
          domainCell     = domainCell,
          cut            = emptyCutGeometry(Val(D), nCells, nFaces),
          groups         = boundaryGroup)
end

# Stage 9: the faces an owned cell reads numbered first, so a face loop visits
# 1:nComputedFaces and no other: a face buried in a body or between two halo
# cells is read by nothing. Each block keeps its order, and so does every list
# of faces: a cell's, whose order is the order of its sums, and a group's, whose
# order picks the last writer of a shared ghost.
function _computedFacesFirst(p)
  owned(c)  = p.cellType[c] === INTERIOR
  computed  = [owned(p.LCell[f]) || owned(p.RCell[f]) for f = 1:p.nFaces]
  order     = vcat(findall(computed), findall(!, computed))
  newIndex  = invperm(order)
  renumbered(faces) = Int64[newIndex[f] for f in faces]

  groups = [name => BoundaryFaces(g.nf, g.bcell, g.gcell, g.normalDirection,
                                  renumbered(g.bface), g.dx) for (name, g) in p.groups]
  cut    = withFields(p.cut; faceCutIndex = p.cut.faceCutIndex[order],
                             cutFace      = renumbered(p.cut.cutFace))
  return merge(p, (nComputedFaces = count(computed),
                   LCell          = p.LCell[order],
                   RCell          = p.RCell[order],
                   faceAxis       = p.faceAxis[order],
                   faceOwner      = p.faceOwner[order],
                   cellFaces      = CSRList(p.cellFaces.offset, renumbered(p.cellFaces.value)),
                   cut            = cut,
                   groups         = groups))
end

# The mesh of 'parts', and its domain.
function _octreeDomain(::Val{D}, p, partition::Partition, recipe) where {D}
  mesh = OctreeMeshH{D}(
    nCells          = p.nCells,
    nInteriorCells  = p.nInteriorCells,
    nFaces          = p.nFaces,
    nComputedFaces  = p.nComputedFaces,
    cellType        = p.cellType,

    nBoundaryCells  = p.nBoundaryCells,
    nBoundaryFaces  = p.nBoundaryFaces,
    nInternalFaces  = p.nInternalFaces,
    nBoundaryGroups = length(p.groups),
    nWallFaces      = p.nWallFaces,

    RCell           = p.RCell,
    LCell           = p.LCell,

    stencil         = p.stencil,
    cellFaces       = p.cellFaces,

    maxLevel        = p.maxLevel,
    x0              = p.x0,
    x1              = p.x1,
    rootSize        = p.rootSize,
    periodic        = p.periodic,
    cellLevel       = p.cellLevel,
    cellIJK         = p.cellIJK,

    faceAxis        = p.faceAxis,
    faceOwner       = p.faceOwner,

    hasBoundary     = fill(false, p.nCells),
    needsGradient   = fill(false, p.nCells),
    domainCell      = p.domainCell,

    cut             = p.cut,
  )
  grid = Domain(withCellMasks(mesh, p.groups), p.groups; partition = partition,
                recipe = recipe)
  # A periodic side is a seam the halo crosses, its group empty, saying so.
  for d = 1:D
    p.periodic[d] || continue
    setBC!(grid, _octreeSideNames[2d-1], Periodic())
    setBC!(grid, _octreeSideNames[2d],   Periodic())
  end
  return grid
end


# Octree invariants.

# A leaf of the tree this rank owns -- not the same as an owned cell once a
# body is embedded: a covered leaf is GHOST ('isOwned' misses it) but still a
# box of the mesh, so the covered marker carries the answer instead,
# needed so a covered halo cell isn't double-counted in the leaf volumes.
@inline _ownsLeaf(grid::OctreeGrid, c::Int) =
  isOwned(grid, c) || isOwnedCovered(grid.cut, c)

# Is this a leaf of the tree at all (as opposed to a boundary-condition slot)?
# A covered cell answers differently from 'isNotGhost': no fluid, not
# advanced, but still a box the mesh is made of, so 2:1 balance is about it.
@inline _isLeaf(grid::OctreeGrid, c::Int) =
  isNotGhost(grid, c) || isCoveredCell(grid.cut, c)

"""
    checkOctreeInvariants(grid::OctreeGrid; verbose = false)

Check a tree's invariants, its leaves tiling the root box, its connectivity and
its 2:1 balance, and raise if any rank found a violation; return the number of
split cell sides over the whole mesh, so a test can check that a case meant to
have coarse-fine faces has them. It is a collective, and cheap enough to call
after every build and regrid.
"""
function checkOctreeInvariants(grid::OctreeGrid{D}; verbose::Bool = false) where {D}
  problems = String[]
  note(msg) = length(problems) < 8 && push!(problems, msg)

  # Every face has exactly one L and one R, and they differ. Range checks skip
  # the rest of the face on failure so the level comparison below can't index
  # out of bounds on an index just reported invalid.
  for f = 1:grid.nFaces
    cL, cR = grid.LCell[f], grid.RCell[f]
    if !(1 <= cL <= grid.nCells) || !(1 <= cR <= grid.nCells)
      note("face $f has a cell index out of range: L = $cL, R = $cR")
      continue
    end
    cL != cR || note("face $f has the same cell on both sides")
    if !(grid.faceOwner[f] in (cL, cR))
      note("face $f is owned by neither of its cells")
      continue
    end
    # The owner must be the finer side, or the geometry below is wrong.
    other = cL + cR - grid.faceOwner[f]
    grid.cellLevel[grid.faceOwner[f]] >= grid.cellLevel[other] ||
      note("face $f is owned by its coarser cell")
  end

  # The leaf volumes tile the domain across ranks -- the statement that the
  # owned sets partition the domain rather than merely cover it: anything
  # counted twice or not at all shows up here. "Leaf" means leaf of the TREE,
  # so covered cells count too; 'isOwned' alone would read the domain
  # minus the body and report every embedded mesh as broken.
  vol = 0.0
  for c = 1:grid.nInteriorCells
    _ownsLeaf(grid, c) && (vol += cellVolumeUncut(grid, c))
  end

  # Each cell's faces tile its own boundary: the faces normal to d on each
  # side sum to the cell's cross section -- what makes the scheme conservative
  # across a coarse-fine interface with no refluxing pass.
  nSplit = 0
  for c = 1:grid.nInteriorCells
    isOwned(grid, c) || continue
    h = cellSize(grid, c)
    for d = 1:D, high in (false, true)
      want_a = 1.0
      for k = 1:D
        k == d || (want_a *= h[k])
      end

      got = 0.0
      n   = 0
      for i = 1:nCellFaces(grid, c)
        f = entry(grid.cellFaces, c, i)
        grid.faceAxis[f] == d || continue
        onHigh = grid.LCell[f] == c
        onHigh == high || continue
        got += faceAreaUncut(grid, f)      # the mesh's face, not its aperture
        n   += 1
      end

      isapprox(got, want_a; rtol = 1e-12) ||
        note("cell $c side (d=$d, high=$high) is covered by faces of total area " *
             string(got) * ", expected " * string(want_a))
      n > 1 && (nSplit += 1)
    end
  end

  # 2:1 balance across every face.
  for f = 1:grid.nFaces
    cL, cR = grid.LCell[f], grid.RCell[f]
    (isGhost(grid, cL) || isGhost(grid, cR)) && continue
    abs(grid.cellLevel[cL] - grid.cellLevel[cR]) <= 1 ||
      note("2:1 balance violated across face $f")
  end

  # Identity is unique over the leaves this grid holds in the root box (halo
  # included: a rank holding the same leaf twice is a builder bug, while the
  # same leaf as owned on one rank and halo on another is the point of a halo).
  # A copy across a periodic side takes its leaf's.
  seen = Set{Int64}()
  for c = 1:_nRootLeaves(grid)
    id = domainCellId(grid, c)
    id in seen && note("duplicate domainCellId $id at cell $c")
    push!(seen, id)
  end

  # Complete collectives before deciding so every rank takes the same branch.
  vol    = globalSum(grid, vol)
  nSplit = globalSum(grid, nSplit)
  nLeaf  = globalSum(grid, count(c -> _ownsLeaf(grid, c), 1:grid.nInteriorCells))

  want = prod(grid.rootSize[d] for d = 1:D)
  isapprox(vol, want; rtol = 1e-12) ||
    note("owned leaf volumes sum to $vol, expected the domain volume $want")

  if globalOr(grid, !isempty(problems))
    isempty(problems) &&
      error("octree invariants violated on another rank (rank ", myRank(grid), " was clean).")
    rank = nRanks(grid) > 1 ? " on rank $(myRank(grid))" : ""
    error("octree invariants violated", rank, ": ", join(problems, "; "))
  end

  verbose && println("octree ok: ", nLeaf, " leaves, ", nSplit,
                     " split cell sides (both over all ranks), ", grid.nFaces,
                     " local faces, levels ",
                     minimum(grid.cellLevel[1:grid.nInteriorCells]), ":",
                     maximum(grid.cellLevel[1:grid.nInteriorCells]))
  return nSplit
end

# Level diagnostics.
# What an adaptive mesh costs is not visible in the mesh: dt is fixed at the
# finest cell anywhere, so the saving is in cells only, not runtime.

"""
    levelHistogram(grid::OctreeGrid)

The owned leaves at each refinement level, indexed by `level + 1`, over every
rank. A leaf inside a body is counted, since it still covers its box. It is a
collective.
"""
function levelHistogram(grid::OctreeGrid)
  counts = zeros(Int64, grid.maxLevel + 1)
  for c = 1:grid.nInteriorCells
    _ownsLeaf(grid, c) || continue
    counts[grid.cellLevel[c] + 1] += 1
  end
  for l in eachindex(counts)
    counts[l] = globalSum(grid, counts[l])
  end
  return counts
end

"""
    levelStats(grid)

The mesh described by its levels, as a NamedTuple:

  - 'counts'         cells per level, indexed by 'level + 1' ('levelHistogram')
  - 'volumeFraction' the fraction of the domain at each level, which is a very
                     different picture from the fraction of the cells: at a
                     three-level jump one coarse cell is 64 (2D) or 512 (3D)
                     fine ones, so a level histogram alone makes a mesh look
                     more refined than it is
  - 'nCells', 'minLevel', 'maxLevel'   over the occupied levels
  - 'nCoarseFine'    faces between two levels, the interfaces the scheme has to
                     get right for conservation to hold without refluxing
  - 'nUniform'       cells a uniform mesh at 'maxLevel' would have
  - 'cellSaving'     'nUniform / nCells': what the adaptivity actually bought
  - 'subcyclingFactor'  cell-steps this mesh takes for every cell-step it would
                     take if each level ran at its own stability limit. 1.0 on a
                     uniform mesh; it is the saving not taken, and it grows with
                     exactly the level spread that makes 'cellSaving' look good

Collective, for the reason 'levelHistogram' is.
"""
function levelStats(grid::OctreeGrid{D}) where {D}
  counts = levelHistogram(grid)
  nCells = sum(counts)
  nCells > 0 || error("levelStats: the grid has no owned cells")

  occupied = findall(>(0), counts)
  minLevel = occupied[1]   - 1
  maxLevel = occupied[end] - 1

  # A level-l cell is 2^(-D*l) of the root cell, and the root cell is the
  # domain, so this is exact and needs no volume sum.
  volumeFraction = [counts[l+1] * 2.0^(-D*l) for l = 0:grid.maxLevel]

  # Faces between two levels. Counted on the owner, which is the finer cell, so
  # that a decomposed mesh counts each interface on exactly one rank.
  nCF = 0
  for f = 1:grid.nFaces
    cL, cR = grid.LCell[f], grid.RCell[f]
    # Leaves on both sides, so a covered cell counts and a boundary condition
    # does not -- a coarse-fine interface at the body is still one. A wall face
    # is excluded by its ghost, which is not a leaf, and would be excluded by
    # the level test after it in any case.
    (_isLeaf(grid, cL) && _isLeaf(grid, cR)) || continue
    grid.cellLevel[cL] == grid.cellLevel[cR] && continue
    _ownsLeaf(grid, grid.faceOwner[f]) && (nCF += 1)
  end
  nCF = globalSum(grid, nCF)

  nUniform = (Int64(1) << maxLevel)^D

  # Cell-steps now, against cell-steps if every level ran at its own limit: a
  # level-l cell could take a step 2^(maxLevel-l) times longer than the one it
  # is given, so it needs that many times fewer of them.
  ideal = sum(counts[l+1] * 2.0^(l - maxLevel) for l = 0:grid.maxLevel)

  return (counts           = counts,
          volumeFraction   = volumeFraction,
          nCells           = nCells,
          minLevel         = minLevel,
          maxLevel         = maxLevel,
          nCoarseFine      = nCF,
          nUniform         = nUniform,
          cellSaving       = nUniform / nCells,
          subcyclingFactor = nCells / ideal)
end

"""
    levelReport(grid::OctreeGrid; io = stdout, name = "mesh")

Print the cells and the domain's volume at each level as a table to `io`, and
return the statistics. The cell counts overstate refinement, which the volumes
put right. It is a collective: guard the printing on a decomposed run, not the
call.
"""
function levelReport(grid::OctreeGrid{D}; io = stdout, name = "mesh") where {D}
  st = levelStats(grid)

  println(io, name, ": ", st.nCells, " cells, levels ", st.minLevel, ":", st.maxLevel,
              ", ", st.nCoarseFine, " coarse-fine faces")
  for l = st.minLevel : st.maxLevel
    st.counts[l+1] > 0 || continue
    h = minimum(grid.rootSize[d] * levelScale(l) for d = 1:D)
    @printf(io, "  level %2d: %9d cells  %6.2f%% of the cells  %6.2f%% of the volume  h <= %.4g\n",
            l, st.counts[l+1], 100*st.counts[l+1]/st.nCells,
            100*st.volumeFraction[l+1], h)
  end
  @printf(io, "  uniform at level %d would be %d cells (%.2fx more)\n",
          st.maxLevel, st.nUniform, st.cellSaving)
  @printf(io, "  dt is set by level %d everywhere: %.2fx the cell-steps of a subcycled run\n",
          st.maxLevel, st.subcyclingFactor)

  return st
end
