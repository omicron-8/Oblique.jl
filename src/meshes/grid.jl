# What every mesh shares: stencil kinds, masks, boundary faces and groups, and
# the accessors' defaults.

struct UniformMaskArray v::Bool end
Base.getindex(x::UniformMaskArray, i) = x.v
const allMask = UniformMaskArray(true)


"""
    FaceNeighbours()

A cell's neighbours across its faces: 2, 4 or 6 on the box in 1D, 2D and 3D.
A least-squares gradient takes its stencil as one of the three kinds.
"""
struct FaceNeighbours   <: StencilKind end

"""
    CornerNeighbours()

A cell's neighbours that share only a vertex with it: 2, 4 or 8 on the box.
"""
struct CornerNeighbours <: StencilKind end

"""
    WideNeighbours()

A cell's face and corner neighbours together, 2, 8 or 14 on the box; in 3D
the cells that share only an edge are left out. The stencil the examples' least
squares take.
"""
struct WideNeighbours   <: StencilKind end

# Storage index for a kind's neighbour list.
@inline stencilIndex(::FaceNeighbours)   = 1
@inline stencilIndex(::CornerNeighbours) = 2
@inline stencilIndex(::WideNeighbours)   = 3

# How many closure steps of the grid's own adjacency a kind spans.
# No default: an undeclared reach cannot be given a halo deep enough to read it.
stencilReach(kind::StencilKind) =
  error("stencilReach is not defined for ", typeof(kind), ". A stencil kind ",
        "must declare how many closure steps of the grid's adjacency it spans, ",
        "or an equation using it cannot be given a halo deep enough to read it.")

@inline stencilReach(::FaceNeighbours)   = 1
@inline stencilReach(::CornerNeighbours) = 1
@inline stencilReach(::WideNeighbours)   = 1

# Stencil kinds in storage order for code that copies complete stencil tables.
const STENCIL_KINDS = (FaceNeighbours(), CornerNeighbours(), WideNeighbours())


# The geometry every mesh answers, one method per mesh. A grid forwards each to
# its mesh ('domain.jl'), so a driver asks the grid.

"""
    cellCentroid(grid, c)

The centroid of cell `c`, a `SmallVec` of `D` coordinates. A ghost's is the
mirror of its cell's across the boundary face.
"""
function cellCentroid end

"""
    cellVolume(grid, c)

The volume of cell `c`, an area in 2D and a length in 1D, or a duct's segment
times its section. On a cut mesh it is the fluid's volume, zero in the solid.
"""
function cellVolume end

"""
    nCellVerts(grid, c)

The number of vertices of cell `c`.
"""
function nCellVerts end

"""
    cellVertex(grid, c, i)

The `i`-th vertex of cell `c`, a `SmallVec`. A 2D unstructured cell's run
anticlockwise round it.
"""
function cellVertex end

"""
    cellSecondMoment(grid, c)

Cell `c`'s second moments about its centroid over its volume, the entries of
`int (x - x_c)(x - x_c)^T dV / V`: `xx` in 1D; `xx, yy, xy` in 2D; `xx, yy, zz,
xy, xz, yz` in 3D. A quadratic reconstruction reads them, so that its average
over the cell is the cell's.
"""
function cellSecondMoment end

"""
    nCellFaces(grid, c)

The number of faces of cell `c`, which is not constant: a coarse octree cell
beside finer ones has a face for each.
"""
function nCellFaces end

"""
    LCell(grid, f)

The cell on the left of face `f`, the side its normal points away from. A
boundary face's ghost is one of its two cells.
"""
function LCell end

"""
    RCell(grid, f)

The cell on the right of face `f`, the side its normal points toward.
"""
function RCell end

"""
    faceArea(grid, f)

The area of face `f`, a length in 2D, a duct's section at its point in 1D. On a
cut mesh it is the face's open part.
"""
function faceArea end

"""
    faceCentroid(grid, f)

The centroid of face `f`, a `SmallVec`.
"""
function faceCentroid end

"""
    faceNormal(grid, f)

The unit normal of face `f`, pointing from `LCell` to `RCell`.
"""
function faceNormal end

"""
    faceDistance(grid, f)

The distance between the centroids of face `f`'s two cells along its normal.
Across a boundary face it is the boundary-normal width of the cell, its ghost
being its mirror.
"""
function faceDistance end

"""
    faceSecondMoment(grid, f)

Face `f`'s second moments about its centroid over its area, as
`cellSecondMoment`'s; in 3D the entries of the face's own plane. Gauss points
on the face are placed from them.
"""
function faceSecondMoment end

"""
    cellCentroids(grid)

Every cell's centroid, one row each: a host array for plotting and output.
"""
function cellCentroids end

"""
    cellVertexes(grid, c)

Cell `c`'s vertices, one row each: a host array. In a loop, `nCellVerts` and
`cellVertex` allocate nothing.
"""
function cellVertexes end

# Interior cell copied by a periodic ghost, or zero for other ghosts.
@inline periodicImage(grid::Mesh, c) = 0

# Periodic ghosts contain real interior states and may be differenced against.
@inline hasRealState(grid, c) = isNotGhost(grid, c) || periodicImage(grid, c) != 0

# The faces a face loop computes, numbered first: those with an owned cell, as
# no other is read. A face-based builder numbers the rest after them; the box
# computes every face, its numbering being (i, j, k).
@inline nComputedFaces(grid::Mesh) = grid.nFaces

"""
    valueLocation(grid, c)

Where cell `c`'s value lives: its centroid, or on a cut cell the centroid of
its fluid part. A gradient and a reconstruction measure from it.
"""
@inline valueLocation(grid::Mesh, c::Integer) = cellCentroid(grid, c)

# Whether a cell touches a physical boundary group. Use Vector{Bool} because
# kernels read this field and BitVector is not device-transferable.
@inline cellHasBoundary(grid, c) = grid.hasBoundary[c]

"""
    isCutCell(grid, c)

Whether cell `c` is cut by an embedded body. Only an octree's cells can be.
"""
@inline isCutCell(grid::Mesh, c::Integer) = false

# A cell's second moments about its centroid over its volume,
# 'int (x - x_c)(x - x_c)' dV / V' ('cellSecondMoment', one method a mesh), held
# as the independent entries of a symmetric matrix: the diagonal first, then
# the upper triangle by rows, xx, yy, zz, xy, xz, yz. A face's about its
# centroid over its area are held alike ('faceSecondMoment'): a plane face's
# spread in its plane, nothing along its normal.
@inline momentEntries(::Val{D}) where {D} = D * (D + 1) ÷ 2
@inline momentPair(k, ::Val{1}) = (1, 1)
@inline momentPair(k, ::Val{2}) = k <= 2 ? (k, k) : (1, 2)
@inline momentPair(k, ::Val{3}) = k <= 3 ? (k, k) : k == 4 ? (1, 2) : k == 5 ? (1, 3) : (2, 3)
@inline momentIndex(a, b, ::Val{1}) = 1
@inline momentIndex(a, b, ::Val{2}) = a == b ? a : 3
@inline momentIndex(a, b, ::Val{3}) = a == b ? a : a + b == 3 ? 4 : a + b == 4 ? 5 : 6

# Stable Morton identifier. Fall back to the local index when no integer layout
# is available.
@inline mortonId(grid::Grid, c::Integer) = Int64(c)

"""
    domainCellId(grid, c)

Cell `c`'s name in the whole domain, the same on every rank and in every
piece that holds it, and -1 for a ghost: a box's cell's Morton code from its
global indices, an octree leaf's code and level, and an unstructured cell's
number in the order its lists or its file gave it, whatever `cellOrder` made
of it. A restart file keys its cells by it.
"""
@inline domainCellId(grid::Grid, c::Integer) = isGhost(grid, c) ? Int64(-1) : Int64(c)

# Mesh bounding box (x0, x1). Reduce only owned-cell vertices so halos and
# ghosts do not make the result depend on halo depth.
function domainBox(grid::Grid{D}) where {D}
  lo = fill( Inf, D)
  hi = fill(-Inf, D)
  for c = 1 : grid.nCells
    isOwned(grid, c) || continue
    for v = 1 : nCellVerts(grid, c)
      x = cellVertex(grid, c, v)
      for d = 1 : D
        lo[d] = min(lo[d], x[d])
        hi[d] = max(hi[d], x[d])
      end
    end
  end
  for d = 1 : D
    lo[d] = globalMin(grid, lo[d])
    hi[d] = globalMax(grid, hi[d])
  end
  return (SmallVec(d -> lo[d], Val(D)), SmallVec(d -> hi[d], Val(D)))
end

# Lazy indexable masks that hold only a grid reference and transfer to devices.
struct OwnedMask{G}     grid::G end
struct NotGhostMask{G}  grid::G end
struct RealStateMask{G} grid::G end
launchConverted!(OwnedMask)
launchConverted!(NotGhostMask)
launchConverted!(RealStateMask)
@inline Base.getindex(m::OwnedMask,     i) = isOwned(m.grid, i)
@inline Base.getindex(m::NotGhostMask,  i) = isNotGhost(m.grid, i)
@inline Base.getindex(m::RealStateMask, i) = hasRealState(m.grid, i)

# A view of a view is the view, so a mask may be built from either.
@inline gridView(view::GridView) = view

# Which view a loop body should read. The one-argument form is the host's; a
# backend that runs somewhere else answers with a view onto its own storage,
# and the routines that build a view above a loop ask this way. Host backends
# share the one implementation, so this is inert for them.
@inline gridView(grid, ::ExecutionBackend) = gridView(grid)

# The mask holds the VIEW, not the grid. 'isOwned' reads one field either way,
# so this is not about cost: a mask is captured by the loop bodies that filter
# on it, and capturing a grid captures its 'Dict' with it.
@inline ownedMask(grid, exec::ExecutionBackend = SerialExec()) =
  OwnedMask(gridView(grid, exec))

"""
    notGhostMask(grid, exec = SerialExec())

A mask over the cells, `mask[c]` true where `isNotGhost(grid, c)`, which a loop
on `exec` may read.
"""
@inline notGhostMask(grid, exec::ExecutionBackend = SerialExec()) =
  NotGhostMask(gridView(grid, exec))

"""
    realStateMask(grid, exec = SerialExec())

A mask over the cells, `mask[c]` true where the cell holds a state of its own:
a real cell or a periodic image, not a condition's ghost nor a box's corner
ghost, which no condition fills. A gradient over these cells is what the viscous
terms read, and what a driver's own diagnostic gradient should take.
"""
@inline realStateMask(grid, exec::ExecutionBackend = SerialExec()) =
  RealStateMask(gridView(grid, exec))

"""
    cellNeedsGradient(grid, c)

Whether a scheme computes cell `c`'s gradient and slope: the owned cells and
their face neighbours.
"""
@inline cellNeedsGradient(grid, c) = grid.needsGradient[c]

# The two derived per-cell masks, which a builder computes from a mesh whose
# other fields are final and its boundary groups, and then builds the mesh with
# ('withCellMasks'). They read the mesh through its accessors, and an accessor
# reads every field of the mesh, so the mesh they are handed must have both
# masks already, with any contents.
function gradientCellMask(mesh)
  needs = fill(false, mesh.nCells)
  for c = 1:mesh.nCells
    isOwned(mesh, c) || continue
    needs[c] = true
    for i = 1:nCellFaces(mesh, c)
      nbr, _, _ = cellFaceGeom(mesh, c, i)
      isGhost(mesh, nbr) || (needs[nbr] = true)
    end
  end
  return needs
end

# Cells touching a physical boundary face, where the multidimensional limiters
# drop to first order. A periodic pairing is not physical: each of its ghosts
# is the image of a cell across the domain, which the mesh records.
function boundaryCellMask(mesh, groups)
  has = fill(false, mesh.nCells)
  for (_, group) in groups
    gcell = view(group.gcell, 1:group.nf)
    !isempty(gcell) && all(g -> periodicImage(mesh, g) != 0, gcell) && continue
    for b in view(group.bcell, 1:group.nf)
      has[b] = true
    end
  end
  return has
end

withCellMasks(mesh, groups) =
  withFields(mesh; hasBoundary = boundaryCellMask(mesh, groups),
                   needsGradient = gradientCellMask(mesh))

# Materialised forms, for output and diagnostics where allocating is fine.
"""
    ownedFlags(grid)

A `BitVector` over the cells, true where `isOwned(grid, c)`.
"""
ownedFlags(grid)    = BitVector(isOwned(grid, c)    for c = 1:grid.nCells)

"""
    notGhostFlags(grid)

A `BitVector` over the cells, true where `isNotGhost(grid, c)`.
"""
notGhostFlags(grid) = BitVector(isNotGhost(grid, c) for c = 1:grid.nCells)

"""
    ownedCells(grid)

The indices of the owned cells, the domain's on this rank, for a driver's loop
over them.
"""
ownedCells(grid)    = findall(c -> isOwned(grid, c),    1:grid.nCells)

"""
    notGhostCells(grid)

The indices of the cells that are not ghosts: owned cells and halo copies.
"""
notGhostCells(grid) = findall(c -> isNotGhost(grid, c), 1:grid.nCells)


# One boundary group's faces, as a builder assembles them. Indexed by face
# number within the group, ib = 1:nf.
mutable struct BoundaryFaces
  nf                :: Int64            # Number of faces in group
  bcell             :: Vector{Int64}    # Map to neighbour cells (ib,cell)
  gcell             :: Vector{Int64}    # Map to ghost cell (ib)
  normalDirection   :: Vector{Int64}    # 1 if normal points in, -1 if out
  bface             :: Vector{Int64}    # Map to face index
  dx                :: Vector{Float64}  # Cell size in normal direction
end

BoundaryFaces() = BoundaryFaces(0, Int64[], Int64[], Int64[], Int64[], Float64[])
BoundaryFaces(nf::Integer) =
  BoundaryFaces(nf, zeros(Int64, nf), zeros(Int64, nf), ones(Int64, nf),
                zeros(Int64, nf), zeros(Float64, nf))

# Every group's faces in flat arrays, in group order, part of the mesh. Where
# each group's faces and its representatives (one per ghost, numbered within
# the group) begin is the domain's, 'faceRanges' and 'repRanges': only the host
# reads it, and on a device these arrays are the device's.
struct BoundaryPatches{VI,VF}
  bcell           :: VI
  gcell           :: VI
  normalDirection :: VI
  bface           :: VI
  dx              :: VF
  ghostRep        :: VI
end
launchConverted!(BoundaryPatches)

const BoundaryPatchesH = BoundaryPatches{Vector{Int64},Vector{Float64}}

# The flat arrays, and each group's range of faces and of representatives.
function flattenGroups(groups::AbstractVector{BoundaryFaces})
  faceRanges, repRanges = UnitRange{Int64}[], UnitRange{Int64}[]
  bcell, gcell, ndir, bface = Int64[], Int64[], Int64[], Int64[]
  dx, ghostRep = Float64[], Int64[]
  for g in groups
    f0, r0 = length(bcell), length(ghostRep)
    append!(bcell, g.bcell[1:g.nf]);  append!(gcell, g.gcell[1:g.nf])
    append!(ndir, g.normalDirection[1:g.nf]);  append!(bface, g.bface[1:g.nf])
    append!(dx, g.dx[1:g.nf])
    append!(ghostRep, lastWriterPerGhost(g.gcell[1:g.nf]))
    push!(faceRanges, f0 + 1 : length(bcell))
    push!(repRanges, r0 + 1 : length(ghostRep))
  end
  return BoundaryPatchesH(bcell, gcell, ndir, bface, dx, ghostRep), faceRanges, repRanges
end

emptyPatches() = first(flattenGroups(BoundaryFaces[]))

# The per-face index arrays a boundary loop reads: views of one group's part of
# the mesh's 'BoundaryPatches', which a backend that runs elsewhere holds in its
# own storage. The field names match the group's, so a loop binds the same
# names either way.
struct BoundaryArrays{VI,VF}
  bcell           :: VI
  gcell           :: VI
  normalDirection :: VI
  bface           :: VI
  dx              :: VF
  ghostRep        :: VI
end
launchConverted!(BoundaryArrays)

@inline boundaryArrays(grid, group, exec::ExecutionBackend) =
  patchArrays(gridView(grid, exec).patches, grid.faceRanges[group.index],
              grid.repRanges[group.index])

# The index arrays of one group, which a boundary loop reads.
@inline patchArrays(p::BoundaryPatches, faces::UnitRange, reps::UnitRange) =
  BoundaryArrays(view(p.bcell, faces), view(p.gcell, faces), view(p.normalDirection, faces),
                 view(p.bface, faces), view(p.dx, faces), view(p.ghostRep, reps))

# A group of a grid, which is what 'grid.boundaryGroup[:name]' returns. Its
# faces are in the mesh and its condition is the domain's, so a handle held
# across a regrid reads the new mesh.
struct BoundaryGroup{G<:Grid}
  domain :: G
  index  :: Int64
end

@inline function Base.getproperty(g::BoundaryGroup, s::Symbol)
  (s === :domain || s === :index) && return getfield(g, s)
  d, i = getfield(g, :domain), getfield(g, :index)
  s === :boundaryCondition && return d.bcs[i]
  s === :name              && return d.groupNames[i]
  faces, reps = d.faceRanges[i], d.repRanges[i]
  s === :nf           && return length(faces)
  s === :uniqueGhosts && return length(reps) == length(faces)
  return getproperty(patchArrays(d.patches, faces, reps), s)
end

Base.show(io::IO, g::BoundaryGroup) =
  print(io, "BoundaryGroup(:", g.name, ", ", g.nf, " faces)")

# A copy of the group's faces, for a builder that extends or replaces groups.
BoundaryFaces(g::BoundaryGroup) =
  BoundaryFaces(g.nf, collect(g.bcell), collect(g.gcell), collect(g.normalDirection),
                collect(g.bface), collect(g.dx))

struct UndefBoundaryCondition <: BoundaryCondition
end

"""
    Zerograd()

A boundary whose ghost copies the cell beside it: zero gradient, the gas
flowing freely in and out at the cell's state. For heat conduction an
insulated boundary.
"""
struct Zerograd <: BoundaryCondition
end

"""
    Periodic()

The condition of a periodic box's paired sides, which the box gives them: each
ghost holds the state of the cell across the domain. A paired side takes
nothing else, and only a paired side takes it. A mesh that reaches across its
paired sides through a halo has those groups empty, saying `Periodic()`.
"""
struct Periodic <: BoundaryCondition
end

"""
    setBC!(grid, name, condition)

Attach `condition` to the boundary group `name`. A condition is a value, and the
same one may serve several groups; to change a group's, attach a new value,
since a field changed on the attached one is not seen. The grid's revision
moves, which an implicit operator's cache checks. A group the mesh pairs
periodically takes `Periodic()` alone.
"""
function setBC!(grid::Grid, name::Symbol, bc::BoundaryCondition)
  haskey(grid.boundaryGroup, name) ||
    error("setBC!: the grid has no boundary named :", name, ". Its boundaries are :",
          join(sort!(collect(keys(grid.boundaryGroup))), ", :"), ".")
  group = grid.boundaryGroup[name]
  if group.nf > 0
    paired = periodicImage(grid, group.gcell[1]) != 0
    paired == (bc isa Periodic) ||
      error("setBC!: the boundary :", name,
            paired ? " is paired periodically by the mesh and takes only Periodic()." :
                     " has no periodic partner in the mesh, so Periodic() cannot serve it.")
  end
  setBoundaryCondition!(group, bc)
  return bc
end

# Attach a condition and increment the revision used by dependent caches.
function setBoundaryCondition!(group::BoundaryGroup, bc::BoundaryCondition)
  d = group.domain
  d.bcs[group.index] = bc
  d.bcRevision += 1
  return bc
end

# Which faces a ghost-filling loop has to visit. A group whose faces share a
# ghost is written more than once, and the serial loop's answer is the LAST
# write; visiting only that face per ghost gives the same answer with the writes
# disjoint, so the loop runs anywhere -- a thread, or a device, where the serial
# fallback would have been a host loop over device memory. For a group with
# unique ghosts this is every face, in order. On a blocked grid a corner blocked
# cell borders two active ones, and on a cut mesh a covered cell borders several
# of the faces buried in the solid.
function lastWriterPerGhost(gcell::AbstractVector{Int64})
  last = Dict{Int64,Int64}()
  for ib in eachindex(gcell)
    last[gcell[ib]] = ib
  end
  return sort!(collect(values(last)))
end

# Every ghost-filling loop is write-disjoint, because it visits one face per
# GHOST rather than every face (see 'lastWriterPerGhost'), so it runs on the run's
# own backend.
@inline boundaryExec(exec::ExecutionBackend, ::BoundaryGroup) = exec

# Revision of the boundary conditions, bumped whenever one is set.
boundaryRevision(grid) = grid.bcRevision

# Mesh counts before embedding a body. Only OctreeGrid overrides these.
@inline cellVolumeUncut(grid::Mesh, cell::Int) = cellVolume(grid, cell)
@inline faceAreaUncut(grid::Mesh, face::Int)   = faceArea(grid, face)

"""
    isWallFace(grid, f)

Whether face `f` is the wall face an embedded body added to a cut cell.
"""
@inline isWallFace(grid::Mesh, face::Int) = false

# The spacing a one-sided normal derivative takes across a boundary face, from
# the interior value to its ghost: the face's own distance, except at an
# embedded wall (the octree's method).
@inline gradientDistance(grid::Mesh, face::Int) = faceDistance(grid, face)

# Whether a ghost value arrives by halo exchange rather than a boundary condition.
@inline ghostArrivesByExchange(grid::Grid, cell::Int) = false

# Whether a cell's geometry is arithmetic rather than a stored array. It is
# what decides whether a multi-variable gradient traversal is worth fusing
# ('gradients.jl'), and it costs nothing else. Both boxed grids compute
# their geometry; an 'UnstructGrid' stores it and says so.
@inline computedGeometry(grid::Grid) = true

# Whether a condition survives a grid rebuild. GhostCellWall does not because
# its interpolation stencil is mesh-specific.
survivesRegrid(::BoundaryCondition) = true

# Why a condition cannot run on a device, or nothing when it can. A run on a
# device refuses one by name at its start ('checkDeviceGrid') rather than meeting
# it as a scalar index inside the vendor package.
deviceRefusal(::BoundaryCondition) = nothing

# Why a condition cannot serve a physics on the group 'name', or nothing. A run
# refuses one by name when it is built ('checkBoundaries'). It is decided from
# the mesh and the group, never from a rank's own faces, so every rank decides
# alike and the check needs no reduction.
boundaryRefusal(::BoundaryCondition, physics, grid, name) = nothing

# The face's local frame, whose first axis is the face normal. A general face
# needs an orthonormal basis; a grid whose faces are axis-aligned overrides this.
@inline faceFrame(grid::Mesh{D}, f::Int) where {D} =
  BasisFrame(normalBasis(faceNormal(grid, f), Val(D)))

# Is the interior cell the R side of this boundary face? A 'Bool' rather than
# ':L' or ':R': the answer is read inside a boundary loop, and a Symbol decided
# at run time is a pointer into the host runtime, which a device kernel cannot
# hold.
@inline function boundaryInteriorIsR(normalDirection, ib::Int)
  nd = normalDirection[ib]
  nd == 1 || nd == -1 || error("normalDirection must be +1 or -1")
  return nd == 1
end

"""
    checkBoundarySides(grid; verbose = true)

Check that each boundary group's cells, ghosts and normal directions agree with
its faces, raising at the first that does not; with `verbose`, print
`Boundaries OK.` after.
"""
function checkBoundarySides(grid; verbose = true)
  for group in values(grid.boundaryGroup)
    for ib in 1:group.nf
      f = group.bface[ib]
      nd = group.normalDirection[ib]
      
      if nd == 1
        RCell(grid, f) == group.bcell[ib] ||
        error("Boundary mismatch: normalDirection=1 but RCell is not bcell")
        LCell(grid, f) == group.gcell[ib] ||
        error("Boundary mismatch: normalDirection=1 but LCell is not gcell")
      elseif nd == -1
        LCell(grid, f) == group.bcell[ib] ||
        error("Boundary mismatch: normalDirection=-1 but LCell is not bcell")
        RCell(grid, f) == group.gcell[ib] ||
        error("Boundary mismatch: normalDirection=-1 but RCell is not gcell")
      else
        error("normalDirection must be +1 or -1")
      end
    end
  end
  verbose && println("Boundaries OK.")
  return nothing
end
