# A mesh together with its host administration.
#
# The mesh is what a loop reads: counts, geometry and connectivity. The domain
# holds what only the host reads: the boundary groups with their conditions,
# the partition, an embedded body's recipe and a device copy. A regrid replaces
# the mesh and keeps the domain, which is the object drivers and caches hold.
#
# 'grid.x' reads a field of the domain if it has one and of the mesh otherwise,
# so code reads a grid's field without knowing which of the two holds it. A mesh is built
# whole, so only the domain's own fields can be assigned; a different mesh is a
# new one, built and put in 'grid.mesh'.

mutable struct Domain{D,M<:Mesh{D}} <: Grid{D}
  mesh          :: M
  # The boundary groups: names in the order they were first added, which is
  # the order of their faces in 'mesh.patches' and of the loops over them, and
  # one condition each. 'boundaryGroup' maps a name to its handle.
  groupNames    :: Vector{Symbol}
  faceRanges    :: Vector{UnitRange{Int64}}     # each group's part of mesh.patches,
  repRanges     :: Vector{UnitRange{Int64}}     # read by the host only
  bcs           :: Vector{BoundaryCondition}
  bcRevision    :: Int64                        # bumped whenever a condition is set
  boundaryGroup :: Dict{Symbol,BoundaryGroup{Domain{D,M}}}
  partition     :: Partition
  recipe        :: Any                          # how to rebuild it: an 'EmbeddedBody', or nothing
  device        :: Union{Nothing,DeviceMesh}        # the backend's copy of the mesh
end

# A domain is built complete: the groups' faces and the partition's halo lists
# go into the mesh here, and the mesh changes afterwards only by being replaced
# with another built whole. The conditions come back unset. 'partition' says
# who the domain exchanges with and how deep its halo is; the global identity
# of each cell is read from the mesh.
function Domain(mesh::Mesh{D},
                groups::AbstractVector{<:Pair{Symbol,BoundaryFaces}} =
                  Pair{Symbol,BoundaryFaces}[];
                partition::Partition = emptyPartition(), recipe = nothing) where {D}
  names = Symbol[first(g) for g in groups]
  allunique(names) || error("boundary group names must be unique: ", names)
  patches, faceRanges, repRanges = flattenGroups(BoundaryFaces[last(g) for g in groups])
  m = withFields(mesh; patches = patches, halo = HaloLists(partition.neighbour))
  M = typeof(m)
  d = Domain{D,M}(m, names, faceRanges, repRanges,
                  BoundaryCondition[UndefBoundaryCondition() for _ in groups], 1,
                  Dict{Symbol,BoundaryGroup{Domain{D,M}}}(), partition, recipe, nothing)
  _rebuildHandles!(d)
  d.partition = Partition(partition.comm, partition.rank, partition.nRanks,
                          partition.neighbour, partition.haloDepth,
                          Int64[domainCellId(d, c) for c = 1:m.nCells])
  return d
end

@inline _isDomainField(s::Symbol) =
  s === :mesh || s === :groupNames || s === :faceRanges || s === :repRanges ||
  s === :bcs || s === :bcRevision ||
  s === :boundaryGroup || s === :partition || s === :recipe || s === :device

@inline Base.getproperty(d::Domain, s::Symbol) =
  _isDomainField(s) ? getfield(d, s) : getproperty(getfield(d, :mesh), s)

function Base.setproperty!(d::Domain, s::Symbol, x)
  _isDomainField(s) ||
    error("'", s, "' is a field of the mesh, which is built whole: build the mesh ",
          "with it, not the domain without it.")
  return setfield!(d, s, convert(fieldtype(typeof(d), s), x))
end

# A copy of an immutable mesh with one field, or several, replaced; the type
# stays the same.
withField(m, s::Symbol, x) = withFields(m; NamedTuple{(s,)}((x,))...)

function withFields(m::M; kw...) where {M}
  for s in keys(kw)
    hasfield(M, s) || error(M, " has no field ", s)
  end
  return M(ntuple(i -> get(kw, fieldname(M, i), getfield(m, i)), fieldcount(M))...)
end

Base.propertynames(d::Domain) =
  (fieldnames(typeof(d))..., propertynames(getfield(d, :mesh))...)

# The handles, inserted in group order. Only the insertion order decides a
# 'Dict''s iteration order, so every loop over 'grid.boundaryGroup' visits the
# groups in the order the builders have always added them.
function _rebuildHandles!(d::Domain)
  h = Dict{Symbol,BoundaryGroup{typeof(d)}}()
  for (i, name) in enumerate(d.groupNames)
    h[name] = BoundaryGroup(d, i)
  end
  d.boundaryGroup = h
  return
end

# Give 'd' everything 'src' describes and keep 'd' itself, the object drivers,
# callbacks and cached operators hold; a cache sees the change because the mesh
# it compares is a new one. A regrid builds a new domain, re-embedded if there
# is a body, and hands it over this way. The device copy stays, since it
# follows the mesh by itself.
function adoptDomain!(d::Domain{D,M}, src::Domain{D,M}) where {D,M}
  d.mesh        = src.mesh
  d.groupNames  = src.groupNames
  d.faceRanges  = src.faceRanges
  d.repRanges   = src.repRanges
  d.bcs         = src.bcs
  d.bcRevision += 1
  _rebuildHandles!(d)                    # handles that name 'd', not 'src'
  d.partition   = src.partition
  d.recipe      = src.recipe
  return d
end

const FaceBasedGrid{D} = Domain{D,<:FaceBasedMesh{D}}

# The mesh is what a loop reads, and every accessor a loop calls is written for
# the mesh. A domain forwards each of them to its mesh: one generated method per
# accessor, of fixed arity, so that it never overlaps a method written for a mesh.
@inline gridView(grid::Domain) = getfield(grid, :mesh)

for f in (:cellVolume, :cellSize, :nCellVerts, :cellCentroid, :valueLocation,
          :faceArea, :faceCentroid, :faceNormal, :faceDistance, :faceExtent,
          :faceDirection, :cellVolumeUncut, :faceAreaUncut, :LCell, :RCell,
          :nCellFaces, :isWallFace, :periodicImage, :faceFrame, :cellLowCorner,
          :gradientDistance, :isCutCell, :cellSecondMoment, :faceSecondMoment)
  @eval @inline $f(grid::Domain, a) = $f(getfield(grid, :mesh), a)
end
for f in (:cellVertex, :cellFace, :cellFaceGeom, :stencil)
  @eval @inline $f(grid::Domain, a, b) = $f(getfield(grid, :mesh), a, b)
end
@inline stencil!(buf, grid::Domain, c, kind) = stencil!(buf, getfield(grid, :mesh), c, kind)

"""
    gridShape(grid)

A box's cells along each axis, its ghost layers included, so that a column of
the state reshapes to the box: `reshape(V[:, L.iP], gridShape(grid)...)`,
from which `[2:end-1, 2:end-1]` drops a 2D box's ghosts.
"""
@inline gridShape(grid::Domain) = gridShape(getfield(grid, :mesh))
@inline nComputedFaces(grid::Domain) = nComputedFaces(getfield(grid, :mesh))

# The one forward that takes a backend: it reads the mesh the backend's loops read.
deltaX!(grid::Domain, dx, exec::ExecutionBackend = SerialExec()) =
  deltaX!(gridView(grid, exec), dx, exec)
