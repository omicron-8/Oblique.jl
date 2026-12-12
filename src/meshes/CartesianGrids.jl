
using LinearAlgebra
using Printf

# Cartesian grid.

# nFaces includes outer faces, and every outer face has a ghost cell.
# cellType identifies INTERIOR, HALO and GHOST rows. Use isOwned for cells this
# rank advances and isNotGhost for real mesh cells. hasBoundary marks physical
# boundaries. Face normals always point from L to R; normalDirection records
# whether a boundary normal points into or out of the domain.
# All faces in a boundary group must share the same normalDirection.

# A box's axis: how its cells divide it, a strategy each axis takes. A
# 'UniformAxis' holds nothing: its cells are of one width, the mesh's 'C_dx'
# along it, and its geometry is the arithmetic of that spacing. A 'GradedAxis'
# holds its face coordinates and its cells' widths at every global index a
# piece of the box reaches: the domain's faces, and past each end the widths of
# the cells across a periodic side, or the mirror of those inside a wall, with
# the faces they bound. 'pad' is how far past each end it reaches.
abstract type BoxAxis end

struct UniformAxis <: BoxAxis end

struct GradedAxis{V} <: BoxAxis
  faces  :: V          # global face k, from -pad to N + pad, at faces[k + pad + 1]
  widths :: V          # global cell i, from 1 - pad to N + pad, at widths[i + pad]
  pad    :: Int64
end

launchConverted!(GradedAxis)

const UniformAxes = Tuple{Vararg{UniformAxis}}

# A graded axis from its 'N + 1' face coordinates, reaching 'pad' cells past
# each end: across a periodic side the cells there, and past a wall the mirror
# of the cells inside it. A width past an end is a copy of the width it stands
# for, so a face across a periodic side has the same spacing seen from either.
function GradedAxis(X::AbstractVector{<:Real}, periodic::Bool, pad::Integer)
  N = length(X) - 1
  N >= 1 || error("a graded axis has one cell at least.")
  all(isfinite, X) && all(k -> X[k + 1] > X[k], 1 : N) ||
    error("a graded axis's face coordinates must be finite and increase strictly.")
  w(i)    = Float64(X[i + 1]) - Float64(X[i])
  width(i) = periodic ? w(mod1(i, N)) : i < 1 ? w(min(1 - i, N)) : i > N ? w(max(2N + 1 - i, 1)) : w(i)
  widths = [width(i) for i = 1 - pad : N + pad]
  faces  = zeros(Float64, N + 1 + 2pad)
  for k = 0 : N
    faces[k + pad + 1] = X[k + 1]
  end
  for k = -1 : -1 : -pad
    faces[k + pad + 1] = faces[k + pad + 2] - widths[k + 1 + pad]
  end
  for k = N + 1 : N + pad
    faces[k + pad + 1] = faces[k + pad] + widths[k + pad]
  end
  return GradedAxis{Vector{Float64}}(faces, widths, Int64(pad))
end

# The axis's own face coordinates, the domain's 'N + 1'.
axisFaces(ax::GradedAxis, N::Integer) = ax.faces[ax.pad + 1 : ax.pad + 1 + N]

# One axis's geometry at the global cell 'I', 'x0' the domain's start along it
# and 'h' the mesh's spacing, which only a uniform axis reads. A uniform axis's
# arithmetic is the box's as it always was, term for term.
@inline axisCentre(::UniformAxis, x0, h, I) = x0 + (I - 0.5) * h
@inline axisCentre(ax::GradedAxis, x0, h, I) =
  (ax.faces[I + ax.pad] + ax.faces[I + ax.pad + 1]) / 2

# The face below the cell 'I'.
@inline axisLowFace(::UniformAxis, x0, h, I) = (x0 + (I - 0.5) * h) - 0.5 * h
@inline axisLowFace(ax::GradedAxis, x0, h, I) = ax.faces[I + ax.pad]

# The cell's vertex 'o' faces below its upper face, 'o' 0 or 1.
@inline axisVertex(::UniformAxis, x0, h, I, o) = x0 + (I - o) * h
@inline axisVertex(ax::GradedAxis, x0, h, I, o) = ax.faces[I - o + ax.pad + 1]

@inline axisWidth(::UniformAxis, h, I) = h
@inline axisWidth(ax::GradedAxis, h, I) = ax.widths[I + ax.pad]

# The distance between the centres of the cells 'I - 1' and 'I'.
@inline axisSpacing(::UniformAxis, h, I) = h
@inline axisSpacing(ax::GradedAxis, h, I) =
  (ax.widths[I - 1 + ax.pad] + ax.widths[I + ax.pad]) / 2

# The position of the global face 'k', and the cell of the 'N' that holds the
# point 'x', the nearer end's for a point outside; for the host's writers.
axisFacePosition(::UniformAxis, x0, h, k) = x0 + h * k
axisFacePosition(ax::GradedAxis, x0, h, k) = ax.faces[k + ax.pad + 1]

axisCellOf(::UniformAxis, x0, h, N, x) = clamp(floor(Int64, (x - x0) / h) + 1, 1, N)
axisCellOf(ax::GradedAxis, x0, h, N, x) = clamp(searchsortedlast(axisFaces(ax, N), x), 1, N)

# 'f' of the axis 'd', a run-time index, and of each tuple's element 'd' beside
# it: the axes differ in type, so they are peeled one by one rather than
# indexed, and only the axis asked for is evaluated.
@inline atAxis(f, d, axes::Tuple{Any}, rest::Tuple...) = f(axes[1], map(first, rest)...)
@inline atAxis(f, d, axes::Tuple, rest::Tuple...) =
  d == 1 ? f(axes[1], map(first, rest)...) :
           atAxis(f, d - 1, Base.tail(axes), map(Base.tail, rest)...)

# The mesh of a Cartesian block, which is what a loop reads. It is immutable,
# with its containers as type parameters, so the same mesh over a device's
# storage substitutes with no accessor rewritten; an edit builds a new one.
@kwdef struct CartesianMesh{D,TC,TB,TI,TM,TP,TH,TA} <: Mesh{D}
  dim               :: Int64
  nCells            :: Int64
  nFaces            :: Int64
  nVerts            :: Int64
  cellType          :: TC                    # INTERIOR / HALO / GHOST, see ownership.jl
  hasBoundary       :: TB                    # touches a physical boundary face (see grid.jl)
  needsGradient     :: TB                    # a per-cell gradient is read here (grid.jl)
  periodicImage     :: TI                    # ghost -> the interior cell it copies, else 0
  nBoundaryFaces    :: Int64
  nInternalFaces    :: Int64
  nBoundaryGroups   :: Int64
  nStencils         :: Int64                 # stored stencil kinds; see STENCIL_KINDS
  # Structured-grid fields. SmallVec keeps the dimension a compile-time constant.
  S_nGhost          :: Int64
  S_N               :: SmallVec{D,Int64}       # (dim)         N cells per dim
  S_stride          :: SmallVec{D,Int64}       # (dim)         Face neighbours in direction d is cell +/- S_stride[d]
  S_internal        :: SmallVec{D,UnitRange{Int64}}  # (dim)   Index of internal cells
  # Position in the global domain. An undecomposed grid has zero offset.
  S_ijkOffset       :: SmallVec{D,Int64}       # (dim)  global interior index of local cell 1, minus 1
  S_globalN         :: SmallVec{D,Int64}       # (dim)  interior cells of the whole domain
  # Owned sub-box in global interior indices. Store it explicitly because a
  # blocked grid's active cells need not bound the box.
  S_ownedLo         :: SmallVec{D,Int64}
  S_ownedHi         :: SmallVec{D,Int64}
  S_nFaces          :: SmallVec{D,Int64}       # (dim)         Faces per normal direction (no ghost)
  S_nFacesDim       :: SmallVec{D,SmallVec{D,Int64}} # (dim1)(dim2)  Faces per dim2 per direction dim1
  S_faceSplit       :: SmallVec{D,Int64}       # (dim)
  # One offset table per stencil kind, indexed by stencilIndex.
  S_stencils        :: NTuple{3,TM}            # (stencil_i)(cell_i, dim)
  S_length          :: SmallVec{D,Float64}     # (dim)
  S_x0              :: SmallVec{D,Float64}     # (dim)
  S_x1              :: SmallVec{D,Float64}     # (dim)
  # Cartesian-specific fields.
  C_dx              :: SmallVec{D,Float64}     # (dim)
  C_faceArea        :: SmallVec{D,Float64}     # (dim)
  C_faceNormal      :: SmallVec{D,SmallVec{D,Float64}}  # (dim)(dim)
  C_cellVolume      :: Float64
  patches           :: TP                      # every boundary group's faces, see grid.jl
  halo              :: TH                      # the halo's index lists, see parallel.jl
  axes              :: TA                      # one 'BoxAxis' an axis
end

const CartesianGridView = CartesianMesh
launchConverted!(CartesianMesh)

# The host spelling, which every builder produces.
const CartesianMeshH{D,TA} = CartesianMesh{D,Vector{CellType},Vector{Bool},Vector{Int64},
                                           Matrix{Int64},BoundaryPatchesH,HaloListsH,TA}

# Whether every axis of the box is uniform, which is the box as it always was.
@inline uniformBox(grid) = grid.axes isa UniformAxes

# Why a scheme weighting its cells as even spacing does cannot run on a graded
# box: a graded axis would take its weights per cell, which are not built.
gradedBoxRefusal(name) =
  string(name, " weighs the cells along an axis as on even spacing, and this box is ",
         "graded; a graded axis would take its weights cell by cell, which are not built.")

const CartesianGrid{D} = Domain{D,<:CartesianMesh{D}}

# The sides of a box, in the order its groups are added.
boxSideNames(D) = D == 1 ? [:left, :right] :
                  D == 2 ? [:left, :right, :bottom, :top] :
                           [:left, :right, :bottom, :top, :front, :back]

"""
    CartesianGrid(N, x0, x1; periodic = nothing, grading = nothing)

A box of `N[d]` cells along each axis `d`, between the corners `x0` and `x1`,
with one layer of ghost cells and a boundary group per side: `:left` and
`:right` along the first axis, `:bottom` and `:top` along the second, `:front`
and `:back` along the third. Its geometry is arithmetic, so it is the cheapest
mesh a step.

`periodic` is one `Bool` per axis: an axis that wraps pairs its two sides,
whose ghosts are then copies of the cells across, both groups taking
`Periodic()`. A scheme that reads more than one cell across, or a
multidimensional limiter on a doubly periodic box, wants the one-rank
`CartesianDecomposition` instead, which reaches across through a halo.

`grading` divides an axis unevenly, as `MeshBlock` grades a block's: a ratio of
its last cell to its first, a list of sections `(length, cells, ratio)`, or a
function mapping `[0, 1]` onto itself, increasing, whose values at `i/N` place
the faces; one for each axis in a tuple, or one for every axis. A ratio of 1
leaves an axis uniform, with the uniform box's arithmetic. A graded box is the
block mesh of its grading to round-off; what weighs cells as on even spacing
is refused on it by name.
"""
function CartesianGrid(N, x0, x1; periodic = nothing, grading = nothing)
  D     = length(N)
  wraps = periodic === nothing ? fill(false, D) : collect(Bool, periodic)
  length(wraps) == D || error("periodic has ", length(wraps), " entries for ", D, " axes")
  axes  = boxAxes(boxAxisFaces(grading, N, x0, x1, "CartesianGrid"), wraps, BOX_AXIS_PAD)
  mesh, groups = _cartesianBox(N, x0, x1, axes)
  boundarySpacing!((last(g) for g in groups), mesh)
  sides = boxSideNames(D)
  pairs = [(last(groups[2d-1]), last(groups[2d])) for d = 1:D if wraps[d]]
  mesh  = withFields(mesh; periodicImage = periodicImages(mesh, pairs))
  grid  = Domain(withCellMasks(mesh, groups), groups)
  for d = 1:D
    wraps[d] || continue
    setBC!(grid, sides[2d-1], Periodic())
    setBC!(grid, sides[2d],   Periodic())
  end
  return grid
end

# How far past each end a serial box's graded axis reaches: its ghost and the
# cell beyond, which a ghost's outer face reads. A decomposed piece's reaches
# its halo's depth further.
const BOX_AXIS_PAD = 2

# Each axis's face coordinates, or 'nothing' for a uniform one, from a driver's
# 'grading' (see 'CartesianGrid'). A face of a graded axis is
# 'x0 + lambda (x1 - x0)', as a straight edge of a block mesh places it, and
# its two ends are 'x0' and 'x1' exactly.
function boxAxisFaces(grading, N, x0, x1, owner)
  D = length(N)
  grading === nothing && return ntuple(_ -> nothing, D)
  g = grading isa Tuple ? grading : ntuple(_ -> grading, D)
  length(g) == D ||
    error(owner, ": a ", D, "D box takes a grading for each of its axes, and ", length(g),
          " are given.")
  return ntuple(d -> _axisFaces(g[d], N[d], Float64(x0[d]), Float64(x1[d]), owner), D)
end

function _axisFaces(spec, n, a, b, owner)
  spec isa Real && spec == 1 && return nothing
  if spec isa Function
    lambda = [Float64(spec(i / n)) for i = 0 : n]
    abs(lambda[1]) <= 1.0e-12 && abs(lambda[end] - 1) <= 1.0e-12 ||
      error(owner, ": a grading function maps [0, 1] onto itself, and it gives ", lambda[1],
            " at 0 and ", lambda[end], " at 1.")
  else
    grading = axisGrading(spec, owner)
    isUniform(grading) && return nothing
    lambda = gradedDivision(grading, n)
  end
  X = [a + lambda[i + 1] * (b - a) for i = 0 : n]
  X[1], X[end] = a, b
  all(k -> X[k + 1] > X[k], 1 : n) ||
    error(owner, ": a grading must place the faces in increasing order, and this one does ",
          "not between ", a, " and ", b, ".")
  return X
end

# The axes of a box from each axis's face coordinates or 'nothing', reaching
# 'pad' cells past each end.
boxAxes(faces, periodic, pad) =
  ntuple(d -> faces[d] === nothing ? UniformAxis() : GradedAxis(faces[d], Bool(periodic[d]), pad),
         length(faces))

# The mesh of a Cartesian block from cell counts and side lengths, but for its
# masks, and its side groups. The decomposed and blocked grids start from it.
# A graded axis's spacing is not a number, and 'C_dx' holds NaN for it, so that
# a read of it that should have been the axis's shows.
function _cartesianBox(N, x0, x1, axes = ntuple(_ -> UniformAxis(), length(N)))
  if length(x0) != length(x1) error("x0 and x1 should be same length") end
  if length(N) != length(x0) error("N and x0 should be the same length") end
  length(axes) == length(N) || error("a box takes one axis for each of its directions")
  
  dim = length(N)
  svI(v) = convert(SmallVec{dim,Int64}, v)
  svF(v) = convert(SmallVec{dim,Float64}, v)
  
  nGhost       = 1
  nxi          = N[1]           # interior cells
  nxf          = N[1]+1         # faces of interior cells
  nx           = N[1]+2*nGhost  # all cells
  if dim>1 nyi = N[2]          end
  if dim>1 nyf = N[2]+1        end
  if dim>1 ny  = N[2]+2*nGhost end
  if dim>2 nzi = N[3]          end
  if dim>2 nzf = N[3]+1        end
  if dim>2 nz  = N[3]+2*nGhost end
  
  S_N         = svI(N .+ 2*nGhost)
  S_stride    = svI([prod(S_N[1:d-1]) for d=1:dim])
  S_internal  = convert(SmallVec{dim,UnitRange{Int64}},
                        [1+nGhost : N[d]+nGhost for d=1:dim])    # Interior cells
  S_ijkOffset = svI(zeros(Int, dim))     # undecomposed: this grid IS the domain
  S_globalN   = svI(N)
  S_ownedLo   = svI(ones(Int, dim))      # ... so it owns all of it
  S_ownedHi   = svI(N)
  S_x0        = svF(x0)
  S_x1        = svF(x1)
  S_length    = svF(x1 - x0)             # Interior block
  C_dx        = svF([axes[d] isa UniformAxis ? (x1[d] - x0[d]) / N[d] : NaN for d = 1:dim])
  nCells      = prod(S_N)
  nVerts      = prod(S_N)
  if dim == 1
      nFaces           = nxf
      S_nFaces         = [nxf]
      S_nFacesDim      = [[nxf]]
      S_faceSplit      = [nFaces]
      nBoundaryFaces   = 2
  elseif dim == 2
      nFaces           = nxf*nyi + nxi*nyf
      S_nFaces         = [nxf*nyi , nxi*nyf]
      S_nFacesDim      = [[nxf, nyi], [nxi, nyf]]
      S_faceSplit      = [nxf*nyi , nxf*nyi + nxi*nyf]
      nBoundaryFaces   = 2*nyi + 2*nxi
  elseif dim == 3
      nFaces           = nxf*nyi*nzi + nxi*nyf*nzi + nxi*nyi*nzf
      S_nFaces         = [nxf*nyi*nzi , nxi*nyf*nzi , nxi*nyi*nzf]
      S_nFacesDim      = [[nxf, nyi, nzi], [nxi, nyf, nzi], [nxi, nyi, nzf]]
      S_faceSplit      = [nxf*nyi*nzi ,
                          nxf*nyi*nzi + nxi*nyf*nzi ,
                          nxf*nyi*nzi + nxi*nyf*nzi + nxi*nyi*nzf]
      nBoundaryFaces   = 2*nyi*nzi + 2*nxi*nzi + 2*nxi*nyi
  end
  nInternalFaces = nFaces - nBoundaryFaces
  cellType = fill(GHOST, nCells)
  tmp = reshape(cellType, S_N...)
  tmp[S_internal...] .= INTERIOR
  
  # Create boundary groups.
  groups = Dict{Symbol,BoundaryFaces}()
  C_faceNormal  = [[i == j ? 1.0 : 0.0 for j = 1:dim] for i = 1:dim]
  C_faceArea    = prod(C_dx) ./ C_dx
  C_cellVolume  = prod(C_dx)

  # Two groups per dimension. The lower-IJK cell is L and normals point L -> R.
  if dim == 1
    groups[:left ] = BoundaryFaces()
    groups[:right] = BoundaryFaces()
    groups[:left ].nf = 1
    groups[:right].nf = 1
    groups[:left ].bface = [1]
    groups[:right].bface = [nFaces]
    groups[:left ].gcell = [nGhost]
    groups[:right].gcell = [nGhost+nxi+1]
    groups[:left ].bcell = [nGhost+1]
    groups[:right].bcell = [nGhost+nxi]
    groups[:left ].normalDirection = [ 1] # pointing in
    groups[:right].normalDirection = [-1] # pointing out
    
  elseif dim == 2
    groups[:left  ] = BoundaryFaces()
    groups[:right ] = BoundaryFaces()
    groups[:bottom] = BoundaryFaces()
    groups[:top   ] = BoundaryFaces()
    groups[:left  ].nf = nyi
    groups[:right ].nf = nyi
    groups[:bottom].nf = nxi
    groups[:top   ].nf = nxi
    groups[:left  ].bcell = zeros(Int, nyi) ; groups[:left  ].bface = zeros(Int, ny)
    groups[:right ].bcell = zeros(Int, nyi) ; groups[:right ].bface = zeros(Int, ny)
    groups[:bottom].bcell = zeros(Int, nxi) ; groups[:bottom].bface = zeros(Int, nx)
    groups[:top   ].bcell = zeros(Int, nxi) ; groups[:top   ].bface = zeros(Int, nx)
    groups[:left  ].gcell = zeros(Int, nyi) ; groups[:right ].gcell = zeros(Int, nyi)
    groups[:bottom].gcell = zeros(Int, nxi) ; groups[:top   ].gcell = zeros(Int, nxi)
    groups[:left  ].normalDirection = zeros(Int, nyi)
    groups[:right ].normalDirection = zeros(Int, nyi)
    groups[:bottom].normalDirection = zeros(Int, nxi)
    groups[:top   ].normalDirection = zeros(Int, nxi)
    
    # Left x-normal faces.
    i = 1
    for j = 1 : nyi
      f  = indexOfIJK( [nxf,nyi] , [i,j] )
      groups[:left].bface[j] = f
      groups[:left].gcell[j] = indexOfIJK( [nx,ny] , [i + nGhost-1 , j + nGhost] )
      groups[:left].bcell[j] = indexOfIJK( [nx,ny] , [i + nGhost   , j + nGhost] )
      groups[:left].normalDirection[j] = 1 # in
    end
    # Right x-normal faces.
    i = nxf
    for j = 1 : nyi
      f  = indexOfIJK( [nxf,nyi] , [i,j] )
      groups[:right].bface[j] = f
      groups[:right].gcell[j] = indexOfIJK( [nx,ny] , [i + nGhost   , j + nGhost] )
      groups[:right].bcell[j] = indexOfIJK( [nx,ny] , [i + nGhost-1 , j + nGhost] )
      groups[:right].normalDirection[j] = -1 # out
    end
    # Bottom y-normal faces.
    j = 1
    for i = 1 : nxi
      f  = indexOfIJK( [nxi,nyf] , [i,j] ) + nxf*nyi
      groups[:bottom].bface[i] = f
      groups[:bottom].gcell[i] = indexOfIJK( [nx,ny] , [i + nGhost , j + nGhost-1] )
      groups[:bottom].bcell[i] = indexOfIJK( [nx,ny] , [i + nGhost , j + nGhost  ] )
      groups[:bottom].normalDirection[i] = 1 # in
    end
    # Top y-normal faces.
    j = nyf
    for i = 1 : nxi
      f  = indexOfIJK( [nxi,nyf] , [i,j] ) + nxf*nyi
      groups[:top].bface[i] = f
      groups[:top].gcell[i] = indexOfIJK( [nx,ny] , [i + nGhost , j + nGhost  ] )
      groups[:top].bcell[i] = indexOfIJK( [nx,ny] , [i + nGhost , j + nGhost-1] )
      groups[:top].normalDirection[i] = -1 # out
    end
  
  elseif dim == 3
  groups[:left  ] = BoundaryFaces()
  groups[:right ] = BoundaryFaces()
  groups[:bottom] = BoundaryFaces()
  groups[:top   ] = BoundaryFaces()
  groups[:front ] = BoundaryFaces()
  groups[:back  ] = BoundaryFaces()
  groups[:left  ].nf = nyi * nzi
  groups[:right ].nf = nyi * nzi
  groups[:bottom].nf = nxi * nzi
  groups[:top   ].nf = nxi * nzi
  groups[:front ].nf = nxi * nyi
  groups[:back  ].nf = nxi * nyi

  for group in values(groups)
    group.bcell = zeros(Int, group.nf)
    group.gcell = zeros(Int, group.nf)
    group.bface = zeros(Int, group.nf)
    group.normalDirection = zeros(Int, group.nf)
  end

  # Left: x-min
  i = 1
  ib = 0
  for k = 1:nzi
    for j = 1:nyi
      ib += 1
      f = indexOfIJK([nxf, nyi, nzi], [i, j, k])
      groups[:left].bface[ib] = f
      groups[:left].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost - 1, j + nGhost, k + nGhost])
      groups[:left].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost,     j + nGhost, k + nGhost])
      groups[:left].normalDirection[ib] = 1
    end
  end

  # Right: x-max
  i = nxf
  ib = 0
  for k = 1:nzi
    for j = 1:nyi
      ib += 1
      f = indexOfIJK([nxf, nyi, nzi], [i, j, k])
      groups[:right].bface[ib] = f
      groups[:right].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost,     j + nGhost, k + nGhost])
      groups[:right].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost - 1, j + nGhost, k + nGhost])
      groups[:right].normalDirection[ib] = -1
    end
  end

  # Bottom: y-min
  j = 1
  ib = 0
  for k = 1:nzi
    for i = 1:nxi
      ib += 1
      f = indexOfIJK([nxi, nyf, nzi], [i, j, k]) + nxf * nyi * nzi
      groups[:bottom].bface[ib] = f
      groups[:bottom].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost - 1, k + nGhost])
      groups[:bottom].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost,     k + nGhost])
      groups[:bottom].normalDirection[ib] = 1
    end
  end

  # Top: y-max
  j = nyf
  ib = 0
  for k = 1:nzi
    for i = 1:nxi
      ib += 1
      f = indexOfIJK([nxi, nyf, nzi], [i, j, k]) + nxf * nyi * nzi
      groups[:top].bface[ib] = f
      groups[:top].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost,     k + nGhost])
      groups[:top].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost - 1, k + nGhost])
      groups[:top].normalDirection[ib] = -1
    end
  end

  # Front: z-min
  k = 1
  ib = 0
  for j = 1:nyi
    for i = 1:nxi
      ib += 1
      f = indexOfIJK([nxi, nyi, nzf], [i, j, k]) + nxf * nyi * nzi + nxi * nyf * nzi
      groups[:front].bface[ib] = f
      groups[:front].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost, k + nGhost - 1])
      groups[:front].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost, k + nGhost])
      groups[:front].normalDirection[ib] = 1
    end
  end

  # Back: z-max
  k = nzf
  ib = 0
  for j = 1:nyi
    for i = 1:nxi
      ib += 1
      f = indexOfIJK([nxi, nyi, nzf], [i, j, k]) + nxf * nyi * nzi + nxi * nyf * nzi
      groups[:back].bface[ib] = f
      groups[:back].gcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost, k + nGhost])
      groups[:back].bcell[ib] = indexOfIJK([nx, ny, nz], [i + nGhost, j + nGhost, k + nGhost - 1])
      groups[:back].normalDirection[ib] = -1
    end
  end
  
  else
    error("dim should be 1, 2 or 3.")
  end
  
  # Build stencil tables separately, then assign one device-adaptable tuple.
  if dim == 1
    sFace   = [-1, +1][:,:]
    sCorner = [-1, +1][:,:]
    # In 1D, face, corner and wide neighbours coincide.
    sWide   = [-1, +1][:,:]
  elseif dim == 2
    sFace =
      [-1  0 ;
       +1  0 ;
       0  -1 ;
       0  +1 ]
    sCorner =
      [-1 -1 ;
       +1 -1 ;
       -1 +1 ;
       +1 +1 ]
    sWide = vcat(sFace, sCorner)
  else
    sFace =
      [-1  0  0 ;
       +1  0  0 ;
        0 -1  0 ;
        0 +1  0 ;
        0  0 -1 ;
        0  0 +1 ]
    sCorner =
      [-1 -1 -1 ;
       +1 -1 -1 ;
       -1 +1 -1 ;
       +1 +1 -1 ;
       -1 -1 +1 ;
       +1 -1 +1 ;
       -1 +1 +1 ;
       +1 +1 +1 ]
    sWide = vcat(sFace, sCorner)
  end
  S_stencils = (sFace, sCorner, sWide)

  boxAxes = Tuple(axes)
  mesh = CartesianMeshH{dim,typeof(boxAxes)}(; dim, nCells, nFaces, nVerts, cellType,
                             hasBoundary = fill(false, nCells),
                             needsGradient = fill(false, nCells),
                             periodicImage = zeros(Int, nCells),
                             nBoundaryFaces, nInternalFaces,
                             nBoundaryGroups = 2*dim, nStencils = 3,
                             S_nGhost = nGhost, S_N, S_stride, S_internal,
                             S_ijkOffset, S_globalN, S_ownedLo, S_ownedHi,
                             S_nFaces, S_nFacesDim, S_faceSplit, S_stencils,
                             S_length, S_x0, S_x1, C_dx, C_faceArea, C_faceNormal,
                             C_cellVolume, patches = emptyPatches(), halo = emptyHalo(),
                             axes = boxAxes)
  return mesh, [name => groups[name] for name in boxSideNames(dim)]
end

# Each boundary face's spacing normal to its side, the distance across it to
# its ghost's centre, from the mesh the faces belong to, once its place in the
# domain is set.
function boundarySpacing!(groups, mesh::CartesianMesh)
  for group in groups
    group.dx = Float64[faceDistance(mesh, group.bface[i]) for i = 1 : group.nf]
  end
  return
end

# Cartesian grid with blocked cells.

"""
    pictureToGrid(file)

Read a PNG into the markers of a blocked box, once PNGFiles.jl is loaded
(`using PNGFiles`). Each pixel's channels are thresholded at a half into eight
colours: black is the domain, and every other colour a marker, a boundary group
named by the colour. It returns `pic.N`, the pixels along each axis, and
`pic.markers2D`, the markers, for `CartesianGridBlocked(pic.N, x0, x1, pic.markers2D)`.
The domain may not touch the image's edge.
"""
pictureToGrid(args...) =
  error("pictureToGrid needs PNGFiles.jl; load it with `using PNGFiles` first.")

"""
    CartesianGridBlocked(N, x0, x1, markers)
    CartesianGridBlocked(N, x0, x1, geom; names = :body)

A 2D box of `N` cells from `x0` to `x1` with cells taken out. With a `Symbol`
array of the box's shape, `:none` keeps a cell and any other marker blocks it,
the faces between it and the domain joining the boundary group of that name.
With an implicit geometry, a cell is blocked when its centroid is in the solid,
and `names` maps the geometry's tags to the groups.

The blocked cells replace the box's sides as its boundary, so they must enclose
the domain: a kept cell on the box's edge is refused. It returns `(grid,
markerIntegers)`, the second the markers as integers, for plotting. The output
writes the kept cells only.
"""
function CartesianGridBlocked(N, x0, x1, markers2D::AbstractArray{Symbol,2})
  # Cartesian grid with blocked cells.
  #
  # markers2D[i,j,...] has the same shape as the physical Cartesian block:
  #   :none  -> cell stays active
  #   marker -> cell is blocked and marker names the new BoundaryGroup

  box, _ = _cartesianBox(N, x0, x1)
  return _blockedGrid(box, markers2D)
end

# The grid of the box 'box' with the marked cells blocked, and the markers as
# integers for plotting. A blocked cell is a ghost, and the faces between it and
# the fluid join the group its marker names; those groups replace the sides. The
# box is a mesh, so the implicit-geometry path can classify it first.
function _blockedGrid(box::CartesianMesh, markers2D::AbstractArray{Symbol,2})
  groups = Dict{Symbol,BoundaryFaces}()

  Nint = Tuple(box.S_N .- 2 * box.S_nGhost)
  
  if size(markers2D) != Nint
    error("marker array size $(size(markers2D)) does not match grid interior size $Nint")
  end
  if any(==(:none), markers2D[1, :])   || any(==(:none), markers2D[end, :]) ||
     any(==(:none), markers2D[:, 1])   || any(==(:none), markers2D[:, end])
    error("CartesianGridBlocked: interior cells found touching the outer domain edge. markers2D invalid.")
  end
  
  # Flatten the marker array.
  markers  = fill(:none, box.nCells)
  cellType = copy(box.cellType)
  for I in CartesianIndices(markers2D)
    m = markers2D[I]

    if m == :none
      continue
    end

    ijk = SmallVec(d -> I[d] + box.S_nGhost, Val(2))
    c = indexOfIJK(box.S_N, ijk)

    cellType[c] = GHOST
    markers[c] = m
  end
  grid = withFields(box; cellType = cellType)
  
  # Find all marker names.
  marker_list = unique(markers)
  marker_list = filter( !=(:none) , marker_list )
  
  # Create the marked boundary groups.
  for marker in marker_list
    groups[marker] = BoundaryFaces()
  end

  # Add each new boundary face to its group.
  for f in 1:grid.nFaces
    cL = LCell(grid, f)
    cR = RCell(grid, f)

    markerL = markers[cL]
    markerR = markers[cR]

    activeL = isNotGhost(grid, cL)
    activeR = isNotGhost(grid, cR)

    if activeL && markerR != :none
      # Blocked cell on R; the normal points out of the domain.
      group = groups[markerR]
      group.nf += 1
      push!(group.bcell, cL)
      push!(group.gcell, cR)
      push!(group.bface, f)
      push!(group.normalDirection, -1)
      push!(group.dx, faceDistance(grid, f))

    elseif activeR && markerL != :none
      # Blocked cell on L; the normal points into the domain.
      group = groups[markerL]
      group.nf += 1
      push!(group.bcell, cR)
      push!(group.gcell, cL)
      push!(group.bface, f)
      push!(group.normalDirection, 1)
      push!(group.dx, faceDistance(grid, f))

    end
  end
  
  groupList = [m => groups[m] for m in marker_list]

  # Convert markers to integers for plotting.
  mrkIntegers = Int.( indexin(markers, unique(markers)) )

  return (Domain(withCellMasks(grid, groupList), groupList), mrkIntegers)
end

function cellCentroids(grid::CartesianGrid)
  # Centroids of all cells in the block.
  cent = zeros(grid.nCells, grid.dim)
  for cell = 1 : grid.nCells
    cent[cell,:] .= cellCentroid(grid, cell)
  end
  return cent
end

@inline gridShape(grid::CartesianGridView) = grid.S_N

@inline periodicImage(grid::CartesianGridView, c) = grid.periodicImage[c]

# Global interior-index box owned by this rank, used to tile output exactly once.
@inline ownedBox(grid::CartesianGrid) = (grid.S_ownedLo, grid.S_ownedHi)

@inline function cellOfGlobalIJK(grid::CartesianGrid{D}, gijk) where {D}
  # Inverse of the offset used by cellCentroid.
  ijk = SmallVec(d -> gijk[d] - grid.S_ijkOffset[d] + grid.S_nGhost, Val(D))
  return indexOfIJK(gridShape(grid), ijk)
end

# Ordering key in the grid's local index space.
@inline function mortonId(grid::CartesianGrid{D}, c::Integer) where {D}
  N   = gridShape(grid)
  ijk = ijkOfIndex(N, c)
  return mortonEncode(SmallVec(d -> ijk[d] - 1, Val(D)), mortonBits(maximum(N)))
end

# Identity in the global interior, excluding the ghost ring. The same physical
# cell has the same id on every rank; ghosts use -1.
#
# S_x0 and S_x1 store the global domain box on every decomposed piece.
@inline domainBox(grid::CartesianGrid) = (grid.S_x0, grid.S_x1)

@inline function domainCellId(grid::CartesianGrid{D}, c::Integer) where {D}
  isGhost(grid, c) && return Int64(-1)
  ijk = ijkOfIndex(gridShape(grid), c)
  nG  = grid.S_nGhost
  # Wrap periodic images so halo cells and their owners share an id.
  g = SmallVec(d -> mod(ijk[d] - 1 - nG + grid.S_ijkOffset[d], grid.S_globalN[d]), Val(D))
  return mortonEncode(g, mortonBits(maximum(grid.S_globalN)))
end

# A box whose axes are all uniform, the box as it always was: its geometry is
# its spacing's arithmetic, and the methods for it are the more specific. The
# methods for any box read each axis's geometry, which a graded axis holds.
const UniformBox{D} = CartesianMesh{D,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:UniformAxes}

# A cell's and a face's global index along each axis; a face's along its
# normal is that of the cell above it.
@inline boxCellIJK(grid::CartesianGridView, cell) =
  ijkOfIndex(gridShape(grid), cell) - grid.S_nGhost + grid.S_ijkOffset

@inline function boxFaceIJK(grid::CartesianGridView, face)
  d      = faceDirection(grid, face)
  offset = d == 1 ? 0 : pick(grid.S_faceSplit, d - 1)
  return d, ijkOfIndex(pick(grid.S_nFacesDim, d), face - offset) + grid.S_ijkOffset
end

# The distances from the centre of the cell 'c' to those of its two neighbours
# along the axis 'd', below and above.
@inline function boxSpacings(grid::CartesianGridView, c, d)
  return atAxis((ax, h, I) -> (axisSpacing(ax, h, I), axisSpacing(ax, h, I + 1)), d,
                grid.axes, Tuple(grid.C_dx), Tuple(boxCellIJK(grid, c)))
end

# The area of a cell's or face's section normal to the axis 'd'.
@inline boxCrossArea(grid::CartesianGridView{D}, IJK, d) where {D} =
  prod(map((ax, h, I, k) -> k == d ? 1.0 : axisWidth(ax, h, I), grid.axes, Tuple(grid.C_dx),
           Tuple(IJK), ntuple(identity, Val(D))))

@inline function cellCentroid(grid::UniformBox{D}, cell::Int) where {D}
  IJK    = ijkOfIndex(gridShape(grid), cell) - grid.S_nGhost + grid.S_ijkOffset
  x0, dx = grid.S_x0, grid.C_dx
  return SmallVec(k -> x0[k] + (IJK[k] - 0.5) * dx[k], Val(D))
end

@inline cellCentroid(grid::CartesianGridView, cell::Int) =
  SmallVec(map(axisCentre, grid.axes, Tuple(grid.S_x0), Tuple(grid.C_dx),
               Tuple(boxCellIJK(grid, cell))))

@inline function faceCentroid(grid::CartesianGridView{D}, face::Int) where {D}
  1 <= face <= grid.nFaces || error("face index out of range")
  d, IJK = boxFaceIJK(grid, face)
  return SmallVec(map((ax, x0, h, I, k) -> k == d ? axisLowFace(ax, x0, h, I) : axisCentre(ax, x0, h, I),
                      grid.axes, Tuple(grid.S_x0), Tuple(grid.C_dx), Tuple(IJK),
                      ntuple(identity, Val(D))))
end

@inline function faceCentroid(grid::UniformBox{D}, face::Int) where {D}
  1 <= face <= grid.nFaces || error("face index out of range")

  d      = faceDirection(grid, face)
  offset = d == 1 ? 0 : pick(grid.S_faceSplit, d - 1)
  IJK    = ijkOfIndex(pick(grid.S_nFacesDim, d), face - offset) + grid.S_ijkOffset

  # Cell centre shifted half a cell back along the face normal.
  x0, dx = grid.S_x0, grid.C_dx
  dxd    = pick(dx, d)
  return SmallVec(Val(D)) do k
    c = x0[k] + (IJK[k] - 0.5) * dx[k]
    return k == d ? c - 0.5 * dxd : c
  end
end

@inline nCellFaces(grid::CartesianGridView{D}, cell::Int) where {D} = 2*D

@inline function cellFace(grid::CartesianGridView{D}, cell::Int, i::Int) where {D}
  # The i:th cell face as (face index, sign). Faces 2d-1 and 2d are the low and
  # high sides in direction d. Ghost cells return -1 when the face lies outside.
  d      = (i + 1) >> 1
  isHigh = iseven(i)

  ijk  = ijkOfIndex(gridShape(grid), cell) - grid.S_nGhost      # interior index
  fdim = pick(grid.S_nFacesDim, d)
  fijk = SmallVec(k -> (k == d && isHigh) ? ijk[k] + 1 : ijk[k], Val(D))

  offset = d == 1 ? 0 : pick(grid.S_faceSplit, d - 1)
  return indexOfIJK(fdim, fijk) + offset, isHigh ? -1 : 1
end # cellFace

@inline nCellVerts(grid::CartesianGridView{D}, cell::Int) where {D} = 2^D

@inline function vertexOffset(d::Int, i::Int)
  # Corner bit of vertex i in direction d. Direction one is inverted to match
  # the ordering returned by cellVertexes.
  bit = (i - 1) >> (d - 1) & 1
  return d == 1 ? 1 - bit : bit
end

@inline function cellVertex(grid::UniformBox{D}, cell::Int, i::Int) where {D}
  # Return one vertex as a SmallVec without building the full vertex matrix.
  IJK    = ijkOfIndex(gridShape(grid), cell) - grid.S_nGhost + grid.S_ijkOffset
  x0, dx = grid.S_x0, grid.C_dx
  return SmallVec(d -> x0[d] + (IJK[d] - vertexOffset(d, i)) * dx[d], Val(D))
end

@inline cellVertex(grid::CartesianGridView{D}, cell::Int, i::Int) where {D} =
  SmallVec(map((ax, x0, h, I, d) -> axisVertex(ax, x0, h, I, vertexOffset(d, i)),
               grid.axes, Tuple(grid.S_x0), Tuple(grid.C_dx), Tuple(boxCellIJK(grid, cell)),
               ntuple(identity, Val(D))))

# Return one row per vertex. Prefer nCellVerts/cellVertex in allocation-free loops.
function cellVertexes(grid::CartesianGrid, cell)
  verts = zeros(2^grid.dim, grid.dim)
  for i = 1 : 2^grid.dim
    verts[i,:] .= cellVertex(grid, cell, i)
  end
  return verts
end

function deltaX!(grid::UniformBox, dx, ::ExecutionBackend = SerialExec())
  # One spacing for the whole mesh: a broadcast, and a device does that with a
  # kernel of its own.
  dx .= minimum(grid.C_dx)
  return
end

# A cell's narrowest width.
function deltaX!(grid::CartesianGridView, dx, exec::ExecutionBackend = SerialExec())
  forEachCell(exec, 1:grid.nCells) do c
    dx[c] = minimum(map(axisWidth, grid.axes, Tuple(grid.C_dx), Tuple(boxCellIJK(grid, c))))
  end
  return
end

@inline function faceNormal(grid::CartesianGridView, face)
  # Vector from the left cell centre to the right cell centre.
  
  if face < 1 || face > grid.nFaces
    # Literal, because this accessor runs inside a kernel and interpolating the
    # index would allocate. See the note on kernel-admissible messages.
    error("faceNormal: face index out of range")
  end
  return pick(grid.C_faceNormal, faceDirection(grid, face))

end

# The i:th cell face as (neighbour, area, centroid distance). This supplies a
# face-based operator without a separate face lookup.
@inline function cellFaceGeom(grid::UniformBox{D}, c::Int, i::Int) where {D}
  d   = (i + 1) >> 1
  s   = pick(grid.S_stride, d)
  nbr = isodd(i) ? c - s : c + s
  return nbr, pick(grid.C_faceArea, d), pick(grid.C_dx, d)
end

@inline function cellFaceGeom(grid::CartesianGridView, c::Int, i::Int)
  d    = (i + 1) >> 1
  s    = pick(grid.S_stride, d)
  nbr  = isodd(i) ? c - s : c + s
  IJK  = boxCellIJK(grid, c)
  up   = isodd(i) ? 0 : 1
  dist = atAxis((ax, h, I) -> axisSpacing(ax, h, I + up), d, grid.axes, Tuple(grid.C_dx),
                Tuple(IJK))
  return nbr, boxCrossArea(grid, IJK, d), dist
end

@inline function faceDirection(grid::CartesianGridView{D}, face::Int) where {D}
  # Coordinate axis of the face normal. Faces are numbered one direction after
  # another, so it is one more than the number of direction blocks that end
  # before the face; counted rather than searched, since a search reads the
  # split points at a run-time index (see 'pick').
  split = grid.S_faceSplit
  return 1 + count(ntuple(k -> k < D && split[k] < face, Val(D)))
end

# Face side lengths, with zero in the normal direction.
@inline function faceExtent(grid::UniformBox{D}, face::Int) where {D}
  d  = faceDirection(grid, face)
  dx = grid.C_dx
  return SmallVec(k -> k == d ? 0.0 : dx[k], Val(D))
end

@inline function faceExtent(grid::CartesianGridView{D}, face::Int) where {D}
  d, IJK = boxFaceIJK(grid, face)
  return SmallVec(map((ax, h, I, k) -> k == d ? 0.0 : axisWidth(ax, h, I), grid.axes,
                      Tuple(grid.C_dx), Tuple(IJK), ntuple(identity, Val(D))))
end

# Distance between the two cell centres separated by a face. A ghost's centre
# is its cell's mirror, so across a wall it is the cell's width.
@inline faceDistance(grid::UniformBox, face::Int) =
  pick(grid.C_dx, faceDirection(grid, face))

@inline function faceDistance(grid::CartesianGridView, face::Int)
  d, IJK = boxFaceIJK(grid, face)
  return atAxis(axisSpacing, d, grid.axes, Tuple(grid.C_dx), Tuple(IJK))
end

@inline function faceArea(grid::UniformBox{D}, face::Int) where {D}
  1 <= face <= grid.nFaces || error("face index out of range")

  if D == 1
    return 1.0
  end

  return pick(grid.C_faceArea, faceDirection(grid, face))
end

@inline function faceArea(grid::CartesianGridView{D}, face::Int) where {D}
  1 <= face <= grid.nFaces || error("face index out of range")
  D == 1 && return 1.0
  d, IJK = boxFaceIJK(grid, face)
  return boxCrossArea(grid, IJK, d)
end

@inline function cellVolume(grid::UniformBox, cell::Int)
  return grid.C_cellVolume
end

@inline cellVolume(grid::CartesianGridView, cell::Int) =
  prod(map(axisWidth, grid.axes, Tuple(grid.C_dx), Tuple(boxCellIJK(grid, cell))))

# A box cell's second moments: w_d^2/12 along each axis, nothing across.
@inline function cellSecondMoment(grid::CartesianGridView{D}, cell::Int) where {D}
  w = SmallVec(map(axisWidth, grid.axes, Tuple(grid.C_dx), Tuple(boxCellIJK(grid, cell))))
  return SmallVec(k -> k <= D ? w[k] * w[k] / 12 : 0.0, Val(momentEntries(Val(D))))
end

# A box face's second moments: w_d^2/12 along each axis it spans, nothing
# across.
@inline function faceSecondMoment(grid::CartesianGridView{D}, face::Int) where {D}
  e = faceExtent(grid, face)
  return SmallVec(k -> k <= D ? e[k] * e[k] / 12 : 0.0, Val(momentEntries(Val(D))))
end


@inline function RCell(grid::CartesianGridView{1}, face::Int)
  return face + grid.S_nGhost
end # RCell

@inline function RCell(grid::CartesianGridView{2}, face::Int)
  nxf = grid.S_nFacesDim[1][1]
  nyf = grid.S_nFacesDim[2][2]

  nxi = grid.S_nFacesDim[2][1]
  nyi = grid.S_nFacesDim[1][2]

  nx = grid.S_N[1]
  ng = grid.S_nGhost

  if face <= grid.S_faceSplit[1]
    # x-normal face indexed by (i, j) in (nxf, nyi).
    f = face

    i = mod(f - 1, nxf) + 1
    j = div(f - i, nxf) + 1

    # The right cell is on the same i-side of the face.
    ci = i + ng
    cj = j + ng

    return ci + (cj - 1) * nx
  else
    # y-normal face and its local index within that block.
    f = face - grid.S_faceSplit[1]

    i = mod(f - 1, nxi) + 1
    j = div(f - i, nxi) + 1

    # The right cell is on the same j-side of the face.
    ci = i + ng
    cj = j + ng

    return ci + (cj - 1) * nx
  end
end # RCell

@inline function RCell(grid::CartesianGridView{3}, face::Int)
  nx = grid.S_N[1]
  ny = grid.S_N[2]
  ng = grid.S_nGhost

  split1 = grid.S_faceSplit[1]
  split2 = grid.S_faceSplit[2]

  if face <= split1
    # x-normal faces with dimensions nxf, nyi, nzi.
    n1 = grid.S_nFacesDim[1][1]
    n2 = grid.S_nFacesDim[1][2]

    f = face

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i + ng
    cj = j + ng
    ck = k + ng

  elseif face <= split2
    # y-normal faces with dimensions nxi, nyf, nzi.
    n1 = grid.S_nFacesDim[2][1]
    n2 = grid.S_nFacesDim[2][2]

    f = face - split1

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i + ng
    cj = j + ng
    ck = k + ng

  else
    # z-normal faces with dimensions nxi, nyi, nzf.
    n1 = grid.S_nFacesDim[3][1]
    n2 = grid.S_nFacesDim[3][2]

    f = face - split2

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i + ng
    cj = j + ng
    ck = k + ng
  end

  return ci + (cj - 1) * nx + (ck - 1) * nx * ny
end # RCell

@inline function LCell(grid::CartesianGridView{1}, face::Int)
  return face - 1 + grid.S_nGhost
end # LCell

@inline function LCell(grid::CartesianGridView{2}, face::Int)
  nxf = grid.S_nFacesDim[1][1]
  nyf = grid.S_nFacesDim[2][2]

  nxi = grid.S_nFacesDim[2][1]
  nyi = grid.S_nFacesDim[1][2]

  nx = grid.S_N[1]
  ng = grid.S_nGhost

  if face <= grid.S_faceSplit[1]
    # x-normal face indexed by (i, j) in (nxf, nyi).
    f = face

    i = mod(f - 1, nxf) + 1
    j = div(f - i, nxf) + 1

    # The left cell is one cell lower in x.
    ci = i - 1 + ng
    cj = j     + ng

    return ci + (cj - 1) * nx
  else
    # y-normal face and its local index within that block.
    f = face - grid.S_faceSplit[1]

    i = mod(f - 1, nxi) + 1
    j = div(f - i, nxi) + 1

    # The left cell is one cell lower in y.
    ci = i     + ng
    cj = j - 1 + ng

    return ci + (cj - 1) * nx
  end
end # LCell

@inline function LCell(grid::CartesianGridView{3}, face::Int)
  nx = grid.S_N[1]
  ny = grid.S_N[2]
  ng = grid.S_nGhost

  split1 = grid.S_faceSplit[1]
  split2 = grid.S_faceSplit[2]

  if face <= split1
    # x-normal faces with dimensions nxf, nyi, nzi.
    n1 = grid.S_nFacesDim[1][1]
    n2 = grid.S_nFacesDim[1][2]

    f = face

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i - 1 + ng
    cj = j     + ng
    ck = k     + ng

  elseif face <= split2
    # y-normal faces with dimensions nxi, nyf, nzi.
    n1 = grid.S_nFacesDim[2][1]
    n2 = grid.S_nFacesDim[2][2]

    f = face - split1

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i     + ng
    cj = j - 1 + ng
    ck = k     + ng

  else
    # z-normal faces with dimensions nxi, nyi, nzf.
    n1 = grid.S_nFacesDim[3][1]
    n2 = grid.S_nFacesDim[3][2]

    f = face - split2

    i = mod(f - 1, n1) + 1
    q = div(f - i, n1)
    j = mod(q, n2) + 1
    k = div(q - (j - 1), n2) + 1

    ci = i     + ng
    cj = j     + ng
    ck = k - 1 + ng
  end

  return ci + (cj - 1) * nx + (ck - 1) * nx * ny
end # LCell


# Stencil size as a compile-time Val. It must match the constructor's offsets.
@inline stencilSize(::Val{1}, ::StencilKind)      = Val(2)
@inline stencilSize(::Val{2}, ::FaceNeighbours)   = Val(4)
@inline stencilSize(::Val{2}, ::CornerNeighbours) = Val(4)
@inline stencilSize(::Val{2}, ::WideNeighbours)   = Val(8)
@inline stencilSize(::Val{3}, ::FaceNeighbours)   = Val(6)
@inline stencilSize(::Val{3}, ::CornerNeighbours) = Val(8)
@inline stencilSize(::Val{3}, ::WideNeighbours)   = Val(14)

@inline function stencil(grid::CartesianGridView{D}, cell::Int, kind::StencilKind) where {D}
  # Recompute the stencil as a stack-allocated SmallVec.
  N       = gridShape(grid)
  stride  = grid.S_stride
  ijk     = ijkOfIndex(N, cell)
  offsets = grid.S_stencils[stencilIndex(kind)]

  # Use a one-expression lambda to keep this allocation-free.
  return SmallVec(i -> stencilNeighbour(N, stride, cell, ijk, offsets, i),
                  stencilSize(Val(D), kind))
end # stencil

@inline function stencilNeighbour(N::SmallVec{D}, stride, cell::Int, ijk, offsets, i::Int) where {D}
  # Accumulate the neighbour's linear index directly from the stencil offset.
  delta = 0
  for d = 1 : D
    j = ijk[d] + offsets[i, d]
    # Literal for 'faceNormal''s reason: 'grad' reads this per stencil entry.
    1 <= j <= N[d] || error("a Cartesian stencil reaches outside the grid")
    delta += offsets[i, d] * stride[d]
  end
  return cell + delta
end # stencilNeighbour

function stencil!(stenc, grid::CartesianGridView{D}, cell, kind::StencilKind) where {D}
  # Fill a caller-supplied stencil buffer and return the number of entries.
  N       = gridShape(grid)
  stride  = grid.S_stride
  offsets = grid.S_stencils[stencilIndex(kind)]
  n       = size(offsets, 1)
  ijk     = ijkOfIndex(N, cell)

  for i = 1 : n
    stenc[i] = stencilNeighbour(N, stride, cell, ijk, offsets, i)
  end
  return n
end # stencil!

function maxStencilSize(grid::CartesianGrid, kind::StencilKind)
  return size(grid.S_stencils[stencilIndex(kind)], 1)
end

# Every face is axis-aligned, so its frame is a component swap.
@inline faceFrame(grid::CartesianGridView, f::Int) = AxisFrame(faceDirection(grid, f))

# A periodic pairing is a property of the mesh: each ghost of either group is
# the image of the cell across the domain, which is what makes it a real state
# (hasRealState) and not a physical boundary (boundaryCellMask). So the builder
# records it, from the paired sides' faces.
function periodicImages(mesh::CartesianMesh, pairs)
  image = copy(mesh.periodicImage)
  for (a, b) in pairs, (group, target) in ((a, b), (b, a))
    group.nf == target.nf ||
      error("Periodic boundary mismatch: ", group.nf, " faces against ", target.nf, ".")
    for ib = 1:group.nf
      image[group.gcell[ib]] = target.bcell[ib]
    end
  end
  return image
end
