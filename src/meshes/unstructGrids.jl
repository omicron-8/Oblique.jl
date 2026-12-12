
# Unstructured cell layout: [owned | halo | ghost]. An undecomposed grid has no
# halo block. Face layout: [interior | outer]. Every outer face has a ghost.
# Face normals always point from L to R.
# On boundaries, normalDirection indicates if faceNormal points in (1) or out (-1).
# All faces in a boundary group must share the same normalDirection.

# The mesh, which is what a loop reads. Immutable, with its containers as type
# parameters, so the same mesh over a device's storage substitutes with no
# accessor rewritten; an edit builds a new one.
@kwdef struct UnstructMesh{D,TC,TB,TI,TF,TM,TL,TP,TH} <: FaceBasedMesh{D}
  dim               :: Int64 = D
  nCells            :: Int64        # total cells = interior + ghost (ghost appended last)
  nInteriorCells    :: Int64
  nFaces            :: Int64
  nComputedFaces    :: Int64        # faces with an owned cell, numbered first
  nVerts            :: Int64
  cellType          :: TC           # INTERIOR / HALO / GHOST

  nBoundaryCells    :: Int64
  nBoundaryFaces    :: Int64
  nInternalFaces    :: Int64
  nBoundaryGroups   :: Int64 = 4
  nStencils         :: Int64 = 3   # stored stencil kinds; see STENCIL_KINDS in grid.jl

  RCell             :: TI
  LCell             :: TI

  # Variable-length connectivity stored as CSR tuples indexed by stencilIndex.
  stencil           :: NTuple{3,TL}               # (stencil_i)(cell_i)
  cellVerts         :: TL                         # (cell_i)
  cellFaces         :: TL                         # (cell_i)
  faceVerts         :: TL                         # (face_i), in 3D their normal L -> R

  vertCoord         :: TM                         # (vert_i, dim)
  faceArea          :: TF                         # (face_i)
  faceNormal        :: TM                         # (face_i, dim)  always points L -> R
  faceCentroid      :: TM                         # (face_i, dim)
  cellVolume        :: TF                         # (cell_i)
  cellCentroid      :: TM                         # (cell_i, dim)

  hasBoundary       :: TB   # touches a physical boundary face (see grid.jl)
  needsGradient     :: TB   # a per-cell gradient is read here (grid.jl)

  # Global cell identity, or -1 for ghosts. Store it because decomposition
  # renumbers local cells.
  domainCell        :: TI

  patches           :: TP = emptyPatches()   # see grid.jl
  halo              :: TH = emptyHalo()      # see parallel.jl
end

const UnstructGridView = UnstructMesh
launchConverted!(UnstructMesh)

# The host spelling, which every builder produces.
const UnstructMeshH{D} = UnstructMesh{D,Vector{CellType},Vector{Bool},Vector{Int64},
                                      Vector{Float64},Matrix{Float64},CSRListH,
                                      BoundaryPatchesH,HaloListsH}

const UnstructGrid{D} = Domain{D,<:UnstructMesh{D}}

"""
    UnstructGrid(points, faces, owner, neighbour, patches; periodic = [], haloDepth = 2,
                 area = nothing, cellOrder = GivenOrder())

The builder of every unstructured mesh, 1D, 2D or 3D. It takes the points, one
row each; the faces, a `CSRList` of each face's points; every face's `owner`
cell and every internal face's `neighbour`, the internal faces first; and the
boundary `patches`, `name => faceRange` pairs tiling the boundary faces in
order, each becoming a boundary group.

In 3D a face's points run so that its normal points out of its owner, by the
right-hand rule. In 2D a face is an edge of two points in either order, and in
1D a single point. Every boundary face gets a ghost, its L cell, and its normal
points into the domain. A 2D cell is a polygon, a 3D cell a polyhedron whose
geometry is computed as OpenFOAM computes it. The stencils come from the
connectivity: the cells across a cell's faces, the cells sharing a point with
it, and both.

A 1D mesh is a duct, `area` its cross-section as a function of position.
`periodic = [(:a, :b) => t]` pairs two patches, the `i`-th face of `b` the
`i`-th face of `a` moved by the translation `t`; the grid is then the
periodic mesh's one-rank piece, reaching across each pair through a halo
`haloDepth` deep, the paired groups empty and saying `Periodic()`.

`cellOrder` renumbers the cells and the internal faces once the mesh is built:
`MortonOrder()` along a curve through their centroids, `ReverseCuthillMcKee()`
by their faces. Each cell keeps its geometry and its lists of faces and
neighbours in their order bit for bit, and `domainCellId` its given number.
"""
function UnstructGrid(points::AbstractMatrix, faces::CSRList, owner::AbstractVector,
                      neighbour::AbstractVector, patches::AbstractVector{<:Pair};
                      periodic::AbstractVector{<:Pair} = Pair[], haloDepth::Integer = 2,
                      area = nothing, cellOrder::CellOrdering = GivenOrder())
  D = size(points, 2)
  D in (1, 2, 3) ||
    error("UnstructGrid: the points have ", D, " coordinates; a mesh is 1D, 2D or 3D.")
  area === nothing || D == 1 ||
    error("UnstructGrid: a cross-section is a 1D mesh's, whose faces have no extent of ",
          "their own; a ", D, "D mesh's face areas come from its points.")
  isempty(periodic) || D > 1 ||
    error("UnstructGrid: a 1D mesh has no periodic pairing.")
  nFaces, nInternal = length(faces), length(neighbour)
  length(owner) == nFaces ||
    error("UnstructGrid: ", length(owner), " owners for ", nFaces, " faces.")
  nInterior = max(maximum(owner; init = 0), maximum(neighbour; init = 0))
  nBoundary = nFaces - nInternal
  nCells    = nInterior + nBoundary
  next = nInternal + 1
  for (name, range) in patches
    first(range) == next ||
      error("UnstructGrid: patch '", name, "' starts at face ", first(range), " where ", next,
            " is next; the patches tile the boundary faces in order.")
    next = last(range) + 1
  end
  next == nFaces + 1 ||
    error("UnstructGrid: the patches cover faces up to ", next - 1, " of ", nFaces, ".")
  for f = 1 : nFaces
    n = nEntries(faces, f)
    (D == 1 ? n == 1 : D == 2 ? n == 2 : n >= 3) ||
      error("UnstructGrid: face ", f, " has ", n, " points; a ", D, "D face has ",
            D == 1 ? "one" : D == 2 ? "two" : "at least three", ".")
  end
  pts = Matrix{Float64}(points)

  L, R = Vector{Int64}(undef, nFaces), Vector{Int64}(undef, nFaces)
  for f = 1 : nFaces
    L[f], R[f] = f <= nInternal ? (owner[f], neighbour[f]) : (nInterior + f - nInternal, owner[f])
  end
  cellFaces = [Int[] for _ = 1:nCells]
  for f = 1 : nFaces
    push!(cellFaces[L[f]], f)
    push!(cellFaces[R[f]], f)
  end

  # A 2D cell's polygon, its area and centroid, and which way it turns.
  cellVolume   = zeros(Float64, nCells)
  cellCentroid = zeros(Float64, nCells, D)
  cellVerts    = [Int[] for _ = 1:nCells]
  anticlockwise = trues(nInterior)
  if D == 2
    for c = 1 : nInterior
      cellVerts[c] = _chainedPolygon(pts, faces, cellFaces[c], c)
      A, cen, anticlockwise[c] = _polygonAreaCentroid(pts, cellVerts[c])
      cellVolume[c] = A
      cellCentroid[c, 1], cellCentroid[c, 2] = cen
    end
  end

  # Faces: the geometry, the area vector out of the owner kept for the cells.
  faceArea     = zeros(Float64, nFaces)
  faceNormal   = zeros(Float64, nFaces, D)
  faceCentroid = zeros(Float64, nFaces, D)
  areaVector   = zeros(Float64, nFaces, D)
  if D == 1
    _ductGeometry!(cellVolume, cellCentroid, cellVerts, faceArea, faceNormal, faceCentroid,
                   pts, faces, cellFaces, owner, nInterior, nInternal, area)
  else
    for f = 1 : nFaces
      S, c = D == 2 ? _edgeGeometry(pts, faces, f, cellVerts[owner[f]], anticlockwise[owner[f]]) :
                      _faceGeometry(pts, faces, f)
      _storeFaceGeometry!(faceArea, faceNormal, faceCentroid, areaVector, f, S, c, f <= nInternal)
    end
  end

  if D == 3
    owns, neighbours = [Int[] for _ = 1:nInterior], [Int[] for _ = 1:nInterior]
    for f = 1 : nFaces
      push!(owns[owner[f]], f)
      f <= nInternal && push!(neighbours[neighbour[f]], f)
    end
    for c = 1 : nInterior
      cellVolume[c], cen = _polyhedronGeometry(areaVector, faceCentroid, owns[c], neighbours[c], c)
      cellCentroid[c, :] = cen
      cellVerts[c] = _polyhedronPoints(faces, cellFaces[c])
      _checkClosedCell(areaVector, owner, cellFaces[c], c, cellVolume[c])
    end
  end

  groups = _boundaryGroups!(cellVolume, cellCentroid, L, R, faceNormal, faceCentroid, patches)

  pairing = _periodicPairing(periodic, patches, owner, L, faceArea, faceCentroid, nCells, D)
  cellType = fill(GHOST, nCells)
  cellType[1:nInterior] .= INTERIOR
  stencil = _connectivityStencils(L, R, cellFaces, cellVerts, nInterior)
  isempty(periodic) ||
    append!(pairing.stencils, _periodicStencils(pairing, pts, faces, faceArea, L, R, cellFaces,
                                                cellVerts, nInterior))
  mesh = UnstructMeshH{D}(
    nCells          = nCells,
    nInteriorCells  = nInterior,
    nFaces          = nFaces,
    nComputedFaces  = nFaces,                     # every face has an owned cell
    nVerts          = size(pts, 1),
    cellType        = cellType,

    nBoundaryCells  = nBoundary,
    nBoundaryFaces  = nBoundary,
    nInternalFaces  = nInternal,
    nBoundaryGroups = length(groups),

    RCell           = R,
    LCell           = L,

    stencil         = stencil,
    cellVerts       = CSRList(cellVerts),
    cellFaces       = CSRList(cellFaces),
    faceVerts       = CSRList([D == 3 && f > nInternal ? reverse(entries(faces, f)) :
                                                         collect(entries(faces, f))
                               for f = 1:nFaces]),

    vertCoord       = pts,
    faceArea        = faceArea,
    faceNormal      = faceNormal,
    faceCentroid    = faceCentroid,
    cellVolume      = cellVolume,
    cellCentroid    = cellCentroid,

    hasBoundary     = fill(false, nCells),        # derived below
    needsGradient   = fill(false, nCells),

    # On an undecomposed grid, local and global indices match except for ghosts.
    domainCell      = [c <= nInterior ? Int64(c) : Int64(-1) for c = 1:nCells],
  )
  mesh, groups, pairing = renumbered(cellOrder, mesh, groups, pairing)
  recipe = !isempty(periodic) ? pairing :
           area === nothing   ? nothing : DuctSection(area, extrema(view(pts, :, 1))...)
  grid = Domain(withCellMasks(mesh, groups), groups; recipe = recipe)
  isempty(periodic) && return grid
  return partitionedUnstructGrid(grid, zeros(Int64, nInterior), 0; haloDepth = haloDepth)
end

# A cell of a periodic mesh moved by a whole number of each pair's
# translations: the cell and its shift, one integer per pair. Without a pairing
# the shift is empty and a node is its cell.
const MeshNode = Tuple{Int64,Vector{Int64}}

# Shift k moved by pair |p|'s translation, forward or back as p's sign says.
function _shifted(k::Vector{Int64}, p::Integer)
  s = copy(k)
  s[abs(p)] += sign(p)
  return s
end

# How a periodic unstructured mesh is cut into pieces: the mesh with a ghost on
# each paired face, which stands for the cell across the pair, its image, and
# the record of the pairing, the domain's recipe. A piece's cell is a node, a
# cell of the mesh moved by its shift.
struct PeriodicPairing
  names       :: Vector{Symbol}            # the paired patches
  translation :: Vector{Vector{Float64}}   # pair p's: its second patch's faces are its first's moved by it
  image       :: Vector{Int64}             # per cell: a paired ghost's image, else 0
  across      :: Vector{Int64}             # per cell: +p or -p, the image's shift by the pair, else 0
  seam        :: Vector{Int64}             # per face: the face of the pair's first patch it is, else 0
  offset      :: Vector{Int64}             # per face: +p where that face is met moved by pair p, else 0
  stencils    :: Vector{Vector{Vector{MeshNode}}}   # each kind's, as nodes; none without a pair
end

PeriodicPairing(nCells::Integer, nFaces::Integer) =
  PeriodicPairing(Symbol[], Vector{Float64}[], zeros(Int64, nCells), zeros(Int64, nCells),
                  zeros(Int64, nFaces), zeros(Int64, nFaces), Vector{Vector{MeshNode}}[])

# The pairing of 'periodic' on the mesh's patches. A pair of patches whose faces
# do not match, the i-th of one moved by the translation onto the i-th of the
# other within a ten-thousandth of the face's size as OpenFOAM's
# 'matchTolerance' has it, is refused. A seam is the face of the pair's first
# patch: the cell inside it meets, across it, the copy of the cell inside its
# partner moved back by the translation, and that cell meets the seam moved by
# the translation.
function _periodicPairing(periodic, patches, owner, L, faceArea, faceCentroid, nCells, D)
  pairing = PeriodicPairing(nCells, length(owner))
  ranges  = Dict(Symbol(name) => range for (name, range) in patches)
  for ((a, b), t) in periodic
    a, b = Symbol(a), Symbol(b)
    for p in (a, b)
      haskey(ranges, p) ||
        error("UnstructGrid: periodic patch '", p, "' is not one of the patches.")
      p in pairing.names && error("UnstructGrid: patch '", p, "' is paired periodically twice.")
      push!(pairing.names, p)
    end
    length(t) == D ||
      error("UnstructGrid: the translation from '", a, "' to '", b, "' has ", length(t),
            " components for a ", D, "D mesh.")
    ra, rb = ranges[a], ranges[b]
    length(ra) == length(rb) ||
      error("UnstructGrid: periodic patches '", a, "' and '", b, "' have ", length(ra), " and ",
            length(rb), " faces.")
    push!(pairing.translation, Float64.(collect(t)))
    p = length(pairing.translation)
    for (fa, fb) in zip(ra, rb)
      gap      = sqrt(sum((faceCentroid[fb, d] - faceCentroid[fa, d] - t[d])^2 for d = 1:D))
      faceSize = D == 2 ? faceArea[fa] : sqrt(faceArea[fa])
      gap <= 1.0e-4 * faceSize ||
        error("UnstructGrid: face ", fb, " of '", b, "' is not face ", fa, " of '", a,
              "' moved by ", Tuple(t), "; they are ", gap, " apart.")
      pairing.image[L[fa]], pairing.across[L[fa]] = owner[fb], -p
      pairing.image[L[fb]], pairing.across[L[fb]] = owner[fa], p
      pairing.seam[fa], pairing.seam[fb] = fa, fa
      pairing.offset[fb] = p
    end
  end
  return pairing
end

# A 2D face: the normal (-t_y, t_x) of its edge a -> b, t = b - a, negated when
# the owner's polygon says it points into the owner, its length the edge's;
# and the edge's midpoint. A negation is exact, signed zeros included.
function _edgeGeometry(pts, faces, f, ring, anticlockwise)
  a, b = entry(faces, f, 1), entry(faces, f, 2)
  tx, ty = pts[b, 1] - pts[a, 1], pts[b, 2] - pts[a, 2]
  n, k = length(ring), findfirst(==(a), ring)
  forward = k !== nothing && ring[k == n ? 1 : k + 1] == b
  forward || (k !== nothing && ring[k == 1 ? n : k - 1] == b) ||
    error("UnstructGrid: face ", f, " is not an edge of its owner's polygon.")
  s = forward == anticlockwise ? -1.0 : 1.0
  return (s * (-ty), s * tx), (0.5 * (pts[a, 1] + pts[b, 1]), 0.5 * (pts[a, 2] + pts[b, 2]))
end

# A 3D face as OpenFOAM computes it: a triangle directly; otherwise triangles
# fanned about the mean of the points, the area vector their sum and the centre
# their centres weighted by each one's area along the face's normal.
function _faceGeometry(pts, faces, f)
  n = nEntries(faces, f)
  P(i) = SmallVec(pts[entry(faces, f, i), 1], pts[entry(faces, f, i), 2], pts[entry(faces, f, i), 3])
  if n == 3
    p1, p2, p3 = P(1), P(2), P(3)
    return 0.5 * cross(p2 - p1, p3 - p1), (1.0 / 3.0) * (p1 + p2 + p3)
  end
  mean = P(1)
  for i = 2 : n
    mean = mean + P(i)
  end
  mean = mean / n
  sumA = SmallVec(0.0, 0.0, 0.0)
  for i = 1 : n
    p, q = P(i), P(i == n ? 1 : i + 1)
    sumA = sumA + cross(q - p, mean - p)
  end
  unit   = sumA / sqrt(dot(sumA, sumA))
  sumAn  = 0.0
  sumAnc = SmallVec(0.0, 0.0, 0.0)
  for i = 1 : n
    p, q = P(i), P(i == n ? 1 : i + 1)
    an     = dot(cross(q - p, mean - p), unit)
    sumAn  += an
    sumAnc = sumAnc + an * (p + q + mean)
  end
  return 0.5 * sumA, sumAn > floatmin(Float64) ? (1.0 / 3.0) * sumAnc / sumAn : mean
end

# A polygon's area and centroid by the shoelace rule, in the order its points
# are given. A degenerate polygon has no area and its points' mean.
function _polygonAreaCentroid(pts, verts)
  n  = length(verts)
  A2, Cx, Cy = 0.0, 0.0, 0.0
  for k = 1 : n
    kp = k == n ? 1 : k + 1
    xk, yk   = pts[verts[k], 1], pts[verts[k], 2]
    xkp, ykp = pts[verts[kp], 1], pts[verts[kp], 2]
    cr = xk * ykp - xkp * yk
    A2 += cr
    Cx += (xk + xkp) * cr
    Cy += (yk + ykp) * cr
  end
  A = 0.5 * A2
  if abs(A) < eps(Float64)
    sx, sy = pts[verts[1], 1], pts[verts[1], 2]
    for k = 2 : n
      sx += pts[verts[k], 1]
      sy += pts[verts[k], 2]
    end
    return 0.0, (sx / n, sy / n), true
  end
  Cx /= 6A
  Cy /= 6A
  return abs(A), (Cx, Cy), A > 0
end

# A 2D cell's polygon: its edges chained into one loop from the lowest-numbered
# point, anticlockwise.
function _chainedPolygon(pts, faces, myFaces, c)
  nbrs = Dict{Int,Vector{Int}}()
  for f in myFaces
    a, b = entry(faces, f, 1), entry(faces, f, 2)
    push!(get!(nbrs, a, Int[]), b)
    push!(get!(nbrs, b, Int[]), a)
  end
  all(v -> length(v) == 2, values(nbrs)) ||
    error("UnstructGrid: the edges of cell ", c, " do not close into one polygon.")
  start = minimum(keys(nbrs))
  ring, prev, cur = [start], start, minimum(nbrs[start])
  while cur != start && length(ring) < length(nbrs)
    push!(ring, cur)
    prev, cur = cur, nbrs[cur][1] == prev ? nbrs[cur][2] : nbrs[cur][1]
  end
  cur == start && length(ring) == length(nbrs) ||
    error("UnstructGrid: the edges of cell ", c, " do not close into one polygon.")
  _polygonAreaCentroid(pts, ring)[3] || reverse!(view(ring, 2:length(ring)))
  return ring
end

# A face's area, its unit normal from L to R, which on a boundary face, whose
# ghost is its L cell, is its area vector turned into the domain, its centroid,
# and its area vector out of its owner.
function _storeFaceGeometry!(area, normal, centroid, areaVector, f, S, c, internal)
  D   = size(normal, 2)
  len = D == 2 ? sqrt(S[1]*S[1] + S[2]*S[2]) : sqrt(S[1]*S[1] + S[2]*S[2] + S[3]*S[3])
  area[f] = len
  for d = 1 : D
    areaVector[f, d] = S[d]
    normal[f, d]     = internal ? S[d] / len : -S[d] / len
    centroid[f, d]   = c[d]
  end
  return
end

# The section a duct was built with, which the domain keeps as its recipe: the
# area as a function of position, and the duct's two ends.
struct DuctSection{F}
  area :: F
  x0   :: Float64
  x1   :: Float64
end

# The section of a duct, or nothing for a unit one and every other grid.
ductSection(grid::Grid) = grid.recipe isa DuctSection ? grid.recipe : nothing

# A duct's section at x: one without a section has a unit one.
_sectionAt(::Nothing, x) = 1.0

function _sectionAt(area, x)
  A = Float64(area(x))
  isfinite(A) && A >= 0 ||
    error("UnstructGrid: the cross-section at x = ", x, " is ", A, "; a section is finite ",
          "and not negative.")
  return A
end

# A 1D mesh's geometry. A face's area is the section at its point and its
# normal points away from its owner's other face. A cell is the segment between
# its two faces, its points in increasing order, its volume and centroid by
# Simpson's rule from the section at its ends and its midpoint: exact for a
# quadratic section, and the segment's own length and midpoint for a constant
# one. Only an end of the duct may have no area.
function _ductGeometry!(cellVolume, cellCentroid, cellVerts, faceArea, faceNormal, faceCentroid,
                        pts, faces, cellFaces, owner, nInterior, nInternal, area)
  point(f) = entry(faces, f, 1)
  for f in eachindex(faceArea)
    x = pts[point(f), 1]
    faceArea[f]        = _sectionAt(area, x)
    faceCentroid[f, 1] = x
    f > nInternal || faceArea[f] > 0 ||
      error("UnstructGrid: internal face ", f, " at x = ", x, " has no area; only an end ",
            "of a duct may close.")
  end
  for c = 1 : nInterior
    length(cellFaces[c]) == 2 ||
      error("UnstructGrid: cell ", c, " has ", length(cellFaces[c]), " faces; a 1D cell has two.")
    fa, fb = cellFaces[c]
    xa, xb = pts[point(fa), 1], pts[point(fb), 1]
    if xa > xb
      fa, fb, xa, xb = fb, fa, xb, xa
    end
    xb > xa || error("UnstructGrid: cell ", c, " has both its faces at x = ", xa, ".")
    h  = xb - xa
    Aa, Ab = faceArea[fa], faceArea[fb]
    s  = Aa + 4 * _sectionAt(area, 0.5 * (xa + xb)) + Ab
    s > 0 || error("UnstructGrid: cell ", c, " has no volume; the section is zero across it.")
    cellVolume[c]      = h * (s / 6)
    cellCentroid[c, 1] = 0.5 * (xa + xb) + h * (Ab - Aa) / (2 * s)
    cellVerts[c]       = [point(fa), point(fb)]
  end
  for f in eachindex(faceArea)
    o     = owner[f]
    other = cellFaces[o][1] == f ? cellFaces[o][2] : cellFaces[o][1]
    out   = pts[point(f), 1] > pts[point(other), 1] ? 1.0 : -1.0
    faceNormal[f, 1] = f <= nInternal ? out : -out
  end
  return
end

# A polyhedron's volume and centroid as OpenFOAM computes them: pyramids on its
# faces, their apex the mean of its face centres, the faces it owns first and
# then those it neighbours, each in the mesh's order. 'S' is a face's area
# vector out of its owner and 'fc' its centre; 'c' names the cell in a refusal.
function _polyhedronGeometry(S, fc, owned, neighboured, c)
  est = zeros(3)
  for f in owned, d = 1 : 3
    est[d] += fc[f, d]
  end
  for f in neighboured, d = 1 : 3
    est[d] += fc[f, d]
  end
  n = length(owned) + length(neighboured)
  for d = 1 : 3
    est[d] /= n
  end
  vol, cen = 0.0, zeros(3)
  for (myFaces, sign) in ((owned, 1.0), (neighboured, -1.0)), f in myFaces
    p3 = 0.0
    for d = 1 : 3
      p3 += S[f, d] * sign * (fc[f, d] - est[d])
    end
    for d = 1 : 3
      cen[d] += p3 * (0.75 * fc[f, d] + 0.25 * est[d])
    end
    vol += p3
  end
  vol > floatmin(Float64) ||
    error("UnstructGrid: cell ", c, " has a volume of ", vol / 3, "; its faces are ",
          "inverted or it is not convex enough for its pyramids.")
  for d = 1 : 3
    cen[d] /= vol
  end
  return vol * (1.0 / 3.0), cen
end

# A polyhedron's points, in the order its faces, in the mesh's order, list them.
function _polyhedronPoints(faces, myFaces)
  points = Int[]
  for f in myFaces, p in entries(faces, f)
    p in points || push!(points, p)
  end
  return points
end

# The boundary groups, one per patch of faces, and their ghosts: each its
# boundary cell's volume and its face's centroid, and the boundary-normal
# spacing twice the cell's distance from the face along its normal, a ghost
# holding the cell's mirror image across the face.
function _boundaryGroups!(cellVolume, cellCentroid, L, R, faceNormal, faceCentroid, patches)
  D      = size(cellCentroid, 2)
  groups = Pair{Symbol,BoundaryFaces}[]
  for (name, patchFaces) in patches
    group = BoundaryFaces(length(patchFaces))
    for (ib, f) in enumerate(patchFaces)
      g, b = L[f], R[f]
      cellVolume[g] = cellVolume[b]
      dn = 0.0
      for d = 1 : D
        cellCentroid[g, d] = faceCentroid[f, d]
        dn += (faceCentroid[f, d] - cellCentroid[b, d]) * faceNormal[f, d]
      end
      group.bcell[ib], group.gcell[ib], group.bface[ib] = b, g, f
      group.normalDirection[ib] = 1
      group.dx[ib] = 2 * abs(dn)
    end
    push!(groups, Symbol(name) => group)
  end
  return groups
end

# A cell is closed when the area vectors of its faces, each out of the cell,
# sum to zero; checked as OpenFOAM's mesh check does, against the sum of their
# magnitudes.
function _checkClosedCell(S, owner, myFaces, c, volume)
  sums, mags = zeros(3), zeros(3)
  for f in myFaces, d = 1 : 3
    s = owner[f] == c ? S[f, d] : -S[f, d]
    sums[d] += s
    mags[d] += abs(s)
  end
  for d = 1 : 3
    abs(sums[d]) <= 1.0e-6 * mags[d] ||
      error("UnstructGrid: cell ", c, " is not closed: its faces' area vectors sum to ",
            sums, ".")
  end
  return
end

# Stencils from the connectivity, in storage order: the cells across a cell's
# faces, in the order of its faces; the cells that share a point with it, in
# the order of its points and then of their numbers; and the second less the
# first. Ghosts have none.
function _connectivityStencils(L, R, cellFaces, cellVerts, nInterior)
  nCells    = length(cellFaces)
  pointCell = Dict{Int,Vector{Int}}()
  for c = 1 : nInterior, p in cellVerts[c]
    push!(get!(pointCell, p, Int[]), c)
  end
  face, corner, wide = ([Int[] for _ = 1:nCells] for _ = 1:3)
  for c = 1 : nInterior
    for f in cellFaces[c]
      nbr = L[f] + R[f] - c
      nbr <= nInterior && !(nbr in face[c]) && push!(face[c], nbr)
    end
    for p in cellVerts[c], q in pointCell[p]
      q != c && !(q in wide[c]) && push!(wide[c], q)
    end
    corner[c] = [q for q in wide[c] if !(q in face[c])]
  end
  return (CSRList(face), CSRList(corner), CSRList(wide))
end

# The same stencils on a periodic mesh, each entry a cell and its shift. A
# point on a paired side is its partner's moved by the pair, so the points
# fall into classes, each named by its lowest-numbered point, and every point
# has an offset in its class: two cells share a point when they hold points of
# one class at matching shifts, across a corner of two pairs too. The order is
# the connectivity's, by the cell's points and then by cell and shift. A point
# farther than OpenFOAM's 'matchTolerance' from every point of its partner face
# moved by the translation is refused.
function _periodicStencils(pairing, pts, faces, faceArea, L, R, cellFaces, cellVerts, nInterior)
  P, nP, D = length(pairing.translation), size(pts, 1), size(pts, 2)
  zero = zeros(Int64, P)
  moves = [Tuple{Int64,Int64}[] for _ = 1:nP]      # (point, +-p): this point moved by pair p
  for fb in eachindex(pairing.seam)
    fa = pairing.seam[fb]
    (fa == 0 || fa == fb) && continue
    p = pairing.offset[fb]
    t = pairing.translation[p]
    tol = 1.0e-4 * (D == 2 ? faceArea[fa] : sqrt(faceArea[fa]))
    for w in entries(faces, fb)
      gap(u) = sqrt(sum((pts[u, d] + t[d] - pts[w, d])^2 for d = 1:D))
      u = argmin(gap, entries(faces, fa))
      gap(u) <= tol ||
        error("UnstructGrid: point ", w, " of face ", fb, " is no point of face ", fa,
              " moved by ", Tuple(t), ".")
      push!(moves[u], (Int64(w), Int64(p)))
      push!(moves[w], (Int64(u), -Int64(p)))
    end
  end
  root   = zeros(Int64, nP)
  offset = [zero for _ = 1:nP]
  for v = 1 : nP
    root[v] == 0 || continue
    root[v], queue = v, [v]
    while !isempty(queue)
      u = popfirst!(queue)
      for (w, p) in moves[u]
        root[w] == 0 || continue
        root[w], offset[w] = v, _shifted(offset[u], p)
        push!(queue, w)
      end
    end
  end
  holders = Dict{Int64,Vector{MeshNode}}()       # class -> (cell, offset of its point there)
  for c = 1 : nInterior, v in cellVerts[c]
    push!(get!(holders, root[v], MeshNode[]), (Int64(c), offset[v]))
  end

  face, corner, wide = ([MeshNode[] for _ = 1:nInterior] for _ = 1:3)
  for c = 1 : nInterior
    for f in cellFaces[c]
      nbr = L[f] + R[f] - c
      nd  = nbr <= nInterior ? (Int64(nbr), zero) :
            pairing.image[nbr] != 0 ? (pairing.image[nbr], _shifted(zero, pairing.across[nbr])) :
            nothing
      nd === nothing || nd in face[c] || push!(face[c], nd)
    end
    for v in cellVerts[c]
      for nd in sort!([(c2, offset[v] - o2) for (c2, o2) in holders[root[v]]])
        nd == (c, zero) || nd in wide[c] || push!(wide[c], nd)
      end
    end
    corner[c] = [nd for nd in wide[c] if !(nd in face[c])]
  end
  return (face, corner, wide)
end

@inline _idx2(nx::Int, i::Int, j::Int) = i + (j - 1) * nx

"""
    UnstructGrid(vc)

A 2D mesh of quadrilaterals from structured vertices, `vc[i, j, :]` the point
`(i, j)`, of size `(nx+1, ny+1, 2)`. The cells are numbered `i` fastest, and the
boundaries are the groups `:left`, `:right`, `:bottom` and `:top`.
"""
function UnstructGrid(vc::AbstractArray{<:Real,3})
  size(vc, 3) == 2 || error("vertCoord must have size (nx+1, ny+1, 2)")
  nx, ny = size(vc, 1) - 1, size(vc, 2) - 1
  vert(i, j) = _idx2(nx + 1, i, j)
  cell(i, j) = _idx2(nx, i, j)

  points = zeros(Float64, (nx + 1) * (ny + 1), 2)
  for j = 1 : ny+1, i = 1 : nx+1
    points[vert(i, j), 1] = vc[i, j, 1]
    points[vert(i, j), 2] = vc[i, j, 2]
  end

  faces, owner, neighbour = Vector{Int}[], Int[], Int[]
  function addFace!(i0, j0, i1, j1, own, nbr)
    push!(faces, [vert(i0, j0), vert(i1, j1)])
    push!(owner, own)
    nbr != 0 && push!(neighbour, nbr)
  end
  for i = 2 : nx, j = 1 : ny
    addFace!(i, j, i, j + 1, cell(i - 1, j), cell(i, j))
  end
  for i = 1 : nx, j = 2 : ny
    addFace!(i, j, i + 1, j, cell(i, j - 1), cell(i, j))
  end
  for j = 1 : ny
    addFace!(1, j, 1, j + 1, cell(1, j), 0)
  end
  for j = 1 : ny
    addFace!(nx + 1, j, nx + 1, j + 1, cell(nx, j), 0)
  end
  for i = 1 : nx
    addFace!(i, 1, i + 1, 1, cell(i, 1), 0)
  end
  for i = 1 : nx
    addFace!(i, ny + 1, i + 1, ny + 1, cell(i, ny), 0)
  end
  nInternal = length(neighbour)
  patches = [:left   => nInternal + 1           : nInternal + ny,
             :right  => nInternal + ny + 1      : nInternal + 2ny,
             :bottom => nInternal + 2ny + 1     : nInternal + 2ny + nx,
             :top    => nInternal + 2ny + nx + 1 : nInternal + 2ny + 2nx]
  return UnstructGrid(points, CSRList(faces), owner, neighbour, patches)
end

"""
    UnstructGrid(x; area = nothing)

A duct, a 1D mesh whose faces are the points `x`, in increasing order, its
cells the segments between them, numbered from the left, and its ends the groups
`:left` and `:right`. `area(x)` is the cross-section: a face's area is the
section at its point, a cell's volume the section's integral over the segment,
by Simpson's rule. `nothing` is a unit section, the plain 1D mesh. A zero area
is allowed at an end, an axis, and refused inside.

Compressible flow in a duct solves the quasi-one-dimensional equations, the
wall pushing on the gas, so a gas at rest stays at rest in any section; heat
conduction runs with the wall adiabatic. A viscous flow and Burgers' equation
are refused in a duct with a section.
"""
function UnstructGrid(x::AbstractVector{<:Real}; area = nothing)
  n = length(x) - 1
  n >= 1 || error("UnstructGrid: a duct has two points at least, and these are ", length(x), ".")
  all(i -> x[i + 1] > x[i], 1:n) ||
    error("UnstructGrid: the points of a duct are in increasing order.")
  faces     = [[i + 1] for i = 1 : n - 1]      # between cells i and i + 1
  owner     = collect(1 : n - 1)
  neighbour = collect(2 : n)
  push!(faces, [1]);     push!(owner, 1)
  push!(faces, [n + 1]); push!(owner, n)
  patches = [:left => n : n, :right => n + 1 : n + 1]
  return UnstructGrid(reshape(Float64.(collect(x)), :, 1), CSRList(faces), owner, neighbour,
                      patches; area = area)
end

# Global identity from the stored map, which changes after decomposition.
@inline domainCellId(grid::UnstructGrid, c::Integer) = grid.domainCell[c]

@inline RCell(grid::UnstructGridView, face::Int) = grid.RCell[face]
@inline LCell(grid::UnstructGridView, face::Int) = grid.LCell[face]

@inline faceArea(grid::UnstructGridView, face::Int) = grid.faceArea[face]

@inline cellVolume(grid::UnstructGridView, cell::Int) = grid.cellVolume[cell]

@inline faceNormal(grid::UnstructGridView, face::Int) =
view(grid.faceNormal, face, :)

@inline cellCentroids(grid::UnstructGrid) = grid.cellCentroid

# Singular accessors return SmallVec so geometry loops remain allocation-free.
@inline function cellCentroid(grid::UnstructGridView{D}, cell::Int) where {D}
  x = grid.cellCentroid
  return SmallVec(k -> x[cell, k], Val(D))
end
@inline function faceCentroid(grid::UnstructGridView{D}, face::Int) where {D}
  x = grid.faceCentroid
  return SmallVec(k -> x[face, k], Val(D))
end

# Connectivity accessors use only CSR lists and LCell/RCell, so one
# FaceBasedGridView implementation serves both face-based grids.

# Distance between face-adjacent cell centres. An unstructured ghost lies at
# the boundary face and holds its cell's mirror image across it, which stands
# twice the cell's normal distance from the face away: on a cell whose centroid
# is not on the face's normal, the full distance would stretch the gradient a
# wall imposes.
@inline function faceDistance(grid::UnstructGridView{D}, face::Int) where {D}
  cL = LCell(grid, face)
  cR = RCell(grid, face)
  d  = cellCentroid(grid, cR) - cellCentroid(grid, cL)
  (isGhost(grid, cL) || isGhost(grid, cR)) || return norm(d)
  n  = faceNormal(grid, face)
  dn = zero(eltype(d))
  for k = 1:D
    dn += d[k] * n[k]
  end
  return 2 * abs(dn)
end

# Find the neighbour through the stored face connectivity.
@inline function cellFaceGeom(grid::FaceBasedGridView, cell::Int, i::Int)
  f, _ = cellFace(grid, cell, i)
  nbr  = LCell(grid, f) + RCell(grid, f) - cell
  return nbr, faceArea(grid, f), faceDistance(grid, f)
end

@inline nCellFaces(grid::FaceBasedGridView, cell::Int) = nEntries(grid.cellFaces, cell)

@inline nComputedFaces(grid::FaceBasedGridView) = grid.nComputedFaces

# The i:th cell face as (face index, sign), based on whether the cell is L or R.
@inline function cellFace(grid::FaceBasedGridView, cell::Int, i::Int)
  f = entry(grid.cellFaces, cell, i)
  return f, (grid.LCell[f] == cell ? -1 : 1)
end # cellFace

@inline function stencil(grid::FaceBasedGridView, cell::Int, kind::StencilKind)
  return entries(grid.stencil[stencilIndex(kind)], cell)
end

# Fill a caller-supplied stencil buffer from the stored stencil.
@inline function stencil!(stenc, grid::FaceBasedGridView, cell::Int, kind::StencilKind)
  l = grid.stencil[stencilIndex(kind)]
  n = nEntries(l, cell)
  for i = 1 : n
    stenc[i] = entry(l, cell, i)
  end
  return n
end

@inline nCellVerts(grid::FaceBasedGridView, cell::Int) = nEntries(grid.cellVerts, cell)

# Return one row per vertex. Prefer nCellVerts/cellVertex in loops.
function cellVertexes(grid::UnstructGrid, cell::Int)
  return grid.vertCoord[entries(grid.cellVerts, cell), :]
end

# Return one vertex as a SmallVec without materialising the full vertex matrix.
@inline function cellVertex(grid::UnstructGridView{D}, cell::Int, i::Int) where {D}
  v, x = entry(grid.cellVerts, cell, i), grid.vertCoord
  return SmallVec(k -> x[v, k], Val(D))
end

# A cell's second moments about its centroid: a segment's length squared over
# 12; a polygon's from the triangles fanned about its centroid, signed by their
# turn, so a clockwise polygon gives the same; a polyhedron's from the
# tetrahedra joining the centroid to the triangles each face fans about the
# mean of its points, as OpenFOAM's geometry is made, signed by whether the
# face's normal leaves the cell. A cell with no points or faces of its own, a
# ghost, has none. A halo cell at the halo's edge lacks faces it has, so a
# decomposed run takes its moments from its owner.
@inline function cellSecondMoment(grid::UnstructGridView{1}, cell::Int)
  nCellVerts(grid, cell) == 2 || return SmallVec(0.0)
  l = cellVertex(grid, cell, 2)[1] - cellVertex(grid, cell, 1)[1]
  return SmallVec(l * l / 12)
end

@inline function cellSecondMoment(grid::UnstructGridView{2}, cell::Int)
  n = nCellVerts(grid, cell)
  c = cellCentroid(grid, cell)
  a, mxx, myy, mxy = 0.0, 0.0, 0.0, 0.0
  for k = 1 : n
    p = cellVertex(grid, cell, k) - c
    q = cellVertex(grid, cell, k == n ? 1 : k + 1) - c
    t = (p[1] * q[2] - q[1] * p[2]) / 2
    s = p + q
    a   += t
    mxx += t * (p[1] * p[1] + q[1] * q[1] + s[1] * s[1]) / 12
    myy += t * (p[2] * p[2] + q[2] * q[2] + s[2] * s[2]) / 12
    mxy += t * (p[1] * p[2] + q[1] * q[2] + s[1] * s[2]) / 12
  end
  (a > 0 || a < 0) || return SmallVec(0.0, 0.0, 0.0)
  return SmallVec(mxx / a, myy / a, mxy / a)
end

@inline function cellSecondMoment(grid::UnstructGridView{3}, cell::Int)
  c, x, fv = cellCentroid(grid, cell), grid.vertCoord, grid.faceVerts
  point(f, k) = (v = entry(fv, f, k); SmallVec(x[v, 1], x[v, 2], x[v, 3]) - c)
  vol = 0.0
  m   = SmallVec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  for i = 1 : nCellFaces(grid, cell)
    f, side = cellFace(grid, cell, i)
    np = nEntries(fv, f)
    pm = SmallVec(0.0, 0.0, 0.0)
    for k = 1 : np
      pm = pm + point(f, k)
    end
    pm = pm / np
    for k = 1 : np
      b, e = point(f, k), point(f, k == np ? 1 : k + 1)
      v = -side * dot(pm, cross(b, e)) / 6
      s = pm + b + e
      vol += v
      m = m + (v / 20) * SmallVec(pm[1] * pm[1] + b[1] * b[1] + e[1] * e[1] + s[1] * s[1],
                                  pm[2] * pm[2] + b[2] * b[2] + e[2] * e[2] + s[2] * s[2],
                                  pm[3] * pm[3] + b[3] * b[3] + e[3] * e[3] + s[3] * s[3],
                                  pm[1] * pm[2] + b[1] * b[2] + e[1] * e[2] + s[1] * s[2],
                                  pm[1] * pm[3] + b[1] * b[3] + e[1] * e[3] + s[1] * s[3],
                                  pm[2] * pm[3] + b[2] * b[3] + e[2] * e[3] + s[2] * s[3])
    end
  end
  (vol > 0 || vol < 0) || return SmallVec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  return m / vol
end

# A face's second moments: none for a point, an edge's 'l^2/12' along it, and
# a polygon's from the triangles fanned about its centroid.
@inline faceSecondMoment(grid::UnstructGridView{1}, face::Int) = SmallVec(0.0)

@inline function faceSecondMoment(grid::UnstructGridView{2}, face::Int)
  n = faceNormal(grid, face)
  a = faceArea(grid, face)
  m = a * a / 12
  return SmallVec(m * n[2] * n[2], m * n[1] * n[1], -m * n[1] * n[2])
end

@inline function faceSecondMoment(grid::UnstructGridView{3}, face::Int)
  c, x, fv = faceCentroid(grid, face), grid.vertCoord, grid.faceVerts
  n  = faceNormal(grid, face)
  np = nEntries(fv, face)
  point(k) = (v = entry(fv, face, k); SmallVec(x[v, 1], x[v, 2], x[v, 3]) - c)
  area = 0.0
  m    = SmallVec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  for k = 1 : np
    p, q = point(k), point(k == np ? 1 : k + 1)
    t = dot(cross(p, q), n) / 2
    s = p + q
    area += t
    m = m + (t / 12) * SmallVec(p[1] * p[1] + q[1] * q[1] + s[1] * s[1],
                                p[2] * p[2] + q[2] * q[2] + s[2] * s[2],
                                p[3] * p[3] + q[3] * q[3] + s[3] * s[3],
                                p[1] * p[2] + q[1] * q[2] + s[1] * s[2],
                                p[1] * p[3] + q[1] * q[3] + s[1] * s[3],
                                p[2] * p[3] + q[2] * q[3] + s[2] * s[3])
  end
  (area > 0 || area < 0) || return SmallVec(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  return m / area
end

function deltaX!(grid::UnstructGridView{D}, dx,
                exec::ExecutionBackend = SerialExec()) where {D}
  if D == 2
    # Volume divided by the largest vertex separation.
    dx .= Inf # For ghost cells
    forEachCell(exec, 1 : grid.nInteriorCells) do c
      n = nCellVerts(grid, c)

      # Compare squared vertex distances and take one square root per cell.
      dist2 = 0.0
      for i = 1 : n-1
        p_i = cellVertex(grid, c, i)
        for j = i+1 : n
          d = p_i - cellVertex(grid, c, j)
          dist2 = max(dist2, dot(d, d))
        end
      end

      dx[c] = grid.cellVolume[c] / sqrt(dist2)
    end
  else
    # 2D times the volume over the faces' total area: a cube's side on a cube,
    # and a segment's length on a duct of constant section.
    dx .= Inf
    forEachCell(exec, 1 : grid.nInteriorCells) do c
      area = 0.0
      for i = 1 : nCellFaces(grid, c)
        f, _ = cellFace(grid, c, i)
        area += faceArea(grid, f)
      end
      dx[c] = 2D * grid.cellVolume[c] / area
    end
  end
  return
end

# Centroids, normals and areas are stored arrays here, read rather than
# computed, so there is little geometry for a fused gradient to save.
@inline computedGeometry(grid::UnstructGrid) = false

function maxStencilSize(grid::FaceBasedGrid, kind::StencilKind)
  m_max = 0

  l = grid.stencil[stencilIndex(kind)]
  for c in 1:grid.nCells
    m_max = max(m_max, nEntries(l, c))
  end

  return m_max
end
