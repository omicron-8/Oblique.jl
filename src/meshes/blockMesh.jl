# Meshes of blocks, made the way OpenFOAM's 'blockMesh' makes them: a matrix of
# corners, and blocks of segments, quadrilaterals or hexahedra stated by their
# corners' indices, each divided into cells along its axes and graded. A
# 'BlockMesh' is the description; 'UnstructGrid(mesh::BlockMesh)' makes the
# lists the unstructured builder takes and builds the grid.
#
# A block's corners run as blockMesh's do: in 1D (1, 2) in increasing
# position; in 2D (1, 2, 3, 4) anticlockwise, the first axis from corner 1 to 2
# and the second from 1 to 4; in 3D the lower face (1, 2, 3, 4), anticlockwise
# seen from above, and the upper face (5, 6, 7, 8) over it, the third axis from
# 1 to 5. Blocks join where they share corners, and only there.

"""
    MeshBlock(corners, cells; grading = 1)

A block of a `BlockMesh`: its corners' indices into the mesh's corners, from 1,
in `blockMesh`'s order; its cells along each axis, a number in 1D; and its
grading. In 2D the corners run anticlockwise, the first axis from corner 1 to 2
and the second from 1 to 4; in 3D the lower face anticlockwise seen from above,
then the upper face over it. `grading` is OpenFOAM's, each axis's ratio of its
last cell to its first or a list of sections `(length, cells, ratio)`, their
fractions relative: a number or a list grades every axis alike, a tuple each its
own way. A block running the other way, or with a repeated corner, is refused.
"""
struct MeshBlock{D,NC}
  corners :: NTuple{NC,Int}
  cells   :: NTuple{D,Int}
  grading :: NTuple{D,Grading}
end

function MeshBlock(corners, cells; grading = 1)
  n = cells isa Integer ? (Int(cells),) : Tuple(Int(c) for c in cells)
  D = length(n)
  1 <= D <= 3 ||
    error("MeshBlock: ", D, " cell counts; a block is 1D, 2D or 3D, with a count for each axis.")
  NC = 2^D
  length(corners) == NC ||
    error("MeshBlock: a ", D, "D block has ", NC, " corners, and ", length(corners), " are given.")
  c = ntuple(k -> Int(corners[k]), NC)
  allunique(c) ||
    error("MeshBlock: the corners ", c, " repeat one; a block's corners are distinct, and ",
          "a collapsed block such as a wedge is not made.")
  all(>=(1), n) || error("MeshBlock: the cells per axis, ", n, ", are not all positive.")
  g = grading isa Tuple ? grading : ntuple(_ -> grading, D)
  length(g) == D ||
    error("MeshBlock: a ", D, "D block takes a grading for each of its axes, and ", length(g),
          " are given.")
  return MeshBlock{D,NC}(c, n, ntuple(a -> axisGrading(g[a], "MeshBlock"), D))
end

# A local corner's place on its block's axes, 0 or 1 on each, and back.
_cornerBits(::Val{1}, k) = (k - 1,)
_cornerBits(::Val{2}, k) = ((0, 1, 1, 0)[k], (0, 0, 1, 1)[k])
_cornerBits(::Val{3}, k) = ((0, 1, 1, 0, 0, 1, 1, 0)[k], (0, 0, 1, 1, 0, 0, 1, 1)[k], k > 4 ? 1 : 0)

_localCorner(b::NTuple{1,Int}) = 1 + b[1]
_localCorner(b::NTuple{2,Int}) = b[2] == 0 ? 1 + b[1] : 4 - b[1]
_localCorner(b::NTuple{3,Int}) = _localCorner((b[1], b[2])) + 4 * b[3]

# A block's edges as pairs of its local corners, each from the corner at the
# lower end of its axis: those along the first axis, then the second, then the
# third, so that edge 'e' runs along axis '_edgeAxis(D, e)'.
const BLOCK_EDGES = (((1, 2),),
                     ((1, 2), (4, 3), (1, 4), (2, 3)),
                     ((1, 2), (4, 3), (8, 7), (5, 6), (1, 4), (2, 3), (6, 7), (5, 8),
                      (1, 5), (2, 6), (3, 7), (4, 8)))
_edgeAxis(D, e) = D == 1 ? 1 : D == 2 ? (e + 1) ÷ 2 : (e + 3) ÷ 4

# A block's sides, and a cell's, as their local corners: the lower and upper
# side across the first axis, then the second and the third. In 3D each runs
# so that its normal points out of the block, as OpenFOAM's hexahedron's faces
# do; in 2D each runs anticlockwise round the block.
const BLOCK_SIDES = (((1,), (2,)),
                     ((4, 1), (2, 3), (1, 2), (3, 4)),
                     ((1, 5, 8, 4), (2, 3, 7, 6), (1, 2, 6, 5), (4, 8, 7, 3), (1, 4, 3, 2),
                      (5, 6, 7, 8)))
_sideAxis(s) = (s + 1) ÷ 2
_sideAtUpperEnd(s) = iseven(s)

# A curved edge between two corners a block joins, stated from corner 'a' to
# corner 'b' and read from either end. An edge not stated is straight.
abstract type BlockEdge end

"""
    ArcEdge(a, b, through)

The arc of the circle from corner `a` through the point `through` to corner
`b`, divided at equal angles: `blockMesh`'s arc.
"""
struct ArcEdge <: BlockEdge
  a       :: Int
  b       :: Int
  through :: Vector{Float64}
end
ArcEdge(a::Integer, b::Integer, through) = ArcEdge(Int(a), Int(b), Float64[x for x in through])

"""
    PolyLineEdge(a, b, points)

Straight segments from corner `a` through `points`, one row each or a list, to
corner `b`, divided by length along them: `blockMesh`'s polyLine.
"""
struct PolyLineEdge <: BlockEdge
  a      :: Int
  b      :: Int
  points :: Matrix{Float64}
end
PolyLineEdge(a::Integer, b::Integer, points::AbstractMatrix) =
  PolyLineEdge(Int(a), Int(b), Matrix{Float64}(points))
PolyLineEdge(a::Integer, b::Integer, points::AbstractVector) =
  PolyLineEdge(Int(a), Int(b), Float64[p[d] for p in points, d in eachindex(first(points))])

"""
    CurveEdge(a, b, x)

The curve `x(s)` from corner `a` at `s = 0` to corner `b` at `s = 1`, divided in
`s`: to divide it by length, give it by length.
"""
struct CurveEdge{F} <: BlockEdge
  a :: Int
  b :: Int
  x :: F
end
CurveEdge(a::Integer, b::Integer, x) = CurveEdge{typeof(x)}(Int(a), Int(b), x)

"""
    BlockMesh(corners, blocks; edges = [], patches = [], defaultPatch = :defaultFaces,
              periodic = [])

A mesh stated as OpenFOAM's `blockMesh` states one: a matrix of `corners`, one
row each, whose columns fix the dimension, a vector in 1D; the `MeshBlock`s;
the curved `edges`, `ArcEdge`, `PolyLineEdge` or `CurveEdge`, each stated once
from either end; the `patches`, each `name => sides`, a side named by its
corners in any order; and the `periodic` pairs of patches, `(:a, :b)`, their
translation the difference of their centres. A boundary face no patch names
joins the group `defaultPatch`. `UnstructGrid(mesh)` builds it.

Blocks join where they share corners, an edge they share divided alike by
each. A block's interior is the transfinite interpolation of its edges, the
point `blockMesh` itself computes, and its cells and a patch's faces are
numbered as `blockMesh` numbers them, so a mesh stated from a `blockMeshDict` is
OpenFOAM's cell for cell. Two boundary sides in one place but of different
corners are refused unless both are named, which makes a wall of no thickness.
Displayed, it lists its blocks, its curved edges and each group's faces.
"""
struct BlockMesh{D,B<:MeshBlock{D}}
  corners      :: Matrix{Float64}
  blocks       :: Vector{B}
  edges        :: Vector{BlockEdge}
  patches      :: Vector{Pair{Symbol,Vector{Vector{Int}}}}
  defaultPatch :: Symbol
  periodic     :: Vector{Tuple{Symbol,Symbol}}
end

function BlockMesh(corners::AbstractVecOrMat{<:Real}, blocks::AbstractVector{<:MeshBlock};
                   edges::AbstractVector = BlockEdge[],
                   patches::AbstractVector = Pair{Symbol,Vector{Vector{Int}}}[],
                   defaultPatch::Symbol = :defaultFaces,
                   periodic::AbstractVector = Tuple{Symbol,Symbol}[])
  X = corners isa AbstractVector ? reshape(Float64.(collect(corners)), :, 1) :
                                   Matrix{Float64}(corners)
  D = size(X, 2)
  1 <= D <= 3 ||
    error("BlockMesh: the corners have ", D, " coordinates; a mesh is 1D, 2D or 3D.")
  all(isfinite, X) || error("BlockMesh: a corner's coordinates are not finite.")
  isempty(blocks) && error("BlockMesh: there are no blocks.")
  for (b, block) in enumerate(blocks)
    length(block.cells) == D ||
      error("BlockMesh: block ", b, " is ", length(block.cells), "D and the corners are ", D, "D.")
    for c in block.corners
      1 <= c <= size(X, 1) ||
        error("BlockMesh: block ", b, " names corner ", c, ", and there are ", size(X, 1),
              " corners.")
    end
  end
  sides = [Symbol(p.first) => [_sideCorners(D, p.first, side) for side in p.second]
           for p in patches]
  pairs = Tuple{Symbol,Symbol}[(Symbol(p[1]), Symbol(p[2])) for p in periodic]
  mesh  = BlockMesh{D,MeshBlock{D,2^D}}(X, MeshBlock{D,2^D}[b for b in blocks],
                                        BlockEdge[e for e in edges], sides, defaultPatch, pairs)
  _checkBlockMesh(mesh)
  return mesh
end

function _sideCorners(D, name, side)
  c = side isa Integer ? [Int(side)] : [Int(k) for k in side]
  length(c) == 2^(D - 1) ||
    error("BlockMesh: patch :", name, " names the side ", Tuple(c), "; a side of a ", D,
          "D block is ", D == 1 ? "one corner." : D == 2 ? "two corners." : "four corners.")
  return c
end

# What a description must be before any cell is made: the edges two blocks
# share divided alike, each curved edge a block's and stated once, no side
# shared by more than two blocks, the patches' sides each one block's boundary
# and named once, and no two boundary sides in one place unless both are named.
function _checkBlockMesh(mesh::BlockMesh)
  _curvedEdges(mesh, _edgeDivisions(mesh))
  sides = _blockSides(mesh)
  _, named = _patchSides(mesh, sides)
  _checkCoincidentSides(mesh, sides, named)
  _checkPeriodicPairs(mesh)
  return
end

# A periodic pair is two patches, each in one pair, of as many faces; whether one
# translation carries the first onto the second is found when the faces are.
function _checkPeriodicPairs(mesh::BlockMesh{D}) where {D}
  isempty(mesh.periodic) && return
  D > 1 || error("BlockMesh: a 1D mesh has no periodic pairing.")
  sizes, _ = _groupSizes(mesh)
  faces = Dict(sizes)
  seen  = Symbol[]
  for (a, b) in mesh.periodic
    for p in (a, b)
      haskey(faces, p) ||
        error("BlockMesh: the periodic pair (:", a, ", :", b, ") names :", p, ", which is not ",
              "a patch; a periodic pair names two patches.")
      p in seen && error("BlockMesh: patch :", p, " is paired periodically twice.")
      push!(seen, p)
    end
    faces[a] == faces[b] ||
      error("BlockMesh: the periodic patches :", a, " and :", b, " have ", faces[a], " and ",
            faces[b], " faces.")
  end
  return
end

# Every edge's division, once for the pair of corners it joins, read from the
# lower-numbered one: the block that first divides it, and its division.
function _edgeDivisions(mesh::BlockMesh{D}) where {D}
  divisions = Dict{Tuple{Int,Int},Tuple{Int,Vector{Float64}}}()
  for (b, block) in enumerate(mesh.blocks), (e, (la, lb)) in enumerate(BLOCK_EDGES[D])
    a = _edgeAxis(D, e)
    A, B = block.corners[la], block.corners[lb]
    lambda = gradedDivision(block.grading[a], block.cells[a])
    key    = A < B ? (A, B) : (B, A)
    canon  = A < B ? lambda : reversedDivision(lambda)
    if !haskey(divisions, key)
      divisions[key] = (b, canon)
      continue
    end
    b0, lambda0 = divisions[key]
    length(lambda0) == length(canon) ||
      error("BlockMesh: blocks ", b0, " and ", b, " share the edge from corner ", key[1],
            " to corner ", key[2], " and divide it into ", length(lambda0) - 1, " and ",
            length(canon) - 1, " cells.")
    maximum(abs, lambda0 .- canon) <= 1.0e-12 ||
      error("BlockMesh: blocks ", b0, " and ", b, " share the edge from corner ", key[1],
            " to corner ", key[2], " and grade it differently. A block that runs along it ",
            "the other way grades it by the inverse ratio, its sections reversed.")
  end
  return divisions
end

# Each curved edge by the pair of corners it joins: an edge some block has,
# stated once, with points of the mesh's dimension.
function _curvedEdges(mesh::BlockMesh{D}, divisions) where {D}
  curved = Dict{Tuple{Int,Int},BlockEdge}()
  extent = maximum(maximum(mesh.corners; dims = 1) .- minimum(mesh.corners; dims = 1))
  for e in mesh.edges
    key = e.a < e.b ? (e.a, e.b) : (e.b, e.a)
    haskey(divisions, key) ||
      error("BlockMesh: ", _edgeName(e), " joins corners that no block joins by an edge.")
    haskey(curved, key) &&
      error("BlockMesh: the edge from corner ", key[1], " to corner ", key[2], " is stated twice.")
    _checkCurve(mesh, e, extent)
    curved[key] = e
  end
  return curved
end

_edgeName(e::ArcEdge)      = string("the arc from corner ", e.a, " to corner ", e.b)
_edgeName(e::PolyLineEdge) = string("the polyline from corner ", e.a, " to corner ", e.b)
_edgeName(e::CurveEdge)    = string("the curve from corner ", e.a, " to corner ", e.b)

function _checkCurve(mesh::BlockMesh{D}, e::ArcEdge, extent) where {D}
  length(e.through) == D ||
    error("BlockMesh: ", _edgeName(e), " passes through a point of ", length(e.through),
          " coordinates in a ", D, "D mesh.")
  _arcFrame(mesh, e)
  return
end

function _checkCurve(mesh::BlockMesh{D}, e::PolyLineEdge, extent) where {D}
  size(e.points, 2) == D ||
    error("BlockMesh: ", _edgeName(e), " passes through points of ", size(e.points, 2),
          " coordinates in a ", D, "D mesh.")
  pts = _polyLinePoints(mesh, e)
  all(k -> norm(pts[k + 1] - pts[k]) > 1.0e-12 * extent, 1 : length(pts) - 1) ||
    error("BlockMesh: two consecutive points of ", _edgeName(e), " coincide.")
  return
end

function _checkCurve(mesh::BlockMesh{D}, e::CurveEdge, extent) where {D}
  for (s, c) in ((0.0, e.a), (1.0, e.b))
    x = e.x(s)
    length(x) == D ||
      error("BlockMesh: ", _edgeName(e), " gives points of ", length(x), " coordinates in a ",
            D, "D mesh.")
    maximum(abs(x[d] - mesh.corners[c, d]) for d = 1:D) <= 1.0e-9 * extent ||
      error("BlockMesh: ", _edgeName(e), " is at ", Tuple(x), " where s = ", s, ", and corner ",
            c, " is at ", Tuple(mesh.corners[c, :]), "; a curve starts at its corner a and ",
            "ends at its corner b.")
  end
  return
end

# An arc's circle, in three coordinates: its centre, the radius to corner 'a',
# the radius a quarter turn on towards the point it passes through, and the
# angle from 'a' to 'b' through that point. Corner a, the point and corner b
# run anticlockwise round the circle about their triangle's normal, so the
# angle is the one from 'a' to 'b' that way.
function _arcFrame(mesh::BlockMesh{D}, e::ArcEdge) where {D}
  padded(p) = SmallVec(ntuple(d -> d <= D ? Float64(p[d]) : 0.0, Val(3)))
  A, T, B = padded(_cornerPoint(mesh, e.a)), padded(e.through), padded(_cornerPoint(mesh, e.b))
  u, v = T - A, B - A
  N  = _cross(u, v)
  nn = dot(N, N)
  nn > (1.0e-10 * norm(u) * norm(v))^2 ||
    error("BlockMesh: ", _edgeName(e), " passes through ", Tuple(e.through),
          ", on the line through its corners, or on a corner.")
  centre = A + (dot(u, u) * _cross(v, N) + dot(v, v) * _cross(N, u)) / (2 * nn)
  r1 = A - centre
  r2 = _cross(N, r1) / sqrt(nn)
  rb = B - centre
  theta = atan(dot(rb, r2), dot(rb, r1))
  theta > 0 || (theta += 2pi)
  return centre, r1, r2, theta
end

_cross(a, b) = SmallVec(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

_polyLinePoints(mesh::BlockMesh{D}, e::PolyLineEdge) where {D} =
  vcat([_cornerPoint(mesh, e.a)], [SmallVec(ntuple(d -> e.points[k, d], Val(D))) for k in axes(e.points, 1)],
       [_cornerPoint(mesh, e.b)])

# A curved edge's points at the parameters 's', from its corner 'a'.
function _curvePoints(mesh::BlockMesh{D}, e::ArcEdge, s) where {D}
  centre, r1, r2, theta = _arcFrame(mesh, e)
  return [SmallVec(ntuple(d -> (centre + cos(theta * x) * r1 + sin(theta * x) * r2)[d], Val(D)))
          for x in s]
end

function _curvePoints(mesh::BlockMesh{D}, e::PolyLineEdge, s) where {D}
  pts   = _polyLinePoints(mesh, e)
  along = cumsum([0.0; [norm(pts[k + 1] - pts[k]) for k = 1 : lastindex(pts) - 1]])
  return map(s) do x
    at = x * along[end]
    k  = clamp(searchsortedlast(along, at), 1, lastindex(pts) - 1)
    pts[k] + (at - along[k]) / (along[k + 1] - along[k]) * (pts[k + 1] - pts[k])
  end
end

function _curvePoints(mesh::BlockMesh{D}, e::CurveEdge, s) where {D}
  return map(s) do x
    p = e.x(x)
    SmallVec(ntuple(d -> Float64(p[d]), Val(D)))
  end
end

# Every block side, keyed by its sorted corners, and the blocks it belongs to
# as (block, side).
function _blockSides(mesh::BlockMesh{D}) where {D}
  sides = Dict{Vector{Int},Vector{Tuple{Int,Int}}}()
  for (b, block) in enumerate(mesh.blocks), (s, corners) in enumerate(BLOCK_SIDES[D])
    key = sort!([block.corners[k] for k in corners])
    owners = get!(() -> Tuple{Int,Int}[], sides, key)
    push!(owners, (b, s))
    length(owners) <= 2 ||
      error("BlockMesh: the side with corners ", Tuple(key), " belongs to blocks ",
            join([o[1] for o in owners], ", ", " and "), "; a side joins two blocks at most.")
  end
  for (b, block) in enumerate(mesh.blocks), b2 = 1 : b - 1
    sort([block.corners...]) == sort([mesh.blocks[b2].corners...]) &&
      error("BlockMesh: blocks ", b2, " and ", b, " have the same corners.")
  end
  return sides
end

# Each patch's block sides as (block, side), in the order they are listed, and
# the name each named side has.
function _patchSides(mesh::BlockMesh, sides)
  named  = Dict{Vector{Int},Symbol}()
  result = Vector{Vector{Tuple{Int,Int}}}()
  for (k, (name, list)) in enumerate(mesh.patches)
    name == mesh.defaultPatch &&
      error("BlockMesh: a patch is named :", name, ", the name of the group of the faces no ",
            "patch names; give 'defaultPatch' another name.")
    any(p -> p.first == name, mesh.patches[1:k-1]) &&
      error("BlockMesh: two patches are named :", name, ".")
    resolved = Tuple{Int,Int}[]
    for c in list
      key    = sort(c)
      owners = get(sides, key, nothing)
      owners === nothing &&
        error("BlockMesh: patch :", name, " names the side ", Tuple(c), ", which is no block's.")
      length(owners) == 2 &&
        error("BlockMesh: patch :", name, " names the side ", Tuple(c), ", which lies between ",
              "blocks ", owners[1][1], " and ", owners[2][1], ".")
      haskey(named, key) &&
        error("BlockMesh: the side ", Tuple(c), " is named by :", named[key], " and by :",
              name, ".")
      named[key] = name
      push!(resolved, owners[1])
    end
    push!(result, resolved)
  end
  return result, named
end

# Two blocks meant to join share their corners. Boundary sides whose corners
# coincide but are different corners are refused, unless both are named: two
# named sides in one place are the two faces of a wall of no thickness.
function _checkCoincidentSides(mesh::BlockMesh{D}, sides, named) where {D}
  X = mesh.corners
  extent = maximum(maximum(X; dims = 1) .- minimum(X; dims = 1))
  tol    = 1.0e-9 * extent
  boundary = sort!([(owners[1], key) for (key, owners) in sides if length(owners) == 1])
  near(p, q) = all(d -> abs(X[p, d] - X[q, d]) <= tol, 1:D)
  coincide(k1, k2) = all(p -> any(q -> near(p, q), k2), k1)
  for i in eachindex(boundary), j = i + 1 : lastindex(boundary)
    (bi, si), ki = boundary[i]
    (bj, sj), kj = boundary[j]
    coincide(ki, kj) || continue
    haskey(named, ki) && haskey(named, kj) && continue
    error("BlockMesh: blocks ", bi, " and ", bj, " touch along a side, at corners ", Tuple(ki),
          " and ", Tuple(kj), ", but share no corners. Give the two blocks the same corners ",
          "to join them, or name both sides as the two faces of a wall.")
  end
  return
end

# An edge's points, read from its lower-numbered corner 'first': its division
# and its points, and the points' numbers once they are numbered.
struct BlockEdgePoints{D}
  first  :: Int
  lambda :: Vector{Float64}
  points :: Vector{SmallVec{D,Float64}}
  ids    :: Vector{Int}
end

@inline edgePoint(E::BlockEdgePoints, from, i) =
  from == E.first ? E.points[i + 1] : E.points[end - i]
@inline edgeLambda(E::BlockEdgePoints, from, i) =
  from == E.first ? E.lambda[i + 1] : 1.0 - E.lambda[end - i]

# A block face's points in its own frame: from its lowest-numbered corner
# 'corners[1]', the first axis towards the lower-numbered of that corner's two
# neighbours 'corners[2]', the opposite corner 'corners[3]', and the second
# axis towards 'corners[4]', so that the blocks either side read it alike.
struct BlockFacePoints{D}
  corners :: NTuple{4,Int}
  points  :: Matrix{SmallVec{D,Float64}}
  ids     :: Matrix{Int}
end

_cornerPoint(mesh::BlockMesh{D}, c) where {D} = SmallVec(d -> mesh.corners[c, d], Val(D))

# The Coons patch of four edges: B and T run along the first parameter at its
# two ends, L and R along the second, and the corners are where they meet.
@inline coonsPatch(xi, eta, B, T, L, R, c00, c10, c11, c01) =
  (1 - eta) * B + eta * T + (1 - xi) * L + xi * R -
  ((1 - xi) * (1 - eta) * c00 + xi * (1 - eta) * c10 + xi * eta * c11 + (1 - xi) * eta * c01)

# Every edge's points: on its curve where one is stated, read at the division
# from whichever end it was stated, and straight between its corners otherwise.
# The ends are the corners themselves.
function _edgePoints(mesh::BlockMesh{D}, divisions) where {D}
  curved = _curvedEdges(mesh, divisions)
  edges  = Dict{Tuple{Int,Int},BlockEdgePoints{D}}()
  for (key, (_, lambda)) in divisions
    a, b  = _cornerPoint(mesh, key[1]), _cornerPoint(mesh, key[2])
    n     = length(lambda) - 1
    curve = get(curved, key, nothing)
    inner = curve === nothing ? [a + lambda[i + 1] * (b - a) for i = 1 : n - 1] :
            _curvePoints(mesh, curve, [curve.a == key[1] ? lambda[i + 1] : 1.0 - lambda[i + 1]
                                       for i = 1 : n - 1])
    edges[key] = BlockEdgePoints{D}(key[1], lambda, vcat([a], inner, [b]), zeros(Int, n + 1))
  end
  return edges
end

@inline _edge(edges, A, B) = edges[A < B ? (A, B) : (B, A)]

# Every block face's points, in 3D: the Coons patch of its four edges in the
# face's own frame.
function _facePoints(mesh::BlockMesh{D}, edges) where {D}
  faces = Dict{NTuple{4,Int},BlockFacePoints{D}}()
  D == 3 || return faces
  for block in mesh.blocks, side in BLOCK_SIDES[3]
    cycle = ntuple(k -> block.corners[side[k]], 4)
    key   = _sortedKey(cycle)
    haskey(faces, key) && continue
    o, n1, opp, n2 = _faceFrame(cycle)
    Es, Et = _edge(edges, o, n1), _edge(edges, o, n2)
    Eu, Er = _edge(edges, n2, opp), _edge(edges, n1, opp)
    N1, N2 = length(Es.lambda) - 1, length(Et.lambda) - 1
    c00, c10, c11, c01 = (_cornerPoint(mesh, c) for c in (o, n1, opp, n2))
    points = fill(c00, N1 + 1, N2 + 1)
    for t = 1 : N2 - 1, s = 1 : N1 - 1
      points[s + 1, t + 1] =
        coonsPatch(edgeLambda(Es, o, s), edgeLambda(Et, o, t),
                   edgePoint(Es, o, s), edgePoint(Eu, n2, s), edgePoint(Et, o, t),
                   edgePoint(Er, n1, t), c00, c10, c11, c01)
    end
    faces[key] = BlockFacePoints{D}((o, n1, opp, n2), points, zeros(Int, N1 + 1, N2 + 1))
  end
  return faces
end

# A face's frame from its corners in the order they run round it.
function _faceFrame(cycle::NTuple{4,Int})
  k = argmin(cycle)
  prev, next = cycle[mod1(k - 1, 4)], cycle[mod1(k + 1, 4)]
  return (cycle[k], min(prev, next), cycle[mod1(k + 2, 4)], max(prev, next))
end

# A side's points sorted, the key that finds the side from either cell.
_sortedKey(t::NTuple{1,Int}) = t
_sortedKey(t::NTuple{2,Int}) = minmax(t[1], t[2])
function _sortedKey(t::NTuple{4,Int})
  a, b = minmax(t[1], t[2])
  c, d = minmax(t[3], t[4])
  a, c = minmax(a, c)
  b, d = minmax(b, d)
  b, c = minmax(b, c)
  return (a, b, c, d)
end

# Number the points block by block, the first axis fastest, each at its first
# appearance: a corner's, an edge's and a face's points are the entity's, made
# once, and a block's interior points are its own. Returns the points and,
# for each block, the numbers of its lattice of points.
function _numberPoints(mesh::BlockMesh{D}, edges, faces) where {D}
  cornerId = zeros(Int, size(mesh.corners, 1))
  points   = SmallVec{D,Float64}[]
  lattices = Array{Int,D}[]
  for block in mesh.blocks
    n      = block.cells
    lambda = ntuple(a -> gradedDivision(block.grading[a], n[a]), D)
    blockEdges = ntuple(e -> (_edge(edges, block.corners[BLOCK_EDGES[D][e][1]],
                                    block.corners[BLOCK_EDGES[D][e][2]]),
                              block.corners[BLOCK_EDGES[D][e][1]]), length(BLOCK_EDGES[D]))
    ids = zeros(Int, (n .+ 1)...)
    for I in CartesianIndices(ids)
      idx = ntuple(a -> I[a] - 1, D)
      ids[I] = _pointId!(points, cornerId, mesh, block, edges, faces, blockEdges, lambda, idx)
    end
    push!(lattices, ids)
  end
  return points, lattices
end

function _pointId!(points, cornerId, mesh::BlockMesh{D}, block, edges, faces, blockEdges, lambda,
                   idx) where {D}
  n     = block.cells
  atEnd = ntuple(a -> idx[a] == 0 || idx[a] == n[a], D)
  bits  = ntuple(a -> idx[a] == n[a] ? 1 : 0, D)
  nEnds = count(atEnd)
  if nEnds == D
    c = block.corners[_localCorner(bits)]
    if cornerId[c] == 0
      push!(points, _cornerPoint(mesh, c))
      cornerId[c] = length(points)
    end
    return cornerId[c]
  elseif D >= 2 && nEnds == D - 1
    a = findfirst(!, atEnd)
    A = block.corners[_localCorner(ntuple(d -> d == a ? 0 : bits[d], D))]
    B = block.corners[_localCorner(ntuple(d -> d == a ? 1 : bits[d], D))]
    E = _edge(edges, A, B)
    t = A == E.first ? idx[a] : n[a] - idx[a]
    if E.ids[t + 1] == 0
      push!(points, E.points[t + 1])
      E.ids[t + 1] = length(points)
    end
    return E.ids[t + 1]
  elseif D == 3 && nEnds == 1
    a = findfirst(atEnd)
    a1, a2 = a == 1 ? (2, 3) : a == 2 ? (1, 3) : (1, 2)
    corner(u, v) = block.corners[_localCorner(ntuple(d -> d == a1 ? u : d == a2 ? v : bits[d], 3))]
    q00, q10, q11, q01 = corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)
    F = faces[_sortedKey((q00, q10, q11, q01))]
    N1, N2 = size(F.ids, 1) - 1, size(F.ids, 2) - 1
    frame(q) = q == F.corners[1] ? (0, 0) : q == F.corners[2] ? (N1, 0) :
               q == F.corners[3] ? (N1, N2) : (0, N2)
    s00 = frame(q00)
    du  = (frame(q10) .- s00) .÷ n[a1]
    dv  = (frame(q01) .- s00) .÷ n[a2]
    s, t = s00 .+ idx[a1] .* du .+ idx[a2] .* dv
    if F.ids[s + 1, t + 1] == 0
      push!(points, F.points[s + 1, t + 1])
      F.ids[s + 1, t + 1] = length(points)
    end
    return F.ids[s + 1, t + 1]
  end
  push!(points, _interiorPoint(mesh, block, blockEdges, lambda, idx))
  return length(points)
end

# A block's interior point: in 1D on its edge; in 2D the Coons patch of its
# four edges; in 3D the transfinite interpolation from its twelve edges, the
# edges along each axis weighted bilinearly in the other two parameters, less
# twice the trilinear map of the corners.
function _interiorPoint(mesh::BlockMesh{1}, block, e, lambda, idx)
  return edgePoint(e[1][1], e[1][2], idx[1])
end

function _interiorPoint(mesh::BlockMesh{2}, block, e, lambda, idx)
  i, j  = idx
  xi, eta = lambda[1][i + 1], lambda[2][j + 1]
  c = ntuple(k -> _cornerPoint(mesh, block.corners[k]), 4)
  return coonsPatch(xi, eta, edgePoint(e[1]..., i), edgePoint(e[2]..., i),
                    edgePoint(e[3]..., j), edgePoint(e[4]..., j), c[1], c[2], c[3], c[4])
end

function _interiorPoint(mesh::BlockMesh{3}, block, e, lambda, idx)
  i, j, k = idx
  x, y, z = lambda[1][i + 1], lambda[2][j + 1], lambda[3][k + 1]
  c = ntuple(m -> _cornerPoint(mesh, block.corners[m]), 8)
  alongX = (1 - y) * (1 - z) * edgePoint(e[1]..., i) + y * (1 - z) * edgePoint(e[2]..., i) +
           y * z * edgePoint(e[3]..., i) + (1 - y) * z * edgePoint(e[4]..., i)
  alongY = (1 - x) * (1 - z) * edgePoint(e[5]..., j) + x * (1 - z) * edgePoint(e[6]..., j) +
           x * z * edgePoint(e[7]..., j) + (1 - x) * z * edgePoint(e[8]..., j)
  alongZ = (1 - x) * (1 - y) * edgePoint(e[9]..., k) + x * (1 - y) * edgePoint(e[10]..., k) +
           x * y * edgePoint(e[11]..., k) + (1 - x) * y * edgePoint(e[12]..., k)
  corners = (1 - x) * (1 - y) * (1 - z) * c[1] + x * (1 - y) * (1 - z) * c[2] +
            x * y * (1 - z) * c[3] + (1 - x) * y * (1 - z) * c[4] +
            (1 - x) * (1 - y) * z * c[5] + x * (1 - y) * z * c[6] +
            x * y * z * c[7] + (1 - x) * y * z * c[8]
  return alongX + alongY + alongZ - 2 * corners
end

# Each cell's corners' point numbers, in the order of a block's corners, block
# by block with the first axis fastest, and its block and place in it.
function _blockCells(mesh::BlockMesh{D}, lattices) where {D}
  NC    = 2^D
  cells = NTuple{NC,Int}[]
  place = Tuple{Int,NTuple{D,Int}}[]
  for (b, block) in enumerate(mesh.blocks)
    ids = lattices[b]
    for I in CartesianIndices(block.cells)
      push!(cells, ntuple(k -> ids[CartesianIndex(Tuple(I) .+ _cornerBits(Val(D), k))], NC))
      push!(place, (b, Tuple(I)))
    end
  end
  return cells, place
end

# A cell's volume from its corners, signed: positive when its corners run as a
# block's must.
function _signedVolume(::Val{1}, points, p)
  return points[p[2]][1] - points[p[1]][1]
end

function _signedVolume(::Val{2}, points, p)
  area = 0.0
  for k = 1 : 4
    a, b = points[p[k]], points[p[mod1(k + 1, 4)]]
    area += a[1] * b[2] - b[1] * a[2]
  end
  return area / 2
end

function _signedVolume(::Val{3}, points, p)
  ref = points[p[1]]
  volume = 0.0
  for side in BLOCK_SIDES[3]
    q = ntuple(k -> points[p[side[k]]] - ref, 4)
    d1, d2 = q[3] - q[1], q[4] - q[2]
    S = SmallVec((d1[2] * d2[3] - d1[3] * d2[2], d1[3] * d2[1] - d1[1] * d2[3],
                  d1[1] * d2[2] - d1[2] * d2[1])) / 2
    centre = (q[1] + q[2] + q[3] + q[4]) / 4
    volume += centre[1] * S[1] + centre[2] * S[2] + centre[3] * S[3]
  end
  return volume / 3
end

# Every cell has a positive volume. A block all of whose cells are negative
# runs the wrong way; otherwise its first cell without volume is named.
function _checkCellVolumes(mesh::BlockMesh{D}, points, cells, place) where {D}
  nBad  = zeros(Int, length(mesh.blocks))
  first = zeros(Int, length(mesh.blocks))
  for (c, p) in enumerate(cells)
    _signedVolume(Val(D), points, p) > 0 && continue
    b = place[c][1]
    nBad[b] += 1
    first[b] == 0 && (first[b] = c)
  end
  for (b, block) in enumerate(mesh.blocks)
    nBad[b] == 0 && continue
    nBad[b] == prod(block.cells) &&
      error("BlockMesh: block ", b, " is inside out: its corners ", block.corners, " run ",
            D == 1 ? "against the axis" : D == 2 ? "clockwise" : "left-handed",
            ". List them as blockMesh does: ",
            D == 1 ? "in increasing position." :
            D == 2 ? "anticlockwise." :
                     "the lower face anticlockwise seen from above, then the upper face over it.")
    c = first[b]
    error("BlockMesh: block ", b, "'s cell ", place[c][2], " has no volume (",
          _signedVolume(Val(D), points, cells[c]), "); the block's corners do not make a ",
          "convex shape, or its curved edges cross.")
  end
  return
end

# Where a boundary face comes in its block side, as blockMesh lists them: on a
# side across the first axis by the third index and then the second, across the
# second by the first and then the third, across the third by the first and
# then the second.
_sideFaceKey(s, i::NTuple{1,Int}) = ()
_sideFaceKey(s, i::NTuple{2,Int}) = _sideAxis(s) == 1 ? (i[2],) : (i[1],)
_sideFaceKey(s, i::NTuple{3,Int}) =
  _sideAxis(s) == 1 ? (i[3], i[2]) : _sideAxis(s) == 2 ? (i[1], i[3]) : (i[1], i[2])

# The faces, found from the cells: each cell side keyed by its sorted points, a
# key met twice an internal face owned by the first cell, once a boundary face.
# The internal faces come first, by owner and then neighbour, then each patch's
# faces in the order its sides are listed, each side's as blockMesh lists them,
# and last the faces no patch names, in the group 'defaultPatch', side by side
# block by block.
function _blockFaces(mesh::BlockMesh{D}, cells, place, patchSides) where {D}
  N = 2^(D - 1)
  facePoints = NTuple{N,Int}[]
  owner      = Int[]
  neighbour  = Int[]
  onSide     = Tuple{Int,Int}[]
  found      = Dict{NTuple{N,Int},Int}()
  sizehint!(found, D * length(cells) + length(cells))
  for (c, p) in enumerate(cells)
    b, i  = place[c]
    n     = mesh.blocks[b].cells
    for (s, side) in enumerate(BLOCK_SIDES[D])
      pts = ntuple(k -> p[side[k]], N)
      key = _sortedKey(pts)
      f   = get(found, key, 0)
      if f == 0
        push!(facePoints, pts)
        push!(owner, c)
        push!(neighbour, 0)
        a = _sideAxis(s)
        push!(onSide, i[a] == (_sideAtUpperEnd(s) ? n[a] : 1) ? (b, s) : (0, 0))
        found[key] = length(facePoints)
      else
        neighbour[f] == 0 ||
          error("BlockMesh: three cells share the side with points ", key, ".")
        neighbour[f] = c
      end
    end
  end

  internal = sort!([f for f in eachindex(neighbour) if neighbour[f] > 0];
                   by = f -> (owner[f], neighbour[f]))
  bySide = Dict{Tuple{Int,Int},Vector{Int}}()
  for f in eachindex(neighbour)
    neighbour[f] == 0 && push!(get!(() -> Int[], bySide, onSide[f]), f)
  end
  for ((b, s), list) in bySide
    sort!(list; by = f -> _sideFaceKey(s, place[owner[f]][2]))
  end
  order   = copy(internal)
  patches = Pair{Symbol,UnitRange{Int}}[]
  namedSides = Set{Tuple{Int,Int}}()
  for (k, (name, _)) in enumerate(mesh.patches)
    start = length(order) + 1
    for bs in patchSides[k]
      append!(order, bySide[bs])
      push!(namedSides, bs)
    end
    push!(patches, name => start : length(order))
  end
  start = length(order) + 1
  for b in eachindex(mesh.blocks), s in eachindex(BLOCK_SIDES[D])
    haskey(bySide, (b, s)) && !((b, s) in namedSides) && append!(order, bySide[(b, s)])
  end
  length(order) >= start && push!(patches, mesh.defaultPatch => start : length(order))
  return (faces = [collect(facePoints[f]) for f in order], owner = owner[order],
          neighbour = neighbour[internal], patches = patches)
end

# Each periodic pair's translation, the difference of the two patches' mean
# face centres, and the second patch's faces put in the order of the first's
# moved by it, which is the order the builder pairs them in. A face's centre
# here is the mean of its points, which a translation moves alike. A face of
# the first patch that the translation carries onto no face of the second, to
# a ten-thousandth of the face's size, is refused.
function _pairPeriodic!(mesh::BlockMesh, points, faces, owner, patches)
  ranges = Dict(patches)
  centre(f) = sum(points[p] for p in faces[f]) / length(faces[f])
  extent(f) = maximum(norm(points[p] - points[q]) for p in faces[f], q in faces[f])
  pairs = Pair{Tuple{Symbol,Symbol},Vector{Float64}}[]
  for (a, b) in mesh.periodic
    ra, rb = ranges[a], ranges[b]
    ca, cb = [centre(f) for f in ra], [centre(f) for f in rb]
    t      = sum(cb) / length(cb) - sum(ca) / length(ca)
    tol    = 1.0e-4 * minimum(extent(f) for f in ra)
    byX    = sortperm(cb; by = c -> c[1])
    xs     = [cb[k][1] for k in byX]
    used   = falses(length(rb))
    match  = zeros(Int, length(ra))
    for (i, c) in enumerate(ca)
      target = c + t
      for m = searchsortedfirst(xs, target[1] - tol) : searchsortedlast(xs, target[1] + tol)
        k = byX[m]
        if !used[k] && norm(cb[k] - target) <= tol
          match[i], used[k] = k, true
          break
        end
      end
      match[i] > 0 ||
        error("BlockMesh: the periodic patches :", a, " and :", b, " are not one translation ",
              "apart: the face of :", a, " at ", Tuple(c), " moved by ", Tuple(t), ", the ",
              "difference of their centres, is no face of :", b, ".")
    end
    faces[rb] = faces[rb][match]
    owner[rb] = owner[rb][match]
    push!(pairs, (a, b) => collect(t))
  end
  return pairs
end

# The builder's lists for a mesh of blocks: its points, one row each; its faces,
# the internal ones first; every face's owner and every internal face's
# neighbour; the patches as ranges of the boundary faces; and the periodic
# pairs with their translations.
function blockMeshLists(mesh::BlockMesh{D}) where {D}
  edges = _edgePoints(mesh, _edgeDivisions(mesh))
  faces = _facePoints(mesh, edges)
  points, lattices = _numberPoints(mesh, edges, faces)
  cells, place     = _blockCells(mesh, lattices)
  _checkCellVolumes(mesh, points, cells, place)
  patchSides, _ = _patchSides(mesh, _blockSides(mesh))
  f = _blockFaces(mesh, cells, place, patchSides)
  periodic = _pairPeriodic!(mesh, points, f.faces, f.owner, f.patches)
  X = [points[p][d] for p in eachindex(points), d = 1:D]
  return (points = X, faces = CSRList(f.faces), owner = f.owner, neighbour = f.neighbour,
          patches = f.patches, periodic = periodic)
end

"""
    UnstructGrid(mesh::BlockMesh; haloDepth = 2, area = nothing, cellOrder = GivenOrder())

The grid of a mesh of blocks: each patch a group of its name, and the faces no
patch names the group `mesh.defaultPatch`. With periodic pairs it is the
periodic mesh's one-rank piece, reaching across each pair through a halo
`haloDepth` deep. In 1D it is a duct, `area` its cross-section. `cellOrder`
renumbers the cells, as `UnstructGrid` has it.
"""
function UnstructGrid(mesh::BlockMesh; haloDepth::Integer = 2, area = nothing,
                      cellOrder::CellOrdering = GivenOrder())
  l = blockMeshLists(mesh)
  return UnstructGrid(l.points, l.faces, l.owner, l.neighbour, l.patches;
                      periodic = l.periodic, haloDepth = haloDepth, area = area,
                      cellOrder = cellOrder)
end

# The faces a block side holds, and the boundary faces of the whole mesh by
# group, as the grid will have them.
_sideFaces(block::MeshBlock{D}, s) where {D} =
  prod((block.cells[a] for a = 1:D if a != _sideAxis(s)); init = 1)

function _groupSizes(mesh::BlockMesh)
  sides = _blockSides(mesh)
  patchSides, named = _patchSides(mesh, sides)
  sizes = [name => sum(_sideFaces(mesh.blocks[b], s) for (b, s) in list; init = 0)
           for ((name, _), list) in zip(mesh.patches, patchSides)]
  rest = sum(_sideFaces(mesh.blocks[o[1][1]], o[1][2])
             for (key, o) in sides if length(o) == 1 && !haskey(named, key); init = 0)
  return sizes, rest
end

_edgeDetail(e::ArcEdge)      = string(" through ", Tuple(e.through))
_edgeDetail(e::PolyLineEdge) = string(" through ", size(e.points, 1), size(e.points, 1) == 1 ? " point" : " points")
_edgeDetail(e::CurveEdge)    = ""

_gradingText(g::Grading) =
  length(g.sections) == 1 ? string(g.sections[1][3]) :
  "[" * join(("(" * join(s, ", ") * ")" for s in g.sections), ", ") * "]"

Base.show(io::IO, mesh::BlockMesh{D}) where {D} =
  print(io, "BlockMesh(", D, "D, ", length(mesh.blocks), length(mesh.blocks) == 1 ? " block, " : " blocks, ",
        sum(prod(b.cells) for b in mesh.blocks), " cells)")

function Base.show(io::IO, ::MIME"text/plain", mesh::BlockMesh{D}) where {D}
  nb = length(mesh.blocks)
  println(io, D, "D BlockMesh: ", size(mesh.corners, 1), " corners, ", nb,
          nb == 1 ? " block, " : " blocks, ", sum(prod(b.cells) for b in mesh.blocks), " cells")
  for (b, block) in enumerate(mesh.blocks)
    print(io, "  block ", b, ": corners ", block.corners, ", ", join(block.cells, " x "), " cells")
    all(g -> g.sections == [(1.0, 1.0, 1.0)], block.grading) ||
      print(io, ", grading (", join((_gradingText(g) for g in block.grading), ", "), ")")
    println(io)
  end
  for e in mesh.edges
    println(io, "  ", _edgeName(e), _edgeDetail(e))
  end
  sizes, rest = _groupSizes(mesh)
  partner = Dict([[a => b for (a, b) in mesh.periodic]; [b => a for (a, b) in mesh.periodic]])
  for (name, n) in sizes
    println(io, "  :", name, ", ", n, " faces", haskey(partner, name) ?
                string(", periodic with :", partner[name]) : "")
  end
  print(io, "  :", mesh.defaultPatch, ", ", rest, " faces", rest > 0 ? ", which no patch names" : "")
end
