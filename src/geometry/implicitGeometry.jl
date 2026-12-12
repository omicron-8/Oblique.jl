# Implicit geometry. A solid has phi(x) < 0, and grad(phi) points out of it.
# The geometry is mesh-independent and shared by ghost-cell and cut-cell walls.
# signedDistance returns distance only; probe returns distance, normal and tag
# in one traversal. All geometry objects are isbits and allocation-free.

# Surface tags are Int8 values. One is the unnamed default, and zero means no tag.
const DEFAULT_TAG = Int8(1)

@inline function _tag(tag::Integer)
  1 <= tag <= 127 ||
    error("surface tag ", tag, " out of range: tags are Int8 in 1:127, and 1 ",
          "is the default for a geometry with one named surface.")
  return Int8(tag)
end


# Surface probe result, stored as isbits for register return.
struct SurfaceProbe{D,T}
  distance :: T
  normal   :: SmallVec{D,T}   # unit, pointing OUT of the solid
  tag      :: Int8
end

# Reflect a probe for a complement or difference. Keep the tag because a
# removed primitive still supplies the resulting surface.
@inline _negate(p::SurfaceProbe) = SurfaceProbe(-p.distance, -p.normal, p.tag)

# Break ties toward the first operand for deterministic rebuilds across ranks.
@inline _pickMin(a::SurfaceProbe, b::SurfaceProbe) = a.distance <= b.distance ? a : b
@inline _pickMax(a::SurfaceProbe, b::SurfaceProbe) = a.distance >= b.distance ? a : b


# Geometry interface.

"""
    signedDistance(geom, x, t = 0.0)

The signed distance from the point `x` to the body's surface: negative inside
the solid, positive in the fluid. A combined body's is a bound on the distance
near a join, exact in its sign.
"""
signedDistance(g::ImplicitGeometry, x, t) =
  error("signedDistance not implemented for ", typeof(g))

# Distance, normal and tag in one traversal.
probe(g::ImplicitGeometry, x, t) =
  error("probe not implemented for ", typeof(g))

# Time may be omitted for the currently supported static bodies.
@inline signedDistance(g::ImplicitGeometry{D}, x) where {D} = signedDistance(g, x, 0.0)
@inline probe(g::ImplicitGeometry{D}, x) where {D}          = probe(g, x, 0.0)

@inline function distanceTag(g::ImplicitGeometry, x, t = 0.0)
  p = probe(g, x, t)
  return (p.distance, p.tag)
end

@inline surfaceTag(g::ImplicitGeometry, x, t = 0.0)    = probe(g, x, t).tag
@inline surfaceNormal(g::ImplicitGeometry, x, t = 0.0) = probe(g, x, t).normal

# Include the boundary in the solid so a surface on a cell face is classified
# consistently across ranks.
@inline isInside(g::ImplicitGeometry, x, t = 0.0) = signedDistance(g, x, t) <= 0


# Lipschitz bound |phi(x) - phi(y)| <= L*|x - y|. Closed-form geometries use
# L = 1; SampledGeometry provides a measured bound.
@inline lipschitzConstant(::ImplicitGeometry) = 1.0

# Sorted list of tags the geometry can emit, used to validate name tables early.
function tagsUsed(g::ImplicitGeometry)
  out = Int8[]
  _collectTags!(out, g)
  return sort!(unique!(out))
end

_collectTags!(out, g::ImplicitGeometry) =
  error("_collectTags! not implemented for ", typeof(g))


# Small isbits matrix helpers for rotations in one to three dimensions.

# Use a plain function to avoid boxing a loop variable captured by a closure.
@inline function _argmaxSV(v::SmallVec{D}) where {D}
  k = 1
  for d = 2:D
    v[d] > v[k] && (k = d)
  end
  return k
end

@inline _matVec(rows::SmallVec{D,SmallVec{D,T}}, v) where {D,T} =
  SmallVec(i -> dot(rows[i], v), Val(D))

@inline _matTVec(rows::SmallVec{D,SmallVec{D,T}}, v) where {D,T} =
  SmallVec(i -> sum(ntuple(j -> rows[j][i] * v[j], Val(D))), Val(D))

# Counter-clockwise rotation about the origin, stored by rows.
function rotation2D(theta::Real)
  c, s = cos(float(theta)), sin(float(theta))
  return SmallVec(SmallVec(c, -s), SmallVec(s, c))
end

# Rotation about 'axis', which need not be normalised, stored by rows.
function rotation3D(axis::AbstractVector, theta::Real)
  length(axis) == 3 || error("rotation3D needs a 3-vector axis, got length ", length(axis))
  n = SmallVec(float.(collect(axis)))
  len = sqrt(dot(n, n))
  len > 0 || error("rotation3D axis must be non-zero")
  n = n / len
  c, s, C = cos(float(theta)), sin(float(theta)), 1 - cos(float(theta))
  return SmallVec(
    SmallVec(c + n[1]*n[1]*C,       n[1]*n[2]*C - n[3]*s, n[1]*n[3]*C + n[2]*s),
    SmallVec(n[2]*n[1]*C + n[3]*s,  c + n[2]*n[2]*C,      n[2]*n[3]*C - n[1]*s),
    SmallVec(n[3]*n[1]*C - n[2]*s,  n[3]*n[2]*C + n[1]*s, c + n[3]*n[3]*C))
end


# Primitive exact signed-distance functions.

"""
    Halfspace(point, normal; tag = 1)

The solid on the side of the plane through `point` away from `normal`, which
points into the fluid. Intersections of half-spaces make wedges and slabs.
"""
struct Halfspace{D,T} <: ImplicitGeometry{D}
  point  :: SmallVec{D,T}
  normal :: SmallVec{D,T}    # unit, pointing out of the solid
  tag    :: Int8
end

function Halfspace(point::AbstractVector, normal::AbstractVector; tag::Integer = DEFAULT_TAG)
  p = SmallVec(float.(collect(point)))
  n = SmallVec(float.(collect(normal)))
  length(p) == length(n) ||
    error("Halfspace: point has length ", length(p), " and normal ", length(n))
  len = sqrt(dot(n, n))
  len > 0 || error("Halfspace: normal must be non-zero")
  n = n / len                      # normalised here so the SDF is exact
  return Halfspace{length(p),eltype(p)}(p, n, _tag(tag))
end

@inline signedDistance(g::Halfspace, x, t) = dot(g.normal, SmallVec(x) - g.point)

@inline probe(g::Halfspace{D,T}, x, t) where {D,T} =
  SurfaceProbe{D,T}(signedDistance(g, x, t), g.normal, g.tag)

_collectTags!(out, g::Halfspace) = push!(out, g.tag)

# Sphere, disc, or interval depending on dimension.

"""
    Sphere(centre, radius; tag = 1)

A solid ball, a disc in 2D, of `radius` about `centre`.
"""
struct Sphere{D,T} <: ImplicitGeometry{D}
  centre :: SmallVec{D,T}
  radius :: T
  tag    :: Int8
end

function Sphere(centre::AbstractVector, radius::Real; tag::Integer = DEFAULT_TAG)
  c = SmallVec(float.(collect(centre)))
  radius > 0 || error("Sphere: radius must be positive, got ", radius)
  return Sphere{length(c),eltype(c)}(c, eltype(c)(radius), _tag(tag))
end

@inline function signedDistance(g::Sphere, x, t)
  d = SmallVec(x) - g.centre
  return sqrt(dot(d, d)) - g.radius
end

@inline function probe(g::Sphere{D,T}, x, t) where {D,T}
  d = SmallVec(x) - g.centre
  r = sqrt(dot(d, d))
  # Use +e_1 at the centre, where the normal is undefined.
  n = r > 0 ? d / r : SmallVec(i -> T(i == 1), Val(D))
  return SurfaceProbe{D,T}(r - g.radius, n, g.tag)
end

_collectTags!(out, g::Sphere) = push!(out, g.tag)

# Axis-aligned box with an exact signed-distance function.

"""
    Box(lo, hi; tag = 1)

A solid axis-aligned box from the corner `lo` to the corner `hi`.
"""
struct Box{D,T} <: ImplicitGeometry{D}
  lo  :: SmallVec{D,T}
  hi  :: SmallVec{D,T}
  tag :: Int8
end

function Box(lo::AbstractVector, hi::AbstractVector; tag::Integer = DEFAULT_TAG)
  l = SmallVec(float.(collect(lo)))
  h = SmallVec(float.(collect(hi)))
  length(l) == length(h) ||
    error("Box: lo has length ", length(l), " and hi ", length(h))
  all(h[d] > l[d] for d in eachindex(l)) ||
    error("Box: hi must exceed lo in every direction, got lo = ", l, " hi = ", h)
  return Box{length(l),eltype(l)}(l, h, _tag(tag))
end

@inline _boxMid(g::Box, d::Int) = 0.5 * (g.lo[d] + g.hi[d])

# Side of the box mid-plane, as the +/-1 sign of the outward normal.
@inline _boxSgn(g::Box{D,T}, x, d::Int) where {D,T} =
  x[d] >= _boxMid(g, d) ? one(T) : -one(T)

# q[d] is positive outside the slab and gives the distance in direction d.
@inline _boxQ(g::Box{D}, x) where {D} =
  SmallVec(d -> abs(x[d] - _boxMid(g, d)) - 0.5*(g.hi[d] - g.lo[d]), Val(D))

@inline function signedDistance(g::Box{D,T}, x, t) where {D,T}
  q    = _boxQ(g, x)
  outq = SmallVec(d -> max(q[d], zero(T)), Val(D))
  return sqrt(dot(outq, outq)) + min(maximum(q), zero(T))
end

# Keep the branches separate so captured variables remain allocation-free.
@inline function _boxNormal(g::Box{D,T}, x, q, outq, len) where {D,T}
  if len > 0
    # Outside: point along the components beyond the box.
    return SmallVec(d -> outq[d] * _boxSgn(g, x, d) / len, Val(D))
  end
  # Inside: the nearest face has the largest, least-negative q.
  k = _argmaxSV(q)
  return SmallVec(d -> d == k ? _boxSgn(g, x, d) : zero(T), Val(D))
end

@inline function probe(g::Box{D,T}, x, t) where {D,T}
  q    = _boxQ(g, x)
  outq = SmallVec(d -> max(q[d], zero(T)), Val(D))
  len  = sqrt(dot(outq, outq))
  n    = _boxNormal(g, x, q, outq, len)
  return SurfaceProbe{D,T}(len + min(maximum(q), zero(T)), n, g.tag)
end

_collectTags!(out, g::Box) = push!(out, g.tag)

# Infinite cylinder along one axis, circular in the others. Intersect with two
# halfspaces to cap it. In 2D it degenerates to a slab.

"""
    Cylinder(centre, radius, axis; tag = 1)

A solid cylinder of `radius` about the line through `centre` along the axis
`axis`, infinite along it; intersect it with half-spaces to cap it. In 2D it is
a slab.
"""
struct Cylinder{D,T} <: ImplicitGeometry{D}
  centre :: SmallVec{D,T}    # the component along 'axis' is not read
  radius :: T
  axis   :: Int64
  tag    :: Int8
end

function Cylinder(centre::AbstractVector, radius::Real, axis::Integer;
                  tag::Integer = DEFAULT_TAG)
  c = SmallVec(float.(collect(centre)))
  radius > 0 || error("Cylinder: radius must be positive, got ", radius)
  1 <= axis <= length(c) ||
    error("Cylinder: axis ", axis, " out of range for a ", length(c), "D geometry")
  return Cylinder{length(c),eltype(c)}(c, eltype(c)(radius), Int64(axis), _tag(tag))
end

# Offset with the axial component removed, shared by distance and normal.
@inline _cylD(g::Cylinder{D,T}, x) where {D,T} =
  SmallVec(d -> d == g.axis ? zero(T) : x[d] - g.centre[d], Val(D))

@inline function signedDistance(g::Cylinder, x, t)
  d = _cylD(g, x)
  return sqrt(dot(d, d)) - g.radius
end

@inline function probe(g::Cylinder{D,T}, x, t) where {D,T}
  d = _cylD(g, x)
  r = sqrt(dot(d, d))
  n = r > 0 ? d / r : SmallVec(i -> T(i == (g.axis == 1 ? 2 : 1)), Val(D))
  return SurfaceProbe{D,T}(r - g.radius, n, g.tag)
end

_collectTags!(out, g::Cylinder) = push!(out, g.tag)


# Constructive-solid-geometry combinators. The same min/max recursion computes
# distance and selects the winning surface tag. Operands must have equal dimension.

@inline _checkD(D, g, what) =
  g isa ImplicitGeometry{D} ||
    error(what, ": operands disagree on dimension -- expected ImplicitGeometry{",
          D, "}, got ", typeof(g))

# Union: the solid is either body, phi = min.

"""
    CSGUnion(a, b, ...)

The solid that is in any of the bodies. A point on its surface takes the tag of
the body whose surface it is.
"""
struct CSGUnion{D,A,B} <: ImplicitGeometry{D}
  a :: A
  b :: B
end

function CSGUnion(a::ImplicitGeometry{D}, b::ImplicitGeometry) where {D}
  _checkD(D, b, "CSGUnion")
  return CSGUnion{D,typeof(a),typeof(b)}(a, b)
end

CSGUnion(a, b, rest...) = CSGUnion(CSGUnion(a, b), rest...)

@inline signedDistance(g::CSGUnion, x, t) =
  min(signedDistance(g.a, x, t), signedDistance(g.b, x, t))

@inline probe(g::CSGUnion, x, t) = _pickMin(probe(g.a, x, t), probe(g.b, x, t))

_collectTags!(out, g::CSGUnion) = (_collectTags!(out, g.a); _collectTags!(out, g.b))

# Intersection: the solid is both bodies, phi = max.

"""
    CSGIntersect(a, b)

The solid that is in both bodies.
"""
struct CSGIntersect{D,A,B} <: ImplicitGeometry{D}
  a :: A
  b :: B
end

function CSGIntersect(a::ImplicitGeometry{D}, b::ImplicitGeometry) where {D}
  _checkD(D, b, "CSGIntersect")
  return CSGIntersect{D,typeof(a),typeof(b)}(a, b)
end

CSGIntersect(a, b, rest...) = CSGIntersect(CSGIntersect(a, b), rest...)

@inline signedDistance(g::CSGIntersect, x, t) =
  max(signedDistance(g.a, x, t), signedDistance(g.b, x, t))

@inline probe(g::CSGIntersect, x, t) = _pickMax(probe(g.a, x, t), probe(g.b, x, t))

_collectTags!(out, g::CSGIntersect) = (_collectTags!(out, g.a); _collectTags!(out, g.b))


"""
    CSGDiff(a, b)

The solid `a` with `b` removed. The surface `b` leaves keeps `b`'s tag, so a
hole and the outer surface can take different conditions.
"""
struct CSGDiff{D,A,B} <: ImplicitGeometry{D}
  a :: A
  b :: B
end

function CSGDiff(a::ImplicitGeometry{D}, b::ImplicitGeometry) where {D}
  _checkD(D, b, "CSGDiff")
  return CSGDiff{D,typeof(a),typeof(b)}(a, b)
end

@inline signedDistance(g::CSGDiff, x, t) =
  max(signedDistance(g.a, x, t), -signedDistance(g.b, x, t))

@inline probe(g::CSGDiff, x, t) = _pickMax(probe(g.a, x, t), _negate(probe(g.b, x, t)))

_collectTags!(out, g::CSGDiff) = (_collectTags!(out, g.a); _collectTags!(out, g.b))


"""
    CSGComplement(a)

The outside of `a` as the solid, its inside as the fluid: the flow inside a
pipe is the complement of a cylinder.
"""
struct CSGComplement{D,A} <: ImplicitGeometry{D}
  a :: A
end

CSGComplement(a::ImplicitGeometry{D}) where {D} = CSGComplement{D,typeof(a)}(a)

@inline signedDistance(g::CSGComplement, x, t) = -signedDistance(g.a, x, t)
@inline probe(g::CSGComplement, x, t)          = _negate(probe(g.a, x, t))

_collectTags!(out, g::CSGComplement) = _collectTags!(out, g.a)


"""
    Tagged(geom, tag)

`geom` with every point of its surface tagged `tag`, overriding the tags
inside it. `embedBoundary!` and `CartesianGridBlocked` map tags to boundary
groups by their `names`, so one body can carry several surfaces.
"""
struct Tagged{D,A} <: ImplicitGeometry{D}
  a   :: A
  tag :: Int8
end

Tagged(a::ImplicitGeometry{D}, tag::Integer) where {D} =
  Tagged{D,typeof(a)}(a, _tag(tag))

@inline signedDistance(g::Tagged, x, t) = signedDistance(g.a, x, t)

@inline function probe(g::Tagged{D}, x, t) where {D}
  p = probe(g.a, x, t)
  return SurfaceProbe(p.distance, p.normal, g.tag)
end

_collectTags!(out, g::Tagged) = push!(out, g.tag)


"""
    Translated(geom, shift)

`geom` moved by the vector `shift`.
"""
struct Translated{D,T,A} <: ImplicitGeometry{D}
  a     :: A
  shift :: SmallVec{D,T}

  Translated{D,T,A}(a, shift) where {D,T,A} = new{D,T,A}(a, shift)
end

function Translated(a::ImplicitGeometry{D}, shift::AbstractVector) where {D}
  s = SmallVec(float.(collect(shift)))
  length(s) == D ||
    error("Translated: shift has length ", length(s), " for a ", D, "D geometry")
  return Translated{D,eltype(s),typeof(a)}(a, s)
end

@inline signedDistance(g::Translated, x, t) = signedDistance(g.a, SmallVec(x) - g.shift, t)
@inline probe(g::Translated, x, t)          = probe(g.a, SmallVec(x) - g.shift, t)

_collectTags!(out, g::Translated) = _collectTags!(out, g.a)


"""
    Rotated(geom, rows, centre)

`geom` turned about `centre` by the rotation whose matrix has the given rows.
The matrix must be orthogonal with determinant one.
"""
struct Rotated{D,T,A} <: ImplicitGeometry{D}
  a      :: A
  rows   :: SmallVec{D,SmallVec{D,T}}   # rows of R
  centre :: SmallVec{D,T}

  # Suppress the generated default, as for Translated.
  Rotated{D,T,A}(a, rows, centre) where {D,T,A} = new{D,T,A}(a, rows, centre)
end

function Rotated(a::ImplicitGeometry{D}, rows, centre::AbstractVector) where {D}
  R = rows isa SmallVec ? rows : SmallVec([SmallVec(float.(collect(r))) for r in rows])
  c = SmallVec(float.(collect(centre)))
  length(R) == D && all(length(R[i]) == D for i = 1:D) ||
    error("Rotated: expected a ", D, "x", D, " matrix as ", D, " rows")
  length(c) == D ||
    error("Rotated: centre has length ", length(c), " for a ", D, "D geometry")

  # Check R'R = I once, within tolerance.
  for i = 1:D, j = 1:D
    want = i == j ? 1.0 : 0.0
    got  = sum(R[k][i] * R[k][j] for k = 1:D)
    abs(got - want) < 1e-12 ||
      error("Rotated: the matrix is not orthogonal -- (R'R)[", i, ",", j, "] = ",
            got, ", expected ", want, ". A signed distance survives a rotation ",
            "and not a shear or a scaling.")
  end
  return Rotated{D,eltype(c),typeof(a)}(a, R, c)
end

@inline _toLocal(g::Rotated, x) = _matTVec(g.rows, SmallVec(x) - g.centre) + g.centre

@inline signedDistance(g::Rotated, x, t) = signedDistance(g.a, _toLocal(g, x), t)

@inline function probe(g::Rotated, x, t)
  p = probe(g.a, _toLocal(g, x), t)
  return SurfaceProbe(p.distance, _matVec(g.rows, p.normal), p.tag)
end

_collectTags!(out, g::Rotated) = _collectTags!(out, g.a)


# Min, max, negation and rotation preserve the maximum Lipschitz bound.
@inline lipschitzConstant(g::CSGUnion) =
  max(lipschitzConstant(g.a), lipschitzConstant(g.b))
@inline lipschitzConstant(g::CSGIntersect) =
  max(lipschitzConstant(g.a), lipschitzConstant(g.b))
@inline lipschitzConstant(g::CSGDiff) =
  max(lipschitzConstant(g.a), lipschitzConstant(g.b))
@inline lipschitzConstant(g::CSGComplement) = lipschitzConstant(g.a)
@inline lipschitzConstant(g::Tagged)        = lipschitzConstant(g.a)
@inline lipschitzConstant(g::Translated)    = lipschitzConstant(g.a)
# Rotation is an isometry and does not change the bound.
@inline lipschitzConstant(g::Rotated)       = lipschitzConstant(g.a)


# Sampled geometry from a level-set array on a uniform grid. The array is
# replicated on every rank so re-embedding remains local and decomposition
# stays bit-identical to serial. Its limits are in docs/src/methods/embedded.md.
struct SampledGeometry{D,T,AT,TT} <: ImplicitGeometry{D}
  phi   :: AT                    # D-dimensional array of samples
  tags  :: TT                    # the same shape, Int8 -- or 'nothing'
  x0    :: SmallVec{D,T}         # the centre of sample [1,1,...]
  h     :: SmallVec{D,T}         # sample spacing per axis
  n     :: SmallVec{D,Int64}     # samples per axis
  lip   :: T                     # measured bound on |grad| of the interpolant
  tag   :: Int8                  # what an untagged field reports

  # Suppress the generated default to avoid ambiguity with the checked constructor.
  SampledGeometry{D,T,AT,TT}(phi, tags, x0, h, n, lip, tag) where {D,T,AT,TT} =
    new{D,T,AT,TT}(phi, tags, x0, h, n, lip, tag)
end

"""
    SampledGeometry(phi, x0, x1; tags = nothing, tag = 1)

A body from a level set sampled on a uniform lattice: `phi` a `D`-dimensional
array of signed distances, negative in the solid, `x0` and `x1` the
coordinates of the first and last samples, which are points rather than cells,
and `tags`, if given, an array of the same shape naming the nearest surface at
each sample. Between samples it is multilinear, its normal the interpolant's
own gradient, so a feature thinner than the spacing is not in it. The body must
lie strictly inside the sampled box. It is replicated on every rank.

```julia
phi  = [hypot(x - 0.5, y - 0.5) - 0.2 for x in range(0, 1, 65), y in range(0, 1, 65)]
body = Oblique.SampledGeometry(phi, [0.0, 0.0], [1.0, 1.0])
```
"""
function SampledGeometry(phi::AbstractArray, x0::AbstractVector, x1::AbstractVector;
                         tags = nothing, tag::Integer = DEFAULT_TAG)
  D = ndims(phi)
  a = SmallVec(float.(collect(x0)))
  b = SmallVec(float.(collect(x1)))
  length(a) == D && length(b) == D ||
    error("SampledGeometry: phi is ", D, "-dimensional and x0/x1 have lengths ",
          length(a), " and ", length(b))
  all(size(phi, d) >= 2 for d = 1:D) ||
    error("SampledGeometry: every axis needs at least 2 samples, got ", size(phi))
  all(b[d] > a[d] for d = 1:D) ||
    error("SampledGeometry: x1 must exceed x0 in every direction, got x0 = ",
          a, " x1 = ", b)
  if tags !== nothing
    size(tags) == size(phi) ||
      error("SampledGeometry: the tag field is ", size(tags),
            " and the level set ", size(phi), " -- they must agree")
    for v in tags
      _tag(v)
    end
  end

  nn = SmallVec(d -> Int64(size(phi, d)), Val(D))
  hh = SmallVec(d -> (b[d] - a[d]) / (nn[d] - 1), Val(D))

  # The body must stay inside the sampled box because exterior extension assumes
  # the nearest surface point is internal.
  _checkSampledBorder(phi, Val(D))

  lip = _measureLipschitz(phi, hh, Val(D))

  T = Float64
  return SampledGeometry{D,T,typeof(phi),typeof(tags)}(
      phi, tags, a, hh, nn, T(lip), _tag(tag))
end

# Require every sample on the box boundary to be strictly positive.
function _checkSampledBorder(phi::AbstractArray, ::Val{D}) where {D}
  worst = Inf
  where = nothing
  for I in CartesianIndices(phi)
    onEdge = any(d -> I[d] == 1 || I[d] == size(phi, d), 1:D)
    onEdge || continue
    if phi[I] < worst
      worst = phi[I]
      where = I
    end
  end
  worst > 0 ||
    error("SampledGeometry: the body reaches the edge of the sampled box -- ",
          "phi = ", worst, " at sample ", Tuple(where), ". Sample a larger box: ",
          "outside it the field is extended by distance from the box, which is ",
          "only right when the surface is inside.")
  return
end

# Bound |grad| by the largest axis difference quotient of the multilinear
# interpolant. Clamp the measured bound to at least one so classification can
# only widen its sampling band.
function _measureLipschitz(phi::AbstractArray, h, ::Val{D}) where {D}
  s = 0.0
  for d = 1:D
    m = 0.0
    for I in CartesianIndices(phi)
      I[d] < size(phi, d) || continue
      J = I + CartesianIndex(ntuple(k -> k == d ? 1 : 0, Val(D)))
      m = max(m, abs(phi[J] - phi[I]))
    end
    s += (m / h[d])^2
  end
  return max(1.0, sqrt(s))
end

# Cell containing a point and its interpolation weight along each axis.
# Clamp the index to the last full cell for points outside the sampled box.
@inline function _sampleCell(g::SampledGeometry{D,T}, x) where {D,T}
  i = SmallVec(d -> min(max(floor(Int64, (x[d] - g.x0[d]) / g.h[d]) + 1, 1),
                        g.n[d] - 1), Val(D))
  w = SmallVec(d -> min(max((x[d] - g.x0[d]) / g.h[d] - (i[d] - 1),
                            zero(T)), one(T)), Val(D))
  return i, w
end

# Clamp a point into the sampled box and return the displacement in one pass.
@inline function _clampToBox(g::SampledGeometry{D,T}, x) where {D,T}
  c = SmallVec(d -> min(max(x[d], g.x0[d]),
                        g.x0[d] + (g.n[d] - 1) * g.h[d]), Val(D))
  d2 = zero(T)
  for d = 1:D
    d2 += (x[d] - c[d])^2
  end
  return c, sqrt(d2)
end

# Multilinear interpolation specialised by dimension to avoid runtime-D
# allocations and type instability.
@inline _lerp(a, b, w) = a + w * (b - a)

@inline _interp(g::SampledGeometry{1}, i, w) =
  _lerp(g.phi[i[1]], g.phi[i[1]+1], w[1])

@inline function _interp(g::SampledGeometry{2}, i, w)
  a = _lerp(g.phi[i[1],   i[2]],   g.phi[i[1]+1, i[2]],   w[1])
  b = _lerp(g.phi[i[1],   i[2]+1], g.phi[i[1]+1, i[2]+1], w[1])
  return _lerp(a, b, w[2])
end

@inline function _interp(g::SampledGeometry{3}, i, w)
  a = _lerp(g.phi[i[1],   i[2],   i[3]],   g.phi[i[1]+1, i[2],   i[3]],   w[1])
  b = _lerp(g.phi[i[1],   i[2]+1, i[3]],   g.phi[i[1]+1, i[2]+1, i[3]],   w[1])
  c = _lerp(g.phi[i[1],   i[2],   i[3]+1], g.phi[i[1]+1, i[2],   i[3]+1], w[1])
  e = _lerp(g.phi[i[1],   i[2]+1, i[3]+1], g.phi[i[1]+1, i[2]+1, i[3]+1], w[1])
  return _lerp(_lerp(a, b, w[2]), _lerp(c, e, w[2]), w[3])
end

# Analytic gradient of the multilinear interpolant. A finite difference could
# cross a sample plane where the gradient is discontinuous.
@inline _interpGrad(g::SampledGeometry{1,T}, i, w) where {T} =
  SmallVec((g.phi[i[1]+1] - g.phi[i[1]]) / g.h[1])

@inline function _interpGrad(g::SampledGeometry{2,T}, i, w) where {T}
  p00 = g.phi[i[1],   i[2]]
  p10 = g.phi[i[1]+1, i[2]]
  p01 = g.phi[i[1],   i[2]+1]
  p11 = g.phi[i[1]+1, i[2]+1]
  gx  = _lerp(p10 - p00, p11 - p01, w[2]) / g.h[1]
  gy  = _lerp(p01 - p00, p11 - p10, w[1]) / g.h[2]
  return SmallVec(gx, gy)
end

@inline function _interpGrad(g::SampledGeometry{3,T}, i, w) where {T}
  # Name the eight corners explicitly to avoid an allocating local closure.
  p000 = g.phi[i[1],   i[2],   i[3]]
  p100 = g.phi[i[1]+1, i[2],   i[3]]
  p010 = g.phi[i[1],   i[2]+1, i[3]]
  p110 = g.phi[i[1]+1, i[2]+1, i[3]]
  p001 = g.phi[i[1],   i[2],   i[3]+1]
  p101 = g.phi[i[1]+1, i[2],   i[3]+1]
  p011 = g.phi[i[1],   i[2]+1, i[3]+1]
  p111 = g.phi[i[1]+1, i[2]+1, i[3]+1]
  # Interpolate each axis's difference quotients over the other two axes.
  gx = _lerp(_lerp(p100 - p000, p110 - p010, w[2]),
             _lerp(p101 - p001, p111 - p011, w[2]), w[3]) / g.h[1]
  gy = _lerp(_lerp(p010 - p000, p110 - p100, w[1]),
             _lerp(p011 - p001, p111 - p101, w[1]), w[3]) / g.h[2]
  gz = _lerp(_lerp(p001 - p000, p101 - p100, w[1]),
             _lerp(p011 - p010, p111 - p110, w[1]), w[2]) / g.h[3]
  return SmallVec(gx, gy, gz)
end

# Use the nearest sample's tag because tags cannot be interpolated.
@inline _tagAt(g::SampledGeometry{D,T,AT,Nothing}, i, w) where {D,T,AT} = g.tag

@inline function _tagAt(g::SampledGeometry{D}, i, w) where {D}
  j = SmallVec(d -> i[d] + (w[d] >= 0.5 ? 1 : 0), Val(D))
  return _tagsIndex(g, j)
end

@inline _tagsIndex(g::SampledGeometry{1}, j) = g.tags[j[1]]
@inline _tagsIndex(g::SampledGeometry{2}, j) = g.tags[j[1], j[2]]
@inline _tagsIndex(g::SampledGeometry{3}, j) = g.tags[j[1], j[2], j[3]]

@inline function signedDistance(g::SampledGeometry{D,T}, x, t) where {D,T}
  c, out = _clampToBox(g, x)
  i, w   = _sampleCell(g, c)
  return _interp(g, i, w) + out
end

@inline function probe(g::SampledGeometry{D,T}, x, t) where {D,T}
  c, out = _clampToBox(g, x)
  i, w   = _sampleCell(g, c)
  v      = _interp(g, i, w) + out

  # Normalise the interpolant gradient. Use +e_1 where it vanishes.
  gr = _interpGrad(g, i, w)
  gl = sqrt(dot(gr, gr))
  n  = gl > 0 ? gr / gl : SmallVec(d -> T(d == 1), Val(D))
  return SurfaceProbe{D,T}(v, n, _tagAt(g, i, w))
end

# Use the bound measured at construction by classifyCell.
@inline lipschitzConstant(g::SampledGeometry) = g.lip

_collectTags!(out, g::SampledGeometry{D,T,AT,Nothing}) where {D,T,AT} = push!(out, g.tag)

function _collectTags!(out, g::SampledGeometry)
  for v in g.tags
    push!(out, Int8(v))
  end
  return
end

"""
    sampleGeometry(geom, x0, x1, n; tags = false)

Sample 'geom' onto a uniform lattice of 'n' points per axis (an integer, or one
per axis) covering 'x0' to 'x1', and return the 'SampledGeometry'. 'tags = true'
also samples the surface tag, nearest-neighbour by construction since it is
evaluated at the samples.

This is the bridge between the two implementations and the reason the sampled
path can be tested against a known answer at all: sample a 'Sphere', and every
question the sampled body answers has an exact reference.
"""
function sampleGeometry(geom::ImplicitGeometry{D}, x0::AbstractVector,
                        x1::AbstractVector, n; tags::Bool = false, t = 0.0) where {D}
  nn = n isa Integer ? ntuple(_ -> Int64(n), Val(D)) : ntuple(d -> Int64(n[d]), Val(D))
  a  = SmallVec(float.(collect(x0)))
  b  = SmallVec(float.(collect(x1)))
  length(a) == D && length(b) == D ||
    error("sampleGeometry: x0 and x1 must have length ", D)
  all(nn[d] >= 2 for d = 1:D) ||
    error("sampleGeometry: every axis needs at least 2 samples, got ", nn)

  h   = ntuple(d -> (b[d] - a[d]) / (nn[d] - 1), Val(D))
  phi = Array{Float64,D}(undef, nn)
  tg  = tags ? Array{Int8,D}(undef, nn) : nothing
  for I in CartesianIndices(phi)
    x = SmallVec(d -> a[d] + (I[d] - 1) * h[d], Val(D))
    if tags
      p       = probe(geom, x, t)
      phi[I]  = p.distance
      tg[I]   = p.tag
    else
      phi[I] = signedDistance(geom, x, t)
    end
  end
  return SampledGeometry(phi, a, b; tags = tg)
end
