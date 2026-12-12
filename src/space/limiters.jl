# Slope limiters.

# How a finite-volume stage forms its face states from the cell states: limited
# slopes extrapolated to each face, or another reconstruction that writes the
# face states itself. A reconstruction states 'buildsSlopes'.
abstract type Reconstruction end

abstract type SlopeLimiter <: Reconstruction end

@inline buildsSlopes(::SlopeLimiter) = true

# One-dimensional TVD ratio limiters: a function 'psi' of a ratio of two
# differences. Where the ratio comes from is a strategy the driver states, the
# limiter's type parameter, never inferred from the mesh.
abstract type LimiterRatio end

"""
    AlongLine()

A 1D limiter's ratio from the cell's two neighbours along a line, an axis of the
box, graded or not, or a duct's: the cell's slope is the limited pair of its two
one-sided differences, the same slope at both of its faces, and neither side is
upstream. On uneven spacing the right difference is scaled to the left spacing.
The default of every 1D limiter. A mesh with no such line, a 2D or 3D
`UnstructGrid` or an `OctreeGrid`, refuses it.
"""
struct AlongLine <: LimiterRatio end

"""
    UpwindGradient(; gradient = LeastSquares(FaceNeighbours()))

A 1D limiter's ratio at each face from the cell the face's value is taken from
and that cell's gradient, which stands for the cell behind it
[JasakWellerGosman1999](@cite), [DarwishMoukalled2003](@cite):
`r = 2 d . grad(u)_U / (u_D - u_U) - 1`, `U` the cell the value is taken from,
`D` the cell across the face and `d` the vector between their centres. The
face's value is `u_U + 2 psi(r) / (1 + r) grad(u)_U . (x_f - x_U)`, the
gradient's increment to the face's centroid `x_f` scaled by the face's own
factor, so a linear field is reconstructed exactly at every face of every mesh;
on a uniform line with the central gradient it is `u_U + psi(r) (u_D - u_U) / 2`,
the ratio along the line's. A cell beside a condition takes the cell across its
face to be the condition's ghost, which its gradient takes among its samples.

The gradient is the ratio's own, not the space's `gradient`: by default the face
neighbours', the central difference on a line, which `2 d . grad(u)_U - (u_D - u_U)`
needs to stand for the difference behind `U`. A wider stencil's gradient also
averages the rows beside the cell's line, so where that line is flat behind `U`
and the rows beside it cross a front the ratio grants an increment the cell's
own line does not: the scheme then runs and converges, but is not bounded. State
`UpwindGradient(gradient = LeastSquares(WideNeighbours()))` to compare it.

In the compressible space each of a face's two states is taken from its own
cell, whatever the flow's direction, on every mesh, so a cell's faces take
different factors and no slope is kept from one stage to the next: it runs
under `SSPRK3`, `SSPRK2`, `MUSCLMidpoint`, `LSRK3` or `LSRK4`, and
`MUSCLHancock` refuses it. Under PISO, as
`LinearUpwind(VanLeer(ratio = UpwindGradient()))`, a face's one value is taken
from the cell upwind of its flux, on every mesh, the matrix holding the upwind
value and the increment the deferred correction.
"""
struct UpwindGradient{GS<:GradientScheme} <: LimiterRatio
  gradient :: GS
end

UpwindGradient(; gradient::GradientScheme = LeastSquares(FaceNeighbours())) = UpwindGradient(gradient)

abstract type OneDLimiter{R<:LimiterRatio} <: SlopeLimiter end

"""
    Minmod(; ratio = AlongLine())

The minmod limiter, the most dissipative TVD limiter: the smaller of the two
one-sided slopes, zero at an extremum. On uneven spacing the only 1D limiter
that keeps every face value between its cell's neighbours.

Every 1D limiter takes `ratio`, where its ratio of differences comes from:
`AlongLine()`, the default, the cell's two neighbours along an axis of the box,
graded or not, or of a duct, the same slope at both of the cell's faces; or
`UpwindGradient()`, at each face the cell the value is taken from and its
gradient, the face neighbours' unless the ratio states another, on every mesh.
A mesh with no line refuses the default by name: the ratio is taken from the
upwind gradient only where the driver states it.
"""
struct Minmod{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

Minmod(; ratio::LimiterRatio = AlongLine()) = Minmod(ratio)

"""
    Superbee(; ratio = AlongLine())

Roe's superbee limiter, the least dissipative TVD limiter: sharp at a contact,
and it steepens a smooth profile. `ratio` as for [`Minmod`](@ref).
"""
struct Superbee{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

Superbee(; ratio::LimiterRatio = AlongLine()) = Superbee(ratio)

"""
    MC(; ratio = AlongLine())

Van Leer's monotonised central limiter: the central slope, bounded by twice
each one-sided slope. `ratio` as for [`Minmod`](@ref).
"""
struct MC{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

MC(; ratio::LimiterRatio = AlongLine()) = MC(ratio)

"""
    Osher(; ratio = AlongLine())

Chakravarthy and Osher's limiter. It lacks the symmetry `psi(r) = r psi(1/r)`,
so along a line it limits against the right difference and a mirrored field is
not reconstructed as its mirror; from the upwind gradient each face limits
against the difference across it. `ratio` as for [`Minmod`](@ref).
"""
struct Osher{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

Osher(; ratio::LimiterRatio = AlongLine()) = Osher(ratio)

"""
    VanAlbada(; ratio = AlongLine())

Van Albada's limiter, smooth in the ratio of the slopes. `ratio` as for
[`Minmod`](@ref).
"""
struct VanAlbada{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

VanAlbada(; ratio::LimiterRatio = AlongLine()) = VanAlbada(ratio)

"""
    VanLeer(; ratio = AlongLine())

Van Leer's limiter, the harmonic mean of the two one-sided slopes. `ratio` as
for [`Minmod`](@ref).
"""
struct VanLeer{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

VanLeer(; ratio::LimiterRatio = AlongLine()) = VanLeer(ratio)

"""
    Ospre(; ratio = AlongLine())

Waterson and Deconinck's OSPRE limiter, smooth in the ratio of the slopes.
`ratio` as for [`Minmod`](@ref).
"""
struct Ospre{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

Ospre(; ratio::LimiterRatio = AlongLine()) = Ospre(ratio)

"""
    Unlimited(; ratio = AlongLine())

No limiting: the central difference, second order and not bounded, or from
the upwind gradient the gradient's own increment to each face. `ratio` as for
[`Minmod`](@ref). PISO's `LinearUpwind` takes `Unlimited()` too, its upwind
cell's gradient unlimited.
"""
struct Unlimited{R<:LimiterRatio} <: OneDLimiter{R}
  ratio :: R
end

Unlimited(; ratio::LimiterRatio = AlongLine()) = Unlimited(ratio)

"""
    GenMinmod(theta; ratio = AlongLine())

The generalised minmod limiter, the smallest of the central slope and `theta`
times each one-sided slope: `theta = 1` is minmod, `theta = 2` near superbee.
`ratio` as for [`Minmod`](@ref).
"""
struct GenMinmod{T,R<:LimiterRatio} <: OneDLimiter{R}
  theta :: T   # theta=1 recovers Minmod, theta=2 is close to Superbee
  ratio :: R
end

GenMinmod(theta; ratio::LimiterRatio = AlongLine()) = GenMinmod(theta, ratio)

# The gradient a 1D limiter's ratio from the upwind cell reads.
@inline ratioGradient(limiter::OneDLimiter{<:UpwindGradient}) = limiter.ratio.gradient

# A 1D limiter is named without its ratio where the ratio is the default, so a
# restart written before the ratio was a choice names its limiter as it did.
stableTypeName(L::Type{<:OneDLimiter{AlongLine}}) =
  parametrisedName(L, filter(p -> p !== AlongLine, collect(L.parameters)))

@inline limiterPsi(::Minmod,     r::T) where {T} = max(zero(T), min(one(T), r))
@inline limiterPsi(::Superbee,   r::T) where {T} = max(max(zero(T), min(one(T), 2*r)), min(T(2), r))
@inline limiterPsi(::MC,         r::T) where {T} = max(zero(T), min(T(2), 2*r, (1 + r)/2))
@inline limiterPsi(::Osher,      r::T) where {T} = max(zero(T), min(T(2), r))
@inline limiterPsi(::VanAlbada,  r) = (r*r + r) / (r*r + 1)
@inline limiterPsi(::VanLeer,    r) = (r + abs(r)) / (1 + abs(r))
@inline limiterPsi(::Ospre,      r::T) where {T} = T(1.5)*(r*r + r) / (r*r + r + 1)
@inline function limiterPsi(l::GenMinmod, r::T) where {T}
  theta = T(l.theta)
  return max(zero(T), min(theta, theta*r, (1 + r)/2))
end

@inline function tvdLimiter(a, b, limiter::OneDLimiter)
  # TVD-limited slope from undivided differences a = u_c-u_left, b = u_right-u_c.
  # Returns lim(a,b) = q*psi(r), where r is the ratio of a,b arranged so that
  # q is whichever of the two is picked as the "reference" side. This is a
  # rearrangement of the usual lim(a,b) = b*psi(a/b), valid for a limiter with
  # the TVD symmetry psi(r) = r*psi(1/r); Osher's and Unlimited, which lack it,
  # have methods of their own.

  if iszero(a) || iszero(b)
    return zero(a)
  end

  if a > b
    r = a / b
    q = b
  else
    r = b / a
    q = a
  end

  return q * limiterPsi(limiter, r)
end # tvdLimiter

# Osher's limiter in its usual form, the right difference the reference. Lacking
# the symmetry, it is not mirror-symmetric: a reflected field's slope is limited
# against the other difference.
@inline function tvdLimiter(a, b, limiter::Osher)
  if iszero(a) || iszero(b)
    return zero(a)
  end
  return b * limiterPsi(limiter, a / b)
end

# The central difference, limited by nothing.
@inline tvdLimiter(a, b, ::Unlimited) = (a + b) / 2

# Multidimensional bound-preserving limiters.
#
# Barth & Jespersen (1989) and Venkatakrishnan (1995). Grid-agnostic: only
# need a cell-centred gradient, the neighbour min-max envelope, and the offsets
# from the centroid of the points the bound is taken at. Works on every mesh.
#
# The sample points are passed as a count plus an accessor, point(i), returning
# the i:th point as a SmallVec, rather than as a matrix of points. The caller
# decides what they are (the limiter's points, or a refined cell's children's
# centroids) and nothing has to be materialised per cell.

abstract type MultiDLimiter <: SlopeLimiter end

# Where a multidimensional limiter bounds a cell's extrapolated values, a
# strategy of the limiter.
abstract type LimiterPoints end

"""
    Vertices()

Where `BarthJespersen` and `Venkatakrishnan` bound a cell's gradient by
default: the cell's vertices, in 1D its neighbours' centres. A vertex is the
farthest a cell's linear reconstruction reaches, so the bound there limits
harder than at the faces' centroids.
"""
struct Vertices <: LimiterPoints end

"""
    FaceCentroids()

`BarthJespersen` and `Venkatakrishnan` bounded at the centroids of the cell's
faces, where a flux taken at each face's centroid reads its states, as
OpenFOAM's `cellLimited` bounds: points nearer the cell than its vertices, so
it limits less. Not `FaceCentroid()`, which is where a face's flux is taken
(`faceQuadrature`).
"""
struct FaceCentroids <: LimiterPoints end

"""
    BarthJespersen(; points = Vertices(), coefficient = 1.0)

Barth and Jespersen's limiter [BarthJespersen1989](@cite): the cell's
least-squares gradient scaled by one factor so that its values at `points`
stay within the range of the cell and its wide neighbours. Beside a condition
the range holds, in the compressible space, the ghost of every condition but
an opening that answers at its faces, and under PISO's `LinearUpwind` the value
at each of the cell's faces to a condition, the mean of the cell and its
ghost. It runs on every mesh, and limits the hardest of the two
multidimensional limiters.

`points` is where the values are bounded: `Vertices()`, the default, or
`FaceCentroids()`, the faces' centroids, OpenFOAM's `cellLimited`, which limits
less. `coefficient`, in (0, 1], is OpenFOAM's: below one the range is widened
on each side by `(1/coefficient - 1)` times its width, so the reconstruction
may reach past the neighbours'; 1, the default, bounds by their range itself.
[`MultiDirectional`](@ref) limits the gradient direction by direction instead
of by one factor.
"""
struct BarthJespersen{P<:LimiterPoints,C} <: MultiDLimiter
  points :: P
  BarthJespersen{P,C}(points::P) where {P<:LimiterPoints,C} = new{P,C}(points)
end

BarthJespersen(; points::LimiterPoints = Vertices(), coefficient::Real = 1.0) =
  BarthJespersen{typeof(points),checkedCoefficient(coefficient)}(points)

"""
    Venkatakrishnan(K; points = Vertices(), coefficient = 1.0)

Venkatakrishnan's limiter [Venkatakrishnan1995](@cite): Barth and Jespersen's
bound made smooth, so a smooth extremum is spared. `K`, of order one, sets how
much: near zero it is Barth and Jespersen's, larger smooths more. It runs on
every mesh. `points` and `coefficient` as for [`BarthJespersen`](@ref).
"""
struct Venkatakrishnan{T,P<:LimiterPoints,C} <: MultiDLimiter
  K      :: T   # O(1) smoothing parameter: K->0 is close to Barth-Jespersen, larger K smooths more
  points :: P
  Venkatakrishnan{T,P,C}(K::T, points::P) where {T,P<:LimiterPoints,C} = new{T,P,C}(K, points)
end

Venkatakrishnan(K; points::LimiterPoints = Vertices(), coefficient::Real = 1.0) =
  Venkatakrishnan{typeof(K),typeof(points),checkedCoefficient(coefficient)}(K, points)

"""
    MultiDirectional(limiter)

A gradient limited direction by direction, OpenFOAM's `cellMDLimited`: at each
of `limiter`'s points in turn whose extrapolated increment `d . G` passes the
bound, `G` takes `(bound - d . G) d / |d|^2`, `d` the point's offset from the
cell, so only the excess along `d` is removed and the rest of the gradient is
kept. `limiter` is a `BarthJespersen(...)`, whose points and coefficient it
takes. The points are taken in the cell's order of its faces, or of its
vertices, which is the same on every rank count; a later point's correction
can move an earlier point's value, so the bound holds at each point as it is
visited. Where two points' offsets are neither parallel nor orthogonal, as
across a refined tree's coarse-fine faces, the corrections depend on their
order, and a mirrored field is reconstructed as its mirror only to that
order's round-off and beyond it.
"""
struct MultiDirectional{L<:BarthJespersen} <: MultiDLimiter
  limiter :: L
end

MultiDirectional(limiter::Venkatakrishnan) =
  error("MultiDirectional takes BarthJespersen(...), not Venkatakrishnan: its smooth factor ",
        "scales an increment within the bound as well as one past it, so taken point by point ",
        "its corrections depend on the points' order even on a box, where Barth and Jespersen's ",
        "commute, and a blast at rest lost its mirror symmetry. Take Venkatakrishnan(K; ...) as ",
        "it is, one factor a cell.")
MultiDirectional(limiter::SlopeLimiter) =
  error("MultiDirectional limits a gradient direction by direction within Barth and ",
        "Jespersen's bound, and takes BarthJespersen(...), not ", nameof(typeof(limiter)), ".")

# OpenFOAM's coefficient, a parameter of the limiter's type so that a restart's
# signature names it where it is not the default.
function checkedCoefficient(k::Real)
  0 < k <= 1 ||
    error("A limiter's coefficient lies in (0, 1]: 1 bounds by the neighbours' range, a smaller ",
          "one widens it. Unlimited() takes the gradient unlimited.")
  return Float64(k)
end

@inline limiterPoints(limiter::BarthJespersen)      = limiter.points
@inline limiterPoints(limiter::Venkatakrishnan)     = limiter.points
@inline limiterPoints(limiter::MultiDirectional)    = limiterPoints(limiter.limiter)
@inline limiterCoefficient(::BarthJespersen{P,C}) where {P,C}    = C
@inline limiterCoefficient(::Venkatakrishnan{T,P,C}) where {T,P,C} = C

# A multidimensional limiter is named without its points and coefficient where
# both are the defaults, so a restart written before they were a choice names
# its limiter as it did.
stableTypeName(::Type{BarthJespersen{Vertices,1.0}}) = "BarthJespersen"
stableTypeName(::Type{Venkatakrishnan{T,Vertices,1.0}}) where {T} =
  string("Venkatakrishnan{", stableTypeName(T), "}")

# The points a cell's gradient is bounded at, their count and the i:th: the
# vertices, in 1D the neighbours' value locations, or the centroids of the
# cell's faces in the order of its faces.
@inline limitPointCount(::Vertices, grid, c, ::Val{1}) = length(stencil(grid, c, WideNeighbours()))
@inline limitPointCount(::Vertices, grid, c, ::Val{D}) where {D} = nCellVerts(grid, c)
@inline limitPointCount(::FaceCentroids, grid, c, ::Val{D}) where {D} = nCellFaces(grid, c)
@inline limitPoint(::Vertices, grid, c, i, ::Val{1}) =
  valueLocation(grid, stencil(grid, c, WideNeighbours())[i])
@inline limitPoint(::Vertices, grid, c, i, ::Val{D}) where {D} = cellVertex(grid, c, i)
@inline limitPoint(::FaceCentroids, grid, c, i, ::Val{D}) where {D} =
  faceCentroid(grid, cellFace(grid, c, i)[1])

# On the uniform box the same point from the cell's own index, its face's
# 'faceCentroid' bit for bit without the face's index decoded: 'cellFace' and
# 'faceCentroid' each divide it out, which cost a fifth of a step.
@inline function limitPoint(::FaceCentroids, grid::UniformBox, c, i, ::Val{D}) where {D}
  d      = (i + 1) >> 1
  high   = iseven(i)
  IJK    = ijkOfIndex(gridShape(grid), c) - grid.S_nGhost + grid.S_ijkOffset
  x0, dx = grid.S_x0, grid.C_dx
  dxd    = pick(dx, d)
  return SmallVec(Val(D)) do k
    k == d || return x0[k] + (IJK[k] - 0.5) * dx[k]
    return x0[k] + (IJK[k] + (high ? 1 : 0) - 0.5) * dx[k] - 0.5 * dxd
  end
end

# The range a cell's values are bounded by, widened on each side by
# (1/k - 1) times its width for a coefficient k below one.
@inline function widenedRange(limiter, umin::T, umax::T) where {T}
  k = limiterCoefficient(limiter)
  k == 1 && return umin, umax
  w = convert(T, 1 / k - 1) * (umax - umin)
  return umin - w, umax + w
end

# 'point' is inlined at its call: it is a closure over the mesh, and a device
# compiler that called it instead would build it, mesh and all, per cell.
# The sample points are the mesh's and Float64; the offsets are taken in the
# state's float type.
@inline function limiterPhi(limiter::BarthJespersen, G_c::SmallVec{D,T}, u_c, umin, umax, npoints,
                            point, centroid_c) where {D,T}
  # phi = min over the points of the largest factor that keeps the
  # reconstructed value within [umin,umax].

  umin, umax = widenedRange(limiter, umin, umax)
  phi = one(T)
  for i = 1 : npoints
    dx     = convert(SmallVec{D,T}, (@inline point(i)) - centroid_c)
    dU_rec = dot(G_c, dx)   # unlimited reconstructed increment
    if dU_rec > 0
      phi = min(phi, (umax - u_c) / dU_rec)
    elseif dU_rec < 0
      phi = min(phi, (umin - u_c) / dU_rec)
    end
  end
  return phi
end # limiterPhi (Barth-Jespersen)

@inline function limiterPhi(limiter::Venkatakrishnan, G_c::SmallVec{D,T}, u_c, umin, umax, npoints,
                            point, centroid_c) where {D,T}
  # Smooth version of the same bound: replaces the sharp min(1,.) with a
  # differentiable function controlled by eps2 (Venkatakrishnan 1995).

  umin, umax = widenedRange(limiter, umin, umax)
  K  = T(limiter.K)
  h2 = zero(T)
  for i = 1 : npoints
    d  = convert(SmallVec{D,T}, (@inline point(i)) - centroid_c)
    h2 = max(h2, dot(d, d))     # compared squared, so only one sqrt is needed
  end
  eps2 = (K*sqrt(h2))^3

  phi = one(T)
  for i = 1 : npoints
    dx = convert(SmallVec{D,T}, (@inline point(i)) - centroid_c)
    d2 = dot(G_c, dx)   # Delta_2: unlimited reconstructed increment
    if d2 > 0
      d1 = umax - u_c
    elseif d2 < 0
      d1 = umin - u_c
    else
      continue
    end
    phi_i = ((d1*d1 + eps2)*d2 + 2*d2*d2*d1) / (d2*(d1*d1 + 2*d2*d2 + d1*d2 + eps2))
    phi = min(phi, phi_i)
  end
  return phi
end # limiterPhi (Venkatakrishnan)

# The gradient G limited at the 'npoints' points 'point(i)' to [umin, umax], the
# cell's value u_c within it: scaled by one factor, or under MultiDirectional
# point by point along each point's offset.
@inline limitedGradient(limiter::Union{BarthJespersen,Venkatakrishnan}, G_c, u_c, umin, umax,
                        npoints, point, centroid_c) =
  limiterPhi(limiter, G_c, u_c, umin, umax, npoints, point, centroid_c) * G_c

@inline function limitedGradient(md::MultiDirectional, G_c::SmallVec{D,T}, u_c, umin, umax, npoints,
                                 point, centroid_c) where {D,T}
  umin, umax = widenedRange(md.limiter, umin, umax)
  below      = umin - u_c
  above      = umax - u_c
  G = G_c
  for i = 1 : npoints
    dx = convert(SmallVec{D,T}, (@inline point(i)) - centroid_c)
    dU = dot(G, dx)
    if dU > above
      G = G + ((above - dU) / dot(dx, dx)) * dx
    elseif dU < below
      G = G + ((below - dU) / dot(dx, dx)) * dx
    end
  end
  return G
end
