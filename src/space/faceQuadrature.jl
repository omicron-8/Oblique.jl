# Where a finite-volume space takes a face's flux. 'FaceCentroid()' takes one
# flux a face, between the two face states at its centroid, which holds the
# scheme to second order whatever its reconstruction: the flux a face wants is
# its mean over the face, and the centroid's differs from it by the curvature
# along the face times the face's second moment. 'GaussPoints()' takes the mean
# of fluxes at points of the face, two in 2D and four in 3D, each between the
# two cells' reconstructions there, which with a quadratic reconstruction, a
# smooth flow, exact cell averages and a third-order time scheme is third
# order. The points are a rule exact for a quadratic along the face, from the
# face's centroid and second moments: in 2D Gauss and Legendre's two, at
# 'l/(2 sqrt 3)' each side of the centroid along the edge; in 3D four, '+-u'
# and '+-v' in the face's plane with 'u u' + v v' = 2 M', on a rectangle at
# 'w/sqrt 6' along each side's axis. A face beside a condition or a cut cell
# keeps its centroid's flux, and so do the transport terms.
abstract type FaceQuadrature end

"""
    FaceCentroid()

One flux a face, between the two face states at its centroid: second order
whatever the reconstruction. The default.
"""
struct FaceCentroid <: FaceQuadrature end

"""
    GaussPoints()

The mean of the fluxes at two points of each face in 2D and four in 3D, each
between the two cells' quadratic reconstructions there, from the face's
centroid and second moments, a rule exact for a quadratic along a plane face.
With `CENO()` or `CWENOZ()`, cell averages for the initial state and `SSPRK3`,
a smooth flow converges at third order. A face beside a condition or a cut
cell, or where a point's state is unusable, keeps its centroid's flux, and so
do the transport terms. It is refused beside any other reconstruction.
"""
struct GaussPoints <: FaceQuadrature end

@inline gaussCount(::Val{2}) = Val(2)
@inline gaussCount(::Val{3}) = Val(4)

# The rule's points as offsets from face f's centroid, in the mesh's
# coordinates, every point weighing the same.
@inline function gaussOffsets(grid, f, ::Val{2})
  M = faceSecondMoment(grid, f)
  n = faceNormal(grid, f)
  t = SmallVec(-n[2], n[1])
  m = t[1] * t[1] * M[1] + t[2] * t[2] * M[2] + 2 * t[1] * t[2] * M[3]
  u = sqrt(max(m, 0.0)) * t
  return (u, -u)
end

@inline function gaussOffsets(grid, f, ::Val{3})
  M  = faceSecondMoment(grid, f)
  B  = normalBasis(faceNormal(grid, f), Val(3))
  t1, t2 = B.rows[2], B.rows[3]
  a, b, c = dot(t1, momentTimes(M, t1)), dot(t1, momentTimes(M, t2)), dot(t2, momentTimes(M, t2))
  l11 = sqrt(max(2 * a, 0.0))
  l21 = l11 > 0 ? 2 * b / l11 : 0.0
  l22 = sqrt(max(2 * c - l21 * l21, 0.0))
  u = l11 * t1 + l21 * t2
  v = l22 * t2
  return (u, -u, v, -v)
end

# A 3D moment's matrix times a vector.
@inline momentTimes(M, t) = SmallVec(M[1] * t[1] + M[4] * t[2] + M[5] * t[3],
                                     M[4] * t[1] + M[2] * t[2] + M[6] * t[3],
                                     M[5] * t[1] + M[6] * t[2] + M[3] * t[3])

# The mean of a face's fluxes, summed in pairs, so a face whose states agree
# at every point takes its one flux bit for bit.
@inline gaussMean(F::NTuple{2}) = (F[1] + F[2]) / 2
@inline gaussMean(F::NTuple{4}) = ((F[1] + F[2]) + (F[3] + F[4])) / 4

# Whether a stage keeps its reconstruction for the quadrature, and the
# quadrature of its face fluxes from what it kept; only the quadratic
# reconstructions keep anything ('quadraticFit.jl').
keepsStage(::FaceCentroid) = false
keepsStage(::GaussPoints)  = true
faceQuadratureFluxes!(::FaceQuadrature, ::Nothing, F_f, grid, problem, dt, exec) = nothing

# A restart names the quadrature where it is not the centroid, so a file
# written before there was a choice names its equation as it did.
quadratureSignature(::FaceCentroid) = ()
quadratureSignature(q::FaceQuadrature) = ("faceQuadrature " * stableName(q),)

# Gauss points read a quadratic reconstruction's polynomial along the face; a
# linear one's states there are the centroid's to second order anyway.
quadratureRefusal(::FaceCentroid, reconstruction) = nothing
quadratureRefusal(::GaussPoints, reconstruction) =
  "GaussPoints takes each face's flux at points of the face from a quadratic reconstruction's " *
  "polynomial; use CENO() or CWENOZ(), or FaceCentroid() with $(stableName(reconstruction))."
