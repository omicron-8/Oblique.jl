# A mesh's quality as OpenFOAM's checkMesh measures it, by its definitions
# ('primitiveMeshTools' and 'polyMeshTools' in OpenFOAM 10), so that its
# figures are checkMesh's: the non-orthogonality and skewness of the faces, the
# aspect ratio of the cells, the volume ratio across faces, and the volumes.
#
# A face is counted once over all ranks, by the rank whose owned cell beside it
# has the lower identity; a face across a periodic pair, met twice in the
# one-rank piece, is counted once the same way. A boundary face counts towards
# the skewness alone, as checkMesh counts it: its other statistics are over the
# internal faces and one side of each coupled pair.

struct MeshQuality{D}
  cells                :: Int
  faces                :: Int                  # the internal and coupled faces
  nonOrthogonality     :: Float64              # the largest, in degrees
  nonOrthogonalityMean :: Float64              # the angle of the faces' mean cosine
  nonOrthogonalAt      :: SmallVec{D,Float64}  # the centre of the face it is at
  skewness             :: Float64
  skewAt               :: SmallVec{D,Float64}
  aspectRatio          :: Float64
  aspectAt             :: SmallVec{D,Float64}  # the centre of the cell it is at
  volumeRatio          :: Float64              # the smallest
  volumeRatioMean      :: Float64
  volumeRatioAt        :: SmallVec{D,Float64}
  minVolume            :: Float64
  maxVolume            :: Float64
  totalVolume          :: Float64
end

# The largest |u.(p - centre)| over a face's points: its reach from its centre
# in the direction u. An axis-aligned face's points are its corners, so its
# reach is half of each side times u's component along it.
function _faceReach(grid::UnstructGrid, f, centre, u)
  reach = 0.0
  for p in entries(grid.faceVerts, f)
    reach = max(reach, abs(sum(u[k] * (grid.vertCoord[p, k] - centre[k]) for k in eachindex(u))))
  end
  return reach
end

function _faceReach(grid, f, centre, u)
  e = faceExtent(grid, f)
  return sum(abs(u[k]) * e[k] for k in eachindex(u)) / 2
end

# The angle between two vectors, exact 0 for parallel ones.
function _angle(a, b)
  d = sum(a[k] * b[k] for k in eachindex(a))
  c = length(a) == 1 ? 0.0 :
      length(a) == 2 ? abs(a[1] * b[2] - a[2] * b[1]) : norm(_cross(a, b))
  return atan(c, d)
end

# A face's skewness, checkMesh's: how far the line between the two centres
# passes from the face's centre, over the face's reach in that direction, or a
# fifth of the line where that is longer. At a boundary face the line is the
# interior centre's normal to the face, to its mirror, and the floor two fifths
# of it.
function _skewness(grid, f, centre, S, own, d, floor)
  Cpf = centre - own
  sv  = Cpf - (dot(S, Cpf) / (dot(S, d) + 1.0e-300)) * d
  m   = norm(sv)
  m == 0 && return 0.0
  return m / max(floor * norm(d), _faceReach(grid, f, centre, sv / m))
end

# A cell's aspect ratio, checkMesh's: from the sums of its faces' area vectors'
# components taken positive, the largest over the smallest, and in 3D at least
# a sixth of their sum over the volume to the power two thirds.
function _aspectRatio(grid::Grid{D}, c) where {D}
  D == 1 && return 1.0
  sums = zeros(D)
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    n = faceNormal(grid, f)
    A = faceArea(grid, f)
    for k = 1:D
      sums[k] += abs(A * n[k])
    end
  end
  ratio = maximum(sums) / (minimum(sums) + 1.0e-300)
  D == 3 && (ratio = max(ratio, sum(sums) / 6 / max(1.0e-300, cellVolume(grid, c))^(2 / 3)))
  return ratio
end

# Whether this rank counts face f: it has an owned cell beside it, and it is a
# boundary face, a face between two owned cells, or the owned cell has the
# lower identity of the two.
function _countsFace(grid, f)
  L, R = LCell(grid, f), RCell(grid, f)
  oL, oR = isOwned(grid, L), isOwned(grid, R)
  (oL || oR) || return false
  (oL && oR) && return true
  (isGhost(grid, L) || isGhost(grid, R)) && return true
  mine, other = oL ? (L, R) : (R, L)
  a, b = domainCellId(grid, mine), domainCellId(grid, other)
  return a < b || (a == b && oL)
end

"""
    meshQuality(grid)

A mesh's quality as OpenFOAM's `checkMesh` measures it, by its definitions, on
any grid: the faces' non-orthogonality, largest and mean, in degrees, and their
largest skewness; the cells' largest aspect ratio; the smallest and mean ratio
of volumes across a face; and the smallest, largest and total volume, with where
each worst value is. A boundary face counts toward the skewness alone. It is a
collective. Displayed, it gives a short report; its fields hold the numbers.
"""
function meshQuality(grid::Grid{D}) where {D}
  worstAngle, angleAt = 0.0, zeros(D)
  worstSkew,  skewAt  = 0.0, zeros(D)
  worstRatio, ratioAt = 1.0, zeros(D)
  sinSquares, ratios, faces = 0.0, 0.0, 0
  for f = 1 : nComputedFaces(grid)
    _countsFace(grid, f) || continue
    L, R   = LCell(grid, f), RCell(grid, f)
    centre = faceCentroid(grid, f)
    S      = faceArea(grid, f) * faceNormal(grid, f)
    if isGhost(grid, L) || isGhost(grid, R)
      own  = cellCentroid(grid, isGhost(grid, L) ? R : L)
      n    = S / norm(S)
      skew = _skewness(grid, f, centre, S, own, dot(n, centre - own) * n, 0.4)
      skew > worstSkew && ((worstSkew, skewAt) = (skew, collect(centre)))
      continue
    end
    own, nei = cellCentroid(grid, L), cellCentroid(grid, R)
    skew   = _skewness(grid, f, centre, S, own, nei - own, 0.2)
    angle  = _angle(nei - own, S)
    vL, vR = cellVolume(grid, L), cellVolume(grid, R)
    ratio  = min(vL, vR) / max(vL, vR)
    faces      += 1
    sinSquares += sin(angle / 2)^2
    ratios     += ratio
    angle > worstAngle && ((worstAngle, angleAt) = (angle, collect(centre)))
    skew  > worstSkew  && ((worstSkew, skewAt) = (skew, collect(centre)))
    ratio < worstRatio && ((worstRatio, ratioAt) = (ratio, collect(centre)))
  end
  worstAspect, aspectAt = 1.0, zeros(D)
  minVolume, maxVolume, totalVolume, cells = Inf, 0.0, 0.0, 0
  for c = 1 : grid.nCells
    isOwned(grid, c) || continue
    cells += 1
    a = _aspectRatio(grid, c)
    a > worstAspect && ((worstAspect, aspectAt) = (a, collect(cellCentroid(grid, c))))
    v = cellVolume(grid, c)
    minVolume, maxVolume, totalVolume = min(minVolume, v), max(maxVolume, v), totalVolume + v
  end
  place(value, at, best) = SmallVec(ntuple(k -> _placeOf(grid, value, at[k], best), Val(D)))
  faces = globalSum(grid, faces)
  maxAngle  = globalMax(grid, worstAngle)
  maxSkew   = globalMax(grid, worstSkew)
  maxAspect = globalMax(grid, worstAspect)
  minRatio  = globalMin(grid, worstRatio)
  return MeshQuality{D}(globalSum(grid, cells), faces,
                        rad2deg(maxAngle), rad2deg(2 * asin(sqrt(globalSum(grid, sinSquares) / faces))),
                        place(worstAngle, angleAt, maxAngle),
                        maxSkew, place(worstSkew, skewAt, maxSkew),
                        maxAspect, place(worstAspect, aspectAt, maxAspect),
                        minRatio, globalSum(grid, ratios) / faces, place(worstRatio, ratioAt, minRatio),
                        globalMin(grid, minVolume), globalMax(grid, maxVolume),
                        globalSum(grid, totalVolume))
end

# One coordinate of the place a worst value is at, the lowest rank holding it
# saying where: every rank reaches the same reductions.
function _placeOf(grid, value, coordinate, best)
  holder = globalMin(grid, value == best ? myRank(grid) : typemax(Int))
  return globalSum(grid, myRank(grid) == holder ? coordinate : 0.0)
end

function Base.show(io::IO, ::MIME"text/plain", q::MeshQuality{D}) where {D}
  at(x) = string("at (", join((round(v; sigdigits = 4) for v in x), ", "), ")")
  println(io, D, "D mesh, ", q.cells, " cells, ", q.faces, " faces")
  println(io, "  non-orthogonality  max ", round(q.nonOrthogonality; sigdigits = 4), " degrees ",
          at(q.nonOrthogonalAt), ", mean ", round(q.nonOrthogonalityMean; sigdigits = 4))
  println(io, "  skewness           max ", round(q.skewness; sigdigits = 4), " ", at(q.skewAt))
  println(io, "  aspect ratio       max ", round(q.aspectRatio; sigdigits = 4), " ", at(q.aspectAt))
  println(io, "  face volume ratio  min ", round(q.volumeRatio; sigdigits = 4), " ", at(q.volumeRatioAt),
          ", mean ", round(q.volumeRatioMean; sigdigits = 4))
  print(io, "  volume             min ", q.minVolume, ", max ", q.maxVolume, ", total ", q.totalVolume)
end
