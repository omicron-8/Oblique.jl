# Cut-cell geometry: how a body intersects mesh cells.
# This file computes and stores the geometry and nothing else.
# A cut cell needs its fluid volume, face apertures, closing-wall geometry and
# surface tag. cutGrid.jl later connects these values to the grid interface.
#
# The central identity is the discrete divergence theorem for a
# closed cell, 'sum_f A_f n_f == 0' over the cut faces and the wall, true bit
# for bit because the wall is derived rather than measured: its area vector is
# the exact negation of the sum of the mesh faces' area vectors, so
# 's + (-s) == 0.0'. 'wallAreaVec' is therefore the stored primitive and
# 'wallArea'/'wallNormal' are derived from it (storing a length and a unit
# vector separately would put a rounding between them). The geometry's own
# 'surfaceNormal' is not used here -- it is the surface's normal at a point,
# not the normal that closes this cell.
#

# Separate index arrays map cell volumes and face apertures to compact payloads.
# 'cutIndex' carries all three classes in one load: 0 is a whole fluid cell
# (the perfectly predicted branch), positive indexes the cut payload, and
# negative is a cell wholly inside the body (see COVERED_OWNED/COVERED_HALO
# below), whose fluid volume is zero. 'faceCutIndex[f] == 0' means "full
# aperture", not the same as a stored zero-aperture entry belonging to a face
# buried in the solid.
#
# Below this fraction of its uncut volume, report a cut cell as small. This is
# a diagnostic threshold only, following the literature's rule of thumb for where an
# explicit scheme would already be in trouble. State redistribution has no
# cutoff of its own -- it weights by volume, so a cell of fraction 0.4 is
# stabilised by the same operator as one of 0.004.
const SMALL_CELL_FRACTION = 0.05

# Below this fraction of its uncut volume, merge a cut cell into a
# neighbourhood by state redistribution (redistribution.jl). Berger & Giuliani's
# value, deliberately more generous than SMALL_CELL_FRACTION to ensure
# all cells are merged that need it.
const SRD_MERGE_FRACTION = 0.5

# Floor for a degenerate cut-cell volume, as a fraction of
# its uncut volume. Positive, because fluxFaceToCell! divides by the volume
# and a genuine zero (reachable when a curved body undershoots the linear
# wall model to zero or below) would be a NaN on the first step with nothing
# to point at. 1e-9: large enough not to distort a merely small cell (1e-6
# fractions are ordinary and run fine), small enough that a cell landing on
# it is far below SRD_MERGE_FRACTION and gets merged away on the first stage.
const MIN_CUT_FRACTION = 1.0e-9

# Fixed geometry for state redistribution. Built once per embedded mesh
# and read every stage of every step. It is built in cutGrid.jl and applied
# in redistribution.jl. The layout is the gather's: 'nbhd' is what
# each neighbourhood averages over, 'memberOf' is, per cell, which
# neighbourhoods contain it -- a scatter would need only the first.
#
# The containers are PARAMETERS, for 'CSRList''s reason one level up: the
# operator's loops read these arrays, so they have to be able to live wherever
# the loops run. 'StateRedistributionH' is the host spelling the grid declares
# its field with, so nothing on the host side sees a parameter.
struct StateRedistribution{VI,VF,L}
  nbhdOwner  :: VI                 # nNbhd -> the cell whose neighbourhood it is
  nbhd       :: L                  # nNbhd -> its member cells
  nbhdWeight :: VF                 # aligned with nbhd.value: V_j / kappa_j
  nbhdWsum   :: VF                 # nNbhd -> the sum of those weights

  touched    :: VI                 # nTouched -> the cells the operator writes
  memberOf   :: L                  # nTouched -> the neighbourhoods containing it

  nMerged    :: Int                # cells that needed more than themselves
  maxSize    :: Int
  minMerged  :: Float64            # the smallest volume fraction that got merged
  nUnderfilled :: Int              # neighbourhoods that ran out of fluid to reach
  nLayers    :: Int                # how many closure steps the deepest one grew

  active     :: Bool               # Is the operator active on any rank?
end
launchConverted!(StateRedistribution)

const StateRedistributionH =
  StateRedistribution{Vector{Int64},Vector{Float64},CSRListH}

emptyRedistribution() =
  StateRedistribution(Int64[], CSRList(Vector{Int64}[]), Float64[], Float64[],
                      Int64[], CSRList(Vector{Int64}[]), 0, 0, 1.0, 0, 0, false)

# Host and kernel views of cut geometry share the derived accessors below.
abstract type AbstractCutGeometry{D,T} end

# The containers are parameters, for the mesh's reason: the accessors a loop
# calls read these arrays, so they live wherever the loop runs.
struct CutGeometry{D,T,VN,VI,VT,MT,V8,S} <: AbstractCutGeometry{D,T}
  # Per cut cell.
  cutIndex     :: VN                # nCells: 0 whole, >0 cut, -1/-2 covered
  cutCell      :: VI                # nCut -> cell
  cutVolume    :: VT                # nCut
  wallAreaVec  :: MT                # nCut x D, OUTWARD from the fluid cell
  wallCentroid :: MT                # nCut x D
  wallDist     :: VT                # nCut: fluid centroid to the wall plane
  fluidCentroid:: MT                # nCut x D: where the cell's VALUE lives
  wallTag      :: V8                # nCut

  # Per cut face.
  faceCutIndex :: VN                # nFaces, 0 = full
  cutFace      :: VI                # nFaceCut -> face
  faceArea     :: VT                # nFaceCut, an AREA and not a fraction
  faceCentroid :: MT                # nFaceCut x D

  # Build diagnostics reported by cutReport.
  nCovered     :: Int
  nDegenerate  :: Int
  nSmall       :: Int
  minFraction  :: T

  # Stabilisation data, empty when redistribution is disabled.
  srd          :: S
end
launchConverted!(CutGeometry)

# The host spelling, which every builder produces; its arguments convert to it.
const CutGeometryH{D} = CutGeometry{D,Float64,Vector{Int32},Vector{Int64},Vector{Float64},
                                    Matrix{Float64},Vector{Int8},StateRedistributionH}

CutGeometry{D,T}(args...) where {D,T} =
  CutGeometry{D,T,Vector{Int32},Vector{Int64},Vector{T},Matrix{T},Vector{Int8},
              StateRedistributionH}(args...)

Base.length(cut::CutGeometry) = length(cut.cutCell)

# Stand-in for a mesh with no body. Size the maps so access needs no length check.
emptyCutGeometry(::Val{D}, nCells::Integer, nFaces::Integer) where {D} =
  CutGeometry{D,Float64}(zeros(Int32, nCells), Int64[], Float64[],
                         zeros(0, D), zeros(0, D), Float64[], zeros(0, D), Int8[],
                         zeros(Int32, nFaces), Int64[], Float64[], zeros(0, D),
                         0, 0, 0, 1.0, emptyRedistribution())

# The body a mesh is built with, which the domain keeps as its recipe.
# Everything in 'CutGeometry' is derived from the implicit function for one
# leaf set, so a regrid builds the new mesh with the body rather than remapping
# it -- cheap, since the geometry is a closed form with no mesh and no
# communication in it. Behind an abstract field rather than a type parameter,
# because the domain must survive a regrid.
#
struct EmbeddedBody{G,N}
  geom         :: G        # the ImplicitGeometry, exactly as handed in
  names        :: N        # tag -> boundary-group name, as embedBoundary! takes it
  t            :: Float64
  redistribute :: Bool
end

@inline isCutCell(cut::AbstractCutGeometry, cell::Int)     = cut.cutIndex[cell] > 0
@inline isCoveredCell(cut::AbstractCutGeometry, cell::Int) = cut.cutIndex[cell] < 0

# A covered cell becomes GHOST, so retain its prior leaf ownership in the sign.
# Tree invariants still count each covered leaf exactly once:
# -1 owned, -2 halo. Everything asking only "is it covered" reads '< 0'.
const COVERED_OWNED = Int32(-1)
const COVERED_HALO  = Int32(-2)

@inline isOwnedCovered(cut::AbstractCutGeometry, cell::Int) = cut.cutIndex[cell] == COVERED_OWNED


# Derive wall area and unit normal from the stored area vector. A degenerate
# cell, where the body grazes a corner, has no meaningful normal; the
# normal falls back to +e_1 to keep the function total, exactly as 'Sphere''s
# probe does at its centre, and 'nDegenerate' counts how often it happened.
@inline function wallArea(cut::AbstractCutGeometry{D,T}, k::Integer) where {D,T}
  a = zero(T)
  for d = 1:D
    a += cut.wallAreaVec[k,d]^2
  end
  return sqrt(a)
end

@inline function wallNormal(cut::AbstractCutGeometry{D,T}, k::Integer) where {D,T}
  a = wallArea(cut, k)
  a > 0 || return SmallVec(d -> T(d == 1), Val(D))
  return SmallVec(d -> cut.wallAreaVec[k,d] / a, Val(D))
end

@inline wallCentroid(cut::AbstractCutGeometry{D}, k::Integer) where {D} =
  SmallVec(d -> cut.wallCentroid[k,d], Val(D))

# Distance from the cut cell's fluid centroid to the wall plane, along
# the wall normal. Always positive: a diffusive flux divides by it, and the
# build floors it for that reason.
@inline wallDistance(cut::AbstractCutGeometry, k::Integer) = cut.wallDist[k]

# Values exposed by cellVolume and faceArea after the wall becomes a real face.
@inline function cutCellVolume(cut::CutGeometry{D,T}, grid, cell::Int) where {D,T}
  k = cut.cutIndex[cell]
  k == 0 && return cellVolume(grid, cell)
  k <  0 && return zero(T)            # covered: no fluid in it at all
  return cut.cutVolume[k]
end

@inline cutFaceArea(cut::CutGeometry, grid, face::Int) =
  cut.faceCutIndex[face] == 0 ? faceArea(grid, face) : cut.faceArea[cut.faceCutIndex[face]]


# Face clipping.

# The fraction of a face on the fluid side, and the centroid of that part.
# 'phi >= 0' is kept, not 'phi > 0': a body snapped to the mesh puts phi = 0
# along a whole face, and that face is the whole face of the fluid cell
# beside it -- the same statement classifyCell makes when it refuses to call
# touching cutting.
#
# Returns '(fraction, centroid, moment)'. The centroid of an empty face is
# the face's own centre (multiplied by zero area everywhere it is used).
# 'moment' is the aperture's second moment about its own centroid, in its own
# plane, as '(m_11, m_12, m_22)' over the two in-plane axes in increasing
# order; read by one caller (the wall distance below) and not stored.
#
function _clipFace(grid::Grid{1}, geom::ImplicitGeometry{1}, face::Int, t)
  # A 1D face is a point and is either in the fluid or not.
  x = faceCentroid(grid, face)
  return (signedDistance(geom, x, t) >= 0 ? 1.0 : 0.0), x, (0.0, 0.0, 0.0)
end

function _clipFace(grid::Grid{2}, geom::ImplicitGeometry{2}, face::Int, t)
  xf = faceCentroid(grid, face)
  ex = faceExtent(grid, face)
  a  = xf - 0.5 * ex
  b  = xf + 0.5 * ex
  pa = signedDistance(geom, a, t)
  pb = signedDistance(geom, b, t)

  # A segment of length L has second moment L^3/12 about its midpoint.
  L0  = ex[1] + ex[2]
  mom(fr) = ((fr * L0)^3 / 12, 0.0, 0.0)

  pa >= 0 && pb >= 0 && return 1.0, xf, mom(1.0)
  pa <  0 && pb <  0 && return 0.0, xf, mom(0.0)

  # One endpoint lies on each side, giving one linear crossing.
  s = pa / (pa - pb)                       # in (0,1); the sign test guarantees it
  x = a + s * ex
  return pa >= 0 ? (s, 0.5*(a + x), mom(s)) : (1.0 - s, 0.5*(x + b), mom(1.0 - s))
end

function _clipFace(grid::Grid{3}, geom::ImplicitGeometry{3}, face::Int, t)
  xf = faceCentroid(grid, face)
  ex = faceExtent(grid, face)
  d  = faceDirection(grid, face)
  ax = d == 1 ? 2 : 1                      # the two in-plane axes, in order
  ay = d == 3 ? 2 : 3

  # Four corners in counter-clockwise face-local coordinates.
  cu = (-0.5*ex[ax],  0.5*ex[ax],  0.5*ex[ax], -0.5*ex[ax])
  cv = (-0.5*ex[ay], -0.5*ex[ay],  0.5*ex[ay],  0.5*ex[ay])
  phi = ntuple(4) do i
    signedDistance(geom, xf + SmallVec(k -> k == ax ? cu[i] :
                                            k == ay ? cv[i] : 0.0, Val(3)), t)
  end

  # Full-rectangle moments for cases that need no clipping.
  fullMom = (ex[ay] * ex[ax]^3 / 12, 0.0, ex[ax] * ex[ay]^3 / 12)

  all(p -> p >= 0, phi) && return 1.0, xf, fullMom
  all(p -> p <  0, phi) && return 0.0, xf, (0.0, 0.0, 0.0)

  # Clip against phi >= 0 with Sutherland-Hodgman. The linear edge model resolves
  # ambiguous marching-squares contours as a straight chord.
  ou = zeros(5)
  ov = zeros(5)
  n  = 0
  for i = 1:4
    j  = i == 4 ? 1 : i + 1
    pi_, pj = phi[i], phi[j]
    if pi_ >= 0
      n += 1; ou[n] = cu[i]; ov[n] = cv[i]
    end
    if (pi_ >= 0) != (pj >= 0)
      s = pi_ / (pi_ - pj)
      n += 1
      ou[n] = cu[i] + s*(cu[j] - cu[i])
      ov[n] = cv[i] + s*(cv[j] - cv[i])
    end
  end
  n >= 3 || return 0.0, xf, (0.0, 0.0, 0.0) # a corner touched, no area

  area2 = 0.0                              # twice the signed area
  su, sv = 0.0, 0.0
  quu, quv, qvv = 0.0, 0.0, 0.0            # the second moments about the origin
  for i = 1:n
    j = i == n ? 1 : i + 1
    w = ou[i]*ov[j] - ou[j]*ov[i]
    area2 += w
    su += (ou[i] + ou[j]) * w
    sv += (ov[i] + ov[j]) * w
    quu += w * (ou[i]^2 + ou[i]*ou[j] + ou[j]^2)
    qvv += w * (ov[i]^2 + ov[i]*ov[j] + ov[j]^2)
    quv += w * (ou[i]*ov[j] + 2*ou[i]*ov[i] + 2*ou[j]*ov[j] + ou[j]*ov[i])
  end
  abs(area2) > 0 || return 0.0, xf, (0.0, 0.0, 0.0)

  frac = 0.5 * abs(area2) / (ex[ax] * ex[ay])
  u, v = su / (3*area2), sv / (3*area2)    # the shoelace centroid, /(6A) with A = area2/2
  # The same shoelace, one order up, then shifted onto the centroid by the
  # parallel-axis theorem. 'sgn' undoes the polygon's orientation, which the
  # centroid divided out and these do not.
  A   = 0.5 * abs(area2)
  sgn = sign(area2)
  return frac, xf + SmallVec(k -> k == ax ? u : k == ay ? v : 0.0, Val(3)),
         (sgn * quu / 12 - A * u * u,
          sgn * quv / 24 - A * u * v,
          sgn * qvv / 12 - A * v * v)
end


# Build cut geometry.

# Compute the cut geometry of 'geom' on 'grid'. 'classes' may be supplied by a
# caller that has already classified the mesh (a regrid will have); only cells
# classified CUT get an entry, and only faces belonging to at least one of them.
function cutGeometry(grid::Grid{D}, geom::ImplicitGeometry{D}; t = 0.0,
                     classes::Vector{CellClass} = classifyCells(grid, geom, t)) where {D}
  T = Float64
  nC, nF = grid.nCells, grid.nFaces

  cutIndex     = zeros(Int32, nC)
  faceCutIndex = zeros(Int32, nF)
  cutCell      = Int64[]
  cutFace      = Int64[]
  fArea        = T[]
  fCentroid    = Vector{SmallVec{D,T}}()
  # Face moments are needed only while building wall distances.
  fMoment      = NTuple{3,T}[]

  # --- Pass 1: faces ---
  #
  # Every face of every cut cell, clipped once: a face shared by two cut cells
  # is reached twice and computed once, so what one cell gives up is exactly
  # what the other receives.
  for c = 1:nC
    classes[c] === CUT || continue
    isNotGhost(grid, c) || continue
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      faceCutIndex[f] == 0 || continue
      frac, xb, mom = _clipFace(grid, geom, f, t)
      push!(cutFace, f)
      push!(fArea, frac * faceArea(grid, f))
      push!(fCentroid, xb)
      push!(fMoment, mom)
      faceCutIndex[f] = length(cutFace)
    end
  end

  # --- Pass 2: cells ---
  cutVolume    = T[]
  wallAreaVec  = Vector{SmallVec{D,T}}()
  wallCentroid = Vector{SmallVec{D,T}}()
  wallDist     = T[]
  fluidCent    = Vector{SmallVec{D,T}}()
  wallTag      = Int8[]
  nDegenerate  = 0

  for c = 1:nC
    classes[c] === CUT || continue
    isNotGhost(grid, c) || continue

    xc = cellCentroid(grid, c)
    p  = probe(geom, xc, t)
    x0 = xc - p.distance * p.normal          # the nearest point of the surface

    # The outward mesh-face area vector, the volume integral and the first
    # moment, all from one sweep of the cell's faces. 'sgn' is fluxFaceToCell!'s
    # convention: -1 when the cell is the face's L, so the outward normal is
    # -sgn * e_d.
    s   = SmallVec(d -> 0.0, Val(D))         # sum_f A_f n_f over the mesh faces
    vol = 0.0
    mom = zeros(T, D, D)                     # mom[j,k] = sum_f A_f n_f[j] xbar_f[k]
    fm  = zeros(T, D)                        # sum_f A_f (y_f.n_f) y_f, y = x - x0
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      d      = faceDirection(grid, f)
      kf     = faceCutIndex[f]
      A      = kf == 0 ? faceArea(grid, f)     : fArea[kf]
      xb     = kf == 0 ? faceCentroid(grid, f) : fCentroid[kf]
      An     = -sgn * A                      # the one nonzero component, in direction d
      s      = s + SmallVec(k -> k == d ? An : 0.0, Val(D))
      Ayn    = An * (xb[d] - x0[d])          # A_f (y.n_f), the volume's own term
      vol   += Ayn
      for k = 1:D
        mom[d,k] += An * xb[k]
        fm[k]    += Ayn * (xb[k] - x0[k])
      end
    end
    vol /= D

    # The wall closes the cell: the exact negation, so the divergence identity
    # holds bit for bit (see the header).
    w  = -s
    aw = sqrt(sum(w[d]^2 for d = 1:D))

    # The wall centroid from the first moment, solving in the largest
    # component of the wall normal. A degenerate wall has no direction to
    # solve in, so it takes the surface point instead.
    xw = x0
    if aw > 0
      j = 1
      for d = 2:D
        abs(w[d]) > abs(w[j]) && (j = d)
      end
      xw = SmallVec(k -> ((k == j ? vol : 0.0) - mom[j,k]) / w[j], Val(D))
    end

    # Fluid centroid: where the cell's value lives (a volume average lives
    # at the fluid region's centroid, not the box centroid cellCentroid
    # reports). The fourth use of the same divergence theorem:
    # with y = x - x0 and F_k = y_j y_k, div F = (D+1) y_j, so
    # V*(xbar - x0)_j = 1/(D+1) sum_f A_f (y_f.n_f) (xbar_f - x0)_j over the
    # mesh faces alone, needing no second moment since a mesh face's normal is
    # constant. 'vol' here is the raw volume, before the degenerate clamp
    # below -- required, since the clamped volume no longer matches this sum.
    xf = vol > 0 ? SmallVec(k -> x0[k] + fm[k] / ((D + 1) * vol), Val(D)) : xc

    # Wall distance: how far the fluid centroid is from the wall plane,
    # along the wall normal (needed by a diffusive flux, not an inviscid one).
    # The third use of the same theorem: with g(x) = (x - x0).n_w,
    # div((g^2/2) n_w) = g, so V*(xbar - x0).n_w = sum_f (n_w.n_f) *
    # integral_f (g^2/2) dA over the mesh faces alone -- quadratic in the
    # integrand, so it needs the aperture's second moment (_clipFace's
    # 'moment'), unlike the volume above. n_w points OUT of the fluid, so
    # (xbar - x0).n_w is negative and the distance is its negation.
    nw = aw > 0 ? SmallVec(d -> w[d] / aw, Val(D)) : SmallVec(d -> T(d == 1), Val(D))
    acc = 0.0
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      dd     = faceDirection(grid, f)
      kf     = faceCutIndex[f]
      A      = kf == 0 ? faceArea(grid, f)     : fArea[kf]
      xb     = kf == 0 ? faceCentroid(grid, f) : fCentroid[kf]
      fm     = kf == 0 ? _fullFaceMoment(grid, f, Val(D)) : fMoment[kf]
      g      = dot(xb - x0, nw)
      acc   += 0.5 * (-sgn) * nw[dd] * (A * g^2 + _momentForm(fm, dd, nw, Val(D)))
    end
    dw = -acc / vol

    # A cut cell whose wall has no area, or whose volume falls outside its own
    # range, is one the mesh does not resolve there -- counted and clamped
    # rather than raised (state redistribution is what such a cell needs). The
    # floor is MIN_CUT_FRACTION of the cell, not zero, since the residual
    # divides by it; the wall distance gets the same floor as a length, for
    # the same reason (faceConductance divides by it).
    #
    # 'hc' is the cell's own length scale (the edge of the cube of its
    # volume), needing no accessor beyond what is already in hand -- cellSize
    # is an octree method and this file is written against 'Grid{D}'.
    #
    # So is one whose fluid centroid falls outside its own box: on a sliver the
    # moment's small departure from the planar wall is divided by a tiny
    # volume, and a value placed beyond a face reverses the face's normal
    # distance, which a corrected face gradient turns into a negative weight.
    full = cellVolume(grid, c)
    hc   = full^(1/D)
    if aw <= 0 || vol <= MIN_CUT_FRACTION * full || vol > full ||
       dw <= MIN_CUT_FRACTION * hc || dw > hc || !_inCellBox(grid, c, xf)
      nDegenerate += 1
      vol = clamp(vol, MIN_CUT_FRACTION * full, full)
      dw  = aw > 0 ? clamp(dw, MIN_CUT_FRACTION * hc, hc) : 0.5 * hc
      aw > 0 || (xw = x0)
      # Falls back to the box centroid: a clamped volume no longer matches
      # what the fluid-centroid formula above assumed.
      xf = xc
    end

    push!(cutCell, c)
    push!(cutVolume, vol)
    push!(wallAreaVec, w)
    push!(wallCentroid, xw)
    push!(wallDist, dw)
    push!(fluidCent, xf)
    push!(wallTag, p.tag)
    cutIndex[c] = length(cutCell)
  end

  # Covered cells are marked negatively: they hold no fluid, and cutCellVolume
  # reads zero without having to know they exist. Ghost cells are not marked
  # at all -- boundary-condition slots, not cells of the mesh.
  #
  # The small cells, the whole difficulty of the method: counted here so a
  # driver has the number before it starts rather than finding out from a NaN.
  nSmall = 0
  minFrac = 1.0
  for k in eachindex(cutVolume)
    frac    = cutVolume[k] / cellVolume(grid, cutCell[k])
    minFrac = min(minFrac, frac)
    frac < SMALL_CELL_FRACTION && (nSmall += 1)
  end

  nCovered = 0
  for c = 1:nC
    (classes[c] === COVERED && isNotGhost(grid, c)) || continue
    # Record owned or halo status before embedBoundary! turns every covered
    # cell into a ghost.
    cutIndex[c] = isOwned(grid, c) ? COVERED_OWNED : COVERED_HALO
    nCovered   += 1
  end

  return CutGeometry{D,T}(cutIndex, cutCell, cutVolume,
                          _rowsOf(wallAreaVec), _rowsOf(wallCentroid),
                          wallDist, _rowsOf(fluidCent), wallTag,
                          faceCutIndex, cutFace, fArea, _rowsOf(fCentroid),
                          nCovered, nDegenerate, nSmall, minFrac,
                          emptyRedistribution())
end

# Whether x lies in cell c's box, the extent of its vertices.
function _inCellBox(grid, c, x::SmallVec{D}) where {D}
  for d = 1:D
    lo, hi = Inf, -Inf
    for i = 1 : nCellVerts(grid, c)
      v  = cellVertex(grid, c, i)
      lo = min(lo, v[d])
      hi = max(hi, v[d])
    end
    lo <= x[d] <= hi || return false
  end
  return true
end

# The whole face's second moment about its own centre, for a face of a cut cell
# that is not itself cut. Same convention as '_clipFace': the two in-plane axes
# in increasing order, and a rectangle's product moment is zero by symmetry.
@inline _fullFaceMoment(grid, f::Int, ::Val{1}) = (0.0, 0.0, 0.0)

@inline function _fullFaceMoment(grid, f::Int, ::Val{2})
  ex = faceExtent(grid, f)
  L  = ex[1] + ex[2]                       # one component is zero
  return (L^3 / 12, 0.0, 0.0)
end

@inline function _fullFaceMoment(grid, f::Int, ::Val{3})
  ex = faceExtent(grid, f)
  d  = faceDirection(grid, f)
  ax = d == 1 ? 2 : 1
  ay = d == 3 ? 2 : 3
  return (ex[ay] * ex[ax]^3 / 12, 0.0, ex[ax] * ex[ay]^3 / 12)
end

# n' M n for the in-plane second moment M of a face normal to axis 'd'.
@inline _momentForm(mom, d::Int, n, ::Val{1}) = 0.0

@inline _momentForm(mom, d::Int, n, ::Val{2}) = mom[1] * n[d == 1 ? 2 : 1]^2

@inline function _momentForm(mom, d::Int, n, ::Val{3})
  ax = d == 1 ? 2 : 1
  ay = d == 3 ? 2 : 3
  return mom[1]*n[ax]^2 + 2*mom[2]*n[ax]*n[ay] + mom[3]*n[ay]^2
end

# A vector of SmallVecs as an n x D matrix. The build accumulates with 'push!'
# because it does not know the count in advance; what it stores is the dense
# layout the accessors read.
function _rowsOf(v::Vector{SmallVec{D,T}}) where {D,T}
  M = zeros(T, length(v), D)
  for i in eachindex(v), d = 1:D
    M[i,d] = v[i][d]
  end
  return M
end


# Cut-geometry checks.

# Check the cut geometry directly, cell by cell, rather than inferring it from
# a conserved total. The returned fluid volume is reduced across ranks for
# comparison with an analytic value. Complete the reduction before raising so
# every rank follows the same collective path.
function checkCutInvariants(cut::CutGeometry{D,T}, grid::Grid{D}) where {D,T}
  for k = 1 : length(cut)
    c = cut.cutCell[k]
    isOwned(grid, c) || continue

    # The divergence theorem must hold bit for bit (=== 0.0).
    for d = 1:D
      s = zero(T)
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        faceDirection(grid, f) == d || continue
        s += -sgn * cutFaceArea(cut, grid, f)
      end
      s + cut.wallAreaVec[k,d] === 0.0 ||
        error("cut cell ", c, ": sum_f A_f n_f is ", s + cut.wallAreaVec[k,d],
              " in direction ", d, ", not 0.0")
    end

    # Check volume, wall area, wall distance, and centroid bounds.
    v = cut.cutVolume[k]
    (0 <= v <= cellVolume(grid, c)) ||
      error("cut cell ", c, ": volume ", v, " outside (0, ", cellVolume(grid, c), "]")
    isfinite(wallArea(cut, k)) ||
      error("cut cell ", c, ": wall area is not finite")
    # faceConductance divides by the wall distance, so it must be positive.
    dw = wallDistance(cut, k)
    (isfinite(dw) && dw > 0) ||
      error("cut cell ", c, ": wall distance ", dw, " is not finite and positive")
    for d = 1:D
      isfinite(cut.wallCentroid[k,d]) ||
        error("cut cell ", c, ": wall centroid is not finite")
    end
  end

  # Each aperture lies between zero and the full face area.
  for k = 1 : length(cut.cutFace)
    f = cut.cutFace[k]
    a = cut.faceArea[k]
    (0 <= a <= faceArea(grid, f) * (1 + 1e-12)) ||
      error("face ", f, ": aperture ", a, " outside [0, ", faceArea(grid, f), "]")
  end

  # The fluid volumes tile the remaining domain. Return one global value on a
  # decomposed mesh.
  vol = zero(T)
  for c = 1 : grid.nCells
    isOwned(grid, c) || continue
    vol += cutCellVolume(cut, grid, c)
  end
  return globalSum(grid, vol)
end

"""
    cutReport(grid.cut)

This rank's cut cells, as a named tuple: `cut`, the cut cells; `faces`, the
faces the body cuts; `covered`, the cells inside the solid; `degenerate`, the
cut cells clamped to the smallest fraction of their box; `small`, those state
redistribution merges; and `minFraction`, the smallest cut cell's share of its
box, which does not grow with refinement and is the number to look at before a
run. It reduces nothing across ranks: `globalMin(grid,
cutReport(grid.cut).minFraction)` is the whole domain's.
"""
function cutReport(cut::CutGeometry)
  return (cut = length(cut), faces = length(cut.cutFace), covered = cut.nCovered,
          degenerate = cut.nDegenerate, small = cut.nSmall,
          minFraction = cut.minFraction)
end
