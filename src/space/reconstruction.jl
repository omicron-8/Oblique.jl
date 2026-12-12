# Reconstruction: the face states from the cell states, first or second order,
# and the limited slopes a second-order state extrapolates with.

# How a cell beside a condition's face reconstructs, and what the condition
# answers to. 'CellBoundary()': the cell reconstructs at first order, and the
# condition answers to the cell's state through its ghost. 'FaceBoundary()': the
# cell takes a one-sided slope from its own side, its state is extrapolated to
# the face, and the condition answers to that state there, which a steady flow
# through an open boundary needs to converge at second order.
abstract type BoundaryReconstruction end

"""
    CellBoundary()

A cell beside a boundary face reconstructs at first order, and the face's
condition answers to the cell's own state through its ghost: the treatment
before `FaceBoundary`, which a `GhostCellWall` takes alone.
"""
struct CellBoundary <: BoundaryReconstruction end

"""
    FaceBoundary()

A cell beside a boundary face takes a one-sided slope from its own side,
bounded by the ghost of a wall or a zero gradient; its state is extrapolated to
the face, and an open boundary's condition answers to that state there. A
steady flow through an opening converges at second order under it, with a
smaller error than under `CellBoundary`. The default. A cell keeps its slope
only if every face state it extrapolates is usable, and a cut cell keeps none.
"""
struct FaceBoundary <: BoundaryReconstruction end

"""
    CellStates()

No reconstruction: every face takes its two cells' own states, at every stage,
whatever the scheme, which is the first-order stage under a scheme of higher
order in time. A central or split flux takes it. `MUSCLHancock`, whose
corrector reuses its predictor's slope, refuses it.
"""
struct CellStates <: Reconstruction end

@inline buildsSlopes(::CellStates) = false

# The WENO family on the box: fifth-order weighted essentially
# non-oscillatory reconstruction, finite-volume and dimension by dimension, in
# the reconstruction variables. Each face state is its cell's value plus the
# weighted mean of three quadratic candidates' corrections, from the five cells
# along the face's normal, so a uniform state passes bit for bit; the right
# state is the left state's function of the mirrored cells. 'WENOJS()' weights
# by Jiang and Shu's smoothness indicators (1996), 'WENOZ()' by Borges et al.'s
# (2008, the power 2 of Don and Borges 2013), which keeps fifth order where a
# smooth field's derivative vanishes. The small constant is Jiang and Shu's 1e-6
# times the square of the stencil's largest value, so the data's units do not
# decide how small a wiggle is, with a floor that keeps the weights finite in
# 'Float32'. A candidate that would read past a cell holding a state of its own
# is dropped and the others' weights renormalised, so beside a condition the
# stencil falls to two candidates and then one. The face is a point in
# 1D, where the scheme is fifth order; in 2D and 3D one point a face holds it
# to second. 'projection = Characteristic()' reconstructs the characteristic
# variables at each face where the physics states them.
abstract type WENO <: Reconstruction end

"""
    WENOJS(; projection = ComponentWise())

Jiang and Shu's fifth-order WENO reconstruction [JiangShu1996](@cite), on a box
that is not graded, dimension by dimension: each face state is its cell's value
plus the nonlinearly weighted mean of three candidates' corrections. Fifth order
in 1D, second in 2D and 3D with one flux a face, but far nearer than a limited
reconstruction. Beside a condition the candidates that would read past it are
dropped. Its halo is three cells, so a periodic box must reach across through a
halo. `projection = Characteristic()` reconstructs the characteristic
variables.
"""
struct WENOJS{P<:StateProjection} <: WENO
  projection :: P
  WENOJS(; order::Integer = 5, projection::StateProjection = ComponentWise()) =
    (checkWENOOrder(order); new{typeof(projection)}(projection))
end

"""
    WENOZ(; projection = ComponentWise())

`WENOJS` with Borges et al.'s weights [Borges2008](@cite), which keep fifth
order where a smooth field's derivative vanishes.
"""
struct WENOZ{P<:StateProjection} <: WENO
  projection :: P
  WENOZ(; order::Integer = 5, projection::StateProjection = ComponentWise()) =
    (checkWENOOrder(order); new{typeof(projection)}(projection))
end

"""
    TENO(; cutoff = 1e-5, projection = ComponentWise())

Fu, Hu and Adams' targeted ENO [FuHuAdams2016](@cite): each candidate of
`WENOJS`'s three kept at its linear weight or dropped, by its share of their
smoothness against `cutoff`. Where the flow is resolved it is the linear
fifth-order scheme bit for bit, whose only dissipation is its upwind bias; at a
discontinuity it takes the candidates that do not cross it, and where the mesh
is coarse for the flow it dissipates less than WENO-Z.
"""
struct TENO{P<:StateProjection} <: WENO
  cutoff     :: Float64
  projection :: P
  function TENO(; order::Integer = 5, cutoff::Real = 1.0e-5,
                projection::StateProjection = ComponentWise())
    checkWENOOrder(order)
    0 < cutoff < 1 / 3 ||
      error("TENO's cut-off is a share of the three candidates' and lies in (0, 1/3).")
    return new{typeof(projection)}(Float64(cutoff), projection)
  end
end
checkWENOOrder(order) = order == 5 || error("The WENO reconstructions are of order 5.")

# What the three candidates are fitted to: cell averages, whose face values a
# finite-volume WENO reconstructs, or point values at the cells' centres, which
# a finite-difference space interpolates to the face. The two differ in their
# candidates and their linear weights, (1, 6, 3)/10 against (1, 10, 5)/16, and
# share the stencil, its smoothness indicators and every weighting.
struct Reconstructs end
struct Interpolates end

@inline buildsSlopes(::WENO) = false

# How far a stage reads from a cell: the gradient's stencil and a face beyond
# it where the reconstruction builds slopes, its face neighbours where not, and
# under a WENO the five cells along each face's normal. The gradient is the
# space's, or a 1D limiter's ratio's from the upwind cell ('slopeGradient').
@inline stageReach(reconstruction::Reconstruction, gradient) =
  buildsSlopes(reconstruction) ? 1 + gradientReach(slopeGradient(reconstruction, gradient)) : 1

@inline slopeGradient(::Reconstruction, gradient) = gradient
@inline slopeGradient(limiter::OneDLimiter{<:UpwindGradient}, gradient) = ratioGradient(limiter)
@inline stageReach(::WENO, gradient) = 3

# Along axis d of the box from cell c toward a face, 'dir' its side (+1 the high
# one): the stride to step by, and whether the cells two and one back and one
# and two ahead are in the box and hold a state of their own.
@inline function wenoLine(grid::CartesianGridView, c, d, dir)
  step = dir * pick(grid.S_stride, d)
  i    = pick(ijkOfIndex(grid.S_N, c), d)
  n    = pick(grid.S_N, d)
  m2   = 1 <= i - 2dir <= n && hasRealState(grid, c - 2step)
  m1   = 1 <= i - dir <= n && hasRealState(grid, c - step)
  p1   = 1 <= i + dir <= n && hasRealState(grid, c + step)
  p2   = 1 <= i + 2dir <= n && hasRealState(grid, c + 2step)
  return step, m2, m1, p1, p2
end

# Every computed face's two states by the WENO, each from its own cell's line;
# a side that holds no state takes its cell's value. A characteristic projection
# reconstructs component by component for a physics that states no eigenvectors.
wenoFaces!(weno::WENO, U_fL, U_fR, hostGrid::CartesianGrid, W, physics, exec) =
  wenoFaces!(projectionFor(weno.projection, physics), weno, U_fL, U_fR, hostGrid, W, physics, exec)

@inline projectionFor(::ComponentWise, physics) = ComponentWise()
@inline projectionFor(::Characteristic, physics) = characteristicProjection(physics)

function wenoFaces!(::ComponentWise, weno::WENO, U_fL, U_fR, hostGrid::CartesianGrid,
                    W::AbstractMatrix{T}, physics, exec) where {T}
  nv   = nVars(physics)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    d = faceDirection(grid, f)
    sL, lm2, lm1, l1, l2 = wenoLine(grid, cL, d, 1)
    sR, rm2, rm1, r1, r2 = wenoLine(grid, cR, d, -1)
    aL, aR = hasRealState(grid, cL), hasRealState(grid, cR)
    for k = 1 : nv
      U_fL[f, k] = aL ? wenoFace(weno, W, k, cL, sL, lm2, lm1, l1, l2) : W[cL, k]
      U_fR[f, k] = aR ? wenoFace(weno, W, k, cR, sR, rm2, rm1, r1, r2) : W[cR, k]
    end
  end
  return
end

# In the characteristic variables of the face's mean state, in the face frame:
# the five cells' states projected on its left eigenvectors, each characteristic
# value's correction weighted as a component's is, and the corrections taken back
# by its right eigenvectors and added to the cell's state, so a uniform state
# passes bit for bit. A face whose mean state is not admissible, which only a
# failing cell gives, takes its cells' states.
function wenoFaces!(::Characteristic, weno::WENO, U_fL, U_fR, hostGrid::CartesianGrid,
                    W::AbstractMatrix{T}, physics, exec) where {T}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    aL, aR = hasRealState(grid, cL), hasRealState(grid, cR)
    uL, uR = loadState(W, cL, physics), loadState(W, cR, physics)
    frame  = faceFrame(grid, f)
    mean   = toFaceFrame(frame, physics, (uL + uR) / 2)
    if (aL || aR) && admissibleState(physics, mean)
      basis = characteristicBasis(physics, mean, primitives(physics, mean))
      d = faceDirection(grid, f)
      if aL
        sL, lm2, lm1, l1, l2 = wenoLine(grid, cL, d, 1)
        uL = characteristicFace(weno, basis, frame, physics, W, cL, sL, lm2, lm1, l1, l2)
      end
      if aR
        sR, rm2, rm1, r1, r2 = wenoLine(grid, cR, d, -1)
        uR = characteristicFace(weno, basis, frame, physics, W, cR, sR, rm2, rm1, r1, r2)
      end
    end
    storeState!(U_fL, f, uL)
    storeState!(U_fR, f, uR)
  end
  return
end

@inline characteristicFace(weno::WENO, basis, frame, physics, W, c, step, am2::Bool, am1::Bool,
                           a1::Bool, a2::Bool) =
  characteristicFace(Reconstructs(), weno, basis, frame, physics, W, c, step, am2, am1, a1, a2)

@inline function characteristicFace(kind, weno::WENO, basis, frame, physics, W, c, step, am2::Bool,
                                    am1::Bool, a1::Bool, a2::Bool)
  u0 = loadState(W, c, physics)
  k0, k1, k2 = am2 && am1, am1 && a1, a1 && a2
  (k0 || k1 || k2) || return u0
  w0  = characteristicValues(basis, frame, physics, W, c)
  wm2 = am2 ? characteristicValues(basis, frame, physics, W, c - 2step) : w0
  wm1 = am1 ? characteristicValues(basis, frame, physics, W, c - step)  : w0
  w1  = a1  ? characteristicValues(basis, frame, physics, W, c + step)  : w0
  w2  = a2  ? characteristicValues(basis, frame, physics, W, c + 2step) : w0
  dw  = SmallVec(j -> wenoCorrection(kind, weno, wm2[j], wm1[j], w0[j], w1[j], w2[j], k0, k1, k2),
                 Val(nVars(physics)))
  return u0 + fromFaceFrame(frame, physics, fromCharacteristic(basis, dw))
end

@inline characteristicValues(basis, frame, physics, W, c) =
  toCharacteristic(basis, toFaceFrame(frame, physics, loadState(W, c, physics)))

# One face state of column k from cell c, 'step' the stride toward the face, and
# whether the cells two and one back and one and two ahead hold a state.
@inline wenoFace(weno::WENO, W::AbstractMatrix, k, c, step, am2::Bool, am1::Bool, a1::Bool,
                 a2::Bool) = wenoFace(Reconstructs(), weno, W, k, c, step, am2, am1, a1, a2)

@inline function wenoFace(kind, weno::WENO, W::AbstractMatrix, k, c, step, am2::Bool, am1::Bool,
                          a1::Bool, a2::Bool)
  v0  = W[c, k]
  vm2 = am2 ? W[c - 2step, k] : v0
  vm1 = am1 ? W[c - step, k]  : v0
  v1  = a1  ? W[c + step, k]  : v0
  v2  = a2  ? W[c + 2step, k] : v0
  return v0 + wenoCorrection(kind, weno, vm2, vm1, v0, v1, v2, am2 && am1, am1 && a1, a1 && a2)
end

# The weighted mean of the candidates' corrections to v0, over those that are
# kept ('k0', 'k1', 'k2').
@inline wenoCorrection(weno::WENO, vm2::T, vm1::T, v0::T, v1::T, v2::T, k0::Bool, k1::Bool,
                       k2::Bool) where {T} =
  wenoCorrection(Reconstructs(), weno, vm2, vm1, v0, v1, v2, k0, k1, k2)

@inline function wenoCorrection(kind, weno::WENO, vm2::T, vm1::T, v0::T, v1::T, v2::T, k0::Bool,
                                k1::Bool, k2::Bool) where {T}
  z = zero(T)
  (k0 || k1 || k2) || return z

  e0, e1, e2 = candidateCorrections(kind, vm2, vm1, v0, v1, v2)
  b0, b1, b2 = smoothnessIndicators(vm2, vm1, v0, v1, v2)
  eps = wenoEpsilon(vm2, vm1, v0, v1, v2)
  d0, d1, d2 = linearWeights(kind, T)
  if k0 && k1 && k2
    a0, a1w, a2w = wenoWeights(weno, b0, b1, b2, d0, d1, d2, eps)
  else
    a0 = k0 ? d0 / (eps + b0)^2 : z
    a1w = k1 ? d1 / (eps + b1)^2 : z
    a2w = k2 ? d2 / (eps + b2)^2 : z
  end
  return ((a0 * e0 + a2w * e2) + a1w * e1) / ((a0 + a2w) + a1w)
end

# Each candidate's correction to v0, the face's value less the cell's: the
# quadratics through the cell averages of i-2..i, i-1..i+1 and i..i+2, or
# through the point values there, evaluated at the face i + 1/2.
@inline candidateCorrections(::Reconstructs, vm2, vm1, v0, v1, v2) =
  ((2 * (vm2 - vm1) + 5 * (v0 - vm1)) / 6, ((v0 - vm1) + 2 * (v1 - v0)) / 6,
   (4 * (v1 - v0) - (v2 - v1)) / 6)
@inline candidateCorrections(::Interpolates, vm2, vm1, v0, v1, v2) =
  ((3 * (vm2 - vm1) + 7 * (v0 - vm1)) / 8, ((v0 - vm1) + 3 * (v1 - v0)) / 8,
   (5 * (v1 - v0) - (v2 - v1)) / 8)

# The linear weights that make the three candidates' mean the fifth-order
# reconstruction, or interpolation, from the five cells.
@inline linearWeights(::Reconstructs, ::Type{T}) where {T} =
  (convert(T, 0.1), convert(T, 0.6), convert(T, 0.3))
@inline linearWeights(::Interpolates, ::Type{T}) where {T} =
  (convert(T, 1 / 16), convert(T, 10 / 16), convert(T, 5 / 16))

# Jiang and Shu's smoothness indicators of the three candidates.
@inline function smoothnessIndicators(vm2::T, vm1::T, v0::T, v1::T, v2::T) where {T}
  c13, c14 = convert(T, 13 / 12), convert(T, 1 / 4)
  b0 = c13 * (vm2 - 2 * vm1 + v0)^2 + c14 * (vm2 - 4 * vm1 + 3 * v0)^2
  b1 = c13 * ((vm1 + v1) - 2 * v0)^2 + c14 * (v1 - vm1)^2
  b2 = c13 * (v2 - 2 * v1 + v0)^2 + c14 * (v2 - 4 * v1 + 3 * v0)^2
  return b0, b1, b2
end

# The small constant of the weights: 1e-6 times the square of the stencil's
# largest value, with a floor that keeps the weights finite in 'Float32'.
@inline function wenoEpsilon(vm2::T, vm1::T, v0::T, v1::T, v2::T) where {T}
  m = max(abs(vm2), abs(vm1), abs(v0), abs(v1), abs(v2))
  return convert(T, 1.0e-6) * m * m + convert(T, 1000) * sqrt(floatmin(T))
end

# The unnormalised weights of the three candidates.
@inline wenoWeights(::WENOJS, b0, b1, b2, d0, d1, d2, eps) =
  (d0 / (eps + b0)^2, d1 / (eps + b1)^2, d2 / (eps + b2)^2)

@inline function wenoWeights(::WENOZ, b0, b1, b2, d0, d1, d2, eps)
  tau = abs(b0 - b2)
  return (d0 * (1 + (tau / (b0 + eps))^2), d1 * (1 + (tau / (b1 + eps))^2),
          d2 * (1 + (tau / (b2 + eps))^2))
end

# Each share formed against the largest, so the sixth powers cannot overflow,
# and written as products, which a device computes as the host does.
@inline function wenoWeights(w::TENO, b0::T, b1::T, b2::T, d0, d1, d2, eps) where {T}
  tau  = abs(b0 - b2)
  r0, r1, r2 = 1 + tau / (b0 + eps), 1 + tau / (b1 + eps), 1 + tau / (b2 + eps)
  rmax = max(r0, r1, r2)
  g0, g1, g2 = sixthPower(r0 / rmax), sixthPower(r1 / rmax), sixthPower(r2 / rmax)
  keep = convert(T, w.cutoff) * ((g0 + g2) + g1)
  z    = zero(T)
  return (g0 >= keep ? d0 : z, g1 >= keep ? d1 : z, g2 >= keep ? d2 : z)
end

@inline sixthPower(x) = (x2 = x * x; x2 * x2 * x2)

function reconstruct1st!(U_fL, U_fR, hostGrid, U, physics, exec)
  # First-order reconstruction.

  nf  = nComputedFaces(hostGrid)
  nv  = nVars(physics)
  grid = gridView(hostGrid, exec)

  forEachCell(exec, 1:nf) do f
    cL = LCell(grid, f)
    cR = RCell(grid, f)
    for k = 1 : nv
      U_fL[f,k] = U[cL,k]
      U_fR[f,k] = U[cR,k]
    end
  end
    
end # reconstruct1st!

function reconstructFaces!(U_fL, U_fR, hostGrid::Grid{D}, slope, U::AbstractMatrix{T}, physics,
                           exec, boundary::BoundaryReconstruction) where {D,T}
  # Extrapolate cell values and limited slopes to the left and right face states.
  # SmallVec keeps the coordinate arithmetic allocation-free, and the offsets
  # are taken in the state's float type.

  nf = nComputedFaces(hostGrid)
  nv = nVars(physics)
  grid = gridView(hostGrid, exec)

  forEachCell(exec, 1:nf) do f
    cL = LCell(grid, f)
    cR = RCell(grid, f)
    faceCent = faceCentroid(grid, f)

    # grid.nCells includes ghosts, so index bounds cannot identify boundaries.
    if hasRealState(grid, cL) && hasRealState(grid, cR)
      # Extrapolate from valueLocation, the same point used by the gradient fit.
      # It differs from cellCentroid only for cut cells.
      dxL = convert(SmallVec{D,T}, faceCent - valueLocation(grid, cL))
      dxR = convert(SmallVec{D,T}, faceCent - valueLocation(grid, cR))

      for var = 1 : nv
        # Left state.
        U_fL[f,var] = U[cL,var] + dot(SmallVec(d -> slope[cL,var,d], Val(D)), dxL)

        # Right state.
        U_fR[f,var] = U[cR,var] + dot(SmallVec(d -> slope[cR,var,d], Val(D)), dxR)
      end

    else
      ghostFaceStates!(boundary, U_fL, U_fR, U, slope, grid, f, cL, cR, faceCent, nv, Val(D))
    end
  end # loop faces

  return
end # reconstructFaces!

# A face beside a condition's ghost. Under 'CellBoundary' each side is its cell's
# state; under 'FaceBoundary' the real side is extrapolated as any face state is,
# and the ghost's side is its cell's until the condition answers at the face.
@inline function ghostFaceStates!(::CellBoundary, U_fL, U_fR, U, slope, grid, f, cL, cR, faceCent,
                                  nv, ::Val{D}) where {D}
  for var = 1 : nv
    U_fL[f,var] = U[cL,var]
    U_fR[f,var] = U[cR,var]
  end
  return
end

@inline function ghostFaceStates!(::FaceBoundary, U_fL, U_fR, U::AbstractMatrix{T}, slope, grid, f,
                                  cL, cR, faceCent, nv, ::Val{D}) where {T,D}
  realL = hasRealState(grid, cL)
  c     = realL ? cL : cR
  dx    = convert(SmallVec{D,T}, faceCent - valueLocation(grid, c))
  for var = 1 : nv
    extrapolated = U[c,var] + dot(SmallVec(d -> slope[c,var,d], Val(D)), dx)
    U_fL[f,var]  = realL ? extrapolated : U[cL,var]
    U_fR[f,var]  = realL ? U[cR,var] : extrapolated
  end
  return
end

# Under 'FaceBoundary' a cell beside a condition keeps its slope only if every
# face state it extrapolates is usable, and otherwise reconstructs at first
# order on all its faces, as under 'CellBoundary', so that its faces still
# average to the cell. Toward the condition nothing bounds the extrapolation: a
# cell in the expansion behind a Mach 6 inlet extrapolated a negative density
# there, and the one face replaced by the cell's state left the stage state
# unphysical.
dropUnusableBoundarySlopes!(::CellBoundary, rv, slope, hostGrid, W, physics, exec) = nothing

function dropUnusableBoundarySlopes!(::FaceBoundary, rv, slope, hostGrid::Grid{D}, W, physics,
                                     exec) where {D}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:hostGrid.nCells) do c
    (cellNeedsGradient(grid, c) && cellHasBoundary(grid, c)) || return
    w_c = loadState(W, c, physics)
    if !extrapolatesUsably(rv, physics, grid, w_c, slope, c, Val(D))
      for k in axes(slope, 2), d = 1:D
        slope[c, k, d] = zero(eltype(slope))
      end
    end
  end
  return
end

@inline function extrapolatesUsably(rv, physics, grid, w_c::SmallVec{N,T}, slope, c,
                                    ::Val{D}) where {N,T,D}
  x_c = valueLocation(grid, c)
  for i = 1:nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    dx = convert(SmallVec{D,T}, faceCentroid(grid, f) - x_c)
    w  = SmallVec(k -> w_c[k] + dot(SmallVec(d -> slope[c, k, d], Val(D)), dx), Val(N))
    usableFaceState(rv, physics, w) || return false
  end
  return true
end

# A periodic ghost copies the slope of the interior cell that supplies its
# state, and names that cell through 'periodicImage' for the reason the state
# copy does: the paired group's arrays are the host's.
function copyPeriodicSlopes!(slope, hostGrid::Grid, exec)
  grid = gridView(hostGrid, exec)
  for group in values(hostGrid.boundaryGroup)
    group.boundaryCondition isa Periodic || continue
    ga    = boundaryArrays(hostGrid, group, exec)
    gcell = ga.gcell
    reps  = ga.ghostRep
    forEachCell(exec, 1:length(reps)) do i
      g = gcell[reps[i]]
      m = periodicImage(grid, g)
      for var in axes(slope, 2), d in axes(slope, 3)
        slope[g, var, d] = slope[m, var, d]
      end
    end
  end
  return
end

function reconstruct2nd!(U_fL, U_fR, grid::Grid, slope, U, V, useOldSlope, problem, ws, exec)
  # Second-order reconstruction.

  # Build slopes in the selected reconstruction variables. For ConservedVars,
  # W is U itself.
  physics = problem.physics
  space   = problem.space
  wsMark  = mark!(ws)
  W = reconstructionVars!(space.reconstructVars, physics, U, V, ws, exec)

  if !useOldSlope
    slope .= 0.0
    buildSlopes!(space.reconstruction, slope, grid, W, V, problem, ws, exec)
    copyPeriodicSlopes!(slope, grid, exec)
  end
  dropUnusableBoundarySlopes!(space.boundary, space.reconstructVars, slope, grid, W, physics, exec)

  reconstructFaces!(U_fL, U_fR, grid, slope, W, physics, exec, space.boundary)
  faceStatesToConserved!(space.reconstructVars, U_fL, U_fR, grid, U, physics, exec, space.boundary)

  release!(ws, wsMark)

  return
end # reconstruct2nd!

function buildSlopes!(limiter::MultiDLimiter, slope, hostGrid::Grid{D}, U, V, problem, ws,
                     exec) where {D}
  # Construct slopes with a multidimensional limiter.

  nc       = hostGrid.nCells
  grid     = gridView(hostGrid, exec)
  boundary = problem.space.boundary

  # Every variable's gradient in one call, written straight into 'slope',
  # which already has the (cell, variable, direction) shape a gradient field
  # needs -- so this needs no gradient array of its own and the limiter below
  # scales each entry in place. Whether 'grad' fuses the stencil traversal or
  # loops over the columns is its decision and depends on the mesh; the
  # workspace is for the fused form's per-chunk right-hand sides, which are
  # kilobytes and must be the arena's rather than the host's for a device run.
  # 'grad' writes G in place and its union-typed return is discarded, which
  # would otherwise make later reads type-unstable.
  _, gradFail = grad!(slope, problem.space.gradient, hostGrid, U, exec,
                      cells = grid.needsGradient, ws = ws,   # the VIEW's copy
                      neighbours = boundaryNeighbours(boundary, hostGrid, exec))
  checkFailure(hostGrid, gradFail, "the cell gradient")
  wsMark = mark!(ws)
  bounds = boundingGhosts(boundary, hostGrid, ws, exec)
  nv     = nVars(problem.physics)

  # The interior cells in one launch, each cell limiting its variables one
  # after another, and the cells beside a condition in another. A boundary
  # cell's slope is many times an interior cell's work, and a device's group of
  # work items holding one of each would take both; so where the backend keeps
  # their list, the second launch is over that list alone, a work item for each
  # variable of each cell, a variable's cells side by side. Slopes are built
  # only where reconstruction reads them; other entries stay zero.
  forEachCell(exec, 1:nc) do c
    (cellNeedsGradient(grid, c) && !cellHasBoundary(grid, c)) || return

    # Bound the slope over the wide neighbourhood, independent of the
    # stencil used to compute the gradient.
    cNeighb = stencil(grid, c, WideNeighbours())
    cent_c  = valueLocation(grid, c)
    points  = limiterPoints(limiter)
    npoints = limitPointCount(points, grid, c, Val(D))

    for var = 1:nv
      umax = U[c, var]
      umin = U[c, var]
      for i = 1:length(cNeighb)
        cc = cNeighb[i]
        umin = min(umin, U[cc, var])
        umax = max(umax, U[cc, var])
      end

      # Sample at the limiter's points. 'slope' holds this variable's
      # unlimited gradient until the limited one replaces it.
      G_c = SmallVec(d -> slope[c, var, d], Val(D))
      G_l = limitedGradient(limiter, G_c, U[c, var], umin, umax, npoints,
                            i -> limitPoint(points, grid, c, i, Val(D)), cent_c)

      for d = 1 : D
        slope[c, var, d] = G_l[d]
      end
    end
  end

  listed = boundarySlopeCells(hostGrid, exec)
  if listed === nothing
    forEachCell(exec, 1:nc) do c
      (cellNeedsGradient(grid, c) && cellHasBoundary(grid, c)) || return
      for var = 1:nv
        boundaryCellSlope!(boundary, limiter, slope, grid, U, bounds, c, var, Val(D))
      end
    end
  else
    nb = length(listed)
    forEachCell(exec, 1:nb*nv) do k
      var = (k - 1) ÷ nb + 1
      c   = listed[k - (var - 1) * nb]
      boundaryCellSlope!(boundary, limiter, slope, grid, U, bounds, c, var, Val(D))
    end
  end

  release!(ws, wsMark)
  return
end

# The cells beside a condition whose slope reconstruction reads, listed once a
# mesh by a backend that keeps buffers; any other goes over every cell and
# asks, which needs no list.
function boundarySlopeCells(hostGrid, exec)
  keepsBuffers(exec) || return nothing
  mesh = hostGrid.mesh
  kept = keptFor(k -> k[1] === mesh, exec, :boundarySlopeCells) do
    cells = [c for c = 1:hostGrid.nCells if cellNeedsGradient(mesh, c) && cellHasBoundary(mesh, c)]
    (mesh, deviceStore(exec, cells))
  end
  return kept[2]
end

# The cells a gradient is fitted over: the stencil, or under 'FaceBoundary' its
# cells with a state of their own, so a cell beside a condition's face fits
# its own side.
@inline boundaryNeighbours(::CellBoundary, hostGrid, exec) = nothing
@inline boundaryNeighbours(::FaceBoundary, hostGrid, exec) = realStateMask(hostGrid, exec)

# A cell beside a condition's face: no slope, or under 'FaceBoundary' its own
# side's gradient limited as any cell is, at the limiter's points, its vertices
# or its faces' centroids. Toward a wall or a
# zero gradient the condition's ghost bounds it, its state in the envelope, as
# a mirror bounds a cell at a plane of symmetry. Toward an opening that answers
# at its faces no ghost does. A cell beside one opening limits its slope's
# parts along the opening and along its normal apart ('besideOpening'), then
# the whole at its vertices away from the opening: so a linear field passes,
# the values at the faces along the opening are bounded as at any face, and a
# row standing out along the opening is not carried further toward it. One
# limiter factor for the whole slope, sampled along the opening, cut a real
# normal slope on the sign of a round-off along a flow uniform there, and
# broke a bow shock's mirror symmetry from its inflow; the normal part left
# free, the row under a flat plate's open top grew a sawtooth until its
# pressure went negative. A cell beside two openings, a corner's, takes one
# factor, its points toward one opening taken along it and those toward two
# left out: taken along both a vertex lies on their common edge, which a coarser
# neighbour beside it need not reach. In 1D the samples are the cell's
# neighbours across its faces, a bounding ghost at the cell's mirror image
# across its face, where the ghost's state lives on every mesh, and an
# opening's the cell itself; at the faces' centroids, the face toward a cell or
# a bounding ghost and none toward an opening. A point left out samples the
# cell itself, which bounds nothing. The bound at a condition's face reads the
# envelope that holds the condition's ghost, as a vertex on that face does.
# Beside a zero gradient the gradient loses its component along that face's
# normal before it is limited. A cut cell keeps no slope under either: its wall
# is first order by design.
@inline function boundaryCellSlope!(::CellBoundary, limiter, slope, grid, U, bounds, c, var,
                                    ::Val{D}) where {D}
  slope[c, var, :] .= 0.0
  return
end

@inline function boundaryCellSlope!(::FaceBoundary, limiter, slope, grid, U, bounds, c, var,
                                    ::Val{D}) where {D}
  if isCutCell(grid, c)
    slope[c, var, :] .= 0.0
    return
  end
  umin, umax = boundaryEnvelope(grid, U, bounds, c, var)
  G_c    = withoutZeroGradientNormals(SmallVec(d -> slope[c, var, d], Val(D)), grid, bounds, c)
  u_c    = U[c, var]
  cent_c = valueLocation(grid, c)
  points = limiterPoints(limiter)
  if D == 1
    G_l = limitedGradient(limiter, G_c, u_c, umin, umax, nCellFaces(grid, c),
                          i -> sampleAcross(points, grid, bounds, c, i, cent_c), cent_c)
  else
    npoints = limitPointCount(points, grid, c, Val(D))
    opening = openingFace(grid, bounds, c)
    if opening != 0
      G_c = besideOpening(limiter, G_c, grid, U, bounds, c, var, opening, u_c, umin, umax, cent_c)
      G_l = limitedGradient(limiter, G_c, u_c, umin, umax, npoints,
                            i -> pointSample(grid, bounds, c, limitPoint(points, grid, c, i, Val(D)),
                                             cent_c, false, true),
                            cent_c)
    else
      G_l = limitedGradient(limiter, G_c, u_c, umin, umax, npoints,
                            i -> pointSample(grid, bounds, c, limitPoint(points, grid, c, i, Val(D)),
                                             cent_c, true, true),
                            cent_c)
    end
  end
  for d = 1 : D
    slope[c, var, d] = G_l[d]
  end
  return
end

# A gradient without its components along the normals of the faces a zero
# gradient's ghost lies across. The normals are made orthonormal first, by
# Gram and Schmidt, since two faces of a corner on a skewed mesh are not at a
# right angle; a normal in the span of those before it adds nothing, and as
# many as the dimension leave no gradient.
@inline function withoutZeroGradientNormals(G::SmallVec{D,T}, grid, bounds, c) where {D,T}
  nought = SmallVec{D,T}(ntuple(_ -> zero(T), Val(D)))
  e1     = nought
  e2     = nought
  count  = 0
  for i = 1:nCellFaces(grid, c)
    g, _, _ = cellFaceGeom(grid, c, i)
    zeroesNormal(grid, bounds, g) || continue
    f, _ = cellFace(grid, c, i)
    n    = convert(SmallVec{D,T}, faceNormal(grid, f))
    n    = n - dot(n, e1) * e1 - dot(n, e2) * e2
    len  = sqrt(dot(n, n))
    len > sqrt(eps(T)) || continue
    n     = n / len
    G     = G - dot(G, n) * n
    count += 1
    count == D && return nought
    if count == 1
      e1 = n
    else
      e2 = n
    end
  end
  return G
end

# Whether a cell is the ghost of a condition that takes the normal component
# off its neighbour's slope.
@inline zeroesNormal(grid, bounds, n) = !hasRealState(grid, n) && bounds[n] == 2

# Whether a cell's state bounds a neighbour's slope: a cell with a state of its
# own, or a wall's ghost.
@inline boundsSlope(grid, bounds, n) = hasRealState(grid, n) || bounds[n] != 0

@inline function sampleAcross(::Vertices, grid, bounds, c, i, cent_c)
  f, _    = cellFace(grid, c, i)
  n, _, _ = cellFaceGeom(grid, c, i)
  hasRealState(grid, n) && return valueLocation(grid, n)
  bounds[n] != 0 && return 2 * faceCentroid(grid, f) - cent_c
  return cent_c
end

@inline function sampleAcross(::FaceCentroids, grid, bounds, c, i, cent_c)
  f, _    = cellFace(grid, c, i)
  n, _, _ = cellFaceGeom(grid, c, i)
  boundsSlope(grid, bounds, n) && return faceCentroid(grid, f)
  return cent_c
end

# The place in a cell's list of faces of its one face toward a ghost that
# bounds nothing, an opening's, or 0 if it has none or several.
@inline function openingFace(grid, bounds, c)
  opening = 0
  for i = 1:nCellFaces(grid, c)
    g, _, _ = cellFaceGeom(grid, c, i)
    boundsSlope(grid, bounds, g) && continue
    opening == 0 || return 0
    opening = i
  end
  return opening
end

# The slope G of a cell beside one opening, its parts along the opening and
# along the opening's normal n limited apart. The part along the opening is
# limited at the limiter's points toward the opening taken along it. The part
# along n carries the cell toward the opening no further than its neighbours
# along the opening, carried there by the same normal slope, would go: a cell
# standing out from all of them by a margin m shortens its increment toward
# the opening by m. A neighbour along the opening is a cell or a bounding
# ghost across a face within 45 degrees of perpendicular to the opening, its
# value brought to the cell's level along n, so a linear field shows no margin.
@inline function besideOpening(limiter, G::SmallVec{D,T}, grid, U, bounds, c, var, opening,
                               u_c, umin, umax, cent_c) where {D,T}
  f, _   = cellFace(grid, c, opening)
  n      = convert(SmallVec{D,T}, faceNormal(grid, f))
  G_n    = dot(G, n)
  G_t    = G - G_n * n
  points = limiterPoints(limiter)
  G_tl, alongKept = limitedAlong(limiter, G_t, u_c, umin, umax,
                                 limitPointCount(points, grid, c, Val(D)),
                                 i -> pointSample(grid, bounds, c, limitPoint(points, grid, c, i, Val(D)),
                                                  cent_c, true, false),
                                 cent_c)
  rise   = G_n * dot(convert(SmallVec{D,T}, faceCentroid(grid, f) - cent_c), n)
  margin = T(Inf)
  for i = 1:nCellFaces(grid, c)
    g, _, _ = cellFaceGeom(grid, c, i)
    boundsSlope(grid, bounds, g) || continue
    h, _ = cellFace(grid, c, i)
    abs(dot(convert(SmallVec{D,T}, faceNormal(grid, h)), n)) < sqrt(T(0.5)) || continue
    d      = convert(SmallVec{D,T}, valueLocation(grid, g) - cent_c)
    margin = min(margin, sign(rise) * (u_c - (U[g, var] - G_n * dot(d, n))))
  end
  phi_n = zero(T) < margin < T(Inf) ? max(zero(T), one(T) - margin / abs(rise)) : one(T)
  (alongKept && phi_n == one(T)) && return G
  return phi_n * G_n * n + G_tl
end

# The part of a slope along an opening limited at the points toward it, and
# whether it is kept as it was: by one factor, kept where that is one, or
# direction by direction, kept where no point moved it.
@inline function limitedAlong(limiter::Union{BarthJespersen,Venkatakrishnan}, G_t, u_c, umin, umax,
                              npoints, point, cent_c)
  phi_t = limiterPhi(limiter, G_t, u_c, umin, umax, npoints, point, cent_c)
  return phi_t * G_t, phi_t == one(phi_t)
end

@inline function limitedAlong(limiter::MultiDirectional, G_t, u_c, umin, umax, npoints, point, cent_c)
  G_tl = limitedGradient(limiter, G_t, u_c, umin, umax, npoints, point, cent_c)
  return G_tl, G_tl === G_t
end

# Where a point of a cell, a vertex or a face's centroid, samples its slope: a
# point toward no opening is itself, if 'away' asks for it; a point toward one
# opening, if 'along' asks for it, is taken along the opening, its offset's
# component along that face's normal taken off; every other is the cell's
# value, which bounds nothing. A point is toward a face when it lies on the
# side of the ghost across it.
@inline function pointSample(grid, bounds, c, x::SmallVec{D,S}, cent_c, along, away) where {D,S}
  x_c    = cellCentroid(grid, c)
  normal = SmallVec{D,S}(ntuple(_ -> zero(S), Val(D)))
  toward = 0
  for i = 1:nCellFaces(grid, c)
    g, _, _ = cellFaceGeom(grid, c, i)
    boundsSlope(grid, bounds, g) && continue
    dot(x - x_c, cellCentroid(grid, g) - x_c) > 0 || continue
    f, _   = cellFace(grid, c, i)
    normal = convert(SmallVec{D,S}, faceNormal(grid, f))
    toward += 1
  end
  toward == 0 && return away ? x : cent_c
  (toward == 1 && along) || return cent_c
  v = x - cent_c
  return cent_c + (v - dot(v, normal) * normal)
end

# The range of a variable over a cell, the members of its stencil that hold a
# state of their own and the walls' ghosts across its faces.
@inline function boundaryEnvelope(grid, U, bounds, c, var)
  umin = U[c, var]
  umax = U[c, var]
  cNeighb = stencil(grid, c, WideNeighbours())
  for i = 1:length(cNeighb)
    cc = cNeighb[i]
    hasRealState(grid, cc) || continue
    umin = min(umin, U[cc, var])
    umax = max(umax, U[cc, var])
  end
  for i = 1:nCellFaces(grid, c)
    g, _, _ = cellFaceGeom(grid, c, i)
    (!hasRealState(grid, g) && bounds[g] != 0) || continue
    umin = min(umin, U[g, var])
    umax = max(umax, U[g, var])
  end
  return umin, umax
end

# Which ghosts bound a boundary cell's slope, one entry a cell: under
# 'FaceBoundary' those of a condition that states 'boundsBoundarySlope', every
# condition but an opening that answers at its faces, 2 where the condition
# also states 'zeroesNormalSlope' and 1 elsewhere. It depends on the mesh and
# the conditions alone, so a backend that keeps buffers keeps it until either
# changes, sparing a device a launch a group and a fill at every gradient; a
# host fills it in the arena each time.
boundingGhosts(::CellBoundary, hostGrid, ws, exec) = nothing

function boundingGhosts(::FaceBoundary, hostGrid, ws, exec)
  keepsBuffers(exec) || return fillBoundingGhosts!(alloc!(ws, hostGrid.nCells), hostGrid, exec)
  mesh     = hostGrid.mesh
  revision = boundaryRevision(hostGrid)
  kept = keptFor(k -> k[1] === mesh && k[2] == revision, exec, :boundingGhosts) do
    (mesh, revision, fillBoundingGhosts!(deviceStore(exec, zeros(Int8, hostGrid.nCells)), hostGrid, exec))
  end
  return kept[3]
end

function fillBoundingGhosts!(mask, hostGrid, exec)
  fill!(mask, zero(eltype(mask)))
  for group in values(hostGrid.boundaryGroup)
    bd = group.boundaryCondition
    boundsBoundarySlope(bd) || continue
    value = convert(eltype(mask), zeroesNormalSlope(bd) ? 2 : 1)
    ga    = boundaryArrays(hostGrid, group, exec)
    gcell = ga.gcell
    reps  = ga.ghostRep
    forEachCell(exec, 1:length(reps)) do i
      mask[gcell[reps[i]]] = value
    end
  end
  return mask
end

function buildSlopes!(limiter::OneDLimiter{AlongLine}, slope, hostGrid::CartesianGrid{D}, U, V,
                     problem, ws, exec) where {D}
  # Construct slopes with a classical one-dimensional limiter. The directions run
  # over 'D', a constant, so 'C_dx' is read at constant indices (see 'pick').
  # A graded axis takes the duct's arithmetic ('boxPairSlope').

  nc       = hostGrid.nCells
  grid     = gridView(hostGrid, exec)
  boundary = problem.space.boundary
  wsMark   = mark!(ws)
  bounds   = boundingGhosts(boundary, hostGrid, ws, exec)
  nv       = nVars(problem.physics)

  # One launch, each cell limiting its variables one after another.
  forEachCell(exec, 1:nc) do c
    # Build slopes only where reconstruction reads them.
    if !cellNeedsGradient(grid, c)
      return
    end

    cNeighb = stencil(grid, c, FaceNeighbours())

    for var = 1:nv, d = 1:D
      cL = cNeighb[2d - 1]
      cR = cNeighb[2d]

      # Periodic ghosts may be differenced against; boundary ghosts may not.
      if !hasRealState(grid, cL) || !hasRealState(grid, cR)
        slope[c, var, d] = boxBoundarySlope(boundary, limiter, grid, U, bounds, c, cL, cR, var, d)
        continue
      end

      dL = U[c, var]  - U[cL, var]
      dR = U[cR, var] - U[c, var]

      slope[c, var, d] = boxPairSlope(grid, limiter, dL, dR, c, d)
    end
  end

  release!(ws, wsMark)
  return
end

# The limited slope along axis d at the middle cell 'b' of three, from the
# differences to it and on from it. On a uniform box the limiter of the two over
# the spacing; on a graded box the duct's arithmetic, the right difference
# scaled to the left spacing ('ductPairSlope'), which is the same on a uniform
# axis of it, its spacings' ratio one exactly.
@inline boxPairSlope(grid::UniformBox, limiter, dL, dR, b, d) =
  tvdLimiter(dL, dR, limiter) / convert(typeof(dL), grid.C_dx[d])

@inline function boxPairSlope(grid::CartesianGridView, limiter, dL, dR, b, d)
  T      = typeof(dL)
  hL, hR = boxSpacings(grid, b, d)
  return tvdLimiter(dL, dR * convert(T, hL / hR), limiter) / convert(T, hL)
end

# A box cell beside a condition's ghost along axis d: no slope, or under
# 'FaceBoundary' the limited pair of the two differences on its own side, in
# the order of position, and none beside a zero gradient.
@inline boxBoundarySlope(::CellBoundary, limiter, grid, U, bounds, c, cL, cR, var, d) =
  zero(eltype(U))

@inline function boxBoundarySlope(::FaceBoundary, limiter, grid, U, bounds, c, cL, cR, var, d)
  realR = hasRealState(grid, cR)
  realR == hasRealState(grid, cL) && return zero(eltype(U))
  zeroesNormal(grid, bounds, realR ? cL : cR) && return zero(eltype(U))
  if realR
    cRR = stencil(grid, cR, FaceNeighbours())[2d]
    hasRealState(grid, cRR) || return zero(eltype(U))
    return boxPairSlope(grid, limiter, U[cR, var] - U[c, var], U[cRR, var] - U[cR, var], cR, d)
  end
  cLL = stencil(grid, cL, FaceNeighbours())[2d - 1]
  hasRealState(grid, cLL) || return zero(eltype(U))
  return boxPairSlope(grid, limiter, U[cL, var] - U[cLL, var], U[c, var] - U[cL, var], cL, d)
end

# The same limiters on a 1D unstructured mesh, a duct, whose every cell has one
# pair: the cells across its two faces, ordered by position, a condition's ghost
# taken as on the box. The right difference is scaled to the left spacing, so on
# even spacing this is the box's arithmetic, and on uneven spacing, every
# limiter being homogeneous in its two differences, the limited pair of
# one-sided slopes.
function buildSlopes!(limiter::OneDLimiter{AlongLine}, slope, hostGrid::UnstructGrid{1}, U, V,
                      problem, ws, exec)
  nc       = hostGrid.nCells
  grid     = gridView(hostGrid, exec)
  boundary = problem.space.boundary
  wsMark   = mark!(ws)
  bounds   = boundingGhosts(boundary, hostGrid, ws, exec)
  nv       = nVars(problem.physics)

  # One launch, each cell limiting its variables one after another.
  forEachCell(exec, 1:nc) do c
    # Build slopes only where reconstruction reads them.
    if !cellNeedsGradient(grid, c)
      return
    end

    cL, cR      = ductNeighbours(grid, c)
    atCondition = !hasRealState(grid, cL) || !hasRealState(grid, cR)
    for var = 1:nv
      slope[c, var, 1] = atCondition ?
        ductBoundarySlope(boundary, limiter, grid, U, bounds, c, cL, cR, var) :
        ductPairSlope(limiter, grid, U, cL, c, cR, var)
    end
  end

  release!(ws, wsMark)
  return
end

# A duct cell's two neighbours, the cells across its two faces, by position.
@inline function ductNeighbours(grid, c)
  n1, _, _ = cellFaceGeom(grid, c, 1)
  n2, _, _ = cellFaceGeom(grid, c, 2)
  return valueLocation(grid, n1)[1] < valueLocation(grid, n2)[1] ? (n1, n2) : (n2, n1)
end

# The limited slope at the middle of three cells in increasing position,
# a < b < m, its right difference scaled to its left spacing.
@inline function ductPairSlope(limiter, grid, U, a, b, m, var)
  T  = eltype(U)
  xb = valueLocation(grid, b)[1]
  hL = xb - valueLocation(grid, a)[1]
  hR = valueLocation(grid, m)[1] - xb
  dL = U[b, var] - U[a, var]
  dR = U[m, var] - U[b, var]
  return tvdLimiter(dL, dR * convert(T, hL / hR), limiter) / convert(T, hL)
end

# A duct cell beside a condition's ghost: no slope, or under 'FaceBoundary' the
# limited pair of the two differences on its own side, as at its neighbour, and
# none beside a zero gradient.
@inline ductBoundarySlope(::CellBoundary, limiter, grid, U, bounds, c, cL, cR, var) =
  zero(eltype(U))

@inline function ductBoundarySlope(::FaceBoundary, limiter, grid, U, bounds, c, cL, cR, var)
  realR = hasRealState(grid, cR)
  realR == hasRealState(grid, cL) && return zero(eltype(U))
  zeroesNormal(grid, bounds, realR ? cL : cR) && return zero(eltype(U))
  near = realR ? cR : cL
  nL, nR = ductNeighbours(grid, near)
  far  = realR ? nR : nL
  hasRealState(grid, far) || return zero(eltype(U))
  return realR ? ductPairSlope(limiter, grid, U, c, near, far, var) :
                 ductPairSlope(limiter, grid, U, far, near, c, var)
end

buildSlopes!(limiter::OneDLimiter{AlongLine}, slope, grid::Grid, U, V, problem, ws, exec) =
  error(ratioRefusal(limiter, grid))

# Why a 1D limiter cannot take its ratio on a mesh, or nothing, which 'init'
# asks of the space ('reconstructionRefusal'). Along a line only where every
# cell has one pair of neighbours, the box and a duct; from the upwind cell's
# gradient on every mesh.
ratioRefusal(limiter::OneDLimiter{AlongLine}, grid::CartesianGrid) = nothing
ratioRefusal(limiter::OneDLimiter{AlongLine}, grid::UnstructGrid{1}) = nothing

ratioRefusal(limiter::OneDLimiter{AlongLine}, grid) =
  string(limiterCall(limiter, ""), " takes its ratio along a line, from each cell's two ",
         "neighbours along an axis, and requires a CartesianGrid or a 1D UnstructGrid, where ",
         "every cell has one. On this mesh state the ratio from the upwind cell's gradient, ",
         limiterCall(limiter, "ratio = UpwindGradient()"), ", or take a multidimensional ",
         "limiter, BarthJespersen() or Venkatakrishnan(K).")

# The cells whose gradient a face state reads under the ratio from the upwind
# gradient: those a scheme computes a gradient at, but a cut cell, which is
# first order and whose face neighbours need not span every direction.
struct UpwindGradientCells{G} grid::G end
launchConverted!(UpwindGradientCells)
@inline Base.getindex(m::UpwindGradientCells, c) = cellNeedsGradient(m.grid, c) && !isCutCell(m.grid, c)

# The cut cells among those a scheme computes a gradient at.
struct CutGradientCells{G} grid::G end
launchConverted!(CutGradientCells)
@inline Base.getindex(m::CutGradientCells, c) = cellNeedsGradient(m.grid, c) && isCutCell(m.grid, c)

ratioRefusal(limiter::OneDLimiter{<:UpwindGradient}, grid) =
  ratioGradientRefusal(gradientRefusal(ratioGradient(limiter), grid), limiter)
ratioGradientRefusal(::Nothing, limiter) = nothing
ratioGradientRefusal(why::String, limiter) =
  string("The ratio of ", nameof(typeof(limiter)), " from the upwind gradient reads ",
         stableName(ratioGradient(limiter)), ", which cannot run here: ", why, " For the ratio, ",
         "its default, UpwindGradient(), reads LeastSquares(FaceNeighbours()) on every mesh.")

# Under the ratio from the upwind cell's gradient each face's two states are
# formed apart, each from its own cell, so a cell's faces take different shares
# of its gradient and no slope is kept for a later stage.
reusableSlope(::OneDLimiter{<:UpwindGradient}) = false

# The increment from cell U's value to its state at a face: the gradient G's
# increment to the face's centroid, s = G.r with r the face's offset from U,
# scaled by the face's own factor, the limited over the unlimited increment
# along d, the vector to the cell D across the face, whose difference from U is
# b. The difference behind U, a = 2 d.G - b, stands for the cell behind it,
# which a mesh need not have; the ratio a/b is Jasak, Weller and Gosman's. The
# factor is 2 psi(r)/(1 + r), so a linear field, r = 1, is reconstructed
# exactly at the centroid, and on a line with the central gradient it is the
# limited pair of differences along the line. A gradient whose increment along
# d is below the round-off of b gives none: the factor would be a ratio of
# round-offs. 'Unlimited' is the gradient's increment.
@inline function faceIncrement(limiter::OneDLimiter, G::SmallVec{D,T}, d::SmallVec{D,T},
                               r::SmallVec{D,T}, b::T) where {D,T}
  dG = dot(G, d)
  abs(dG) <= eps(T) * abs(b) && return zero(T)
  return tvdLimiter(2 * dG - b, b, limiter) * (dot(G, r) / dG)
end

@inline faceIncrement(::Unlimited, G::SmallVec{D,T}, d::SmallVec{D,T}, r::SmallVec{D,T},
                      b::T) where {D,T} = dot(G, r)

# Every computed face's two states under a 1D limiter whose ratio is the upwind
# cell's gradient: each side's state from its own cell, its value plus the
# increment of its gradient G to the face ('faceIncrement'), the other side's
# cell the one across, a condition's ghost holding the state the condition
# states. A ghost's side is its own state until the condition answers at the
# face.
function upwindGradientFaces!(limiter, U_fL, U_fR, hostGrid::Grid{D}, G, W::AbstractMatrix{T},
                              physics, exec) where {D,T}
  nf   = nComputedFaces(hostGrid)
  nv   = nVars(physics)
  grid = gridView(hostGrid, exec)

  forEachCell(exec, 1:nf) do f
    cL    = LCell(grid, f)
    cR    = RCell(grid, f)
    realL = hasRealState(grid, cL)
    realR = hasRealState(grid, cR)
    xf    = faceCentroid(grid, f)
    xL    = valueLocation(grid, cL)
    xR    = valueLocation(grid, cR)
    d     = convert(SmallVec{D,T}, xR - xL)
    rL    = convert(SmallVec{D,T}, xf - xL)
    rR    = convert(SmallVec{D,T}, xf - xR)
    for var = 1 : nv
      uL = W[cL, var]
      uR = W[cR, var]
      U_fL[f, var] = realL ?
        uL + faceIncrement(limiter, SmallVec(k -> G[cL, var, k], Val(D)), d, rL, uR - uL) : uL
      U_fR[f, var] = realR ?
        uR + faceIncrement(limiter, SmallVec(k -> G[cR, var, k], Val(D)), -d, rR, uL - uR) : uR
    end
  end
  return
end

# The gradients of the cells beside a condition, which every face of the cell
# reads. Under 'CellBoundary' none: the cell is first order on all its faces.
# Under 'FaceBoundary' a least-squares gradient fitted again with the ghosts
# across the cell's faces among its samples, each holding its condition's state
# at the cell's mirror image, which stands for the cell behind it toward the
# flow ('boundaryFitGradient'): fitted to the cells with a state of their own
# alone, a cell beside a wall took a ratio of one toward the flow whatever the
# flow, and its faces' states no longer averaged to its value. The gradient then
# loses its
# components along the normals of the faces a zero gradient's ghost lies
# across, as the slope limiters' slopes do. A cut cell takes none, and nor does
# a cell any of whose face states would be unusable, which then reconstructs at
# first order on all its faces.
function upwindBoundaryGradients!(::CellBoundary, limiter, gradient, G, hostGrid::Grid, W, rv,
                                  physics, ws, exec)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:hostGrid.nCells) do c
    cellHasBoundary(grid, c) || return
    for k in axes(G, 2), d in axes(G, 3)
      G[c, k, d] = zero(eltype(G))
    end
  end
  return
end

function upwindBoundaryGradients!(::FaceBoundary, limiter, gradient, G, hostGrid::Grid{D}, W, rv,
                                  physics, ws, exec) where {D}
  grid   = gridView(hostGrid, exec)
  m      = mark!(ws)
  bounds = boundingGhosts(FaceBoundary(), hostGrid, ws, exec)
  nv     = nVars(physics)

  forEachCell(exec, 1:hostGrid.nCells) do c
    (cellNeedsGradient(grid, c) && cellHasBoundary(grid, c)) || return
    if !isCutCell(grid, c)
      for var = 1 : nv
        g = boundaryFitGradient(gradient, grid, W, G, c, var, Val(D))
        g = withoutZeroGradientNormals(g, grid, bounds, c)
        for k = 1 : D
          G[c, var, k] = g[k]
        end
      end
      upwindStatesUsable(limiter, rv, physics, grid, W, G, loadState(W, c, physics), c, Val(D)) &&
        return
    end
    for k in axes(G, 2), d = 1 : D
      G[c, k, d] = zero(eltype(G))
    end
  end

  release!(ws, m)
  return
end

# A cell's least-squares gradient of one variable over the members of its
# stencil holding a state of their own and the ghosts across its faces, at
# their value locations, or the gradient already fitted where that cannot be
# solved. Another gradient scheme keeps its own: Green and Gauss's reads the
# ghosts through its faces already.
@inline function boundaryFitGradient(gs::AnyLeastSquares, grid, W::AbstractMatrix{T}, G, c, var,
                                     ::Val{D}) where {T,D}
  z      = zero(T)
  cent_c = valueLocation(grid, c)
  M = SmallVec(k -> z, Val(D*D))
  r = SmallVec(k -> z, Val(D))
  for cc in stencil(grid, c, gs.stencil)
    hasRealState(grid, cc) || continue
    M, r = fitSample(gs, M, r, convert(SmallVec{D,T}, cent_c - valueLocation(grid, cc)),
                     W[c, var] - W[cc, var], Val(D))
  end
  for i = 1 : nCellFaces(grid, c)
    n, _, _ = cellFaceGeom(grid, c, i)
    hasRealState(grid, n) && continue
    M, r = fitSample(gs, M, r, convert(SmallVec{D,T}, cent_c - valueLocation(grid, n)),
                     W[c, var] - W[n, var], Val(D))
  end
  x, detM = solveNormalEquations(M, r, Val(D))
  normalMatrixUsable(M, detM, Val(D)) && return x
  return SmallVec(k -> G[c, var, k], Val(D))
end

@inline boundaryFitGradient(gs::GradientScheme, grid, W, G, c, var, ::Val{D}) where {D} =
  SmallVec(k -> G[c, var, k], Val(D))

# One sample's terms in a least-squares fit's normal equations, as
# 'gradientAtCell' adds them.
@inline function fitSample(gs, M, r, dx::SmallVec{D}, du, ::Val{D}) where {D}
  wdx = weightedOffset(gs, dx)
  return M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D)), r + wdx * du
end

# Whether every state cell c's gradient reconstructs at its faces is usable.
@inline function upwindStatesUsable(limiter, rv, physics, grid, W, G, w_c::SmallVec{N,T}, c,
                                    ::Val{D}) where {N,T,D}
  x_c = valueLocation(grid, c)
  for i = 1 : nCellFaces(grid, c)
    f, _    = cellFace(grid, c, i)
    n, _, _ = cellFaceGeom(grid, c, i)
    d = convert(SmallVec{D,T}, valueLocation(grid, n) - x_c)
    r = convert(SmallVec{D,T}, faceCentroid(grid, f) - x_c)
    w = SmallVec(k -> w_c[k] + faceIncrement(limiter, SmallVec(j -> G[c, k, j], Val(D)), d, r,
                                             W[n, k] - w_c[k]), Val(N))
    usableFaceState(rv, physics, w) || return false
  end
  return true
end

# A 1D limiter as a driver writes it, with the given keywords.
limiterCall(limiter::OneDLimiter, keywords) = string(nameof(typeof(limiter)), "(", keywords, ")")
limiterCall(limiter::GenMinmod, keywords) =
  string("GenMinmod(", limiter.theta, isempty(keywords) ? "" : "; " * keywords, ")")
