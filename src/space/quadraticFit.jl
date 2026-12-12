# The quadratic reconstructions on any mesh in 2D and 3D, CENO and CWENOZ: in
# each cell the quadratic about its centroid whose averages over the cell's
# neighbours fit theirs in least squares (Barth & Frederickson 1990), its
# average over the cell the cell's own. The face state is
# 'u_c + g.r + (r'H r - H:M_c)/2', r the face's offset and M_c the cell's second
# moments, so a cell with no H extrapolates as a limited linear reconstruction
# does, bit for bit. Each reconstruction decides, cell by cell, what it makes of
# the fit, and a cell where it makes nothing keeps its 'fallback''s limited
# slope. A cell beside a condition's face, a cut cell and a cell whose stencil
# holds one take the fallback alone, its treatment beside a condition and its
# first order on a cut cell included. With one flux at a face's centroid the
# scheme is second order; the quadratic is what lowers its error.
abstract type QuadraticReconstruction <: Reconstruction end

@inline buildsSlopes(::QuadraticReconstruction) = true

# How far a stage reads: the fit's stencil and the fallback's gradient, from
# each cell a face beyond an owned one.
@inline stageReach(rec::QuadraticReconstruction, gradient) =
  1 + max(stencilReach(rec.stencil), gradientReach(gradient))

# A quadratic has D + D(D+1)/2 coefficients beside its mean, and only in 2D and
# 3D do the stencils hold more cells than that.
reconstructionRefusal(rec::QuadraticReconstruction, grid::Grid{1}) =
  "$(nameof(typeof(rec))) fits a quadratic over a cell's neighbours, more of them than its " *
  "coefficients only in 2D and 3D; run a 1D mesh with a limiter."

# Its quadratic is built a stage at a time, for the stage's face states.
reusableSlope(::QuadraticReconstruction) = false

# A stage's face states: the fallback's limited slopes, then the quadratic where
# the reconstruction makes one, extrapolated to the faces, converted and guarded
# as any reconstruction's are, and each condition answering at its faces. Under
# Gauss points the stage takes no mark of its own, so its polynomials stay in
# the arena until the residual releases its own, and returns them.
function reconstructStage!(rec::QuadraticReconstruction, U_fL, U_fR, hostGrid::Grid{D}, slope, U, V, t,
                           reuseSlope, problem, ws, exec) where {D}
  reuseSlope && error(nameof(typeof(rec)), " builds its quadratic a stage at a time, and a stage cannot reuse it.")
  physics, space = problem.physics, problem.space
  nc, nv = hostGrid.nCells, size(U, 2)
  NM = momentEntries(Val(D))
  s  = slope === nothing ? alloc!(ws, nc, nv, D) : slope
  m  = keepsStage(space.faceQuadrature) ? nothing : mark!(ws)
  W  = reconstructionVars!(space.reconstructVars, physics, U, V, ws, exec)

  fill!(s, zero(eltype(s)))
  buildSlopes!(rec.fallback, s, hostGrid, W, V, problem, ws, exec)
  copyPeriodicSlopes!(s, hostGrid, exec)
  dropUnusableBoundarySlopes!(space.boundary, space.reconstructVars, s, hostGrid, W, physics, exec)

  moment = alloc!(ws, nc, NM)
  hess   = alloc!(ws, nc, nv, NM)
  cellMoments!(moment, hostGrid, ws, exec)
  fill!(hess, zero(eltype(hess)))
  quadraticFit!(s, hess, rec, hostGrid, W, moment, space.reconstructVars, physics, Val(nVars(physics)), exec)
  copyPeriodicSlopes!(hess, hostGrid, exec)

  quadraticFaces!(U_fL, U_fR, hostGrid, s, hess, moment, W, physics, exec, space.boundary)
  faceStatesToConserved!(space.reconstructVars, U_fL, U_fR, hostGrid, U, physics, exec, space.boundary)
  m === nothing || release!(ws, m)
  conditionFaceStates!(space.boundary, U_fL, U_fR, U, V, t, physics, hostGrid, exec)
  return keptStage(space.faceQuadrature, W, s, hess, moment)
end

# Every cell's second moments, in the state's float type. A mesh whose moments
# are a cell's own closed form needs nothing more; the unstructured grid's halo
# cells take theirs from their owners.
function cellMoments!(moment::AbstractMatrix{T}, hostGrid::Grid{D}, ws, exec) where {T,D}
  grid = gridView(hostGrid, exec)
  nm   = momentEntries(Val(D))
  forEachCell(exec, 1 : hostGrid.nCells) do c
    mc = cellSecondMoment(grid, c)
    for k = 1 : nm
      moment[c, k] = convert(T, mc[k])
    end
  end
  exchangeMoments!(hostGrid, moment, ws, exec)
  return
end

exchangeMoments!(hostGrid, moment, ws, exec) = nothing
exchangeMoments!(hostGrid::UnstructGrid, moment, ws, exec) = exchangeHalo!(hostGrid, moment, ws, exec)

# What a fit asks of the face states it extrapolates: usable as the
# reconstruction variables of the physics, or, where nothing converts them, as
# PISO's convection reads its columns, anything.
struct AnyFaceState end
@inline usableFaceState(::AnyFaceState, physics, w) = true

# The fit of every cell that reads it and holds neither a condition's face nor
# a cut neighbour, W's NV columns, written into 'slope' and 'hess' where the
# reconstruction makes a quadratic and every face state it extrapolates is
# usable, and left as they were where not.
function quadraticFit!(slope, hess, rec::QuadraticReconstruction, hostGrid::Grid{D}, W, moment, rv,
                       physics, ::Val{NV}, exec) where {D,NV}
  grid  = gridView(hostGrid, exec)
  NM    = momentEntries(Val(D))
  sizes = (Val(D), Val(NM), Val(D + NM), Val(NV))
  forEachCell(exec, 1 : hostGrid.nCells) do c
    (cellNeedsGradient(grid, c) && !cellHasBoundary(grid, c) && !isCutCell(grid, c)) || return
    quadraticCell!(slope, hess, rec, grid, W, moment, c, rv, physics, sizes...)
  end
  return
end

# A cell's centroid, its second moments and the inverse of its length 'l', the
# side of the cube of its moments, or zero for a cell of no extent. A fit is in
# units of l, so the normal equations' entries are of one size.
@inline function fitFrame(grid, moment::AbstractMatrix{T}, c, ::Val{D}, ::Val{NM}) where {T,D,NM}
  x_c = valueLocation(grid, c)
  M_c = SmallVec(k -> moment[c, k], Val(NM))
  l2  = zero(T)
  for d = 1 : D
    l2 += M_c[d]
  end
  l2 = 12 * l2 / D
  invl = l2 > zero(T) ? 1 / sqrt(l2) : zero(T)
  return x_c, M_c, invl
end

# The fit's normal equations' matrix, from the geometry alone, the stencil's
# cells with a state of their own, and whether one of them is cut.
@inline function fitMatrix(grid, moment::AbstractMatrix{T}, x_c, M_c, c, kind, invl, ::Val{D}, ::Val{NM},
                           ::Val{K}) where {T,D,NM,K}
  A   = SmallVec(k -> zero(T), Val(K * K))
  m   = 0
  cut = false
  for cc in stencil(grid, c, kind)
    hasRealState(grid, cc) || continue
    if isCutCell(grid, cc)
      cut = true
      break
    end
    a = quadraticRow(grid, moment, x_c, M_c, cc, invl, Val(D), Val(NM), Val(K))
    A = A + SmallVec(k -> a[(k-1)÷K + 1] * a[(k-1)%K + 1], Val(K * K))
    m += 1
  end
  return A, m, cut
end

# Neighbour cc's row of the scaled normal equations: its offset over l and the
# quadratic's terms, '(Q_aa/2, Q_ab)/l^2', Q = M_j + d d' - M_c, which the
# neighbour's average of the quadratic about the cell holds.
@inline function quadraticRow(grid, moment::AbstractMatrix{T}, x_c, M_c, cc, invl, ::Val{D}, ::Val{NM},
                              ::Val{K}) where {T,D,NM,K}
  d = convert(SmallVec{D,T}, valueLocation(grid, cc) - x_c)
  return SmallVec(Val(K)) do k
    k <= D && return d[k] * invl
    a, e = momentPair(k - D, Val(D))
    q = (moment[cc, k - D] + d[a] * d[e] - M_c[k - D]) * (invl * invl)
    return a == e ? q / 2 : q
  end
end

# The right-hand sides of every variable, '(v-1) K + j', and the stencil's sum.
@inline function quadraticSums(grid, W::AbstractMatrix{T}, moment, x_c, M_c, c, kind, invl, ::Val{D},
                               ::Val{NM}, ::Val{K}, ::Val{NV}) where {T,D,NM,K,NV}
  b    = SmallVec(k -> zero(T), Val(K * NV))
  wsum = SmallVec(v -> W[c, v], Val(NV))
  for cc in stencil(grid, c, kind)
    hasRealState(grid, cc) || continue
    a = quadraticRow(grid, moment, x_c, M_c, cc, invl, Val(D), Val(NM), Val(K))
    b = b + SmallVec(k -> a[(k-1)%K + 1] * (W[cc, (k-1)÷K + 1] - W[c, (k-1)÷K + 1]), Val(K * NV))
    wsum = wsum + SmallVec(v -> W[cc, v], Val(NV))
  end
  return b, wsum
end

# The cell's quadratic, g and H per variable, written if every face state it
# extrapolates is usable.
@inline function writeQuadratic!(slope, hess, grid, W::AbstractMatrix{T}, x_c, M_c, c, g, h, rv, physics,
                                 ::Val{D}, ::Val{NM}, ::Val{NV}) where {T,D,NM,NV}
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    r = convert(SmallVec{D,T}, faceCentroid(grid, f) - x_c)
    w = SmallVec(v -> W[c, v] + dot(g[v], r) + quadraticTerm(h[v], M_c, r, Val(D), Val(NM)), Val(NV))
    usableFaceState(rv, physics, w) || return
  end
  for v = 1 : NV
    for d = 1 : D
      slope[c, v, d] = g[v][d]
    end
    for k = 1 : NM
      hess[c, v, k] = h[v][k]
    end
  end
  return
end

# The quadratic's part of a reconstruction at offset r, '(r'H r - H:M)/2'.
@inline function quadraticTerm(H::SmallVec{NM,T}, M, r::SmallVec{D,T}, ::Val{D}, ::Val{NM}) where {T,D,NM}
  q = zero(T)
  for k = 1 : NM
    a, e = momentPair(k, Val(D))
    t = H[k] * (r[a] * r[e] - M[k])
    q += a == e ? t / 2 : t
  end
  return q
end

# Every computed face's two states from its cells' reconstructions; a face
# beside a condition's ghost as the fallback forms it, its cell having no H.
function quadraticFaces!(U_fL, U_fR, hostGrid::Grid{D}, slope, hess, moment, W::AbstractMatrix{T}, physics,
                         exec, boundary::BoundaryReconstruction) where {D,T}
  grid  = gridView(hostGrid, exec)
  nv    = nVars(physics)
  sizes = (Val(D), Val(momentEntries(Val(D))))
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    faceCent = faceCentroid(grid, f)
    if hasRealState(grid, cL) && hasRealState(grid, cR)
      dxL = convert(SmallVec{D,T}, faceCent - valueLocation(grid, cL))
      dxR = convert(SmallVec{D,T}, faceCent - valueLocation(grid, cR))
      for var = 1 : nv
        U_fL[f, var] = quadraticValue(W, slope, hess, moment, cL, var, dxL, sizes...)
        U_fR[f, var] = quadraticValue(W, slope, hess, moment, cR, var, dxR, sizes...)
      end
    else
      ghostFaceStates!(boundary, U_fL, U_fR, W, slope, grid, f, cL, cR, faceCent, nv, Val(D))
    end
  end
  return
end

# A cell's reconstruction at offset r from its centroid, the linear part as the
# fallback writes it and then the quadratic's.
@inline function quadraticValue(W::AbstractMatrix{T}, slope, hess, moment, c, var, r::SmallVec{D,T},
                                ::Val{D}, ::Val{NM}) where {T,D,NM}
  u = W[c, var] + dot(SmallVec(d -> slope[c, var, d], Val(D)), r)
  return u + quadraticTerm(SmallVec(k -> hess[c, var, k], Val(NM)), SmallVec(k -> moment[c, k], Val(NM)),
                           r, Val(D), Val(NM))
end

# What a stage keeps of its quadratic reconstruction for the face quadrature:
# the reconstruction variables and each cell's slope, Hessian and second
# moments.
struct QuadraticStage{WT,ST,HT,MT}
  W      :: WT
  slope  :: ST
  hess   :: HT
  moment :: MT
end

keptStage(::FaceCentroid, W, slope, hess, moment) = nothing
keptStage(::GaussPoints, W, slope, hess, moment) = QuadraticStage(W, slope, hess, moment)

quadratureRefusal(::GaussPoints, ::QuadraticReconstruction) = nothing

# The flux through every face between two uncut cells with a state of their
# own as the mean of its fluxes at the Gauss points, each between the two
# cells' reconstructions there. A face beside a condition or a cut cell keeps
# its centroid's flux, and so does a face where a point's state is unusable.
function faceQuadratureFluxes!(::GaussPoints, stage::QuadraticStage, F_f, hostGrid::Grid{D}, problem,
                               dt, exec) where {D}
  physics = problem.physics
  flux    = problem.space.flux
  rv      = problem.space.reconstructVars
  grid    = gridView(hostGrid, exec)
  W, s, h, M = stage.W, stage.slope, stage.hess, stage.moment
  sizes   = (Val(D), Val(momentEntries(Val(D))))
  NQ      = gaussCount(Val(D))
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    (hasRealState(grid, cL) && hasRealState(grid, cR)) || return
    (isCutCell(grid, cL) || isCutCell(grid, cR)) && return
    r      = gaussOffsets(grid, f, Val(D))
    states = ntuple(q -> pointStates(rv, physics, grid, f, cL, cR, r[q], W, s, h, M, sizes...), NQ)
    all(ntuple(q -> states[q][1], NQ)) || return
    storeState!(F_f, f, gaussMean(ntuple(q -> pointFlux(rotation(physics), physics, flux, grid, f,
                                                       states[q][2], states[q][3], dt), NQ)))
  end
  return
end

# The two reconstructions' states at the point of face f offset 'r' from its
# centroid, as conserved states, and whether both are usable; an unusable
# state stands as its cell's reconstruction variables, which no flux reads.
@inline function pointStates(rv, physics, grid, f, cL, cR, r, W::AbstractMatrix{T}, s, h, M, ::Val{D},
                             ::Val{NM}) where {T,D,NM}
  x  = faceCentroid(grid, f) + r
  dL = convert(SmallVec{D,T}, x - valueLocation(grid, cL))
  dR = convert(SmallVec{D,T}, x - valueLocation(grid, cR))
  NV = Val(nVars(physics))
  wL = SmallVec(v -> quadraticValue(W, s, h, M, cL, v, dL, Val(D), Val(NM)), NV)
  wR = SmallVec(v -> quadraticValue(W, s, h, M, cR, v, dR, Val(D), Val(NM)), NV)
  okL, okR = usableFaceState(rv, physics, wL), usableFaceState(rv, physics, wR)
  uL = okL ? conservedState(rv, physics, wL) : wL
  uR = okR ? conservedState(rv, physics, wR) : wR
  return okL && okR, uL, uR
end

# The flux between two states at a point of face f, in global coordinates.
@inline function pointFlux(::RotatedFrame, physics, flux, grid, f, uL, uR, dt)
  frame = faceFrame(grid, f)
  vL    = toFaceFrame(frame, physics, faceState(physics, uL))
  vR    = toFaceFrame(frame, physics, faceState(physics, uR))
  F     = numericalFlux(flux, physics, vL, primitives(physics, vL), vR, primitives(physics, vR),
                        fluxAux(flux, grid, f, dt))
  return fromFaceFrame(frame, physics, F)
end

@inline function pointFlux(::GlobalFrame, physics, flux, grid, f, uL, uR, dt)
  ul, ur = faceState(physics, uL), faceState(physics, uR)
  return numericalFlux(flux, physics, ul, primitives(physics, ul), ur, primitives(physics, ur),
                       fluxAux(flux, grid, f, dt), faceNormal(grid, f))
end
