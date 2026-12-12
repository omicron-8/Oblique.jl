# The implicit operators of incompressible flow: one variable's convection and
# diffusion, which the momentum equation solves for each velocity component,
# and the pressure equation's. Both state the 'LinearOperator' interface, so
# every solver serves them. Each is built for a mesh and its boundary
# conditions; its weights change every step, and 'reweight!' updates them in
# place. A face flux and a face coefficient are indexed by face and run L to R,
# along the face normal, and only the faces of owned cells are read.

# The form of a convective term. The two differ by the continuity term
# 'rho x_c sum_f phi_f', which a divergence-free flux makes zero and a flux
# divergence-free to a solver's tolerance does not. 'Advective' leaves it out:
# a uniform field is then steady exactly and every row is dominant whatever the
# flux, while the convected total is kept only to the flux's divergence.
# 'Conservative' keeps it: the convective fluxes telescope, so the total changes
# only through the boundary, while a uniform field and a row's dominance hold
# only to the flux's divergence.
abstract type ConvectionForm end

"""
    Advective()

The convective term without its continuity part: a uniform field is steady
exactly, every matrix row is dominant whatever the flux, and a convected field
stays within its bounds, while its total is kept only to the flux's
divergence. The default form.
"""
struct Advective    <: ConvectionForm end

"""
    Conservative()

The convective term with its continuity part, `rho x_c sum_f phi_f`: the
convective fluxes cancel between cells, so a total changes only through the
boundary, while a uniform field and a row's dominance hold only to the flux's
divergence. With an exact pressure solve the two forms agree to round-off.
"""
struct Conservative <: ConvectionForm end

# Whether a corrected face gradient's correction applies at face f: both cells
# have a gradient, which a condition's ghost does not.
@inline correctedFace(grid, f) =
  cellNeedsGradient(grid, LCell(grid, f)) && cellNeedsGradient(grid, RCell(grid, f))

# A face's two-point weight 'A/d', the part of 'A dphi/dn' a matrix carries.
# Under a corrected face gradient 'd' is the normal distance between the two
# values wherever the correction applies, the split 'faceGradient' makes, and
# the face's 'gradientDistance' elsewhere: its distance, but at an embedded wall
# never less than a sliver's share of its cell, so that a cut cell whose fluid
# lies against the wall is not tied to it without bound. Geometry, so the
# mesh's float type.
@inline twoPointWeight(::Uncorrected, grid, f) = faceArea(grid, f) / gradientDistance(grid, f)

@inline function twoPointWeight(::Corrected, grid, f)
  correctedFace(grid, f) || return twoPointWeight(Uncorrected(), grid, f)
  w, _ = faceGradientGeometry(grid, f, Float64)
  return faceArea(grid, f) * w
end

# Every computed face's two-point weight, which an operator keeps for its mesh:
# on a mesh that computes its geometry, forming a corrected weight is the
# dearer part of an apply.
twoPointWeights(fg::FaceGradientScheme, grid::Grid, exec) =
  deviceStore(exec, [twoPointWeight(fg, gridView(grid), f) for f = 1:nComputedFaces(grid)])

# The face value an operator's convection takes: the upwind cell's, or the two
# cells' mean.
struct UpwindFaceValue end
struct MeanFaceValue end

# One variable's convection and diffusion, per unit volume:
#   (M x)_c = sigma x_c + (1/V_c) sum_f [rho phi_f (x_f - x_c) + gamma A_f/d_f (x_c - x_n)]
#             + (1/V_c) rho x_c sum_f phi_f                     (conservative form only)
# 'phi_f' is the volumetric flux out of c through f, and 'x_f' is the face value
# its 'faceValue' states: upwind, the cell's own value on outflow, the
# neighbour's on inflow, and on inflow at a condition's face the face's own, the
# mean of the cell and its ghost; or that mean at every face. 'sigma'
# is the time term, rho/dt for backward Euler, and 'gamma' the diffusivity, the
# dynamic viscosity for the momentum: one number, or one per computed face, which
# a subgrid model's eddy viscosity varies and the caller writes in place before
# 'reweight!'. A 'sink' per cell, a subgrid model's linearised dissipation of its
# own scalar, joins 'sigma' on the diagonal, written in place by the caller too.
# Upwind, each face gives a non-negative coefficient
# of 'x_c - x_n', so in advective form a uniform field gives 'sigma x_c' exactly
# and every interior row is an M-matrix row whose diagonal exceeds its
# off-diagonals' sum by 'sigma'; the conservative form adds 'rho/V_c' times the
# net flux out of the cell to that excess. The mean gives an outflow face a
# negative one where its convection outweighs its diffusion, and a uniform
# field still gives 'sigma x_c' exactly. The diffusive term is the two-point
# part of the face gradient its 'faceGradient' keyword states; its correction,
# if any, is the caller's, explicit. Ghost rows are the variable's boundary
# relations. A convective outlet's relation changes with the step, so its ghost
# row is a zero gradient's and the rest of the relation is the row's: its face
# coefficient times 'outlet[f]' on the cell, read where the neighbour is a
# condition's ghost, and a constant the caller adds to the source. 'outlet' is
# nothing without one.
mutable struct ConvectionDiffusionOperator{EX, G, M, VI, VF, FL, CF, WF, GM, SG, SK, FV, OL} <: LinearOperator
  exec     :: EX
  grid     :: G
  variable :: Int64
  rho      :: Float64
  gamma    :: GM                # one diffusivity, or each computed face's, read and never written
  sigma    :: SG                # one time weight, or each cell's, read and never written
  sink     :: SK                # nothing, or each cell's sink beside 'sigma', read and never written
  form     :: CF
  faceValue :: FV               # the convected face value: upwind, or the two cells' mean
  outlet   :: OL                # nothing, or each computed face's outlet weight, read and never written
  weights  :: WF                # each computed face's two-point weight 'A/d'
  flux     :: FL                # the step's volumetric face flux, read and never written
  rows     :: VI                # every row this operator states an equation for
  diag     :: VF
  rhs      :: VF                # the boundary relations' constant terms
  ghost    :: GhostRowBlock{VI,VF}
  mesh       :: M               # the mesh it was built on
  bcRevision :: Int64           # what the boundary conditions were when built
  iterations      :: Int64
  residual        :: Float64
  totalIterations :: Int64
end

function ConvectionDiffusionOperator(physics, exec, grid::Grid, variable::Integer;
                                     rho::Real, gamma::Union{Real,AbstractVector},
                                     sigma::Union{Real,AbstractVector}, flux,
                                     form::ConvectionForm = Advective(),
                                     faceGradient::FaceGradientScheme = Uncorrected(),
                                     sink::Union{Nothing,AbstractVector} = nothing,
                                     faceValue::Union{UpwindFaceValue,MeanFaceValue} = UpwindFaceValue(),
                                     outlet::Union{Nothing,AbstractVector} = nothing)
  T     = eltype(flux)
  ghost = GhostRowBlock(physics, grid, variable, exec, T)
  rows, diag, rhs = operatorRows(grid, ghost)
  st(A) = deviceStore(exec, A)
  op = ConvectionDiffusionOperator(exec, grid, Int64(variable), Float64(rho), diffusivityOf(gamma),
                                   timeWeightOf(sigma), sink, form, faceValue, outlet,
                                   twoPointWeights(faceGradient, grid, exec),
                                   flux, st(rows), st(T.(diag)), st(T.(rhs)), ghost, grid.mesh,
                                   boundaryRevision(grid), 0, 0.0, 0)
  interiorDiagonal!(op)
  return op
end

diffusivityOf(gamma::Real) = Float64(gamma)
diffusivityOf(gamma::AbstractVector) = gamma
timeWeightOf(sigma::Real) = Float64(sigma)
timeWeightOf(sigma::AbstractVector) = sigma

# The diffusivity and time weight a loop reads, in the state's float type, and
# their values at face f or cell c; and the host copies an assembly reads.
@inline loopDiffusivity(::Type{T}, gamma::Real) where {T} = convert(T, gamma)
@inline loopDiffusivity(::Type{T}, gamma::AbstractVector) where {T} = gamma
@inline diffusivityAt(gamma::Number, f) = gamma
@inline diffusivityAt(gamma::AbstractVector, f) = gamma[f]
hostDiffusivity(gamma::Real) = gamma
hostDiffusivity(gamma::AbstractVector) = Float64.(Array(gamma))

@inline loopTimeWeight(::Type{T}, sigma::Real) where {T} = convert(T, sigma)
@inline loopTimeWeight(::Type{T}, sigma::AbstractVector) where {T} = sigma
@inline timeWeightAt(sigma::Number, c) = sigma
@inline timeWeightAt(sigma::AbstractVector, c) = sigma[c]
hostTimeWeight(sigma::Real) = sigma
hostTimeWeight(sigma::AbstractVector) = Float64.(Array(sigma))

# A row's time term: 'sigma', and a cell's sink beside it where there is one.
@inline timeTerm(sigma, ::Nothing, c) = timeWeightAt(sigma, c)
@inline timeTerm(sigma, sink::AbstractVector, c) = timeWeightAt(sigma, c) + sink[c]
hostSink(::Nothing) = nothing
hostSink(sink::AbstractVector) = Float64.(Array(sink))
hostOutlet(::Nothing) = nothing
hostOutlet(outlet::AbstractVector) = Float64.(Array(outlet))

# A new step's time term and flux. The operator holds the flux it is given and
# reads it whenever it is applied, so a caller that goes on correcting its own
# flux hands over a copy. A flux of another type would be converted on
# assignment, a copy on one backend and the same memory on another, so it is
# refused.
function reweight!(op::ConvectionDiffusionOperator{EX,G,M,VI,VF,FL},
                   sigma::Union{Real,AbstractVector}, flux) where {EX,G,M,VI,VF,FL}
  flux isa FL ||
    error("reweight!: the flux is a ", typeof(flux), " and the operator holds a ", FL,
          "; give it an array of the operator's own type.")
  op.sigma = timeWeightOf(sigma)
  op.flux  = flux
  interiorDiagonal!(op)
  return op
end

# The coefficient face f gives row c, of 'x_c - x_n', before the division by
# the cell's volume: the diffusive weight, and upwind on inflow 'rho' times the
# flux into the cell, half of it at a condition's face, whose value is the mean
# of the cell and its ghost; at the mean, half the flux out of the cell taken
# off, whichever way it runs.
@inline function convectionDiffusionCoefficient(::UpwindFaceValue, rho, w, phiOut, conditionFace)
  phiOut >= zero(phiOut) && return w
  return conditionFace ? w - rho * phiOut / 2 : w - rho * phiOut
end
@inline convectionDiffusionCoefficient(::MeanFaceValue, rho, w, phiOut, conditionFace) =
  w - rho * phiOut / 2

# Row c's i:th face, the neighbour across it and the face's coefficient, in the
# flux's float type.
@inline function convectionDiffusionFace(grid, c, i, flux::AbstractVector{T}, rho,
                                         gamma, weights, faceValue) where {T}
  f, sgn = cellFace(grid, c, i)
  nbr    = LCell(grid, f) + RCell(grid, f) - c
  w      = diffusivityAt(gamma, f) * convert(T, weights[f])
  phiOut = -sgn * flux[f]
  return f, nbr, convectionDiffusionCoefficient(faceValue, rho, w, phiOut,
                                                conditionGhost(grid, nbr))
end

# A convective outlet's share of face coefficient 'a' on its own cell, 'x a q_f',
# added to a row's face sum where the neighbour is a condition's ghost; nothing
# without an outlet, and on any other face 'q_f' is zero.
@inline withOutlet(acc, ::Nothing, grid, f, nbr, a, x) = acc
@inline withOutlet(acc, outlet::AbstractVector, grid, f, nbr, a, x) =
  conditionGhost(grid, nbr) ? acc + a * outlet[f] * x : acc

# The volumetric flux out of cell c, summed over its faces.
@inline function netOutflow(grid, c, flux)
  out = zero(eltype(flux))
  for i = 1 : nCellFaces(grid, c)
    f, sgn = cellFace(grid, c, i)
    out -= sgn * flux[f]
  end
  return out
end

# A row's face sum 'acc' with the continuity term added for 'x_c': nothing in
# advective form, 'rho x_c' times the net outflow in conservative form.
@inline continuityTerm(::Advective, acc, grid, c, flux, rho, xc) = acc
@inline continuityTerm(::Conservative, acc, grid, c, flux, rho, xc) =
  acc + rho * netOutflow(grid, c, flux) * xc

function interiorDiagonal!(op::ConvectionDiffusionOperator)
  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  flux  = op.flux
  diag  = op.diag
  form  = op.form
  fv    = op.faceValue
  wts   = op.weights
  sink  = op.sink
  out   = op.outlet
  T     = eltype(diag)
  rho, gamma, sigma = convert(T, op.rho), loopDiffusivity(T, op.gamma), loopTimeWeight(T, op.sigma)
  # The float type is read off a captured value: a body may not capture a Type.
  forEachCell(op.exec, 1:op.grid.nCells) do c
    owned[c] || return
    acc = zero(rho)
    for i = 1 : nCellFaces(grid, c)
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, fv)
      acc += a
      acc = withOutlet(acc, out, grid, f, nbr, a, one(rho))
    end
    acc = continuityTerm(form, acc, grid, c, flux, rho, one(rho))
    diag[c] = timeTerm(sigma, sink, c) + acc / convert(typeof(rho), cellVolume(grid, c))
  end
  return
end

function applyOperator!(y, x, op::ConvectionDiffusionOperator, ws)
  exchangeHalo!(op.grid, x, ws, op.exec)

  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  flux  = op.flux
  form  = op.form
  fv    = op.faceValue
  wts   = op.weights
  sink  = op.sink
  out   = op.outlet
  T     = eltype(y)
  rho, gamma, sigma = convert(T, op.rho), loopDiffusivity(T, op.gamma), loopTimeWeight(T, op.sigma)
  forEachCell(op.exec, 1:op.grid.nCells) do c
    owned[c] || return
    acc = zero(rho)
    for i = 1 : nCellFaces(grid, c)
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, fv)
      acc += a * (x[c] - x[nbr])
      acc = withOutlet(acc, out, grid, f, nbr, a, x[c])
    end
    acc = continuityTerm(form, acc, grid, c, flux, rho, x[c])
    y[c] = timeTerm(sigma, sink, c) * x[c] + acc / convert(typeof(rho), cellVolume(grid, c))
  end

  applyGhostRows!(y, x, op.ghost, op.exec)
  return
end

function assembleOperator(op::ConvectionDiffusionOperator)
  grid = gridView(op.grid)
  flux  = Float64.(Array(op.flux))
  wts   = Array(op.weights)
  gamma = hostDiffusivity(op.gamma)
  sigma = hostTimeWeight(op.sigma)
  sink  = hostSink(op.sink)
  out   = hostOutlet(op.outlet)
  rows, cols, vals = Int[], Int[], Float64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    V = cellVolume(grid, c)
    push!(rows, c); push!(cols, c); push!(vals, timeTerm(sigma, sink, c))
    for i = 1 : nCellFaces(grid, c)
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, op.rho, gamma, wts, op.faceValue)
      push!(rows, c); push!(cols, c);   push!(vals,  withOutlet(a, out, grid, f, nbr, a, 1.0) / V)
      push!(rows, c); push!(cols, nbr); push!(vals, -a / V)
    end
    push!(rows, c); push!(cols, c)
    push!(vals, continuityTerm(op.form, 0.0, grid, c, flux, op.rho, 1.0) / V)
  end
  return operatorMatrix(op.grid, op.ghost, rows, cols, vals)
end


# The pressure equation's operator, integrated over each cell:
#   (M p)_c = sum_f g_f A_f/d_f (p_c - p_n)
# with 'g' a coefficient per face, which PISO makes the momentum equation's
# inverse diagonal, and 'A_f/d_f' the two-point part of the face gradient
# its 'faceGradient' keyword states. Integrated rather than per unit volume, its
# interior rows are symmetric. Where no condition fixes the pressure's level, the
# constants are in its null space, and the row of a reference cell becomes
# 'p = pRef'.
mutable struct PressureOperator{EX, G, M, VI, VF, VB, FC, WF, FG} <: LinearOperator
  exec      :: EX
  grid      :: G
  variable  :: Int64
  faceGradient :: FG            # the face gradient a wide assembly carries whole
  weights   :: WF               # each computed face's two-point weight 'A/d'
  coef      :: FC               # the face coefficient 'g', read and never written
  reference :: Int64            # this rank's pinned cell, or 0
  rows      :: VI
  diag      :: VF
  rhs       :: VF               # the boundary relations' constant terms, and 'pRef'
  ghost     :: GhostRowBlock{VI,VF}
  stated    :: VB               # the faces where a condition states the pressure
  mesh       :: M
  bcRevision :: Int64
  iterations      :: Int64
  residual        :: Float64
  totalIterations :: Int64
end

# A collective: whether the level is fixed is every rank's question, and the
# reference cell is found across ranks.
function PressureOperator(physics, exec, grid::Grid, variable::Integer; coef,
                          pressureReference::Real = 0.0,
                          faceGradient::FaceGradientScheme = Uncorrected())
  T     = eltype(coef)
  ghost = GhostRowBlock(physics, grid, variable, exec, T)
  rows, diag, rhs = operatorRows(grid, ghost)

  # The constants solve the homogeneous ghost rows unless some relation's
  # weights do not sum to one, as a fixed pressure's mirror does.
  g = ghost.list
  fixesLevel = any(sum(g.a[g.first[i] : g.first[i+1] - 1]) != 1.0 for i in eachindex(g.cell))
  reference  = globalOr(grid, fixesLevel) ? 0 : referenceCell(grid)
  reference > 0 && (rhs[reference] = Float64(pressureReference))

  st(A) = deviceStore(exec, A)
  op = PressureOperator(exec, grid, Int64(variable), faceGradient,
                        twoPointWeights(faceGradient, grid, exec), coef, Int64(reference),
                        st(rows), st(T.(diag)), st(T.(rhs)), ghost,
                        st(statedFaceMask(physics, grid, variable)), grid.mesh,
                        boundaryRevision(grid), 0, 0.0, 0)
  interiorDiagonal!(op)
  return op
end

# The owned fluid cell of lowest 'domainCellId', which names the same cell on
# any rank count, or 0 on the ranks that do not own it. A collective.
function referenceCell(grid::Grid)
  best, cell = typemax(Int64), 0
  for c = 1 : grid.nCells
    isOwned(grid, c) || continue
    id = domainCellId(grid, c)
    id < best && ((best, cell) = (id, c))
  end
  return globalMin(grid, best) == best ? cell : 0
end

# A new step's face coefficient.
function reweight!(op::PressureOperator, coef)
  op.coef = coef
  interiorDiagonal!(op)
  return op
end

# Face f's weight in the pressure equation, which the flux correction shares so
# that the corrected flux satisfies the equation solved.
@inline pressureWeight(weights, f, coef::AbstractVector{T}) where {T} =
  coef[f] * convert(T, weights[f])

@inline function pressureFace(grid, c, i, coef, weights)
  f, _ = cellFace(grid, c, i)
  return LCell(grid, f) + RCell(grid, f) - c, pressureWeight(weights, f, coef)
end

function interiorDiagonal!(op::PressureOperator)
  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  coef  = op.coef
  wts   = op.weights
  diag  = op.diag
  ref   = op.reference
  forEachCell(op.exec, 1:op.grid.nCells) do c
    owned[c] || return
    if c == ref
      diag[c] = one(eltype(diag))
      return
    end
    acc = zero(eltype(diag))
    for i = 1 : nCellFaces(grid, c)
      _, w = pressureFace(grid, c, i, coef, wts)
      acc += w
    end
    diag[c] = acc
  end
  return
end

function applyOperator!(y, x, op::PressureOperator, ws)
  exchangeHalo!(op.grid, x, ws, op.exec)

  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  coef  = op.coef
  wts   = op.weights
  ref   = op.reference
  forEachCell(op.exec, 1:op.grid.nCells) do c
    owned[c] || return
    if c == ref
      y[c] = x[c]
      return
    end
    acc = zero(eltype(y))
    for i = 1 : nCellFaces(grid, c)
      nbr, w = pressureFace(grid, c, i, coef, wts)
      acc += w * (x[c] - x[nbr])
    end
    y[c] = acc
  end

  applyGhostRows!(y, x, op.ghost, op.exec)
  return
end

function assembleOperator(op::PressureOperator)
  grid = gridView(op.grid)
  coef = Float64.(Array(op.coef))
  wts  = Array(op.weights)
  rows, cols, vals = Int[], Int[], Float64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    if c == op.reference
      push!(rows, c); push!(cols, c); push!(vals, 1.0)
      continue
    end
    for i = 1 : nCellFaces(grid, c)
      nbr, w = pressureFace(grid, c, i, coef, wts)
      push!(rows, c); push!(cols, c);   push!(vals, w)
      push!(rows, c); push!(cols, nbr); push!(vals, -w)
    end
  end
  return operatorMatrix(op.grid, op.ghost, rows, cols, vals)
end

# The pressure equation with the face gradient's non-orthogonal correction in
# the matrix, which a two-point solve otherwise takes from the pressure before
# it, pass by pass. A corrected face's flux out of 'c' is
# '-g A (w (p_n - p_c) + corr)', with 'corr' the mean of its two cells'
# gradients projected on the direction the two-point term omits and each
# gradient its stencil's least-squares weights against 'p_s - p_cc', over the
# cells the pressure's gradient reads ('realStateMask'). The fixed point of the
# passes is this system. A face whose correction is exactly zero, as on an
# axis-aligned one, adds no entry, so on a box the wide matrix is the two-point
# one. Host code, assembled once a step by a factorising solver.
function assembleWideOperator(op::PressureOperator)
  computesGradient(op.faceGradient) || return assembleOperator(op)
  hostGrid = op.grid
  grid = gridView(hostGrid)
  gs   = gradientScheme(op.faceGradient)
  real = realStateMask(hostGrid)
  coef = Float64.(Array(op.coef))
  wts  = Array(op.weights)
  D    = hostGrid.dim

  # One set of weights per cell, built on first use: a cell none of whose faces
  # carries a correction is never asked.
  gwT    = Vector{Tuple{Int,SmallVec{D,Float64}}}
  gw     = gwT[gwT() for c = 1 : hostGrid.nCells]
  haveGw = falses(hostGrid.nCells)

  rows, cols, vals = Int[], Int[], Float64[]
  for c = 1 : hostGrid.nCells
    isOwned(grid, c) || continue
    if c == op.reference
      push!(rows, c); push!(cols, c); push!(vals, 1.0)
      continue
    end
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      nbr, w = pressureFace(grid, c, i, coef, wts)
      push!(rows, c); push!(cols, c);   push!(vals, w)
      push!(rows, c); push!(cols, nbr); push!(vals, -w)

      correctedFace(grid, f) || continue
      _, t = faceGradientGeometry(grid, f, Float64)
      all(iszero, t) && continue
      # 'cellFace' answers -1 on the face's low side, where the outward normal is
      # the face's own.
      scale = sgn * coef[f] * faceArea(grid, f) / 2
      for s in (LCell(grid, f), RCell(grid, f))
        if !haveGw[s]
          gw[s]     = gradientWeights(gs, hostGrid, s, Float64; neighbours = real)
          haveGw[s] = true
        end
        for (cc, a) in gw[s]
          v = 0.0
          for k = 1 : D
            v += t[k] * a[k]
          end
          v *= scale
          push!(rows, c); push!(cols, s);  push!(vals,  v)
          push!(rows, c); push!(cols, cc); push!(vals, -v)
        end
      end
    end
  end
  return operatorMatrix(hostGrid, op.ghost, rows, cols, vals)
end


# The pressure operator's terms for a multigrid hierarchy: each owned row's two
# entries a face, 'w' on the diagonal and '-w' on the neighbour, and the
# reference row's identity, in the order of the cells and their faces.
function operatorTerms(op::PressureOperator)
  grid = gridView(op.grid)
  rows, cols = Int64[], Int64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    if c == op.reference
      push!(rows, c); push!(cols, c)
      continue
    end
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      push!(rows, c, c); push!(cols, c, LCell(grid, f) + RCell(grid, f) - c)
    end
  end
  return rows, cols
end

# Each face's weight is the same in both its cells' rows, and the ghost rows
# couple each ghost to the cell it mirrors, so the system with its ghost rows
# eliminated is symmetric.
symmetricOnceEliminated(::PressureOperator) = true

# The terms' current values, each owned cell's from its first, where the
# backend runs.
function operatorTermValues!(v, op::PressureOperator, first)
  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  wts, coef, ref = op.weights, op.coef, op.reference
  forEachCell(op.exec, 1 : op.grid.nCells) do c
    owned[c] || return
    k = first[c]
    if c == ref
      v[k] = one(eltype(v))
      return
    end
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      w = pressureWeight(wts, f, coef)
      v[k + 2i - 2] = w
      v[k + 2i - 1] = -w
    end
  end
  return v
end

# The terms with the face coefficient left out, the two-point weights alone,
# which the geometry decides; on the host, from its copy of the weights.
function aggregationTermValues(op::PressureOperator)
  grid = gridView(op.grid)
  wts  = Array(op.weights)
  v    = Float64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    if c == op.reference
      push!(v, 1.0)
      continue
    end
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      push!(v, Float64(wts[f]), -Float64(wts[f]))
    end
  end
  return v
end

aggregationKeys(op::PressureOperator) = [domainCellId(op.grid, c) for c = 1 : op.grid.nCells]

# A Laplacian with no time term, whose piecewise-constant coarse correction
# falls short by about half (Braess 1995).
coarseScaling(::PressureOperator) = 1.8

# The convection-diffusion operator's terms, per owned cell: its time term,
# each face's coefficient over the cell's volume on the diagonal and against
# the neighbour, and the continuity term, zero in the advective form. Its system
# is not symmetric, and at the mean an off-diagonal entry may be positive;
# aggregation reads the faces' geometric weights instead.
function operatorTerms(op::ConvectionDiffusionOperator)
  grid = gridView(op.grid)
  rows, cols = Int64[], Int64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    push!(rows, c); push!(cols, c)
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      push!(rows, c, c); push!(cols, c, LCell(grid, f) + RCell(grid, f) - c)
    end
    push!(rows, c); push!(cols, c)
  end
  return rows, cols
end

function operatorTermValues!(v, op::ConvectionDiffusionOperator, first)
  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  flux, form, wts, sink = op.flux, op.form, op.weights, op.sink
  fv, out = op.faceValue, op.outlet
  T = eltype(v)
  rho, gamma, sigma = convert(T, op.rho), loopDiffusivity(T, op.gamma), loopTimeWeight(T, op.sigma)
  forEachCell(op.exec, 1 : op.grid.nCells) do c
    owned[c] || return
    k = first[c]
    V = convert(typeof(rho), cellVolume(grid, c))
    n = nCellFaces(grid, c)
    v[k] = timeTerm(sigma, sink, c)
    for i = 1:n
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, fv)
      v[k + 2i - 1] = withOutlet(a, out, grid, f, nbr, a, one(rho)) / V
      v[k + 2i]     = -a / V
    end
    v[k + 2n + 1] = continuityTerm(form, zero(rho), grid, c, flux, rho, one(rho)) / V
  end
  return v
end

# Aggregation reads the faces' two-point weights alone: the geometry, which a
# step does not change, integrated rather than per unit volume so the strengths
# are the same from either side, and present though a scalar diffuse nothing.
function aggregationTermValues(op::ConvectionDiffusionOperator)
  grid = gridView(op.grid)
  wts  = Array(op.weights)
  v    = Float64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    push!(v, 0.0)
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      push!(v, Float64(wts[f]), -Float64(wts[f]))
    end
    push!(v, 0.0)
  end
  return v
end

aggregationKeys(op::ConvectionDiffusionOperator) =
  [domainCellId(op.grid, c) for c = 1 : op.grid.nCells]


# What both operators share. The row set is the owned cells and the ghosts
# with a row, and the host's diagonal and constant term start from the ghost
# rows; the interior diagonal is the operator's own, computed where it runs.
function operatorRows(grid::Grid, ghost::GhostRowBlock)
  nc    = grid.nCells
  isRow = fill(false, nc)
  for c = 1 : nc
    isOwned(grid, c) && (isRow[c] = true)
  end
  for g in ghost.list.cell
    isRow[g] = true
  end
  diag = zeros(nc)
  rhs  = zeros(nc)
  addGhostRows!(diag, rhs, ghost)
  return findall(isRow), diag, rhs
end

# The matrix of the interior entries given, the ghost rows, and the identity
# on every row with no equation, so that it is not singular there.
function operatorMatrix(grid::Grid, ghost::GhostRowBlock, rows, cols, vals)
  nc = grid.nCells
  assembleGhostRows!(rows, cols, vals, ghost)
  hasEquation = falses(nc)
  hasEquation[rows] .= true
  for c = 1 : nc
    hasEquation[c] || (push!(rows, c); push!(cols, c); push!(vals, 1.0))
  end
  return sparse(rows, cols, vals, nc, nc)
end

const FaceOperator = Union{ConvectionDiffusionOperator, PressureOperator}

@inline rowsOf(op::FaceOperator)           = op.rows
@inline operatorGrid(op::FaceOperator)     = op.grid
@inline operatorDiagonal(op::FaceOperator) = op.diag
@inline operatorExec(op::FaceOperator)     = op.exec
@inline solverIterations(op::FaceOperator) = op.iterations

function recordSolve!(op::FaceOperator, iterations, residual)
  op.iterations       = iterations
  op.residual         = residual
  op.totalIterations += iterations
  return
end
