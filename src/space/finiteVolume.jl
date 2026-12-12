# The finite-volume discretisation of a hyperbolic system: its strategies, the
# face states, the face loop, the gather and the residual the explicit schemes
# march.

# Variables reconstructed and limited by a second-order scheme.
abstract type ReconstructionVariables end

"""
    ConservedVars()

Reconstruct the conserved variables: the default.
"""
struct ConservedVars <: ReconstructionVariables end

"""
    PrimitiveVars()

Reconstruct the primitive variables: density, velocity, pressure and the
scalars. They keep a strong shock's face states physical more often than the
conserved ones.
"""
struct PrimitiveVars  <: ReconstructionVariables end

"""
    FiniteVolume(; flux, reconstruction, gradient, reconstructVars = ConservedVars(),
                 faceGradient = Uncorrected(), boundary = FaceBoundary(),
                 positivity = NoPositivityLimit(), hybrid = NoHybrid(),
                 faceQuadrature = FaceCentroid(), doubleFlux = NoDoubleFlux())

The finite-volume space: the state is each cell's average, and a stage
reconstructs a state on each side of every face, takes a flux between the two
and sums each cell's face fluxes. `flux` is the numerical flux;
`reconstruction` a slope limiter, `CellStates()`, a WENO or a quadratic
reconstruction; `gradient` the cell gradient a multidimensional limiter and the
transport terms read; `reconstructVars` what is reconstructed; `faceGradient`
the gradient a transport term reads at a face; `boundary` how a cell beside a
boundary face reconstructs; `positivity` a limit on the face fluxes; `hybrid` a
central flux where sensors pass; `faceQuadrature` where on a face its flux
is taken; and `doubleFlux` whether each face's flux is formed in each side's
frozen gas, `DoubleFlux()`, or once, conserving the energy exactly.
"""
struct FiniteVolume{FS<:FluxScheme,RV<:ReconstructionVariables,SL<:Reconstruction,
                    GS<:GradientScheme,FG<:FaceGradientScheme,BR<:BoundaryReconstruction,
                    PL<:PositivityLimit,HY<:HybridScheme,FQ<:FaceQuadrature,
                    DF<:DoubleFluxScheme}
  flux            :: FS
  reconstructVars :: RV
  reconstruction  :: SL
  gradient        :: GS
  faceGradient    :: FG
  boundary        :: BR
  positivity      :: PL
  hybrid          :: HY
  faceQuadrature  :: FQ
  doubleFlux      :: DF
end

FiniteVolume(; flux::FluxScheme, reconstruction::Reconstruction, gradient::GradientScheme,
             reconstructVars::ReconstructionVariables = ConservedVars(),
             faceGradient::FaceGradientScheme = Uncorrected(),
             boundary::BoundaryReconstruction = FaceBoundary(),
             positivity::PositivityLimit = NoPositivityLimit(), hybrid::HybridScheme = NoHybrid(),
             faceQuadrature::FaceQuadrature = FaceCentroid(),
             doubleFlux::DoubleFluxScheme = NoDoubleFlux()) =
  FiniteVolume(flux, reconstructVars, reconstruction, gradient, faceGradient, boundary, positivity,
               hybrid, faceQuadrature, doubleFlux)

# A restart names the boundary reconstruction where it is not 'CellBoundary', so
# a file written before there was a choice names its equation as it did.
boundarySignature(::CellBoundary) = ()
boundarySignature(b::BoundaryReconstruction) = ("boundary " * stableName(b),)

# A cell beside a ghost-cell wall's mirror takes no one-sided slope: it is not
# built for one.
spaceRefusal(space::FiniteVolume, grid) =
  something(boundaryReconstructionRefusal(space.boundary, grid),
            faceGradientRefusal(space.faceGradient, grid), gradientRefusal(space.gradient, grid),
            reconstructionRefusal(space.reconstruction, grid),
            variablesRefusal(space.reconstruction, space.reconstructVars),
            quadratureRefusal(space.faceQuadrature, space.reconstruction),
            hybridGridRefusal(space.hybrid, grid), Some(nothing))

# A 1D limiter takes its ratio as the driver states it, along a line or from
# the upwind cell's gradient ('ratioRefusal'). A WENO reads cells along the
# box's lines, across a periodic side through a halo, which the serial periodic
# box keeps one ghost deep.
reconstructionRefusal(::Reconstruction, grid) = nothing
reconstructionRefusal(limiter::OneDLimiter, grid) = ratioRefusal(limiter, grid)
reconstructionRefusal(w::WENO, grid) =
  "$(stableName(w)) reads five cells along each face's normal, which only the box lines up."
function reconstructionRefusal(w::WENO, grid::CartesianGrid)
  uniformBox(grid) || return gradedBoxRefusal(stableName(w))
  any(!iszero, grid.periodicImage) || return nothing
  return "$(stableName(w)) reads three cells across a periodic side, which the serial " *
         "periodic box keeps one ghost deep: build it as a one-rank decomposed box, " *
         "which reaches across through its halo (CartesianDecomposition with nRanks = 1)."
end

# A characteristic projection reads the conserved variables, whose eigenvectors a
# physics states.
variablesRefusal(::Reconstruction, vars) = nothing
variablesRefusal(w::WENO, vars) = projectionRefusal(w.projection, vars)
projectionRefusal(::StateProjection, vars) = nothing
projectionRefusal(::Characteristic, ::PrimitiveVars) =
  "a characteristic projection reconstructs the conserved variables; build the space with " *
  "reconstructVars = ConservedVars(), the default."

# Why a marching scheme cannot take a reconstruction, or nothing.
schemeReconstructionRefusal(scheme, reconstruction) = nothing
boundaryReconstructionRefusal(::CellBoundary, grid) = nothing

function boundaryReconstructionRefusal(::FaceBoundary, grid)
  any(g -> g.boundaryCondition isa GhostCellWall, values(grid.boundaryGroup)) &&
    return "FaceBoundary is not built for a GhostCellWall, whose ghosts hold mirrored states; use CellBoundary()."
  return nothing
end

# Under 'FaceBoundary' each condition answers at its faces, from the state the
# real side extrapolated there ('evaluateBoundaryFaceState!').
conditionFaceStates!(::CellBoundary, U_fL, U_fR, U, V, t, physics, grid, exec) = nothing

function conditionFaceStates!(::FaceBoundary, U_fL, U_fR, U, V, t, physics, grid, exec)
  for group = values(grid.boundaryGroup)
    evaluateBoundaryFaceState!(group.boundaryCondition, group, U_fL, U_fR, U, V, t, physics, grid,
                               exec)
  end
  return
end

# The halo a scheme on a finite-volume problem reads: the scheme's own, and the
# transport term's. Gradients are not exchanged, so they must be computable
# wherever they are read.
haloDepth(problem::Problem{<:Any,<:FiniteVolume}, scheme::MarchingScheme) =
  max(haloDepth(scheme, problem.space.reconstruction, problem.space.gradient),
      transportGradientDepth(transportModel(problem.physics), problem.space),
      positivityReach(problem.space.positivity),
      hybridReach(problem.space.hybrid, problem.space.gradient))

gradientHaloDepth(problem::Problem{<:Any,<:FiniteVolume}, scheme::MarchingScheme) =
  max(computesGradient(scheme) && buildsSlopes(problem.space.reconstruction) ?
        1 + gradientReach(slopeGradient(problem.space.reconstruction, problem.space.gradient)) : 0,
      transportGradientDepth(transportModel(problem.physics), problem.space),
      hybridReach(problem.space.hybrid, problem.space.gradient))

# A transport term reads the cell gradients on both sides of every face of an
# owned cell, so its reach is one more than the gradient's. Its face gradient
# must be corrected: the tangential part is the cell gradients' anyway, and on a
# coarse-fine or cut face the two-point difference alone is wrong.
transportGradientDepth(::Inviscid, space) = 0
transportGradientDepth(::TransportModel, space) =
  1 + gradientReach(transportGradient(space.faceGradient))

transportGradient(fg::Corrected) = gradientScheme(fg)

# The face gradient a space's transport term takes, and the share of the
# explicit diffusion limit it allows.
transportFaceGradient(space::FiniteVolume) = space.faceGradient
transportFourierFactor(space::FiniteVolume) = fourierFactor(space.faceGradient)
transportGradient(::CentralFace{O}) where {O} = CentralDifference(O)
transportGradient(::Uncorrected) =
  error("A transport term needs the corrected face gradient: build the space with ",
        "'faceGradient = Oblique.Corrected()'. The tangential part of its face gradient ",
        "is the cell gradients' anyway, and at a coarse-fine or cut face the ",
        "uncorrected two-point difference is wrong.")

function checkProblem(problem::Problem{<:Any,<:FiniteVolume}, scheme)
  transportGradientDepth(transportModel(problem.physics), problem.space)
  checkTransport(transportModel(problem.physics), problem.physics)
  checkSource(physicsSource(problem.physics), problem.physics)
  reconstruction = problem.space.reconstruction
  reusesSlope(scheme) && !reusableSlope(reconstruction) &&
    error(stableName(scheme), "'s corrector reuses the slope its predictor built, and ",
          stableName(reconstruction), " keeps none from one stage to the next; run it under ",
          "SSPRK3, SSPRK2 or MUSCLMidpoint.")
  refusal = something(fluxRefusal(problem.space.flux, problem.physics),
                      schemeReconstructionRefusal(scheme, reconstruction),
                      positivityRefusal(problem.space.positivity, problem.physics),
                      hybridRefusal(problem.space.hybrid, problem.physics),
                      doubleFluxRefusal(problem.space.doubleFlux, problem, scheme), Some(nothing))
  refusal === nothing || error(refusal)
  return nothing
end

# What the double flux needs: a gas to freeze, an explicit step the integrator
# begins and ends, face states keeping the cells' pressure, and one flux a face
# per side. The positivity limiter's shares, a hybrid's central flux and the
# Gauss points' fluxes are each formed once.
doubleFluxRefusal(::NoDoubleFlux, problem, scheme) = nothing

function doubleFluxRefusal(::DoubleFlux, problem, scheme)
  space = problem.space
  why = something(frozenGasRefusal(problem.physics), frozenFluxRefusal(space.flux, problem.physics),
                  Some(nothing))
  why === nothing || return why
  scheme isa ExplicitMarchingScheme ||
    return "the double flux freezes each cell's gas over an explicit step; run it under " *
           "SSPRK3, SSPRK2, MUSCLHancock, MUSCLMidpoint, LSRK3, LSRK4 or EulerExplicit."
  space.positivity isa NoPositivityLimit ||
    return "the positivity limiter forms each face's shares from one flux, and the double " *
           "flux forms one a side; run either alone."
  space.hybrid isa NoHybrid ||
    return "a hybrid writes one central flux a face, and the double flux forms one a side; " *
           "run either alone."
  space.faceQuadrature isa FaceCentroid ||
    return "the Gauss points' fluxes are formed once a face, and the double flux forms one a " *
           "side; run it at the faces' centroids."
  space.reconstructVars isa PrimitiveVars || space.reconstruction isa CellStates ||
    firstOrderStages(scheme) ||
    return "the double flux holds a contact's pressure where the face states keep the cells' " *
           "pressure, and reconstructed conserved variables mix it; build the space with " *
           "reconstructVars = PrimitiveVars()."
  return nothing
end

# Whether every stage of a scheme takes the first-order face states, the
# cells' own, whatever the space reconstructs.
firstOrderStages(scheme) = false

# What the space adds to an explicit scheme's cache.
spaceCache(space, inner, problem, grid, exec) = inner
spaceCache(space::FiniteVolume, inner, problem, grid, exec) =
  doubleFluxCache(space.doubleFlux, inner, problem, grid, exec)

# Whether a scheme's corrector reuses the slope its predictor built, and
# whether a reconstruction's stage leaves one a later stage can reuse.
reusesSlope(scheme::MarchingScheme) = false
reusableSlope(reconstruction::Reconstruction) = buildsSlopes(reconstruction)

# Why a face flux cannot serve a physics, or 'nothing'.
fluxRefusal(flux::FluxScheme, physics) = nothing

# What a finite-volume update needs before anything reads the state: state
# redistribution, which stabilises a small cut cell (a no-op without a body).
stabilise!(::FiniteVolume, grid, U, ws, exec) = redistribute!(grid, U, ws, exec)

@inline refreshSource!(::NoSource, physics, U, V, S, mask, exec) = nothing

@inline refreshSource!(source::SourceModel, physics, U, V, S, mask, exec) =
  sourceTerm!(source, physics, U, V, S, mask, exec)

# Converting to and from the reconstruction variables.
# W uses the same layout as U but irhoEt holds pressure instead of rho*Et.
@inline reconstructionVars!(::ConservedVars, physics, U, V, ws, exec) = U

# A face state is kept if it converts to a physical conserved state, and is
# replaced by its cell's conserved value otherwise.
@inline usableFaceState(::ConservedVars, physics, w) = admissibleState(physics, w)
@inline conservedState(::ConservedVars, physics, w) = w

@inline function faceStatesToConserved!(::ConservedVars, U_fL, U_fR, hostGrid, U, physics, exec,
                                        boundary::BoundaryReconstruction)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    admissibleState(physics, loadState(U_fL, f, physics)) ||
      storeState!(U_fL, f, loadState(U, LCell(grid, f), physics))
    admissibleState(physics, loadState(U_fR, f, physics)) ||
      storeState!(U_fR, f, loadState(U, RCell(grid, f), physics))
  end
  return
end

# The primitive face state must have a positive density and pressure to be
# converted, and the converted state must then be admissible. Testing the
# primitives alone would accept or reject different states at the margin.
function faceStatesToConserved!(rv::PrimitiveVars, U_fL, U_fR, hostGrid, U, physics, exec,
                                boundary::BoundaryReconstruction)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    cL = LCell(grid, f)
    cR = RCell(grid, f)

    # A ghost cell with no real state (a blocked picture-grid interior, or the
    # outer ring) falls back to the conserved cell value.
    if hasRealState(grid, cL) && hasRealState(grid, cR)
      storeState!(U_fL, f, faceStateOrCell(rv, physics, loadState(U_fL, f, physics), loadState(U, cL, physics)))
      storeState!(U_fR, f, faceStateOrCell(rv, physics, loadState(U_fR, f, physics), loadState(U, cR, physics)))
    else
      ghostFaceToConserved!(boundary, rv, U_fL, U_fR, grid, U, physics, f, cL, cR)
    end
  end
  return
end

# A face beside a condition's ghost: each side its cell's state, or under
# 'FaceBoundary' the real side's extrapolated state converted, as any face
# state is, and the ghost's side its cell's.
@inline function ghostFaceToConserved!(::CellBoundary, rv, U_fL, U_fR, grid, U, physics, f, cL, cR)
  storeState!(U_fL, f, loadState(U, cL, physics))
  storeState!(U_fR, f, loadState(U, cR, physics))
  return
end

@inline function ghostFaceToConserved!(::FaceBoundary, rv, U_fL, U_fR, grid, U, physics, f, cL, cR)
  if hasRealState(grid, cL)
    storeState!(U_fL, f, faceStateOrCell(rv, physics, loadState(U_fL, f, physics), loadState(U, cL, physics)))
    storeState!(U_fR, f, loadState(U, cR, physics))
  else
    storeState!(U_fL, f, loadState(U, cL, physics))
    storeState!(U_fR, f, faceStateOrCell(rv, physics, loadState(U_fR, f, physics), loadState(U, cR, physics)))
  end
  return
end

function faceFlux!(F_f, hostGrid, U_fL, U_fR, time, problem, dt, exec)
  # The flux through every face from its two face states, in global coordinates.
  physics = problem.physics
  flux    = problem.space.flux
  grid    = gridView(hostGrid, exec)
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    storeState!(F_f, f, fluxAtFace(rotation(physics), physics, flux, grid, f, U_fL, U_fR, dt))
  end

  imposeConditionFluxes!(F_f, hostGrid, U_fL, U_fR, time, physics, exec)
  return
end # faceFlux

# A condition that imposes its face flux overwrites what the faces computed.
function imposeConditionFluxes!(F_f, hostGrid, U_fL, U_fR, time, physics, exec)
  for group = values(hostGrid.boundaryGroup)
    evaluateBoundaryFlux!(group.boundaryCondition, group, F_f, U_fL, U_fR, time, physics,
                          hostGrid, exec)
  end
  return
end

@inline function fluxAtFace(::RotatedFrame, physics, flux, grid, f, U_fL, U_fR, dt)
  frame = faceFrame(grid, f)
  uL    = toFaceFrame(frame, physics, faceState(physics, loadState(U_fL, f, physics)))
  uR    = toFaceFrame(frame, physics, faceState(physics, loadState(U_fR, f, physics)))
  F     = numericalFlux(flux, physics, uL, primitives(physics, uL), uR,
                        primitives(physics, uR), fluxAux(flux, grid, f, dt))
  return fromFaceFrame(frame, physics, F)
end

@inline function fluxAtFace(::GlobalFrame, physics, flux, grid, f, U_fL, U_fR, dt)
  uL = faceState(physics, loadState(U_fL, f, physics))
  uR = faceState(physics, loadState(U_fR, f, physics))
  return numericalFlux(flux, physics, uL, primitives(physics, uL), uR, primitives(physics, uR),
                       fluxAux(flux, grid, f, dt), faceNormal(grid, f))
end

# A flux scheme's flux between two cells' own states, in global coordinates,
# which the positivity limiter and a hybrid read.
@inline function fluxBetweenCells(::RotatedFrame, physics, flux, grid, f, U, cL, cR, dt)
  frame = faceFrame(grid, f)
  uL    = toFaceFrame(frame, physics, loadState(U, cL, physics))
  uR    = toFaceFrame(frame, physics, loadState(U, cR, physics))
  F     = numericalFlux(flux, physics, uL, primitives(physics, uL), uR, primitives(physics, uR),
                        fluxAux(flux, grid, f, dt))
  return fromFaceFrame(frame, physics, F)
end

@inline function fluxBetweenCells(::GlobalFrame, physics, flux, grid, f, U, cL, cR, dt)
  uL = loadState(U, cL, physics)
  uR = loadState(U, cR, physics)
  return numericalFlux(flux, physics, uL, primitives(physics, uL), uR, primitives(physics, uR),
                       fluxAux(flux, grid, f, dt), faceNormal(grid, f))
end

# The convective step a cell allows, 2 V / sum_f A_f s_f, with s_f the fastest
# wave along the face's normal at the cell's state ('waveSpeeds'): what leaves
# through each face, summed, so a first-order step's limit is a CFL number near
# 1 in every dimension and on every cell shape. In 1D it is dx/(|u| + c). On a
# cut cell it is the uncut cell's, its volume and its faces' whole areas and no
# wall, since state redistribution earns the uncut step back. The geometry is
# the mesh's and Float64, met in the state's float type.
@inline function cellConvectiveStep(physics, grid, c, u::SmallVec{N,T}) where {N,T}
  s = zero(T)
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    isWallFace(grid, f) && continue
    s += convert(T, faceAreaUncut(grid, f)) * fastestWave(rotation(physics), physics, grid, f, u)
  end
  return 2 * convert(T, cellVolumeUncut(grid, c)) / s
end

# The largest wave speed's magnitude along a face's normal at a cell's state.
@inline function fastestWave(::RotatedFrame, physics, grid, f, u)
  uf   = toFaceFrame(faceFrame(grid, f), physics, u)
  a, b = waveSpeeds(physics, uf, primitives(physics, uf))
  return max(abs(a), abs(b))
end

@inline function fastestWave(::GlobalFrame, physics, grid, f, u)
  a, b = waveSpeeds(physics, u, primitives(physics, u), faceNormal(grid, f))
  return max(abs(a), abs(b))
end

# A transport term adds its face flux to the inviscid one, after any flux a
# condition imposes. An inviscid physics adds nothing. 'stageTransportFlux!'
# leaves what it took in the arena and returns it ('StressFields'), for the
# stage's source; 'transportFlux!' releases it.
@inline transportFlux!(::Inviscid, F_f, grid::Grid, U, V, t, problem, ws, exec,
                       cache = NoCache()) = nothing
@inline stageTransportFlux!(::Inviscid, F_f, grid::Grid, U, V, t, problem, ws, exec,
                            cache = NoCache()) = nothing

function transportFlux!(model::TransportModel, F_f, hostGrid::Grid, U, V, t, problem, ws, exec,
                        cache = NoCache())
  m = mark!(ws)
  stageTransportFlux!(model, F_f, hostGrid, U, V, t, problem, ws, exec, cache)
  release!(ws, m)
  return
end

# A condition that states what the transport term carries through its faces
# writes it into 'T_f' over what the faces computed across its ghost. 'G' holds
# the cell gradients of the model's variables, '(cell, variable, direction)'.
evaluateTransportFlux!(bd::BoundaryCondition, group, T_f, model, physics, grid, V, G, E, exec) =
  nothing

# A condition that states the whole flux of some rows at its faces writes it
# over the sum of the inviscid and transport fluxes the faces formed, in every
# array of a stage's face fluxes.
evaluateStatedFlux!(bd::BoundaryCondition, group, F_f, physics, grid, V, exec) = nothing

function statedFluxes!(F_f, hostGrid::Grid, V, physics, exec)
  for group = values(hostGrid.boundaryGroup)
    evaluateStatedFlux!(group.boundaryCondition, group, F_f, physics, hostGrid, V, exec)
  end
  return
end

function statedFluxes!(F_f::SidedFluxes, hostGrid::Grid, V, physics, exec)
  statedFluxes!(F_f.left, hostGrid, V, physics, exec)
  statedFluxes!(F_f.right, hostGrid, V, physics, exec)
  return
end

# The columns of V a transport model differentiates, copied into one contiguous
# block, which is what the fused gradient reads, and their gradients at the
# cells of 'cells', '(cell, variable, direction)'. The gradients are over real
# cells alone: a box's corner ghosts are filled by no condition, and a condition
# enters through the boundary face's normal derivative, across its ghost.
function transportGradients!(model::TransportModel, problem, hostGrid::Grid{D}, V, cells, ws,
                             exec) where {D}
  physics = problem.physics
  nc = hostGrid.nCells
  ng = nTransportGradients(model, physics)
  W  = alloc!(ws, nc, ng)
  forEachCell(exec, 1:nc) do c
    for k = 1 : ng
      W[c,k] = V[c, transportColumn(model, physics, k)]
    end
  end
  G = alloc!(ws, nc, ng, D)
  _, fail = grad!(G, transportGradient(transportFaceGradient(problem.space)), hostGrid, W, exec;
                  cells = cells, ws = ws, neighbours = realStateMask(hostGrid, exec))
  checkFailure(hostGrid, fail, "the transport term's gradient")
  return W, G
end

# The transport model's coefficients at every cell that holds a state of its
# own or a condition's, where the model takes any ('nCoefficients'): a
# mixture's viscosity, conductivity and diffusivities, which a face takes as its
# two cells' mean. A model that takes none forms what it needs at the face. The
# halo's cells are all filled, since the finite-difference space reads its
# cells' own fluxes as deep as its order.
coefficientField!(model, physics, hostGrid::Grid, U, V, ws, exec) =
  coefficientField!(Val(nCoefficients(model, physics)), model, physics, hostGrid, U, V, ws, exec)

coefficientField!(::Val{0}, model, physics, hostGrid::Grid, U, V, ws, exec) = nothing

function coefficientField!(::Val{NC}, model, physics, hostGrid::Grid, U, V, ws, exec) where {NC}
  nc   = hostGrid.nCells
  grid = gridView(hostGrid, exec)
  P    = alloc!(ws, nc, NC)
  forEachCell(exec, 1:nc) do c
    for k = 1 : NC
      P[c,k] = zero(eltype(P))
    end
    (hasRealState(grid, c) || isGhost(grid, c)) || return
    cellCoefficients!(P, c, 0, model, physics, loadState(U, c, physics), loadPrimitives(V, c, physics))
  end
  return P
end

# A face's coefficients, its two cells' mean, and a cell's own.
@inline faceCoefficients(::Nothing, cL, cR, ::Val) = nothing
@inline faceCoefficients(P, cL, cR, ::Val{NC}) where {NC} =
  SmallVec(k -> (P[cL,k] + P[cR,k]) / 2, Val(NC))
@inline cellCoefficientsAt(::Nothing, c, ::Val) = nothing
@inline cellCoefficientsAt(P, c, ::Val{NC}) where {NC} = SmallVec(k -> P[c,k], Val(NC))

# Otherwise: the cell gradients of the variables the model reads, a subgrid
# model's eddy viscosity from them and what the scheme's 'cache' holds of the
# step's start, the model's coefficients at the cells, the whole gradient of
# each variable at every computed face ('faceGradientVector'), and the physics'
# flux from them, in the global frame; then any condition's own, and the sum
# added to the inviscid flux.
function stageTransportFlux!(model::TransportModel, F_f, hostGrid::Grid{D}, U, V, t, problem,
                             ws, exec, cache = NoCache()) where {D}
  physics = problem.physics
  nf = nComputedFaces(hostGrid)
  NG = Val(nTransportGradients(model, physics))   # constants here, for the loop
  NC = Val(nCoefficients(model, physics))

  grid = gridView(hostGrid, exec)
  fg   = transportFaceGradient(problem.space)
  sgs  = subgridModel(model)
  W, G = transportGradients!(model, problem, hostGrid, V, grid.needsGradient, ws, exec)
  C    = stageCoefficients(sgs, model, physics, hostGrid, U, G, ws, exec, cache)
  E    = eddyViscosity!(sgs, model, physics, hostGrid, U, V, G, grid.needsGradient, ws, exec,
                        coefficientCache(C, cache))
  E_f  = faceEddyViscosity!(E, hostGrid, ws, exec)

  m   = mark!(ws)
  P   = coefficientField!(model, physics, hostGrid, U, V, ws, exec)
  T_f = alloc!(ws, nf, size(F_f, 2))
  forEachCell(exec, 1:nf) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    grads  = faceGradients(fg, grid, f, G, W, cL, cR, NG)
    storeState!(T_f, f, transportFaceFlux(model, physics, loadPrimitives(V, cL, physics),
                                          loadPrimitives(V, cR, physics), grads,
                                          faceNormal(grid, f), eddyAt(E_f, f),
                                          faceCoefficients(P, cL, cR, NC)))
  end

  for group = values(hostGrid.boundaryGroup)
    evaluateTransportFlux!(group.boundaryCondition, group, T_f, model, physics, hostGrid, V,
                           G, E, exec)
  end

  addFaceFluxes!(F_f, T_f, nf, physics, exec)
  release!(ws, m)
  return StressFields(hostGrid, grid.needsGradient, G, E, C)
end

@inline function faceGradients(fg, grid, f, G, W, cL, cR, ::Val{N}) where {N}
  gL = gradientCell(grid, cL)
  gR = gradientCell(grid, cR)
  return ntuple(k -> faceGradientVector(grid, f, G, k, W[cL,k], W[cR,k], gL, gR), Val(N))
end

# Under a central face gradient the normal derivative between two cells with a
# gradient is the stencil's, and the rest of the vector the central cell
# gradients' mean.
@inline function faceGradients(fg::CentralFace, grid, f, G::AbstractArray{T,3}, W, cL, cR,
                               ::Val{N}) where {T,N}
  gL = gradientCell(grid, cL)
  gR = gradientCell(grid, cR)
  return ntuple(Val(N)) do k
    v = faceGradientVector(grid, f, G, k, W[cL,k], W[cR,k], gL, gR)
    (gL > 0 && gR > 0) || return v
    n = convert(SmallVec{length(v),T}, faceNormal(grid, f))
    v + centralFaceCorrection(fg, grid, f, W, k) * n
  end
end

# Pass 'exec' explicitly because loop execution is not a mesh property.
function fluxFaceToCell!(F_cell, hostGrid::Grid, F_face, exec::ExecutionBackend = SerialExec())
  # Collect F/dx for U(n+1) = U(n) + dt/dx*F.
  
  # An owned cell's faces are all among the computed ones.
  size(F_face, 1) >= nComputedFaces(hostGrid) ||
    error("fluxFaceToCell!: ", size(F_face, 1), " face fluxes for ",
          nComputedFaces(hostGrid), " computed faces.")

  nv  = size(F_face,2)
  nc  = hostGrid.nCells
  grid = gridView(hostGrid, exec)

  # Face normals point from left to right; subtract flux from L and add it to R.
  #
  # Gather per cell to avoid races from faces that share a cell.
  #
  # Gather owned cells only. Ghosts may lack complete face lists and are refilled.
  forEachCell(exec, 1:nc) do c
    if !isOwned(grid, c)
      for k = 1 : nv
        F_cell[c,k] = zero(eltype(F_cell))
      end
      return
    end

    for k = 1 : nv
      F_cell[c,k] = zero(eltype(F_cell))
    end

    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      a = convert(eltype(F_cell), sgn * faceArea(grid, f))
      for k = 1 : nv
        F_cell[c,k] += a * sideFlux(F_face, grid, f, c, k)
      end
    end

    vol = convert(eltype(F_cell), cellVolume(grid, c))
    for k = 1 : nv
      F_cell[c,k] /= vol
    end
  end

end # fluxFaceToCell!

# The divergence of the face fluxes on owned cells, and in a duct with a
# cross-section the flux through each cell's wall.
gatherFaceFluxes!(F_cell, grid::Grid, F_face, U, physics, exec) =
  fluxFaceToCell!(F_cell, grid, F_face, exec)

# A duct's cell is closed by its wall, whose area vector is minus the sum of its
# faces' and whose flux is the physics' wall flux at the cell's state, the
# pressure on the wall. It enters each face's term, s A (F_f - W_c(n_f)), W taken
# through that face's normal, so a gas at rest, whose faces carry W exactly, stays
# at rest exactly. A duct of unit section has no wall force and is gathered as
# any mesh.
function gatherFaceFluxes!(F_cell, hostGrid::UnstructGrid{1}, F_face, U, physics, exec)
  ductSection(hostGrid) === nothing && return fluxFaceToCell!(F_cell, hostGrid, F_face, exec)

  nv   = size(F_face, 2)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:hostGrid.nCells) do c
    for k = 1 : nv
      F_cell[c, k] = zero(eltype(F_cell))
    end
    isOwned(grid, c) || return

    u = loadState(U, c, physics)
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      frame  = faceFrame(grid, f)
      uLocal = toFaceFrame(frame, physics, u)
      W = fromFaceFrame(frame, physics, ductWallFlux(physics, uLocal, primitives(physics, uLocal)))
      a = convert(eltype(F_cell), sgn * faceArea(grid, f))
      for k = 1 : nv
        F_cell[c, k] += a * (sideFlux(F_face, grid, f, c, k) - W[k])
      end
    end

    vol = convert(eltype(F_cell), cellVolume(grid, c))
    for k = 1 : nv
      F_cell[c, k] /= vol
    end
  end
  return
end

# A stage's face states under the space's reconstruction: limited slopes
# extrapolated, and under 'FaceBoundary' each condition answering at its faces;
# or under 'CellStates' the first-order stage's.
function reconstructStage!(limiter::SlopeLimiter, U_fL, U_fR, grid, slope, U, V, t, reuseSlope,
                           problem, ws, exec)
  s = slope === nothing ? alloc!(ws, grid.nCells, size(U, 2), grid.dim) : slope
  reconstruct2nd!(U_fL, U_fR, grid, s, U, V, reuseSlope, problem, ws, exec)
  conditionFaceStates!(problem.space.boundary, U_fL, U_fR, U, V, t, problem.physics, grid, exec)
  return nothing
end

function reconstructStage!(::CellStates, U_fL, U_fR, grid, slope, U, V, t, reuseSlope, problem, ws,
                           exec)
  reconstruct1st!(U_fL, U_fR, grid, U, problem.physics, exec)
  return nothing
end

# Under a 1D limiter whose ratio is the upwind cell's gradient: every cell's
# gradient of the reconstruction variables by the ratio's gradient and,
# beside a condition, its ghosts ('upwindBoundaryGradients!'), and at each face
# each side's state from its own cell by the face's own factor,
# converted and guarded as an extrapolated state is, and each condition
# answering at its faces. A periodic ghost takes its image's gradient once the
# cells beside a condition have taken theirs.
function reconstructStage!(limiter::OneDLimiter{<:UpwindGradient}, U_fL, U_fR, hostGrid::Grid{D}, slope,
                           U, V, t, reuseSlope, problem, ws, exec) where {D}
  reuseSlope && error(stableName(limiter), " forms each face's states a stage at a time, and keeps ",
                      "no slope a stage can reuse.")
  physics, space = problem.physics, problem.space
  grid = gridView(hostGrid, exec)
  m    = mark!(ws)
  G    = slope === nothing ? alloc!(ws, hostGrid.nCells, size(U, 2), D) : slope
  W    = reconstructionVars!(space.reconstructVars, physics, U, V, ws, exec)

  gs   = ratioGradient(limiter)

  fill!(G, zero(eltype(G)))
  _, fail = grad!(G, gs, hostGrid, W, exec; cells = UpwindGradientCells(grid), ws = ws,
                  neighbours = boundaryNeighbours(space.boundary, hostGrid, exec))
  checkFailure(hostGrid, fail, "the cell gradient")
  upwindBoundaryGradients!(space.boundary, limiter, gs, G, hostGrid, W, space.reconstructVars,
                           physics, ws, exec)
  copyPeriodicSlopes!(G, hostGrid, exec)

  upwindGradientFaces!(limiter, U_fL, U_fR, hostGrid, G, W, physics, exec)
  faceStatesToConserved!(space.reconstructVars, U_fL, U_fR, hostGrid, U, physics, exec, space.boundary)
  release!(ws, m)
  conditionFaceStates!(space.boundary, U_fL, U_fR, U, V, t, physics, hostGrid, exec)
  return nothing
end

# Under a WENO: its face states in the reconstruction variables, converted and
# guarded as an extrapolated state is, and each condition answering at its faces.
# A stage returns what the face quadrature reads of it, or nothing.
function reconstructStage!(weno::WENO, U_fL, U_fR, grid, slope, U, V, t, reuseSlope, problem, ws,
                           exec)
  physics, space = problem.physics, problem.space
  m = mark!(ws)
  W = reconstructionVars!(space.reconstructVars, physics, U, V, ws, exec)
  wenoFaces!(weno, U_fL, U_fR, grid, W, physics, exec)
  faceStatesToConserved!(space.reconstructVars, U_fL, U_fR, grid, U, physics, exec, space.boundary)
  release!(ws, m)
  conditionFaceStates!(space.boundary, U_fL, U_fR, U, V, t, physics, grid, exec)
  return nothing
end

# The residual of a finite-volume problem at one state: F, the divergence of the
# face fluxes, and S, the source, kept apart so that an update reads
# U + dt*F + dt*S; S is nothing for a physics without one. 'fresh' says whether
# V, the halo and the ghosts already describe U at t; if not they are brought up
# to date first. 'order' chooses the first-order stage or the space's
# reconstruction, and a stage that builds slopes builds 'slope', or reads the
# one an earlier stage built when 'reuseSlope' is set. 'dt' is the step a stage
# takes and 'base' the state its update is applied to, U but in a corrector
# evaluated at a predictor's state; Lax's flux reads the first and the
# positivity limiter both. 'cache' is the scheme's, which holds what the step's
# start gives its stages. The source reads what the transport term took.
function rhs!(F, S, U, V, t, dt, problem::Problem{<:Any,<:FiniteVolume}, grid::Grid, ws, exec;
              fresh::Bool, order::Int = 2, slope = nothing, reuseSlope::Bool = false, base = U,
              cache = NoCache())
  reuseSlope && slope === nothing &&
    error("rhs!: 'reuseSlope' reads the slope an earlier stage built, and none was given.")
  physics = problem.physics
  m       = mark!(ws)
  Us      = stageState!(cache, U, V, t, fresh, physics, grid, ws, exec)

  nf = nComputedFaces(grid)
  nv = size(U, 2)

  U_fL = alloc!(ws, nf, nv)
  U_fR = alloc!(ws, nf, nv)
  F_f  = alloc!(ws, nf, nv)

  if order == 1
    reconstruct1st!(U_fL, U_fR, grid, Us, physics, exec)
    kept = nothing
  else
    kept = reconstructStage!(problem.space.reconstruction, U_fL, U_fR, grid, slope, Us, V, t,
                             reuseSlope, problem, ws, exec)
  end

  F_s = stageFaceFluxes!(cache, F_f, grid, U_fL, U_fR, t, problem, dt, ws, exec)
  faceQuadratureFluxes!(problem.space.faceQuadrature, kept, F_f, grid, problem, dt, exec)
  hybridFluxes!(problem.space.hybrid, F_f, grid, Us, V, problem, dt, ws, exec)
  limitPositivity!(problem.space.positivity, F_f, grid, base, problem, dt, ws, exec)
  stress = stageTransportFlux!(transportModel(physics), F_s, grid, Us, V, t, problem, ws, exec,
                               innerCache(cache))
  statedFluxes!(F_s, grid, V, physics, exec)
  gatherFaceFluxes!(F, grid, F_s, Us, physics, exec)
  stageSource!(physics, Us, V, S, notGhostMask(grid, exec), exec, stress)
  release!(ws, m)
  return
end
