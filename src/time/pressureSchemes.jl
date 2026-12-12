# The pressure-based schemes of incompressible flow. PISO (Issa 1986) takes an
# implicit step: a momentum predictor, then 'correctors' pressure corrections,
# each solving the pressure equation and correcting the face flux and the
# velocity with it. The face flux the last correction leaves is the next step's
# convecting flux, so the cache keeps it as state. Under a corrected face
# gradient each correction solves the pressure equation
# '1 + nonOrthogonalCorrectors' times, each solve's non-orthogonal correction
# taken from the pressure before it (Jasak 1996), or once with a solver that
# assembles the wide system, the correction in the matrix. Both solves are
# preconditioned by the multigrid by default, conjugate gradients for the
# pressure and BiCGStab for the momentum, which run on a host, decomposed and
# on a device; 'DirectLU' solves the pressure exactly where that matters.

# How PISO discretises the time derivative. 'BackwardEuler()' is first order.
# 'BDF2()' is the two-level backward difference on steps of varying size,
# 'du/dt = (a0 u1 - a1 u0 + a2 u00)/dt' with 'w = dt/dt00', 'a0 = (1 + 2w)/(1 + w)',
# 'a1 = 1 + w' and 'a2 = w^2/(1 + w)'; it extrapolates to the new level what a
# step otherwise takes from its start, the convecting flux and the explicit
# source, as '(1 + w) x0 - w x00', which keeps it second order. A step with no
# level behind it is backward Euler: the first, the first after a regrid, and
# one more than 1 + sqrt(2) times the step before, beyond which the two-level
# difference on varying steps is not zero-stable.
abstract type TimeDerivative end

"""
    BackwardEuler()

PISO's first-order time derivative: the default.
"""
struct BackwardEuler <: TimeDerivative end

"""
    BDF2()

PISO's two-level backward difference on steps of varying size, second order in
time: what a step otherwise takes from its start, the convecting flux and the
explicit source, is extrapolated to the new level. A step with no level behind
it is backward Euler's: the first, the first after a regrid, and one more than
`1 + sqrt(2)` times the step before, beyond which the difference is not
zero-stable. Its previous level is kept in a restart file.
"""
struct BDF2 <: TimeDerivative end

"""
    PISO(; momentumSolver = BiCGStab(preconditioner = AggregationAMG(), norm = ScaledMaxNorm()),
         pressureSolver = ConjugateGradient(preconditioner = AggregationAMG(), norm = ScaledMaxNorm()),
         timeDerivative = BackwardEuler(), correctors = 2, nonOrthogonalCorrectors = 1,
         momentumPredictor = true, pressureReference = 0.0)

Issa's PISO scheme for incompressible flow [Issa1986](@cite): each velocity
component predicted by `momentumSolver` with the start's pressure gradient,
then `correctors` corrections, each solving the pressure equation by
`pressureSolver` and correcting the face flux and the cell velocity, with
Choi's transient correction [Choi1999](@cite). The face flux the last
correction leaves is kept as state, in a restart file too. Under a corrected
face gradient each correction solves the pressure `1 + nonOrthogonalCorrectors`
times [Jasak1996](@cite), or once with `DirectLU(wide = true)`. Where no
condition fixes the pressure's level, one cell is held at `pressureReference`.
The default solvers take a handful of iterations whatever the mesh, and hold
continuity to their tolerance; `DirectLU` for the pressure holds it to
round-off. Keep the CFL number below about one.
"""
struct PISO{MS<:LinearSolver, PS<:LinearSolver, TD<:TimeDerivative} <: ImplicitMarchingScheme
  momentumSolver          :: MS
  pressureSolver          :: PS
  timeDerivative          :: TD
  correctors              :: Int64
  nonOrthogonalCorrectors :: Int64
  momentumPredictor       :: Bool
  pressureReference       :: Float64  # the pinned cell's pressure, where no condition fixes it
end

function PISO(; momentumSolver::LinearSolver = BiCGStab(preconditioner = AggregationAMG(),
                                                         norm = ScaledMaxNorm()),
              pressureSolver::LinearSolver = ConjugateGradient(preconditioner = AggregationAMG(),
                                                               norm = ScaledMaxNorm()),
              timeDerivative::TimeDerivative = BackwardEuler(), correctors::Integer = 2,
              nonOrthogonalCorrectors::Integer = assemblesWideSystem(pressureSolver) ? 0 : 1,
              momentumPredictor::Bool = true, pressureReference::Real = 0.0)
  correctors >= 1 ||
    error("PISO: correctors counts the pressure corrections a step, at least one.")
  nonOrthogonalCorrectors >= 0 ||
    error("PISO: nonOrthogonalCorrectors counts the extra pressure solves a correction ",
          "takes, at least none.")
  assemblesWideSystem(pressureSolver) && nonOrthogonalCorrectors > 0 &&
    error("PISO: a wide pressure solver solves the corrected system at once, so a ",
          "correction takes no extra pass; give nonOrthogonalCorrectors = 0.")
  return PISO(momentumSolver, pressureSolver, timeDerivative, Int64(correctors),
              Int64(nonOrthogonalCorrectors), momentumPredictor, Float64(pressureReference))
end

# How many times a correction solves the pressure equation: once where the face
# gradient carries no correction, and once with a wide solver, which carries it.
nonOrthogonalPasses(::Uncorrected, scheme::PISO) = 1
nonOrthogonalPasses(::Corrected, scheme::PISO) = 1 + scheme.nonOrthogonalCorrectors

@inline computesGradient(::PISO) = true

deviceRefusal(s::PISO) =
  something(deviceRefusal(s.momentumSolver), deviceRefusal(s.pressureSolver), Some(nothing))

# What PISO keeps between steps. The operators and the solvers' caches are
# derived from the mesh and the boundary conditions, rebuilt when either
# changes, and so are the faces' viscosity and diffusivities a subgrid model
# writes each step. The face flux is state: built from the velocity at the
# first step, and after that what the last correction left. So, under BDF2, is
# the level before a step's start, which the step reads, the passive scalars'
# and a subgrid model's eddy viscosity included.
mutable struct PISOCache{MS, PS, MO, SO, PO, MC, PC, VF, CM}
  const momentumSolver :: MS
  const pressureSolver :: PS
  momentum       :: Vector{MO}     # one operator per velocity component
  shares         :: Vector{Int64}  # the component whose operator and solver cache each uses
  pressure       :: Union{Nothing, PO}
  momentumCaches :: Vector{MC}
  pressureCache  :: PC
  flux           :: VF             # the face flux the next step convects with
  coef           :: VF             # the pressure equation's face coefficient
  faceWeight     :: VF             # each condition face's ghost weight on its cell
  fluxMesh       :: Any            # the mesh the flux belongs to, or nothing
  mesh           :: Any            # the mesh the operators were built for
  bcRevision     :: Int64
  convecting           :: VF       # BDF2's extrapolated convecting flux
  previousVelocity     :: CM       # the previous level's velocity
  previousFlux         :: VF       # ...its face flux
  previousVelocityFlux :: VF       # ...and its velocity's flux interpolated to the faces
  previousSource       :: CM       # ...and the explicit momentum source it gave
  previousStep         :: Float64  # the step that left the previous level
  previousMesh         :: Any      # the mesh the previous level belongs to, or nothing
  slipRows             :: Any      # the slip walls' ghost rows, whose constants couple components
  scalars              :: Vector{SO}  # one operator per passive scalar
  scalarCaches         :: Vector{MC}  # ...and its solver's cache
  previousScalars      :: CM       # the previous level's passive scalars
  previousScalarSource :: CM       # ...and their explicit part
  previousBuoyancy     :: VF       # ...and the body force's face flux
  viscosity            :: VF       # with a subgrid model, the momentum's viscosity per face
  diffusivities        :: Vector{VF}  # ...and each scalar's diffusivity, 'rho kappa' with its share
  previousEddyViscosity :: VF      # the previous level's eddy viscosity per face
  outlet               :: Any      # the convective outlets' faces on the operators' rows, or nothing
  outletWeight         :: VF       # each computed face's outlet weight 'q', zero off an outlet
  outletValues         :: CM       # the outlets' face values at the step's start, a column a variable
  previousOutletValues :: CM       # ...and under BDF2 the level before
  outletMesh           :: Any      # the mesh the values belong to, or nothing
  outletRevision       :: Int64    # ...and the conditions'
  freeOutlet           :: Any      # the outlets whose pressure is free, or nothing
end

keepsState(::PISOCache) = true

# The flux once it is built, and under BDF2 the previous level once there is one.
function flowSchemeState(cache::PISOCache, grid)
  cache.fluxMesh === grid.mesh || return SchemeState()
  cache.previousMesh === grid.mesh || return SchemeState(faces = (flux = cache.flux,))
  faces = (flux = cache.flux, previousFlux = cache.previousFlux,
           previousVelocityFlux = cache.previousVelocityFlux)
  cells = (previousVelocity = cache.previousVelocity,)
  isempty(cache.previousSource) || (cells = merge(cells, (previousSource = cache.previousSource,)))
  isempty(cache.previousScalars) ||
    (cells = merge(cells, (previousScalars = cache.previousScalars,)))
  isempty(cache.previousScalarSource) ||
    (cells = merge(cells, (previousScalarSource = cache.previousScalarSource,)))
  isempty(cache.previousBuoyancy) ||
    (faces = merge(faces, (previousBuoyancy = cache.previousBuoyancy,)))
  isempty(cache.previousEddyViscosity) ||
    (faces = merge(faces, (previousEddyViscosity = cache.previousEddyViscosity,)))
  faces = merge(faces, outletState(cache, grid, :previousOutletValues, "previousOutlet"))
  return SchemeState(faces = faces, cells = cells,
                     numbers = (previousStep = cache.previousStep,))
end

# The convective outlets' face values as face arrays, a variable each, under
# BDF2 the previous level's too; none before a step has made them.
function schemeState(cache::PISOCache, grid)
  state = flowSchemeState(cache, grid)
  outletCurrent(cache, grid) || return state
  return SchemeState(faces = merge(state.faces, outletState(cache, grid, :outletValues, "outlet")),
                     cells = state.cells, numbers = state.numbers)
end

function outletState(cache, grid, field, prefix)
  outletCurrent(cache, grid) || return NamedTuple()
  values = getfield(cache, field)
  isempty(values) && return NamedTuple()
  field === :previousOutletValues && cache.previousMesh !== grid.mesh && return NamedTuple()
  names = Tuple(Symbol(prefix, k) for k = 1 : size(values, 2))
  return NamedTuple{names}(Tuple(view(values, :, k) for k = 1 : size(values, 2)))
end

outletCurrent(cache, grid) =
  cache.outletMesh === grid.mesh && cache.outletRevision == boundaryRevision(grid)

# A regrid's new mesh: the operators, and the flux built from the remapped
# velocity as the next step would build it, so that the cache describes the
# grid it is handed back with. The previous level belongs to the old mesh, so
# the next step is backward Euler's.
function remapSchemeState!(cache::PISOCache, data, grid, run)
  buildPISOOperators!(cache, run.scheme, run.problem, grid, run.exec)
  buildFlux!(cache, run.scheme, data, grid, run.problem, run.exec)
  cache.outletMesh = nothing
  return
end

# What a restart read, into the arrays already there where they have its size.
# Without a flux the next step builds one from the velocity, and without a
# previous level it is a step of backward Euler.
function restoreSchemeState!(cache::PISOCache, grid, exec, state::SchemeState)
  cache.fluxMesh     = nothing
  cache.previousMesh = nothing
  cache.outletMesh   = nothing
  if haskey(state.faces, :outlet1)
    restoreOutletValues!(cache, grid, exec, state, :outletValues, "outlet")
    cache.outletMesh, cache.outletRevision = grid.mesh, boundaryRevision(grid)
  end
  haskey(state.faces, :flux) || return
  cache.flux     = restoredArray(cache.flux, state.faces.flux, exec)
  cache.fluxMesh = grid.mesh
  haskey(state.faces, :previousFlux) || return
  cache.previousFlux = restoredArray(cache.previousFlux, state.faces.previousFlux, exec)
  cache.previousVelocityFlux =
    restoredArray(cache.previousVelocityFlux, state.faces.previousVelocityFlux, exec)
  cache.previousVelocity =
    restoredArray(cache.previousVelocity, state.cells.previousVelocity, exec)
  haskey(state.cells, :previousSource) &&
    (cache.previousSource = restoredArray(cache.previousSource, state.cells.previousSource,
                                          exec))
  haskey(state.cells, :previousScalars) &&
    (cache.previousScalars = restoredArray(cache.previousScalars, state.cells.previousScalars,
                                           exec))
  haskey(state.cells, :previousScalarSource) &&
    (cache.previousScalarSource = restoredArray(cache.previousScalarSource,
                                                state.cells.previousScalarSource, exec))
  haskey(state.faces, :previousBuoyancy) &&
    (cache.previousBuoyancy = restoredArray(cache.previousBuoyancy,
                                            state.faces.previousBuoyancy, exec))
  haskey(state.faces, :previousEddyViscosity) &&
    (cache.previousEddyViscosity = restoredArray(cache.previousEddyViscosity,
                                                 state.faces.previousEddyViscosity, exec))
  cache.previousStep = state.numbers.previousStep
  cache.previousMesh = grid.mesh
  restoreOutletValues!(cache, grid, exec, state, :previousOutletValues, "previousOutlet")
  return
end

# The convective outlets' face values a restart holds, a face array a variable.
function restoreOutletValues!(cache, grid, exec, state, field, prefix)
  haskey(state.faces, Symbol(prefix, 1)) || return
  n = count(k -> startswith(String(k), prefix) &&
                 all(isdigit, String(k)[length(prefix)+1:end]), keys(state.faces))
  values = reduce(hcat, [collect(state.faces[Symbol(prefix, k)]) for k = 1:n])
  setfield!(cache, field, restoredArray(getfield(cache, field), values, exec))
  return
end

restoredArray(current, values, exec) =
  size(current) == size(values) ? copyto!(current, values) : deviceStore(exec, copy(values))

solverIterations(cache::PISOCache) = solverIterations(cache.pressure)

init(scheme::PISO, problem, grid, exec) =
  error("PISO runs incompressible flow: a Problem of IncompressibleNavierStokes and ",
        "PressureVelocityFV, not ", typeof(problem), ".")

function init(scheme::PISO,
              problem::Problem{<:IncompressibleNavierStokes{D,NS},<:PressureVelocityFV},
              grid, exec) where {D,NS}
  T  = typeof(problem.physics.density)
  VI = typeof(deviceStore(exec, Int64[]))
  VF = typeof(deviceStore(exec, T[]))
  EX, G, M = typeof(exec), typeof(grid), typeof(grid.mesh)
  WF = typeof(deviceStore(exec, Float64[]))
  VB = typeof(deviceStore(exec, Bool[]))
  GM = diffusivityStorage(perFaceDiffusivity(subgridModel(problem.physics), grid), VF)
  SK = sinkStorage(subgridModel(problem.physics), VF)
  OL = hasConvectiveOutlet(grid) ? VF : Nothing
  MO = ConvectionDiffusionOperator{EX,G,M,VI,VF,VF,typeof(problem.space.convection.form),WF,GM,
                                   Float64,Nothing,typeof(matrixFaceValue(problem.space.convection)),OL}
  SO = ConvectionDiffusionOperator{EX,G,M,VI,VF,VF,
                                   typeof(problem.space.scalarConvection.form),WF,GM,Float64,SK,
                                   typeof(matrixFaceValue(problem.space.scalarConvection)),OL}
  PO = PressureOperator{EX,G,M,VI,VF,VB,VF,WF,typeof(problem.space.faceGradient)}
  CM = typeof(deviceStore(exec, zeros(T, 0, 0)))
  ms, ps = scheme.momentumSolver, scheme.pressureSolver
  MC = typeof(init(ms))
  noFaces() = deviceStore(exec, T[])
  noCells() = deviceStore(exec, zeros(T, 0, 0))
  return PISOCache{typeof(ms), typeof(ps), MO, SO, PO, MC, typeof(init(ps)), VF, CM}(
           ms, ps, MO[], Int64[], nothing, MC[init(ms) for _ = 1:D], init(ps),
           noFaces(), noFaces(), noFaces(), nothing, nothing, -1,
           noFaces(), noCells(), noFaces(), noFaces(), noCells(), 0.0, nothing, nothing,
           SO[], MC[init(ms) for _ = 1:NS], noCells(), noCells(), noFaces(),
           noFaces(), VF[], noFaces(), nothing, noFaces(), noCells(), noCells(), nothing, -1,
           nothing)
end

# What an operator's diffusivity is: one number, or with a subgrid model or a
# modelled wall one per face; and its sink, none, or with a subgrid model that
# carries scalars of its own one per cell, which only those scalars' operators
# write.
perFaceDiffusivity(::NoSubgrid, grid) = hasModelledWall(grid)
perFaceDiffusivity(::SubgridModel, grid) = true
diffusivityStorage(perFace::Bool, VF) = perFace ? VF : Float64
sinkStorage(sgs::SubgridModel, VF) = nModelScalars(sgs) > 0 ? VF : Nothing

fits(cache::PISOCache, scheme::PISO, problem, grid, exec) =
  cache.momentumSolver === scheme.momentumSolver &&
  cache.pressureSolver === scheme.pressureSolver

checkProblem(problem::Problem{<:Any,<:PressureVelocityFV}, scheme::MarchingScheme) =
  error("A PressureVelocityFV problem runs under PISO or PIMPLE, not ", nameof(typeof(scheme)), ".")

checkProblem(problem::Problem{<:IncompressibleNavierStokes,<:PressureVelocityFV},
             scheme::PISO) =
  checkBuoyancyCorrection(problem.physics.buoyancy, problem.space.velocityCorrection)

checkBuoyancyCorrection(buoyancy, correction) = nothing
checkBuoyancyCorrection(::BuoyancyModel, ::CellGradient) =
  error("A buoyancy force is balanced by the pressure face by face, which the cell ",
        "velocity keeps only if it takes its correction from the faces: give the space ",
        "velocityCorrection = FaceReconstruction() or SymmetryPreserving(). With the ",
        "pressure's cell gradient a stratified fluid at rest moves beside the walls.")
checkBuoyancyCorrection(::NoBuoyancy, ::CellGradient) = nothing

function advance!(scheme::PISO, data, grid,
                  problem::Problem{<:IncompressibleNavierStokes,<:PressureVelocityFV},
                  exec, dt, time)
  cache = schemeCache!(data.cache, scheme, problem, grid, exec)
  buildPISOOperators!(cache, scheme, problem, grid, exec)
  cache.fluxMesh === grid.mesh || buildFlux!(cache, scheme, data, grid, problem, exec)
  pisoStep!(cache, scheme, data, grid, problem, exec, Float64(dt), time)
  return
end

# The operators of this mesh and these conditions: one convection-diffusion
# operator per velocity component, components whose boundary rows agree solving
# with one operator and one solver cache, and the pressure equation's.
function buildPISOOperators!(cache::PISOCache, scheme, problem, grid, exec)
  cache.mesh === grid.mesh && cache.bcRevision == boundaryRevision(grid) && return
  physics = problem.physics
  D       = grid.dim
  T       = typeof(physics.density)
  nf      = nComputedFaces(grid)
  length(cache.flux) == nf || (cache.flux = deviceStore(exec, zeros(T, nf)))
  cache.coef = deviceStore(exec, ones(T, nf))

  fg  = problem.space.faceGradient
  sgs = subgridModel(physics)
  outlet = outletStorage!(cache, grid, exec, T, nf)
  perFace = fieldtype(eltype(cache.momentum), :gamma) !== Float64
  perFace || !hasModelledWall(grid) ||
    error("A NoSlipWall with a wall model was attached after this run was made: its operators ",
          "hold one viscosity. Attach it before init.")
  cache.viscosity     = faceDiffusivities(perFace, exec, T, nf, physics.viscosity)
  cache.diffusivities = [faceDiffusivities(perFace, exec, T, nf, physics.density * physics.diffusivity[j])
                         for j = 1:length(physics.diffusivity)]
  cache.momentum = [ConvectionDiffusionOperator(physics, exec, grid, k;
                                                rho = physics.density,
                                                gamma = operatorDiffusivity(perFace, cache.viscosity,
                                                                            physics.viscosity),
                                                sigma = 1.0, flux = cache.flux,
                                                form = problem.space.convection.form,
                                                faceValue = matrixFaceValue(problem.space.convection),
                                                faceGradient = fg, outlet = outlet)
                    for k = 1:D]
  cache.shares = [findfirst(j -> sameGhostRows(cache.momentum[j].ghost,
                                               cache.momentum[k].ghost), 1:k) for k = 1:D]
  cache.pressure = PressureOperator(physics, exec, grid, D + 1; coef = cache.coef,
                                    pressureReference = scheme.pressureReference,
                                    faceGradient = fg)
  cache.freeOutlet = freeOutlet(cache, grid, exec, T)
  noSink = scalarSink(sgs, exec, T, grid.nCells)
  cache.scalars = [ConvectionDiffusionOperator(physics, exec, grid, D + 1 + j;
                                               rho = physics.density,
                                               gamma = operatorDiffusivity(
                                                         perFace, cache.diffusivities[j],
                                                         physics.density * physics.diffusivity[j]),
                                               sigma = 1.0, flux = cache.flux,
                                               form = problem.space.scalarConvection.form,
                                               faceValue = matrixFaceValue(problem.space.scalarConvection),
                                               faceGradient = fg, outlet = outlet,
                                               sink = j > nPassive(physics) ?
                                                      scalarSink(sgs, exec, T, grid.nCells) : noSink)
                   for j = 1:length(physics.diffusivity)]
  cache.faceWeight = deviceStore(exec, T.(conditionFaceWeights(physics, grid)))
  rows = slipWallRows(grid, exec)
  cache.slipRows = isempty(rows.ghost) ? nothing : rows
  cache.mesh, cache.bcRevision = grid.mesh, boundaryRevision(grid)
  return
end

# With a subgrid model or a modelled wall a diffusivity is one per face, which
# each step writes where they act; without either it is the number.
faceDiffusivities(perFace::Bool, exec, ::Type{T}, nf, gamma) where {T} =
  deviceStore(exec, perFace ? fill(convert(T, gamma), nf) : T[])
operatorDiffusivity(perFace::Bool, faces, gamma) = perFace ? faces : gamma
scalarSink(sgs::SubgridModel, exec, ::Type{T}, nc) where {T} =
  nModelScalars(sgs) > 0 ? deviceStore(exec, zeros(T, nc)) : nothing

sameGhostRows(a::GhostRowBlock, b::GhostRowBlock) =
  a.list.cell == b.list.cell && a.list.first == b.list.first &&
  a.list.src == b.list.src && a.list.a == b.list.a

# The face flux of a new mesh's velocity: interpolated, then projected so that
# it leaves no cell anything. The projection solves the pressure equation's
# homogeneous system with a unit coefficient and corrects the flux, not the
# velocity, which is the state as given; a wide solver's system is the
# corrected one, and so is the flux it corrects.
function buildFlux!(cache::PISOCache, scheme, data, grid, problem, exec)
  physics = problem.physics
  ws      = data.ws
  velocityFlux!(cache.flux, grid, data.U, physics, exec)
  free = cache.freeOutlet
  if free !== nothing
    freeOutletFromFlux!(free, cache.flux, exec)
    balanceOutflow!(free, cache.flux, grid, exec)
    imposeFreeOutletFlux!(cache.flux, free, exec)
  end

  fill!(cache.coef, one(eltype(cache.coef)))
  reweight!(cache.pressure, cache.coef)
  invalidate!(cache.pressureCache)

  m   = mark!(ws)
  b   = alloc!(ws, grid.nCells)
  psi = alloc!(ws, grid.nCells, 1)
  fill!(psi, zero(eltype(psi)))
  pressureRhs!(b, cache.pressure, grid, cache.flux, true, exec)
  solve!(view(psi, :, 1), scheme.pressureSolver, cache.pressureCache, cache.pressure, b, ws)
  exchangeHalo!(grid, psi, ws, exec)
  phiP = cache.flux
  if assemblesWideSystem(scheme.pressureSolver)
    phiP = pressureFlux!(alloc!(ws, nComputedFaces(grid)), cache.flux,
                         problem.space.faceGradient, grid, cache.coef,
                         alloc!(ws, grid.nCells, grid.dim), psi, 1, exec)
  end
  correctFlux!(cache.flux, phiP, grid, cache.pressure, psi, 1, physics, exec)
  free === nothing || imposeFreeOutletFlux!(cache.flux, free, exec)
  release!(ws, m)

  cache.fluxMesh = grid.mesh
  return
end

function pisoStep!(cache::PISOCache, scheme::PISO, data, grid::Grid{D}, problem, exec,
                   dt::Float64, time) where {D}
  physics = problem.physics
  fg      = problem.space.faceGradient
  U, V, ws = data.U, data.V, data.ws
  T       = eltype(U)
  nc, nf  = grid.nCells, nComputedFaces(grid)
  ip      = D + 1
  rhoDt   = Float64(physics.density) / dt
  w       = extrapolationRatio(scheme.timeDerivative, cache, grid, dt)
  wide    = assemblesWideSystem(scheme.pressureSolver)

  m    = mark!(ws)
  U0   = alloc!(ws, nc, D)
  G    = alloc!(ws, nc, D)
  HA   = alloc!(ws, nc, D + 1)
  b    = alloc!(ws, nc)
  y    = alloc!(ws, nc)
  phiH = alloc!(ws, nf)
  phiC = alloc!(ws, nf)
  phi  = alloc!(ws, nf)
  phiF = alloc!(ws, nf)
  vf   = alloc!(ws, nf)
  Gp   = alloc!(ws, nc, D)
  copyto!(U0, view(U, :, 1:D))
  interpolatedFlux!(vf, grid, U0, exec)

  # A subgrid model's eddy viscosity from the step's start, and the explicit
  # part of the momentum equation, and of the passive scalars'.
  sgs   = subgridModel(physics)
  eddy  = subgridFields!(sgs, problem, grid, U, ws, exec)
  E_f0  = eddyFace(eddy)
  S0 = hasMomentumSource(problem.space, sgs) ?
       momentumSource!(alloc!(ws, nc, D), problem.space, grid, U, cache.flux, physics, eddy, ws,
                       exec) : nothing
  NS = length(cache.scalars)
  SZ0 = NS > 0 && hasScalarSource(problem.space, sgs) ?
        scalarSource!(alloc!(ws, nc, NS), problem.space, grid, U, cache.flux, physics,
                      scalarShare(E_f0, physics, T), ws, exec) : nothing
  SZ0 === nothing || modelScalarSource!(sgs, SZ0, eddy, physics, grid, U, exec)

  # A body force's face flux from the step's start.
  qF0 = hasBuoyancy(physics.buoyancy) ?
        buoyancyFaceFlux!(alloc!(ws, nf), physics.buoyancy, problem.space, cache.pressure,
                          grid, U, physics.density, ws, exec) : nothing

  # The time derivative's levels: the step's start alone, or with the level
  # before it, and then the convecting flux, the explicit source and the eddy
  # viscosity extrapolated to the new level, the last no lower than zero.
  if w === nothing
    sigma, convecting, S, qF, E_f = rhoDt, cache.flux, S0, qF0, E_f0
    old = OldLevel(convert(T, rhoDt), U0, cache.flux, vf)
  else
    sigma = (1 + 2w) / (1 + w) * rhoDt
    length(cache.convecting) == nf || (cache.convecting = deviceStore(exec, zeros(T, nf)))
    convecting = extrapolate!(cache.convecting, cache.flux, cache.previousFlux, w, exec)
    S = S0 === nothing ? nothing :
        extrapolate!(alloc!(ws, nc, D), S0, cache.previousSource, w, exec)
    qF = qF0 === nothing ? nothing :
         extrapolate!(alloc!(ws, nf), qF0, cache.previousBuoyancy, w, exec)
    E_f = E_f0 === nothing ? nothing :
          extrapolateEddyViscosity!(alloc!(ws, nf), E_f0, cache.previousEddyViscosity, w, exec)
    old = OldLevels(convert(T, (1 + w) * rhoDt), U0, cache.flux, vf,
                    convert(T, w^2 / (1 + w) * rhoDt), cache.previousVelocity,
                    cache.previousFlux, cache.previousVelocityFlux)
  end

  # A body force at the new level, being the same at every level, where the cell
  # velocity's correction reads it.
  vc = problem.space.velocityCorrection
  S  = withBodyForce(S, physics.force, vc, grid, ws, exec)
  qF = withForceFaceFlux(qF, physics.force, vc, grid, ws, exec)

  # A convective outlet's weights for this step, which its faces' operators
  # read, from its faces' values at the step's start.
  outlet  = cache.outlet
  pOutlet = outlet === nothing ? nothing :
            startOutlet!(cache, w, convecting, grid, U, dt, ws, exec)
  previousOutlet = w === nothing ? cache.outletValues : cache.previousOutletValues

  # The momentum operators convect with that flux, each component's, since a
  # component solving with another's operator still takes its time term and
  # boundary constants from its own, and diffuse with that eddy viscosity; the
  # pressure operator's coefficient follows from their diagonal below.
  faceDiffusivity!(cache.viscosity, physics.viscosity, E_f, one(T), exec)
  modelledWallViscosity!(cache.viscosity, physics, grid, U, exec)
  for k = 1:D
    reweight!(cache.momentum[k], sigma, convecting)
    invalidate!(cache.momentumCaches[k])
  end
  invalidate!(cache.pressureCache)

  # The outlet's constants in its cells' rows, each component's from its faces'
  # values, on the explicit source the predictor and 'HbyA' read.
  if outlet !== nothing
    S = outletSourceCopy(S, nc, D, ws)
    for k = 1:D
      addOutletSource!(S, k, cache.momentum[1], pOutlet, cache.outletValues, previousOutlet, k,
                       grid, exec)
    end
  end

  # The predictor: each component solved with the pressure gradient of the
  # step's start, less the body force.
  predictorGradient!(G, problem.space.velocityCorrection, problem.space, grid, U, ip, qF,
                     cache.pressure, physics, ws, exec)
  if scheme.momentumPredictor
    for k = 1:D
      s = cache.shares[k]
      momentumRhs!(b, ghostConstants(cache, k, U, grid, physics, ws, exec), old, G, S, k, grid, exec)
      solve!(view(U, :, k), scheme.momentumSolver, cache.momentumCaches[s],
             cache.momentum[s], b, ws)
    end
    updateState!(grid, U, V, time, physics, ws, exec)
  end

  momentumCoupling!(HA, cache.momentum[1], cache.faceWeight, grid, exec)
  for corr = 1:scheme.correctors
    for k = 1:D
      op = cache.momentum[cache.shares[k]]
      applyOperator!(y, view(U, :, k), op, ws)
      momentumHbyA!(HA, k, y, U, old, S, op, grid, exec)
    end
    exchangeHalo!(grid, HA, ws, exec)

    # The coefficient is the momentum diagonal's inverse, which a step fixes.
    if corr == 1
      faceCoefficient!(cache.coef, grid, HA, ip, exec)
      reweight!(cache.pressure, cache.coef)
    end

    # Each pass solves with the non-orthogonal correction of the pressure before
    # it, and the flux is corrected with the last pass's. A wide solver carries
    # the correction in its matrix and solves once, and the flux takes the
    # correction of the pressure it found. A body force's flux joins the
    # predicted one.
    vc = problem.space.velocityCorrection
    predictedFlux!(phiH, grid, HA, transientLevels(vc, old), cache.coef, physics, exec,
                   fluxWeight(vc))
    free = cache.freeOutlet
    if free !== nothing
      freeOutletFlux!(free, outlet, cache.outletValues, previousOutlet, cache.outletWeight,
                      pOutlet, U, convecting, grid, exec)
      balanceOutflow!(free, phiH, grid, exec)
      imposeFreeOutletFlux!(phiH, free, exec)
    end
    phiB = withForceFlux(phiF, phiH, qF, cache.coef, grid, physics, exec)
    free === nothing || imposeFreeOutletFlux!(phiB, free, exec)
    phiP = phiB
    for pass = 1:nonOrthogonalPasses(fg, scheme)
      wide || (phiP = pressureFlux!(phiC, phiB, fg, grid, cache.coef, Gp, U, ip, exec))
      pressureRhs!(b, cache.pressure, grid, phiP, false, exec)
      solve!(view(U, :, ip), scheme.pressureSolver, cache.pressureCache, cache.pressure, b, ws)
      updateState!(grid, U, V, time, physics, ws, exec)
    end
    wide && (phiP = pressureFlux!(phiC, phiB, fg, grid, cache.coef, Gp, U, ip, exec))

    correctFlux!(phi, phiP, grid, cache.pressure, U, ip, physics, exec)
    free === nothing || imposeFreeOutletFlux!(phi, free, exec)
    correctCellVelocity!(problem.space.velocityCorrection, U, HA, G, phi, phiH, cache.coef,
                         cache.pressure, problem.space, grid, ip, ws, exec)
    updateState!(grid, U, V, time, physics, ws, exec)
  end

  # The outlet's faces' values at the new level, the velocity's now.
  newOutlet = nothing
  if outlet !== nothing
    newOutlet = alloc!(ws, size(cache.outletValues)...)
    copyto!(newOutlet, cache.outletValues)
    outletValuesAfter!(newOutlet, cache.outletValues, previousOutlet, cache.outletWeight, pOutlet,
                       outlet, U, 1, 1, D, exec)
  end

  keepPreviousLevel!(scheme.timeDerivative, cache, grid, U0, vf, S0, qF0, E_f0, dt, exec)
  copyto!(cache.flux, phi)
  NS > 0 && scalarStep!(cache, scheme, data, grid, problem, exec, dt, time, w, SZ0, E_f,
                        modelCoefficients(eddy), pOutlet, previousOutlet, newOutlet)
  outlet === nothing || keepOutletValues!(scheme.timeDerivative, cache, newOutlet, exec)
  release!(ws, m)
  return
end

# A uniform force where the cell velocity's correction reads it, in an array of
# its own, the step's start's source and face flux being the previous level's.
# Under the cell gradient it joins the explicit source, so 'HbyA' holds it and
# 'u = HbyA - rAU grad p' is at rest when the pressure's gradient balances it;
# under a correction from the faces it is a face flux, 'A f.n', beside a
# buoyancy model's, which the pressure balances face by face, a wall's face
# included, as it balances the buoyancy's.
const FaceCorrection = Union{FaceReconstruction,SymmetryPreserving}

withBodyForce(S, ::NoForce, vc, hostGrid, ws, exec) = S
withBodyForce(S, ::UniformForce, ::FaceCorrection, hostGrid, ws, exec) = S

function withBodyForce(S, force::UniformForce, ::CellGradient, hostGrid::Grid{D}, ws,
                       exec) where {D}
  out = alloc!(ws, hostGrid.nCells, D)
  f   = convert(SmallVec{D,eltype(out)}, force.force)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    for k = 1 : D
      out[c, k] = withSource(S, pick(f, k), c, k)
    end
  end
  return out
end

withForceFaceFlux(qF, ::NoForce, vc, hostGrid, ws, exec) = qF
withForceFaceFlux(qF, ::UniformForce, ::CellGradient, hostGrid, ws, exec) = qF

function withForceFaceFlux(qF, force::UniformForce, ::FaceCorrection, hostGrid::Grid{D}, ws,
                           exec) where {D}
  nf   = nComputedFaces(hostGrid)
  out  = alloc!(ws, nf)
  f    = convert(SmallVec{D,eltype(out)}, force.force)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:nf) do fc
    flux    = dot(f, convert(typeof(f), faceNormal(grid, fc))) * convert(eltype(f), faceArea(grid, fc))
    out[fc] = withFaceFlux(qF, flux, fc)
  end
  return out
end

@inline withFaceFlux(::Nothing, x, f) = x
@inline withFaceFlux(qF, x, f) = qF[f] + x

# A scalar's share of the eddy viscosity: over its turbulent number.
scalarShare(::Nothing, physics, ::Type{T}) where {T} = nothing
scalarShare(E_f, physics, ::Type{T}) where {T} =
  EddyShare(E_f, inFloatType(T, turbulentNumbers(physics)), nothing)

# A face diffusivity with the eddy viscosity's share, 'gamma + E_f / number', on
# every computed face; nothing to write without a subgrid model.
faceDiffusivity!(faces, gamma, ::Nothing, number, exec) = nothing

function faceDiffusivity!(faces, gamma, E_f, number, exec)
  g = convert(eltype(faces), gamma)
  forEachCell(exec, eachindex(faces)) do f
    faces[f] = g + E_f[f] / number
  end
  return faces
end

# The coefficients a step's subgrid fields hold for its scalars' sink.
modelCoefficients(::Nothing) = nothing
modelCoefficients(fields) = fields.coefficients

# The eddy viscosity extrapolated to the new level, '(1 + w) E0 - w E00', no
# lower than zero: where it has fallen to nothing it stays there.
function extrapolateEddyViscosity!(out, E0, E00, w, exec)
  T = eltype(out)
  p, q, z = convert(T, 1 + w), convert(T, w), zero(T)
  forEachCell(exec, eachindex(out)) do f
    out[f] = max(p * E0[f] - q * E00[f], z)
  end
  return out
end

# The passive scalars, once the corrections are done: each convected by the
# step's final flux, which they left divergence-free, and solved with the
# momentum solver. Their time derivative is the momentum's, and so is their
# explicit part, the step's start's, extrapolated under BDF2. A subgrid model's
# own scalars are solved alike, with their sink on the diagonal from the level
# the step extrapolates to, and then bounded.
function scalarStep!(cache::PISOCache, scheme::PISO, data, grid::Grid{D}, problem, exec,
                     dt::Float64, time, w, SZ0, E_f, C, pOutlet, previousOutlet,
                     newOutlet) where {D}
  physics  = problem.physics
  U, V, ws = data.U, data.V, data.ws
  T     = eltype(U)
  nc    = grid.nCells
  NS    = length(cache.scalars)
  rhoDt = Float64(physics.density) / dt

  m  = mark!(ws)
  Z0 = alloc!(ws, nc, NS)
  b  = alloc!(ws, nc)
  copyto!(Z0, view(U, :, D + 2 : D + 1 + NS))
  if w === nothing
    sigma, S = rhoDt, SZ0
    old = OldLevel(convert(T, rhoDt), Z0, nothing, nothing)
  else
    sigma = (1 + 2w) / (1 + w) * rhoDt
    S = SZ0 === nothing ? nothing :
        extrapolate!(alloc!(ws, nc, NS), SZ0, cache.previousScalarSource, w, exec)
    old = OldLevels(convert(T, (1 + w) * rhoDt), Z0, nothing, nothing,
                    convert(T, w^2 / (1 + w) * rhoDt), cache.previousScalars, nothing, nothing)
  end

  numbers = turbulentNumbers(physics)
  sgs     = subgridModel(physics)
  outlet  = cache.outlet
  outlet === nothing || (S = outletSourceCopy(S, nc, NS, ws))
  for j = 1:NS
    op = cache.scalars[j]
    faceDiffusivity!(cache.diffusivities[j], physics.density * physics.diffusivity[j], E_f,
                     convert(T, numbers[j]), exec)
    modelledWallDiffusivity!(cache.diffusivities[j], physics, j, grid, U, exec)
    j > nPassive(physics) &&
      modelScalarSink!(sgs, op.sink, physics, grid, Z0, w === nothing ? nothing : cache.previousScalars,
                       w, j, C, exec)
    reweight!(op, sigma, cache.flux)
    invalidate!(cache.scalarCaches[j])
    outlet === nothing ||
      addOutletSource!(S, j, op, pOutlet, cache.outletValues, previousOutlet, D + j, grid, exec)
    scalarRhs!(b, op.rhs, old, S, j, grid, exec)
    solve!(view(U, :, D + 1 + j), scheme.momentumSolver, cache.scalarCaches[j], op, b, ws)
    outlet === nothing ||
      outletValuesAfter!(newOutlet, cache.outletValues, previousOutlet, cache.outletWeight, pOutlet,
                         outlet, U, D + j, D + 1 + j, 1, exec)
  end
  checkFailure(grid, modelConstraint!(sgs, physics, U, ownedMask(grid, exec), exec),
               "the subgrid model's bounds")
  updateState!(grid, U, V, time, physics, ws, exec)

  keepPreviousScalars!(scheme.timeDerivative, cache, Z0, SZ0, exec)
  release!(ws, m)
  return
end

# --- The convective outlet. ----------------------------------------------
# Its relation for variable phi at a face, 'phi_g = a phi_c + b', holds the
# face's value 'phi_f = (phi_c + phi_g) / 2' to 'd(phi_f)/dt + U_c (phi_g -
# phi_c)/h = 0' in the step's own time derivative, 'h' the face's distance to
# its ghost. Its coefficient changes with the step, so the operators' ghost
# rows are a zero gradient's and the rest is the cell's row: 'q' times the
# face's coefficient on the cell, 'q = a0 / (alpha + a0/2)', and a constant
# from the faces' values 'phi0' at the step's start and 'phi00' before it,
# 'q phi0 + p (phi0 - phi00)', 'p = a2 / (alpha + a0/2)', 'alpha = U_c dt / h' and
# 'a0', 'a2' the time derivative's weights of the new level and of the level
# before the start. Written as differences, a uniform field gives the cell's
# row nothing.

# A convective outlet's faces on the rows the operators hold: each face, its
# interior cell, the distance across it to its ghost and its condition's speed,
# NaN where it takes each face's own.
struct OutletFaces{VI,WF}
  face  :: VI
  cell  :: VI
  dx    :: WF
  speed :: WF
end

hasConvectiveOutlet(grid) =
  any(g -> g.boundaryCondition isa ConvectiveOutlet, values(grid.boundaryGroup))

function outletFaces(hostGrid, exec)
  faces, cells, dxs, speeds = Int64[], Int64[], Float64[], Float64[]
  for group in values(hostGrid.boundaryGroup)
    bd = group.boundaryCondition
    bd isa ConvectiveOutlet || continue
    for ib = 1 : group.nf
      c, g = group.bcell[ib], group.gcell[ib]
      (isOwned(hostGrid, c) && !ghostArrivesByExchange(hostGrid, g)) || continue
      push!(faces, group.bface[ib]); push!(cells, c); push!(dxs, group.dx[ib])
      push!(speeds, bd.speed === nothing ? NaN : bd.speed)
    end
  end
  st(A) = deviceStore(exec, A)
  return OutletFaces(st(faces), st(cells), st(dxs), st(speeds))
end

# The operators' outlet weights for these conditions: an array of the faces where
# the grid has a convective outlet, and nothing where it has none. The cache's
# operator type says which, decided when the run was made.
function outletStorage!(cache, grid, exec, ::Type{T}, nf) where {T}
  wants = fieldtype(eltype(cache.momentum), :outlet) !== Nothing
  if hasConvectiveOutlet(grid)
    wants || error("A ConvectiveOutlet was attached after this run was made: its operators ",
                   "carry no outlet. Attach it before init.")
    cache.outlet = outletFaces(grid, exec)
  else
    cache.outlet = nothing
  end
  wants || return nothing
  cache.outletWeight = deviceStore(exec, zeros(T, nf))
  return cache.outletWeight
end

# The step's outlet weights 'q' on the operators' array and 'p' in the arena,
# returned, from the faces' values at the start, which a first step, a new
# mesh or new conditions take from the cells beside the faces.
function startOutlet!(cache, w, flux, hostGrid::Grid{D}, U, dt, ws, exec) where {D}
  T  = eltype(U)
  nf = nComputedFaces(hostGrid)
  nv = D + length(cache.scalars)
  if !outletCurrent(cache, hostGrid)
    size(cache.outletValues) == (nf, nv) ||
      (cache.outletValues = deviceStore(exec, zeros(T, nf, nv)))
    initialOutletValues!(cache.outletValues, cache.outlet, U, D, exec)
    cache.outletMesh, cache.outletRevision = hostGrid.mesh, boundaryRevision(hostGrid)
    if w !== nothing
      size(cache.previousOutletValues) == (nf, nv) ||
        (cache.previousOutletValues = deviceStore(exec, zeros(T, nf, nv)))
      copyto!(cache.previousOutletValues, cache.outletValues)
    end
  end
  p = alloc!(ws, nf)
  fill!(p, zero(T))
  outletWeights!(cache.outletWeight, p, cache.outlet, w, flux, dt, hostGrid, exec)
  return p
end

# Each face's value from its cell, a zero gradient: the velocity and then the
# scalars, U's columns past the pressure.
function initialOutletValues!(values, outlet::OutletFaces, U, D, exec)
  faces, cells = outlet.face, outlet.cell
  nv = size(values, 2)
  forEachCell(exec, eachindex(faces)) do i
    f, c = faces[i], cells[i]
    for k = 1 : nv
      values[f, k] = U[c, k <= D ? k : k + 1]
    end
  end
  return values
end

# --- A free outlet. ---------------------------------------------------------
# An outlet that leaves its pressure free has a zero gradient there, so the
# pressure corrects nothing across its faces and their flux is imposed: each
# face's convected velocity at the new level, through the face, or where its
# convective speed is zero, the flow entering or at rest, the cell's beside it,
# as a zero gradient's, so the face follows the flow inside. Where no condition
# fixes the pressure's level the outflow is scaled so that it balances what
# every other condition's faces let through, and where nothing leaves, as from
# rest, that is spread over the faces by area. The balance is a sum over faces
# on several ranks, so it is taken in the order of the faces' keys, the
# restart's, and is the same on any rank count.

# The free outlets' faces beside owned cells, each with its place in the
# outlet's list, and every other condition's face beside an owned cell but a
# periodic pair's; their keys and orientations, host lists the sum reads; and
# whether the outflow is balanced. 'flux' holds each free face's flux, 'outflow'
# the outflow of every listed face for the sum.
struct FreeOutlet{VI,VF,VS}
  place     :: VI
  face      :: VI
  others    :: VI
  sign      :: VS
  keys      :: Vector{NTuple{2,Int64}}
  nFree     :: Int64
  balance   :: Bool
  flux      :: VF
  outflow   :: VF
end

hasFreeOutlet(grid) =
  any(g -> g.boundaryCondition isa ConvectiveOutlet && !holdsPressure(g.boundaryCondition),
      values(grid.boundaryGroup))

# A collective, as the pressure operator it reads is: whether the level is
# pinned is every rank's question.
function freeOutlet(cache, hostGrid, exec, ::Type{T}) where {T}
  hasFreeOutlet(hostGrid) || return nothing
  outlet = cache.outlet
  hostFaces = Array(outlet.face)
  place, faces, others, signs = Int64[], Int64[], Int64[], Float64[]
  keys = NTuple{2,Int64}[]
  nf = nComputedFaces(hostGrid)
  listed = Dict{Int64,Int64}(f => i for (i, f) in enumerate(hostFaces))
  free(group) = group.boundaryCondition isa ConvectiveOutlet && !holdsPressure(group.boundaryCondition)
  for pass in (:free, :other), group in values(hostGrid.boundaryGroup)
    group.boundaryCondition isa Periodic && continue
    (pass === :free) == free(group) || continue
    for ib = 1 : group.nf
      f, c = group.bface[ib], group.bcell[ib]
      (f <= nf && isOwned(hostGrid, c) && !ghostArrivesByExchange(hostGrid, group.gcell[ib])) || continue
      key = _restartFaceKey(hostGrid, f)
      key === nothing && continue
      if pass === :free
        push!(place, listed[f]); push!(faces, f)
      else
        push!(others, f)
      end
      push!(keys, key[1])
      push!(signs, LCell(hostGrid, f) == c ? 1.0 : -1.0)
    end
  end
  balance = globalOr(hostGrid, cache.pressure.reference > 0)
  st(A) = deviceStore(exec, A)
  return FreeOutlet(st(place), st(faces), st(others), st(T.(signs)), keys, Int64(length(faces)),
                    balance, st(zeros(T, length(faces))), st(zeros(T, length(keys))))
end

# Each free face's flux from its convected velocity at the new level, the
# relation's face value for the velocity in U's first D columns, or the cell's
# where its convective speed is zero: its own, from the step's convecting flux,
# no longer leaving, or a stated zero.
function freeOutletFlux!(free::FreeOutlet, outlet::OutletFaces, values, previous, q, p, U,
                         convecting, hostGrid::Grid{D}, exec) where {D}
  grid  = gridView(hostGrid, exec)
  place, faces, cells, flux = free.place, free.face, outlet.cell, free.flux
  speeds, sign = outlet.speed, free.sign
  forEachCell(exec, eachindex(faces)) do i
    f, c = faces[i], cells[place[i]]
    s    = speeds[place[i]]
    still = isnan(s) ? sign[i] * convecting[f] <= zero(eltype(flux)) : s == 0
    w    = still ? zero(eltype(flux)) : one(eltype(flux))
    u = SmallVec(k -> U[c, k] + w * (q[f] * (values[f, k] - U[c, k]) +
                                     p[f] * (values[f, k] - previous[f, k])) / 2, Val(D))
    flux[i] = dot(u, convert(typeof(u), faceNormal(grid, f))) *
              convert(eltype(u), faceArea(grid, f))
  end
  return free
end

# ...or the flux already on the faces, as the first step's interpolation gives it.
function freeOutletFromFlux!(free::FreeOutlet, phi, exec)
  faces, flux = free.face, free.flux
  forEachCell(exec, eachindex(faces)) do i
    flux[i] = phi[faces[i]]
  end
  return free
end

# The free faces' flux scaled so that the outflow through them balances what
# the other conditions' faces let through in 'phi', where the level is pinned,
# or where none leaves, the balance spread over them by area: the sums in the
# order of the faces' keys over every rank, a free face's area beside its
# outflow and another face's outflow only where it has one. A collective.
function balanceOutflow!(free::FreeOutlet, phi, hostGrid, exec)
  free.balance || return free
  faces, others, sign, flux, out = free.face, free.others, free.sign, free.flux, free.outflow
  n    = free.nFree
  grid = gridView(hostGrid, exec)
  forEachCell(exec, eachindex(out)) do i
    out[i] = i <= n ? sign[i] * flux[i] : sign[i] * phi[others[i - n]]
  end
  host = Float64.(Array(out))
  area = [faceArea(gridView(hostGrid), f) for f in Array(faces)]
  packed = Float64[]
  for i in eachindex(host)
    i > n && host[i] == 0 && continue
    k = free.keys[i]
    push!(packed, reinterpret(Float64, k[1]), reinterpret(Float64, k[2]), host[i],
          i <= n ? area[i] : -1.0)
  end
  entries = Tuple{NTuple{2,Int64},Float64,Float64}[]
  for piece in gatherVaried(hostGrid, packed), j = 1 : 4 : length(piece)
    push!(entries, ((reinterpret(Int64, piece[j]), reinterpret(Int64, piece[j+1])),
                    piece[j+2], piece[j+3]))
  end
  sort!(entries; by = e -> e[1])
  outflow, inflow, total = 0.0, 0.0, 0.0
  for (_, value, a) in entries
    if a >= 0
      outflow += value
      total   += a
    else
      inflow  -= value
    end
  end
  T = eltype(flux)
  if outflow > 0
    scale = convert(T, inflow / outflow)
    forEachCell(exec, eachindex(faces)) do i
      flux[i] = flux[i] * scale
    end
  elseif total > 0
    spread = convert(T, (inflow - outflow) / total)
    forEachCell(exec, eachindex(faces)) do i
      flux[i] = flux[i] + sign[i] * spread * convert(typeof(spread), faceArea(grid, faces[i]))
    end
  end
  return free
end

# The free faces' flux written over 'phi'.
function imposeFreeOutletFlux!(phi, free::FreeOutlet, exec)
  faces, flux = free.face, free.flux
  forEachCell(exec, eachindex(faces)) do i
    phi[faces[i]] = flux[i]
  end
  return phi
end

# The time derivative's weights of the new level and of the level before the
# start: backward Euler's, or BDF2's for a step 'w' times the one before.
@inline levelWeights(::Nothing, ::Type{T}) where {T} = (one(T), zero(T))
@inline levelWeights(w, ::Type{T}) where {T} = (convert(T, (1 + 2w) / (1 + w)), convert(T, w^2 / (1 + w)))

function outletWeights!(q, p, outlet::OutletFaces, w, flux, dt, hostGrid, exec)
  a0, a2 = levelWeights(w, eltype(q))
  grid   = gridView(hostGrid, exec)
  faces, cells, dxs, speeds = outlet.face, outlet.cell, outlet.dx, outlet.speed
  h = convert(typeof(a0), dt)
  forEachCell(exec, eachindex(faces)) do i
    f, c  = faces[i], cells[i]
    s     = speeds[i]
    out   = LCell(grid, f) == c ? flux[f] : -flux[f]
    Uc    = isnan(s) ? max(out / convert(typeof(a0), faceArea(grid, f)), zero(a0)) :
                       convert(typeof(a0), s)
    alpha = Uc * h / convert(typeof(a0), dxs[i])
    d     = alpha + a0 / 2
    q[f]  = a0 / d
    p[f]  = a2 / d
  end
  return
end

# A copy of the explicit source 'S' for the outlet to add to, or zeros where
# there is none: the step's start's 'S' is kept as BDF2's previous level.
function outletSourceCopy(S, nc, n, ws)
  out = alloc!(ws, nc, n)
  S === nothing ? fill!(out, zero(eltype(out))) : copyto!(out, S)
  return out
end

# The outlet's constants in column 'col' of 'S', per unit volume of each owned
# cell, for column 'vcol' of the faces' values: '(a q phi0 + a p (phi0 - phi00)) /
# V' summed over the cell's outlet faces in the order its row sums them, 'a'
# each face's coefficient in 'op'.
function addOutletSource!(S, col, op, p, values, previous, vcol, hostGrid, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  q, flux, wts, fv = op.outlet, op.flux, op.weights, op.faceValue
  T = eltype(S)
  rho, gamma = convert(T, op.rho), loopDiffusivity(T, op.gamma)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    acc = zero(rho)
    for i = 1 : nCellFaces(grid, c)
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, fv)
      (conditionGhost(grid, nbr) && q[f] != 0) || continue
      v0   = values[f, vcol]
      acc += a * q[f] * v0 + a * p[f] * (v0 - previous[f, vcol])
    end
    S[c, col] += acc / convert(typeof(rho), cellVolume(grid, c))
  end
  return S
end

# The faces' values at the new level for 'n' columns from 'vcol', from U's
# columns from 'ucol': the mean of the cell and the ghost its relation gives,
# 'phi_c + (q (phi0 - phi_c) + p (phi0 - phi00)) / 2'.
function outletValuesAfter!(new, values, previous, q, p, outlet::OutletFaces, U, vcol, ucol, n,
                            exec)
  faces, cells = outlet.face, outlet.cell
  forEachCell(exec, eachindex(faces)) do i
    f, c = faces[i], cells[i]
    for j = 0 : n - 1
      v0 = values[f, vcol + j]
      x  = U[c, ucol + j]
      new[f, vcol + j] = x + (q[f] * (v0 - x) + p[f] * (v0 - previous[f, vcol + j])) / 2
    end
  end
  return new
end

# The step's end: the new values become the start's, and under BDF2 the start's
# the level before.
keepOutletValues!(::BackwardEuler, cache, newOutlet, exec) =
  (copyto!(cache.outletValues, newOutlet); nothing)

function keepOutletValues!(::BDF2, cache, newOutlet, exec)
  size(cache.previousOutletValues) == size(cache.outletValues) ||
    (cache.previousOutletValues = deviceStore(exec, similar(cache.outletValues)))
  copyto!(cache.previousOutletValues, cache.outletValues)
  copyto!(cache.outletValues, newOutlet)
  return
end

# Component k's ghost-row constants: the operator's own, beside a slip wall
# with the coupling to the other components the step's start gives, and where a
# condition's values change between steps, as a recycled inflow's, its rows'
# constants as it states them now.
function ghostConstants(cache, k, U, grid, physics, ws, exec)
  base = cache.momentum[k].rhs
  rhs  = cache.slipRows === nothing ? base :
         slipWallConstants!(alloc!(ws, grid.nCells), base, cache.slipRows, U, k, grid, exec)
  any(g -> variesInTime(g.boundaryCondition), values(grid.boundaryGroup)) || return rhs
  rhs === base && (rhs = copyto!(alloc!(ws, grid.nCells), base))
  for group = values(grid.boundaryGroup)
    variesInTime(group.boundaryCondition) &&
      relationConstants!(rhs, group.boundaryCondition, group, grid, k, physics, exec)
  end
  return rhs
end

# The ratio of this step to the one that left the previous level, or nothing
# for a step of backward Euler.
extrapolationRatio(::BackwardEuler, cache, grid, dt) = nothing

function extrapolationRatio(::BDF2, cache, grid, dt)
  cache.previousMesh === grid.mesh || return nothing
  w = dt / cache.previousStep
  w < 1 + sqrt(2.0) && return w
  myRank(grid) == 0 &&
    @warn string("BDF2: this step is ", round(w; sigdigits = 3), " times the one before, ",
                 "more than 1 + sqrt(2), so it is taken by backward Euler.")
  return nothing
end

# '(1 + w) x0 - w x00' into 'out', element by element.
function extrapolate!(out, x0, x00, w, exec)
  T = eltype(out)
  p, q = convert(T, 1 + w), convert(T, w)
  forEachCell(exec, eachindex(out)) do i
    out[i] = p * x0[i] - q * x00[i]
  end
  return out
end

# Under BDF2 the step's start becomes the previous level: its velocity, its flux,
# that velocity's interpolated flux, its explicit source, its body force's face
# flux, its eddy viscosity and the step taken.
keepPreviousLevel!(::BackwardEuler, cache, grid, U0, vf, S0, qF0, E_f0, dt, exec) = nothing

function keepPreviousLevel!(::BDF2, cache, grid, U0, vf, S0, qF0, E_f0, dt, exec)
  T = eltype(U0)
  size(cache.previousVelocity) == size(U0) ||
    (cache.previousVelocity = deviceStore(exec, zeros(T, size(U0))))
  length(cache.previousFlux) == length(vf) ||
    (cache.previousFlux = deviceStore(exec, zeros(T, length(vf))))
  length(cache.previousVelocityFlux) == length(vf) ||
    (cache.previousVelocityFlux = deviceStore(exec, zeros(T, length(vf))))
  copyto!(cache.previousVelocity, U0)
  copyto!(cache.previousFlux, cache.flux)
  copyto!(cache.previousVelocityFlux, vf)
  if S0 !== nothing
    size(cache.previousSource) == size(S0) ||
      (cache.previousSource = deviceStore(exec, zeros(T, size(S0))))
    copyto!(cache.previousSource, S0)
  end
  if qF0 !== nothing
    length(cache.previousBuoyancy) == length(qF0) ||
      (cache.previousBuoyancy = deviceStore(exec, zeros(T, length(qF0))))
    copyto!(cache.previousBuoyancy, qF0)
  end
  if E_f0 !== nothing
    length(cache.previousEddyViscosity) == length(E_f0) ||
      (cache.previousEddyViscosity = deviceStore(exec, zeros(T, length(E_f0))))
    copyto!(cache.previousEddyViscosity, E_f0)
  end
  cache.previousStep = dt
  cache.previousMesh = grid.mesh
  return
end

# Under BDF2 the step's start's scalars and their explicit part become the
# previous level's.
keepPreviousScalars!(::BackwardEuler, cache, Z0, SZ0, exec) = nothing

function keepPreviousScalars!(::BDF2, cache, Z0, SZ0, exec)
  T = eltype(Z0)
  size(cache.previousScalars) == size(Z0) ||
    (cache.previousScalars = deviceStore(exec, zeros(T, size(Z0))))
  copyto!(cache.previousScalars, Z0)
  if SZ0 !== nothing
    size(cache.previousScalarSource) == size(SZ0) ||
      (cache.previousScalarSource = deviceStore(exec, zeros(T, size(SZ0))))
    copyto!(cache.previousScalarSource, SZ0)
  end
  return
end

# The flux a pressure solve balances: the predicted one, less the non-orthogonal
# correction of the current pressure under a corrected face gradient, whose
# cell gradient is read on both sides of each face.
pressureFlux!(phiC, phiH, ::Uncorrected, grid, coef, Gp, U, ip, exec) = phiH

function pressureFlux!(phiC, phiH, fg::Corrected, grid, coef, Gp, U, ip, exec)
  cellGradient!(Gp, fg.gradient, grid, U, ip, exec; cells = gridView(grid, exec).needsGradient)
  nonOrthogonalFlux!(phiC, phiH, fg, grid, coef, Gp, exec)
  return phiC
end
