# Pressure-based PIMPLE scheme for low-Mach Navier-Stokes flow.
#
# Each time step runs outer Picard iterations coupling enthalpy/species,
# equation-of-state density rho(p0, T, Y), momentum, and inner PISO pressure-
# velocity correctors. Under MassFluxContinuity (the default), the face flux
# state is the mass flux mdot_f = (rho u)_f . S_f (kg/s), and the pressure
# Poisson equation enforces discrete mass conservation
#   (d(rho)/dt) V_c + sum_f mdot_f = 0
# to linear solver tolerance.

# Strategy selecting how the pressure equation enforces continuity.
abstract type ContinuityForm end

"""
    MassFluxContinuity()

Conservative mass-flux continuity for low-Mach `PIMPLE`: the face flux state is
the mass flux `rho u . S` and the pressure Poisson equation enforces
`d(rho)/dt V + sum_f mdot_f = 0` directly, with face weight `rho_f rAU_f`.
"""
struct MassFluxContinuity <: ContinuityForm end

"""
    DilatationContinuity(; clampFactor = 1.0)

Analytic dilatation continuity for low-Mach `PIMPLE`: the pressure Poisson
equation enforces `div(u) = S_dil` with face weight `rAU_f`, where the
dilatation `S_dil = -(1/rho) D(rho)/Dt` is formed from the solved enthalpy and
species material derivatives and the thermodynamic pressure rate `dp0/dt`. On a
sharp advected density contact with no diffusion or reaction, `S_dil` vanishes
to linear-solver tolerance. `clampFactor` bounds `|S_dil| * dt` during stiff
ignition transients (`Inf` disables clamping).
"""
struct DilatationContinuity <: ContinuityForm
  clampFactor :: Float64
end
function DilatationContinuity(; clampFactor::Real = 1.0)
  clampFactor > 0 || error("DilatationContinuity: clampFactor must be positive.")
  return DilatationContinuity(Float64(clampFactor))
end

"""
    PIMPLE(; momentumSolver = BiCGStab(preconditioner = AggregationAMG(), norm = ScaledMaxNorm()),
           pressureSolver = ConjugateGradient(preconditioner = AggregationAMG(), norm = ScaledMaxNorm()),
           scalarSolver = momentumSolver, timeDerivative = BackwardEuler(),
           continuity = MassFluxContinuity(), stiffIntegrator = Rodas5P(),
           chemistrySkipTolerance = 0.0, sharing = ShareCells(),
           outerCorrectors = 3, outerTolerance = 1e-8, correctors = 2,
           nonOrthogonalCorrectors = 1, momentumPredictor = true,
           pressureReference = 0.0)

Iterated pressure-velocity-density scheme for `LowMachNavierStokes` on
`PressureVelocityFV`: up to `outerCorrectors` outer Picard passes couple
enthalpy, species, equation-of-state density, momentum, and `correctors` inner
PISO pressure corrections per step, stopping early once the relative density
change drops below `outerTolerance`. Setting `chemistrySkipTolerance > 0`
enables an explicit-rate fast path in cells where detailed-chemistry species
and temperature changes over `dt` are both below that tolerance. On a
decomposed grid the ranks share the chemistry's cells by `sharing`, as under
[`Strang`](@ref).
"""
struct PIMPLE{MS<:LinearSolver, PS<:LinearSolver, SS<:LinearSolver,
              TD<:TimeDerivative, CF<:ContinuityForm, SM<:StiffMethod,
              CS<:CellSharing} <: ImplicitMarchingScheme
  momentumSolver          :: MS
  pressureSolver          :: PS
  scalarSolver            :: SS
  timeDerivative          :: TD
  continuity              :: CF
  stiffIntegrator         :: SM
  chemistrySkipTolerance  :: Float64
  sharing                 :: CS
  outerCorrectors         :: Int64
  outerTolerance          :: Float64
  correctors              :: Int64
  nonOrthogonalCorrectors :: Int64
  momentumPredictor       :: Bool
  pressureReference       :: Float64
end

function PIMPLE(; momentumSolver::LinearSolver = BiCGStab(preconditioner = AggregationAMG(),
                                                           norm = ScaledMaxNorm()),
                pressureSolver::LinearSolver = ConjugateGradient(preconditioner = AggregationAMG(),
                                                                 norm = ScaledMaxNorm()),
                scalarSolver::LinearSolver = momentumSolver,
                timeDerivative::TimeDerivative = BackwardEuler(),
                continuity::ContinuityForm = MassFluxContinuity(),
                stiffIntegrator::StiffMethod = Rodas5P(),
                chemistrySkipTolerance::Real = 0.0, sharing::CellSharing = ShareCells(),
                outerCorrectors::Integer = 3, outerTolerance::Real = 1e-8,
                correctors::Integer = 2,
                nonOrthogonalCorrectors::Integer = assemblesWideSystem(pressureSolver) ? 0 : 1,
                momentumPredictor::Bool = true, pressureReference::Real = 0.0)
  chemistrySkipTolerance >= 0 ||
    error("PIMPLE: chemistrySkipTolerance cannot be negative, not ", chemistrySkipTolerance, ".")
  outerCorrectors >= 1 ||
    error("PIMPLE: outerCorrectors must be at least 1, not ", outerCorrectors, ".")
  outerTolerance >= 0 ||
    error("PIMPLE: outerTolerance cannot be negative, not ", outerTolerance, ".")
  correctors >= 1 ||
    error("PIMPLE: correctors must be at least 1, not ", correctors, ".")
  nonOrthogonalCorrectors >= 0 ||
    error("PIMPLE: nonOrthogonalCorrectors cannot be negative, not ", nonOrthogonalCorrectors, ".")
  assemblesWideSystem(pressureSolver) && nonOrthogonalCorrectors > 0 &&
    error("PIMPLE: a wide pressure solver solves the corrected system at once; give ",
          "nonOrthogonalCorrectors = 0.")
  return PIMPLE(momentumSolver, pressureSolver, scalarSolver, timeDerivative, continuity,
                stiffIntegrator, Float64(chemistrySkipTolerance), sharing, Int64(outerCorrectors),
                Float64(outerTolerance), Int64(correctors), Int64(nonOrthogonalCorrectors),
                momentumPredictor, Float64(pressureReference))
end

# How the ranks share the chemistry's cells changes no answer, so a restart's
# signature leaves it out, as it leaves out the backend.
stableName(s::PIMPLE) =
  parametrisedName(typeof(s), (typeof(s.momentumSolver), typeof(s.pressureSolver), typeof(s.scalarSolver),
                               typeof(s.timeDerivative), typeof(s.continuity), typeof(s.stiffIntegrator)))

nonOrthogonalPasses(::Uncorrected, scheme::PIMPLE) = 1
nonOrthogonalPasses(::Corrected, scheme::PIMPLE) = 1 + scheme.nonOrthogonalCorrectors

@inline computesGradient(::PIMPLE) = true

deviceRefusal(s::PIMPLE) =
  something(deviceRefusal(s.momentumSolver), deviceRefusal(s.pressureSolver),
            deviceRefusal(s.scalarSolver), Some(nothing))

mutable struct PIMPLECache{MS, PS, SS, MO, SO, PO, MC, PC, SC, VF, CM}
  const momentumSolver :: MS
  const pressureSolver :: PS
  const scalarSolver   :: SS
  momentum            :: Vector{MO}
  shares              :: Vector{Int64}
  pressure            :: Union{Nothing, PO}
  enthalpy            :: Union{Nothing, SO}
  scalars             :: Vector{SO}
  momentumCaches      :: Vector{MC}
  pressureCache       :: PC
  enthalpyCache       :: SC
  scalarCaches        :: Vector{SC}
  flux                :: VF          # face mass flux (kg/s)
  convecting          :: VF          # the operators' copy of a pass's starting mass flux (kg/s)
  coef                :: VF          # pressure operator face coefficient (rho_f * rAU_f)
  rAUFace             :: VF          # interpolated rAU on faces
  rhoFace             :: VF          # density on faces
  sigma               :: VF          # per-cell time weight
  viscosity           :: VF          # per-face dynamic viscosity mu_f
  enthalpyDiffusivity :: VF          # per-face (lambda / cp)_f
  scalarDiffusivities :: Vector{VF}
  enthalpySink        :: VF          # per-cell diagonal sink for enthalpy (Danckwerts)
  scalarSinks         :: Vector{VF}  # per-cell diagonal sink for each scalar (reactions/Danckwerts)
  faceWeight          :: VF
  fluxMesh            :: Any
  mesh                :: Any
  bcRevision          :: Int64
  slipRows            :: Any
  p0                  :: Float64     # current thermodynamic pressure (Pa)
  previousP0          :: Float64     # BDF2 previous thermodynamic pressure (Pa)
  totalMass           :: Float64     # closed-domain conserved mass (kg)
  previousMass        :: Float64     # BDF2 previous closed-domain mass (kg)
  closed              :: Bool
  massInitialized     :: Bool
  previousVelocity     :: CM
  previousEnthalpy     :: CM
  previousScalars      :: CM
  previousDensity      :: VF
  previousFlux         :: VF
  previousVelocityFlux :: VF
  previousStep         :: Float64
  previousMesh         :: Any
  substep              :: VF          # per-cell chemistry substep for IsobaricReactor
  reactionCost         :: VF          # each cell's substeps in its last reaction, which the ranks share by
  previousIR           :: CM          # previous step's effective reaction rate (kg/(m^3 s))
end

keepsState(::PIMPLECache) = true
solverIterations(cache::PIMPLECache) =
  cache.pressure === nothing ? 0 : solverIterations(cache.pressure)

@inline physicsAt(p::LowMachNavierStokes, cache::PIMPLECache) =
  withThermodynamicPressure(p, cache.p0)

"""
    thermodynamicPressure(integ)

Return the current spatially uniform thermodynamic pressure `p0` (in Pa) of a
low-Mach run.
"""
thermodynamicPressure(integ::Integrator) = thermodynamicPressure(integ.problem.physics, integ.data.cache)
thermodynamicPressure(p::LowMachNavierStokes, cache::PIMPLECache) = cache.p0

function schemeState(cache::PIMPLECache, grid)
  cache.fluxMesh === grid.mesh || return SchemeState(numbers = (p0 = cache.p0,))
  nums = (p0 = cache.p0,)
  cache.massInitialized &&
    (nums = merge(nums, (totalMass = cache.totalMass, previousMass = cache.previousMass)))
  if cache.previousMesh !== grid.mesh
    cells = isempty(cache.substep) ? NamedTuple() :
            (substep = reshape(cache.substep, :, 1),)
    isempty(cache.previousIR) || (cells = merge(cells, (previousIR = cache.previousIR,)))
    return SchemeState(faces = (flux = cache.flux,), cells = cells, numbers = nums)
  end
  faces = (flux = cache.flux, previousFlux = cache.previousFlux,
           previousVelocityFlux = cache.previousVelocityFlux)
  cells = (previousVelocity = cache.previousVelocity,
           previousEnthalpy = cache.previousEnthalpy,
           previousDensity  = reshape(cache.previousDensity, :, 1))
  isempty(cache.previousScalars) ||
    (cells = merge(cells, (previousScalars = cache.previousScalars,)))
  isempty(cache.substep) ||
    (cells = merge(cells, (substep = reshape(cache.substep, :, 1),)))
  isempty(cache.previousIR) ||
    (cells = merge(cells, (previousIR = cache.previousIR,)))
  nums = merge(nums, (previousStep = cache.previousStep, previousP0 = cache.previousP0))
  return SchemeState(faces = faces, cells = cells, numbers = nums)
end

function restoreSchemeState!(cache::PIMPLECache, grid, exec, state::SchemeState)
  cache.fluxMesh     = nothing
  cache.previousMesh = nothing
  haskey(state.numbers, :p0) && (cache.p0 = state.numbers.p0)
  haskey(state.numbers, :previousP0) && (cache.previousP0 = state.numbers.previousP0)
  if haskey(state.numbers, :totalMass)
    cache.totalMass       = state.numbers.totalMass
    cache.previousMass    = haskey(state.numbers, :previousMass) ? state.numbers.previousMass :
                            state.numbers.totalMass
    cache.massInitialized = true
  end
  haskey(state.cells, :substep) &&
    (cache.substep = restoredArray(cache.substep, vec(state.cells.substep), exec))
  haskey(state.cells, :previousIR) &&
    (cache.previousIR = restoredArray(cache.previousIR, state.cells.previousIR, exec))
  haskey(state.faces, :flux) || return
  cache.flux     = restoredArray(cache.flux, state.faces.flux, exec)
  cache.fluxMesh = grid.mesh
  haskey(state.faces, :previousFlux) || return
  cache.previousFlux = restoredArray(cache.previousFlux, state.faces.previousFlux, exec)
  cache.previousVelocityFlux =
    restoredArray(cache.previousVelocityFlux, state.faces.previousVelocityFlux, exec)
  cache.previousVelocity =
    restoredArray(cache.previousVelocity, state.cells.previousVelocity, exec)
  cache.previousEnthalpy =
    restoredArray(cache.previousEnthalpy, state.cells.previousEnthalpy, exec)
  cache.previousDensity =
    restoredArray(cache.previousDensity, vec(state.cells.previousDensity), exec)
  haskey(state.cells, :previousScalars) &&
    (cache.previousScalars = restoredArray(cache.previousScalars, state.cells.previousScalars, exec))
  cache.previousStep = state.numbers.previousStep
  cache.previousMesh = grid.mesh
  return
end

function remapSchemeState!(cache::PIMPLECache, data, grid, run)
  buildPIMPLEOperators!(cache, run.scheme, run.problem, grid, run.exec)
  buildMassFlux!(cache, run.scheme, data, grid, run.problem, run.exec)
  return
end

init(scheme::PIMPLE, problem, grid, exec) =
  error("PIMPLE runs low-Mach flow: a Problem of LowMachNavierStokes and PressureVelocityFV, ",
        "not ", typeof(problem), ".")

function init(scheme::PIMPLE,
              problem::Problem{<:LowMachNavierStokes{D,NY,NZ,NK,T},<:PressureVelocityFV},
              grid, exec) where {D,NY,NZ,NK,T}
  VI = typeof(deviceStore(exec, Int64[]))
  VF = typeof(deviceStore(exec, T[]))
  EX, G, M = typeof(exec), typeof(grid), typeof(grid.mesh)
  WF = typeof(deviceStore(exec, Float64[]))
  VB = typeof(deviceStore(exec, Bool[]))
  MO = ConvectionDiffusionOperator{EX,G,M,VI,VF,VF,typeof(problem.space.convection.form),WF,VF,VF,
                                   Nothing,typeof(matrixFaceValue(problem.space.convection)),Nothing}
  SO = ConvectionDiffusionOperator{EX,G,M,VI,VF,VF,typeof(problem.space.scalarConvection.form),WF,
                                   VF,VF,VF,
                                   typeof(matrixFaceValue(problem.space.scalarConvection)),Nothing}
  PO = PressureOperator{EX,G,M,VI,VF,VB,VF,WF,typeof(problem.space.faceGradient)}
  CM = typeof(deviceStore(exec, zeros(T, 0, 0)))
  ms, ps, ss = scheme.momentumSolver, scheme.pressureSolver, scheme.scalarSolver
  MC, PC, SC = typeof(init(ms)), typeof(init(ps)), typeof(init(ss))
  NS = NY + NZ + NK
  noFaces() = deviceStore(exec, T[])
  noCells() = deviceStore(exec, zeros(T, 0, 0))
  return PIMPLECache{typeof(ms),typeof(ps),typeof(ss),MO,SO,PO,MC,PC,SC,VF,CM}(
           ms, ps, ss, MO[], Int64[], nothing, nothing, SO[],
           MC[init(ms) for _ = 1:D], init(ps), init(ss), SC[init(ss) for _ = 1:NS],
           noFaces(), noFaces(), noFaces(), noFaces(), noFaces(), noFaces(), noFaces(), noFaces(),
           VF[],
           noFaces(), VF[],
           noFaces(), nothing, nothing, -1, nothing,
           Float64(problem.physics.referencePressure),
           Float64(problem.physics.referencePressure), 0.0, 0.0, false, false,
           noCells(), noCells(), noCells(), noFaces(), noFaces(), noFaces(), 0.0, nothing,
           noFaces(), noFaces(), noCells())
end

fits(cache::PIMPLECache, scheme::PIMPLE, problem, grid, exec) =
  cache.momentumSolver === scheme.momentumSolver &&
  cache.pressureSolver === scheme.pressureSolver &&
  cache.scalarSolver === scheme.scalarSolver

checkProblem(problem::Problem{<:LowMachNavierStokes,<:PressureVelocityFV},
             scheme::PIMPLE) =
  checkLowMachForceCorrection(problem.physics.force, problem.space.velocityCorrection)

checkLowMachForceCorrection(force, correction) = nothing
checkLowMachForceCorrection(::Gravity, ::CellGradient) =
  error("Gravity is balanced by p_rgh face by face, which the cell velocity keeps only if ",
        "it takes its correction from the faces: give the space velocityCorrection = ",
        "FaceReconstruction() or SymmetryPreserving().")
checkProblem(problem::Problem{<:LowMachNavierStokes,<:PressureVelocityFV},
             scheme::PISO) =
  error("LowMachNavierStokes runs under PIMPLE, not PISO.")
checkProblem(problem::Problem{<:IncompressibleNavierStokes,<:PressureVelocityFV},
             scheme::PIMPLE) =
  error("IncompressibleNavierStokes runs under PISO, not PIMPLE.")

function advance!(scheme::PIMPLE, data, grid,
                  problem::Problem{<:LowMachNavierStokes,<:PressureVelocityFV},
                  exec, dt, time)
  cache = schemeCache!(data.cache, scheme, problem, grid, exec)
  buildPIMPLEOperators!(cache, scheme, problem, grid, exec)
  cache.fluxMesh === grid.mesh || buildMassFlux!(cache, scheme, data, grid, problem, exec)
  pimpleStep!(cache, scheme, data, grid, problem, exec, Float64(dt), time)
  return
end

function buildPIMPLEOperators!(cache::PIMPLECache, scheme::PIMPLE, problem, grid, exec)
  cache.mesh === grid.mesh && cache.bcRevision == boundaryRevision(grid) && return
  physics = withThermodynamicPressure(problem.physics, cache.p0)
  L       = layout(physics)
  D       = grid.dim
  T       = typeof(physics.referencePressure)
  nc, nf  = grid.nCells, nComputedFaces(grid)
  NS      = nTransportedScalars(physics)
  length(cache.flux) == nf || (cache.flux = deviceStore(exec, zeros(T, nf)))
  cache.convecting          = deviceStore(exec, zeros(T, nf))
  cache.coef                = deviceStore(exec, ones(T, nf))
  cache.rAUFace             = deviceStore(exec, ones(T, nf))
  cache.rhoFace             = deviceStore(exec, ones(T, nf))
  cache.sigma               = deviceStore(exec, ones(T, nc))
  cache.viscosity           = deviceStore(exec, zeros(T, nf))
  cache.enthalpyDiffusivity = deviceStore(exec, zeros(T, nf))
  cache.scalarDiffusivities = [deviceStore(exec, zeros(T, nf)) for _ = 1:NS]
  cache.enthalpySink        = deviceStore(exec, zeros(T, nc))
  cache.scalarSinks         = [deviceStore(exec, zeros(T, nc)) for _ = 1:NS]

  fg = problem.space.faceGradient
  cache.momentum = [ConvectionDiffusionOperator(physics, exec, grid, k;
                                                rho = 1.0, gamma = cache.viscosity,
                                                sigma = cache.sigma, flux = cache.flux,
                                                form = problem.space.convection.form,
                                                faceValue = matrixFaceValue(problem.space.convection),
                                                faceGradient = fg)
                    for k = 1:D]
  cache.shares = [findfirst(j -> sameGhostRows(cache.momentum[j].ghost,
                                               cache.momentum[k].ghost), 1:k) for k = 1:D]
  cache.pressure = PressureOperator(physics, exec, grid, L.iP; coef = cache.coef,
                                    pressureReference = scheme.pressureReference,
                                    faceGradient = fg)
  cache.closed   = globalOr(grid, cache.pressure.reference > 0)
  cache.enthalpy = ConvectionDiffusionOperator(physics, exec, grid, L.ih;
                                               rho = 1.0, gamma = cache.enthalpyDiffusivity,
                                               sigma = cache.sigma, flux = cache.flux,
                                               sink = cache.enthalpySink,
                                               form = problem.space.scalarConvection.form,
                                               faceValue = matrixFaceValue(problem.space.scalarConvection),
                                               faceGradient = fg)
  cache.scalars = [ConvectionDiffusionOperator(physics, exec, grid, L.iS[j];
                                               rho = 1.0, gamma = cache.scalarDiffusivities[j],
                                               sigma = cache.sigma, flux = cache.flux,
                                               sink = cache.scalarSinks[j],
                                               form = problem.space.scalarConvection.form,
                                               faceValue = matrixFaceValue(problem.space.scalarConvection),
                                               faceGradient = fg)
                   for j = 1:NS]
  cache.faceWeight = deviceStore(exec, T.(conditionFaceWeights(physics, grid)))
  if physics.source isa Kinetics
    length(cache.substep) == nc || (cache.substep = deviceStore(exec, zeros(T, nc)))
    length(cache.reactionCost) == nc || (cache.reactionCost = deviceStore(exec, zeros(T, nc)))
    size(cache.previousIR) == (nc, nComposition(physics)) ||
      (cache.previousIR = deviceStore(exec, zeros(T, nc, nComposition(physics))))
  end
  rows = slipWallRows(grid, exec)
  cache.slipRows = isempty(rows.ghost) ? nothing : rows
  cache.mesh, cache.bcRevision = grid.mesh, boundaryRevision(grid)
  return
end

# Build initial face mass flux from the initial velocity and face density,
# imposing boundary mass fluxes on walls and inlets. Unlike constant-density
# PISO, variable-density low-Mach initial fields need not satisfy div(mdot) = 0
# (nor div(u) = 0 across flames), so the initial flux is not projected.
function buildMassFlux!(cache::PIMPLECache, scheme::PIMPLE, data, grid, problem, exec)
  phys = withThermodynamicPressure(problem.physics, cache.p0)
  lowMachFaceDensity!(cache.rhoFace, phys, grid, data.U, data.V, exec)
  interpolatedMassFlux!(cache.flux, grid, data.U, cache.rhoFace, exec)
  imposeMassFluxes!(cache.flux, grid, phys, cache.rhoFace, exec)
  cache.fluxMesh = grid.mesh
  return
end

# Corrected mass flux: mdot = mdotP - w_f (p_R - p_L), then re-impose boundary
# mass fluxes.
function correctMassFlux!(flux, mdotP, hostGrid, op::PressureOperator, U, col, physics,
                          rhoFace, exec)
  grid = gridView(hostGrid, exec)
  wts  = op.weights
  coef = op.coef
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR  = LCell(grid, f), RCell(grid, f)
    flux[f] = mdotP[f] - pressureWeight(wts, f, coef) * (U[cR, col] - U[cL, col])
  end
  imposeMassFluxes!(flux, hostGrid, physics, rhoFace, exec)
  return flux
end

# Rhie-Chow predicted mass flux:
#   mdotH = rho_f * (HbyA_f . S_f) + oldFluxCorrection(old, coef_f, f)
function predictedMassFlux!(mdotH, hostGrid, HA, old, coef, rhoFace, physics, exec,
                            weight::F = interpolationWeight) where {F}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    mdotH[f] = rhoFace[f] * faceFluxOf(grid, f, HA, 1, weight) +
               oldFluxCorrection(old, coef[f], f)
  end
  imposeMassFluxes!(mdotH, hostGrid, physics, rhoFace, exec)
  return mdotH
end

# Pressure Poisson RHS for conservative mass-flux continuity:
#   (M p)_c = sum_f sgn * mdotP_f - (a0 * rho_c - a1 * rho0_c + a2 * rhoPrev_c) * V_c
function lowMachPressureRhs!(b, op::PressureOperator, hostGrid, mdotP, V, irho, rho0, rhoPrev,
                             a0, a1, a2, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  rhs   = op.rhs
  ref   = op.reference
  T     = eltype(b)
  c0, c1, c2 = convert(T, a0), convert(T, a1), convert(T, a2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c] && c != ref
      acc = zero(c0)
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        acc += sgn * mdotP[f]
      end
      drhoDt = c0 * V[c, irho] - c1 * rho0[c] +
               (rhoPrev === nothing ? zero(c0) : c2 * rhoPrev[c])
      b[c] = acc - drhoDt * oftype(c0, cellVolume(grid, c))
    else
      b[c] = rhs[c]
    end
  end
  return b
end

# Rhie-Chow predicted volumetric flux (m^3/s) for DilatationContinuity:
#   vfluxH = (HbyA_f . S_f) + oldFluxCorrection(old, rAUFace_f, f)
function predictedVolumetricFlux!(vfluxH, hostGrid, HA, old, coef, physics, exec,
                                  weight::F = interpolationWeight) where {F}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    vfluxH[f] = faceFluxOf(grid, f, HA, 1, weight) + oldFluxCorrection(old, coef[f], f)
  end
  imposeVolumetricFluxes!(vfluxH, hostGrid, physics, exec)
  return vfluxH
end

function withVolumetricForceFlux!(vfluxB, vfluxH, qF, coef, hostGrid, physics, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    vfluxB[f] = vfluxH[f] + coef[f] * qF[f]
  end
  imposeVolumetricFluxes!(vfluxB, hostGrid, physics, exec)
  return vfluxB
end

# Pressure Poisson RHS for dilatation continuity div(u) = S_dil:
#   (M p)_c = sum_f sgn * vfluxP_f + S_dil_c * V_c
function dilatationPressureRhs!(b, op::PressureOperator, hostGrid, vfluxP, Sdil, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  rhs   = op.rhs
  ref   = op.reference
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c] && c != ref
      acc = zero(b[c])
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        acc += oftype(acc, sgn) * vfluxP[f]
      end
      b[c] = acc + Sdil[c] * oftype(acc, cellVolume(grid, c))
    else
      b[c] = rhs[c]
    end
  end
  return b
end

# Corrected volumetric flux (m^3/s): vflux = vfluxP - w_f (p_R - p_L), then
# re-impose boundary volumetric fluxes.
function correctVolumetricFlux!(vflux, vfluxP, hostGrid, op::PressureOperator, U, col, physics,
                                exec)
  grid = gridView(hostGrid, exec)
  wts  = op.weights
  coef = op.coef
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR   = LCell(grid, f), RCell(grid, f)
    vflux[f] = vfluxP[f] - pressureWeight(wts, f, coef) * (U[cR, col] - U[cL, col])
  end
  imposeVolumetricFluxes!(vflux, hostGrid, physics, exec)
  return vflux
end

# Consistent mass flux mdot_f = rho_f * vflux_f (kg/s), then re-impose boundary
# mass fluxes.
function massFluxFromVolumetric!(mdot, rhoFace, vflux, hostGrid, physics, exec)
  forEachCell(exec, eachindex(mdot)) do f
    mdot[f] = rhoFace[f] * vflux[f]
  end
  imposeMassFluxes!(mdot, hostGrid, physics, rhoFace, exec)
  return mdot
end

# Discrete mass-weighted material derivative rho * D(phi)/Dt on owned cells
# matching ConvectionDiffusionOperator's time and convection discretisation:
#   (a1 rho0 - a2 rhoPrev) phi_c - oldTerm + conv_mat(phi) - convSource(phi) + danckwerts.
function materialDerivative!(Dphi, U, col::Int, old, jOld::Int, rho0, rhoPrev, a1, a2, mdot,
                             space::PressureVelocityFV, hostGrid::Grid{D}, physics, kind::Int,
                             ws, exec) where {D}
  nc = hostGrid.nCells
  T  = eltype(Dphi)
  m  = mark!(ws)
  W1 = alloc!(ws, nc, 1)
  Sc = alloc!(ws, nc, 1)
  forEachCell(exec, 1 : nc) do c
    W1[c, 1] = U[c, col]
  end
  fill!(Sc, zero(T))
  convectionSource!(Sc, space.scalarConvection, space.gradient, hostGrid, W1, mdot, one(T),
                    ws, exec)
  grid   = gridView(hostGrid, exec)
  owned  = ownedMask(hostGrid, exec)
  fv     = matrixFaceValue(space.scalarConvection)
  c1, c2 = convert(T, a1), convert(T, a2)
  forEachCell(exec, 1 : nc) do c
    if !owned[c]
      Dphi[c] = zero(c1)
      return
    end
    sig     = c1 * rho0[c] - (rhoPrev === nothing ? zero(c1) : c2 * rhoPrev[c])
    phiC    = U[c, col]
    convAcc = zero(c1)
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      nbr    = LCell(grid, f) + RCell(grid, f) - c
      phiOut = -oftype(c1, sgn) * mdot[f]
      a      = convectionDiffusionCoefficient(fv, one(c1), zero(c1), phiOut,
                                              conditionGhost(grid, nbr))
      convAcc += a * (phiC - U[nbr, col])
    end
    Dphi[c] = sig * phiC - oldTerm(old, c, jOld) +
              convAcc / oftype(c1, cellVolume(grid, c)) - Sc[c, 1]
  end
  addDanckwertsMaterialDerivative!(Dphi, U, col, hostGrid, physics, mdot, kind, exec)
  release!(ws, m)
  return Dphi
end

# Cell dilatation S_dil = -(1/rho) D(rho)/Dt from solved enthalpy and species
# material derivatives plus thermodynamic pressure rate dp0/dt.
function computeDilatation!(Sdil, cont::DilatationContinuity, phys::LowMachNavierStokes{D,NY},
                            space::PressureVelocityFV, U, V, oldH, oldS, rho0, rhoPrev,
                            a1, a2, dp0Dt::Float64, mdot, dt::Float64, hostGrid::Grid{D},
                            ws, exec) where {D,NY}
  nc = hostGrid.nCells
  L  = layout(phys)
  th = phys.thermo
  T  = eltype(Sdil)
  m  = mark!(ws)
  Dh = alloc!(ws, nc)
  DY = NY > 0 ? alloc!(ws, nc, NY) : nothing
  D1 = NY > 0 ? alloc!(ws, nc) : nothing

  materialDerivative!(Dh, U, L.ih, oldH, 1, rho0, rhoPrev, a1, a2, mdot, space, hostGrid,
                      phys, 0, ws, exec)
  for k = 1 : NY
    materialDerivative!(D1, U, L.iY[k], oldS, k, rho0, rhoPrev, a1, a2, mdot, space, hostGrid,
                        phys, k, ws, exec)
    forEachCell(exec, 1 : nc) do c
      DY[c, k] = D1[c]
    end
  end

  owned    = ownedMask(hostGrid, exec)
  p0Rate   = convert(T, dp0Dt / Float64(phys.referencePressure))
  maxRate  = isfinite(cont.clampFactor) ? convert(T, cont.clampFactor / dt) : convert(T, Inf)
  forEachCell(exec, 1 : nc) do c
    if !owned[c]
      Sdil[c] = zero(p0Rate)
      return
    end
    rhoc = V[c, L.irho]
    Tc   = V[c, L.iT]
    Yc   = SmallVec(k -> U[c, L.iY[k]], Val(NY))
    cpc  = cpEff(th; T = Tc, Y = Yc)
    Rc   = gasConstant(th; Y = Yc)
    hk   = speciesEnthalpy(th, Tc, Yc)
    dRk  = speciesGasConstantDerivatives(th, Yc)
    qT   = Dh[c]
    rSum = zero(p0Rate)
    for k = 1 : NY
      dyk = DY[c, k]
      qT   -= hk[k] * dyk
      rSum += dRk[k] * dyk
    end
    s = qT / (rhoc * cpc * Tc) + rSum / (rhoc * Rc) - p0Rate
    if isfinite(maxRate)
      s = clamp(s, -maxRate, maxRate)
    end
    Sdil[c] = s
  end
  release!(ws, m)
  return Sdil
end

# Closed-domain Poisson compatibility for DilatationContinuity: shift S_dil by a
# uniform constant so sum_owned S_dil * V_c equals net boundary volumetric outflow.
function balanceClosedDilatation!(Sdil, hostGrid, vflux, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  z     = zero(eltype(Sdil))
  intS = reduceChunks(+, z, exec, hostGrid.nCells) do lo, hi, _
    acc = z
    for c = lo : hi
      owned[c] && (acc += Sdil[c] * oftype(z, cellVolume(grid, c)))
    end
    return acc
  end
  intV = reduceChunks(+, z, exec, hostGrid.nCells) do lo, hi, _
    acc = z
    for c = lo : hi
      owned[c] && (acc += oftype(z, cellVolume(grid, c)))
    end
    return acc
  end
  sTotal = Float64(globalSum(hostGrid, Float64(intS)))
  vTotal = Float64(globalSum(hostGrid, Float64(intV)))
  bOut   = -boundaryMassInflow(hostGrid, vflux, exec)
  shift  = convert(eltype(Sdil), (sTotal - bOut) / vTotal)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] && (Sdil[c] -= shift)
  end
  return Sdil
end

# Per-cell time weight for ConvectionDiffusionOperator:
# - Advective(): (a1 * rho0 - a2 * rhoPrev) so a uniform field is exact even
#   before continuity converges, and Backward Euler gives rho0/dt > 0 always.
# - Conservative(): a0 * rho so flux telescoping matches discrete continuity.
function fillTimeWeight!(sigma, ::Advective, V, irho, rho0, rhoPrev, a0, a1, a2, hostGrid, exec)
  T = eltype(sigma)
  c0, c1, c2 = convert(T, a0), convert(T, a1), convert(T, a2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    s = c1 * rho0[c] - (rhoPrev === nothing ? zero(c1) : c2 * rhoPrev[c])
    sigma[c] = s > zero(s) ? s : c0 * V[c, irho]
  end
  return sigma
end

function fillTimeWeight!(sigma, ::Conservative, V, irho, rho0, rhoPrev, a0, a1, a2, hostGrid, exec)
  T = eltype(sigma)
  c0 = convert(T, a0)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    sigma[c] = c0 * V[c, irho]
  end
  return sigma
end

# Relative max density change between outer iterations, reduced across ranks.
function relativeDensityChange(V, irho, rhoPrevIter, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  T     = eltype(V)
  z     = zero(T)
  tiny  = floatmin(T)
  dmax  = reduceChunks(max, z, exec, hostGrid.nCells) do lo, hi, _
    m = z
    for c = lo : hi
      owned[c] || continue
      r = V[c, irho]
      d = abs(r - rhoPrevIter[c]) / max(r, tiny)
      d > m && (m = d)
    end
    return m
  end
  return Float64(globalMax(hostGrid, dmax))
end

# Total fluid mass in owned cells (kg), reduced across ranks. Collective.
function domainMass(V, irho, hostGrid, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  z     = zero(eltype(V))
  m = reduceChunks(+, z, exec, hostGrid.nCells) do lo, hi, _
    acc = z
    for c = lo : hi
      owned[c] || continue
      acc += V[c, irho] * oftype(z, cellVolume(grid, c))
    end
    return acc
  end
  return Float64(globalSum(hostGrid, Float64(m)))
end

# Closed-domain integral sum_c V_c / (R_mix(Y_c) * T_c) over owned cells. Collective.
function inverseRTIntegral(physics::LowMachNavierStokes{D,NY}, V, hostGrid, exec) where {D,NY}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  L     = layout(physics)
  th    = physics.thermo
  z     = zero(eltype(V))
  val = reduceChunks(+, z, exec, hostGrid.nCells) do lo, hi, _
    acc = z
    for c = lo : hi
      owned[c] || continue
      Y = SmallVec(k -> V[c, L.iY[k]], Val(NY))
      R = gasConstant(th; Y = Y)
      Tcell = V[c, L.iT]
      acc += oftype(z, cellVolume(grid, c)) / (R * Tcell)
    end
    return acc
  end
  return Float64(globalSum(hostGrid, Float64(val)))
end

# Net imposed boundary mass flow INTO the domain (kg/s) across all non-periodic
# condition faces beside owned cells (zero for impermeable closed walls). Collective.
function boundaryMassInflow(hostGrid, flux, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  z     = zero(eltype(flux))
  m = reduceChunks(+, z, exec, hostGrid.nCells) do lo, hi, _
    acc = z
    for c = lo : hi
      owned[c] || continue
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        f <= nf || continue
        nbr = LCell(grid, f) + RCell(grid, f) - c
        conditionGhost(grid, nbr) && (acc += oftype(z, sgn) * flux[f])
      end
    end
    return acc
  end
  return Float64(globalSum(hostGrid, Float64(m)))
end

# Add uniform dp0/dt compression work to the enthalpy RHS source array S.
function addCompressionWork!(S, dp0Dt::Real, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  val   = convert(eltype(S), dp0Dt)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] && (S[c, 1] += val)
  end
  return S
end

# Force terms for low-Mach momentum: UniformForce goes to cell or face flux by
# velocityCorrection, while Gravity always enters as a face flux -(g.x) grad rho.
lowMachBodyForce(S, force::NoForce, vc, hostGrid, ws, exec) = S
lowMachBodyForce(S, force::Gravity, vc, hostGrid, ws, exec) = S
lowMachBodyForce(S, force::UniformForce, vc, hostGrid, ws, exec) =
  withBodyForce(S, force, vc, hostGrid, ws, exec)

lowMachForceFaceFlux(qF, force::NoForce, vc, space, op, hostGrid, V, irho, ws, exec) = qF
lowMachForceFaceFlux(qF, force::UniformForce, vc, space, op, hostGrid, V, irho, ws, exec) =
  withForceFaceFlux(qF, force, vc, hostGrid, ws, exec)
lowMachForceFaceFlux(qF, force::Gravity, vc, space, op, hostGrid, V, irho, ws, exec) =
  lowMachGravityFaceFlux!(alloc!(ws, nComputedFaces(hostGrid)), force, space, op, hostGrid, V,
                          irho, ws, exec)

# Multiply face arrays: coef[f] = rhoFace[f] * rAUFace[f].
function scaleFaceCoefficient!(coef, rhoFace, rAUFace, exec)
  forEachCell(exec, eachindex(coef)) do f
    coef[f] = rhoFace[f] * rAUFace[f]
  end
  return coef
end

# One scalar's RHS reading column j of old and column 1 of the single-column
# explicit source S1.
function singleScalarRhs!(b, rhs, old, S1, j, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    b[c] = owned[c] ? oldTerm(old, c, j) + S1[c, 1] : rhs[c]
  end
  return b
end

# Add effective reaction rate IR[:, k] into Ss[:, 1] on owned cells.
function addEffectiveRate!(Ss, IR, k::Int, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] && (Ss[c, 1] += IR[c, k])
  end
  return Ss
end

# Compute transport forcing fY[c, k] (1/s) and fh[c] (J/(kg s)) for the forced
# IsobaricReactor from the post-transport species solve YStar and enthalpy U[:, ih].
function computeReactorForcing!(fY, fh, YStar, U, h0, V, rho0, sigma, oldS, IR, ih, irho, dt,
                                hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  NY    = size(YStar, 2)
  invDt = convert(eltype(fh), 1.0 / dt)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rhoMid = (rho0[c] + V[c, irho]) / 2
    invRho = one(rhoMid) / rhoMid
    fh[c]  = (U[c, ih] - h0[c, 1]) * invDt
    sc     = sigma[c]
    for k = 1 : NY
      tk = sc * YStar[c, k] - oldTerm(oldS, c, k) - IR[c, k]
      fY[c, k] = tk * invRho
    end
  end
  return fY, fh
end

# Update effective reaction rate IR and write normalized reacted mass fractions
# back into U[:, L.iY].
function applyReactorUpdate!(U, IR, YReact, YStar, sigma, iYStart::Int, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  NY    = size(YReact, 2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    z = zero(U[c, iYStart])
    s = z
    for k = 1 : NY
      yk = max(YReact[c, k], z)
      YReact[c, k] = yk
      s += yk
    end
    invS = s > z ? one(z) / s : one(z)
    sc   = sigma[c]
    for k = 1 : NY
      yk = YReact[c, k] * invS
      IR[c, k] = IR[c, k] + sc * (yk - YStar[c, k])
      U[c, iYStart + k - 1] = yk
    end
  end
  return
end

# Compute subgrid-scale fields (G, E, E_f, C) for LowMachNavierStokes; nothing
# when subgridModel(phys) isa NoSubgrid. Passes V (which holds u, K, rho, T)
# to eddyViscosity! and stageCoefficients so variable-density Favre filtering
# reads the cell density and temperature.
lowMachSubgridFields!(::NoSubgrid, problem, phys::LowMachNavierStokes{D},
                      hostGrid::Grid{D}, U, V, ws, exec) where {D} = nothing

function lowMachSubgridFields!(sgs::SubgridModel, problem, phys::LowMachNavierStokes{D},
                               hostGrid::Grid{D}, U, V, ws, exec) where {D}
  nc = hostGrid.nCells
  W  = alloc!(ws, nc, D)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : D
      W[c, k] = U[c, k]
    end
  end
  G   = velocityGradient!(alloc!(ws, nc, D, D), subgridGradient(problem.space), hostGrid, W, ws,
                          exec)
  C   = stageCoefficients(sgs, phys, phys, hostGrid, V, G, ws, exec, NoCache())
  E   = eddyViscosity!(sgs, phys, phys, hostGrid, V, V, G,
                       gridView(hostGrid, exec).needsGradient, ws, exec,
                       coefficientCache(C, NoCache()))
  E_f = faceEddyViscosity!(E, hostGrid, ws, exec)
  return SubgridFields(W, G, E, E_f, C)
end

# Add eddy viscosity E_f / number to a per-face diffusivity array.
addFaceEddy!(faces, ::Nothing, number, exec) = faces
function addFaceEddy!(faces, E_f, number, exec)
  invN = one(eltype(faces)) / convert(eltype(faces), number)
  forEachCell(exec, eachindex(faces)) do f
    faces[f] += E_f[f] * invN
  end
  return faces
end

# Set a model scalar's face diffusivity: molecular viscosity (+ eddy/sigmak for KEquation)
# or zero for non-diffused Lagrangian averages.
function lowMachModelScalarDiffusivity!(df, sgs::SubgridModel, muFace, E_f, exec)
  if !diffusesModelScalars(sgs)
    fill!(df, zero(eltype(df)))
    return df
  end
  invSig = sgs isa SubgridEnergyModel ? one(eltype(df)) / convert(eltype(df), sgs.sigmak) :
                                        zero(eltype(df))
  forEachCell(exec, eachindex(df)) do f
    df[f] = muFace[f] + (E_f === nothing ? zero(df[f]) : E_f[f] * invSig)
  end
  return df
end

function pimpleStep!(cache::PIMPLECache, scheme::PIMPLE, data, grid::Grid{D}, problem, exec,
                     dt::Float64, time) where {D}
  phys     = withThermodynamicPressure(problem.physics, cache.p0)
  L        = layout(phys)
  fg       = problem.space.faceGradient
  vc       = problem.space.velocityCorrection
  U, V, ws = data.U, data.V, data.ws
  T        = eltype(U)
  nc, nf   = grid.nCells, nComputedFaces(grid)
  ip, ih   = L.iP, L.ih
  NY       = nComposition(phys)
  NS       = nTransportedScalars(phys)
  sp       = speciesTransport(phys.transport)
  isMixDiff = sp isa SpeciesDiffusion
  isKin     = phys.source isa Kinetics
  w        = extrapolationRatio(scheme.timeDerivative, cache, grid, dt)
  wide     = assemblesWideSystem(scheme.pressureSolver)

  m = mark!(ws)
  U0       = alloc!(ws, nc, D)
  h0       = alloc!(ws, nc, 1)
  S0       = NS > 0 ? alloc!(ws, nc, NS) : nothing
  rho0     = alloc!(ws, nc)
  T0       = isKin ? alloc!(ws, nc) : nothing
  rhoIter  = alloc!(ws, nc)
  mdot0    = alloc!(ws, nf)
  vf0      = alloc!(ws, nf)
  mdot     = alloc!(ws, nf)
  mdotH    = alloc!(ws, nf)
  mdotC    = alloc!(ws, nf)
  mdotF    = alloc!(ws, nf)
  G        = alloc!(ws, nc, D)
  Gp       = alloc!(ws, nc, D)
  HA       = alloc!(ws, nc, D + 1)
  b        = alloc!(ws, nc)
  rhsBuf   = alloc!(ws, nc)
  y        = alloc!(ws, nc)
  Su       = alloc!(ws, nc, D)
  Sh       = alloc!(ws, nc, 1)
  Ss       = NS > 0 ? alloc!(ws, nc, 1) : nothing
  faceD    = isMixDiff ? alloc!(ws, nf, NY) : nothing
  nSor     = isMixDiff ? nLight(sp.soret) : 0
  faceSoret = nSor > 0 ? alloc!(ws, nf, nSor) : nothing
  Jexp     = isMixDiff ? alloc!(ws, nf, NY) : nothing
  qDiff    = isMixDiff ? alloc!(ws, nf) : nothing
  IR       = isKin ? alloc!(ws, nc, NY) : nothing
  YStar    = isKin ? alloc!(ws, nc, NY) : nothing
  YReact   = isKin ? alloc!(ws, nc, NY) : nothing
  fY       = isKin ? alloc!(ws, nc, NY) : nothing
  fh       = isKin ? alloc!(ws, nc) : nothing

  # Closed domain: initialize total conserved mass on first step.
  p0Start = cache.p0
  if cache.closed && !cache.massInitialized
    cache.totalMass       = domainMass(V, L.irho, grid, exec)
    cache.previousMass    = cache.totalMass
    cache.massInitialized = true
  end
  massStart = cache.totalMass

  copyto!(U0, view(U, :, 1:D))
  copyto!(h0, view(U, :, ih:ih))
  NS > 0 && copyto!(S0, view(U, :, L.iS))
  forEachCell(exec, 1 : nc) do c
    rho0[c] = V[c, L.irho]
  end
  if isKin
    forEachCell(exec, 1 : nc) do c
      T0[c] = V[c, L.iT]
    end
    copyto!(IR, cache.previousIR)
  end
  copyto!(mdot0, cache.flux)
  lowMachFaceDensity!(cache.rhoFace, phys, grid, U, V, exec)
  interpolatedMassFlux!(vf0, grid, U0, cache.rhoFace, exec, fluxWeight(vc))

  if w === nothing
    a0, a1, a2 = 1.0 / dt, 1.0 / dt, 0.0
    rhoPrev = nothing
    oldU = VariableOldLevel(convert(T, a1), rho0, U0, mdot0, vf0)
    oldH = VariableOldLevel(convert(T, a1), rho0, h0, nothing, nothing)
    oldS = S0 === nothing ? nothing : VariableOldLevel(convert(T, a1), rho0, S0, nothing, nothing)
    copyto!(mdot, mdot0)
  else
    a0 = (1 + 2w) / ((1 + w) * dt)
    a1 = (1 + w) / dt
    a2 = w^2 / ((1 + w) * dt)
    rhoPrev = cache.previousDensity
    oldU = VariableOldLevels(convert(T, a1), rho0, U0, mdot0, vf0,
                             convert(T, a2), rhoPrev, cache.previousVelocity,
                             cache.previousFlux, cache.previousVelocityFlux)
    oldH = VariableOldLevels(convert(T, a1), rho0, h0, nothing, nothing,
                             convert(T, a2), rhoPrev, cache.previousEnthalpy, nothing, nothing)
    oldS = S0 === nothing ? nothing :
           VariableOldLevels(convert(T, a1), rho0, S0, nothing, nothing,
                             convert(T, a2), rhoPrev, cache.previousScalars, nothing, nothing)
    extrapolate!(mdot, mdot0, cache.previousFlux, w, exec)
  end

  sgs = subgridModel(phys)
  NK  = nModelScalars(phys)
  nYS = NY + nPassive(phys)

  for outer = 1 : scheme.outerCorrectors
    outerMark = mark!(ws)
    p0Iter    = cache.p0
    forEachCell(exec, 1 : nc) do c
      rhoIter[c] = V[c, L.irho]
    end
    # The pass's operators convect with its starting mass flux, which the
    # pressure correctors go on to correct, so they hold a copy of it.
    copyto!(cache.convecting, mdot)

    # 1. Face properties, subgrid eddy viscosity, wall models, diffusivities, and
    #    mixture cross-diffusion fluxes.
    eddy = lowMachSubgridFields!(sgs, problem, phys, grid, U, V, ws, exec)
    E_f  = eddyFace(eddy)
    lowMachFaceProperties!(cache.viscosity, cache.enthalpyDiffusivity, phys, grid, U, V, exec)
    lowMachFaceDensity!(cache.rhoFace, phys, grid, U, V, exec)
    if E_f !== nothing
      addFaceEddy!(cache.viscosity, E_f, one(T), exec)
      addFaceEddy!(cache.enthalpyDiffusivity, E_f, phys.Prt, exec)
    end
    modelledWallViscosity!(cache.viscosity, phys, grid, U, V, exec)
    modelledWallEnthalpyDiffusivity!(cache.enthalpyDiffusivity, phys, grid, U, V, exec)
    if isMixDiff
      lowMachMixtureDiffusivities!(faceD, faceSoret, sp, cache.scalarDiffusivities, phys, grid,
                                   U, V, cache.rhoFace, cache.enthalpyDiffusivity, exec)
      if E_f !== nothing
        sctSp = convert(T, sp.Sct)
        for k = 1 : NY
          addFaceEddy!(cache.scalarDiffusivities[k], E_f, sctSp, exec)
          df = cache.scalarDiffusivities[k]
          forEachCell(exec, 1 : nf) do f
            faceD[f, k] = df[f]
          end
        end
      end
      # Passive scalars (if any) still get their own diffusivities (+ eddy/Sct).
      for j = 1 : nPassive(phys)
        kappa = phys.diffusivity[j]
        df    = cache.scalarDiffusivities[NY + j]
        forEachCell(exec, 1 : nf) do f
          df[f] = cache.rhoFace[f] * kappa
        end
        E_f === nothing || addFaceEddy!(df, E_f, pick(phys.Sct, j), exec)
      end
      lowMachMixtureFluxes!(Jexp, qDiff, sp, phys, problem.space, cache.enthalpy, grid, U, V,
                            cache.enthalpyDiffusivity, faceD, faceSoret, ws, exec)
    elseif NS > 0
      lowMachScalarDiffusivities!(cache.scalarDiffusivities, phys, grid, U, V,
                                  cache.rhoFace, cache.enthalpyDiffusivity, exec)
      if E_f !== nothing
        for j = 1 : nYS
          addFaceEddy!(cache.scalarDiffusivities[j], E_f, lowMachTurbulentSchmidt(phys, j), exec)
        end
      end
    end
    if NK > 0
      for mIdx = 1 : NK
        lowMachModelScalarDiffusivity!(cache.scalarDiffusivities[nYS + mIdx], sgs,
                                       cache.viscosity, E_f, exec)
      end
    end
    fillTimeWeight!(cache.sigma, problem.space.scalarConvection.form, V, L.irho, rho0, rhoPrev,
                    a0, a1, a2, grid, exec)

    # 1a. Total enthalpy solve (no chemical source term; includes differential
    #     diffusion, Danckwerts inflow, and closed-domain dp0/dt).
    fill!(cache.enthalpySink, zero(T))
    lowMachScalarExplicit!(Sh, problem.space, grid, U, ih, mdot, cache.enthalpyDiffusivity, ws,
                           exec)
    if isMixDiff
      addFaceEnthalpyFlux!(Sh, qDiff, grid, exec)
    elseif NY > 0
      addEnthalpyDifferentialDiffusion!(Sh, phys, problem.space, cache.enthalpy, grid, U,
                                        cache.enthalpyDiffusivity, cache.scalarDiffusivities,
                                        ws, exec)
    end
    addDanckwertsInflow!(Sh, cache.enthalpySink, grid, phys, mdot, 0, exec)
    if cache.closed
      dp0Dt = a0 * cache.p0 - a1 * p0Start + (w === nothing ? 0.0 : a2 * cache.previousP0)
      dp0Dt != 0.0 && addCompressionWork!(Sh, dp0Dt, grid, exec)
    end
    reweight!(cache.enthalpy, cache.sigma, cache.convecting)
    invalidate!(cache.enthalpyCache)
    hRhs = enthalpyGhostConstants!(rhsBuf, cache.enthalpy.rhs, grid, U, phys, exec)
    scalarRhs!(b, hRhs, oldH, Sh, 1, grid, exec)
    solve!(view(U, :, ih), scheme.scalarSolver, cache.enthalpyCache, cache.enthalpy, b, ws)

    # 1b. Species, passive scalars, and subgrid model scalars.
    for j = 1 : NS
      col  = L.iS[j]
      op   = cache.scalars[j]
      sink = cache.scalarSinks[j]
      fill!(sink, zero(T))
      lowMachScalarExplicit!(Ss, problem.space, grid, U, col, mdot, cache.scalarDiffusivities[j],
                             ws, exec)
      if j <= NY
        isMixDiff && addFaceSpeciesFlux!(Ss, Jexp, j, grid, exec)
        addDanckwertsInflow!(Ss, sink, grid, phys, mdot, j, exec)
        if phys.source isa OneStepReaction
          addOneStepReaction!(Ss, sink, phys.source, phys, grid, V, exec)
        elseif isKin
          addEffectiveRate!(Ss, IR, j, grid, exec)
        end
      elseif j > nYS
        addLowMachModelScalarSource!(Ss, sgs, eddy, phys, grid, U, V, j - nYS, exec)
        addLowMachModelScalarSink!(sink, sgs, phys, grid, V, S0,
                                   w === nothing ? nothing : cache.previousScalars,
                                   w, j, modelCoefficients(eddy), exec)
      end
      reweight!(op, cache.sigma, cache.convecting)
      invalidate!(cache.scalarCaches[j])
      singleScalarRhs!(b, op.rhs, oldS, Ss, j, grid, exec)
      solve!(view(U, :, col), scheme.scalarSolver, cache.scalarCaches[j], op, b, ws)
    end
    if NK > 0
      checkFailure(grid, modelConstraint!(sgs, phys, U, ownedMask(grid, exec), exec),
                   "the subgrid model's bounds")
    end

    # 1c. Detailed chemistry: forced IsobaricReactor integration from (Y0, T0)
    #     updating effective reaction rate IR and post-reaction mass fractions.
    if isKin
      copyto!(YStar, view(U, :, L.iY))
      computeReactorForcing!(fY, fh, YStar, U, h0, V, rho0, cache.sigma, oldS, IR, ih, L.irho,
                             dt, grid, exec)
      fail = reactCellsIsobaric!(scheme.stiffIntegrator, phys.source, phys.thermo, cache.p0,
                                 YReact, S0, T0, fY, fh, dt, cache.substep, grid, ws, exec;
                                 skipTolerance = scheme.chemistrySkipTolerance, cost = cache.reactionCost,
                                 sharing = scheme.sharing)
      checkFailure(grid, fail, "the isobaric chemistry reactor")
      applyReactorUpdate!(U, IR, YReact, YStar, cache.sigma, first(L.iY), grid, exec)
    end

    updateState!(grid, U, V, time, phys, ws, exec)

    # Closed domain: update uniform thermodynamic pressure p0 from exact mass
    # conservation p0 = M^{n+1} / int(dV / (R_mix T)) and refresh rho in V.
    dp0DtNow = 0.0
    if cache.closed
      mIn = boundaryMassInflow(grid, mdot, exec)
      mTarget = (a1 * massStart - (w === nothing ? 0.0 : a2 * cache.previousMass) + mIn) / a0
      cache.totalMass = mTarget
      cache.p0 = mTarget / inverseRTIntegral(phys, V, grid, exec)
      phys = withThermodynamicPressure(problem.physics, cache.p0)
      updateState!(grid, U, V, time, phys, ws, exec)
      dp0DtNow = a0 * cache.p0 - a1 * p0Start + (w === nothing ? 0.0 : a2 * cache.previousP0)
    end

    # Under DilatationContinuity, compute S_dil using the exact mdot that solved h and Y.
    Sdil = scheme.continuity isa DilatationContinuity ?
           computeDilatation!(alloc!(ws, nc), scheme.continuity, phys, problem.space, U, V,
                              oldH, oldS, rho0, rhoPrev, a1, a2, dp0DtNow, mdot, dt, grid, ws,
                              exec) : nothing

    drho   = relativeDensityChange(V, L.irho, rhoIter, grid, exec)
    dp0Rel = abs(cache.p0 - p0Iter) / max(cache.p0, floatmin(Float64))

    # 2. Refresh properties, eddy viscosity, wall models, and face density from the updated state.
    lowMachFaceProperties!(cache.viscosity, cache.enthalpyDiffusivity, phys, grid, U, V, exec)
    lowMachFaceDensity!(cache.rhoFace, phys, grid, U, V, exec)
    if E_f !== nothing
      addFaceEddy!(cache.viscosity, E_f, one(T), exec)
      addFaceEddy!(cache.enthalpyDiffusivity, E_f, phys.Prt, exec)
    end
    modelledWallViscosity!(cache.viscosity, phys, grid, U, V, exec)
    modelledWallEnthalpyDiffusivity!(cache.enthalpyDiffusivity, phys, grid, U, V, exec)

    # 3. Momentum predictor.
    fillTimeWeight!(cache.sigma, problem.space.convection.form, V, L.irho, rho0, rhoPrev,
                    a0, a1, a2, grid, exec)
    lowMachMomentumSource!(Su, problem.space, grid, U, mdot, cache.viscosity, phys, ws, exec)
    SuEff = lowMachBodyForce(Su, phys.force, vc, grid, ws, exec)
    qF    = lowMachForceFaceFlux(nothing, phys.force, vc, problem.space, cache.pressure, grid, V,
                                 L.irho, ws, exec)
    for k = 1:D
      reweight!(cache.momentum[k], cache.sigma, cache.convecting)
      invalidate!(cache.momentumCaches[k])
    end
    invalidate!(cache.pressureCache)

    predictorGradient!(G, vc, problem.space, grid, U, ip, qF, cache.pressure, phys, ws, exec)
    if scheme.momentumPredictor
      for k = 1:D
        s = cache.shares[k]
        momentumRhs!(b, ghostConstants(cache, k, U, grid, phys, ws, exec), oldU, G, SuEff, k,
                     grid, exec)
        solve!(view(U, :, k), scheme.momentumSolver, cache.momentumCaches[s],
               cache.momentum[s], b, ws)
      end
      updateState!(grid, U, V, time, phys, ws, exec)
    end

    # 4. Inner PISO pressure-velocity correctors.
    momentumCoupling!(HA, cache.momentum[1], cache.faceWeight, grid, exec)
    pimplePressureCorrector!(scheme.continuity, cache, scheme, problem, phys, grid, U, V,
                             oldU, SuEff, qF, HA, G, Gp, b, y, mdot, mdotH, mdotC, mdotF,
                             rho0, rhoPrev, a0, a1, a2, Sdil, wide, time, ws, exec)

    release!(ws, outerMark)
    outer >= 2 && drho <= scheme.outerTolerance && dp0Rel <= scheme.outerTolerance && break
  end

  keepPreviousLowMach!(scheme.timeDerivative, cache, grid, U0, h0, S0, rho0, mdot0, vf0, p0Start,
                       massStart, dt, exec)
  isKin && copyto!(cache.previousIR, IR)
  copyto!(cache.flux, mdot)
  release!(ws, m)
  return
end

function pimplePressureCorrector!(::MassFluxContinuity, cache, scheme, problem, phys,
                                  grid::Grid{D}, U, V, oldU, SuEff, qF, HA, G, Gp, b, y,
                                  mdot, mdotH, mdotC, mdotF, rho0, rhoPrev, a0, a1, a2,
                                  ::Nothing, wide::Bool, time, ws, exec) where {D}
  L  = layout(phys)
  ip = L.iP
  fg = problem.space.faceGradient
  vc = problem.space.velocityCorrection
  for corr = 1 : scheme.correctors
    for k = 1:D
      op = cache.momentum[cache.shares[k]]
      applyOperator!(y, view(U, :, k), op, ws)
      momentumHbyA!(HA, k, y, U, oldU, SuEff, op, grid, exec)
    end
    exchangeHalo!(grid, HA, ws, exec)

    if corr == 1
      faceCoefficient!(cache.rAUFace, grid, HA, ip, exec)
      scaleFaceCoefficient!(cache.coef, cache.rhoFace, cache.rAUFace, exec)
      reweight!(cache.pressure, cache.coef)
    end

    predictedMassFlux!(mdotH, grid, HA, transientLevels(vc, oldU), cache.coef, cache.rhoFace,
                       phys, exec, fluxWeight(vc))
    mdotB = qF === nothing ? mdotH :
            withLowMachForceFlux!(mdotF, mdotH, qF, cache.coef, grid, phys, cache.rhoFace, exec)
    mdotP = mdotB
    for pass = 1 : nonOrthogonalPasses(fg, scheme)
      wide || (mdotP = pressureFlux!(mdotC, mdotB, fg, grid, cache.coef, Gp, U, ip, exec))
      lowMachPressureRhs!(b, cache.pressure, grid, mdotP, V, L.irho, rho0, rhoPrev,
                          a0, a1, a2, exec)
      solve!(view(U, :, ip), scheme.pressureSolver, cache.pressureCache, cache.pressure, b, ws)
      updateState!(grid, U, V, time, phys, ws, exec)
    end
    wide && (mdotP = pressureFlux!(mdotC, mdotB, fg, grid, cache.coef, Gp, U, ip, exec))

    correctMassFlux!(mdot, mdotP, grid, cache.pressure, U, ip, phys, cache.rhoFace, exec)
    correctCellVelocity!(vc, U, HA, G, mdot, mdotH, cache.coef, cache.pressure, problem.space,
                         grid, ip, ws, exec)
    updateState!(grid, U, V, time, phys, ws, exec)
  end
  return
end

function pimplePressureCorrector!(::DilatationContinuity, cache, scheme, problem, phys,
                                  grid::Grid{D}, U, V, oldU, SuEff, qF, HA, G, Gp, b, y,
                                  mdot, vfluxH, vfluxC, vfluxF, rho0, rhoPrev, a0, a1, a2,
                                  Sdil, wide::Bool, time, ws, exec) where {D}
  L  = layout(phys)
  ip = L.iP
  fg = problem.space.faceGradient
  vc = problem.space.velocityCorrection
  m  = mark!(ws)
  vflux = alloc!(ws, nComputedFaces(grid))
  for corr = 1 : scheme.correctors
    for k = 1:D
      op = cache.momentum[cache.shares[k]]
      applyOperator!(y, view(U, :, k), op, ws)
      momentumHbyA!(HA, k, y, U, oldU, SuEff, op, grid, exec)
    end
    exchangeHalo!(grid, HA, ws, exec)

    if corr == 1
      faceCoefficient!(cache.rAUFace, grid, HA, ip, exec)
      copyto!(cache.coef, cache.rAUFace)
      reweight!(cache.pressure, cache.coef)
    end

    predictedVolumetricFlux!(vfluxH, grid, HA, transientLevels(vc, oldU), cache.coef, phys, exec,
                             fluxWeight(vc))
    if cache.closed && corr == 1
      balanceClosedDilatation!(Sdil, grid, vfluxH, exec)
    end
    vfluxB = qF === nothing ? vfluxH :
             withVolumetricForceFlux!(vfluxF, vfluxH, qF, cache.coef, grid, phys, exec)
    vfluxP = vfluxB
    for pass = 1 : nonOrthogonalPasses(fg, scheme)
      wide || (vfluxP = pressureFlux!(vfluxC, vfluxB, fg, grid, cache.coef, Gp, U, ip, exec))
      dilatationPressureRhs!(b, cache.pressure, grid, vfluxP, Sdil, exec)
      solve!(view(U, :, ip), scheme.pressureSolver, cache.pressureCache, cache.pressure, b, ws)
      updateState!(grid, U, V, time, phys, ws, exec)
    end
    wide && (vfluxP = pressureFlux!(vfluxC, vfluxB, fg, grid, cache.coef, Gp, U, ip, exec))

    correctVolumetricFlux!(vflux, vfluxP, grid, cache.pressure, U, ip, phys, exec)
    correctCellVelocity!(vc, U, HA, G, vflux, vfluxH, cache.coef, cache.pressure, problem.space,
                         grid, ip, ws, exec)
    massFluxFromVolumetric!(mdot, cache.rhoFace, vflux, grid, phys, exec)
    updateState!(grid, U, V, time, phys, ws, exec)
  end
  release!(ws, m)
  return
end

function withLowMachForceFlux!(mdotB, mdotH, qF, coef, hostGrid, physics, rhoFace, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    mdotB[f] = mdotH[f] + coef[f] * qF[f]
  end
  imposeMassFluxes!(mdotB, hostGrid, physics, rhoFace, exec)
  return mdotB
end

keepPreviousLowMach!(::BackwardEuler, cache, grid, U0, h0, S0, rho0, mdot0, vf0, p0Start,
                     massStart, dt, exec) = nothing

function keepPreviousLowMach!(::BDF2, cache, grid, U0, h0, S0, rho0, mdot0, vf0, p0Start,
                              massStart, dt, exec)
  T = eltype(U0)
  size(cache.previousVelocity) == size(U0) ||
    (cache.previousVelocity = deviceStore(exec, zeros(T, size(U0))))
  size(cache.previousEnthalpy) == size(h0) ||
    (cache.previousEnthalpy = deviceStore(exec, zeros(T, size(h0))))
  if S0 !== nothing
    size(cache.previousScalars) == size(S0) ||
      (cache.previousScalars = deviceStore(exec, zeros(T, size(S0))))
    copyto!(cache.previousScalars, S0)
  end
  length(cache.previousDensity) == length(rho0) ||
    (cache.previousDensity = deviceStore(exec, zeros(T, length(rho0))))
  length(cache.previousFlux) == length(mdot0) ||
    (cache.previousFlux = deviceStore(exec, zeros(T, length(mdot0))))
  length(cache.previousVelocityFlux) == length(vf0) ||
    (cache.previousVelocityFlux = deviceStore(exec, zeros(T, length(vf0))))
  copyto!(cache.previousVelocity, U0)
  copyto!(cache.previousEnthalpy, h0)
  copyto!(cache.previousDensity, rho0)
  copyto!(cache.previousFlux, mdot0)
  copyto!(cache.previousVelocityFlux, vf0)
  cache.previousP0   = p0Start
  cache.previousMass = massStart
  cache.previousStep = dt
  cache.previousMesh = grid.mesh
  return
end
