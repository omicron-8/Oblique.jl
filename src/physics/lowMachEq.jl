# The low-Mach Navier-Stokes equations in 1, 2 and 3 dimensions: density varies
# with temperature and composition through a spatially uniform thermodynamic
# pressure p0(t), while the hydrodynamic pressure p enforces mass continuity
# without acoustic waves.
#
# State layout in U (primitive variables, nv = D + 2 + NY + NZ + NK):
#   iu = 1:D, iP = D + 1, ih = D + 2,
#   iY = (D+3):(D+2+NY), iZ = (D+3+NY):(D+2+NY+NZ), iK = (D+3+NY+NZ):nv
# Primitive layout in V (np = nv + 2):
#   1:nv repeat U, followed by irho = nv + 1 and iT = nv + 2.

@inline lowMachComposition(::IdealGas) = 0
@inline lowMachComposition(::OneStepReacIdealGas) = 1
@inline lowMachComposition(::IdealGasMixture{N}) where {N} = N

"""
    LowMachNavierStokes(; dim, thermo, referencePressure = 101325.0,
                        source = NoSource(), transport = Inviscid(),
                        passiveScalars = 0, diffusivity = 0.0,
                        Sct = 0.7, Prt = 0.9, force = NoForce())

The low-Mach Navier-Stokes equations in `dim` dimensions (`1`, `2` or `3`):
pressure is split into a spatially uniform thermodynamic pressure `p0` (starting
at `referencePressure`, in Pa) that enters the equation of state `thermo` and
transport/kinetics properties, and a hydrodynamic pressure `p` that enforces
continuity without acoustic waves. Total enthalpy `h` is solved as the energy
variable.

`U` holds `(u..., p, h, Y..., Z..., K...)`, and `V` repeats `U` followed by
`rho` (`layout(physics).irho`) and `T` (`layout(physics).iT`). Its space is
`PressureVelocityFV`, its scheme `PIMPLE`.
"""
struct LowMachNavierStokes{D,NY,NZ,NK,T,TM<:ThermoModel,SM<:SourceModel,TR<:TransportModel,
                           BF<:BodyForce}
  thermo            :: TM
  referencePressure :: T                # thermodynamic pressure p0, Pa
  source            :: SM
  transport         :: TR
  diffusivity       :: SmallVec{NZ,T}   # each passive scalar's diffusivity, m^2/s
  Sct               :: SmallVec{NZ,T}   # each passive scalar's turbulent Schmidt number
  Prt               :: T                # enthalpy turbulent Prandtl number
  force             :: BF
end
launchConverted!(LowMachNavierStokes)

function LowMachNavierStokes(; dim::Integer, thermo::ThermoModel,
                             referencePressure::Real = 101325.0,
                             source::SourceModel = NoSource(),
                             transport::TransportModel = Inviscid(),
                             passiveScalars::Integer = 0, diffusivity = 0.0,
                             Sct = 0.7, Prt::Real = 0.9,
                             force::BodyForce = NoForce())
  1 <= dim <= 3 || error("LowMachNavierStokes: dim is 1, 2 or 3, not ", dim, ".")
  referencePressure > 0 ||
    error("LowMachNavierStokes: referencePressure must be positive, not ", referencePressure, ".")
  passiveScalars >= 0 ||
    error("LowMachNavierStokes: passiveScalars cannot be negative, not ", passiveScalars, ".")
  D, NY, NZ = Int(dim), lowMachComposition(thermo), Int(passiveScalars)
  kappa = lowMachScalarValues(diffusivity, NZ, "diffusivity")
  all(k -> k >= 0, kappa) ||
    error("LowMachNavierStokes: a passive scalar's diffusivity may not be negative.")
  schmidt = lowMachScalarValues(Sct, NZ, "Sct")
  all(s -> s > 0, schmidt) ||
    error("LowMachNavierStokes: a turbulent Schmidt number Sct must be positive.")
  Prt > 0 || error("LowMachNavierStokes: the turbulent Prandtl number Prt must be positive.")
  checkForce(force, D)
  checkLowMachTransport(transport, thermo, NY)
  checkLowMachSource(source, thermo, NY)
  NK = nModelScalars(subgridModel(transport))
  return LowMachNavierStokes{D,NY,NZ,NK,Float64,typeof(thermo),typeof(source),typeof(transport),
                             typeof(force)}(
           thermo, Float64(referencePressure), source, transport,
           convert(SmallVec{NZ,Float64}, kappa), convert(SmallVec{NZ,Float64}, schmidt),
           Float64(Prt), force)
end

lowMachScalarValues(x::Real, NZ, name) = fill(Float64(x), NZ)
function lowMachScalarValues(x::AbstractVector, NZ, name)
  length(x) == NZ ||
    error("LowMachNavierStokes: ", name, " has ", length(x), " value(s) for ", NZ,
          " passive scalar(s).")
  return Float64.(x)
end

checkLowMachTransport(::Inviscid, thermo, NY) = nothing
function checkLowMachTransport(m::NewtonianFluid, thermo, NY)
  m.law isa MixtureViscosity && checkMixtureFits(m.law.fits, (thermo = thermo,), "MixtureViscosity")
  m.conduction isa MixtureConductivity &&
    checkMixtureFits(m.conduction.fits, (thermo = thermo,), "MixtureConductivity")
  return nothing
end
checkLowMachTransport(::FickianDiffusion, thermo, NY) = nothing
function checkLowMachTransport(m::SpeciesDiffusion, thermo, NY)
  NY > 0 || error("LowMachNavierStokes: ", nameof(typeof(m)), " requires a reacting mixture gas.")
  checkSpeciesDiffusivities(m.diffusivities, (thermo = thermo,))
  m.soret === nothing || length(m.soret.molarMass) == NY ||
    error("The thermal diffusion ratios hold ", length(m.soret.molarMass),
          " species and the gas ", NY, ".")
  return nothing
end
function checkLowMachTransport(m::CompositeTransport, thermo, NY)
  for part in m.members
    checkLowMachTransport(part, thermo, NY)
  end
  return nothing
end
checkLowMachTransport(m::TransportModel, thermo, NY) =
  error("LowMachNavierStokes: unsupported transport model ", nameof(typeof(m)), ".")

checkLowMachSource(::NoSource, thermo, NY) = nothing
function checkLowMachSource(::OneStepReaction, thermo, NY)
  thermo isa OneStepReacIdealGas ||
    error("LowMachNavierStokes: OneStepReaction requires OneStepReacIdealGas.")
  return nothing
end
function checkLowMachSource(s::Kinetics, thermo, NY)
  thermo isa IdealGasMixture ||
    error("LowMachNavierStokes: Kinetics requires IdealGasMixture.")
  s.gasSignature == thermo.signature ||
    error("LowMachNavierStokes: Kinetics and IdealGasMixture were built from different mechanisms.")
  return nothing
end
checkLowMachSource(s::SourceModel, thermo, NY) =
  error("LowMachNavierStokes: unsupported source model ", nameof(typeof(s)), ".")

function withFloatType(::Type{T}, p::LowMachNavierStokes{D,NY,NZ,NK}) where {T,D,NY,NZ,NK}
  th = withFloatType(T, p.thermo)
  sm = withFloatType(T, p.source)
  tr = withFloatType(T, p.transport)
  bf = withFloatType(T, p.force)
  return LowMachNavierStokes{D,NY,NZ,NK,T,typeof(th),typeof(sm),typeof(tr),typeof(bf)}(
           th, convert(T, p.referencePressure), sm, tr,
           convert(SmallVec{NZ,T}, p.diffusivity), convert(SmallVec{NZ,T}, p.Sct),
           convert(T, p.Prt), bf)
end

function withStorage(like, p::LowMachNavierStokes{D,NY,NZ,NK,T}) where {D,NY,NZ,NK,T}
  th = withStorage(like, p.thermo)
  sm = withStorage(like, p.source)
  tr = withStorage(like, p.transport)
  return LowMachNavierStokes{D,NY,NZ,NK,T,typeof(th),typeof(sm),typeof(tr),typeof(p.force)}(
           th, p.referencePressure, sm, tr, p.diffusivity, p.Sct, p.Prt, p.force)
end

@inline function withThermodynamicPressure(p::LowMachNavierStokes{D,NY,NZ,NK,T,TM,SM,TR,BF},
                                           p0::Real) where {D,NY,NZ,NK,T,TM,SM,TR,BF}
  return LowMachNavierStokes{D,NY,NZ,NK,T,TM,SM,TR,BF}(
           p.thermo, convert(T, p0), p.source, p.transport, p.diffusivity, p.Sct, p.Prt, p.force)
end

@inline function lowMachLayout(D, NY, NZ, NK)
  nv = D + 2 + NY + NZ + NK
  return (nv = nv, np = nv + 2,
          iu = 1:D, iP = D + 1, ih = D + 2,
          iY = (D + 3):(D + 2 + NY),
          iZ = (D + 3 + NY):(D + 2 + NY + NZ),
          iK = (D + 3 + NY + NZ):(D + 2 + NY + NZ + NK),
          iS = (D + 3):(D + 2 + NY + NZ + NK),
          irho = nv + 1, iT = nv + 2)
end

@inline layout(::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK} =
  lowMachLayout(D, NY, NZ, NK)

@inline nVars(::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK} = D + 2 + NY + NZ + NK
@inline nPrims(::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK} = D + 4 + NY + NZ + NK
@inline nComposition(::LowMachNavierStokes{D,NY}) where {D,NY} = NY
@inline nPassive(::LowMachNavierStokes{D,NY,NZ}) where {D,NY,NZ} = NZ
@inline nModelScalars(::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK} = NK
@inline nTransportedScalars(::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK} = NY + NZ + NK
@inline transportModel(p::LowMachNavierStokes) = p.transport
@inline physicsSource(p::LowMachNavierStokes) = p.source
@inline subgridModel(p::LowMachNavierStokes) = subgridModel(p.transport)

# Primitive vector V from state U: repeats U in 1:nv, then appends rho and T.
# A mirrored cold-wall ghost may hold a negative enthalpy; its density is
# zeroed so it never divides by zero, while face properties evaluate at the
# face's own positive enthalpy.
@inline function primitives(p::LowMachNavierStokes{D,NY,NZ,NK},
                            u::SmallVec{NV,T}) where {D,NY,NZ,NK,NV,T}
  L = layout(p)
  Y = SmallVec(k -> u[L.iY[k]], Val(NY))
  Tcell = temperatureFromH(p.thermo; h = u[L.ih], Y = Y)
  rho   = Tcell > zero(Tcell) ? density(p.thermo; p = p.referencePressure, T = Tcell, Y = Y) :
                                zero(Tcell)
  return SmallVec(k -> k <= NV ? u[k] : (k == NV + 1 ? rho : Tcell), Val(NV + 2))
end

# Check temperature, density and composition bounds on owned cells after each step.
function constrainU!(p::LowMachNavierStokes{D,NY}, U, mask, exec) where {D,NY}
  L  = layout(p)
  th = p.thermo
  fail = reduceChunks(mergeFailure, SolverFailure(), exec, size(U, 1)) do lo, hi, _
    fl = SolverFailure()
    for c = lo : hi
      mask[c] || continue
      constrainLowMachComposition!(th, U, L, c)
      h = U[c, L.ih]
      if !isfinite(h)
        fl = recordFailure(fl, NONFINITE_STATE, c, h)
        continue
      end
      Y = SmallVec(k -> U[c, L.iY[k]], Val(NY))
      Tcell = temperatureFromH(th; h = h, Y = Y)
      if !isfinite(Tcell)
        fl = recordFailure(fl, NONFINITE_STATE, c, Tcell)
      elseif Tcell <= zero(Tcell)
        fl = recordFailure(fl, NEGATIVE_DENSITY, c, Tcell)
      end
    end
    return fl
  end
  return mergeFailure(fail, modelConstraint!(subgridModel(p), p, U, mask, exec))
end

@inline constrainLowMachComposition!(::IdealGas, U, L, c) = nothing
@inline function constrainLowMachComposition!(::OneStepReacIdealGas, U, L, c)
  y = U[c, L.iY[1]]
  U[c, L.iY[1]] = clamp(y, zero(y), one(y))
  return
end
@inline function constrainLowMachComposition!(::IdealGasMixture{N}, U, L, c) where {N}
  z = zero(U[c, L.iY[1]])
  s = z
  for k = 1 : N
    yk = max(U[c, L.iY[k]], z)
    U[c, L.iY[k]] = yk
    s += yk
  end
  if s > z
    invS = one(z) / s
    for k = 1 : N
      U[c, L.iY[k]] *= invS
    end
  end
  return
end

# Extract the NewtonianFluid or species-diffusion member of a transport model.
@inline fluidTransport(::Inviscid) = nothing
@inline fluidTransport(m::NewtonianFluid) = m
@inline fluidTransport(::TransportModel) = nothing
@inline fluidTransport(m::CompositeTransport) = findFluidTransport(m.members)
@inline findFluidTransport(::Tuple{}) = nothing
@inline findFluidTransport(t::Tuple) =
  first(t) isa NewtonianFluid ? first(t) : findFluidTransport(Base.tail(t))

@inline speciesTransport(::Inviscid) = nothing
@inline speciesTransport(m::FickianDiffusion) = m
@inline speciesTransport(m::SpeciesDiffusion) = m
@inline speciesTransport(::TransportModel) = nothing
@inline speciesTransport(m::CompositeTransport) = findSpeciesTransport(m.members)
@inline findSpeciesTransport(::Tuple{}) = nothing
@inline findSpeciesTransport(t::Tuple) =
  (first(t) isa FickianDiffusion || first(t) isa SpeciesDiffusion) ? first(t) :
  findSpeciesTransport(Base.tail(t))

# Bulk viscosity of the transport model (zero without a NewtonianFluid).
@inline fluidBulkViscosity(::Nothing, ::Type{T}) where {T} = zero(T)
@inline fluidBulkViscosity(m::NewtonianFluid, ::Type{T}) where {T} = convert(T, m.bulk)

# Face dynamic viscosity mu_f and enthalpy diffusivity (lambda/cp)_f on every
# computed face. Evaluated at each face's mean enthalpy and composition so
# boundary faces see the exact wall/inlet temperature even across steep walls.
function lowMachFaceProperties!(muFace, alphaFace, physics::LowMachNavierStokes{D,NY},
                                hostGrid::Grid{D}, U, V, exec) where {D,NY}
  fluid = fluidTransport(physics.transport)
  if fluid === nothing
    fill!(muFace, zero(eltype(muFace)))
    fill!(alphaFace, zero(eltype(alphaFace)))
    return
  end
  lowMachFluidFaceProperties!(muFace, alphaFace, fluid, physics, hostGrid, U, V, exec)
  return
end

function lowMachFluidFaceProperties!(muFace, alphaFace, fluid::NewtonianFluid,
                                     physics::LowMachNavierStokes{D,NY}, hostGrid::Grid{D},
                                     U, V, exec) where {D,NY}
  grid = gridView(hostGrid, exec)
  L    = layout(physics)
  th   = physics.thermo
  law  = fluid.law
  cond = fluid.conduction
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    Tf_type = eltype(muFace)
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      hf = (U[cL, L.ih] + U[cR, L.ih]) / 2
      Yf = SmallVec(k -> (U[cL, L.iY[k]] + U[cR, L.iY[k]]) / 2, Val(NY))
      Tf = temperatureFromH(th; h = hf, Y = Yf)
    else
      sL, sR = stateCell(grid, cL), stateCell(grid, cR)
      g  = convert(Tf_type, interpolationWeight(grid, f, cL, cR))
      Tf = V[sR, L.iT] + g * (V[sL, L.iT] - V[sR, L.iT])
      Yf = SmallVec(k -> V[sR, L.iY[k]] + g * (V[sL, L.iY[k]] - V[sR, L.iY[k]]), Val(NY))
    end
    mu = faceFluidViscosity(law, th, Tf, Yf)
    muFace[f] = mu
    alphaFace[f] = faceEnthalpyDiffusivity(cond, th, Tf, Yf, mu)
  end
  return
end

@inline faceFluidViscosity(law::ViscosityLaw, th, Tf, Yf) = viscosity(law, Tf)
@inline function faceFluidViscosity(law::MixtureViscosity, th, Tf, Yf)
  X, _ = moleFractions(law.fits, Yf)
  return mixtureViscosity(law.fits, Tf, X)
end
@inline faceEnthalpyDiffusivity(c::PrandtlConduction, th, Tf, Yf, mu) = mu / c.Pr
@inline function faceEnthalpyDiffusivity(c::MixtureConductivity, th, Tf, Yf, mu)
  X, _ = moleFractions(c.fits, Yf)
  return mixtureConductivity(c.fits, Tf, X) / cpEff(th; T = Tf, Y = Yf)
end

# Face density on every computed face: interpolated between cells on interior
# faces, and evaluated from EOS at the face's own enthalpy and composition on
# condition faces so isothermal walls and inlets carry exact boundary density.
function lowMachFaceDensity!(rhoFace, physics::LowMachNavierStokes{D,NY}, hostGrid::Grid{D},
                             U, V, exec) where {D,NY}
  grid = gridView(hostGrid, exec)
  L    = layout(physics)
  th   = physics.thermo
  p0   = physics.referencePressure
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      hf = (U[cL, L.ih] + U[cR, L.ih]) / 2
      Yf = SmallVec(k -> (U[cL, L.iY[k]] + U[cR, L.iY[k]]) / 2, Val(NY))
      Tf = temperatureFromH(th; h = hf, Y = Yf)
      rhoFace[f] = density(th; p = p0, T = Tf, Y = Yf)
    else
      sL, sR = stateCell(grid, cL), stateCell(grid, cR)
      g = oftype(p0, interpolationWeight(grid, f, cL, cR))
      rhoFace[f] = V[sR, L.irho] + g * (V[sL, L.irho] - V[sR, L.irho])
    end
  end
  return rhoFace
end

# Interpolated mass flux rho_f * (u_f . S_f) on every computed face.
function interpolatedMassFlux!(flux, hostGrid::Grid{D}, U, rhoFace, exec,
                               weight::F = interpolationWeight) where {D,F}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    flux[f] = rhoFace[f] * faceFluxOf(grid, f, U, 1, weight)
  end
  return flux
end

# Explicit part of the low-Mach momentum equation on owned cells, per unit
# volume: deferred convection (with mass flux and rho = 1), non-orthogonal
# viscous diffusion, and the variable-viscosity + dilatational viscous stress
# div(mu (grad u)^T + (bulk - 2 mu/3) (div u) I).
function lowMachMomentumSource!(S, space::PressureVelocityFV, hostGrid::Grid{D}, U, massFlux,
                                muFace, physics::LowMachNavierStokes{D}, ws, exec) where {D}
  nc = hostGrid.nCells
  T  = eltype(S)
  m  = mark!(ws)
  W  = alloc!(ws, nc, D)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : D
      W[c, k] = U[c, k]
    end
  end
  fill!(S, zero(T))
  convectionSource!(S, space.convection, space.gradient, hostGrid, W, massFlux, one(T), ws, exec)
  fluid = fluidTransport(physics.transport)
  if fluid !== nothing
    G = velocityGradient!(alloc!(ws, nc, D, D), subgridGradient(space), hostGrid, W, ws, exec)
    lowMachNonOrthogonalDiff!(S, space.faceGradient, hostGrid, G, muFace, exec)
    lowMachExtraStress!(S, hostGrid, W, G, muFace, fluidBulkViscosity(fluid, T), exec)
  end
  release!(ws, m)
  return S
end

# Non-orthogonal diffusive correction for a per-face diffusivity array 'gammaFace'
# using an already computed cell gradient G (size nc x nv x D).
lowMachNonOrthogonalDiff!(S, ::Uncorrected, hostGrid, G, gammaFace, exec) = nothing

function lowMachNonOrthogonalDiff!(S, ::Corrected, hostGrid::Grid{D}, G, gammaFace,
                                   exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  nv    = size(S, 2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    T   = eltype(S)
    vol = convert(T, cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      correctedFace(grid, f) || continue
      _, t   = faceGradientGeometry(grid, f, T)
      cL, cR = LCell(grid, f), RCell(grid, f)
      area   = convert(T, faceArea(grid, f))
      gf     = gammaFace[f]
      for k = 1 : nv
        corr = zero(T)
        for d = 1 : D
          corr += (G[cL, k, d] + G[cR, k, d]) / 2 * t[d]
        end
        S[c, k] -= gf * area * sgn * corr / vol
      end
    end
  end
  return S
end

# Transposed and dilatational viscous stress:
#   div(mu (grad u)^T + (bulk - 2 mu/3) (div u) I)
# summed into S on owned cells, per unit volume.
function lowMachExtraStress!(S, hostGrid::Grid{D}, W, G, muFace, bulk, exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    T   = eltype(S)
    vol = convert(T, cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      cL, cR = LCell(grid, f), RCell(grid, f)
      gL, gR = gradientCell(grid, cL), gradientCell(grid, cR)
      n      = convert(SmallVec{D,T}, faceNormal(grid, f))
      mu     = muFace[f]
      lam    = bulk - convert(T, 2) * mu / convert(T, 3)
      divu   = zero(T)
      tn     = SmallVec(ntuple(_ -> zero(T), Val(D)))
      for j = 1 : D
        gj   = faceGradientVector(grid, f, G, j, W[cL, j], W[cR, j], gL, gR)
        divu += gj[j]
        tn    = tn + n[j] * gj
      end
      area = convert(T, faceArea(grid, f))
      for k = 1 : D
        flux_k = mu * tn[k] + lam * divu * n[k]
        S[c, k] -= area * sgn * flux_k / vol
      end
    end
  end
  return S
end

# Explicit part of a single scalar or enthalpy column 'col' in U: deferred
# convection from space.scalarConvection and non-orthogonal diffusion with
# per-face diffusivity 'gammaFace'.
function lowMachScalarExplicit!(S, space::PressureVelocityFV, hostGrid::Grid{D}, U, col,
                                massFlux, gammaFace, ws, exec) where {D}
  nc = hostGrid.nCells
  T  = eltype(S)
  m  = mark!(ws)
  W  = alloc!(ws, nc, 1)
  forEachCell(exec, 1 : nc) do c
    W[c, 1] = U[c, col]
  end
  fill!(S, zero(T))
  convectionSource!(S, space.scalarConvection, space.gradient, hostGrid, W, massFlux, one(T),
                    ws, exec)
  if computesGradient(space.faceGradient)
    G = velocityGradient!(alloc!(ws, nc, 1, D), gradientScheme(space.faceGradient), hostGrid, W,
                          ws, exec)
    lowMachNonOrthogonalDiff!(S, space.faceGradient, hostGrid, G, gammaFace, exec)
  end
  release!(ws, m)
  return S
end

# Face diffusivities gamma_{S,j,f} = rho_f * D_{j,f} for composition species Y
# and passive scalars Z.
function lowMachScalarDiffusivities!(diffList, physics::LowMachNavierStokes{D,NY,NZ},
                                     hostGrid::Grid{D}, U, V, rhoFace, alphaFace,
                                     exec) where {D,NY,NZ}
  sp = speciesTransport(physics.transport)
  if NY > 0
    lowMachCompositionDiffusivities!(diffList, sp, physics, hostGrid, U, V, rhoFace, alphaFace, exec)
  end
  for j = 1 : NZ
    kappa = physics.diffusivity[j]
    df = diffList[NY + j]
    forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
      df[f] = rhoFace[f] * kappa
    end
  end
  return diffList
end

function lowMachCompositionDiffusivities!(diffList, ::Nothing, physics::LowMachNavierStokes{D,NY},
                                          hostGrid, U, V, rhoFace, alphaFace, exec) where {D,NY}
  for k = 1 : NY
    fill!(diffList[k], zero(eltype(diffList[k])))
  end
  return diffList
end

function lowMachCompositionDiffusivities!(diffList, sp::FickianDiffusion,
                                          physics::LowMachNavierStokes{D,NY},
                                          hostGrid, U, V, rhoFace, alphaFace, exec) where {D,NY}
  Df = sp.diffusivity
  for k = 1 : NY
    df = diffList[k]
    forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
      df[f] = rhoFace[f] * Df
    end
  end
  return diffList
end

function lowMachCompositionDiffusivities!(diffList, sp::SpeciesDiffusion{<:LewisDiffusivities},
                                          physics::LowMachNavierStokes{D,NY},
                                          hostGrid, U, V, rhoFace, alphaFace, exec) where {D,NY}
  invLe = sp.diffusivities.inverseLe
  for k = 1 : NY
    fac = convert(eltype(alphaFace), lewisFactor(invLe, k))
    df  = diffList[k]
    forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
      df[f] = alphaFace[f] * fac
    end
  end
  return diffList
end

function lowMachCompositionDiffusivities!(diffList, sp::SpeciesDiffusion{<:MixtureDiffusivities},
                                          physics::LowMachNavierStokes{D,NY},
                                          hostGrid::Grid{D}, U, V, rhoFace, alphaFace,
                                          exec) where {D,NY}
  # Populated via lowMachMixtureDiffusivities! into a single 2D face buffer and
  # copied into each species' operator diffusivity array.
  return diffList
end

# Populate 2D face array faceD (nf x NY) with gamma_{Y,k,f} = rho_f * D_{k,f},
# and optional faceSoret (nf x NL) with Theta_l / X_l, plus copy into diffList.
function lowMachMixtureDiffusivities!(faceD, faceSoret, sp::SpeciesDiffusion{<:MixtureDiffusivities},
                                      diffList, physics::LowMachNavierStokes{D,NY},
                                      hostGrid::Grid{D}, U, V, rhoFace, alphaFace,
                                      exec) where {D,NY}
  grid  = gridView(hostGrid, exec)
  L     = layout(physics)
  th    = physics.thermo
  p0    = physics.referencePressure
  fits  = sp.diffusivities.fits
  soret = sp.soret
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, 1 : nf) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      hf = (U[cL, L.ih] + U[cR, L.ih]) / 2
      Yf = SmallVec(k -> (U[cL, L.iY[k]] + U[cR, L.iY[k]]) / 2, Val(NY))
      Tf = temperatureFromH(th; h = hf, Y = Yf)
    else
      sL, sR = stateCell(grid, cL), stateCell(grid, cR)
      g  = oftype(p0, interpolationWeight(grid, f, cL, cR))
      Tf = V[sR, L.iT] + g * (V[sL, L.iT] - V[sR, L.iT])
      Yf = SmallVec(k -> V[sR, L.iY[k]] + g * (V[sL, L.iY[k]] - V[sR, L.iY[k]]), Val(NY))
    end
    X, Wm = moleFractions(fits, Yf)
    mixtureDiffusivities!(faceD, f, 0, fits, Tf, p0, X, Wm)
    rf = rhoFace[f]
    for k = 1 : NY
      faceD[f, k] *= rf
    end
    storeFaceSoret!(faceSoret, f, soret, Tf, X)
  end
  for k = 1 : NY
    df = diffList[k]
    forEachCell(exec, 1 : nf) do f
      df[f] = faceD[f, k]
    end
  end
  return faceD
end

function lowMachMixtureDiffusivities!(faceD, faceSoret, sp::SpeciesDiffusion{<:LewisDiffusivities},
                                      diffList, physics::LowMachNavierStokes{D,NY},
                                      hostGrid::Grid{D}, U, V, rhoFace, alphaFace,
                                      exec) where {D,NY}
  grid  = gridView(hostGrid, exec)
  L     = layout(physics)
  th    = physics.thermo
  p0    = physics.referencePressure
  invLe = sp.diffusivities.inverseLe
  soret = sp.soret
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, 1 : nf) do f
    af = alphaFace[f]
    for k = 1 : NY
      faceD[f, k] = af * oftype(af, lewisFactor(invLe, k))
    end
    if soret !== nothing
      cL, cR = LCell(grid, f), RCell(grid, f)
      if conditionGhost(grid, cL) || conditionGhost(grid, cR)
        hf = (U[cL, L.ih] + U[cR, L.ih]) / 2
        Yf = SmallVec(k -> (U[cL, L.iY[k]] + U[cR, L.iY[k]]) / 2, Val(NY))
        Tf = temperatureFromH(th; h = hf, Y = Yf)
      else
        sL, sR = stateCell(grid, cL), stateCell(grid, cR)
        g  = oftype(p0, interpolationWeight(grid, f, cL, cR))
        Tf = V[sR, L.iT] + g * (V[sL, L.iT] - V[sR, L.iT])
        Yf = SmallVec(k -> V[sR, L.iY[k]] + g * (V[sL, L.iY[k]] - V[sR, L.iY[k]]), Val(NY))
      end
      X = gasMoleFractions(soret, th, Yf)
      storeFaceSoret!(faceSoret, f, soret, Tf, X)
    end
  end
  for k = 1 : NY
    df = diffList[k]
    forEachCell(exec, 1 : nf) do f
      df[f] = faceD[f, k]
    end
  end
  return faceD
end

@inline storeFaceSoret!(::Nothing, f, ::Nothing, Tf, X) = nothing
@inline function storeFaceSoret!(faceSoret, f, r::ThermalDiffusionRatios{NL}, Tf, X) where {NL}
  fac = thermalDiffusionFactors(r, Tf, X)
  for l = 1 : NL
    faceSoret[f, l] = fac[l]
  end
  return
end

# Explicit Hirschfelder-Curtiss + Soret + Coffee-Heimerl correction-velocity
# fluxes into Jexp (nf x NY, non-Fickian species normal flux * A, kg/s) and
# exact enthalpy differential-diffusion flux into qDiff (nf, W).
# Zero on impermeable/Danckwerts/outlet condition faces (only non-zero on
# interior faces and Dirichlet StatedValues inflows).
function lowMachMixtureFluxes!(Jexp, qDiff, sp::SpeciesDiffusion, physics::LowMachNavierStokes{D,NY},
                               space, op, hostGrid::Grid{D}, U, V, alphaFace, faceD, faceSoret,
                               ws, exec) where {D,NY}
  grid  = gridView(hostGrid, exec)
  wts   = op.weights
  L     = layout(physics)
  th    = physics.thermo
  iW    = th.inverseW
  soret = sp.soret
  fg    = space.faceGradient
  nf    = nComputedFaces(hostGrid)
  p0    = physics.referencePressure
  m     = mark!(ws)
  GY, GT = mixtureFluxGradients(fg, hostGrid, U, V, L, soret, ws, exec, Val(NY))
  forEachCell(exec, 1 : nf) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      # Impermeable walls, outlets, and Danckwerts inflows carry zero extra
      # deferred species/differential-enthalpy flux across the ghost face.
      for k = 1 : NY
        Jexp[f, k] = zero(p0)
      end
      qDiff[f] = zero(p0)
      return
    end
    sL, sR = stateCell(grid, cL), stateCell(grid, cR)
    g   = oftype(p0, interpolationWeight(grid, f, cL, cR))
    wf  = oftype(p0, wts[f])
    Tf  = V[sR, L.iT] + g * (V[sL, L.iT] - V[sR, L.iT])
    Yf  = SmallVec(k -> V[sR, L.iY[k]] + g * (V[sL, L.iY[k]] - V[sR, L.iY[k]]), Val(NY))
    dY  = SmallVec(k -> wf * (U[cR, L.iY[k]] - U[cL, L.iY[k]]) +
                        nonOrthogonalMultiPart(fg, grid, f, GY, k, p0), Val(NY))
    moles, dMoles, totalY = zero(p0), zero(p0), zero(p0)
    for k = 1 : NY
      moles  += Yf[k] * iW[k]
      dMoles += dY[k] * iW[k]
      totalY += Yf[k]
    end
    GA = dMoles / moles
    dlnTA = soret === nothing ? zero(p0) :
            (wf * (V[sR, L.iT] - V[sL, L.iT]) + nonOrthogonalPart(fg, grid, f, GT, typeof(p0))) / Tf
    # First pass: Hirschfelder-Curtiss + Soret J0_k * A, and sum S_J = sum J0_k * A.
    SJ = zero(p0)
    for k = 1 : NY
      gk = faceD[f, k]
      j0 = -gk * (dY[k] - Yf[k] * GA)
      j0 = addFaceSoret(soret, j0, gk, Yf[k], faceSoret, f, k, dlnTA)
      Jexp[f, k] = j0
      SJ += j0
    end
    corr = SJ / totalY
    hk   = speciesEnthalpy(th, Tf, Yf)
    af   = alphaFace[f]
    qd   = zero(p0)
    for k = 1 : NY
      jk = Jexp[f, k] - Yf[k] * corr
      # Explicit non-Fickian part: J_k * A - (-gamma_k * dY_k/dn * A).
      Jexp[f, k] = jk + faceD[f, k] * dY[k]
      qd += hk[k] * (af * dY[k] + jk)
    end
    qDiff[f] = qd
  end
  release!(ws, m)
  return Jexp, qDiff
end

@inline nonOrthogonalMultiPart(::Uncorrected, grid, f, GY, k, proto) = zero(proto)
@inline function nonOrthogonalMultiPart(::Corrected, grid, f, GY, k, proto)
  correctedFace(grid, f) || return zero(proto)
  return oftype(proto, faceArea(grid, f)) * faceGradient(grid, f, GY, k).corr
end

mixtureFluxGradients(::Uncorrected, hostGrid, U, V, L, soret, ws, exec, ::Val) = (nothing, nothing)
function mixtureFluxGradients(fg::Corrected, hostGrid::Grid{D}, U, V, L, soret, ws, exec,
                              ::Val{NY}) where {D,NY}
  nc = hostGrid.nCells
  gs = gradientScheme(fg)
  WY = alloc!(ws, nc, NY)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : NY
      WY[c, k] = U[c, L.iY[k]]
    end
  end
  GY = velocityGradient!(alloc!(ws, nc, NY, D), gs, hostGrid, WY, ws, exec)
  GT = soret === nothing ? nothing :
       cellGradient!(alloc!(ws, nc, D), gs, hostGrid, V, L.iT, exec;
                     cells = gridView(hostGrid, exec).needsGradient)
  return (GY, GT)
end

@inline addFaceSoret(::Nothing, j0, gk, yk, faceSoret, f, k, dlnTA) = j0
@inline function addFaceSoret(r::ThermalDiffusionRatios{NL}, j0, gk, yk, faceSoret, f, k,
                              dlnTA) where {NL}
  for l = 1 : NL
    r.light[l] == k && (j0 -= gk * yk * faceSoret[f, l] * dlnTA)
  end
  return j0
end

# Gather explicit species flux Jexp[:, k] (kg/s) into Ss[:, 1] on owned cells:
#   -div(J_exp) = +(1/V_c) sum_f sgn * Jexp[f, k]  (sgn = -1 on LCell, +1 on RCell).
function addFaceSpeciesFlux!(Ss, Jexp, k::Int, hostGrid, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    acc = zero(Ss[c, 1])
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      acc += oftype(acc, sgn) * Jexp[f, k]
    end
    Ss[c, 1] += acc / oftype(acc, cellVolume(grid, c))
  end
  return Ss
end

# Gather enthalpy differential-diffusion flux qDiff (W) into Sh[:, 1] on owned cells:
#   -div(q_diff) = +(1/V_c) sum_f sgn * qDiff[f]  (sgn = -1 on LCell, +1 on RCell).
function addFaceEnthalpyFlux!(Sh, qDiff, hostGrid, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    acc = zero(Sh[c, 1])
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      acc += oftype(acc, sgn) * qDiff[f]
    end
    Sh[c, 1] += acc / oftype(acc, cellVolume(grid, c))
  end
  return Sh
end

# Explicit differential enthalpy diffusion flux:
#   div(sum_k h_k * (gamma_{Y,k} - lambda/cp) * grad Y_k)
# Uses the operator's own two-point weight A/d (plus non-orthogonal correction)
# so that at Le_k = 1 (gamma_{Y,k} == lambda/cp) it cancels identically to 0.
function addEnthalpyDifferentialDiffusion!(Sh, physics::LowMachNavierStokes{D,NY}, space, op,
                                           hostGrid::Grid{D}, U, alphaFace, diffList, ws,
                                           exec) where {D,NY}
  NY == 0 && return Sh
  sp = speciesTransport(physics.transport)
  sp === nothing && return Sh
  # Currently handles FickianDiffusion (and diagonal part of SpeciesDiffusion).
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  wts   = op.weights
  L     = layout(physics)
  th    = physics.thermo
  for k = 1 : NY
    dk = diffList[k]
    col = L.iY[k]
    m  = mark!(ws)
    Gc = computesGradient(space.faceGradient) ?
         cellGradient!(alloc!(ws, hostGrid.nCells, D), gradientScheme(space.faceGradient),
                       hostGrid, U, col, exec; cells = grid.needsGradient) : nothing
    forEachCell(exec, 1 : hostGrid.nCells) do c
      owned[c] || return
      T   = eltype(Sh)
      vol = convert(T, cellVolume(grid, c))
      acc = zero(T)
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        dGamma = dk[f] - alphaFace[f]
        dGamma == zero(T) && continue
        cL, cR = LCell(grid, f), RCell(grid, f)
        hf = (U[cL, L.ih] + U[cR, L.ih]) / 2
        Yf = SmallVec(j -> (U[cL, L.iY[j]] + U[cR, L.iY[j]]) / 2, Val(NY))
        Tf = temperatureFromH(th; h = hf, Y = Yf)
        hk = pick(speciesEnthalpy(th, Tf, Yf), k)
        dYdnA = convert(T, wts[f]) * (U[cR, col] - U[cL, col]) +
                nonOrthogonalPart(space.faceGradient, grid, f, Gc, T)
        acc -= sgn * hk * dGamma * dYdnA
      end
      Sh[c, 1] += acc / vol
    end
    release!(ws, m)
  end
  return Sh
end

# Point-implicit linearization of OneStepReaction:
#   omega = rho * A * exp(-Ta / T) * (1 - Y) = k_rxn - k_rxn * Y
# Adds k_rxn >= 0 to sink (diagonal dominance) and k_rxn to RHS S[:, 1],
# guaranteeing Y in [0, 1] unconditionally.
function addOneStepReaction!(S, sink, rxn::OneStepReaction, physics::LowMachNavierStokes,
                             hostGrid, V, exec)
  owned = ownedMask(hostGrid, exec)
  L     = layout(physics)
  A     = rxn.A
  Ta    = rxn.Ta
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rho   = V[c, L.irho]
    Tcell = V[c, L.iT]
    krxn  = rho * A * exp(-Ta / Tcell)
    sink[c] += krxn
    S[c, 1] += krxn
  end
  return S
end

# Variable-density gravity face flux:
#   qF_f = -((g . x_L + g . x_R) / 2) * (A d(rho)/dn)_f
# Zero on condition faces (where wall/inlet flux is imposed and outlet has
# d(rho)/dn = 0), avoiding reads of mirrored cold-wall ghosts.
function lowMachGravityFaceFlux!(qF, bf::Gravity{D}, space, op, hostGrid::Grid{D}, V, irho,
                                 ws, exec) where {D}
  m  = mark!(ws)
  Gc = alloc!(ws, hostGrid.nCells, D)
  computesGradient(space.faceGradient) &&
    cellGradient!(Gc, space.gradient, hostGrid, V, irho, exec;
                  cells = gridView(hostGrid, exec).needsGradient)
  faceNormalFlux!(qF, op, space.faceGradient, hostGrid, V, irho, Gc, exec)
  grid = gridView(hostGrid, exec)
  g    = bf.gravity
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      qF[f] = zero(qF[f])
    else
      xL = convert(typeof(g), valueLocation(grid, cL))
      xR = convert(typeof(g), valueLocation(grid, cR))
      qF[f] = -((dot(g, xL) + dot(g, xR)) / 2) * qF[f]
    end
  end
  release!(ws, m)
  return qF
end

@inline lowMachPressureOf(::BodyForce, p, rho, x) = p
@inline lowMachPressureOf(bf::Gravity, prgh, rho, x) =
  prgh + rho * dot(convert(typeof(x), bf.gravity), x)

equationSignature(problem::Problem{<:LowMachNavierStokes{D,NY,NZ,NK},<:PressureVelocityFV},
                  scheme, ::Type{T}, dim) where {D,NY,NZ,NK,T} = join((
  "LowMachNavierStokes", "dim $D", "composition $NY", "passive $NZ", "model $NK", "float $T",
  "thermo " * stableName(problem.physics.thermo),
  "source " * stableName(problem.physics.source),
  "transport " * stableName(problem.physics.transport),
  forceSignature(problem.physics.force)...,
  "PressureVelocityFV", "convection " * stableName(problem.space.convection),
  correctionSignature(problem.space.velocityCorrection)...,
  "scalarConvection " * stableName(problem.space.scalarConvection),
  "gradient " * stableName(problem.space.gradient),
  "faceGradient " * stableName(problem.space.faceGradient),
  "march " * stableName(scheme)), "; ")

# Surface loads on a named boundary: force from hydrodynamic pressure and
# viscous stress, and heat flux into the surface. Collective.
function surfaceLoads(problem::Problem{<:LowMachNavierStokes{D,NY},<:PressureVelocityFV},
                      grid::Grid, U, V, t, ws, exec, name::Symbol) where {D,NY}
  physics = problem.physics
  L       = layout(physics)
  fluid   = fluidTransport(physics.transport)
  group   = grid.boundaryGroup[name]
  nf      = nComputedFaces(grid)
  m       = mark!(ws)
  Gu      = velocityGradient!(alloc!(ws, grid.nCells, D, D), problem.space.gradient, grid,
                              view(U, :, 1:D), ws, exec)
  Gh_arr  = velocityGradient!(alloc!(ws, grid.nCells, 1, D), problem.space.gradient, grid,
                              view(U, :, L.ih:L.ih), ws, exec)
  Guh, Ghh, Uh, Vh = Array(Gu), Array(Gh_arr), Array(U), Array(V)
  release!(ws, m)

  mesh  = gridView(grid)
  th    = physics.thermo
  force = zeros(D)
  heat  = 0.0
  bulk  = fluidBulkViscosity(fluid, Float64)
  for ib = 1 : group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= nf && isOwned(grid, c)) || continue
    cL, cR = LCell(mesh, f), RCell(mesh, f)
    gL, gR = gradientCell(mesh, cL), gradientCell(mesh, cR)
    n = (cL == c ? 1.0 : -1.0) * faceNormal(mesh, f)
    A = faceArea(mesh, f)
    p = lowMachPressureOf(physics.force, Float64(Uh[c, L.iP]), Float64(Vh[c, L.irho]),
                          valueLocation(mesh, c))
    if fluid !== nothing
      hf   = 0.5 * (Float64(Uh[cL, L.ih]) + Float64(Uh[cR, L.ih]))
      Yf   = SmallVec(k -> 0.5 * (Float64(Uh[cL, L.iY[k]]) + Float64(Uh[cR, L.iY[k]])), Val(NY))
      Tf   = temperatureFromH(th; h = hf, Y = Yf)
      mu   = Float64(faceFluidViscosity(fluid.law, th, Tf, Yf))
      alph = Float64(faceEnthalpyDiffusivity(fluid.conduction, th, Tf, Yf, mu))
      grads = ntuple(k -> faceGradientVector(mesh, f, Guh, k, Uh[cL, k], Uh[cR, k], gL, gR), D)
      divu  = sum(grads[k][k] for k = 1 : D)
      for d = 1 : D
        stress = (bulk - 2 * mu / 3) * divu * n[d]
        for k = 1 : D
          stress += mu * (grads[d][k] + grads[k][d]) * n[k]
        end
        force[d] += A * (p * n[d] - stress)
      end
      gradh = faceGradientVector(mesh, f, Ghh, 1, Uh[cL, L.ih], Uh[cR, L.ih], gL, gR)
      # Heat flux into the surface: -(-k grad T . n) = +(lambda/cp) grad h . n (for single gas)
      # Wait: n points OUT of the fluid (INTO the surface), so q = -k grad T gives q.n = -k dT/dn.
      heat += A * (-alph * dot(gradh, n))
    else
      for d = 1 : D
        force[d] += A * p * n[d]
      end
    end
  end
  return (force = [globalSum(grid, x) for x in force], heat = globalSum(grid, heat))
end

# --- Subgrid-scale (LES) hooks for LowMachNavierStokes ----------------------------
@inline nTransportGradients(::LowMachNavierStokes{D}, ::LowMachNavierStokes) where {D} = D
@inline subgridVelocityGradient(::LowMachNavierStokes, ::LowMachNavierStokes, grads) =
  velocityGradientTensor(grads)
@inline dynamicEddyViscosity(p::LowMachNavierStokes, ::LowMachNavierStokes, u, v, grads, delta) =
  v[layout(p).irho] * eddyViscosity(subgridModel(p), subgridVelocityGradient(p, p, grads), delta)
@inline function subgridDensity(p::LowMachNavierStokes{D,NY}, u::SmallVec{N}) where {D,NY,N}
  L = layout(p)
  if N >= L.irho
    return u[L.irho]
  end
  Y = SmallVec(k -> u[L.iY[k]], Val(NY))
  T = temperatureFromH(p.thermo; h = u[L.ih], Y = Y)
  return density(p.thermo; p = p.referencePressure, T = T, Y = Y)
end
@inline subgridVelocity(::LowMachNavierStokes{D}, v) where {D} = SmallVec(d -> v[d], Val(D))
@inline subgridEnergy(p::LowMachNavierStokes, v) = v[layout(p).iK[1]]
@inline subgridEnergyColumn(p::LowMachNavierStokes) = layout(p).iK[1]
@inline modelScalarColumn(p::LowMachNavierStokes, i) = layout(p).iK[i]

@inline function subgridMolecularViscosity(p::LowMachNavierStokes{D,NY}, ::LowMachNavierStokes,
                                           v) where {D,NY}
  fluid = fluidTransport(p.transport)
  fluid === nothing && return zero(v[1])
  L  = layout(p)
  Tc = v[L.iT]
  Yc = SmallVec(k -> v[L.iY[k]], Val(NY))
  return faceFluidViscosity(fluid.law, p.thermo, Tc, Yc)
end

@inline function lowMachTurbulentSchmidt(p::LowMachNavierStokes{D,NY,NZ}, j::Int) where {D,NY,NZ}
  if j <= NY
    sp = speciesTransport(p.transport)
    return sp === nothing ? p.Prt : convert(typeof(p.Prt), sp.Sct)
  elseif j <= NY + NZ
    return pick(p.Sct, j - NY)
  else
    sgs = subgridModel(p)
    return sgs isa SubgridEnergyModel ? convert(typeof(p.Prt), sgs.sigmak) : one(p.Prt)
  end
end

# Explicit source and implicit diagonal sink for model scalars (KEquation /
# DynamicKEquation / LagrangianSmagorinsky) on owned cells.
function addLowMachModelScalarSource!(Ss, ::SubgridModel, fields, physics, hostGrid, U, V,
                                      mIdx::Int, exec)
  return Ss
end

function addLowMachModelScalarSource!(Ss, ::SubgridEnergyModel, fields,
                                      physics::LowMachNavierStokes{D}, hostGrid::Grid{D},
                                      U, V, mIdx::Int, exec) where {D}
  owned = ownedMask(hostGrid, exec)
  G, E  = fields.gradient, fields.cells
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    g = velocityGradientTensor(ntuple(i -> SmallVec(j -> G[c, i, j], Val(D)), Val(D)))
    Ss[c, 1] += subgridProduction(g, E[c])
  end
  return Ss
end

function addLowMachModelScalarSource!(Ss, sgs::LagrangianSmagorinsky, fields,
                                      physics::LowMachNavierStokes{D}, hostGrid::Grid{D},
                                      U, V, mIdx::Int, exec) where {D}
  grid   = gridView(hostGrid, exec)
  owned  = ownedMask(hostGrid, exec)
  L      = layout(physics)
  P      = fields.coefficients
  i1, i2 = modelScalarColumn(physics, 1), modelScalarColumn(physics, 2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rho   = V[c, L.irho]
    delta = oftype(rho, filterWidth(sgs.filter, grid, c))
    r     = rho * lagrangianRate(sgs.average, U[c, i1], U[c, i2], P[c, 2], delta)
    Ss[c, 1] += r * P[c, mIdx]
  end
  return Ss
end

addLowMachModelScalarSink!(sink, ::SubgridModel, physics, hostGrid, V, S0, SPrev, w, j, C, exec) =
  sink

function addLowMachModelScalarSink!(sink, sgs::SubgridEnergyModel, physics::LowMachNavierStokes,
                                    hostGrid::Grid, V, S0, SPrev, w, j::Int, C, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  L     = layout(physics)
  T     = eltype(sink)
  p, q  = extrapolationWeights(w, T)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rho     = V[c, L.irho]
    k       = extrapolatedLevel(S0, SPrev, p, q, c, j)
    delta   = oftype(rho, filterWidth(sgs.filter, grid, c))
    sink[c] += rho * dissipationCoefficient(sgs, C, c) * sqrt(max(k, zero(rho))) / delta
  end
  return sink
end

function addLowMachModelScalarSink!(sink, sgs::LagrangianSmagorinsky,
                                    physics::LowMachNavierStokes{D,NY,NZ}, hostGrid::Grid, V,
                                    S0, SPrev, w, j::Int, C, exec) where {D,NY,NZ}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  L     = layout(physics)
  T     = eltype(sink)
  p, q  = extrapolationWeights(w, T)
  j1, j2 = NY + NZ + 1, NY + NZ + 2
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rho   = V[c, L.irho]
    ILM   = extrapolatedLevel(S0, SPrev, p, q, c, j1)
    IMM   = extrapolatedLevel(S0, SPrev, p, q, c, j2)
    delta = oftype(rho, filterWidth(sgs.filter, grid, c))
    sink[c] += rho * lagrangianRate(sgs.average, ILM, IMM, C[c, 2], delta)
  end
  return sink
end
