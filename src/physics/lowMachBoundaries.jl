# Boundary conditions for low-Mach flow. Reuses NoSlipWall, SlipWall,
# VelocityInlet, PressureOutlet, ConvectiveOutlet, Periodic and Zerograd,
# stating one linear relation per variable of U = (u..., p, h, Y..., Z..., K...).

@inline inletComposition(bd::VelocityInlet, ::Val{0}) = SmallVec{0,Float64}(())
@inline inletComposition(bd::VelocityInlet, ::Val{NY}) where {NY} =
  SmallVec(k -> entry(bd.Y, k), Val(NY))

@inline function ghostRelation(bd::VelocityInlet, physics::LowMachNavierStokes{D,NY,NZ,NK},
                               grid, f, icell, ighost, dx, k) where {D,NY,NZ,NK}
  L = layout(physics)
  k <= D && return mirrored(icell, pick(atFace(bd.velocity, grid, f), k))
  k == L.iP && return copied(icell)
  # Under Danckwerts (StatedFlux), enthalpy and composition use zero-gradient
  # ghost rows and the exact total flux mdot_in * (phi_c - phi_in) is added via
  # sink and RHS in PIMPLE, keeping the matrix independent of face diffusivity.
  if bd.scalars isa StatedFlux && (k == L.ih || (k >= D + 3 && k <= D + 2 + NY))
    return copied(icell)
  end
  if k == L.ih
    Tin = temperatureAt(bd.temperature, grid, f)
    Yin = inletComposition(bd, Val(NY))
    hin = Float64(enthalpy(physics.thermo; T = Tin, Y = Yin))
    return mirrored(icell, hin)
  end
  if k <= D + 2 + NY
    return mirrored(icell, entry(bd.Y, k - D - 2))
  elseif k <= D + 2 + NY + NZ
    return mirrored(icell, entry(bd.Z, k - D - 2 - NY))
  else
    return mirrored(icell, entry(bd.K, k - D - 2 - NY - NZ))
  end
end

@inline function ghostRelation(bd::PressureOutlet, physics::LowMachNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k == D + 1 && return mirrored(icell, bd.pressure)
  return copied(icell)
end

@inline function ghostRelation(bd::ConvectiveOutlet, physics::LowMachNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k == D + 1 && return outletPressure(bd.pressure, icell)
  return copied(icell)
end

@inline function ghostRelation(bd::NoSlipWall, physics::LowMachNavierStokes{D,NY,NZ,NK},
                               grid, f, icell, ighost, dx, k) where {D,NY,NZ,NK}
  L = layout(physics)
  k <= D && return mirrored(icell, wallVelocity(bd.velocity, k))
  if k == L.ih
    return lowMachWallEnthalpy(bd.temperature, physics.thermo, icell)
  end
  if k > D + 2 + NY + NZ && wallHoldsModelScalars(subgridModel(physics))
    return mirrored(icell, 0.0)
  end
  return copied(icell)
end

@inline lowMachWallEnthalpy(::Nothing, thermo, icell) = copied(icell)
@inline lowMachWallEnthalpy(Tw::Float64, thermo::IdealGas, icell) =
  mirrored(icell, Float64(enthalpy(thermo; T = Tw)))
# For reacting mixtures, the linear weight is still -1 (mirror) and the face
# enthalpy constant 2 h(Tw, Y_c) is updated from the interior composition.
@inline lowMachWallEnthalpy(Tw::Float64, thermo::ThermoModel, icell) =
  mirrored(icell, 0.0)
# A conjugate wall's temperature follows the cell's, so its constant is taken
# from the current state each step ('enthalpyGhostConstants!').
@inline lowMachWallEnthalpy(::ConjugateWall, thermo, icell) = mirrored(icell, 0.0)

# The temperature a wall's enthalpy is taken at: the one it holds, or a
# conjugate wall's from the balance at half the boundary-normal width 'dx', the
# cell at 'Tc' and 'hc' of the composition 'Yc'.
@inline lowMachWallTemperature(Tw::Float64, fluid, thermo, Tc, hc, Yc, dx) = convert(typeof(Tc), Tw)
@inline lowMachWallTemperature(w::ConjugateWall, fluid, thermo, Tc, hc, Yc, dx) =
  conjugateWallTemperature(w, t -> lowMachConductivity(fluid, thermo, t, Tc, hc, Yc), Tc, dx / 2)

# The conductivity the enthalpy's diffusion carries between the cell and a wall
# at 'T': the face's diffusivity, at the wall's temperature, times the mean heat
# capacity between them, so that 'k (Tc - T)' is the flux 'alpha (hc - h(T))'.
@inline lowMachConductivity(::Nothing, thermo, T, Tc, hc, Y) = zero(T)
@inline function lowMachConductivity(fluid::NewtonianFluid, thermo, T, Tc, hc, Y)
  mu = faceFluidViscosity(fluid.law, thermo, T, Y)
  cp = T == Tc ? cpEff(thermo; T = T, Y = Y) : (hc - enthalpy(thermo; T = T, Y = Y)) / (Tc - T)
  return faceEnthalpyDiffusivity(fluid.conduction, thermo, T, Y, mu) * cp
end

@inline function ghostRelation(bd::SlipWall, physics::LowMachNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k <= D || return copied(icell)
  nk = pick(convert(SmallVec{D,Float64}, faceNormal(grid, f)), k)
  return GhostRelation(icell, 1.0 - 2 * nk * nk, 0.0)
end

function fillSlipWall!(group, U, V, physics::LowMachNavierStokes{D}, hostGrid, exec) where {D}
  ga    = boundaryArrays(hostGrid, group, exec)
  reps  = ga.ghostRep
  gcell = ga.gcell
  bcell = ga.bcell
  bface = ga.bface
  grid  = gridView(hostGrid, exec)
  forEachCell(exec, 1 : length(reps)) do i
    ib = reps[i]
    g, c = gcell[ib], bcell[ib]
    n  = convert(SmallVec{D,eltype(U)}, faceNormal(grid, bface[ib]))
    un = dot(SmallVec(k -> U[c, k], Val(D)), n)
    for k = 1 : D
      U[g, k] = U[c, k] - 2 * pick(n, k) * un
    end
    for k = D + 1 : size(U, 2)
      U[g, k] = U[c, k]
    end
    updatePrimitive!(physics, U, V, g)
  end
  return
end

# Explicit ghost fills for NoSlipWall and VelocityInlet compute enthalpy in the
# state's own float type (no Float32 -> Float64 widening on a device) and use
# the interior composition Y_c for isothermal multi-species walls.
function fillLowMachWall!(bd::NoSlipWall, group, U, V, physics::LowMachNavierStokes{D,NY,NZ,NK},
                          hostGrid, exec) where {D,NY,NZ,NK}
  checkBoundarySizes(bd, physics)
  ga    = boundaryArrays(hostGrid, group, exec)
  reps  = ga.ghostRep
  gcell = ga.gcell
  bcell = ga.bcell
  dxs   = ga.dx
  L     = layout(physics)
  th    = physics.thermo
  fluid = fluidTransport(physics.transport)
  uw    = bd.velocity
  Tw    = bd.temperature
  holdK = wallHoldsModelScalars(subgridModel(physics))
  forEachCell(exec, 1 : length(reps)) do i
    ib = reps[i]
    g, c = gcell[ib], bcell[ib]
    for k = 1 : D
      U[g, k] = 2 * convert(eltype(U), wallVelocity(uw, k)) - U[c, k]
    end
    U[g, L.iP] = U[c, L.iP]
    for k = 1 : NY
      U[g, L.iY[k]] = U[c, L.iY[k]]
    end
    for k = 1 : NZ
      U[g, L.iZ[k]] = U[c, L.iZ[k]]
    end
    for k = 1 : NK
      U[g, L.iK[k]] = holdK ? -U[c, L.iK[k]] : U[c, L.iK[k]]
    end
    if Tw === nothing
      U[g, L.ih] = U[c, L.ih]
    else
      Yc = SmallVec(k -> U[c, L.iY[k]], Val(NY))
      hw = enthalpy(th; T = lowMachWallTemperature(Tw, fluid, th, V[c, L.iT], U[c, L.ih], Yc, dxs[ib]), Y = Yc)
      U[g, L.ih] = 2 * hw - U[c, L.ih]
    end
    updatePrimitive!(physics, U, V, g)
  end
  return
end

function fillLowMachInlet!(bd::VelocityInlet, group, U, V,
                           physics::LowMachNavierStokes{D,NY,NZ,NK}, hostGrid,
                           exec) where {D,NY,NZ,NK}
  checkBoundarySizes(bd, physics)
  ga    = boundaryArrays(hostGrid, group, exec)
  reps  = ga.ghostRep
  gcell = ga.gcell
  bcell = ga.bcell
  bface = ga.bface
  grid  = gridView(hostGrid, exec)
  L     = layout(physics)
  th    = physics.thermo
  ub    = bd.velocity
  Tb    = bd.temperature
  Yb    = bd.Y
  Zb    = bd.Z
  Kb    = bd.K
  danck = bd.scalars isa StatedFlux
  forEachCell(exec, 1 : length(reps)) do i
    ib = reps[i]
    g, c, f = gcell[ib], bcell[ib], bface[ib]
    uFace = atFace(ub, grid, f)
    for k = 1 : D
      U[g, k] = 2 * convert(eltype(U), pick(uFace, k)) - U[c, k]
    end
    U[g, L.iP] = U[c, L.iP]
    if danck
      U[g, L.ih] = U[c, L.ih]
      for k = 1 : NY
        U[g, L.iY[k]] = U[c, L.iY[k]]
      end
    else
      Yin = SmallVec(k -> convert(eltype(U), entry(Yb, k)), Val(NY))
      Tin = convert(eltype(U), temperatureAt(Tb, grid, f))
      hin = enthalpy(th; T = Tin, Y = Yin)
      U[g, L.ih] = 2 * hin - U[c, L.ih]
      for k = 1 : NY
        U[g, L.iY[k]] = 2 * Yin[k] - U[c, L.iY[k]]
      end
    end
    for k = 1 : NZ
      U[g, L.iZ[k]] = 2 * convert(eltype(U), entry(Zb, k)) - U[c, L.iZ[k]]
    end
    for k = 1 : NK
      U[g, L.iK[k]] = 2 * convert(eltype(U), entry(Kb, k)) - U[c, L.iK[k]]
    end
    updatePrimitive!(physics, U, V, g)
  end
  return
end

# Danckwerts (StatedFlux) inflow contribution to cell sink and RHS source S[:, 1]
# for enthalpy (kind == 0) or species k (kind == k > 0):
#   sink[c] += mdot_in / V_c,   S[c, 1] += (mdot_in / V_c) * phi_in
# where mdot_in = max(sgn * flux[f], 0) is the mass flow entering cell c.
function addDanckwertsInflow!(S, sink, hostGrid::Grid{D}, physics::LowMachNavierStokes{D,NY},
                              massFlux, kind::Int, exec) where {D,NY}
  for group in values(hostGrid.boundaryGroup)
    bd = group.boundaryCondition
    (bd isa VelocityInlet && bd.scalars isa StatedFlux) || continue
    addGroupDanckwerts!(S, sink, bd, group, hostGrid, physics, massFlux, kind, exec)
  end
  return S
end

function addGroupDanckwerts!(S, sink, bd::VelocityInlet, group, hostGrid::Grid{D},
                             physics::LowMachNavierStokes{D,NY}, massFlux, kind::Int,
                             exec) where {D,NY}
  ga    = boundaryArrays(hostGrid, group, exec)
  bcell = ga.bcell
  bface = ga.bface
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  th    = physics.thermo
  Tb    = bd.temperature
  Yb    = bd.Y
  forEachCell(exec, eachindex(bface)) do ib
    f, c = bface[ib], bcell[ib]
    (f <= nf && owned[c]) || return
    T   = eltype(S)
    sgn = LCell(grid, f) == c ? -one(T) : one(T)
    mIn = max(sgn * massFlux[f], zero(T))
    mIn > zero(T) || return
    rate = mIn / convert(T, cellVolume(grid, c))
    if kind == 0
      Yin = SmallVec(j -> convert(T, entry(Yb, j)), Val(NY))
      Tin = convert(T, temperatureAt(Tb, grid, f))
      phiIn = enthalpy(th; T = Tin, Y = Yin)
    else
      phiIn = convert(T, entry(Yb, kind))
    end
    sink[c] += rate
    S[c, 1] += rate * phiIn
  end
  return
end

# Add the Danckwerts (StatedFlux) inflow advection term (mdot_in / V_c) * (phi_c - phi_in)
# to the cell material derivative array Dphi for enthalpy (kind == 0) or species k (kind > 0).
function addDanckwertsMaterialDerivative!(Dphi, U, col::Int, hostGrid::Grid{D},
                                          physics::LowMachNavierStokes{D,NY}, massFlux,
                                          kind::Int, exec) where {D,NY}
  for group in values(hostGrid.boundaryGroup)
    bd = group.boundaryCondition
    (bd isa VelocityInlet && bd.scalars isa StatedFlux) || continue
    addGroupDanckwertsMD!(Dphi, U, col, bd, group, hostGrid, physics, massFlux, kind, exec)
  end
  return Dphi
end

function addGroupDanckwertsMD!(Dphi, U, col::Int, bd::VelocityInlet, group, hostGrid::Grid{D},
                               physics::LowMachNavierStokes{D,NY}, massFlux, kind::Int,
                               exec) where {D,NY}
  ga    = boundaryArrays(hostGrid, group, exec)
  bcell = ga.bcell
  bface = ga.bface
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  th    = physics.thermo
  Tb    = bd.temperature
  Yb    = bd.Y
  forEachCell(exec, eachindex(bface)) do ib
    f, c = bface[ib], bcell[ib]
    (f <= nf && owned[c]) || return
    T   = eltype(Dphi)
    sgn = LCell(grid, f) == c ? -one(T) : one(T)
    mIn = max(sgn * massFlux[f], zero(T))
    mIn > zero(T) || return
    rate = mIn / convert(T, cellVolume(grid, c))
    if kind == 0
      Yin   = SmallVec(j -> convert(T, entry(Yb, j)), Val(NY))
      Tin   = convert(T, temperatureAt(Tb, grid, f))
      phiIn = enthalpy(th; T = Tin, Y = Yin)
    else
      phiIn = convert(T, entry(Yb, kind))
    end
    Dphi[c] += rate * (U[c, col] - phiIn)
  end
  return
end

# Update enthalpy ghost-row RHS constants for the walls whose enthalpy follows
# the state: isothermal walls on multi-species gases, where h_w = h(Tw, Y_c)
# depends on the interior cell composition, and conjugate walls, whose
# temperature follows the cell's.
function enthalpyGhostConstants!(rhs, base, hostGrid::Grid{D}, U,
                                 physics::LowMachNavierStokes{D,NY}, exec) where {D,NY}
  mixture = NY > 0 && !(physics.thermo isa IdealGas)
  any(g -> wallEnthalpyFollows(g.boundaryCondition, mixture), values(hostGrid.boundaryGroup)) ||
    return base
  copyto!(rhs, base)
  L     = layout(physics)
  th    = physics.thermo
  fluid = fluidTransport(physics.transport)
  for group in values(hostGrid.boundaryGroup)
    bd = group.boundaryCondition
    wallEnthalpyFollows(bd, mixture) || continue
    ga    = boundaryArrays(hostGrid, group, exec)
    reps  = ga.ghostRep
    gcell = ga.gcell
    bcell = ga.bcell
    dxs   = ga.dx
    Tw    = bd.temperature
    forEachCell(exec, 1 : length(reps)) do i
      ib = reps[i]
      g, c = gcell[ib], bcell[ib]
      Yc = SmallVec(k -> U[c, L.iY[k]], Val(NY))
      hc = convert(eltype(rhs), U[c, L.ih])
      Tc = convert(eltype(rhs), temperatureFromH(th; h = U[c, L.ih], Y = Yc))
      hw = enthalpy(th; T = lowMachWallTemperature(Tw, fluid, th, Tc, hc, Yc, dxs[ib]), Y = Yc)
      rhs[g] = 2 * hw
    end
  end
  return rhs
end

wallEnthalpyFollows(bd::BoundaryCondition, mixture) = false
wallEnthalpyFollows(bd::NoSlipWall, mixture) =
  bd.temperature isa ConjugateWall || (bd.temperature isa Float64 && mixture)

evaluateBoundary!(bd::NoSlipWall, group::BoundaryGroup, U, V, time,
                  physics::LowMachNavierStokes, grid, exec) =
  fillLowMachWall!(bd, group, U, V, physics, grid, exec)

evaluateBoundary!(bd::VelocityInlet, group::BoundaryGroup, U, V, time,
                  physics::LowMachNavierStokes, grid, exec) =
  fillLowMachInlet!(bd, group, U, V, physics, grid, exec)

evaluateBoundary!(bd::SlipWall, group::BoundaryGroup, U, V, time,
                  physics::LowMachNavierStokes, grid, exec) =
  fillSlipWall!(group, U, V, physics, grid, exec)

# Imposed velocity for zeroImposedFaces! and mass-flux imposition.
@inline imposedVelocity(bd::NoSlipWall, physics::LowMachNavierStokes{D}) where {D} =
  bd.velocity === nothing ? zeroVelocity(Val(D)) : bd.velocity
@inline imposedVelocity(::SlipWall, physics::LowMachNavierStokes{D}) where {D} =
  zeroVelocity(Val(D))
@inline imposedVelocity(bd::VelocityInlet, physics::LowMachNavierStokes) = bd.velocity

# Impose boundary mass fluxes rho_f * (u_b . S_f) on walls and inlets.
function imposeMassFluxes!(flux, hostGrid, physics::LowMachNavierStokes, rhoFace, exec)
  for group in values(hostGrid.boundaryGroup)
    imposeGroupMassFlux!(flux, group.boundaryCondition, group, hostGrid, physics, rhoFace, exec)
  end
  return flux
end

imposeGroupMassFlux!(flux, ::BoundaryCondition, group, hostGrid, physics, rhoFace, exec) = nothing

function imposeGroupMassFlux!(flux, bd::Union{NoSlipWall,SlipWall}, group, hostGrid::Grid{D},
                              physics::LowMachNavierStokes{D}, rhoFace, exec) where {D}
  ub    = imposedVelocity(bd, physics)
  faces = boundaryArrays(hostGrid, group, exec).bface
  grid  = gridView(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(faces)) do i
    f = faces[i]
    f <= nf || return
    T = eltype(flux)
    flux[f] = rhoFace[f] * convert(T, dot(atFace(ub, grid, f), faceNormal(grid, f)) *
                                      faceArea(grid, f))
  end
  return
end

function imposeGroupMassFlux!(flux, bd::VelocityInlet, group, hostGrid::Grid{D},
                              physics::LowMachNavierStokes{D,NY}, rhoFace, exec) where {D,NY}
  ub    = bd.velocity
  Tb    = bd.temperature
  Yb    = inletComposition(bd, Val(NY))
  th    = physics.thermo
  p0    = physics.referencePressure
  faces = boundaryArrays(hostGrid, group, exec).bface
  grid  = gridView(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(faces)) do i
    f = faces[i]
    f <= nf || return
    T    = eltype(flux)
    Tin  = convert(T, temperatureAt(Tb, grid, f))
    Yin  = convert(SmallVec{NY,T}, Yb)
    rhof = density(th; p = p0, T = Tin, Y = Yin)
    flux[f] = rhof * convert(T, dot(atFace(ub, grid, f), faceNormal(grid, f)) *
                                faceArea(grid, f))
  end
  return
end

# Impose boundary volumetric fluxes u_b . S_f (m^3/s) on walls and inlets
# (used by DilatationContinuity).
function imposeVolumetricFluxes!(vflux, hostGrid, physics::LowMachNavierStokes, exec)
  for group in values(hostGrid.boundaryGroup)
    imposeGroupVolumetricFlux!(vflux, group.boundaryCondition, group, hostGrid, physics, exec)
  end
  return vflux
end

imposeGroupVolumetricFlux!(vflux, ::BoundaryCondition, group, hostGrid, physics, exec) = nothing

function imposeGroupVolumetricFlux!(vflux, bd::Union{NoSlipWall,SlipWall,VelocityInlet}, group,
                                    hostGrid::Grid{D}, physics::LowMachNavierStokes{D},
                                    exec) where {D}
  ub    = imposedVelocity(bd, physics)
  faces = boundaryArrays(hostGrid, group, exec).bface
  grid  = gridView(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(faces)) do i
    f = faces[i]
    f <= nf || return
    T = eltype(vflux)
    vflux[f] = convert(T, dot(atFace(ub, grid, f), faceNormal(grid, f)) * faceArea(grid, f))
  end
  return
end

function checkBoundarySizes(bd::VelocityInlet,
                            physics::LowMachNavierStokes{D,NY,NZ,NK}) where {D,NY,NZ,NK}
  n = componentCount(bd.velocity, Val(D))
  n == D ||
    error("VelocityInlet: velocity has ", n, " component(s) for a ", D, "D flow.")
  bd.temperature === nothing &&
    error("VelocityInlet: low-Mach flow requires an inflow temperature (in K).")
  length(bd.Y) == NY ||
    error("VelocityInlet: Y has ", length(bd.Y), " value(s) and the flow carries ",
          NY, " composition scalar(s).")
  length(bd.Z) == NZ ||
    error("VelocityInlet: Z has ", length(bd.Z), " value(s) and the flow carries ",
          NZ, " passive scalar(s).")
  length(bd.K) == NK ||
    error("VelocityInlet: K has ", length(bd.K), " value(s) and the flow's subgrid model owns ",
          NK, " scalar(s).")
  return
end

function checkBoundarySizes(bd::NoSlipWall, physics::LowMachNavierStokes{D}) where {D}
  bd.velocity === nothing || length(bd.velocity) == D ||
    error("NoSlipWall: velocity has ", length(bd.velocity), " component(s) for a ", D,
          "D flow.")
  positiveWallTemperature(bd.temperature) ||
    error("NoSlipWall: the wall's temperature, or a conjugate wall's far side's, must be ",
          "positive, in K.")
  return
end

@inline positiveWallTemperature(::Nothing) = true
@inline positiveWallTemperature(Tw::Float64) = Tw > 0
@inline positiveWallTemperature(w::ConjugateWall) = w.outside > 0

boundaryRefusal(::BoundaryCondition, ::LowMachNavierStokes, grid, name) =
  "low-Mach flow takes NoSlipWall, SlipWall, VelocityInlet, PressureOutlet, " *
  "ConvectiveOutlet, Periodic or Zerograd."
boundaryRefusal(::Union{NoSlipWall,SlipWall,Periodic,Zerograd},
                ::LowMachNavierStokes, grid, name) = nothing
boundaryRefusal(::ConjugateWall, ::LowMachNavierStokes, grid, name) = conjugateWallRefusal(name)

# A conjugate wall needs the fluid's conduction, and the wall models here state
# a face's diffusivity, not the heat through it.
function boundaryRefusal(bd::NoSlipWall, physics::LowMachNavierStokes, grid, name)
  bd.temperature isa ConjugateWall || return nothing
  fluidTransport(physics.transport) === nothing &&
    return "A NoSlipWall on :$name conducts heat through a ConjugateWall, and the flow " *
           "conducts none: give it a NewtonianFluid."
  modelsWall(bd) &&
    return "A modelled NoSlipWall on :$name has a ConjugateWall: low-Mach flow's wall models " *
           "set the wall's diffusivity and take a held or an adiabatic wall."
  return nothing
end
boundaryRefusal(::Union{VelocityInlet,PressureOutlet,ConvectiveOutlet},
                ::LowMachNavierStokes, grid, name) = nothing

# --- Wall models for LowMachNavierStokes ------------------------------------------
function modelledWallViscosity!(faces, physics::LowMachNavierStokes, hostGrid, U, V, exec)
  hasModelledWall(hostGrid) || return faces
  for group in values(hostGrid.boundaryGroup)
    lowMachModelledFaces!(group.boundaryCondition, group, faces, physics, Val(0), hostGrid, U, V,
                          exec)
  end
  return faces
end

function modelledWallEnthalpyDiffusivity!(faces, physics::LowMachNavierStokes, hostGrid, U, V,
                                          exec)
  hasModelledWall(hostGrid) || return faces
  for group in values(hostGrid.boundaryGroup)
    lowMachModelledFaces!(group.boundaryCondition, group, faces, physics, Val(1), hostGrid, U, V,
                          exec)
  end
  return faces
end

lowMachModelledFaces!(::BoundaryCondition, group, faces, physics, ::Val, hostGrid, U, V, exec) =
  nothing
lowMachModelledFaces!(bd::NoSlipWall{UW,Nothing,<:WallModel}, group, faces, physics, ::Val{K},
                      hostGrid, U, V, exec) where {UW,K} =
  K == 0 ? lowMachWallFaces!(bd, group, faces, physics, Val(0), hostGrid, U, V, exec) : nothing
lowMachModelledFaces!(bd::NoSlipWall{UW,Float64,<:WallModel}, group, faces, physics, ::Val{K},
                      hostGrid, U, V, exec) where {UW,K} =
  lowMachWallFaces!(bd, group, faces, physics, Val(K), hostGrid, U, V, exec)

function lowMachWallFaces!(bd, group, faces, physics::LowMachNavierStokes{D,NY}, ::Val{K},
                           hostGrid, U, V, exec) where {D,NY,K}
  fluid = fluidTransport(physics.transport)
  fluid === nothing && return
  ga      = boundaryArrays(hostGrid, group, exec)
  bfaces  = ga.bface
  bcells  = ga.bcell
  grid    = gridView(hostGrid, exec)
  nf      = nComputedFaces(hostGrid)
  L       = layout(physics)
  th      = physics.thermo
  law     = momentumLaw(bd.model)
  thermal = thermalLaw(bd.model)
  T       = eltype(faces)
  us      = wallVelocityOf(bd.velocity, Val(D), T)
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return
    c   = bcells[ib]
    Tc  = V[c, L.iT]
    rho = V[c, L.irho]
    Yc  = SmallVec(k -> U[c, L.iY[k]], Val(NY))
    mu  = faceFluidViscosity(fluid.law, th, Tc, Yc)
    al  = faceEnthalpyDiffusivity(fluid.conduction, th, Tc, Yc, mu)
    if faceArea(grid, f) == 0
      faces[f] = K == 0 ? mu : al
      return
    end
    nu    = mu / rho
    kappa = al / rho
    y     = oftype(mu, gradientDistance(grid, f) / 2)
    nvec  = faceNormal(grid, f)
    _, utau, Ut = wallShearFlux(law, rho, SmallVec(k -> U[c, k], Val(D)) - us,
                                SmallVec(k -> oftype(mu, nvec[k]), Val(D)), y, nu)
    faces[f] = K == 0 ? wallViscosity(mu, rho, utau, Ut, y) :
                        wallDiffusivity(thermal, rho, kappa, nu, utau, y)
  end
  return
end
