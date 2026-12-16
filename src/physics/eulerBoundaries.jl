# The boundary conditions of compressible flow: the walls and the open boundaries.

"""
    SlipWall()

A wall the flow slides along: the face flux is the wall's pressure alone,
imposed, so no mass crosses it exactly. With a transport model the wall is free
of shear and adiabatic, its stress normal alone. It serves incompressible flow
too, its ghost the velocity's mirror.
"""
struct SlipWall <: BoundaryCondition
end

function evaluateBoundary!(bd::SlipWall, group::BoundaryGroup, U, V, time, physics, grid,
                           exec)
  # Zero gradient as dummy for the ghost cells.
  # The normal flux is imposed in evaluateBoundaryFlux!.

  # Bound above the loop: a body may not capture 'group'. On a device the
  # arrays are the backend's own copies, with the same field names.
  ga = boundaryArrays(grid, group, exec)
  bcells = ga.bcell
  gcells = ga.gcell
  reps = ga.ghostRep
  forEachCell(exec, 1:length(reps)) do i
    ib = reps[i]
    ighost = gcells[ib]
    icell  = bcells[ib]

    for k in axes(U, 2)
      U[ighost,k] = U[icell,k]
    end
    updatePrimitive!(physics, U, V, ighost)
  end
  return
end

evaluateBoundaryFlux!(bd::SlipWall, group::BoundaryGroup, F_f, U_fL, U_fR, time,
                      physics::NavierStokes, grid, exec) =
  imposeBoundaryFlux!(bd, group, F_f, U_fL, U_fR, physics, grid, exec)

# A duct's wall is a slip wall, its flux the pressure on it. A viscous flow is
# refused in a duct: it would need its wall's friction, which no transport model
# states.
@inline ductWallFlux(physics::NavierStokes, u, v) = boundaryFlux(SlipWall(), physics, u, v)

ductRefusal(physics::NavierStokes) = ductRefusal(physics, physics.transport)
ductRefusal(physics::NavierStokes, ::Inviscid) = nothing
ductRefusal(physics::NavierStokes, model::TransportModel) =
  string("a viscous flow in a duct would need its wall's friction, which ",
         nameof(typeof(model)), " does not state; a duct's flow is inviscid.")

# Inviscid slip wall: F = [0, P, 0, 0 ...] in the face frame.
@inline function boundaryFlux(bd::SlipWall, physics::NavierStokes{D,NS,NZ}, u,
                              v) where {D,NS,NZ}
  L = layout(physics)
  P = v[L.iP]
  return SmallVec(ntuple(k -> k == L.irhou[1] ? P : zero(P), Val(nVars(physics))))
end

# With a transport model the slip wall is free of shear and adiabatic: it states
# what the transport term carries through each face from the cell beside it
# ('slipWallTransportFlux'), in place of what the face computed across the
# zero-gradient ghost, where the cell's normal velocity reached the wall and its
# stress did work on the flow through a wall at rest.
function evaluateTransportFlux!(bd::SlipWall, group::BoundaryGroup, T_f, model,
                                physics::NavierStokes{D}, hostGrid, V, G, E, exec) where {D}
  ga        = boundaryArrays(hostGrid, group, exec)
  bfaces    = ga.bface
  bcells    = ga.bcell
  normalDir = ga.normalDirection
  grid      = gridView(hostGrid, exec)
  nf        = nComputedFaces(hostGrid)
  NG        = Val(nTransportGradients(model, physics))
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return               # a face no owned cell reads has no flux row
    c     = bcells[ib]
    gc    = gradientCell(grid, c)
    g     = gc > 0 ? gc : c         # a face no owned cell reads: any row will do
    grads = ntuple(k -> SmallVec(j -> G[g,k,j], Val(D)), NG)
    inR   = boundaryInteriorIsR(normalDir, ib)
    n     = convert(SmallVec{D,Float64}, faceNormal(grid, f))
    F     = slipWallTransportFlux(model, physics, loadPrimitives(V, c, physics), grads,
                                  inR ? -n : n, gradientDistance(grid, f), eddyAt(E, g))
    storeState!(T_f, f, inR ? -F : F)
  end
  return
end

"""
    ResolvedWall()

A no-slip wall whose shear and heat flux the mesh resolves, its first cells
within the viscous sublayer: the transport term's own across the wall's mirror
ghost, with no eddy viscosity at its faces. The default of `NoSlipWall`.
"""
struct ResolvedWall end

# A model of a wall's shear and heat flux: 'WallFunction' or 'EquilibriumWall'.
abstract type WallModel end

"""
    WallFunction(; law = Spalding(), thermal = Kader())

A wall model: a no-slip wall's shear and heat flux from the law of the wall at
the cell beside it, for a mesh whose first cells lie beyond the viscous
sublayer. At each face the friction velocity `u_tau` is the law's
(`frictionVelocity`) for the velocity parallel to the wall at the cell, relative
to the wall's, at the cell's distance from it and its kinematic viscosity; the
shear is `rho u_tau^2` against that velocity, and at a wall holding a
temperature the heat flux into the flow is `rho c_p u_tau (T_w - T) / T+`, `T+`
the thermal law's (`temperaturePlus`) at the cell. Where the cell lies in the
viscous sublayer both are the resolved wall's. It is the wall's own statement,
with or without a subgrid model in the flow: with none it is wall-modelled
implicit LES.

In the compressible spaces the wall states its faces' transport flux. Under
`PISO` it states its faces' viscosity in the momentum operators,
`rho u_tau^2 y / U_t` from the step's start, so the viscous flux across its
mirror ghost is the law's shear, implicit, as OpenFOAM's
`nutUSpaldingWallFunction` sets it; and a buoyancy model's temperature at a
wall holding one diffuses across its faces at `rho u_tau y / T+`.
"""
struct WallFunction{WL<:WallLaw,TL} <: WallModel
  law     :: WL
  thermal :: TL
end

WallFunction(; law::WallLaw = Spalding(), thermal = Kader()) = WallFunction(law, thermal)

"""
    EquilibriumWall(; law = MixingLength())

The equilibrium wall model of Kawai and Larsson [KawaiLarsson2012](@cite)
[Larsson2016](@cite): between the wall and the cell beside each face, the
thin-boundary-layer equations of a layer in equilibrium, the total stress and
the total energy flux constant across it,

    (mu + mu_t) dU/dy = tau_w,
    -(k + c_p mu_t / Prt) dT/dy - (mu + mu_t) U dU/dy = q_w,

`mu_t = kappa y sqrt(rho tau_w) D`, `D = (1 - e^(-y*/A+))^2` in semi-local
units `y* = y sqrt(rho tau_w) / mu`, the law's constants and grid. In the
compressible spaces the density is the gas's at the cell's pressure and each
point's temperature and the viscosity and conductivity the fluid's laws at
it, so the shear and heat flux follow a variable density and viscous heating:
at a wall holding a temperature its heat flux, at an adiabatic wall its
temperature. Under `PISO`, at a constant density, it is the law's
`WallFunction(law = law, thermal = law)`.
"""
struct EquilibriumWall{N} <: WallModel
  law :: MixingLength{N}
end

EquilibriumWall(; law::MixingLength = MixingLength()) = EquilibriumWall(law)

# The law of a model's shear and of its temperature at a constant density.
momentumLaw(m::WallFunction) = m.law
thermalLaw(m::WallFunction) = m.thermal
momentumLaw(m::EquilibriumWall) = m.law
thermalLaw(m::EquilibriumWall) = m.law

"""
    NoSlipWall(; velocity = nothing, temperature = nothing, model = ResolvedWall())

A wall the fluid sticks to, for a viscous or an incompressible flow: the ghost's
velocity is the wall's mirrored about the cell's, at rest unless `velocity` is
given. The wall is adiabatic unless `temperature` holds it, the ghost then the
cell's temperature mirrored about the wall's, at no less than half the wall's,
or is a [`ConjugateWall`](@ref), which conducts heat through a notional solid
and takes the wall's temperature from the balance at each face. The subgrid
energy is held at zero on it, mirrored, and a Lagrangian average's scalars have
no gradient across it. The inviscid flux is a slip wall's.
`model = WallFunction()` takes its shear and heat flux from the law of the wall
instead of resolving them, and `model = EquilibriumWall()` from an equilibrium
layer's equations.
"""
struct NoSlipWall{UW,TW,WM} <: GhostStateCondition
  velocity    :: UW
  temperature :: TW
  model       :: WM
end

# A wall, though it answers at its faces.
boundsBoundarySlope(::NoSlipWall) = true

# Its shear is the molecular one: its faces carry no eddy viscosity.
resolvesWallShear(::NoSlipWall) = true

function NoSlipWall(; velocity = nothing, temperature = nothing, model = ResolvedWall())
  model isa Union{ResolvedWall,WallModel} ||
    error("NoSlipWall: model is ResolvedWall(), WallFunction(...) or EquilibriumWall(...).")
  return NoSlipWall(velocity === nothing ? nothing : boundaryVector(velocity),
                    wallTemperatureValue(temperature), model)
end

# A wall's temperature as the wall holds it: none, a number, or a conjugate wall.
wallTemperatureValue(::Nothing) = nothing
wallTemperatureValue(T::Real) = Float64(T)
wallTemperatureValue(w::ConjugateWall) = w

# A conjugate wall at one face, with the distance of the cell beside it: what
# a ghost's state is formed from.
struct ConjugateFace
  wall     :: ConjugateWall
  distance :: Float64
end

@inline atFaceCondition(bd::NoSlipWall{UW,ConjugateWall}, grid, f) where {UW} =
  NoSlipWall(bd.velocity, ConjugateFace(bd.temperature, gradientDistance(grid, f) / 2), bd.model)

# The temperature a wall's ghost is mirrored about: none at an adiabatic wall,
# the one it holds, or a conjugate wall's from the balance, the fluid's
# conductivity taken at the wall's temperature and the cell's pressure and
# composition.
@inline wallTemperatureAt(Tw, physics, v) = Tw
@inline function wallTemperatureAt(w::ConjugateFace, physics::NavierStokes, v)
  fluid = fluidTransport(physics.transport)
  return conjugateWallTemperature(w.wall, t -> fluidConductivity(fluid, physics, withTemperature(physics, v, t)),
                                  v[layout(physics).iT], w.distance)
end

# A modelled wall states what the transport term carries through its faces,
# from the cell beside each: the law of the wall's shear and heat flux, along
# 'n' out of the flow ('wallModelFlux'), in place of what the face computed
# across the mirror ghost.
function evaluateTransportFlux!(bd::NoSlipWall{UW,TW,<:WallModel}, group::BoundaryGroup, T_f,
                                model, physics::NavierStokes{D}, hostGrid, V, G, E,
                                exec) where {UW,TW,D}
  ga        = boundaryArrays(hostGrid, group, exec)
  bfaces    = ga.bface
  bcells    = ga.bcell
  normalDir = ga.normalDirection
  grid      = gridView(hostGrid, exec)
  nf        = nComputedFaces(hostGrid)
  wall      = bd.model
  uw        = bd.velocity
  Tw        = bd.temperature
  NV        = Val(nVars(physics))
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return               # a face no owned cell reads has no flux row
    # A face buried in a body has no aperture, and its cell no state of its own.
    if faceArea(grid, f) == 0
      storeState!(T_f, f, SmallVec(_ -> zero(eltype(T_f)), NV))
      return
    end
    c   = bcells[ib]
    inR = boundaryInteriorIsR(normalDir, ib)
    n   = convert(SmallVec{D,Float64}, faceNormal(grid, f))
    F   = wallModelFlux(model, wall, physics, loadPrimitives(V, c, physics), uw, Tw,
                        inR ? -n : n, gradientDistance(grid, f) / 2)
    storeState!(T_f, f, inR ? -F : F)
  end
  return
end

# The law of the wall's flux through a face along 'n' out of the flow, from the
# cell's primitives 'v' at the distance 'y' from the wall: the momentum the
# shear takes, 'tau_w' along the velocity parallel to the wall relative to the
# wall's, the work the wall's motion takes with it, and the heat that leaves.
# Only the fluid states a wall's flux; nothing else of a composite crosses it.
@inline function wallModelFlux(m::NewtonianFluid, wall::WallFunction, physics::NavierStokes{D,NS},
                               v, uw, Tw, nOut, y) where {D,NS}
  L   = layout(physics)
  T   = eltype(v)
  us  = wallVelocityOf(uw, Val(D), T)
  rho = gasDensity(physics, v)
  mu  = cellViscosity(m.law, physics, v)
  nu  = mu / rho
  yT  = convert(T, y)
  Fm, utau, _ = wallShearFlux(wall.law, rho, SmallVec(i -> v[L.iu[i]], Val(D)) - us,
                              convert(SmallVec{D,T}, nOut), yT, nu)
  q   = wallHeatFlux(Tw, wall.thermal, m, physics, v, mu, rho, utau, yT, nu)
  return vcat(SmallVec((zero(T), Fm.data..., dot(us, Fm) - q)), SmallVec(_ -> zero(T), Val(NS)))
end

# The equilibrium layer's flux through a face, as the law's, from its shear and
# heat flux ('equilibriumLayer').
@inline function wallModelFlux(m::NewtonianFluid, wall::EquilibriumWall, physics::NavierStokes{D,NS},
                               v, uw, Tw, nOut, y) where {D,NS}
  L   = layout(physics)
  T   = eltype(v)
  us  = wallVelocityOf(uw, Val(D), T)
  n   = convert(SmallVec{D,T}, nOut)
  rel = SmallVec(i -> v[L.iu[i]], Val(D)) - us
  ut  = rel - dot(rel, n) * n
  Ut  = sqrt(dot(ut, ut))
  tau, q, _ = equilibriumLayer(wall.law, m, physics, v, Ut, convert(T, y), Tw)
  Fm  = Ut > zero(T) ? (tau / Ut) * ut : SmallVec(_ -> zero(T), Val(D))
  return vcat(SmallVec((zero(T), Fm.data..., dot(us, Fm) - q)), SmallVec(_ -> zero(T), Val(NS)))
end

# The most passes an equilibrium layer takes: each takes the profile's
# properties from its temperatures and gives new ones, stopping when they no
# longer change.
const EQUILIBRIUM_ITERATIONS = 100

# Kawai and Larsson's equilibrium layer from the wall to the cell at the
# distance 'h', the cell's velocity parallel to the wall 'U' relative to it, at
# its pressure and composition: the shear 'tau_w', the heat into the flow 'q_w'
# and the wall's temperature. Its grid is the law's, in the wall units of the
# law's friction velocity at the wall's temperature (an adiabatic wall's the
# cell's), and held through the passes. Each pass takes each point's density,
# viscosity, conductivity and heat capacity from its temperature, solves the
# stress for sqrt(tau_w) by Newton's method from the last pass's, integrates
# the velocity, and from the energy flux takes q_w (or at an adiabatic wall the
# wall's temperature) and the new temperatures.
function equilibriumLayer(law::MixingLength{N}, m::NewtonianFluid, physics, v, U::T, h::T,
                          Tw) where {N,T}
  L  = layout(physics)
  Th = v[L.iT]
  T0 = layerWallTemperature(Tw, m, physics, v, h)
  vw = withTemperature(physics, v, T0)
  if !(U > zero(T))
    k = cellConductivity(m.conduction, physics, vw, cellViscosity(m.law, physics, vw))
    q = conductionOnly(Tw, k, Th, h)
    return zero(T), q, restingWallTemperature(Tw, q, T0)
  end
  kappa, A, Prt = convert(T, law.kappa), convert(T, law.Aplus), convert(T, law.Prt)
  rhoW = gasDensity(physics, vw)
  muW  = cellViscosity(m.law, physics, vw)
  ut0  = frictionVelocity(law, U, h, muW / rhoW)
  y0   = convert(T, MIXING_LENGTH_ORIGIN) * muW / (rhoW * ut0)
  Lg   = log1p(h / y0)
  y    = ntuple(j -> y0 * expm1(Lg * (2j - 1) / convert(T, 2N)), Val(N))
  w    = ntuple(j -> Lg / N * (y[j] + y0), Val(N))
  Tm   = ntuple(j -> T0 + (Th - T0) * y[j] / h, Val(N))
  s    = ut0 * sqrt(rhoW)
  tau, q, Twall = s * s, zero(T), T0
  for _ = 1 : EQUILIBRIUM_ITERATIONS
    Tn, s, tau, q, Twall = equilibriumPass(law, m, physics, v, U, Tw, y, w, Tm, s)
    change = zero(T)
    for j = 1 : N
      change = max(change, abs(Tn[j] - Tm[j]))
    end
    Tm = Tn
    change <= 4 * eps(T) * Th && break
  end
  return tau, q, Twall
end

# One pass of the layer from the temperatures 'Tm' at its points 'y', their
# weights 'w', and the last pass's sqrt(tau_w) 's'. Each name a closure here
# captures is assigned once.
@inline function equilibriumPass(law::MixingLength{N}, m, physics, v, U::T, Tw, y, w, Tm, s0) where {N,T}
  L     = layout(physics)
  Th    = v[L.iT]
  kappa = convert(T, law.kappa)
  A     = convert(T, law.Aplus)
  Prt   = convert(T, law.Prt)
  Y     = cellComposition(physics, v)
  rho   = ntuple(j -> gasDensity(physics, withTemperature(physics, v, Tm[j])), Val(N))
  mu    = ntuple(j -> cellViscosity(m.law, physics, withTemperature(physics, v, Tm[j])), Val(N))
  s     = stressRoot(s0, U, y, w, rho, mu, kappa, A)
  tau   = s * s
  mut   = ntuple(j -> kappa * y[j] * sqrt(rho[j]) * s * damping(y[j] * sqrt(rho[j]) * s / mu[j], A),
                 Val(N))
  kef   = ntuple(j -> cellConductivity(m.conduction, physics, withTemperature(physics, v, Tm[j]), mu[j]) +
                      cpEff(physics.thermo; T = Tm[j], Y = Y) * mut[j] / Prt, Val(N))
  du    = ntuple(j -> w[j] * tau / (mu[j] + mut[j]), Val(N))
  um    = ntuple(j -> prefixSum(du, j) + du[j] / 2, Val(N))
  A1, A2 = layerIntegrals(w, um, kef)
  q, Twall = energyClosure(Tw, Th, tau, A1, A2)
  dT    = ntuple(j -> w[j] * (q + tau * um[j]) / kef[j], Val(N))
  Tn    = ntuple(j -> Twall - prefixSum(dT, j) - dT[j] / 2, Val(N))
  return Tn, s, tau, q, Twall
end

# The energy flux's integrals across the layer, of 1/k_eff and of U/k_eff.
@inline function layerIntegrals(w::NTuple{N,T}, um, kef) where {N,T}
  A1, A2 = zero(T), zero(T)
  for j = 1 : N
    A1 += w[j] / kef[j]
    A2 += w[j] * um[j] / kef[j]
  end
  return A1, A2
end

# The sum of a tuple's entries before the j-th.
@inline function prefixSum(t::NTuple{N,T}, j) where {N,T}
  s = zero(T)
  for i = 1 : j - 1
    s += t[i]
  end
  return s
end

@inline damping(z, A) = (E = exp(-z / A); (1 - E) * (1 - E))

# sqrt(tau_w) at which the stress integrates to the velocity 'U' across the
# layer: sum_j w_j s^2 / (mu_j + kappa y_j sqrt(rho_j) s D(z_j)) = U, increasing
# in s. Newton's method from 's', bisected inside the bracket it finds.
@inline function stressRoot(s::T, U::T, y::NTuple{N,T}, w, rho, mu, kappa, A) where {N,T}
  lo, hi = zero(T), convert(T, Inf)
  for _ = 1 : WALL_LAW_ITERATIONS
    f, df = -U, zero(T)
    for j = 1 : N
      c   = kappa * y[j] * sqrt(rho[j])
      z   = c * s / (kappa * mu[j])
      E   = exp(-z / A)
      D   = (1 - E) * (1 - E)
      den = mu[j] + c * s * D
      f  += w[j] * s * s / den
      df += w[j] * (2 * s * den - s * s * c * (D + z * 2 * (1 - E) * E / A)) / (den * den)
    end
    f > zero(T) ? (hi = s) : (lo = s)
    step = s - f / df
    next = lo < step < hi ? step : (isfinite(hi) ? (lo + hi) / 2 : 2 * s)
    abs(next - s) <= 4 * eps(T) * s && (s = next; break)
    s = next
  end
  return s
end

# The heat into the flow and the wall's temperature from the energy flux's
# integrals: T_h = T_w - q A1 - tau A2, at a wall holding its temperature for
# q, at an adiabatic one, q = 0, for the wall's.
@inline energyClosure(::Nothing, Th, tau, A1, A2) = (zero(Th), Th + tau * A2)
@inline energyClosure(Tw::Float64, Th, tau, A1, A2) =
  ((convert(typeof(Th), Tw) - Th - tau * A2) / A1, convert(typeof(Th), Tw))

# At a conjugate wall the heat also crosses the notional solid, 'T_w = T_ref - q R',
# so 'q = (T_ref - T_h - tau A2) / (A1 + R)'.
@inline function energyClosure(w::ConjugateWall, Th, tau, A1, A2)
  R  = convert(typeof(Th), wallResistance(w))
  To = convert(typeof(Th), w.outside)
  q  = (To - Th - tau * A2) / (A1 + R)
  return (q, To - q * R)
end

# The temperature the layer's grid is formed at: the wall's where it is held,
# the cell's at an adiabatic wall, and at a conjugate wall the balance of the
# heat conducted across the layer at the cell's conductivity, which is the far
# side's temperature with no resistance and the cell's with a large one.
@inline layerWallTemperature(::Nothing, m, physics, v, h) = v[layout(physics).iT]
@inline layerWallTemperature(Tw::Float64, m, physics, v, h) = convert(eltype(v), Tw)
@inline function layerWallTemperature(w::ConjugateWall, m, physics, v, h)
  k = cellConductivity(m.conduction, physics, v, cellViscosity(m.law, physics, v))
  return conjugateWallTemperature(w, k, v[layout(physics).iT], h)
end

# A layer with no velocity across it conducts the heat a wall holding its
# temperature gives it, and at a conjugate wall the notional solid in series,
# 'k (T_ref - T_h) / (h + k R)'.
@inline conductionOnly(::Nothing, k, Th, h) = zero(Th)
@inline conductionOnly(Tw::Float64, k, Th, h) = k * (convert(typeof(Th), Tw) - Th) / h
@inline conductionOnly(w::ConjugateWall, k, Th, h) =
  k * (convert(typeof(Th), w.outside) - Th) / (h + k * convert(typeof(Th), wallResistance(w)))

# The wall's temperature under a layer at rest: the one the layer was formed
# at, or behind the solid the heat 'q' crosses.
@inline restingWallTemperature(Tw, q, T0) = T0
@inline restingWallTemperature(w::ConjugateWall, q, T0) =
  convert(typeof(q), w.outside) - q * convert(typeof(q), wallResistance(w))

# A primitive state at another temperature, its pressure and composition kept.
@inline withTemperature(physics, v::SmallVec{NP}, t) where {NP} =
  SmallVec(i -> i == layout(physics).iT ? t : v[i], Val(NP))

@inline wallModelFlux(m::TransportModel, wall, physics::NavierStokes, v, uw, Tw, nOut, y) =
  SmallVec(_ -> zero(eltype(v)), Val(nVars(physics)))
@inline wallModelFlux(c::CompositeTransport, wall, physics::NavierStokes, v, uw, Tw, nOut, y) =
  memberWallFlux(c.members, wall, physics, v, uw, Tw, nOut, y)
@inline memberWallFlux(ms::Tuple{Any}, wall, physics, v, uw, Tw, nOut, y) =
  wallModelFlux(ms[1], wall, physics, v, uw, Tw, nOut, y)
@inline memberWallFlux(ms::Tuple, wall, physics, v, uw, Tw, nOut, y) =
  wallModelFlux(first(ms), wall, physics, v, uw, Tw, nOut, y) +
  memberWallFlux(Base.tail(ms), wall, physics, v, uw, Tw, nOut, y)

@inline wallVelocityOf(::Nothing, ::Val{D}, ::Type{T}) where {D,T} = SmallVec(_ -> zero(T), Val(D))
@inline wallVelocityOf(uw::SmallVec{D}, ::Val{D}, ::Type{T}) where {D,T} = convert(SmallVec{D,T}, uw)

# The heat into the flow at a wall holding its temperature: rho c_p u_tau
# (T_w - T) / T+, written as the conduction k (T_w - T) / y times Pr y+ / T+,
# which is one in the viscous sublayer, so a wall at rest relative to the flow
# conducts as a resolved wall does. An adiabatic wall takes none.
@inline wallHeatFlux(::Nothing, thermal, m, physics, v, mu, rho, utau, y, nu) = zero(y)
@inline function wallHeatFlux(Tw::Float64, thermal, m::NewtonianFluid, physics, v, mu, rho, utau,
                              y, nu)
  k, ratio = layerConduction(thermal, m, physics, v, mu, utau, y, nu)
  return k * (convert(typeof(y), Tw) - v[layout(physics).iT]) / y * ratio
end

# Through a conjugate wall the heat crosses the layer, of conductance
# 'G = k ratio / y', and the notional solid in series, 'G (T_ref - T_h) / (1 + G R)'.
@inline function wallHeatFlux(w::ConjugateWall, thermal, m::NewtonianFluid, physics, v, mu, rho,
                              utau, y, nu)
  T        = typeof(y)
  k, ratio = layerConduction(thermal, m, physics, v, mu, utau, y, nu)
  G        = k / y * ratio
  return k * (convert(T, w.outside) - v[layout(physics).iT]) / y * ratio /
         (1 + G * convert(T, wallResistance(w)))
end

# The conductivity beside the wall and the layer's ratio to it.
@inline function layerConduction(thermal, m::NewtonianFluid, physics, v, mu, utau, y, nu)
  T  = typeof(y)
  L  = layout(physics)
  k  = cellConductivity(m.conduction, physics, v, mu)
  cp = cpEff(physics.thermo; T = v[L.iT], Y = cellComposition(physics, v))
  Pr = mu * cp / k
  yp = y * utau / nu
  ratio = yp > zero(T) ? Pr * yp / temperaturePlus(thermal, yp, Pr) : one(T)
  return k, ratio
end

# Whether a condition is a modelled wall, and whether a grid has one.
modelsWall(bd::BoundaryCondition) = false
modelsWall(bd::NoSlipWall{UW,TW,<:WallModel}) where {UW,TW} = true
hasModelledWall(grid) = any(g -> modelsWall(g.boundaryCondition), values(grid.boundaryGroup))

# A wall model states a viscous wall's shear, and a conjugate wall conducts
# heat, neither of which the Euler equations carry.
function boundaryRefusal(bd::NoSlipWall, physics::NavierStokes, grid, name)
  transportModel(physics) isa Inviscid || return nothing
  modelsWall(bd) &&
    return "A modelled NoSlipWall on :$name states a viscous wall's shear, which the " *
           "Euler equations do not carry: give the physics a transport model."
  bd.temperature isa ConjugateWall &&
    return "A NoSlipWall on :$name conducts heat through a ConjugateWall, which the " *
           "Euler equations do not conduct: give the physics a transport model."
  return nothing
end

@inline function ghostState(bd::NoSlipWall, physics::NavierStokes{D,NS,NZ}, frame,
                            u::SmallVec{N,T}, v, time) where {D,NS,NZ,N,T}
  L   = layout(physics)
  Y   = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> v[L.iZ[k]], Val(NZ))
  K   = modelScalars(physics, v)
  P   = v[L.iP]
  vel = SmallVec(i -> v[L.iu[i]], Val(D))
  ug  = wallGhostVelocity(bd.velocity, frame, vel)
  rho = wallGhostDensity(wallTemperatureAt(bd.temperature, physics, v), physics, u[L.irho], P,
                         v[L.iT], Y)
  return localGhostState(physics, rho, ug[1], ug, P, Y, Z,
                         wallModelScalars(subgridModel(physics.transport), K))
end

# A subgrid model's scalars in a no-slip wall's ghost: mirrored about zero where
# the wall holds them there, and the cell's otherwise.
@inline wallModelScalars(sgs, K) = wallHoldsModelScalars(sgs) ? -K : K

@inline wallGhostVelocity(::Nothing, frame, vel) = -vel
@inline wallGhostVelocity(uw::SmallVec{D}, frame, vel::SmallVec{D,T}) where {D,T} =
  2 * toFrame(frame, convert(SmallVec{D,T}, uw)) - vel

@inline wallGhostDensity(::Nothing, physics, rho, P, T, Y) = rho
@inline function wallGhostDensity(Tw::Real, physics, rho, P, T, Y)
  Tw = convert(typeof(T), Tw)
  return P / (gasConstant(physics.thermo; Y = Y) * max(2 * Tw - T, Tw / 2))
end

@inline boundaryFlux(bd::NoSlipWall, physics::NavierStokes, u, v) =
  boundaryFlux(SlipWall(), physics, u, v)

# The velocity of a surface, at which its stress's work on the flow is taken
# out of the heat it takes in ('surfaceLoads'): a no-slip wall's own, zero for a
# slip wall at rest, and the flow's at the face where no wall stands.
surfaceVelocity(bd::BoundaryCondition, uFace) = uFace
surfaceVelocity(bd::SlipWall, uFace::SmallVec{D}) where {D} = SmallVec(ntuple(_ -> 0.0, Val(D)))
surfaceVelocity(bd::NoSlipWall{Nothing}, uFace::SmallVec{D}) where {D} =
  SmallVec(ntuple(_ -> 0.0, Val(D)))
surfaceVelocity(bd::NoSlipWall{<:SmallVec}, uFace) = bd.velocity

evaluateBoundaryFlux!(bd::NoSlipWall, group::BoundaryGroup, F_f, U_fL, U_fR, time,
                      physics::NavierStokes, grid, exec) =
  imposeBoundaryFlux!(bd, group, F_f, U_fL, U_fR, physics, grid, exec)

@inline function checkBoundarySizes(bd::NoSlipWall{<:SmallVec},
                                    physics::NavierStokes{D}) where {D}
  length(bd.velocity) == D ||
    error("NoSlipWall: velocity has ", length(bd.velocity), " component(s) for a ", D,
          "D equation.")
  return
end

# An open boundary's vector-valued parameters are kernel arguments, so their
# length belongs to the TYPE rather than to a container the struct names: the
# caller's vector fixes it here, and 'checkBoundarySizes' is where it meets the
# physics' D and NS, which the constructor cannot see.
boundaryVector(v) = SmallVec(collect(Float64, v))

# The open boundaries are stated in the local frame whose first axis is the
# inward normal, so vel > 0 is inflow on every side of the domain. Each branch
# chooses the ghost's density, normal velocity, pressure and composition, and
# which tangential velocity it carries: the boundary's own, or the one
# extrapolated from the interior.

# The ghost's conserved state in the local frame, from its density, normal
# velocity, pressure, composition, passive scalars and a subgrid model's
# scalars, and the tangential components 2:D of 'vt'. The tangential velocity is
# in the total energy whichever branch supplied it, and every scalar is written
# on every branch, imposed or not: a ghost's rhoY is its density times its
# composition, and the density has moved.
@inline function localGhostState(physics::NavierStokes{D,NS,NZ}, rho, vel, vt::SmallVec, P, Y,
                                 Z, K) where {D,NS,NZ}
  e   = internalEnergyFromRhoP(physics.thermo; rho=rho, p=P, Y=Y)
  Et  = e + (vel*vel + tangential2(vt)) / 2
  mom = SmallVec(i -> i == 1 ? rho * vel : rho * vt[i], Val(D))
  return vcat(SmallVec((rho, mom.data..., rho * Et)), rho * Y, rho * Z, rho * K)
end

# A subgrid model's scalars in a primitive state, the block after the passive
# scalars, and a condition's stated values of them in the state's float type.
@inline modelScalars(physics::NavierStokes, v) =
  SmallVec(k -> v[layout(physics).iK[k]], Val(nModelScalars(physics)))
@inline statedModelScalars(physics, K::SmallVec{N}, ::Type{T}) where {N,T} =
  convert(SmallVec{N,T}, K)

# The squared tangential speed: components 2:D of a vector in the local frame.
@inline function tangential2(vt::SmallVec{D}) where {D}
  s = zero(eltype(vt))
  for i = 2:D
    s += vt[i]^2
  end
  return s
end

# What an inflow states of the composition and passive scalars it carries in.
abstract type InflowScalars end

"""
    StatedFlux()

An inflow's statement of the composition and passive scalars it carries in:
each one's whole flux through a face the flow enters, the face's mass flux
times the stated value, whatever the face's diffusion and whatever composition
its inviscid flux carried, Danckwerts' condition as Cantera's inlet states it
[Danckwerts1953](@cite). A species diffusing upstream, as the hydrogen a rich
flame makes does, then stays in the domain, the cell beside the inlet holding
the tail its diffusion and the stream balance, and the elements entering are
the stream's however near the inlet stands. The energy takes each species'
enthalpy times what its flux gained, as a diffusion flux carries it. The
default of `Inlet`, `Pressure`, `TotalPressure` and `NonReflectingInlet`; where
the flow leaves, the faces' own fluxes stand.
"""
struct StatedFlux <: InflowScalars end

"""
    StatedValues()

An inflow's statement of its composition and passive scalars as their values
at its faces, the ghost's, the face fluxes formed from them as anywhere else:
a species diffusing upstream leaves through the inflow by diffusion, and in a
flame whose inlet stands in that tail the elements are not kept. The
statement before [`StatedFlux`](@ref) was the default.
"""
struct StatedValues <: InflowScalars end

"""
    Inlet(; pressure, density, velocity, Y = [], Z = [], K = [], scalars = StatedFlux())

An inflow of a known state: everything imposed where it is supersonic, and
where it is subsonic all but the leaving acoustic wave, whose Riemann invariant
comes from the inside. `Y` is the composition, `Z` the passive scalars and `K` a
subgrid model's scalars it carries in, such as `KEquation`'s subgrid energy. It
holds its values, so it reflects a sound wave almost whole. `scalars` says how
it states `Y` and `Z`: their whole flux, [`StatedFlux`](@ref), or their values,
[`StatedValues`](@ref).
"""
struct Inlet{D,NY,NZ,NK,SI} <: GhostStateCondition
  pressure :: Float64
  density  :: Float64
  velocity :: SmallVec{D,Float64}
  Y        :: SmallVec{NY,Float64}
  Z        :: SmallVec{NZ,Float64}
  K        :: SmallVec{NK,Float64}
  scalars  :: SI
end

function Inlet(; pressure, density, velocity, Y=Float64[], Z=Float64[], K=Float64[],
               scalars::InflowScalars = StatedFlux())
  u, y, z, k = boundaryVector(velocity), boundaryVector(Y), boundaryVector(Z), boundaryVector(K)
  return Inlet{length(u),length(y),length(z),length(k),typeof(scalars)}(pressure, density, u, y,
                                                                       z, k, scalars)
end

# Density, velocity, composition and passive scalars are imposed. Subsonic, the
# pressure comes from the outgoing characteristic; supersonic, it is imposed
# too. A condition's parameters are Float64 and are taken in the state's float
# type.
@inline function ghostState(bd::Inlet, physics::NavierStokes{D,NS,NZ}, frame,
                            u::SmallVec{N,T}, v, time) where {D,NS,NZ,N,T}
  L     = layout(physics)
  inVel = toFrame(frame, convert(SmallVec{D,T}, bd.velocity))
  rhoIn = convert(T, bd.density)
  PIn   = convert(T, bd.pressure)
  YIn   = convert(SmallVec{nComposition(physics),T}, bd.Y)
  ZIn   = convert(SmallVec{NZ,T}, bd.Z)
  KIn   = statedModelScalars(physics, bd.K, T)

  rho = u[L.irho]
  vel = v[L.iu[1]]
  P   = v[L.iP]
  c   = soundSpeed(physics.thermo; rho=rho, p=P, T=v[L.iT],
                   Y=SmallVec(k -> v[L.iY[k]], Val(nComposition(physics))))
  TIn = temperatureFromRhoP(physics.thermo; rho=rhoIn, p=PIn, Y=YIn)
  cIn = soundSpeed(physics.thermo; rho=rhoIn, p=PIn, T=TIn, Y=YIn)

  P_new = inVel[1] - cIn < 0 ? P + rho * c * (inVel[1] - vel) : PIn
  return localGhostState(physics, rhoIn, inVel[1], inVel, P_new, YIn, ZIn, KIn)
end

# An inflow whose state is each face's own, an 'Inlet' at every face: its
# density, velocity and pressure a row a face of 'values', '(rho, u..., P)',
# which a 'Recycling' callback writes between steps; its scalars stated as an
# 'Inlet''s are.
struct RecycledInlet{D,NY,NZ,NK,SI,A<:AbstractMatrix{Float64}} <: GhostStateCondition
  values  :: A
  Y       :: SmallVec{NY,Float64}
  Z       :: SmallVec{NZ,Float64}
  K       :: SmallVec{NK,Float64}
  scalars :: SI
end

launchConverted!(RecycledInlet)

@inline function atFaceCondition(bd::RecycledInlet{D,NY,NZ,NK,SI}, grid, f) where {D,NY,NZ,NK,SI}
  w = bd.values
  return Inlet{D,NY,NZ,NK,SI}(w[f, D + 2], w[f, 1], SmallVec(k -> w[f, 1 + k], Val(D)), bd.Y, bd.Z,
                              bd.K, bd.scalars)
end

@inline function checkBoundarySizes(bd::RecycledInlet{D,NY,NZ,NK},
                                    physics::NavierStokes{D2,NS,NZ2}) where {D,NY,NZ,NK,D2,NS,NZ2}
  D == D2 || error("RecycledInlet: a velocity of ", D, " component(s) for a ", D2, "D equation.")
  return
end

"""
    Pressure(; pressure, density, velocity, Y = [], Z = [], K = [], scalars = StatedFlux())

An opening the flow may cross either way, which reads the sign of the normal
velocity at each face every step and imposes the entering waves: nothing at a
supersonic outflow, the pressure at a subsonic one, all but the normal velocity
at a subsonic inflow, everything at a supersonic one. For a plane whose flow
direction is part of the solution; `Inlet` and `Outlet` are its two ends with
the branch fixed. Where the flow enters, `scalars` states `Y` and `Z` as
`Inlet`'s does.
"""
struct Pressure{D,NY,NZ,NK,SI} <: GhostStateCondition
  pressure :: Float64
  density  :: Float64
  velocity :: SmallVec{D,Float64}
  Y        :: SmallVec{NY,Float64}
  Z        :: SmallVec{NZ,Float64}
  K        :: SmallVec{NK,Float64}
  scalars  :: SI
end

function Pressure(; pressure, density, velocity, Y=Float64[], Z=Float64[], K=Float64[],
                  scalars::InflowScalars = StatedFlux())
  pressure > 0 && isfinite(pressure) ||
    error("Pressure boundary: the static pressure must be positive and finite, not ", pressure)
  density > 0 && isfinite(density) ||
    error("Pressure boundary: the density must be positive and finite, not ", density)
  u, y, z, k = boundaryVector(velocity), boundaryVector(Y), boundaryVector(Z), boundaryVector(K)
  return Pressure{length(u),length(y),length(z),length(k),typeof(scalars)}(pressure, density, u, y,
                                                                          z, k, scalars)
end

@inline function ghostState(bd::Pressure, physics::NavierStokes{D,NS,NZ}, frame,
                            u::SmallVec{N,T}, v, time) where {D,NS,NZ,N,T}
  L     = layout(physics)
  inVel = toFrame(frame, convert(SmallVec{D,T}, bd.velocity))
  rhoIn = convert(T, bd.density)
  PIn   = convert(T, bd.pressure)
  YIn   = convert(SmallVec{nComposition(physics),T}, bd.Y)
  ZIn   = convert(SmallVec{NZ,T}, bd.Z)
  KIn   = statedModelScalars(physics, bd.K, T)
  vEx   = SmallVec(i -> v[L.iu[i]], Val(D))

  rho = u[L.irho]
  vel = v[L.iu[1]]
  P   = v[L.iP]
  Y   = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> v[L.iZ[k]], Val(NZ))
  K   = modelScalars(physics, v)
  c   = soundSpeed(physics.thermo; rho=rho, p=P, T=v[L.iT], Y=Y)

  if vel + c < 0
    # Supersonic outflow: every characteristic leaves, so nothing is imposed.
    return localGhostState(physics, rho, vel, vEx, P, Y, Z, K)
  elseif vel < 0
    # Subsonic outflow: the pressure is what the one entering wave carries.
    # Density follows the entropy characteristic and the normal velocity the
    # outgoing one, both of which leave the domain here.
    P_new = PIn
    return localGhostState(physics, rho + (P_new - P) / (c * c), vel + (P_new - P) / (c * rho),
                           vEx, P_new, Y, Z, K)
  elseif vel - c < 0
    # Subsonic inflow: density, pressure, the scalars and the tangential are
    # imposed, and the normal velocity keeps the one leaving wave's Riemann
    # invariant, 'u - 2c/(gamma - 1)'. The velocity itself carries the entering
    # wave too, and copied from an extrapolated face state it made an inflow
    # grow without bound.
    TIn = temperatureFromRhoP(physics.thermo; rho=rhoIn, p=PIn, Y=YIn)
    cIn = soundSpeed(physics.thermo; rho=rhoIn, p=PIn, T=TIn, Y=YIn)
    rise = invariantRise(physics.thermo; Ta=v[L.iT], ca=c, Tb=TIn, cb=cIn, Y=YIn)
    return localGhostState(physics, rhoIn, vel + rise, inVel, PIn, YIn, ZIn, KIn)
  else
    # Supersonic inflow: nothing leaves, so the whole state is imposed.
    return localGhostState(physics, rhoIn, inVel[1], inVel, PIn, YIn, ZIn, KIn)
  end
end

"""
    TotalPressure(; totalPressure, totalTemperature, velocity, Y = [], Z = [], K = [],
                    scalars = StatedFlux())

An inflow from a reservoir of total pressure and temperature, `velocity` its
direction: the speed at the plane is part of the solution, from the leaving
wave's invariant. Where a wall starts at the inflow plane it serves, where
`Inlet`, holding the velocity at the wall too, drives gas into the leading
edge. A face the flow leaves is an outflow at the reservoir's pressure.
`scalars` states `Y` and `Z` as `Inlet`'s does.
"""
struct TotalPressure{D,NY,NZ,NK,SI} <: GhostStateCondition
  totalPressure    :: Float64
  totalTemperature :: Float64
  velocity         :: SmallVec{D,Float64}
  Y                :: SmallVec{NY,Float64}
  Z                :: SmallVec{NZ,Float64}
  K                :: SmallVec{NK,Float64}
  scalars          :: SI
end

function TotalPressure(; totalPressure, totalTemperature, velocity, Y=Float64[], Z=Float64[],
                       K=Float64[], scalars::InflowScalars = StatedFlux())
  u, y, z, k = boundaryVector(velocity), boundaryVector(Y), boundaryVector(Z), boundaryVector(K)
  return TotalPressure{length(u),length(y),length(z),length(k),typeof(scalars)}(
    totalPressure, totalTemperature, u, y, z, k, scalars)
end

# Static (P, rho) of a reservoir at (P0, T0) of composition Y isentropically
# accelerated to speed 'vel', on the gas's isentrope. A reservoir cannot drive
# a flow faster than its total enthalpy allows; asking it to is a statement that
# the boundary's total conditions do not match the flow that is actually there,
# and the ghost is then NaN, which the step's collective check reports on every
# rank where an exception in this kernel would have left one rank alone.
@inline function reservoirStatic(bd::TotalPressure, th, Y, vel)
  P0, T0 = convert(typeof(vel), bd.totalPressure), convert(typeof(vel), bd.totalTemperature)
  P, T = staticFromTotal(th; p0=P0, T0=T0, speed=vel, Y=Y)
  T > 0 || return oftype(P, NaN), oftype(P, NaN)
  return P, P / (gasConstant(th; Y=Y) * T)
end

# The reservoir's static state is evaluated only on the branches that impose
# it, at the full speed with the tangential included. The isentropic relation
# is the gas's, and for a mixture the gas is the COMPOSITION's: a branch that
# imposes the reservoir's composition expands the reservoir's gas, not the one
# at the boundary.
@inline function ghostState(bd::TotalPressure, physics::NavierStokes{D,NS,NZ}, frame,
                            u::SmallVec{N,T}, v, time) where {D,NS,NZ,N,T}
  L     = layout(physics)
  th    = physics.thermo
  inVel = toFrame(frame, convert(SmallVec{D,T}, bd.velocity))
  YIn   = convert(SmallVec{nComposition(physics),T}, bd.Y)
  ZIn   = convert(SmallVec{NZ,T}, bd.Z)
  KIn   = statedModelScalars(physics, bd.K, T)
  vEx   = SmallVec(i -> v[L.iu[i]], Val(D))

  rho = u[L.irho]
  vel = v[L.iu[1]]
  P   = v[L.iP]
  Y   = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> v[L.iZ[k]], Val(NZ))
  K   = modelScalars(physics, v)
  T0  = convert(T, bd.totalTemperature)
  c   = soundSpeed(th; rho=rho, p=P, T=v[L.iT], Y=Y)

  if vel + c < 0
    # Supersonic outflow: every characteristic leaves the domain, so the
    # boundary imposes nothing at all.
    return localGhostState(physics, rho, vel, vEx, P, Y, Z, K)
  elseif vel < 0
    # Subsonic outflow: the reservoir's pressure; characteristics give rho and u.
    P_new, _ = reservoirStatic(bd, th, Y, sqrt(vel^2 + tangential2(vEx)))
    return localGhostState(physics, rho + (P_new - P) / (c * c), vel + (P_new - P) / (c * rho),
                           vEx, P_new, Y, Z, K)
  elseif vel - c < 0
    # Subsonic inflow: the reservoir's density and pressure at the speed that
    # keeps the one leaving wave's Riemann invariant, and the tangential
    # imposed: three imposed and one taken, the number of characteristics
    # entering ('reservoirInflowSpeed', the gas's). A gas opened at rest onto
    # its own reservoir's temperature takes the reservoir at rest, and so does
    # a face far hotter than its reservoir, which no state of the reservoir's
    # keeping its invariant answers. The velocity itself carries the entering
    # wave too, and copied from an extrapolated face state it made an inflow
    # grow without bound.
    ub = reservoirInflowSpeed(th; T0=T0, vel=vel, c=c, T=v[L.iT], ut2=tangential2(inVel), Y=YIn)
    P_new, rho_new = reservoirStatic(bd, th, YIn, sqrt(ub^2 + tangential2(inVel)))
    return localGhostState(physics, rho_new, ub, inVel, P_new, YIn, ZIn, KIn)
  else
    # Supersonic inflow: the whole state is imposed.
    P_new, rho_new = reservoirStatic(bd, th, YIn, sqrt(inVel[1]^2 + tangential2(inVel)))
    return localGhostState(physics, rho_new, inVel[1], inVel, P_new, YIn, ZIn, KIn)
  end
end

@inline function checkBoundarySizes(bd::Union{Inlet,Pressure,TotalPressure},
                                    physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ}
  what = nameof(typeof(bd))
  length(bd.velocity) == D ||
    error(what, " boundary: velocity has ", length(bd.velocity),
          " component(s) for a ", D, "D equation.")
  length(bd.Y) == nComposition(physics) ||
    error(what, " boundary: Y has ", length(bd.Y), " entry/entries for an ",
          "equation with ", nComposition(physics), " composition scalar(s).")
  length(bd.Z) == NZ ||
    error(what, " boundary: Z has ", length(bd.Z), " entry/entries for an ",
          "equation with ", NZ, " passive scalar(s); an inflow imposes them.")
  checkModelScalars(what, bd.K, physics)
  return
end

# An inflow states every scalar a subgrid model owns.
function checkModelScalars(what, K, physics)
  length(K) == nModelScalars(physics) ||
    error(what, " boundary: K has ", length(K), " entry/entries for an equation whose ",
          "subgrid model owns ", nModelScalars(physics), " scalar(s); an inflow imposes them.")
  return
end

"""
    Outlet(; pressure)

An outflow at a back pressure: at a subsonic outflow the pressure is imposed and
the rest comes from the inside; at a supersonic one nothing is imposed. A face
the flow enters takes the subsonic branch. It holds the pressure, so it
reflects a sound wave almost whole.
"""
struct Outlet <: GhostStateCondition
  pressure :: Float64
end

Outlet(; pressure) = Outlet(pressure)

@inline function ghostState(bd::Outlet, physics::NavierStokes{D,NS,NZ}, frame,
                            u::SmallVec{N,T}, v, time) where {D,NS,NZ,N,T}
  L   = layout(physics)
  vEx = SmallVec(i -> v[L.iu[i]], Val(D))

  rho = u[L.irho]
  vel = v[L.iu[1]]
  P   = v[L.iP]
  Y   = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> v[L.iZ[k]], Val(NZ))
  K   = modelScalars(physics, v)
  c   = soundSpeed(physics.thermo; rho=rho, p=P, T=v[L.iT], Y=Y)

  if vel + c > 0
    # Subsonic outflow: the pressure is imposed; density follows the entropy
    # characteristic and the normal velocity the outgoing acoustic one.
    # The local frame points INTO the domain, so an outflow is vel < 0 and
    # the acoustic wave that leaves is the one at vel - c; its invariant
    # u - P/(rho c) is what gives the PLUS below.
    P_new = convert(T, bd.pressure)
    return localGhostState(physics, rho + (P_new - P) / (c*c), vel + (P_new - P) / c / rho,
                           vEx, P_new, Y, Z, K)
  end
  # Supersonic outflow: extrapolate everything.
  return localGhostState(physics, rho, vel, vEx, P, Y, Z, K)
end

# A partially non-reflecting outflow (Poinsot & Lele 1992). At a subsonic
# outflow one wave enters, the acoustic one at 'u_n + c' along the inward
# normal, its characteristic 'p + rho c u_n'. Its amplitude is a relaxation of
# the pressure toward its target, 'L = K (p - p_inf)' with
# 'K = sigma (1 - M^2) c / length', 'M' the normal Mach number, less the share
# '1 - beta' of the transverse terms the wave would otherwise carry in, as
# Yoo & Im (2007) and Lodato, Domingo & Vervisch (2008) have it:
#
#   T = u_t . grad_t p + rho c^2 div_t u_t + rho c u_t . grad_t u_n
#
# in the boundary's frame, from the gradients at the cell beside the face.
# 'beta = nothing' takes the local normal Mach number, theirs; 'beta = 1' is
# Poinsot and Lele's LODI. The ghost differs from the real side in that wave
# alone, by 'h L / (u_n + c)': its relaxation is a blend, a fraction
# 'h K / (2 (u_n + c))' of the way from the wave that reflects nothing to the
# one that holds the target pressure, held to one, where it is 'Outlet'. A
# supersonic outflow, every wave leaving, is extrapolated; a face the flow
# enters is treated as an outflow's, the pressure's wave alone relaxed, as
# 'Outlet' treats one.
"""
    NonReflectingOutlet(; pressure, length, sigma = 0.25, beta = nothing)

A partially non-reflecting outflow [PoinsotLele1992](@cite): the entering
acoustic wave is relaxed toward the target `pressure` at the rate
`sigma (1 - M^2) c / length`, `length` the domain's along the flow and `M` the
normal Mach number, so the mean pressure is held over that time and a pulse
leaves a hundredth of itself behind at the default `sigma`. The share
`1 - beta` of the transverse terms is carried across [YooIm2007](@cite), `beta`
the local normal Mach number unless given, so a vortex or a flame leaves
cleanly; `beta = 1` is Poinsot and Lele's LODI. Fully relaxed it is `Outlet`.
"""
struct NonReflectingOutlet{B} <: CharacteristicCondition
  pressure :: Float64
  length   :: Float64
  sigma    :: Float64
  beta     :: B                 # 'nothing', the local normal Mach number, or a fraction
end

function NonReflectingOutlet(; pressure, length, sigma = 0.25, beta = nothing)
  pressure > 0 && isfinite(pressure) ||
    error("NonReflectingOutlet: the target pressure must be positive and finite, not ", pressure)
  length > 0 && isfinite(length) ||
    error("NonReflectingOutlet: the length, the domain's along the flow, must be positive, not ",
          length)
  sigma >= 0 && isfinite(sigma) ||
    error("NonReflectingOutlet: sigma, the pressure's relaxation, must be non-negative, not ", sigma)
  beta === nothing || 0 <= beta <= 1 ||
    error("NonReflectingOutlet: beta, the share of the transverse terms the entering wave keeps, ",
          "lies in [0, 1], or is nothing for the local Mach number; ", beta, " does not.")
  b = beta === nothing ? nothing : Float64(beta)
  return NonReflectingOutlet{typeof(b)}(Float64(pressure), Float64(length), Float64(sigma), b)
end

@inline transverseColumns(::NonReflectingOutlet, physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ} =
  (ntuple(i -> layout(physics).iu[i], Val(D))..., layout(physics).iP)

@inline transverseShare(::Nothing, M) = M
@inline transverseShare(beta::Float64, M) = convert(typeof(M), beta)

@inline function characteristicGhost(bd::NonReflectingOutlet, physics::NavierStokes{D,NS,NZ},
                                     frame, uf::SmallVec{N,T}, vf, uc, vc, h, G,
                                     time) where {D,NS,NZ,N,T}
  L   = layout(physics)
  vEx = SmallVec(i -> vf[L.iu[i]], Val(D))

  rho = uf[L.irho]
  vel = vf[L.iu[1]]
  P   = vf[L.iP]
  Y   = SmallVec(k -> vf[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> vf[L.iZ[k]], Val(NZ))
  Km  = modelScalars(physics, vf)
  c   = soundSpeed(physics.thermo; rho=rho, p=P, T=vf[L.iT], Y=Y)

  lambda = vel + c
  lambda > 0 || return localGhostState(physics, rho, vel, vEx, P, Y, Z, Km)

  # The leaving acoustic wave from the real side at the face; the entering one
  # from the cell, its jump the transverse terms' share, and then relaxed
  # toward the wave that holds the target pressure, which 'Outlet' imposes.
  M    = min(abs(vel) / c, one(T))
  hT   = convert(T, h)
  K    = convert(T, bd.sigma) * (1 - M * M) * c / convert(T, bd.length)
  frac = min(hT * K / (2 * lambda), one(T))
  beta = transverseShare(bd.beta, M)
  rc   = rho * c
  w1   = P - rc * vel
  w5n  = vc[L.iP] + rc * vc[L.iu[1]] +
         (1 - beta) * hT * transverseAcoustic(frame, vEx, rho, c, G) / lambda
  w5   = w5n - frac * (w5n + w1 - 2 * convert(T, bd.pressure))

  PG   = (w5 + w1) / 2
  rhoG = rho + (PG - P) / (c * c)
  rhoG > 0 && PG > 0 || return localGhostState(physics, rho, vel, vEx, P, Y, Z, Km)
  return localGhostState(physics, rhoG, (w5 - w1) / (2 * rc), vEx, PG, Y, Z, Km)
end

# The transverse terms of the acoustic wave entering along the inward normal,
# 'u_t . grad_t p + rho c^2 div_t u_t + rho c u_t . grad_t u_n', in the frame
# whose first axis is that normal: 'vt' the velocity there, 'G' the gradients
# of the velocity's components and the pressure in the global frame.
@inline function transverseAcoustic(frame, vt::SmallVec{D,T}, rho, c, G) where {D,T}
  D == 1 && return zero(T)
  gp = toFrame(frame, G[D + 1])
  gu = ntuple(a -> toFrame(frame, G[a]), Val(D))
  s  = zero(T)
  for j = 2 : D
    du = toFrame(frame, SmallVec(a -> gu[a][j], Val(D)))   # each local component along axis j
    s += vt[j] * gp[j] + rho * c * c * du[j] + rho * c * vt[j] * du[1]
  end
  return s
end

# A partially non-reflecting inflow (Poinsot & Lele 1992; Yoo & Im 2007). At a
# subsonic inflow every wave enters but the acoustic one at 'u_n - c', which
# leaves, so the pressure is the flow's. The entering waves are relaxed toward
# the condition's velocity, temperature and scalars at the rate
# 'K = sigma (1 - M^2) c / length': the acoustic one toward the normal velocity,
# the entropy wave toward the target temperature's density at the face's
# pressure, the shear waves toward the tangential velocity and the scalars
# toward theirs. Each differs from the real side by 'h L / lambda', a fraction
# 'h K / lambda' of the way to what 'Inlet' would impose, held to one, where
# the velocity is 'Inlet''s. A supersonic inflow takes the condition's state
# at the face's pressure, no pressure being stated; a face the flow leaves is
# extrapolated.
"""
    NonReflectingInlet(; velocity, temperature, length, sigma = 0.25, Y = [], Z = [], K = [],
                         scalars = StatedFlux())

A partially non-reflecting inflow [PoinsotLele1992](@cite): every wave enters
but the leaving acoustic one, each relaxed toward the target velocity,
temperature and scalars at the rate `sigma (1 - M^2) c / length`, so a wave
from inside leaves through it. A larger `sigma` holds the inflow more stiffly.
`scalars` states `Y` and `Z` as `Inlet`'s does.
"""
struct NonReflectingInlet{D,NY,NZ,NK,SI} <: CharacteristicCondition
  velocity    :: SmallVec{D,Float64}
  temperature :: Float64
  Y           :: SmallVec{NY,Float64}
  Z           :: SmallVec{NZ,Float64}
  K           :: SmallVec{NK,Float64}
  length      :: Float64
  sigma       :: Float64
  scalars     :: SI
end

function NonReflectingInlet(; velocity, temperature, length, sigma = 0.25, Y = Float64[],
                            Z = Float64[], K = Float64[], scalars::InflowScalars = StatedFlux())
  temperature > 0 && isfinite(temperature) ||
    error("NonReflectingInlet: the temperature must be positive and finite, not ", temperature)
  length > 0 && isfinite(length) ||
    error("NonReflectingInlet: the length, the domain's along the flow, must be positive, not ",
          length)
  sigma >= 0 && isfinite(sigma) ||
    error("NonReflectingInlet: sigma, the relaxation, must be non-negative, not ", sigma)
  u, y, z, k = boundaryVector(velocity), boundaryVector(Y), boundaryVector(Z), boundaryVector(K)
  return NonReflectingInlet{Base.length(u),Base.length(y),Base.length(z),Base.length(k),
                            typeof(scalars)}(
    u, Float64(temperature), y, z, k, Float64(length), Float64(sigma), scalars)
end

# The inflows that state a composition and passive scalars, and how.
const ScalarInflow = Union{Inlet,Pressure,TotalPressure,NonReflectingInlet,RecycledInlet}

evaluateStatedFlux!(bd::ScalarInflow, group, F_f, physics::NavierStokes, grid, V, exec) =
  statedScalarFlux!(bd.scalars, bd, group, F_f, physics, grid, V, exec)

statedScalarFlux!(::StatedValues, bd, group, F_f, physics, grid, V, exec) = nothing

# Where the flow enters, each composition scalar's face flux is the face's mass
# flux times its stated mass fraction and each passive scalar's likewise,
# whatever the inviscid and transport fluxes carried, and the energy takes each
# species' enthalpy at the face's temperature, the two cells' mean, times what
# its flux gained, as a diffusion flux carries it. A mixture's stated fractions
# are scaled to sum to one, as a face's composition is, so the species' fluxes
# sum to the mass flux. A gas with no scalars has nothing to state.
function statedScalarFlux!(::StatedFlux, bd, group, F_f, physics::NavierStokes{D,NS,NZ}, hostGrid,
                           V, exec) where {D,NS,NZ}
  NY = nComposition(physics)
  NY + NZ == 0 && return
  L         = layout(physics)
  th        = physics.thermo
  T         = eltype(F_f)
  YIn       = normalComposition(th, convert(SmallVec{NY,T}, bd.Y), one(T))
  ZIn       = convert(SmallVec{NZ,T}, bd.Z)
  ga        = boundaryArrays(hostGrid, group, exec)
  bfaces    = ga.bface
  bcells    = ga.bcell
  gcells    = ga.gcell
  normalDir = ga.normalDirection
  nf        = nComputedFaces(hostGrid)
  VY        = Val(NY)                 # a constant here, for the loop
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return
    m = F_f[f, L.irho]
    (boundaryInteriorIsR(normalDir, ib) ? m : -m) > zero(m) || return
    c, g = bcells[ib], gcells[ib]
    Tf = (V[c, L.iT] + V[g, L.iT]) / 2
    Yf = SmallVec(k -> (V[c, L.iY[k]] + V[g, L.iY[k]]) / 2, VY)
    h  = speciesEnthalpy(th, Tf, Yf)
    q  = zero(m)
    for k = 1 : NY
      Fk = m * YIn[k]
      q += h[k] * (Fk - F_f[f, L.irhoY[k]])
      F_f[f, L.irhoY[k]] = Fk
    end
    for k = 1 : NZ
      F_f[f, L.irhoZ[k]] = m * ZIn[k]
    end
    F_f[f, L.irhoEt] += q
  end
  return
end

@inline function characteristicGhost(bd::NonReflectingInlet, physics::NavierStokes{D,NS,NZ},
                                     frame, uf::SmallVec{N,T}, vf, uc, vc, h, G,
                                     time) where {D,NS,NZ,N,T}
  L     = layout(physics)
  th    = physics.thermo
  inVel = toFrame(frame, convert(SmallVec{D,T}, bd.velocity))
  YIn   = convert(SmallVec{nComposition(physics),T}, bd.Y)
  ZIn   = convert(SmallVec{NZ,T}, bd.Z)
  KIn   = statedModelScalars(physics, bd.K, T)
  TIn   = convert(T, bd.temperature)
  vEx   = SmallVec(i -> vf[L.iu[i]], Val(D))

  rho = uf[L.irho]
  vel = vf[L.iu[1]]
  P   = vf[L.iP]
  Y   = SmallVec(k -> vf[L.iY[k]], Val(nComposition(physics)))
  Z   = SmallVec(k -> vf[L.iZ[k]], Val(NZ))
  Km  = modelScalars(physics, vf)
  c   = soundSpeed(th; rho=rho, p=P, T=vf[L.iT], Y=Y)

  vel > 0 || return localGhostState(physics, rho, vel, vEx, P, Y, Z, Km)
  vel - c < 0 ||
    return localGhostState(physics, P / (gasConstant(th; Y=YIn) * TIn), inVel[1], inVel, P, YIn, ZIn,
                           KIn)

  # The leaving acoustic wave from the real side at the face; the entering
  # ones from the cell, each relaxed toward what 'Inlet' would impose: the
  # acoustic one toward the target's normal velocity, the cell's entropy at the
  # ghost's pressure toward the target temperature's, the tangential velocity
  # and the scalars toward theirs.
  vtc = SmallVec(i -> vc[L.iu[i]], Val(D))
  Yc  = SmallVec(k -> vc[L.iY[k]], Val(nComposition(physics)))
  Zc  = SmallVec(k -> vc[L.iZ[k]], Val(NZ))
  Kc  = modelScalars(physics, vc)

  M  = vel / c
  hT = convert(T, h)
  K  = convert(T, bd.sigma) * (1 - M * M) * c / convert(T, bd.length)
  fA = min(hT * K / (vel + c), one(T))    # the acoustic wave
  fE = min(hT * K / vel, one(T))          # the entropy, shear and scalar waves

  rc   = rho * c
  w1   = P - rc * vel
  w5n  = vc[L.iP] + rc * vc[L.iu[1]]
  w5   = w5n - fA * (w5n - w1 - 2 * rc * inVel[1])
  PG   = (w5 + w1) / 2
  uG   = (w5 - w1) / (2 * rc)
  rhoM = uc[L.irho] + (PG - vc[L.iP]) / (c * c)
  rhoT = PG / (gasConstant(th; Y=YIn) * TIn)
  rhoG = rhoM - fE * (rhoM - rhoT)
  rhoG > 0 && PG > 0 || return localGhostState(physics, rho, vel, vEx, P, Y, Z, Km)
  vt = SmallVec(i -> i == 1 ? uG : vtc[i] + fE * (inVel[i] - vtc[i]), Val(D))
  return localGhostState(physics, rhoG, uG, vt, PG, Yc + fE * (YIn - Yc), Zc + fE * (ZIn - Zc),
                         Kc + fE * (KIn - Kc))
end

@inline function checkBoundarySizes(bd::NonReflectingInlet,
                                    physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ}
  Base.length(bd.velocity) == D ||
    error("NonReflectingInlet boundary: velocity has ", Base.length(bd.velocity),
          " component(s) for a ", D, "D equation.")
  Base.length(bd.Y) == nComposition(physics) ||
    error("NonReflectingInlet boundary: Y has ", Base.length(bd.Y), " entry/entries for an ",
          "equation with ", nComposition(physics), " composition scalar(s).")
  Base.length(bd.Z) == NZ ||
    error("NonReflectingInlet boundary: Z has ", Base.length(bd.Z), " entry/entries for an ",
          "equation with ", NZ, " passive scalar(s); an inflow imposes them.")
  checkModelScalars("NonReflectingInlet", bd.K, physics)
  return
end
