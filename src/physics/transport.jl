# The transport models of 'NavierStokes': the viscosity and the heat conduction,
# the diffusion of its scalars, and the sum of several. 'Euler' is the same
# physics without one.

# A viscosity law: the dynamic viscosity as a function of temperature.
abstract type ViscosityLaw end

"""
    ConstantViscosity(mu)

A constant dynamic viscosity `mu`, in Pa s.
"""
struct ConstantViscosity{T} <: ViscosityLaw
  mu :: T
end

@inline viscosity(law::ConstantViscosity, T) = law.mu

withFloatType(::Type{T}, law::ConstantViscosity) where {T} = ConstantViscosity{T}(law.mu)

"""
    Sutherland(; mu = 1.716e-5, Tref = 273.15, S = 110.4)

Sutherland's law, `mu (T/Tref)^(3/2) (Tref + S)/(T + S)`, its defaults air's.
"""
struct Sutherland{T} <: ViscosityLaw
  mu   :: T
  Tref :: T
  S    :: T
end

Sutherland(; mu = 1.716e-5, Tref = 273.15, S = 110.4) = Sutherland(promote(mu, Tref, S)...)

@inline function viscosity(law::Sutherland, T)
  r = T / law.Tref
  return law.mu * r * sqrt(r) * (law.Tref + law.S) / (T + law.S)
end

withFloatType(::Type{T}, law::Sutherland) where {T} = Sutherland{T}(law.mu, law.Tref, law.S)

"""
    PowerLawViscosity(; mu, Tref, n = 0.7)

A power law of the temperature, `mu (T/Tref)^n`, as Coleman, Kim and Moser's
supersonic channel takes it at `n = 0.7` [ColemanKimMoser1995](@cite).
"""
struct PowerLawViscosity{T} <: ViscosityLaw
  mu   :: T
  Tref :: T
  n    :: T
end

PowerLawViscosity(; mu::Real, Tref::Real, n::Real = 0.7) =
  PowerLawViscosity(Float64(mu), Float64(Tref), Float64(n))

@inline viscosity(law::PowerLawViscosity, T) = law.mu * (T / law.Tref)^law.n

withFloatType(::Type{T}, law::PowerLawViscosity) where {T} = PowerLawViscosity{T}(law.mu, law.Tref, law.n)

# A viscosity law of the temperature alone, at a cell's primitive state.
@inline cellViscosity(law::ViscosityLaw, physics, v) = viscosity(law, v[layout(physics).iT])

# A conduction law: the conductivity of a cell's state.
abstract type ConductionLaw end

"""
    PrandtlConduction(Pr)

A conductivity `mu cp / Pr`, the viscosity's at a constant Prandtl number `Pr`,
the conduction of `NewtonianFluid(; law, Pr)`.
"""
struct PrandtlConduction{T} <: ConductionLaw
  Pr :: T
end

withFloatType(::Type{T}, c::PrandtlConduction) where {T} = PrandtlConduction{T}(c.Pr)

@inline cellConductivity(c::PrandtlConduction, physics, v, mu) =
  mu * cpEff(physics.thermo; T = v[layout(physics).iT], Y = cellComposition(physics, v)) / c.Pr

@inline cellComposition(physics, v) =
  SmallVec(k -> v[layout(physics).iY[k]], Val(nComposition(physics)))

# Whether a law takes its value from each cell's state into a field of the
# stage, which a face reads as its two cells' mean: a mixture's, whose rules
# cost a square of its species. A law of the temperature alone is formed at the
# face, at the two cells' mean temperature.
@inline cellField(::ViscosityLaw) = false
@inline cellField(::ConductionLaw) = false

"""
    NewtonianFluid(; law, Pr, bulk = 0.0, subgrid = NoSubgrid(), Prt = 0.9)
    NewtonianFluid(; law, conduction, bulk = 0.0, subgrid = NoSubgrid(), Prt = 0.9)

A Newtonian fluid with Fourier's heat conduction: the stress
`mu (grad u + grad u^T) + (bulk - 2mu/3) (div u) I`, `mu` from the viscosity
law `law`, `bulk` zero under Stokes' hypothesis, and the heat flux `-k grad T`
with the conductivity `k = mu cp / Pr`, or the conduction law `conduction`'s,
such as [`MixtureConductivity`](@ref). A viscosity law of the temperature
alone is taken at a face's mean temperature, and a mixture's law
([`MixtureViscosity`](@ref)) at each cell's state, a face taking the two cells'
mean. A `subgrid` model, such as
`Smagorinsky()`, adds its eddy viscosity `mu_t` to `mu` in the deviatoric
stress and `mu_t cp / Prt` to the conductivity, `Prt` the turbulent Prandtl
number; the face of a `NoSlipWall` carries none. `KEquation()` adds the
isotropic stress `-2 rho k / 3` too, and diffuses its subgrid energy `k` by
`mu + mu_t / sigmak`.
"""
struct NewtonianFluid{T, VL<:ViscosityLaw, SGS<:SubgridModel, CL<:ConductionLaw} <: TransportModel
  law        :: VL
  conduction :: CL
  bulk       :: T
  subgrid    :: SGS
  Prt        :: T
end

function NewtonianFluid(; law::ViscosityLaw, Pr::Union{Real,Nothing} = nothing,
                        conduction::Union{ConductionLaw,Nothing} = nothing, bulk::Real = 0.0,
                        subgrid::SubgridModel = NoSubgrid(), Prt::Real = 0.9)
  (Pr === nothing) != (conduction === nothing) ||
    error("NewtonianFluid: state the conduction by a Prandtl number Pr or by a conduction law, ",
          "one of the two.")
  Prt > 0 || error("NewtonianFluid: the turbulent Prandtl number Prt must be positive.")
  if conduction === nothing
    Pr, bulk, Prt = promote(Pr, bulk, Prt)
    return NewtonianFluid(law, PrandtlConduction(Pr), bulk, subgrid, Prt)
  end
  bulk, Prt = promote(bulk, Prt)
  return NewtonianFluid(law, conduction, bulk, subgrid, Prt)
end

function withFloatType(::Type{T}, m::NewtonianFluid) where {T}
  law, subgrid, cond = withFloatType(T, m.law), withFloatType(T, m.subgrid), withFloatType(T, m.conduction)
  return NewtonianFluid{T, typeof(law), typeof(subgrid), typeof(cond)}(law, cond, m.bulk, subgrid,
                                                                       m.Prt)
end

function withStorage(like, m::NewtonianFluid{T}) where {T}
  law, cond = withStorage(like, m.law), withStorage(like, m.conduction)
  return NewtonianFluid{T, typeof(law), typeof(m.subgrid), typeof(cond)}(law, cond, m.bulk,
                                                                         m.subgrid, m.Prt)
end

# A fluid of a Prandtl number is named as it was before its conduction was a
# law, and without a subgrid model as before it could carry one, so a restart
# file from then still names this equation.
stableTypeName(::Type{NewtonianFluid{T,VL,NoSubgrid,C}}) where {T,VL,C<:PrandtlConduction} =
  string("NewtonianFluid{", stableTypeName(T), ",", stableTypeName(VL), "}")
stableTypeName(::Type{NewtonianFluid{T,VL,SGS,C}}) where {T,VL,SGS,C<:PrandtlConduction} =
  string("NewtonianFluid{", stableTypeName(T), ",", stableTypeName(VL), ",", stableTypeName(SGS), "}")

# Its laws named by their values, a mixture's by its fits.
stableName(m::NewtonianFluid) = fluidName(m.conduction, m)
fluidName(::PrandtlConduction, m::NewtonianFluid) = stableTypeName(typeof(m))
fluidName(::ConductionLaw, m::NewtonianFluid{T}) where {T} =
  string("NewtonianFluid{", stableTypeName(T), ",", stableName(m.law), ",", stableName(m.subgrid), ",",
         stableName(m.conduction), "}")

@inline subgridModel(m::NewtonianFluid) = m.subgrid

# The dynamic viscosity and the conductivity at a temperature and composition,
# with the dynamic eddy viscosity 'mut' of a subgrid model, or nothing.
@inline viscosity(m::NewtonianFluid, T) = viscosity(m.law, T)
@inline viscosity(m::NewtonianFluid, T, ::Nothing) = viscosity(m, T)
@inline viscosity(m::NewtonianFluid, T, mut) = viscosity(m, T) + mut
@inline conductivity(m::NewtonianFluid, thermo, T, Y) =
  viscosity(m, T) * cpEff(thermo; T = T, Y = Y) / m.conduction.Pr
@inline conductivity(m::NewtonianFluid, thermo, T, Y, ::Nothing) = conductivity(m, thermo, T, Y)
@inline conductivity(m::NewtonianFluid, thermo, T, Y, mut) =
  (viscosity(m, T) / m.conduction.Pr + mut / m.Prt) * cpEff(thermo; T = T, Y = Y)

# A molecular viscosity with an eddy viscosity, or without one.
@inline withEddy(mu, ::Nothing) = mu
@inline withEddy(mu, mut) = mu + mut

# A face's molecular viscosity and conductivity: of the laws at the face's
# temperature, or the two cells' mean 'coef' where the laws take a field.
@inline faceViscosity(m::NewtonianFluid, T, ::Nothing) = viscosity(m, T)
@inline faceViscosity(m::NewtonianFluid, T, coef) = coef[1]
@inline faceConductivity(m::NewtonianFluid, thermo, T, Y, mut, ::Nothing) =
  conductivity(m, thermo, T, Y, mut)
@inline faceConductivity(m::NewtonianFluid, thermo, T, Y, ::Nothing, ::Nothing) =
  conductivity(m, thermo, T, Y)
@inline faceConductivity(m::NewtonianFluid, thermo, T, Y, ::Nothing, coef) = coef[2]
@inline faceConductivity(m::NewtonianFluid, thermo, T, Y, mut, coef) =
  coef[2] + mut / m.Prt * cpEff(thermo; T = T, Y = Y)

# Where a law takes a field, each cell's viscosity and conductivity.
@inline nCoefficients(m::NewtonianFluid, physics::NavierStokes) =
  cellField(m.law) || cellField(m.conduction) ? 2 : 0
@inline function cellCoefficients(m::NewtonianFluid, physics::NavierStokes, u, v)
  mu = cellViscosity(m.law, physics, v)
  return SmallVec((mu, cellConductivity(m.conduction, physics, v, mu)))
end

# A cell's dynamic eddy viscosity: its density times the subgrid model's
# kinematic one, from the velocity's gradients, which follow the temperature's.
@inline subgridVelocityGradient(m::NewtonianFluid, physics::NavierStokes{D}, grads) where {D} =
  velocityGradientTensor(ntuple(i -> grads[1 + i], Val(D)))

@inline dynamicEddyViscosity(m::NewtonianFluid, physics::NavierStokes, u, v, grads, delta) =
  u[layout(physics).irho] * eddyViscosity(m.subgrid, subgridVelocityGradient(m, physics, grads),
                                          delta)

# What a dynamic model filters, from a conserved state: the density, and the
# velocity, whose products with the density Favre's filter weighs.
@inline subgridDensity(physics::NavierStokes, u) = u[layout(physics).irho]
@inline function subgridVelocity(physics::NavierStokes{D}, u) where {D}
  L = layout(physics)
  return SmallVec(d -> u[L.irhou[d]], Val(D)) / u[L.irho]
end

# The molecular viscosity a dynamic model's dissipation reads, at a primitive
# state's temperature.
@inline subgridMolecularViscosity(m::NewtonianFluid, physics::NavierStokes, v) =
  cellViscosity(m.law, physics, v)

# The subgrid energy of a primitive state, 'K' its scalar, and the column of
# the conserved state that holds it, times the density.
@inline subgridEnergy(physics::NavierStokes, v) = v[layout(physics).iK[1]]
@inline subgridEnergyColumn(physics::NavierStokes) = layout(physics).irhoK[1]
@inline modelScalarColumn(physics::NavierStokes, i) = layout(physics).irhoK[i]

# The stress and the heat flux read the gradients of T and of the velocity:
# V's first 1 + D columns ('flowLayout'), in that order, and then those of a
# subgrid model's scalars where it diffuses them.
@inline nTransportGradients(m::NewtonianFluid, ::NavierStokes{D}) where {D} =
  1 + D + (diffusesModelScalars(m.subgrid) ? nModelScalars(m.subgrid) : 0)

@inline function transportColumn(::NewtonianFluid, physics::NavierStokes{D}, k) where {D}
  L = layout(physics)
  return k == 1 ? L.iT : k <= 1 + D ? L.iu[k - 1] : L.iK[k - 1 - D]
end

# What the viscous stress and the heat conduction add to the flux through a face
# along its normal 'n', in the global frame, from the two cells' primitives and
# the face gradients 'grads' = (grad T, grad u_1, ..., grad u_D): the momentum
# flux '-tau.n' and the energy flux '-u.(tau.n) + q.n', 'q = -k grad T'. The
# face's temperature, velocity and composition are the two cells' means, 'mut'
# its dynamic eddy viscosity, or nothing, and 'coef' the two cells' mean
# viscosity and conductivity where the laws take a field, or nothing. Under
# 'KEquation' the subgrid energy's isotropic stress joins the pressure
# ('withIsotropicStress'), which is not linear in the gradients, as the rest is
# ('transportGradientFlux').
@inline transportFaceFlux(m::NewtonianFluid, physics::NavierStokes, vL, vR, grads, nf, mut, coef) =
  withIsotropicStress(m.subgrid, physics, vL, vR, nf,
                      transportGradientFlux(m, physics, vL, vR, grads, nf, mut, coef))

@inline function transportGradientFlux(m::NewtonianFluid, physics::NavierStokes{D,NS,NZ}, vL, vR,
                                       grads, nf, mut, coef) where {D,NS,NZ}
  L  = layout(physics)
  T  = eltype(vL)
  n  = convert(SmallVec{D,T}, nf)
  Tf = (vL[L.iT] + vR[L.iT]) / 2
  u  = SmallVec(i -> (vL[L.iu[i]] + vR[L.iu[i]]) / 2, Val(D))
  Y  = SmallVec(k -> (vL[L.iY[k]] + vR[L.iY[k]]) / 2, Val(nComposition(physics)))

  muM  = faceViscosity(m, Tf, coef)
  mu   = withEddy(muM, mut)
  k    = faceConductivity(m, physics.thermo, Tf, Y, mut, coef)
  lam  = m.bulk - 2 * mu / 3
  divu = velocityDivergence(grads, Val(D))
  tn   = SmallVec(i -> stressAlong(grads, n, i, mu, lam, divu, Val(D)), Val(D))

  work = dot(u, tn)
  qn   = -k * dot(grads[1], n)
  return vcat(SmallVec((zero(T), (-tn).data..., qn - work)),
              scalarTransport(m.subgrid, m, physics, muM, grads, n, mut))
end

# What the fluid carries of the scalars: nothing, but a subgrid model's own,
# which it diffuses; the subgrid energy by 'mu + mu_t / sigmak', 'mu' the face's
# molecular viscosity, from its gradient, the last of the fluid's.
@inline scalarTransport(::SubgridModel, m, physics::NavierStokes{D,NS}, mu, grads, n,
                        mut) where {D,NS} = SmallVec(_ -> zero(mu), Val(NS))
@inline scalarTransport(sgs::SubgridEnergyModel, m, physics::NavierStokes{D,NS}, mu, grads, n,
                        mut) where {D,NS} =
  vcat(SmallVec(_ -> zero(mu), Val(NS - 1)),
       SmallVec(-(mu + mut / sgs.sigmak) * dot(grads[2 + D], n)))

# The subgrid energy's isotropic stress, '-2 rho k / 3', which acts as a
# pressure: its momentum flux along the face's normal and its work, from the
# two cells' mean density and mean energy, so a face where a no-slip wall holds
# the energy at zero carries none.
@inline withIsotropicStress(::SubgridModel, physics, vL, vR, nf, F) = F
@inline function withIsotropicStress(::SubgridEnergyModel, physics::NavierStokes{D,NS}, vL, vR, nf,
                                     F) where {D,NS}
  L = layout(physics)
  T = eltype(vL)
  n = convert(SmallVec{D,T}, nf)
  u = SmallVec(i -> (vL[L.iu[i]] + vR[L.iu[i]]) / 2, Val(D))
  p = 2 * (gasDensity(physics, vL) + gasDensity(physics, vR)) / 2 *
      ((subgridEnergy(physics, vL) + subgridEnergy(physics, vR)) / 2) / 3
  return F + vcat(SmallVec((zero(T), (p * n).data..., p * dot(u, n))), SmallVec(_ -> zero(T), Val(NS)))
end

# The density of a primitive state, from the gas.
@inline function gasDensity(physics::NavierStokes, v)
  L = layout(physics)
  Y = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics)))
  return v[L.iP] / (gasConstant(physics.thermo; Y = Y) * v[L.iT])
end

# What the model carries through a free-slip, adiabatic wall at rest, along 'n'
# out of the flow, from the cell beside it: its primitives 'v', its gradients
# 'grads' (ordered as for the face flux) and the distance 'd' from its value to
# its mirror image across the wall. No shear acts along the wall, no heat
# crosses it and the flow moves along it, so the stress does no work there: only
# the normal stress acts, tau_nn = 2 mu du_n/dn + lam div u, with du_n/dn taken
# to the mirror image, whose normal velocity is the cell's negated, and the
# tangential derivatives the cell's. 'mut' is the cell's eddy viscosity.
@inline function slipWallTransportFlux(m::NewtonianFluid, physics::NavierStokes{D,NS,NZ}, v,
                                       grads, nf, d, mut) where {D,NS,NZ}
  L   = layout(physics)
  T   = eltype(v)
  n   = convert(SmallVec{D,T}, nf)
  u   = SmallVec(i -> v[L.iu[i]], Val(D))
  mu  = withEddy(cellViscosity(m.law, physics, v), mut)
  lam = m.bulk - 2 * mu / 3
  dun = -2 * dot(u, n) / convert(T, d)
  nGn = zero(T)
  for i = 1 : D
    nGn += n[i] * dot(grads[1 + i], n)
  end
  divu = velocityDivergence(grads, Val(D)) - nGn + dun
  tnn  = withIsotropicNormal(m.subgrid, physics, v, 2 * mu * dun + lam * divu)
  return vcat(SmallVec((zero(T), (-tnn * n).data..., zero(T))), SmallVec(_ -> zero(T), Val(NS)))
end

# The normal stress with the subgrid energy's isotropic part, the cell's.
@inline withIsotropicNormal(::SubgridModel, physics, v, tnn) = tnn
@inline withIsotropicNormal(::SubgridEnergyModel, physics, v, tnn) =
  tnn - 2 * gasDensity(physics, v) * subgridEnergy(physics, v) / 3

# The largest diffusivity a cell's state has under the model, which bounds an
# explicit step: the normal stress's (4/3 mu + bulk)/rho, or the conduction's,
# which diffuses the internal energy and so is k/(rho cv) = gamma k/(rho cp),
# gamma mu/(rho Pr) at a Prandtl number. 'mut' is the cell's eddy viscosity, or
# nothing: it joins the stress's, and the conduction's over the turbulent
# Prandtl number.
@inline function transportDiffusivity(m::NewtonianFluid, physics::NavierStokes{D,NS,NZ}, u,
                                     v, mut) where {D,NS,NZ}
  L  = layout(physics)
  mu = cellViscosity(m.law, physics, v)
  g  = gammaEff(physics.thermo; T = v[L.iT], Y = SmallVec(k -> v[L.iY[k]], Val(nComposition(physics))))
  return largestDiffusivity(m, m.conduction, physics, v, mu, g, mut) / u[L.irho]
end

# ...from the cell's viscosity and conductivity where the laws take a field.
@inline function transportDiffusivity(m::NewtonianFluid, physics::NavierStokes{D,NS,NZ}, u, v,
                                      mut, coef::SmallVec) where {D,NS,NZ}
  L  = layout(physics)
  Y  = cellComposition(physics, v)
  g  = gammaEff(physics.thermo; T = v[L.iT], Y = Y)
  cp = cpEff(physics.thermo; T = v[L.iT], Y = Y)
  mu = coef[1]
  return withModelDiffusivity(m.subgrid, mu, mut,
                              max(4 * withEddy(mu, mut) / 3 + m.bulk,
                                  g * eddyConduction(coef[2] / cp, m, mut))) / u[L.irho]
end

@inline largestDiffusivity(m::NewtonianFluid, c::PrandtlConduction, physics, v, mu, g, ::Nothing) =
  max(4 * mu / 3 + m.bulk, g * mu / c.Pr)
@inline largestDiffusivity(m::NewtonianFluid, c::PrandtlConduction, physics, v, mu, g, mut) =
  withModelDiffusivity(m.subgrid, mu, mut,
                       max(4 * (mu + mut) / 3 + m.bulk, g * (mu / c.Pr + mut / m.Prt)))
@inline function largestDiffusivity(m::NewtonianFluid, c::ConductionLaw, physics, v, mu, g, mut)
  cp = cpEff(physics.thermo; T = v[layout(physics).iT], Y = cellComposition(physics, v))
  k  = cellConductivity(c, physics, v, mu)
  return withModelDiffusivity(m.subgrid, mu, mut,
                              max(4 * withEddy(mu, mut) / 3 + m.bulk, g * eddyConduction(k / cp, m, mut)))
end
@inline eddyConduction(a, m, ::Nothing) = a
@inline eddyConduction(a, m, mut) = a + mut / m.Prt

# ...and the subgrid energy's, 'mu + mu_t / sigmak'.
@inline withModelDiffusivity(::SubgridModel, mu, mut, d) = d
@inline withModelDiffusivity(sgs::SubgridEnergyModel, mu, mut, d) = max(d, mu + mut / sgs.sigmak)
@inline withModelDiffusivity(sgs::SubgridEnergyModel, mu, ::Nothing, d) = d

# The force a named surface feels from the flow and the heat it takes in,
# summed over its faces beside owned cells and across ranks: the pressure of the
# cell beside each face, and the stress and heat flux the face loop computes
# there. The force is (P n - tau.n) A with n pointing out of the flow. The heat
# is the transport term's energy flux less the work its stress does at the
# surface's velocity ('surfaceVelocity'), so a moving wall's work on the flow is
# not counted as heat; it is positive into the surface. A collective.
function surfaceLoads(problem::Problem{<:NavierStokes{D,NS,NZ}}, grid::Grid, U, V, t, ws, exec,
                      name::Symbol) where {D,NS,NZ}
  physics = problem.physics
  L       = layout(physics)
  group   = grid.boundaryGroup[name]
  bc      = group.boundaryCondition
  nf      = nComputedFaces(grid)
  m       = mark!(ws)
  F_f     = alloc!(ws, nf, nVars(physics))
  fill!(F_f, 0)
  transportFlux!(transportModel(physics), F_f, grid, U, V, t, problem, ws, exec)
  Fh, Vh  = Array(F_f), Array(V)
  release!(ws, m)

  force = zeros(D)
  heat  = 0.0
  for ib = 1 : group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= nf && isOwned(grid, c)) || continue
    s = LCell(grid, f) == c ? 1.0 : -1.0       # +1 where the flow is on the low side
    A = faceArea(grid, f)
    n = faceNormal(grid, f)
    for d = 1 : D
      force[d] += s * A * (Vh[c, L.iP] * n[d] + Fh[f, L.irhou[d]])
    end
    uFace = SmallVec(i -> (Float64(Vh[LCell(grid, f), L.iu[i]]) +
                           Float64(Vh[RCell(grid, f), L.iu[i]])) / 2, Val(D))
    us    = surfaceVelocity(bc, uFace)
    work  = 0.0
    for d = 1 : D
      work -= us[d] * Fh[f, L.irhou[d]]
    end
    heat += s * A * (Fh[f, L.irhoEt] + work)
  end
  return (force = [globalSum(grid, x) for x in force], heat = globalSum(grid, heat))
end

"""
    FickianDiffusion(; diffusivity, Sct = 0.7)

Fick's law for every scalar, composition and passive alike, with one
diffusivity `D`, in m²/s: scalar `k`'s mass flux is `-rho D grad S_k`. The
scalars move through the gas without moving it, and the composition carries
its partial enthalpy as energy, so a progress variable diffusing at a uniform
temperature leaves it uniform. Beside a fluid with a subgrid model in a
`CompositeTransport`, `rho D` gains the eddy viscosity over the turbulent
Schmidt number `Sct`. Refused on a physics with no scalars.
"""
struct FickianDiffusion{T} <: TransportModel
  diffusivity :: T
  Sct         :: T
end

function FickianDiffusion(; diffusivity::Real, Sct::Real = 0.7)
  Sct > 0 || error("FickianDiffusion: the turbulent Schmidt number Sct must be positive.")
  return FickianDiffusion(promote(diffusivity, Sct)...)
end

withFloatType(::Type{T}, m::FickianDiffusion) where {T} = FickianDiffusion{T}(m.diffusivity, m.Sct)

function checkTransport(::FickianDiffusion, physics::NavierStokes{D,NS}) where {D,NS}
  NS - nModelScalars(physics) > 0 ||
    error("FickianDiffusion diffuses scalars, and this equation has none: give ",
          "it nScalars or passiveScalars.")
  return nothing
end

# It reads the gradient of every scalar but a subgrid model's own, which the
# model diffuses: V's composition and passive scalars in order.
@inline nTransportGradients(::FickianDiffusion, physics::NavierStokes{D,NS}) where {D,NS} =
  NS - nModelScalars(physics)

@inline transportColumn(::FickianDiffusion, physics::NavierStokes, k) = layout(physics).iS[k]

# At the face the density is the gas's at the two cells' mean pressure,
# temperature and composition, and 'mut' the dynamic eddy viscosity, or nothing.
@inline function transportFaceFlux(m::FickianDiffusion, physics::NavierStokes{D,NS,NZ}, vL,
                                   vR, grads, nf, mut, coef) where {D,NS,NZ}
  L   = layout(physics)
  T   = eltype(vL)
  th  = physics.thermo
  n   = convert(SmallVec{D,T}, nf)
  Tf  = (vL[L.iT] + vR[L.iT]) / 2
  Pf  = (vL[L.iP] + vR[L.iP]) / 2
  Y   = SmallVec(k -> (vL[L.iY[k]] + vR[L.iY[k]]) / 2, Val(nComposition(physics)))
  rho = Pf / (gasConstant(th; Y = Y) * Tf)
  NK  = nModelScalars(physics)
  J   = SmallVec(k -> k <= NS - NK ? scalarFlux(m, rho, mut, dot(grads[min(k, NS - NK)], n)) : zero(T),
                 Val(NS))
  h   = speciesEnthalpy(th, Tf, Y)
  qY  = zero(T)
  for k = 1 : nComposition(physics)
    qY += h[k] * J[k]
  end
  return vcat(SmallVec((zero(T), ntuple(_ -> zero(T), Val(D))..., qY)), J)
end

# A scalar's mass flux along the normal from its normal derivative 'dn'.
@inline scalarFlux(m::FickianDiffusion, rho, ::Nothing, dn) = -rho * m.diffusivity * dn
@inline scalarFlux(m::FickianDiffusion, rho, mut, dn) = -(rho * m.diffusivity + mut / m.Sct) * dn

# A model whose flux is linear in the gradients is its own linear part.
@inline transportGradientFlux(m::TransportModel, physics, vL, vR, grads, nf, mut, coef) =
  transportFaceFlux(m, physics, vL, vR, grads, nf, mut, coef)

@inline transportDiffusivity(m::FickianDiffusion, physics::NavierStokes, u, v, ::Nothing) =
  m.diffusivity
@inline transportDiffusivity(m::FickianDiffusion, physics::NavierStokes{D,NS,NZ}, u, v,
                             mut) where {D,NS,NZ} =
  m.diffusivity + mut / (m.Sct * u[layout(physics).irho])

# Nothing crosses a wall, so nothing diffuses through it.
@inline slipWallTransportFlux(m::FickianDiffusion, physics::NavierStokes, v, grads, nf, d, mut) =
  SmallVec(ntuple(_ -> zero(eltype(v)), Val(nVars(physics))))

"""
    CompositeTransport(model, model, ...)

Two or more transport models acting together, each adding its face flux, such
as viscosity beside species diffusion; the step is bound by the largest
diffusivity of any. One member may carry a subgrid model, whose eddy viscosity
every member then reads.
"""
struct CompositeTransport{M<:Tuple} <: TransportModel
  members :: M
  # Stated by its type, as a device's launch rebuilds it.
  function CompositeTransport{M}(members::M) where {M<:Tuple}
    length(members) >= 2 && all(m -> m isa TransportModel && !(m isa Inviscid), members) ||
      error("CompositeTransport takes two or more transport models.")
    any(m -> m isa CompositeTransport, members) &&
      error("CompositeTransport: list the members of a composite, not the composite.")
    return new{M}(members)
  end
end

CompositeTransport(members::Tuple) = CompositeTransport{typeof(members)}(members)
CompositeTransport(members::TransportModel...) = CompositeTransport(members)

# The NewtonianFluid member of a transport model, the one that conducts heat,
# or nothing.
@inline fluidTransport(::Inviscid) = nothing
@inline fluidTransport(m::NewtonianFluid) = m
@inline fluidTransport(::TransportModel) = nothing
@inline fluidTransport(m::CompositeTransport) = findFluidTransport(m.members)
@inline findFluidTransport(::Tuple{}) = nothing
@inline findFluidTransport(t::Tuple) =
  first(t) isa NewtonianFluid ? first(t) : findFluidTransport(Base.tail(t))

# The fluid's molecular conductivity at a primitive state, or zero where no
# member conducts heat.
@inline fluidConductivity(::Nothing, physics, v) = zero(eltype(v))
@inline fluidConductivity(m::NewtonianFluid, physics, v) =
  cellConductivity(m.conduction, physics, v, cellViscosity(m.law, physics, v))

launchConverted!(CompositeTransport)

withFloatType(::Type{T}, c::CompositeTransport) where {T} =
  CompositeTransport(map(m -> withFloatType(T, m), c.members))
withStorage(like, c::CompositeTransport) = CompositeTransport(map(m -> withStorage(like, m), c.members))

# Named member by member, each by its value, as its type named it before a
# member could hold a mixture's fits.
stableName(c::CompositeTransport) =
  string("CompositeTransport{Tuple{", join(map(stableName, c.members), ","), "}}")

function checkTransport(c::CompositeTransport, physics)
  foreach(m -> checkTransport(m, physics), c.members)
  count(m -> !(subgridModel(m) isa NoSubgrid), c.members) <= 1 ||
    error("CompositeTransport: one member may carry a subgrid model, not several.")
  return nothing
end

# The subgrid model of the member that carries one, and that member's eddy
# viscosity from its own block of the gradients.
@inline subgridModel(c::CompositeTransport) = memberSubgrid(c.members)
@inline memberSubgrid(ms::Tuple{}) = NoSubgrid()
@inline memberSubgrid(ms::Tuple) = firstSubgrid(subgridModel(first(ms)), Base.tail(ms))
@inline firstSubgrid(::NoSubgrid, rest) = memberSubgrid(rest)
@inline firstSubgrid(sgs::SubgridModel, rest) = sgs

@inline dynamicEddyViscosity(c::CompositeTransport, physics, u, v, grads, delta) =
  memberEddyViscosity(c.members, physics, u, v, grads, delta)
@inline function memberEddyViscosity(ms::Tuple, physics, u, v, grads, delta)
  n    = nTransportGradients(first(ms), physics)
  own  = ntuple(i -> grads[i], Val(n))
  rest = ntuple(i -> grads[n + i], Val(length(grads) - n))
  return carriedEddyViscosity(subgridModel(first(ms)), ms, physics, u, v, own, rest, delta)
end
@inline carriedEddyViscosity(::NoSubgrid, ms, physics, u, v, own, rest, delta) =
  memberEddyViscosity(Base.tail(ms), physics, u, v, rest, delta)
@inline carriedEddyViscosity(::SubgridModel, ms, physics, u, v, own, rest, delta) =
  dynamicEddyViscosity(first(ms), physics, u, v, own, delta)

# The molecular viscosity of the member that carries the subgrid model.
@inline subgridMolecularViscosity(c::CompositeTransport, physics, v) = memberViscosity(c.members, physics, v)
@inline memberViscosity(ms::Tuple, physics, v) = carriedViscosity(subgridModel(first(ms)), ms, physics, v)
@inline carriedViscosity(::NoSubgrid, ms, physics, v) = memberViscosity(Base.tail(ms), physics, v)
@inline carriedViscosity(::SubgridModel, ms, physics, v) = subgridMolecularViscosity(first(ms), physics, v)

@inline subgridVelocityGradient(c::CompositeTransport, physics, grads) =
  memberVelocityGradient(c.members, physics, grads)
@inline function memberVelocityGradient(ms::Tuple, physics, grads)
  n    = nTransportGradients(first(ms), physics)
  own  = ntuple(i -> grads[i], Val(n))
  rest = ntuple(i -> grads[n + i], Val(length(grads) - n))
  return carriedVelocityGradient(subgridModel(first(ms)), ms, physics, own, rest)
end
@inline carriedVelocityGradient(::NoSubgrid, ms, physics, own, rest) =
  memberVelocityGradient(Base.tail(ms), physics, rest)
@inline carriedVelocityGradient(::SubgridModel, ms, physics, own, rest) =
  subgridVelocityGradient(first(ms), physics, own)

@inline nTransportGradients(c::CompositeTransport, physics) = sumGradients(c.members, physics)
@inline sumGradients(ms::Tuple{Any}, physics) = nTransportGradients(ms[1], physics)
@inline sumGradients(ms::Tuple, physics) =
  nTransportGradients(first(ms), physics) + sumGradients(Base.tail(ms), physics)

@inline transportColumn(c::CompositeTransport, physics, k) = memberColumn(c.members, physics, k)
@inline memberColumn(ms::Tuple{Any}, physics, k) = transportColumn(ms[1], physics, k)
@inline function memberColumn(ms::Tuple, physics, k)
  n = nTransportGradients(first(ms), physics)
  return k <= n ? transportColumn(first(ms), physics, k) : memberColumn(Base.tail(ms), physics, k - n)
end

# Each member's coefficients a block of the cell's, in the members' order.
@inline nCoefficients(c::CompositeTransport, physics) = sumCoefficients(c.members, physics)
@inline sumCoefficients(ms::Tuple{Any}, physics) = nCoefficients(ms[1], physics)
@inline sumCoefficients(ms::Tuple, physics) =
  nCoefficients(first(ms), physics) + sumCoefficients(Base.tail(ms), physics)
@inline cellCoefficients(c::CompositeTransport, physics, u, v) =
  memberCoefficients(c.members, physics, u, v)
@inline memberCoefficients(ms::Tuple{Any}, physics, u, v) = ownCoefficients(ms[1], physics, u, v)
@inline memberCoefficients(ms::Tuple, physics, u, v) =
  vcat(ownCoefficients(first(ms), physics, u, v), memberCoefficients(Base.tail(ms), physics, u, v))

# ...and into the stage's field, member by member at its block's offset.
@inline cellCoefficients!(P, c, at, cm::CompositeTransport, physics, u, v) =
  memberCoefficients!(P, c, at, cm.members, physics, u, v)
@inline memberCoefficients!(P, c, at, ms::Tuple{}, physics, u, v) = nothing
@inline function memberCoefficients!(P, c, at, ms::Tuple, physics, u, v)
  n = nCoefficients(first(ms), physics)
  n > 0 && cellCoefficients!(P, c, at, first(ms), physics, u, v)
  return memberCoefficients!(P, c, at + n, Base.tail(ms), physics, u, v)
end
@inline ownCoefficients(m, physics, u, v) =
  ownCoefficients(Val(nCoefficients(m, physics)), m, physics, u, v)
@inline ownCoefficients(::Val{0}, m, physics, u, v) = SmallVec{0,eltype(v)}(())
@inline ownCoefficients(::Val, m, physics, u, v) = cellCoefficients(m, physics, u, v)

# A member's block of a face's coefficients, nothing for a member that takes
# none.
@inline coefficientBlock(::Nothing, offset, ::Val) = nothing
@inline coefficientBlock(coef::SmallVec, offset, ::Val{0}) = nothing
@inline coefficientBlock(coef::SmallVec, offset, ::Val{n}) where {n} =
  SmallVec(i -> coef[offset + i], Val(n))

@inline transportFaceFlux(c::CompositeTransport, physics, vL, vR, grads, nf, mut, coef) =
  memberFlux(transportFaceFlux, c.members, physics, vL, vR, grads, nf, mut, coef, 0)
@inline transportGradientFlux(c::CompositeTransport, physics, vL, vR, grads, nf, mut, coef) =
  memberFlux(transportGradientFlux, c.members, physics, vL, vR, grads, nf, mut, coef, 0)
@inline memberFlux(flux::F, ms::Tuple{Any}, physics, vL, vR, grads, nf, mut, coef, at) where {F} =
  flux(ms[1], physics, vL, vR, grads, nf, mut,
       coefficientBlock(coef, at, Val(nCoefficients(ms[1], physics))))
@inline function memberFlux(flux::F, ms::Tuple, physics, vL, vR, grads, nf, mut, coef, at) where {F}
  n    = nTransportGradients(first(ms), physics)
  nc   = nCoefficients(first(ms), physics)
  own  = ntuple(i -> grads[i], Val(n))
  rest = ntuple(i -> grads[n + i], Val(length(grads) - n))
  return flux(first(ms), physics, vL, vR, own, nf, mut, coefficientBlock(coef, at, Val(nc))) +
         memberFlux(flux, Base.tail(ms), physics, vL, vR, rest, nf, mut, coef, at + nc)
end

@inline slipWallTransportFlux(c::CompositeTransport, physics, v, grads, nf, d, mut) =
  memberSlipFlux(c.members, physics, v, grads, nf, d, mut)
@inline memberSlipFlux(ms::Tuple{Any}, physics, v, grads, nf, d, mut) =
  slipWallTransportFlux(ms[1], physics, v, grads, nf, d, mut)
@inline function memberSlipFlux(ms::Tuple, physics, v, grads, nf, d, mut)
  n    = nTransportGradients(first(ms), physics)
  own  = ntuple(i -> grads[i], Val(n))
  rest = ntuple(i -> grads[n + i], Val(length(grads) - n))
  return slipWallTransportFlux(first(ms), physics, v, own, nf, d, mut) +
         memberSlipFlux(Base.tail(ms), physics, v, rest, nf, d, mut)
end

@inline transportDiffusivity(c::CompositeTransport, physics, u, v, mut) =
  maxDiffusivity(c.members, physics, u, v, mut)
@inline transportDiffusivity(c::CompositeTransport, physics, u, v, mut, coef::SmallVec) =
  maxDiffusivity(c.members, physics, u, v, mut, coef, 0)
@inline maxDiffusivity(ms::Tuple{Any}, physics, u, v, mut, coef, at) =
  transportDiffusivity(ms[1], physics, u, v, mut,
                       coefficientBlock(coef, at, Val(nCoefficients(ms[1], physics))))
@inline function maxDiffusivity(ms::Tuple, physics, u, v, mut, coef, at)
  n = nCoefficients(first(ms), physics)
  return max(transportDiffusivity(first(ms), physics, u, v, mut, coefficientBlock(coef, at, Val(n))),
             maxDiffusivity(Base.tail(ms), physics, u, v, mut, coef, at + n))
end
@inline maxDiffusivity(ms::Tuple{Any}, physics, u, v, mut) =
  transportDiffusivity(ms[1], physics, u, v, mut)
@inline maxDiffusivity(ms::Tuple, physics, u, v, mut) =
  max(transportDiffusivity(first(ms), physics, u, v, mut),
      maxDiffusivity(Base.tail(ms), physics, u, v, mut))

@inline function velocityDivergence(grads, ::Val{D}) where {D}
  s = zero(eltype(grads[1]))
  for i = 1 : D
    s += grads[1 + i][i]
  end
  return s
end

# Row i of the stress applied to n:
# mu * sum_j (du_i/dx_j + du_j/dx_i) n_j + lam * (div u) n_i.
@inline function stressAlong(grads, n, i, mu, lam, divu, ::Val{D}) where {D}
  s = zero(mu)
  for j = 1 : D
    s += (grads[1 + i][j] + grads[1 + j][i]) * n[j]
  end
  return mu * s + lam * divu * n[i]
end
