# A mixture's transport in the flow: its viscosity and conduction laws for
# 'NewtonianFluid', and its species' diffusion by Hirschfelder and Curtiss's
# approximation with a correction velocity, at the mixture-averaged
# diffusivities or at Lewis numbers. Each takes its coefficients from the cells'
# states into a field of the stage, which a face reads as its two cells' mean.

# Whether a cell's temperature and pressure admit the mixture rules: a cell no
# condition filled holds no state, and its coefficients are zero.
@inline usableTransportState(T, p) = T > 0 && p > 0 && isfinite(T) && isfinite(p)

# The gas's species and the fits' must be one set, the same molar masses in the
# same order.
function checkMixtureFits(fits::TransportFits{N}, physics, what) where {N}
  th = physics.thermo
  th isa IdealGasMixture ||
    error(what, " needs a gas of species, an IdealGasMixture; this gas is ", nameof(typeof(th)), ".")
  gasComposition(th) == N ||
    error(what, ": the fits hold ", N, " species and the gas ", gasComposition(th), ".")
  all(k -> isapprox(fits.molarMass[k] * th.inverseW[k], 1; rtol = 16 * eps(eltype(fits.molarMass))), 1:N) ||
    error(what, ": the fits' species are not the gas's; fit the gas's mechanism.")
  return nothing
end

"""
    MixtureViscosity(fits)

Wilke's viscosity of a mixture [Wilke1950](@cite) from its species' fits, a
[`TransportFits`](@ref) of the gas's mechanism: a viscosity law of
[`NewtonianFluid`](@ref) for an [`IdealGasMixture`](@ref) of the same species,
taken at each cell's state, a face taking its two cells' mean.
"""
struct MixtureViscosity{F<:TransportFits} <: ViscosityLaw
  fits :: F
end

launchConverted!(MixtureViscosity)

@inline cellField(::MixtureViscosity) = true
withFloatType(::Type{T}, l::MixtureViscosity) where {T} = MixtureViscosity(withFloatType(T, l.fits))
withStorage(like, l::MixtureViscosity) = MixtureViscosity(withStorage(like, l.fits))
stableName(l::MixtureViscosity) = string("MixtureViscosity{", stableName(l.fits), "}")

@inline function cellViscosity(l::MixtureViscosity, physics, v)
  L = layout(physics)
  T = v[L.iT]
  usableTransportState(T, v[L.iP]) || return zero(T)
  X, _ = moleFractions(l.fits, cellComposition(physics, v))
  return mixtureViscosity(l.fits, T, X)
end

"""
    MixtureConductivity(fits)

Mathur, Tondon and Saxena's conductivity of a mixture [Mathur1967](@cite) from
its species' fits, a [`TransportFits`](@ref) of the gas's mechanism: a
conduction law of [`NewtonianFluid`](@ref) for an [`IdealGasMixture`](@ref) of
the same species, taken at each cell's state, a face taking its two cells'
mean.
"""
struct MixtureConductivity{F<:TransportFits} <: ConductionLaw
  fits :: F
end

launchConverted!(MixtureConductivity)

@inline cellField(::MixtureConductivity) = true
withFloatType(::Type{T}, c::MixtureConductivity) where {T} = MixtureConductivity(withFloatType(T, c.fits))
withStorage(like, c::MixtureConductivity) = MixtureConductivity(withStorage(like, c.fits))
stableName(c::MixtureConductivity) = string("MixtureConductivity{", stableName(c.fits), "}")

@inline function cellConductivity(c::MixtureConductivity, physics, v, mu)
  L = layout(physics)
  T = v[L.iT]
  usableTransportState(T, v[L.iP]) || return zero(T)
  X, _ = moleFractions(c.fits, cellComposition(physics, v))
  return mixtureConductivity(c.fits, T, X)
end

launchConverted!(NewtonianFluid)

function checkTransport(m::NewtonianFluid, physics::NavierStokes)
  m.law isa MixtureViscosity && checkMixtureFits(m.law.fits, physics, "MixtureViscosity")
  m.conduction isa MixtureConductivity && checkMixtureFits(m.conduction.fits, physics, "MixtureConductivity")
  return nothing
end

# ---------------------------------------------------------------------------
# The species' diffusion. Each species' diffusivity is its own and the flux is
# Hirschfelder and Curtiss's, each species' mass flux along its mole fraction's
# gradient, made to sum to zero by a correction velocity.

# Each species' mixture-averaged diffusivity from the fits.
struct MixtureDiffusivities{F<:TransportFits}
  fits :: F
end

# One diffusivity for every species, the fluid's conductivity over 'rho cp',
# each species' over its Lewis number: 'inverseLe' a number for all, or one a
# species.
struct LewisDiffusivities{VL<:ViscosityLaw,CL<:ConductionLaw,L}
  law        :: VL
  conduction :: CL
  inverseLe  :: L
end

# 'soret' is nothing, or the light species' thermal diffusion ratios.
struct SpeciesDiffusion{DS,T,SR} <: TransportModel
  diffusivities :: DS
  Sct           :: T
  soret         :: SR
end

SpeciesDiffusion(diffusivities, Sct) = SpeciesDiffusion(diffusivities, Sct, nothing)

launchConverted!(MixtureDiffusivities)
launchConverted!(LewisDiffusivities)
launchConverted!(SpeciesDiffusion)

"""
    MixtureAveraged(fits; Sct = 0.7, soret = nothing)

The diffusion of a mixture's species at their mixture-averaged diffusivities
`D_k` from their fits, a [`TransportFits`](@ref) of the gas's mechanism:
species `k`'s mass flux is Hirschfelder and Curtiss's approximation along its
mole fraction's gradient [HirschfelderCurtiss1954](@cite),
`-rho (W_k / W) D_k grad X_k`, with a correction velocity that makes the fluxes
sum to zero [CoffeeHeimerl1981](@cite), and the energy carries each species'
enthalpy with its flux. For an [`IdealGasMixture`](@ref) of the same species,
beside a [`NewtonianFluid`](@ref) in a [`CompositeTransport`](@ref); a passive
scalar does not diffuse. The diffusivities are taken at each cell's state, a
face taking its two cells' mean; with a subgrid model each gains the eddy
viscosity over `rho Sct`.

With `soret`, the [`ThermalDiffusionRatios`](@ref) of the same mechanism, the
light species diffuse along the temperature's gradient too, the Soret effect
as Chemkin forms it [Kee1986](@cite): species `k`'s flux gains
`-rho Y_k D_k (Theta_k / X_k) grad T / T`, inside the correction velocity.
"""
function MixtureAveraged(fits::TransportFits; Sct::Real = 0.7, soret = nothing)
  Sct > 0 || error("MixtureAveraged: the turbulent Schmidt number Sct must be positive.")
  checkSoret(soret, "MixtureAveraged")
  soret === nothing || length(soret.molarMass) == length(fits.molarMass) && soret.molarMass == fits.molarMass ||
    error("MixtureAveraged: the thermal diffusion ratios are another mechanism's than the fits.")
  return SpeciesDiffusion(MixtureDiffusivities(fits), Float64(Sct), soret)
end

checkSoret(soret, name) =
  soret === nothing || soret isa ThermalDiffusionRatios ||
    error(name, ": soret is a ThermalDiffusionRatios of the mechanism, or nothing.")

"""
    UnityLewis(fluid; Sct = 0.7, soret = nothing)

The diffusion of a mixture's species at one diffusivity, `fluid`'s thermal
diffusivity `lambda / (rho cp)`, a unity Lewis number [SmookeGiovangigli1991](@cite),
with the flux of [`MixtureAveraged`](@ref), the Soret effect too with `soret`;
`fluid` is the [`NewtonianFluid`](@ref) beside it.
"""
UnityLewis(fluid::NewtonianFluid; Sct::Real = 0.7, soret = nothing) =
  ConstantLewis(fluid, 1.0; Sct = Sct, soret = soret)

"""
    ConstantLewis(fluid, Le; Sct = 0.7, soret = nothing)

The diffusion of a mixture's species at constant Lewis numbers `Le`, one for
every species or one a species: species `k`'s diffusivity is `fluid`'s thermal
diffusivity over `Le_k`, `lambda / (rho cp Le_k)` [SmookeGiovangigli1991](@cite),
with the flux of [`MixtureAveraged`](@ref) and, with `soret`, the
[`ThermalDiffusionRatios`](@ref) of the gas's mechanism, its Soret effect at
these diffusivities; `fluid` is the [`NewtonianFluid`](@ref) beside it.
"""
function ConstantLewis(fluid::NewtonianFluid, Le; Sct::Real = 0.7, soret = nothing)
  Sct > 0 || error("ConstantLewis: the turbulent Schmidt number Sct must be positive.")
  all(>(0), Le) || error("ConstantLewis: a Lewis number must be positive.")
  checkSoret(soret, "ConstantLewis")
  inv = Le isa Real ? 1.0 / Le : SmallVec(Tuple(1.0 ./ Float64.(Le)))
  return SpeciesDiffusion(LewisDiffusivities(fluid.law, fluid.conduction, inv), Float64(Sct), soret)
end

withFloatType(::Type{T}, d::MixtureDiffusivities) where {T} = MixtureDiffusivities(withFloatType(T, d.fits))
withFloatType(::Type{T}, d::LewisDiffusivities) where {T} =
  LewisDiffusivities(withFloatType(T, d.law), withFloatType(T, d.conduction), lewisIn(T, d.inverseLe))
lewisIn(::Type{T}, x::Real) where {T} = convert(T, x)
lewisIn(::Type{T}, x::SmallVec{N}) where {T,N} = SmallVec(ntuple(i -> convert(T, x[i]), Val(N)))
withFloatType(::Type{T}, m::SpeciesDiffusion) where {T} =
  SpeciesDiffusion(withFloatType(T, m.diffusivities), convert(T, m.Sct), soretIn(T, m.soret))
soretIn(::Type{T}, ::Nothing) where {T} = nothing
soretIn(::Type{T}, r::ThermalDiffusionRatios) where {T} = withFloatType(T, r)
withStorage(like, d::MixtureDiffusivities) = MixtureDiffusivities(withStorage(like, d.fits))
withStorage(like, d::LewisDiffusivities) =
  LewisDiffusivities(withStorage(like, d.law), withStorage(like, d.conduction), d.inverseLe)
withStorage(like, m::SpeciesDiffusion) =
  SpeciesDiffusion(withStorage(like, m.diffusivities), m.Sct, soretStorage(like, m.soret))
soretStorage(like, ::Nothing) = nothing
soretStorage(like, r::ThermalDiffusionRatios) = withStorage(like, r)

stableName(d::MixtureDiffusivities) = string("MixtureDiffusivities{", stableName(d.fits), "}")
stableName(d::LewisDiffusivities) =
  string("LewisDiffusivities{", stableName(d.law), ",", stableName(d.conduction), ",",
         stableTypeName(typeof(d.inverseLe)), "}")
# The Soret effect is named only where there is one, so a file written before
# it names its equation as it did.
stableName(m::SpeciesDiffusion) =
  string("SpeciesDiffusion{", stableName(m.diffusivities), ",", stableTypeName(typeof(m.Sct)),
         m.soret === nothing ? "" : "," * stableName(m.soret), "}")

function checkTransport(m::SpeciesDiffusion, physics::NavierStokes)
  checkSpeciesDiffusivities(m.diffusivities, physics)
  m.soret === nothing || length(m.soret.molarMass) == nComposition(physics) ||
    error("The thermal diffusion ratios hold ", length(m.soret.molarMass),
          " species and the gas ", nComposition(physics), ".")
  return nothing
end
checkSpeciesDiffusivities(d::MixtureDiffusivities, physics) =
  checkMixtureFits(d.fits, physics, "MixtureAveraged")
function checkSpeciesDiffusivities(d::LewisDiffusivities, physics)
  th = physics.thermo
  th isa IdealGasMixture ||
    error("ConstantLewis needs a gas of species, an IdealGasMixture; this gas is ",
          nameof(typeof(th)), ".")
  d.inverseLe isa Real || length(d.inverseLe) == gasComposition(th) ||
    error("ConstantLewis: ", length(d.inverseLe), " Lewis numbers for ", gasComposition(th),
          " species.")
  d.law isa MixtureViscosity && checkMixtureFits(d.law.fits, physics, "MixtureViscosity")
  d.conduction isa MixtureConductivity && checkMixtureFits(d.conduction.fits, physics, "MixtureConductivity")
  return nothing
end

# It reads the gradients of the composition, V's mass fractions in order,
# and with the Soret effect the temperature's after them.
@inline nTransportGradients(m::SpeciesDiffusion, physics::NavierStokes) =
  nComposition(physics) + nSoret(m.soret)
@inline transportColumn(::SpeciesDiffusion, physics::NavierStokes, k) =
  k <= nComposition(physics) ? layout(physics).iY[k] : layout(physics).iT
@inline nSoret(::Nothing) = 0
@inline nSoret(::ThermalDiffusionRatios) = 1
@inline nLight(::Nothing) = 0
@inline nLight(::ThermalDiffusionRatios{NL}) where {NL} = NL

# Its coefficients: each species' diffusivity, or the thermal diffusivity
# that every species' is at its Lewis number; then each light species'
# thermal diffusion ratio over its mole fraction.
@inline nCoefficients(m::SpeciesDiffusion, physics::NavierStokes) =
  nDiffusivities(m.diffusivities, nComposition(physics)) + nLight(m.soret)
@inline nDiffusivities(::MixtureDiffusivities, NY) = NY
@inline nDiffusivities(::LewisDiffusivities, NY) = 1

@inline function cellCoefficients(m::SpeciesDiffusion{<:MixtureDiffusivities}, physics::NavierStokes,
                                  u, v)
  L = layout(physics)
  T, p = v[L.iT], v[L.iP]
  NY = nComposition(physics)
  usableTransportState(T, p) || return SmallVec(_ -> zero(T), Val(NY + nLight(m.soret)))
  fits  = m.diffusivities.fits
  X, Wm = moleFractions(fits, cellComposition(physics, v))
  return withSoretFactors(m.soret, mixtureDiffusivities(fits, T, p, X, Wm), T, X)
end

@inline withSoretFactors(::Nothing, D, T, X) = D
@inline withSoretFactors(r::ThermalDiffusionRatios, D, T, X) = vcat(D, thermalDiffusionFactors(r, T, X))

@inline function cellCoefficients(m::SpeciesDiffusion{<:LewisDiffusivities}, physics::NavierStokes,
                                  u, v)
  L = layout(physics)
  T, rho = v[L.iT], u[L.irho]
  (usableTransportState(T, v[L.iP]) && rho > 0) || return SmallVec(_ -> zero(T), Val(1 + nLight(m.soret)))
  d  = m.diffusivities
  Y  = cellComposition(physics, v)
  mu = cellViscosity(d.law, physics, v)
  k  = cellConductivity(d.conduction, physics, v, mu)
  return withSoretFactors(m.soret, SmallVec((k / (rho * cpEff(physics.thermo; T = T, Y = Y)),)), T,
                          gasMoleFractions(m.soret, physics.thermo, Y))
end

# The mole fractions the thermal diffusion ratios read, held at 1e-20 as the
# mixture rules hold them; none without the Soret effect.
@inline gasMoleFractions(::Nothing, th, Y) = nothing
@inline function gasMoleFractions(::ThermalDiffusionRatios, th::IdealGasMixture{N}, Y) where {N}
  F = eltype(Y)
  s = zero(F)
  for k = 1 : N
    s += Y[k] * th.inverseW[k]
  end
  inverseSum = one(F) / s
  return SmallVec(k -> max(convert(F, 1e-20), Y[k] * th.inverseW[k] * inverseSum), Val(N))
end

# ...and into the stage's field, each pair once.
@inline function cellCoefficients!(P, c, at, m::SpeciesDiffusion{<:MixtureDiffusivities},
                                   physics::NavierStokes, u, v)
  L = layout(physics)
  T, p = v[L.iT], v[L.iP]
  NY = nComposition(physics)
  if !usableTransportState(T, p)
    for k = 1 : NY + nLight(m.soret)
      P[c, at + k] = zero(eltype(P))
    end
    return
  end
  fits  = m.diffusivities.fits
  X, Wm = moleFractions(fits, cellComposition(physics, v))
  mixtureDiffusivities!(P, c, at, fits, T, p, X, Wm)
  storeSoretFactors!(P, c, at + NY, m.soret, T, X)
  return
end

@inline storeSoretFactors!(P, c, at, ::Nothing, T, X) = nothing
@inline function storeSoretFactors!(P, c, at, r::ThermalDiffusionRatios{NL}, T, X) where {NL}
  f = thermalDiffusionFactors(r, T, X)
  for l = 1 : NL
    P[c, at + l] = f[l]
  end
  return
end

# Species k's diffusivity at a face from its coefficients.
@inline faceDiffusivity(d::MixtureDiffusivities, coef, k) = coef[k]
@inline faceDiffusivity(d::LewisDiffusivities, coef, k) = coef[1] * lewisFactor(d.inverseLe, k)
@inline lewisFactor(x::Real, k) = x
@inline lewisFactor(x::SmallVec, k) = x[k]

# A species' diffusivity with the eddy viscosity's, 'mut / (rho Sct)'.
@inline eddyDiffusivity(m::SpeciesDiffusion, D, rho, ::Nothing) = D
@inline eddyDiffusivity(m::SpeciesDiffusion, D, rho, mut) = D + mut / (rho * m.Sct)

# At a face: the two cells' mean pressure, temperature and composition and the
# gas's density there, the gradients of the mass fractions along the normal,
# and each species' flux
#   J_k = -rho D_k (dY_k - Y_k W sum_j dY_j / W_j) + Y_k V,
# the first term '-rho (W_k / W) D_k dX_k', the mole fraction's derivative
# formed from the mass fractions', and V the correction that makes the fluxes
# sum to zero, the face's mass fractions' sum dividing it so they sum to zero
# however near one that is. The energy carries each species' enthalpy. With the
# Soret effect a light species' flux gains '-rho Y_k D_k (Theta_k / X_k) dT / T'
# before the correction, which then covers it, as Chemkin's does.
@inline function transportFaceFlux(m::SpeciesDiffusion, physics::NavierStokes{D,NS,NZ}, vL, vR,
                                   grads, nf, mut, coef) where {D,NS,NZ}
  L  = layout(physics)
  T  = eltype(vL)
  th = physics.thermo
  NY = nComposition(physics)
  n  = convert(SmallVec{D,T}, nf)
  Tf = (vL[L.iT] + vR[L.iT]) / 2
  Pf = (vL[L.iP] + vR[L.iP]) / 2
  Y  = SmallVec(k -> (vL[L.iY[k]] + vR[L.iY[k]]) / 2, Val(NY))
  rho = Pf / (gasConstant(th; Y = Y) * Tf)
  dY  = SmallVec(k -> dot(grads[k], n), Val(NY))
  moles, dMoles, total = zero(T), zero(T), zero(T)
  for k = 1 : NY
    moles  += Y[k] * th.inverseW[k]
    dMoles += dY[k] * th.inverseW[k]
    total  += Y[k]
  end
  G  = dMoles / moles
  Jm = SmallVec(k -> -rho * eddyDiffusivity(m, faceDiffusivity(m.diffusivities, coef, k), rho, mut) *
                     (dY[k] - Y[k] * G), Val(NY))
  J0 = withSoretFlux(m.soret, m.diffusivities, Jm, rho, Y, coef, grads, n, Tf, Val(NY))
  S = zero(T)
  for k = 1 : NY
    S += J0[k]
  end
  correction = S / total
  J = SmallVec(k -> J0[k] - Y[k] * correction, Val(NY))
  h = speciesEnthalpy(th, Tf, Y)
  q = zero(T)
  for k = 1 : NY
    q += h[k] * J[k]
  end
  return vcat(SmallVec((zero(T), ntuple(_ -> zero(T), Val(D))..., q)), J,
              SmallVec(_ -> zero(T), Val(NS - NY)))
end

@inline withSoretFlux(::Nothing, d, J0, rho, Y, coef, grads, n, Tf, ::Val) = J0
@inline function withSoretFlux(r::ThermalDiffusionRatios{NL}, d, J0, rho, Y, coef, grads, n, Tf,
                               ::Val{NY}) where {NL,NY}
  dlnT = dot(grads[NY + 1], n) / Tf
  return SmallVec(Val(NY)) do k
    J = J0[k]
    for l = 1 : NL
      r.light[l] == k && (J -= rho * Y[k] * faceDiffusivity(d, coef, k) * coef[nDiffusivities(d, NY) + l] * dlnT)
    end
    J
  end
end

# The largest diffusivity a cell's state has under the model, which bounds an
# explicit step: its fastest species', from the cell's coefficients.
@inline transportDiffusivity(m::SpeciesDiffusion, physics::NavierStokes, u, v, mut) =
  transportDiffusivity(m, physics, u, v, mut, cellCoefficients(m, physics, u, v))
@inline function transportDiffusivity(m::SpeciesDiffusion, physics::NavierStokes, u, v, mut,
                                      coef::SmallVec)
  rho = u[layout(physics).irho]
  D   = zero(eltype(v))
  for k = 1 : nComposition(physics)
    D = max(D, faceDiffusivity(m.diffusivities, coef, k))
  end
  return eddyDiffusivity(m, D, rho, mut)
end

# Nothing crosses a wall, so nothing diffuses through it.
@inline slipWallTransportFlux(m::SpeciesDiffusion, physics::NavierStokes, v, grads, nf, d, mut) =
  SmallVec(ntuple(_ -> zero(eltype(v)), Val(nVars(physics))))
