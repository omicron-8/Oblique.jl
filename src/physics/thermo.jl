
# Ideal-gas thermodynamic model.

# How many composition scalars a gas fixes, or nothing where the driver says
# ('nScalars'); a mixture's is its species' count.
@inline gasComposition(::ThermoModel) = nothing

# A reconstructed face state as the gas takes it, and a composition scaled to
# sum to 'total': as they are, but for a gas whose composition sums to one.
@inline faceComposition(::ThermoModel, physics, u) = u
@inline normalComposition(::ThermoModel, Y, total) = Y

"""
    IdealGas(; Cp, gamma)

A calorically perfect gas: its heat capacity at constant pressure `Cp`, in
J/(kg K), and its ratio of heat capacities `gamma`.
"""
struct IdealGas{T} <: ThermoModel
  Cp    :: T
  Cv    :: T
  R     :: T
  gamma :: T
end

function IdealGas(; Cp, gamma)
  Cv = Cp / gamma
  R  = Cp - Cv
  return IdealGas(Cp, Cv, R, gamma)
end

withFloatType(::Type{T}, th::IdealGas) where {T} = IdealGas{T}(th.Cp, th.Cv, th.R, th.gamma)

@inline pressure(th::IdealGas; rho, T, Y=nothing) = rho * th.R * T
@inline temperatureFromE(th::IdealGas; rho=nothing, e, Y=nothing) = e / th.Cv
@inline temperatureFromH(th::IdealGas; rho=nothing, h, Y=nothing) = h / th.Cp
@inline internalEnergy(th::IdealGas; rho=nothing, T, Y=nothing) = th.Cv * T
@inline internalEnergyFromRhoP(th::IdealGas; rho, p, Y=nothing) = p / (rho * (th.gamma - 1))
@inline enthalpy(th::IdealGas; rho=nothing, T, Y=nothing) = th.Cp * T

"""
    gammaEff(thermo; T, Y)

The gas's ratio of heat capacities at the temperature `T`, in K, and at the
composition `Y` for a reacting gas. A calorically perfect gas's is a constant,
but every gas is asked at a temperature.
"""
@inline gammaEff(th::IdealGas; T, Y=nothing) = th.gamma

"""
    gasConstant(thermo; Y)

The gas's specific gas constant, in J/(kg K), at the composition `Y` for a
reacting gas.
"""
@inline gasConstant(th::IdealGas; Y=nothing) = th.R
@inline cpEff(th::IdealGas; T, Y=nothing) = th.Cp
# The composition's partial enthalpies at fixed temperature, dh/dY_k: what a
# species' diffusion flux carries as energy. A single gas has none, whatever
# scalars it is handed.
@inline speciesEnthalpy(th::IdealGas, T, Y::SmallVec{N}) where {N} = SmallVec(k -> zero(T), Val(N))
# How the internal energy per volume moves at fixed pressure: with the density
# at fixed composition, and with each composition density rho*Y_k at fixed
# density. Beyond the kinetic energy, it is what a Roe entropy wave and
# composition wave carry. A single gas's moves with neither.
@inline energyAtFixedPressure(th::IdealGas, T, Y::SmallVec{N}) where {N} =
  (zero(T), SmallVec(k -> zero(T), Val(N)))
@inline constrainU!(th::IdealGas, physics, U, mask, exec) = SolverFailure()


# One-step reacting ideal-gas model.


"""
    OneStepReacIdealGas(; Cp_u, gamma_u, Cp_b = Cp_u, gamma_b = gamma_u, Q)

A reacting gas blending an unburnt and a burnt ideal gas linearly through a
progress variable `Y`, 0 fresh and 1 burnt, which releases the heat `Q` per
kilogram as it burns. It needs one composition scalar, `nScalars = 1`, and a
source such as `OneStepReaction`; its bounds clamp `Y` to `[0, 1]`.
"""
struct OneStepReacIdealGas{T} <: ThermoModel
  Cp_u :: T
  Cp_b :: T
  Cv_u :: T
  Cv_b :: T
  R_u  :: T
  R_b  :: T
  Q    :: T
end

function OneStepReacIdealGas(; Cp_u, gamma_u, Cp_b=Cp_u, gamma_b=gamma_u, Q)
  Cv_u = Cp_u / gamma_u
  Cv_b = Cp_b / gamma_b
  R_u  = Cp_u - Cv_u
  R_b  = Cp_b - Cv_b
  return OneStepReacIdealGas(Cp_u, Cp_b, Cv_u, Cv_b, R_u, R_b, Q)
end

withFloatType(::Type{T}, th::OneStepReacIdealGas) where {T} =
  OneStepReacIdealGas{T}(th.Cp_u, th.Cp_b, th.Cv_u, th.Cv_b, th.R_u, th.R_b, th.Q)

"""
    soundSpeed(thermo; rho, p, T, Y)

The gas's sound speed at a density, pressure, temperature and composition.
"""
@inline function soundSpeed(th; rho, p, T, Y)
  gamma = gammaEff(th; T=T, Y=Y)
  return sqrtOrNaN(gamma * p / rho)
end

@inline function soundSpeedFromT(th; rho, T, Y)
  p = pressure(th; rho=rho, T=T, Y=Y)
  return soundSpeed(th; rho=rho, p=p, T=T, Y=Y)
end

# The temperature and density of a state given by the ideal-gas law, every gas
# here being ideal.
@inline temperatureFromRhoP(th; rho, p, Y = nothing) = p / (rho * gasConstant(th; Y = Y))
@inline density(th::ThermoModel; p, T, Y = nothing) = p / (gasConstant(th; Y = Y) * T)

# Partial derivatives dR/dY_k of the specific gas constant, for composition
# dilatation in low-Mach flow.
@inline speciesGasConstantDerivatives(th::IdealGas{T}, Y::SmallVec{N}) where {T,N} =
  SmallVec(k -> zero(T), Val(N))
@inline speciesGasConstantDerivatives(th::OneStepReacIdealGas, Y::SmallVec{1}) =
  SmallVec((th.R_b - th.R_u,))

# The isentrope of a calorically perfect gas, its ratio of heat capacities
# taken at the reservoir's temperature or the state imposed; a thermally
# perfect gas states its own.

# The static pressure and temperature of a reservoir at (p0, T0) accelerated
# isentropically to 'speed'.
@inline function staticFromTotal(th::ThermoModel; p0, T0, speed, Y)
  gamma, Rgas = gammaEff(th; T=T0, Y=Y), gasConstant(th; Y=Y)
  T   = T0 - (gamma - 1) / (2 * gamma * Rgas) * speed^2
  tau = T0 / T
  return p0 / tau^(gamma / (gamma - 1)), T
end

# How the leaving wave's Riemann invariant 'u - 2c/(gamma - 1)' moves the
# normal velocity from a state of sound speed ca to one of cb: the integral of
# 'dp/(rho c)' along an isentrope.
@inline function invariantRise(th::ThermoModel; Ta, ca, Tb, cb, Y)
  gas = gammaEff(th; T=Tb, Y=Y)
  return 2 * (cb - ca) / (gas - 1)
end

# The normal speed at which a reservoir at the total temperature T0 enters
# through a face whose cell holds the normal velocity 'vel', the sound speed c
# and the temperature T, the tangential speed squared 'ut2' imposed: the speed
# keeping the leaving wave's invariant 'J = u - 2c/(gamma - 1)'. The
# reservoir's total enthalpy, 'c0^2 = c_b^2 + (gamma - 1)/2 (u_b^2 + u_t^2)',
# with 'u_b = J + 2 c_b/(gamma - 1)' is a quadratic in the boundary's sound
# speed, whose larger root is the one; with no root, no state of the
# reservoir's keeping the invariant, the reservoir at rest.
@inline function reservoirInflowSpeed(th::ThermoModel; T0, vel, c, T, ut2, Y)
  gas, Rgas = gammaEff(th; T=T0, Y=Y), gasConstant(th; Y=Y)
  J    = vel - 2 * c / (gas - 1)
  a    = (gas + 1) / (gas - 1)
  c02  = gas * Rgas * T0
  disc = J^2 - a * ((gas - 1) / 2 * (J^2 + ut2) - c02)
  return disc < 0 ? zero(vel) : J + 2 * (sqrt(disc) - J) / (a * (gas - 1))
end

# The two gases blended by mass.
@inline function cvBlend(th::OneStepReacIdealGas, Y)
  Y = Y[1]
  return (1 - Y) * th.Cv_u + Y * th.Cv_b
end
@inline function rEff(th::OneStepReacIdealGas; Y)
  Y = Y[1]
  return (1 - Y) * th.R_u + Y * th.R_b
end
@inline gasConstant(th::OneStepReacIdealGas; Y) = rEff(th; Y=Y)
@inline function cpBlend(th::OneStepReacIdealGas, Y)
  Y = Y[1]
  return (1 - Y) * th.Cp_u + Y * th.Cp_b
end
@inline cpEff(th::OneStepReacIdealGas; T, Y) = cpBlend(th, Y)
@inline function gammaEff(th::OneStepReacIdealGas; T, Y)
  cv = cvBlend(th, Y)
  cp = cpBlend(th, Y)
  return cp / cv
end
@inline function temperatureFromE(th::OneStepReacIdealGas; rho=nothing, e, Y)
  cv = cvBlend(th, Y)
  return (e + th.Q * Y[1]) / cv
end
@inline function temperatureFromH(th::OneStepReacIdealGas; rho=nothing, h, Y)
  cp = cpBlend(th, Y)
  return (h + th.Q * Y[1]) / cp
end
@inline function internalEnergy(th::OneStepReacIdealGas; rho=nothing, T, Y)
  cv = cvBlend(th, Y)
  return cv * T - th.Q * Y[1]
end
@inline function pressure(th::OneStepReacIdealGas; rho, T, Y)
  R = rEff(th; Y=Y)
  return rho * R * T
end
@inline function enthalpy(th::OneStepReacIdealGas; rho=nothing, T, Y)
  cp = cpBlend(th, Y)
  return cp * T - th.Q * Y[1]
end
# The mixture is the two gases blended by mass, so a burnt fraction moving at
# fixed temperature carries the difference of their enthalpies.
@inline speciesEnthalpy(th::OneStepReacIdealGas, T, Y::SmallVec{1}) =
  SmallVec(((th.Cp_b - th.Cp_u) * T - th.Q,))
# rho e = p cv/R - Q rho Y, so at fixed pressure the density moves it by -Q Y,
# and the burnt density by T (cv_b - cv_u - cv (R_b - R_u)/R) - Q, which is -Q
# where the two gases are one.
@inline function energyAtFixedPressure(th::OneStepReacIdealGas, T, Y::SmallVec{1})
  cv = cvBlend(th, Y)
  R  = rEff(th; Y=Y)
  return (-th.Q * Y[1],
          SmallVec((T * ((th.Cv_b - th.Cv_u) - cv * (th.R_b - th.R_u) / R) - th.Q,)))
end
@inline function internalEnergyFromRhoP(th::OneStepReacIdealGas; rho, p, Y)
  R  = rEff(th; Y=Y)
  cv = cvBlend(th, Y)
  T  = p / (rho * R)
  return cv * T - th.Q * Y[1]
end

function constrainU!(th::OneStepReacIdealGas, physics::NavierStokes{D,NS,NZ}, U, mask,
                     exec) where {D,NS,NZ}
  # Limit stiff Arrhenius overshoots. Clamping rho*Y to [0,rho] keeps the
  # progress variable in [0,1] and prevents a negative temperature. The bound is
  # the gas's, so it is the composition's alone.

  L = layout(physics)
  return reduceChunks(mergeFailure, SolverFailure(),
                      exec, size(U, 1)) do lo, hi, _
    fail = SolverFailure()
    for c = lo:hi
      mask[c] || continue
      rho = U[c, L.irho]
      if rho <= zero(rho)
        fail = recordFailure(fail, NEGATIVE_DENSITY, c, rho)
        continue
      end
      for i = 1:nComposition(physics)
        k = L.irhoY[i]
        U[c, k] = clamp(U[c, k], zero(rho), rho)
      end
    end
    return fail
  end
end


# One-step reaction source.


"""
    OneStepReaction(; A, Ta)

A one-step irreversible reaction of the reacting gas's progress variable, at
the rate `rho A exp(-Ta/T) (1 - Y)`: `A` the pre-exponential factor, in 1/s,
and `Ta` the activation temperature.
"""
struct OneStepReaction{T} <: SourceModel
  A  :: T
  Ta :: T
end

OneStepReaction(; A, Ta) = OneStepReaction(A, Ta)

withFloatType(::Type{T}, s::OneStepReaction) where {T} = OneStepReaction{T}(s.A, s.Ta)

# The reaction advances the progress variable, the composition's one scalar.
function addSource!(source::OneStepReaction, physics::NavierStokes, U, V, S, mask, exec, stage)
  nComposition(physics) == 1 ||
    error("OneStepReaction: the reaction advances one progress variable, and this equation ",
          "has ", nComposition(physics), " composition scalar(s); give it nScalars = 1.")

  L = layout(physics)
  forEachCell(exec, axes(U, 1)) do c
    if !mask[c]
      return
    end

    rho = U[c, L.irho]
    T   = V[c, L.iT]
    Y   = V[c, L.iY[1]]
    omega = rho * source.A * exp(-source.Ta / T) * (1 - Y)
    S[c, L.irhoY[1]] += omega
  end

  return
end

