# A cell's gas frozen over a step for the double flux: the tangent plane of
# its internal energy per volume at the step's start, which is homogeneous of
# degree one in the density, the scalars' densities and the pressure,
#
#   rho e = rho A + sum_k rho Y_k B_k + p / (gamma - 1),
#
# 'gamma' the gas's ratio of heat capacities and B_k how the energy per volume
# moves with the composition's density at fixed density and pressure
# ('energyAtFixedPressure'). A is what makes the plane pass through the cell's
# own state, so its pressure is the cell's to round-off whatever the rounding
# of the gas's derivatives. The pressure is then linear in the conserved
# variables, so a contact at one pressure and velocity keeps both. The
# temperature is the pressure over the density and the cell's gas constant: a
# face flux reads only the pressure it gives.
struct FrozenGas{T,N} <: ThermoModel
  gamma   :: T
  offset  :: T
  R       :: T
  species :: SmallVec{N,T}
end

@inline function frozenOffset(th::FrozenGas{T,N}, Y) where {T,N}
  a = th.offset
  for k = 1:N
    a += Y[k] * th.species[k]
  end
  return a
end

@inline pressure(th::FrozenGas; rho, T, Y=nothing) = rho * th.R * T
@inline temperatureFromE(th::FrozenGas; rho=nothing, e, Y) =
  (e - frozenOffset(th, Y)) * (th.gamma - 1) / th.R
@inline temperatureFromH(th::FrozenGas; rho=nothing, h, Y) =
  (h - frozenOffset(th, Y)) * (th.gamma - 1) / (th.gamma * th.R)
@inline internalEnergy(th::FrozenGas; rho=nothing, T, Y) =
  frozenOffset(th, Y) + th.R * T / (th.gamma - 1)
@inline internalEnergyFromRhoP(th::FrozenGas; rho, p, Y) =
  frozenOffset(th, Y) + p / (rho * (th.gamma - 1))
@inline enthalpy(th::FrozenGas; rho=nothing, T, Y) =
  frozenOffset(th, Y) + th.gamma * th.R * T / (th.gamma - 1)
@inline gammaEff(th::FrozenGas; T, Y=nothing) = th.gamma
@inline gasConstant(th::FrozenGas; Y=nothing) = th.R
@inline cpEff(th::FrozenGas; T, Y=nothing) = th.gamma * th.R / (th.gamma - 1)
@inline energyAtFixedPressure(th::FrozenGas, T, Y) = (frozenOffset(th, Y), th.species)

# The float type a gas holds its numbers in, which the frozen gases' table
# takes.
thermoFloat(::IdealGas{T}) where {T} = T
thermoFloat(::OneStepReacIdealGas{T}) where {T} = T
thermoFloat(::IdealGasMixture{N,F}) where {N,F} = F

# A cell's frozen gas as a row of the table: gamma, A, R, then B_k.
@inline frozenColumns(physics::NavierStokes) = 3 + nComposition(physics)

frozenTable(physics::NavierStokes, nCells, exec) =
  deviceStore(exec, zeros(thermoFloat(physics.thermo), nCells, frozenColumns(physics)))

@inline function freezeState(physics::NavierStokes{D,NS,NZ}, u, v) where {D,NS,NZ}
  th    = physics.thermo
  L     = layout(physics)
  T     = v[L.iT]
  rho   = u[L.irho]
  Y     = SmallVec(k -> u[L.irhoY[k]] / rho, Val(nComposition(physics)))
  gamma = gammaEff(th; T = T, Y = Y)
  _, eY = energyAtFixedPressure(th, T, Y)
  A = u[L.irhoEt] / rho - v[L.iu2] / 2 - v[L.iP] / (rho * (gamma - 1))
  for k = 1:nComposition(physics)
    A -= Y[k] * eY[k]
  end
  return vcat(SmallVec((gamma, A, gasConstant(th; Y = Y))), eY)
end

# The flow with cell c's frozen gas, which a face flux on that cell's side
# takes. Nothing but the gas is read by a flux.
@inline function frozenGasPhysics(physics::NavierStokes{D,NS,NZ}, table, c) where {D,NS,NZ}
  N  = nComposition(physics)
  T  = eltype(table)
  fg = FrozenGas{T,N}(table[c, 1], table[c, 2], table[c, 3], SmallVec{N,T}(ntuple(k -> table[c, 3 + k], Val(N))))
  return NavierStokes{D,NS,NZ}(fg, NoSource(), physics.transport)
end

# The pressure a cell's frozen gas gives its conserved state.
@inline function frozenPressure(physics::NavierStokes{D,NS,NZ}, table, c, u) where {D,NS,NZ}
  L   = layout(physics)
  rho = u[L.irho]
  k2  = zero(rho)
  for i = 1:D
    k2 += u[L.irhou[i]]^2
  end
  rhoe = u[L.irhoEt] - k2 / (2 * rho) - rho * table[c, 2]
  for k = 1:nComposition(physics)
    rhoe -= u[L.irhoY[k]] * table[c, 3 + k]
  end
  return (table[c, 1] - 1) * rhoe
end

# A cell's state with the gas's own energy at the pressure its frozen gas
# gives, the density, velocity and scalars kept. A state with no positive
# density or frozen pressure is left as it is, for the state's bounds to find.
@inline function thawedState(physics::NavierStokes{D,NS,NZ}, table, c, u) where {D,NS,NZ}
  L   = layout(physics)
  rho = u[L.irho]
  p   = frozenPressure(physics, table, c, u)
  (rho > 0 && p > 0) || return u
  k2 = zero(rho)
  for i = 1:D
    k2 += u[L.irhou[i]]^2
  end
  Y = SmallVec(k -> u[L.irhoY[k]] / rho, Val(nComposition(physics)))
  E = rho * internalEnergyFromRhoP(physics.thermo; rho = rho, p = p, Y = Y) + k2 / (2 * rho)
  return withEnergy(physics, u, E)
end

# A cell's state with the energy its frozen gas gives it at the pressure p,
# the density, velocity and scalars kept.
@inline function atFrozenPressure(physics::NavierStokes{D,NS,NZ}, table, c, u, p) where {D,NS,NZ}
  L   = layout(physics)
  rho = u[L.irho]
  k2  = zero(rho)
  for i = 1:D
    k2 += u[L.irhou[i]]^2
  end
  rhoe = rho * table[c, 2] + p / (table[c, 1] - 1)
  for k = 1:nComposition(physics)
    rhoe += u[L.irhoY[k]] * table[c, 3 + k]
  end
  return withEnergy(physics, u, rhoe + k2 / (2 * rho))
end

# A state with its total energy replaced: a function of its own, so the
# closure building the state captures names assigned once.
@inline withEnergy(physics::NavierStokes, u, E) =
  SmallVec(k -> k == layout(physics).irhoEt ? E : u[k], Val(nVars(physics)))

# A cell's pressure, which the shocks are found by.
@inline cellPressure(physics::NavierStokes, V, c) = V[c, layout(physics).iP]

frozenGasRefusal(physics::NavierStokes) =
  physics.thermo isa FrozenGas ? "the double flux's frozen gas is not frozen again." : nothing

# A face state's density, velocity, pressure and scalars, from which each
# side's frozen gas rebuilds it.
@inline frozenFaceInput(physics::NavierStokes, u) =
  reconstructionState(PrimitiveVars(), physics, u, primitives(physics, u))

frozenFluxRefusal(::RanochaFlux, ::NavierStokes) =
  "RanochaFlux is written for an ideal gas, and the double flux forms each side's flux in " *
  "its cell's frozen gas; take KEEPFlux."
