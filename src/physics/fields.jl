# Predefined physical fields for flow and heat-conduction physics: density,
# velocity, pressure, temperature, species mass fraction and Mach number.
# Every pointwise field computes from each cell's conserved state alone (using
# primitives(physics, u) when needed) and refuses unsupported physics by name.

"""
    DensityField()

The fluid density in each owned cell, in kg/m³. Defined for `NavierStokes`
(including `Euler`), `IncompressibleNavierStokes` and `LowMachNavierStokes`;
refused for physics without density.
"""
struct DensityField <: Field end

fieldName(::DensityField) = "Density"

physicsFieldRefusal(::DensityField, physics) =
  string("DensityField: ", nameof(typeof(physics)), " has no density.")
physicsFieldRefusal(::DensityField, ::NavierStokes)               = nothing
physicsFieldRefusal(::DensityField, ::IncompressibleNavierStokes) = nothing
physicsFieldRefusal(::DensityField, ::LowMachNavierStokes)        = nothing

@inline needsPrimitives(::DensityField, ::NavierStokes)               = false
@inline needsPrimitives(::DensityField, ::IncompressibleNavierStokes) = false
@inline needsPrimitives(::DensityField, ::LowMachNavierStokes)        = true

@inline cellValue(::DensityField, physics::NavierStokes, u, v) = u[layout(physics).irho]
@inline cellValue(::DensityField, physics::IncompressibleNavierStokes, u, v) = physics.density
@inline cellValue(::DensityField, physics::LowMachNavierStokes, u, v) = v[layout(physics).irho]

"""
    VelocityField()

The velocity vector in each owned cell, in m/s, with `dim` components. Defined
for `NavierStokes` (including `Euler`), `IncompressibleNavierStokes`,
`LowMachNavierStokes` and `VectorBurgers`; refused for scalar physics.
"""
struct VelocityField <: Field end

fieldName(::VelocityField) = "Velocity"
physicsFieldWidth(::VelocityField, physics, dim::Int) = dim
fieldIsVector(::VelocityField, problem::Problem, dim::Int) = true

function fieldComponentNames(::VelocityField, problem::Problem, dim::Integer)
  return String[string("Velocity_", AXIS_LABELS[d]) for d = 1 : Int(dim)]
end

physicsFieldRefusal(::VelocityField, physics) =
  string("VelocityField: ", nameof(typeof(physics)), " has no velocity.")
physicsFieldRefusal(::VelocityField, ::NavierStokes)               = nothing
physicsFieldRefusal(::VelocityField, ::IncompressibleNavierStokes) = nothing
physicsFieldRefusal(::VelocityField, ::LowMachNavierStokes)        = nothing
physicsFieldRefusal(::VelocityField, ::VectorBurgers)              = nothing

@inline boundWidth(::VelocityField, ::NavierStokes{D}) where {D}               = Val(D)
@inline boundWidth(::VelocityField, ::IncompressibleNavierStokes{D}) where {D} = Val(D)
@inline boundWidth(::VelocityField, ::LowMachNavierStokes{D}) where {D}        = Val(D)
@inline boundWidth(::VelocityField, ::VectorBurgers{D}) where {D}              = Val(D)

@inline needsPrimitives(::VelocityField, ::NavierStokes)               = false
@inline needsPrimitives(::VelocityField, ::IncompressibleNavierStokes) = false
@inline needsPrimitives(::VelocityField, ::LowMachNavierStokes)        = false
@inline needsPrimitives(::VelocityField, ::VectorBurgers)              = false

@inline function cellValue(::VelocityField, physics::NavierStokes{D}, u, v) where {D}
  L   = layout(physics)
  rho = u[L.irho]
  return SmallVec(i -> u[L.irhou[i]] / rho, Val(D))
end
@inline cellValue(::VelocityField, physics::IncompressibleNavierStokes{D}, u, v) where {D} =
  SmallVec(i -> u[layout(physics).iu[i]], Val(D))
@inline cellValue(::VelocityField, physics::LowMachNavierStokes{D}, u, v) where {D} =
  SmallVec(i -> u[layout(physics).iu[i]], Val(D))
@inline cellValue(::VelocityField, ::VectorBurgers{D}, u, v) where {D} = u

"""
    PressureField()

The pressure in each owned cell, in Pa: static pressure for `NavierStokes`
(including `Euler`), and hydrodynamic pressure for `IncompressibleNavierStokes`
(`p_rgh` under `Boussinesq` buoyancy) and `LowMachNavierStokes`. Refused for
physics without pressure.
"""
struct PressureField <: Field end

fieldName(::PressureField) = "Pressure"

physicsFieldRefusal(::PressureField, physics) =
  string("PressureField: ", nameof(typeof(physics)), " has no pressure.")
physicsFieldRefusal(::PressureField, ::NavierStokes)               = nothing
physicsFieldRefusal(::PressureField, ::IncompressibleNavierStokes) = nothing
physicsFieldRefusal(::PressureField, ::LowMachNavierStokes)        = nothing

@inline needsPrimitives(::PressureField, ::NavierStokes)               = true
@inline needsPrimitives(::PressureField, ::IncompressibleNavierStokes) = false
@inline needsPrimitives(::PressureField, ::LowMachNavierStokes)        = false

@inline cellValue(::PressureField, physics::NavierStokes, u, v)               = v[layout(physics).iP]
@inline cellValue(::PressureField, physics::IncompressibleNavierStokes, u, v) = u[layout(physics).iP]
@inline cellValue(::PressureField, physics::LowMachNavierStokes, u, v)        = u[layout(physics).iP]

"""
    TemperatureField()

The temperature in each owned cell, in K. Defined for `NavierStokes` (including
`Euler`), `LowMachNavierStokes`, `Diffusion`, and `IncompressibleNavierStokes`
with `Boussinesq` buoyancy; refused otherwise.
"""
struct TemperatureField <: Field end

fieldName(::TemperatureField) = "Temperature"

physicsFieldRefusal(::TemperatureField, physics) =
  string("TemperatureField: ", nameof(typeof(physics)), " has no temperature.")
physicsFieldRefusal(::TemperatureField, ::NavierStokes)        = nothing
physicsFieldRefusal(::TemperatureField, ::LowMachNavierStokes) = nothing
physicsFieldRefusal(::TemperatureField, ::Diffusion)           = nothing
physicsFieldRefusal(::TemperatureField, ::IncompressibleNavierStokes{D,NS,T,<:Boussinesq}) where {D,NS,T} =
  nothing
physicsFieldRefusal(::TemperatureField, ::IncompressibleNavierStokes{D,NS,T,NoBuoyancy}) where {D,NS,T} =
  "TemperatureField: IncompressibleNavierStokes carries no temperature without a Boussinesq buoyancy model."

@inline needsPrimitives(::TemperatureField, ::NavierStokes)               = true
@inline needsPrimitives(::TemperatureField, ::LowMachNavierStokes)        = true
@inline needsPrimitives(::TemperatureField, ::IncompressibleNavierStokes) = false
@inline needsPrimitives(::TemperatureField, ::Diffusion)                  = false

@inline cellValue(::TemperatureField, physics::NavierStokes, u, v)        = v[layout(physics).iT]
@inline cellValue(::TemperatureField, physics::LowMachNavierStokes, u, v) = v[layout(physics).iT]
@inline cellValue(::TemperatureField, physics::IncompressibleNavierStokes{D,NS,T,<:Boussinesq},
                  u, v) where {D,NS,T} = u[layout(physics).iT]
@inline cellValue(::TemperatureField, ::Diffusion, u, v)                  = u[1]

"""
    MassFractionField(mech, name)
    MassFractionField(k)

The mass fraction of species `name` of the mechanism `mech`, in a run whose gas
is that mechanism's `IdealGasMixture`, or of the `k`-th composition scalar of
any reacting or multi-species gas, in each owned cell. A name `mech` does not
hold is refused when the field is built; a run whose gas is not `mech`'s
mixture, or which carries fewer than `k` composition scalars, refuses the field
by name.
"""
struct MassFractionField{S<:Union{Nothing,String}} <: Field
  index        :: Int64
  species      :: S
  gasSignature :: UInt32
end

function MassFractionField(k::Integer)
  k >= 1 || error("MassFractionField: species index must be at least 1, not ", k, ".")
  return MassFractionField{Nothing}(Int64(k), nothing, UInt32(0))
end

function MassFractionField(mech::Mechanism, name::AbstractString)
  k = speciesIndex(mech, name)
  return MassFractionField{String}(Int64(k), String(name), IdealGasMixture(mech).signature)
end

struct BoundMassFraction
  index :: Int64
end

fieldName(f::MassFractionField{String})  = string("Y_", f.species)
fieldName(f::MassFractionField{Nothing}) = string("Y_", f.index)

physicsFieldRefusal(f::MassFractionField{String}, physics) =
  string("MassFractionField(\"", f.species, "\"): ", nameof(typeof(physics)),
         " has no composition species.")

physicsFieldRefusal(f::MassFractionField{Nothing}, physics) =
  string("MassFractionField(", f.index, "): ", nameof(typeof(physics)),
         " has no composition scalars.")

function _namedSpeciesRefusal(f::MassFractionField{String}, physics)
  th = physics.thermo
  th isa IdealGasMixture && th.signature == f.gasSignature && return nothing
  return string("MassFractionField(\"", f.species, "\"): ", nameof(typeof(physics)), " with ",
                nameof(typeof(th)), " is not the gas of the mechanism the field was built from.")
end

function _indexedSpeciesRefusal(f::MassFractionField{Nothing}, physics)
  k = f.index
  n = nComposition(physics)
  n == 0 && return string("MassFractionField(", k, "): ", nameof(typeof(physics)),
                          " carries no composition scalars.")
  k <= n && return nothing
  return string("MassFractionField(", k, "): ", nameof(typeof(physics)),
                " has only ", n, " composition scalar(s).")
end

physicsFieldRefusal(f::MassFractionField{String}, physics::NavierStokes) =
  _namedSpeciesRefusal(f, physics)
physicsFieldRefusal(f::MassFractionField{String}, physics::LowMachNavierStokes) =
  _namedSpeciesRefusal(f, physics)
physicsFieldRefusal(f::MassFractionField{Nothing}, physics::NavierStokes) =
  _indexedSpeciesRefusal(f, physics)
physicsFieldRefusal(f::MassFractionField{Nothing}, physics::LowMachNavierStokes) =
  _indexedSpeciesRefusal(f, physics)

bindField(f::MassFractionField, problem::Problem) = BoundMassFraction(f.index)

@inline needsPrimitives(::BoundMassFraction, ::NavierStokes)        = false
@inline needsPrimitives(::BoundMassFraction, ::LowMachNavierStokes) = false

@inline function cellValue(bf::BoundMassFraction, physics::NavierStokes, u, v)
  L = layout(physics)
  return pick(u, L.irhoY[1] - 1 + bf.index) / u[L.irho]
end

@inline function cellValue(bf::BoundMassFraction, physics::LowMachNavierStokes, u, v)
  L = layout(physics)
  return pick(u, L.iY[1] - 1 + bf.index)
end

"""
    MachField()

The local Mach number `|u| / c` in each owned cell. Defined for `NavierStokes`
(including `Euler`) and `LowMachNavierStokes`; refused for physics without a
sound speed.
"""
struct MachField <: Field end

fieldName(::MachField) = "Mach"

physicsFieldRefusal(::MachField, physics) =
  string("MachField: ", nameof(typeof(physics)), " has no sound speed.")
physicsFieldRefusal(::MachField, ::NavierStokes)        = nothing
physicsFieldRefusal(::MachField, ::LowMachNavierStokes) = nothing

@inline needsPrimitives(::MachField, ::NavierStokes)        = true
@inline needsPrimitives(::MachField, ::LowMachNavierStokes) = true

@inline function cellValue(::MachField, physics::NavierStokes, u, v)
  L = layout(physics)
  c = soundSpeed(physics.thermo; rho = u[L.irho], p = v[L.iP], T = v[L.iT],
                 Y = cellComposition(physics, v))
  return sqrt(v[L.iu2]) / c
end

@inline function cellValue(::MachField, physics::LowMachNavierStokes{D,NY}, u, v) where {D,NY}
  L  = layout(physics)
  u2 = sum(ntuple(i -> u[L.iu[i]]^2, Val(D)))
  Y  = SmallVec(k -> u[L.iY[k]], Val(NY))
  c  = soundSpeed(physics.thermo; rho = v[L.irho], p = physics.referencePressure,
                  T = v[L.iT], Y = Y)
  return sqrt(u2) / c
end

# Refusal hints for EddyViscosityField on physics whose stress model differs
# from the space's default hint.
eddyViscosityRefusal(physics::Union{Diffusion,Burgers,VectorBurgers}, problem) =
  string("EddyViscosityField: ", nameof(typeof(physics)), " has no subgrid model.")
eddyViscosityRefusal(::LowMachNavierStokes, problem) =
  "EddyViscosityField: LowMachNavierStokes carries no subgrid model; give its transport model one, as in NewtonianFluid(...; subgrid = Smagorinsky())."

# ---------------------------------------------------------------- velocity-gradient fields

velocityDim(::NavierStokes{D}) where {D}               = D
velocityDim(::IncompressibleNavierStokes{D}) where {D} = D
velocityDim(::LowMachNavierStokes{D}) where {D}        = D
velocityDim(::VectorBurgers{D}) where {D}              = D
velocityDim(physics)                                   = 0

# Compute the velocity gradient tensor G[c, i, j] = du_i/dx_j on owned cells
# using the run's gradient scheme. Caller manages the arena mark.
function _velocityGradientTensor!(problem::Problem, hostGrid::Grid{D}, U, V, ws, exec) where {D}
  W = alloc!(ws, hostGrid.nCells, D)
  evaluateForGradient!(W, VelocityField(), problem, hostGrid, U, V, ws, exec)
  G = alloc!(ws, hostGrid.nCells, D, D)
  owned = ownedMask(hostGrid, exec)
  _, fail = grad!(G, fieldGradientScheme(problem.space), hostGrid, W, exec;
                  cells = owned, neighbours = realStateMask(hostGrid, exec), ws = ws)
  checkFailure(hostGrid, fail, "the velocity gradient")
  return G, owned
end

"""
    VorticityField()

The vorticity `curl(u)` in each owned cell, computed from the velocity gradient
by the run's gradient scheme on a synced state: scalar `dv/dx - du/dy` in 2D,
and the 3-vector `(dw/dy - dv/dz, du/dz - dw/dx, dv/dx - du/dy)` in 3D. Refused
in 1D or for physics without velocity.
"""
struct VorticityField <: Field end

fieldName(::VorticityField) = "Vorticity"
physicsFieldWidth(::VorticityField, physics, dim::Int) = dim == 3 ? 3 : 1
fieldIsVector(::VorticityField, problem::Problem, dim::Int) = dim == 3
fieldNeeds(::VorticityField) = NeedsSyncedState()
fieldComponentNames(::VorticityField, problem::Problem, dim::Integer) =
  Int(dim) == 3 ? String["Vorticity_x", "Vorticity_y", "Vorticity_z"] : String["Vorticity"]

function physicsFieldRefusal(::VorticityField, physics)
  d = velocityDim(physics)
  d == 0 && return string("VorticityField: ", nameof(typeof(physics)), " has no velocity.")
  d == 1 && return "VorticityField: vorticity is defined in 2D and 3D, not 1D."
  return nothing
end

evaluateForGradient!(W, f::VorticityField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, f, problem, hostGrid, U, V, ws, exec)

function evaluateField!(out, col::Integer, ::VorticityField, problem::Problem,
                        hostGrid::Grid{D}, U, V, ws, exec) where {D}
  m = mark!(ws)
  G, owned = _velocityGradientTensor!(problem, hostGrid, U, V, ws, exec)
  dst0 = Int(col)
  if D == 2
    forEachCell(exec, 1 : hostGrid.nCells) do c
      out[c, dst0] = owned[c] ? convert(eltype(out), G[c, 2, 1] - G[c, 1, 2]) : zero(eltype(out))
    end
  else
    forEachCell(exec, 1 : hostGrid.nCells) do c
      if owned[c]
        out[c, dst0]     = convert(eltype(out), G[c, 3, 2] - G[c, 2, 3])
        out[c, dst0 + 1] = convert(eltype(out), G[c, 1, 3] - G[c, 3, 1])
        out[c, dst0 + 2] = convert(eltype(out), G[c, 2, 1] - G[c, 1, 2])
      else
        out[c, dst0]     = zero(eltype(out))
        out[c, dst0 + 1] = zero(eltype(out))
        out[c, dst0 + 2] = zero(eltype(out))
      end
    end
  end
  release!(ws, m)
  return out
end

"""
    QCriterionField()

The Q-criterion `1/2 (||Omega||^2 - ||S||^2)` of Hunt, Wray and Moin in each
owned cell, where `Omega` and `S` are the antisymmetric and symmetric parts of
the velocity gradient tensor computed by the run's gradient scheme on a synced
state. Positive values identify rotation-dominated vortex cores. Refused in 1D
or for physics without velocity.
"""
struct QCriterionField <: Field end

fieldName(::QCriterionField) = "QCriterion"
fieldNeeds(::QCriterionField) = NeedsSyncedState()

function physicsFieldRefusal(::QCriterionField, physics)
  d = velocityDim(physics)
  d == 0 && return string("QCriterionField: ", nameof(typeof(physics)), " has no velocity.")
  d == 1 && return "QCriterionField: Q-criterion is defined in 2D and 3D, not 1D."
  return nothing
end

evaluateForGradient!(W, f::QCriterionField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, f, problem, hostGrid, U, V, ws, exec)

function evaluateField!(out, col::Integer, ::QCriterionField, problem::Problem,
                        hostGrid::Grid{D}, U, V, ws, exec) where {D}
  m = mark!(ws)
  G, owned = _velocityGradientTensor!(problem, hostGrid, U, V, ws, exec)
  dst0 = Int(col)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c]
      s2 = zero(eltype(G))
      w2 = zero(eltype(G))
      for i = 1 : D, j = 1 : D
        gij = G[c, i, j]
        gji = G[c, j, i]
        s   = (gij + gji) / 2
        om  = (gij - gji) / 2
        s2 += s * s
        w2 += om * om
      end
      out[c, dst0] = convert(eltype(out), (w2 - s2) / 2)
    else
      out[c, dst0] = zero(eltype(out))
    end
  end
  release!(ws, m)
  return out
end

"""
    DilatationField()

The velocity divergence `div(u)` in each owned cell, computed from the velocity
gradient by the run's gradient scheme on a synced state. Refused for physics
without velocity.
"""
struct DilatationField <: Field end

fieldName(::DilatationField) = "Dilatation"
fieldNeeds(::DilatationField) = NeedsSyncedState()

function physicsFieldRefusal(::DilatationField, physics)
  velocityDim(physics) == 0 &&
    return string("DilatationField: ", nameof(typeof(physics)), " has no velocity.")
  return nothing
end

evaluateForGradient!(W, f::DilatationField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, f, problem, hostGrid, U, V, ws, exec)

function evaluateField!(out, col::Integer, ::DilatationField, problem::Problem,
                        hostGrid::Grid{D}, U, V, ws, exec) where {D}
  m = mark!(ws)
  G, owned = _velocityGradientTensor!(problem, hostGrid, U, V, ws, exec)
  dst0 = Int(col)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c]
      divu = zero(eltype(G))
      for d = 1 : D
        divu += G[c, d, d]
      end
      out[c, dst0] = convert(eltype(out), divu)
    else
      out[c, dst0] = zero(eltype(out))
    end
  end
  release!(ws, m)
  return out
end
