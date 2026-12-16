# The boundary conditions of incompressible flow. Each is linear and states one
# relation per variable: the velocity's components, then the pressure, then the
# passive scalars and a subgrid model's own. The walls are the compressible flow's 'NoSlipWall' and
# 'SlipWall', which mean the same walls. The openings state other things than
# 'Inlet' and 'Outlet' do, so they are conditions of their own.

"""
    VelocityInlet(; velocity, temperature = nothing, Y = [], Z = [], K = [],
                  scalars = StatedValues())

An inflow at a known velocity, a vector or a function of position
`x -> velocity` read at each face's centroid, carrying the passive scalars `Z`
and a subgrid model's own `K`, such as `KEquation`'s subgrid energy. For
low-Mach flow, state `temperature` in K (a value or a function of position) and
any composition `Y`, with `scalars = StatedFlux()` for Danckwerts' total-flux
condition. The pressure has zero gradient across it.
"""
struct VelocityInlet{UV,TV,YV,ZV,KV,SC<:InflowScalars} <: BoundaryCondition
  velocity    :: UV
  temperature :: TV
  Y           :: YV
  Z           :: ZV
  K           :: KV
  scalars     :: SC
end

VelocityInlet(; velocity, temperature = nothing, Y = Float64[], Z = Float64[], K = Float64[],
              scalars::InflowScalars = StatedValues()) =
  VelocityInlet(inletVelocity(velocity), inletTemperature(temperature), boundaryVector(Y),
                boundaryVector(Z), boundaryVector(K), scalars)

inletVelocity(velocity::Function) = BoundaryProfile(velocity)
inletVelocity(velocity::FaceValues) = velocity
inletVelocity(velocity) = boundaryVector(velocity)

inletTemperature(::Nothing) = nothing
inletTemperature(T::Real) = Float64(T)
inletTemperature(f::Function) = BoundaryProfile(x -> SmallVec((Float64(f(x)),)))

@inline temperatureAt(T::Float64, grid, f) = T
@inline temperatureAt(T::BoundaryProfile, grid, f) = atFace(T, grid, f)[1]

# An inflow whose velocity is each face's own, as a recycled one's, changes
# between steps, and a device takes the array it holds. Its relation's form is
# a fixed velocity's, which the host evaluates without reading that array.
variesInTime(bd::VelocityInlet{<:FaceValues}) = true
relationForm(bd::VelocityInlet{<:FaceValues{D}}) where {D} =
  VelocityInlet(SmallVec(ntuple(_ -> 0.0, Val(D))), bd.temperature, bd.Y, bd.Z, bd.K, bd.scalars)
launchConverted!(VelocityInlet)

"""
    PressureOutlet(; pressure)

An incompressible outflow at a known pressure; the velocity and the scalars
have zero gradient across it. Under buoyancy it holds `p_rgh`.
"""
struct PressureOutlet <: BoundaryCondition
  pressure :: Float64
end

PressureOutlet(; pressure) = PressureOutlet(Float64(pressure))

"""
    ConvectiveOutlet(; pressure = nothing, speed = nothing)

An incompressible outflow through which a vortex or a wake leaves: each
velocity component and each scalar is carried out at a convective speed `U_c`,
`d(phi)/dt + U_c d(phi)/dn = 0` at each face in PISO's own time derivative
[Orlanski1976](@cite), `U_c` the stated `speed`, as a bulk velocity is
[SaniGresho1994](@cite), or without one each face's own outflow speed from the
step's face flux, no less than zero: where the flow enters, the face holds
its value and nothing is carried in.

Without a `pressure` the pressure is free there, a zero normal gradient, and
the outflow through the outlet's faces is their convected velocity, the cell's
where a face's speed is zero, scaled where no other condition fixes the
pressure's level so that it balances what the other conditions let in, or
where nothing leaves, as from rest, spread over the faces by area; the level is
then the reference cell's, PISO's `pressureReference`. A vortex's pressure deficit then crosses the plane: a
vortex leaving differs from its passage through a longer box by a ninth to two
fifths of `PressureOutlet`'s difference. With a `pressure` it is held there,
as `PressureOutlet` holds it, and a steady flow's answer is `PressureOutlet`'s.
The faces' values are PISO's state, kept in a restart file, so a run continues
bit for bit.

```julia
Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet())                  # the pressure free, each face's speed
Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet(speed = 1.0))       # a stated speed
Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet(pressure = 0.0))    # the pressure held
```
"""
struct ConvectiveOutlet{P<:Union{Nothing,Float64},S<:Union{Nothing,Float64}} <: BoundaryCondition
  pressure :: P
  speed    :: S
end

function ConvectiveOutlet(; pressure = nothing, speed = nothing)
  speed === nothing || speed >= 0 ||
    error("ConvectiveOutlet: the convective speed is an outflow's, so it may not be negative.")
  return ConvectiveOutlet(pressure === nothing ? nothing : Float64(pressure),
                          speed === nothing ? nothing : Float64(speed))
end

# Whether an outlet holds its pressure, or leaves it free with its outflow
# balanced.
holdsPressure(bd::ConvectiveOutlet) = bd.pressure !== nothing

# The ghost mirrors a value fixed at the face, 'U_g = 2 value - U', or copies
# the interior's for a zero gradient.
@inline mirrored(icell, value) = GhostRelation(icell, -1.0, 2 * value)
@inline copied(icell) = GhostRelation(icell, 1.0, 0.0)

# Entry j of a condition's vector, read at constant indices ('pick'). An empty
# vector is never read: its physics has no such variable.
@inline entry(v::SmallVec, j) = pick(v, j)
@inline entry(v::SmallVec{0}, j) = 0.0

@inline function ghostRelation(bd::VelocityInlet, physics::IncompressibleNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k <= D     && return mirrored(icell, pick(atFace(bd.velocity, grid, f), k))
  k == D + 1 && return copied(icell)
  j = k - D - 1
  return j <= nPassive(physics) ? mirrored(icell, entry(bd.Z, j)) :
                                  mirrored(icell, entry(bd.K, j - nPassive(physics)))
end

@inline function ghostRelation(bd::PressureOutlet, physics::IncompressibleNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k == D + 1 && return mirrored(icell, bd.pressure)
  return copied(icell)
end

# A convective outlet's relation for the velocity and the scalars changes with
# the step, so its ghost rows and its explicit fill are a zero gradient's, and
# PISO adds the rest to the cell's row ('outletWeights!'); the pressure is held,
# or free with a zero gradient.
@inline function ghostRelation(bd::ConvectiveOutlet, physics::IncompressibleNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k == D + 1 && return outletPressure(bd.pressure, icell)
  return copied(icell)
end

@inline outletPressure(::Nothing, icell) = copied(icell)
@inline outletPressure(p::Float64, icell) = mirrored(icell, p)

# The velocity mirrored about the wall's, so the face moves with the wall, a
# wall temperature, where it states one, the temperature's, and a subgrid
# model's scalars about zero where the wall holds them there; zero gradient
# else.
@inline function ghostRelation(bd::NoSlipWall, physics::IncompressibleNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k <= D && return mirrored(icell, wallVelocity(bd.velocity, k))
  k == temperatureColumn(physics) && return wallTemperature(bd.temperature, physics, dx, icell)
  k > D + 1 + nPassive(physics) && wallHoldsModelScalars(subgridModel(physics)) &&
    return mirrored(icell, 0.0)
  return copied(icell)
end

@inline wallTemperature(::Nothing, physics, dx, icell) = copied(icell)
@inline wallTemperature(Tw::Float64, physics, dx, icell) = mirrored(icell, Tw)
@inline function wallTemperature(w::ConjugateWall, physics, dx, icell)
  a, b = conjugateCoefficients(w, temperatureConductivity(physics), dx)
  return GhostRelation(icell, a, b)
end

# The Boussinesq temperature's conductivity, 'rho c_p' times its diffusivity.
@inline temperatureConductivity(p::IncompressibleNavierStokes) =
  p.density * p.buoyancy.cp * pick(p.diffusivity, p.buoyancy.temperature)

@inline wallVelocity(::Nothing, k) = 0.0
@inline wallVelocity(uw::SmallVec, k) = entry(uw, k)

# The normal component mirrored and the tangential ones copied, so the face
# carries no normal velocity and no shear: 'u_g = u - 2 (u.n) n'. On an oblique
# face that couples the components, which a relation of one variable cannot
# carry, so the relation is each component's own part, '(1 - 2 n_k^2) u_k', and
# the rest, '-2 n_k sum_(j != k) n_j u_j', is the momentum operator's constant,
# taken from the current velocity ('slipWallConstants!'). The explicit fill is
# the whole mirror. Where the normal is a coordinate axis the rest is zero.
@inline function ghostRelation(bd::SlipWall, physics::IncompressibleNavierStokes{D},
                               grid, f, icell, ighost, dx, k) where {D}
  k <= D || return copied(icell)
  nk = pick(convert(SmallVec{D,Float64}, faceNormal(grid, f)), k)
  return GhostRelation(icell, 1.0 - 2 * nk * nk, 0.0)
end

function fillSlipWall!(group, U, V, physics::IncompressibleNavierStokes{D}, hostGrid,
                       exec) where {D}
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

# The ghost rows a slip wall gives the momentum operators, grouped by ghost
# cell as the operators group them: each row's interior cell and face, on the
# rows the operators hold (an owned interior cell, a ghost no exchange fills).
struct SlipWallRows{VI}
  ghost :: VI     # each ghost cell with a row, once
  first :: VI     # where its rows start; one longer than 'ghost'
  cell  :: VI
  face  :: VI
end

function slipWallRows(hostGrid, exec)
  rows = Tuple{Int64,Int64,Int64}[]
  for group in values(hostGrid.boundaryGroup)
    group.boundaryCondition isa SlipWall || continue
    for ib = 1 : group.nf
      c, g = group.bcell[ib], group.gcell[ib]
      (isOwned(hostGrid, c) && !ghostArrivesByExchange(hostGrid, g)) || continue
      push!(rows, (g, c, group.bface[ib]))
    end
  end
  sort!(rows; by = first, alg = MergeSort)
  ghost, firstRow = Int64[], Int64[]
  for (i, r) in enumerate(rows)
    isempty(ghost) || r[1] != ghost[end] || continue
    push!(ghost, r[1])
    push!(firstRow, i)
  end
  push!(firstRow, length(rows) + 1)
  st(A) = deviceStore(exec, A)
  return SlipWallRows(st(ghost), st(firstRow), st([r[2] for r in rows]),
                      st([r[3] for r in rows]))
end

# Component k's ghost-row constants: the operator's own, 'base', and on a slip
# wall's ghost the coupling to the other components from the velocity in U.
function slipWallConstants!(rhs, base, rows::SlipWallRows, U, k, hostGrid::Grid{D},
                            exec) where {D}
  copyto!(rhs, base)
  grid = gridView(hostGrid, exec)
  ghost, first, cell, face = rows.ghost, rows.first, rows.cell, rows.face
  forEachCell(exec, eachindex(ghost)) do i
    acc = rhs[ghost[i]]
    for r = first[i] : first[i+1] - 1
      n  = convert(SmallVec{D,eltype(rhs)}, faceNormal(grid, face[r]))
      c  = cell[r]
      ok = zero(eltype(rhs))
      for j = 1 : D
        j == k || (ok += pick(n, j) * U[c, j])
      end
      acc -= 2 * pick(n, k) * ok
    end
    rhs[ghost[i]] = acc
  end
  return rhs
end

# The velocity each condition imposes on its faces' flux: a wall's, which a slip
# wall's zero normal velocity makes zero, and an inflow's. An outflow's flux is
# the solution's.
@inline imposedVelocity(bd::NoSlipWall, physics::IncompressibleNavierStokes{D}) where {D} =
  bd.velocity === nothing ? zeroVelocity(Val(D)) : bd.velocity
@inline imposedVelocity(::SlipWall, physics::IncompressibleNavierStokes{D}) where {D} =
  zeroVelocity(Val(D))
@inline imposedVelocity(bd::VelocityInlet, physics::IncompressibleNavierStokes) = bd.velocity

@inline zeroVelocity(::Val{D}) where {D} = SmallVec(ntuple(_ -> 0.0, Val(D)))

# How many components a condition's velocity has; a profile's is read off its
# value at the origin.
componentCount(v::SmallVec, ::Val{D}) where {D} = length(v)
componentCount(v::BoundaryProfile, ::Val{D}) where {D} = length(atPoint(v, zeroVelocity(Val(D))))
componentCount(v::FaceValues{N}, ::Val{D}) where {N,D} = N

# Every condition of this physics is a relation, the walls included, which the
# compressible flow states as a ghost state and as a copy.
evaluateBoundary!(bd::NoSlipWall, group::BoundaryGroup, U, V, time,
                  physics::IncompressibleNavierStokes, grid, exec) =
  fillByRelation!(bd, group, U, V, time, physics, grid, exec)
evaluateBoundary!(bd::SlipWall, group::BoundaryGroup, U, V, time,
                  physics::IncompressibleNavierStokes, grid, exec) =
  fillSlipWall!(group, U, V, physics, grid, exec)

function checkBoundarySizes(bd::VelocityInlet,
                            physics::IncompressibleNavierStokes{D,NS}) where {D,NS}
  n = componentCount(bd.velocity, Val(D))
  n == D ||
    error("VelocityInlet: velocity has ", n, " component(s) for a ", D, "D flow.")
  bd.temperature === nothing ||
    error("VelocityInlet: incompressible flow has no thermodynamic temperature; pass a ",
          "Boussinesq temperature through Z instead.")
  isempty(bd.Y) ||
    error("VelocityInlet: incompressible flow has no composition Y; pass passive scalars ",
          "through Z instead.")
  length(bd.Z) == nPassive(physics) ||
    error("VelocityInlet: Z has ", length(bd.Z), " value(s) and the flow carries ",
          nPassive(physics), " passive scalar(s). An inflow states every scalar it imposes.")
  length(bd.K) == nModelScalars(physics) ||
    error("VelocityInlet: K has ", length(bd.K), " value(s) and the flow's subgrid model owns ",
          nModelScalars(physics), " scalar(s). An inflow states every scalar it imposes.")
  return
end

function checkBoundarySizes(bd::NoSlipWall, physics::IncompressibleNavierStokes{D}) where {D}
  bd.velocity === nothing || length(bd.velocity) == D ||
    error("NoSlipWall: velocity has ", length(bd.velocity), " component(s) for a ", D,
          "D flow.")
  bd.temperature === nothing || temperatureColumn(physics) > 0 ||
    error("NoSlipWall: this flow has no temperature, so a wall temperature would not ",
          "be used. Give the flow a Boussinesq model, or leave it out.")
  return
end

# What the incompressible physics takes, and the other physics do not.
boundaryRefusal(::BoundaryCondition, ::IncompressibleNavierStokes, grid, name) =
  "incompressible flow takes NoSlipWall, SlipWall, VelocityInlet, PressureOutlet, " *
  "ConvectiveOutlet, Periodic or Zerograd."
boundaryRefusal(::Union{NoSlipWall,SlipWall,Periodic,Zerograd},
                ::IncompressibleNavierStokes, grid, name) = nothing
boundaryRefusal(::ConjugateWall, ::IncompressibleNavierStokes, grid, name) = conjugateWallRefusal(name)

# A conjugate wall conducts into the Boussinesq temperature, at the conductivity
# its heat capacity gives, and the wall models here state a face's diffusivity,
# not the heat through it.
function boundaryRefusal(bd::NoSlipWall, physics::IncompressibleNavierStokes, grid, name)
  bd.temperature isa ConjugateWall || return nothing
  temperatureColumn(physics) > 0 ||
    return "A NoSlipWall on :$name conducts heat through a ConjugateWall, and this flow has " *
           "no temperature: give it a Boussinesq model."
  physics.buoyancy.cp === nothing &&
    return "A NoSlipWall on :$name conducts heat through a ConjugateWall, which needs the " *
           "temperature's conductivity, rho cp times its diffusivity: state Boussinesq(; cp)."
  modelsWall(bd) &&
    return "A modelled NoSlipWall on :$name has a ConjugateWall: incompressible flow's wall " *
           "models set the wall's diffusivity and take a held or an adiabatic wall."
  return nothing
end
boundaryRefusal(::Union{VelocityInlet,PressureOutlet,ConvectiveOutlet}, physics, grid, name) =
  "it is a condition of incompressible flow, and states a velocity or a pressure " *
  "without the density and temperature this physics needs."
boundaryRefusal(::Union{VelocityInlet,PressureOutlet,ConvectiveOutlet}, ::IncompressibleNavierStokes,
                grid, name) = nothing


# A modelled wall's faces in the momentum operators: each face's viscosity the
# law's, 'rho u_tau^2 y / U_t' from the velocity 'U', so the two-point viscous
# flux across its mirror ghost, 'mu (u - u_w) / y', is the law's shear along the
# wall. A face of no aperture keeps the fluid's.
function modelledWallViscosity!(faces, physics::IncompressibleNavierStokes, hostGrid, U, exec)
  for group = values(hostGrid.boundaryGroup)
    modelledFaces!(group.boundaryCondition, group, faces, physics, 0, hostGrid, U, exec)
  end
  return faces
end

# ...and a buoyancy model's temperature, the scalar 'j', across a modelled wall
# holding one: 'rho u_tau y / T+', the thermal law's, which is 'rho kappa' in
# the viscous sublayer.
function modelledWallDiffusivity!(faces, physics::IncompressibleNavierStokes{D}, j, hostGrid, U,
                                  exec) where {D}
  j == temperatureColumn(physics) - D - 1 || return faces
  for group = values(hostGrid.boundaryGroup)
    modelledFaces!(group.boundaryCondition, group, faces, physics, j, hostGrid, U, exec)
  end
  return faces
end

modelledFaces!(bd::BoundaryCondition, group, faces, physics, j, hostGrid, U, exec) = nothing
modelledFaces!(bd::NoSlipWall{UW,Nothing,<:WallModel}, group, faces, physics, j::Int, hostGrid,
               U, exec) where {UW} =
  j == 0 ? wallFaces!(bd, group, faces, physics, Val(0), hostGrid, U, exec) : nothing
modelledFaces!(bd::NoSlipWall{UW,Float64,<:WallModel}, group, faces, physics, j::Int, hostGrid,
               U, exec) where {UW} =
  j == 0 ? wallFaces!(bd, group, faces, physics, Val(0), hostGrid, U, exec) :
           wallFaces!(bd, group, faces, physics, Val(1), hostGrid, U, exec)

function wallFaces!(bd, group, faces, physics::IncompressibleNavierStokes{D}, ::Val{K}, hostGrid, U,
                    exec) where {D,K}
  ga     = boundaryArrays(hostGrid, group, exec)
  bfaces = ga.bface
  bcells = ga.bcell
  grid   = gridView(hostGrid, exec)
  nf     = nComputedFaces(hostGrid)
  T      = eltype(faces)
  law    = momentumLaw(bd.model)
  thermal = thermalLaw(bd.model)
  us     = wallVelocityOf(bd.velocity, Val(D), T)
  rho    = convert(T, physics.density)
  mu     = convert(T, physics.viscosity)
  nu     = mu / rho
  kappa  = K == 0 ? zero(T) : convert(T, physics.diffusivity[temperatureColumn(physics) - D - 1])
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return
    if faceArea(grid, f) == 0
      faces[f] = K == 0 ? mu : rho * kappa
      return
    end
    c  = bcells[ib]
    y  = oftype(mu, gradientDistance(grid, f) / 2)
    normal = faceNormal(grid, f)
    _, utau, Ut = wallShearFlux(law, rho, SmallVec(k -> U[c, k], Val(D)) - us,
                                SmallVec(k -> oftype(mu, normal[k]), Val(D)), y, nu)
    faces[f] = K == 0 ? wallViscosity(mu, rho, utau, Ut, y) :
                        wallDiffusivity(thermal, rho, kappa, nu, utau, y)
  end
  return
end

@inline wallViscosity(mu, rho, utau, Ut, y) = Ut > zero(Ut) ? rho * utau * utau * y / Ut : mu
@inline function wallDiffusivity(thermal, rho, kappa, nu, utau, y)
  yp = y * utau / nu
  return yp > zero(yp) ? rho * utau * y / temperaturePlus(thermal, yp, nu / kappa) : rho * kappa
end
