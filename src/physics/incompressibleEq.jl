# The incompressible Navier-Stokes equations in 1, 2 and 3 dimensions, at
# constant density, with 'NS' scalars the flow carries. The unknowns are the
# velocity and the pressure. The pressure has no time derivative of its own: it
# is what keeps the velocity divergence-free, so a scheme solves for it rather
# than marching it. A scalar 'Z' is a quantity per unit mass,
# 'd(rho Z)/dt + div(rho u Z) = div(rho kappa grad Z)', with its own diffusivity
# 'kappa'. Each is passive unless a buoyancy model reads it as the temperature.
"""
    IncompressibleNavierStokes(; dim, density, viscosity, passiveScalars = 0,
                               diffusivity = 0.0, buoyancy = NoBuoyancy(),
                               subgrid = NoSubgrid(), Sct = 0.7, Prt = 0.9,
                               force = NoForce())

The incompressible Navier-Stokes equations at a constant `density`, in kg/m³,
and dynamic `viscosity`, in Pa s, carrying `passiveScalars` quantities per unit
mass, each with its `diffusivity` in m²/s, one value for all or a vector. `U`,
which `V` repeats, holds the velocity, the pressure in pascals and the scalars.
The pressure has no time derivative: it is what keeps the velocity free of
divergence. Its space is `PressureVelocityFV`, its scheme `PISO`.

A `subgrid` model, such as `WALE()`, makes it a large-eddy simulation: its
eddy viscosity `nu_t` joins the viscosity in the stress, `mu + rho nu_t`, and
each scalar's diffusivity as `nu_t / Sct`, its turbulent Schmidt number, one
value for all or a vector, or as `nu_t / Prt`, the turbulent Prandtl number,
for a buoyancy model's temperature, whose entry of `Sct` is not read. The face
of a `NoSlipWall` carries none. `KEquation()` carries a scalar of its own, the
subgrid energy, after the passive scalars (`layout(physics).iK`), and the
pressure column then holds `p + 2 rho k / 3`. A `force`, `UniformForce(f)`,
drives the flow where no pressure difference can, as between periodic ends.
"""
struct IncompressibleNavierStokes{D,NS,T,BM<:BuoyancyModel,SGS<:SubgridModel,BF<:BodyForce}
  density     :: T               # kg/m^3
  viscosity   :: T               # the dynamic viscosity, Pa s
  diffusivity :: SmallVec{NS,T}  # each scalar's diffusivity, m^2/s
  buoyancy    :: BM
  subgrid     :: SGS
  Sct         :: SmallVec{NS,T}  # each scalar's turbulent Schmidt number
  Prt         :: T               # ...and a temperature's turbulent Prandtl number
  force       :: BF
end

withFloatType(::Type{T}, f::NoForce) where {T} = f

checkForce(::NoForce, D) = nothing
checkForce(f::UniformForce{FD}, D) where {FD} =
  FD == D || error("UniformForce: the force has ", FD, " component(s) for a ", D, "D flow.")
checkIncompressibleForce(f::BodyForce, D) = checkForce(f, D)
checkIncompressibleForce(::Gravity, D) =
  error("IncompressibleNavierStokes: Gravity is for variable-density low-Mach flow; use ",
        "buoyancy = Boussinesq(...) for constant-density buoyancy.")

"""
    Boussinesq(; beta, Tref, gravity, temperature = 1, cp = nothing)

Boussinesq buoyancy: scalar number `temperature`, whose diffusivity is the
thermal one, is a temperature whose variations drive the flow with the force
`-rho beta (T - Tref) g`, `beta` the thermal expansion coefficient in 1/K and
`gravity` a vector in m/s². The pressure column then holds
`p_rgh = p + rho beta (T - Tref) (g . x)`. The space must take the cell
velocity's correction from its faces, `FaceReconstruction()` or
`SymmetryPreserving()`. The heat capacity `cp`, in J/(kg K), gives the
temperature's conductivity, `rho cp` times its diffusivity, which a
[`ConjugateWall`](@ref) needs.
"""
struct Boussinesq{D,T,C<:Union{Nothing,T}} <: BuoyancyModel
  beta        :: T
  Tref        :: T
  gravity     :: SmallVec{D,T}     # m/s^2
  temperature :: Int64             # which scalar is the temperature
  cp          :: C                 # J/(kg K), or nothing
end

function Boussinesq(; beta::Real, Tref::Real, gravity, temperature::Integer = 1, cp = nothing)
  cp === nothing || cp > 0 || error("Boussinesq: the heat capacity must be positive, not ", cp, ".")
  g = Float64.(collect(gravity))
  c = cp === nothing ? nothing : Float64(cp)
  return Boussinesq{length(g),Float64,typeof(c)}(Float64(beta), Float64(Tref),
                                                 convert(SmallVec{length(g),Float64}, g),
                                                 Int64(temperature), c)
end

function withFloatType(::Type{T}, b::Boussinesq{D}) where {T,D}
  c = b.cp === nothing ? nothing : convert(T, b.cp)
  return Boussinesq{D,T,typeof(c)}(convert(T, b.beta), convert(T, b.Tref),
                                   convert(SmallVec{D,T}, b.gravity), b.temperature, c)
end

@inline hasBuoyancy(::Boussinesq) = true

# The force's face flux, '-rho (g.x)_f A db/dn' on every computed face: the
# normal derivative of 'b' formed as the pressure's is ('faceNormalFlux!'), and
# '(g.x)_f' the mean of the two cells', where their values live. A fluid at rest
# stratified along 'g' then has a 'p_rgh' that balances it face by face on any
# mesh: around any loop of faces the sum telescopes.
function buoyancyFaceFlux!(qF, b::Boussinesq{D}, space, op, hostGrid::Grid{D}, U, rho, ws,
                           exec) where {D}
  iT = D + 1 + b.temperature
  m  = mark!(ws)
  Gc = alloc!(ws, hostGrid.nCells, D)
  computesGradient(space.faceGradient) &&
    cellGradient!(Gc, space.gradient, hostGrid, U, iT, exec;
                  cells = gridView(hostGrid, exec).needsGradient)
  faceNormalFlux!(qF, op, space.faceGradient, hostGrid, U, iT, Gc, exec)
  grid = gridView(hostGrid, exec)
  s, g = rho * b.beta, b.gravity
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    xL = convert(typeof(g), valueLocation(grid, LCell(grid, f)))
    xR = convert(typeof(g), valueLocation(grid, RCell(grid, f)))
    qF[f] = s * (dot(g, xL) + dot(g, xR)) / 2 * qF[f]
  end
  release!(ws, m)
  return qF
end

# The pressure a cell holding 'p_rgh' has, 'p_rgh + rho b (g.x)'.
@inline pressureOf(::NoBuoyancy, prgh, rho, T, x) = prgh
@inline pressureOf(b::Boussinesq, prgh, rho, T, x) =
  prgh - rho * b.beta * (T - b.Tref) * dot(b.gravity, x)

# The temperature's column of U, or 0 where the flow has none.
@inline temperatureColumn(::IncompressibleNavierStokes{D,NS,T,NoBuoyancy}) where {D,NS,T} = 0
@inline temperatureColumn(p::IncompressibleNavierStokes{D,NS,T,<:Boussinesq}) where {D,NS,T} =
  D + 1 + p.buoyancy.temperature

# 'diffusivity' is one value for every scalar, or a vector of one each, and
# 'buoyancy' a 'Boussinesq' model, whose temperature is one of the scalars.
function IncompressibleNavierStokes(; dim::Integer, density::Real, viscosity::Real,
                                    passiveScalars::Integer = 0, diffusivity = 0.0,
                                    buoyancy::BuoyancyModel = NoBuoyancy(),
                                    subgrid::SubgridModel = NoSubgrid(), Sct = 0.7,
                                    Prt::Real = 0.9, force::BodyForce = NoForce())
  1 <= dim <= 3 || error("IncompressibleNavierStokes: dim is 1, 2 or 3, not ", dim, ".")
  density > 0 || error("IncompressibleNavierStokes: the density must be positive.")
  viscosity >= 0 || error("IncompressibleNavierStokes: the viscosity may not be negative.")
  passiveScalars >= 0 ||
    error("IncompressibleNavierStokes: passiveScalars counts scalars, so it cannot be ",
          "negative.")
  D, NZ = Int(dim), Int(passiveScalars)
  kappa = scalarValues(diffusivity, NZ, "diffusivity")
  all(k -> k >= 0, kappa) ||
    error("IncompressibleNavierStokes: a scalar's diffusivity may not be negative.")
  checkBuoyancy(buoyancy, D, NZ)
  schmidt = scalarValues(Sct, NZ, "Sct")
  all(s -> s > 0, schmidt) ||
    error("IncompressibleNavierStokes: a turbulent Schmidt number Sct must be positive.")
  Prt > 0 || error("IncompressibleNavierStokes: the turbulent Prandtl number Prt must be positive.")
  checkIncompressibleForce(force, D)
  # A subgrid model's own scalars follow the passive ones, diffusing at the
  # kinematic viscosity, with their model's Schmidt numbers, where the model
  # diffuses them.
  NK      = nModelScalars(subgrid)
  NS      = NZ + NK
  nuK     = diffusesModelScalars(subgrid) ? Float64(viscosity) / Float64(density) : 0.0
  kappa   = vcat(kappa, fill(nuK, NK))
  schmidt = vcat(schmidt, Float64[modelSchmidtNumbers(subgrid)...])
  return IncompressibleNavierStokes{D,NS,Float64,typeof(buoyancy),typeof(subgrid),typeof(force)}(
           Float64(density), Float64(viscosity), convert(SmallVec{NS,Float64}, kappa), buoyancy,
           subgrid, convert(SmallVec{NS,Float64}, schmidt), Float64(Prt), force)
end

checkBuoyancy(::NoBuoyancy, D, NZ) = nothing
function checkBuoyancy(b::Boussinesq{GD}, D, NZ) where {GD}
  GD == D ||
    error("Boussinesq: gravity has ", GD, " component(s) for a ", D, "D flow.")
  1 <= b.temperature <= NZ ||
    error("Boussinesq: the temperature is scalar ", b.temperature, ", and the flow carries ",
          NZ, " passive scalar(s). Give the flow a scalar for it, with the thermal diffusivity.")
  return
end

# A value for each scalar: one for all of them, or a vector of one each.
scalarValues(x::Real, NS, name) = fill(Float64(x), NS)
function scalarValues(x::AbstractVector, NS, name)
  length(x) == NS ||
    error("IncompressibleNavierStokes: ", name, " has ", length(x), " value(s) for ", NS,
          " passive scalar(s).")
  return Float64.(x)
end

function withFloatType(::Type{T}, p::IncompressibleNavierStokes{D,NS}) where {T,D,NS}
  b, sgs, f = withFloatType(T, p.buoyancy), withFloatType(T, p.subgrid), withFloatType(T, p.force)
  return IncompressibleNavierStokes{D,NS,T,typeof(b),typeof(sgs),typeof(f)}(
           convert(T, p.density), convert(T, p.viscosity), convert(SmallVec{NS,T}, p.diffusivity),
           b, sgs, convert(SmallVec{NS,T}, p.Sct), convert(T, p.Prt), f)
end

# The physics is its own stress model. A subgrid model's dynamic eddy viscosity
# reads the D velocity components' gradients and the density.
@inline subgridModel(p::IncompressibleNavierStokes) = p.subgrid
@inline nTransportGradients(::IncompressibleNavierStokes{D}, ::IncompressibleNavierStokes) where {D} = D
@inline subgridVelocityGradient(::IncompressibleNavierStokes, ::IncompressibleNavierStokes, grads) =
  velocityGradientTensor(grads)
@inline dynamicEddyViscosity(p::IncompressibleNavierStokes, ::IncompressibleNavierStokes, u, v,
                             grads, delta) =
  p.density * eddyViscosity(p.subgrid, subgridVelocityGradient(p, p, grads), delta)

# What a dynamic model filters: the constant density and the velocity.
@inline subgridDensity(p::IncompressibleNavierStokes, u) = p.density
@inline subgridVelocity(::IncompressibleNavierStokes{D}, u) where {D} = SmallVec(d -> u[d], Val(D))

# What a scalar's diffusivity divides the eddy viscosity by: the temperature's
# turbulent Prandtl number, and every other scalar's own turbulent Schmidt number.
@inline turbulentNumbers(p::IncompressibleNavierStokes{D,NS}) where {D,NS} =
  SmallVec(j -> j == temperatureColumn(p) - D - 1 ? p.Prt : p.Sct[j], Val(NS))

# The variable layout as a function of (D, NS, NK): the columns of U, which V
# repeats.
#   u (D), P, Z (NS - NK), K (NK)
# The names are those of the compressible primitive layout, so code that reads
# the velocity or the pressure through 'layout' reads either physics. 'K' is a
# subgrid model's own scalars.
@inline incompressibleLayout(D, NS, NK = 0) =
  (nv = D + 1 + NS, np = D + 1 + NS, iu = 1:D, iP = D + 1, iZ = (D + 2):(D + 1 + NS - NK),
   iK = (D + 2 + NS - NK):(D + 1 + NS))

# A flow with a temperature names its column, 'iT'.
@inline layout(p::IncompressibleNavierStokes{D,NS,T,NoBuoyancy}) where {D,NS,T} =
  incompressibleLayout(D, NS, nModelScalars(p))
@inline layout(p::IncompressibleNavierStokes{D,NS}) where {D,NS} =
  merge(incompressibleLayout(D, NS, nModelScalars(p)), (iT = temperatureColumn(p),))

# The scalars a subgrid model owns, and the passive ones before them.
@inline nModelScalars(p::IncompressibleNavierStokes) = nModelScalars(p.subgrid)
@inline nPassive(p::IncompressibleNavierStokes{D,NS}) where {D,NS} = NS - nModelScalars(p)

# The molecular viscosity a dynamic model's dissipation reads.
@inline subgridMolecularViscosity(p::IncompressibleNavierStokes, ::IncompressibleNavierStokes, v) =
  p.viscosity

# The subgrid energy and its column, and its bound, a subgrid model's.
@inline subgridEnergy(p::IncompressibleNavierStokes, v) = v[layout(p).iK[1]]
@inline subgridEnergyColumn(p::IncompressibleNavierStokes) = layout(p).iK[1]
@inline modelScalarColumn(p::IncompressibleNavierStokes, i) = layout(p).iK[i]
constrainU!(p::IncompressibleNavierStokes, U, mask, exec) = modelConstraint!(p.subgrid, p, U, mask, exec)

# What a subgrid model adds to its own scalars' explicit part, per unit volume,
# on owned cells, from the step's start's subgrid fields and state 'U': under
# the k-equation the production '2 mu_t S^d:S^d', the energy its stress takes
# from the resolved flow, its dissipation implicit ('modelScalarSink!') and its
# isotropic stress in the pressure; under the Lagrangian average the averages'
# gain toward the step's contractions, 'rho P / T', their loss 'rho I / T'
# implicit.
modelScalarSource!(::SubgridModel, S, fields, physics, hostGrid, U, exec) = nothing

function modelScalarSource!(::SubgridEnergyModel, S, fields, physics::IncompressibleNavierStokes{D,NS},
                            hostGrid::Grid, U, exec) where {D,NS}
  owned = ownedMask(hostGrid, exec)
  G, E  = fields.gradient, fields.cells
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    g = velocityGradientTensor(ntuple(i -> SmallVec(j -> G[c, i, j], Val(D)), Val(D)))
    S[c, NS] += subgridProduction(g, E[c])
  end
  return S
end

function modelScalarSource!(sgs::LagrangianSmagorinsky, S, fields,
                            physics::IncompressibleNavierStokes{D,NS}, hostGrid::Grid, U,
                            exec) where {D,NS}
  grid   = gridView(hostGrid, exec)
  owned  = ownedMask(hostGrid, exec)
  P      = fields.coefficients
  rho    = convert(eltype(S), physics.density)
  i1, i2 = modelScalarColumn(physics, 1), modelScalarColumn(physics, 2)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    delta = convert(typeof(rho), filterWidth(sgs.filter, grid, c))
    r     = rho * lagrangianRate(sgs.average, U[c, i1], U[c, i2], P[c, 2], delta)
    S[c, NS - 1] += r * P[c, 1]
    S[c, NS]     += r * P[c, 2]
  end
  return S
end

# The model's own scalars' sink per cell and unit volume, which the operator
# takes on its diagonal: under the k-equation the dissipation linearised,
# 'rho Ce sqrt(k*) / Delta', 'k*' the energy the step extrapolates to its new
# level, 'K' the step's start's and 'KPrev' the level before it under BDF2, and
# 'Ce' the model's, or each cell's of the coefficients 'C'; under the
# Lagrangian average both averages' 'rho / T', at the averages the step
# extrapolates to and the step's contractions 'C'.
modelScalarSink!(::SubgridModel, sink, physics, hostGrid, K, KPrev, w, j, C, exec) = nothing

function modelScalarSink!(sgs::SubgridEnergyModel, sink, physics::IncompressibleNavierStokes,
                          hostGrid::Grid, K, KPrev, w, j, C, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  T     = eltype(sink)
  rho   = convert(T, physics.density)
  p, q  = extrapolationWeights(w, T)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    sink[c] = zero(rho)
    owned[c] || return
    k = extrapolatedLevel(K, KPrev, p, q, c, j)
    delta   = convert(typeof(rho), filterWidth(sgs.filter, grid, c))
    sink[c] = rho * dissipationCoefficient(sgs, C, c) * sqrt(max(k, zero(rho))) / delta
  end
  return sink
end

function modelScalarSink!(sgs::LagrangianSmagorinsky, sink, physics::IncompressibleNavierStokes{D,NS},
                          hostGrid::Grid, K, KPrev, w, j, C, exec) where {D,NS}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  T     = eltype(sink)
  rho   = convert(T, physics.density)
  p, q  = extrapolationWeights(w, T)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    sink[c] = zero(rho)
    owned[c] || return
    ILM     = extrapolatedLevel(K, KPrev, p, q, c, NS - 1)
    IMM     = extrapolatedLevel(K, KPrev, p, q, c, NS)
    delta   = convert(typeof(rho), filterWidth(sgs.filter, grid, c))
    sink[c] = rho * lagrangianRate(sgs.average, ILM, IMM, C[c, 2], delta)
  end
  return sink
end

# '(1 + w) x0 - w x00' at one entry, or 'x0' with no level behind it.
@inline extrapolationWeights(::Nothing, ::Type{T}) where {T} = (one(T), zero(T))
@inline extrapolationWeights(w, ::Type{T}) where {T} = (convert(T, 1 + w), convert(T, w))
@inline extrapolatedLevel(K, ::Nothing, p, q, c, j) = K[c, j]
@inline extrapolatedLevel(K, KPrev, p, q, c, j) = p * K[c, j] - q * KPrev[c, j]

@inline nVars(::IncompressibleNavierStokes{D,NS}) where {D,NS}  = D + 1 + NS
@inline nPrims(::IncompressibleNavierStokes{D,NS}) where {D,NS} = D + 1 + NS

# The state is its own primitive state.
@inline primitives(::IncompressibleNavierStokes, u::SmallVec) = u

# The scalars' convection is named only where there are scalars, and the
# buoyancy model only where there is one.
equationSignature(problem::Problem{<:IncompressibleNavierStokes{D,NS},<:PressureVelocityFV},
                  scheme, ::Type{T}, dim) where {D,NS,T} = join((
  "IncompressibleNavierStokes", "dim $D", "scalars $NS", "float $T",
  buoyancySignature(problem.physics.buoyancy)..., subgridSignature(problem.physics.subgrid)...,
  forceSignature(problem.physics.force)...,
  "PressureVelocityFV", "convection " * stableName(problem.space.convection),
  correctionSignature(problem.space.velocityCorrection)...,
  (NS > 0 ? ("scalarConvection " * stableName(problem.space.scalarConvection),) : ())...,
  "gradient " * stableName(problem.space.gradient),
  "faceGradient " * stableName(problem.space.faceGradient),
  "march " * stableName(scheme)), "; ")

correctionSignature(vc::VelocityCorrection) = ("velocityCorrection " * stableName(vc),)

buoyancySignature(::NoBuoyancy) = ()
buoyancySignature(b::Boussinesq) = ("buoyancy Boussinesq, temperature $(b.temperature)",)

subgridSignature(::NoSubgrid) = ()
subgridSignature(sgs::SubgridModel) = ("subgrid " * stableName(sgs),)

forceSignature(::NoForce) = ()
forceSignature(::UniformForce) = ("force UniformForce",)
forceSignature(::Gravity) = ("force Gravity",)

# The force on a named surface, '(p n - mu (grad u + grad u^T) . n) A' summed over
# its faces beside owned cells, with 'n' out of the flow, and reduced across
# ranks: a collective. The pressure is the cell's (with a buoyancy model,
# 'p_rgh' with its hydrostatic part added back), which a wall's zero-gradient
# ghost holds at its face, and the velocity gradient there the face-gradient
# vector, whose normal part at a condition's face is the difference across the
# ghost over 'gradientDistance'. The flow carries no heat.
# The law of the wall's shear on a modelled wall, the momentum flux out of the
# flow, at the velocity 'u' of the cell beside it at the distance 'y'; nothing
# where the wall resolves its shear.
modelledShear(bc, physics, u, n, y) = nothing
function modelledShear(bc::NoSlipWall{UW,TW,<:WallModel}, physics::IncompressibleNavierStokes{D},
                       u, n, y) where {UW,TW,D}
  rho, mu = Float64(physics.density), Float64(physics.viscosity)
  return wallShearFlux(momentumLaw(bc.model), rho, u - wallVelocityOf(bc.velocity, Val(D), Float64),
                       convert(SmallVec{D,Float64}, n), y, mu / rho)[1]
end

function surfaceLoads(problem::Problem{<:IncompressibleNavierStokes{D},<:PressureVelocityFV},
                      grid::Grid, U, V, t, ws, exec, name::Symbol) where {D}
  mu    = Float64(problem.physics.viscosity)
  group = grid.boundaryGroup[name]
  nf    = nComputedFaces(grid)
  m     = mark!(ws)
  G     = velocityGradient!(alloc!(ws, grid.nCells, D, D), problem.space.gradient, grid,
                            view(U, :, 1:D), ws, exec)
  Gh, Uh = Array(G), Array(U)
  release!(ws, m)

  mesh  = gridView(grid)
  bc    = group.boundaryCondition
  force = zeros(D)
  for ib = 1 : group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= nf && isOwned(grid, c)) || continue
    cL, cR = LCell(mesh, f), RCell(mesh, f)
    gL, gR = gradientCell(mesh, cL), gradientCell(mesh, cR)
    n = (cL == c ? 1.0 : -1.0) * faceNormal(mesh, f)     # out of the flow
    A = faceArea(mesh, f)
    grads = ntuple(k -> faceGradientVector(mesh, f, Gh, k, Uh[cL, k], Uh[cR, k], gL, gR), D)
    shear = modelledShear(bc, problem.physics, SmallVec(k -> Uh[c, k], Val(D)), n,
                          gradientDistance(mesh, f) / 2)
    for d = 1 : D
      stress = 0.0
      for k = 1 : D
        stress += (grads[d][k] + grads[k][d]) * n[k]
      end
      p = pressureOf(problem.physics.buoyancy, Uh[c, D + 1], problem.physics.density,
                     Uh[c, max(temperatureColumn(problem.physics), 1)], valueLocation(mesh, c))
      viscous = shear === nothing ? -mu * stress : shear[d]
      force[d] += A * (p * n[d] + viscous)
    end
  end
  return (force = [globalSum(grid, x) for x in force],)
end
