# A hybrid of a central face flux and the space's shock capturing, switched face
# by face by sensors (Ducros et al. 1999): a face every sensor passes
# takes the central flux of its two cells' own states, which under a split-form
# flux moves no kinetic energy, and every other face the space's flux of its
# reconstructed states. A face beside a condition's ghost always takes the
# latter, so a condition keeps its upwinding.
abstract type HybridScheme end

"""
    NoHybrid()

No hybrid: every face takes the space's flux. The default.
"""
struct NoHybrid <: HybridScheme end

"""
    Hybrid(; central, sensor = Ducros())

A face between two cells holding a state, which every sensor passes, takes the
flux `central` of its two cells' own states, `KEEPFlux()` say, and every other
face the space's flux of its reconstructed states, as does every face beside a
condition. `sensor` is one sensor or a tuple, every one of which must pass.
Where every face passes it is the split flux's run bit for bit. Its central
part is second order. `Richtmyer` refuses it.
"""
struct Hybrid{F<:FluxScheme,S<:Tuple} <: HybridScheme
  central :: F
  sensors :: S
end

Hybrid(; central::FluxScheme, sensor = Ducros()) =
  Hybrid(central, sensor isa Tuple ? sensor : (sensor,))

"""
    Ducros(; threshold = 0.95)

Ducros' sensor [Ducros1999](@cite), its numerator the compression alone so an
expansion runs central [HendricksonKarthaCandler2018](@cite):
`max(-div u, 0)^2 / ((div u)^2 + |curl u|^2 + (c / 1000h)^2)`, from the space's
gradient of the velocity. A face passes where both cells' values lie below
`threshold`. It sees a shock and passes a contact.
"""
struct Ducros
  threshold :: Float64
end

function Ducros(; threshold::Real = 0.95)
  0 < threshold < 1 || error("Ducros' sensor lies in [0, 1), so its threshold lies in (0, 1).")
  return Ducros(Float64(threshold))
end

"""
    TENOSensor(; cutoff = 1e-5)

On the box, a face passes where TENO at `cutoff` would keep every candidate of
every conserved variable on both sides. Beside `Ducros()` it fails a contact
and a vortex sheet the mesh does not resolve, which Ducros' sensor passes.
"""
struct TENOSensor
  teno :: TENO{ComponentWise}
end

TENOSensor(; cutoff::Real = 1.0e-5) = TENOSensor(TENO(cutoff = cutoff))

"""
    ShockEverywhere()

A sensor no face passes: the shock capturing at every face.
"""
struct ShockEverywhere end

# How far a sensor reads: Ducros' the cells' velocity gradient one face beyond,
# TENO's the five cells along the face's normal on each side.
hybridReach(::NoHybrid, gradient) = 0
hybridReach(h::Hybrid, gradient) = maximum(sensorReach(s, gradient) for s in h.sensors)
sensorReach(::Ducros, gradient) = 1 + gradientReach(gradient)
sensorReach(::TENOSensor, gradient) = 3
sensorReach(::ShockEverywhere, gradient) = 0

# Why a physics cannot take the hybrid, or nothing: Ducros' sensor reads a
# velocity, and the central flux must serve the physics.
hybridRefusal(::NoHybrid, physics) = nothing
function hybridRefusal(h::Hybrid, physics)
  any(s -> s isa Ducros, h.sensors) && !velocityStated(physics) &&
    return "$(nameof(typeof(physics))) states no velocity for Ducros' sensor to read."
  return fluxRefusal(h.central, physics)
end

# TENO's sensor reads cells along the box's lines.
hybridGridRefusal(::NoHybrid, grid) = nothing
hybridGridRefusal(h::Hybrid, grid) =
  any(s -> s isa TENOSensor, h.sensors) ? "TENOSensor reads five cells along each face's normal, which only the box lines up." :
  nothing
function hybridGridRefusal(h::Hybrid, grid::CartesianGrid)
  any(s -> s isa TENOSensor, h.sensors) || return nothing
  uniformBox(grid) || return gradedBoxRefusal("TENOSensor")
  any(!iszero, grid.periodicImage) || return nothing
  return "TENOSensor reads three cells across a periodic side, which the serial periodic box keeps " *
         "one ghost deep: build it as a one-rank decomposed box (CartesianDecomposition with nRanks = 1)."
end

# A restart names the hybrid only where there is one.
hybridSignature(::NoHybrid) = ()
hybridSignature(h::Hybrid) = ("hybrid " * stableName(h),)

hybridFluxes!(::NoHybrid, F_f, grid, U, V, problem, dt, ws, exec) = nothing

function hybridFluxes!(h::Hybrid, F_f, hostGrid, U, V, problem, dt, ws, exec)
  physics = problem.physics
  grid    = gridView(hostGrid, exec)
  m       = mark!(ws)
  data    = map(s -> sensorData!(s, hostGrid, U, V, problem, ws, exec), h.sensors)
  sensors = h.sensors
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if hasRealState(grid, cL) && hasRealState(grid, cR) &&
       allSensorsPass(sensors, data, grid, f, cL, cR, U, physics)
      storeState!(F_f, f, fluxBetweenCells(rotation(physics), physics, h.central, grid, f, U, cL, cR, dt))
    end
  end
  release!(ws, m)
  return
end

@inline allSensorsPass(::Tuple{}, ::Tuple{}, grid, f, cL, cR, U, physics) = true
@inline allSensorsPass(sensors::Tuple, data::Tuple, grid, f, cL, cR, U, physics) =
  sensorPasses(first(sensors), first(data), grid, f, cL, cR, U, physics) &&
  allSensorsPass(Base.tail(sensors), Base.tail(data), grid, f, cL, cR, U, physics)

# Ducros' value at every cell, a periodic image's its cell's; a cell with no
# gradient counts as shocked.
function sensorData!(s::Ducros, hostGrid::Grid{D}, U, V::AbstractMatrix{T}, problem, ws, exec) where {D,T}
  physics = problem.physics
  nc      = hostGrid.nCells
  grid    = gridView(hostGrid, exec)
  W    = alloc!(ws, nc, D)
  cols = velocityColumns(physics)
  forEachCell(exec, 1 : nc) do c
    for d = 1 : D
      W[c, d] = V[c, cols[d]]
    end
  end
  G = alloc!(ws, nc, D, D)
  at = sensorPlacement(problem.space)
  _, fail = grad!(G, sensorGradient(problem.space), hostGrid, W, exec;
                  cells = sensorCells(at, hostGrid, exec), ws = ws,
                  neighbours = realStateMask(hostGrid, exec))
  checkFailure(hostGrid, fail, "the hybrid's sensor gradient")
  sensed = alloc!(ws, nc)
  forEachCell(exec, 1 : nc) do c
    g = sensorCell(at, grid, c)
    sensed[c] = g == 0 ? one(T) :
                ducrosValue(physics, G, g, loadState(U, g, physics), loadPrimitives(V, g, physics),
                            cellLength(grid, g), Val(D))
  end
  return sensed
end

sensorData!(::TENOSensor, hostGrid, U, V, problem, ws, exec) = nothing
sensorData!(::ShockEverywhere, hostGrid, U, V, problem, ws, exec) = nothing

# The cell gradient a sensor reads, the space's own, and the cells it is read
# at: a face's two cells, so the owned cells and their face neighbours, a
# periodic ghost reading its image's; or every cell holding a state, for a
# space whose faces read further along a line.
sensorGradient(space) = space.gradient

struct FaceCells end
struct LineCells end
sensorPlacement(space) = FaceCells()
sensorCells(::FaceCells, hostGrid, exec) = gridView(hostGrid, exec).needsGradient
sensorCells(::LineCells, hostGrid, exec) = realStateMask(hostGrid, exec)
@inline sensorCell(::FaceCells, grid, c) = gradientCell(grid, c)
@inline sensorCell(::LineCells, grid, c) = hasRealState(grid, c) ? c : 0

@inline function sensorPasses(s::Ducros, sensed::AbstractVector{T}, grid, f, cL, cR, U, physics) where {T}
  return max(sensed[cL], sensed[cR]) < convert(T, s.threshold)
end

@inline function sensorPasses(s::TENOSensor, ::Nothing, grid::CartesianGridView, f, cL, cR, U, physics)
  d = faceDirection(grid, f)
  sL, lm2, lm1, l1, l2 = wenoLine(grid, cL, d, 1)
  sR, rm2, rm1, r1, r2 = wenoLine(grid, cR, d, -1)
  (lm2 && lm1 && l1 && l2 && rm2 && rm1 && r1 && r2) || return false
  for k = 1 : nVars(physics)
    (tenoKeepsAll(s.teno, U, k, cL, sL) && tenoKeepsAll(s.teno, U, k, cR, sR)) || return false
  end
  return true
end

@inline sensorPasses(::ShockEverywhere, ::Nothing, grid, f, cL, cR, U, physics) = false

@inline function tenoKeepsAll(teno::TENO, W::AbstractMatrix{T}, k, c, step) where {T}
  vm2, vm1, v0, v1, v2 = W[c - 2step, k], W[c - step, k], W[c, k], W[c + step, k], W[c + 2step, k]
  b0, b1, b2 = smoothnessIndicators(vm2, vm1, v0, v1, v2)
  o = one(T)
  a0, a1, a2 = wenoWeights(teno, b0, b1, b2, o, o, o, wenoEpsilon(vm2, vm1, v0, v1, v2))
  return a0 > 0 && a1 > 0 && a2 > 0
end

@inline function ducrosValue(physics, G, c, u::SmallVec{N,T}, v, h, ::Val{D}) where {N,T,D}
  dil = zero(T)
  for d = 1 : D
    dil += G[c, d, d]
  end
  curl = zero(T)
  for i = 1 : D, j = i + 1 : D
    curl += (G[c, j, i] - G[c, i, j])^2
  end
  sMin, sMax = waveSpeeds(physics, u, v)
  quiet = ((sMax - sMin) / (2000 * convert(T, h)))^2
  compression = min(dil, zero(T))
  return compression * compression / ((dil * dil + curl) + quiet)
end

# A cell's length 2 V / sum_f A_f: its side on the box in 1D, half of it on a
# square and a third on a cube.
@inline function cellLength(grid, c)
  a = 0.0
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    a += faceArea(grid, f)
  end
  return 2 * cellVolume(grid, c) / a
end
