# A finite-difference space on the box, whose U holds the point values at the
# cell centres. Its residual is the conservative difference of face fluxes along
# the box's lines, gathered as the finite-volume residual is, and its source is
# pointwise. At order 2 a face's flux is the space's flux of the two cells'
# states, the finite-volume box's first-order stage, so the two spaces agree
# there bit for bit. At order 4, 6 and 8 it is Pirozzoli's (2010) sum of the
# flux between the cells along the face's line up to half the order apart, the
# central difference of the split form the flux states. Where a sensor fails a
# face, the space's shock capturing gives it its flux instead, and the
# positivity limiter can then act on every face's flux as it does on the finite
# volumes', the residual being the same conservative difference.

"""
    NoShockCapturing()

No shock capturing: every face takes the finite-difference space's flux. The
default.
"""
struct NoShockCapturing end

"""
    ShockCapturing(; weno = TENO(projection = Characteristic()), flux, sensor = Ducros())

The finite-difference space's shock capturing [ChenTothGombosi2016](@cite): at a
face between two cells the sensors fail, a Riemann flux `flux`, `HLLCFlux()`
say, is taken between the two states `weno` interpolates from the point values
along the face's line, and where TENO keeps every candidate on both sides it is
corrected to the flux function of sixth order by the cells' own fluxes. A face
every sensor passes keeps the split flux. `sensor` is one sensor or a tuple:
`Ducros()` sees a shock and passes a contact, `(Ducros(), TENOSensor())` holds
a contact too, and `ShockEverywhere()` captures every face.
"""
struct ShockCapturing{W<:WENO,FS<:FluxScheme,S<:Tuple}
  weno    :: W
  flux    :: FS
  sensors :: S
  smooth  :: TENOSensor
end

function ShockCapturing(; weno::WENO = TENO(projection = Characteristic()), flux::FluxScheme,
                        sensor = Ducros())
  sensors = sensor isa Tuple ? sensor : (sensor,)
  smooth  = TENOSensor(cutoff = weno isa TENO ? weno.cutoff : 1.0e-5)
  return ShockCapturing(weno, flux, sensors, smooth)
end

"""
    SplitClosure()

The finite-difference space's flux where its stencil narrows beside a
condition: the split form's sum, down to its two-point flux at the face between
the last two cells, adding no dissipation. The default.
"""
struct SplitClosure end

"""
    RiemannClosure(flux)

At the face between the last two cells before a condition, where the
finite-difference space's split form narrows to its two-point flux, the Riemann
flux `flux`, `HLLCFlux()` say, between the two cells' states instead; the
condition's own face and every other face keep the split flux. It dissipates
there alone. A `NonReflectingOutlet` whose transverse terms enter whole, as
they do at the default `beta`, grows a transverse disturbance under a flux with
no dissipation, at any order; this face's dissipation holds it.
"""
struct RiemannClosure{FS<:FluxScheme}
  flux :: FS
end

"""
    PointValueFD(; order, flux, shocks = NoShockCapturing(), positivity = NoPositivityLimit(),
                   closure = SplitClosure())

A finite-difference space for compressible flow on a box, its state the values
at the cell centres, its residual the conservative difference of face fluxes
along the box's lines. At `order = 2` a face's flux is `flux` of its two cells'
states, the finite-volume box under `CellStates()` bit for bit, under any flux.
At `order = 4`, `6` or `8` the flux must be a split form's, `KEEPFlux()` or
`RanochaFlux()`, and the convective terms are Pirozzoli's sum of it between the
cells along each line [Pirozzoli2010](@cite), keeping the kinetic energy and a
pressure equilibrium and adding no dissipation. The transport terms run at the
space's order, second beside a condition. `shocks` gives a face the sensors
fail a Riemann flux, and `positivity` limits the face fluxes as on the finite
volumes. `closure = RiemannClosure(HLLCFlux())` gives the face between the last
two cells before a condition a Riemann flux, which a `NonReflectingOutlet` at
its default `beta` needs above order 2.

Above order 2 the box may not be graded, and a periodic one must reach across
through a halo. It is marched by `EulerExplicit`, `MUSCLMidpoint`, `SSPRK2`,
`SSPRK3`, `LSRK3` or `LSRK4`; any other mesh, a blocked box, a
`GhostCellWall`, `MUSCLHancock`, `Richtmyer` and the implicit schemes are
refused by name.
"""
struct PointValueFD{O,FS<:FluxScheme,SC,PL<:PositivityLimit,CL}
  flux       :: FS
  shocks     :: SC
  positivity :: PL
  closure    :: CL
end

function PointValueFD(; order::Integer, flux::FluxScheme, shocks = NoShockCapturing(),
                      positivity::PositivityLimit = NoPositivityLimit(), closure = SplitClosure())
  order in (2, 4, 6, 8) ||
    error("PointValueFD: order ", order, " is not built; the space takes order = 2, 4, 6 or 8.")
  shocks isa Union{NoShockCapturing,ShockCapturing} ||
    error("PointValueFD: shocks is a ShockCapturing(...) or NoShockCapturing().")
  closure isa Union{SplitClosure,RiemannClosure} ||
    error("PointValueFD: closure is SplitClosure() or RiemannClosure(flux).")
  return PointValueFD{Int(order),typeof(flux),typeof(shocks),typeof(positivity),typeof(closure)}(
    flux, shocks, positivity, closure)
end

@inline pointValueOrder(::PointValueFD{O}) where {O} = O

# How many cells along a line a face's flux reads on either side: half the
# order, and the shock capturing's three cells on either side of a face and its
# sensors' reach.
@inline pointValueReach(space::PointValueFD) =
  max(pointValueOrder(space) ÷ 2, shockReach(space.shocks, pointValueOrder(space)))
@inline shockReach(::NoShockCapturing, order) = 0
@inline shockReach(sc::ShockCapturing, order) = max(3, maximum(s -> lineSensorReach(s, order), sc.sensors))

# A face takes the split flux only where its sensors pass at every cell that
# flux reads, up to half the order from the face, so Ducros' value is read
# that far along the line and each from its cell's neighbours.
lineSensorReach(::Ducros, order) = order ÷ 2 + 1
lineSensorReach(::TENOSensor, order) = 3
lineSensorReach(::ShockEverywhere, order) = 0

# A sensor reads the box's central cell gradient of order 2, at every cell
# holding a state, the halo's included.
sensorGradient(space::PointValueFD) = CentralDifference{2}()
sensorPlacement(space::PointValueFD) = LineCells()

# Whether a flux is a split form's two-point flux: symmetric, consistent and
# free of dissipation, so that a sum of it between cells along a line is a
# central difference of the split form. A Riemann flux there would dissipate
# between cells several apart. A flux that is one says so.
isSplitForm(::FluxScheme) = false

# A restart names the space and its order, so a file written under the finite
# volumes, whose U holds cell averages, is refused under it and the reverse.
spaceSignature(space::PointValueFD) =
  ("PointValueFD", "order $(pointValueOrder(space))", "flux " * stableName(space.flux),
   shocksSignature(space.shocks)..., positivitySignature(space.positivity)...,
   closureSignature(space.closure)...)
shocksSignature(::NoShockCapturing) = ()
shocksSignature(sc::ShockCapturing) = ("shocks " * stableName(sc),)
closureSignature(::SplitClosure) = ()
closureSignature(c::RiemannClosure) = ("closure " * stableName(c),)

# The values are differenced along the box's lines, so the space runs on a box
# alone, and on one whose lines no blocked cell interrupts. Above order 2 its
# weights are those of even spacing, and its stencil reaches across a periodic
# side further than the serial periodic box's one ghost layer.
spaceRefusal(space::PointValueFD, grid) =
  "PointValueFD differences point values along the box's lines, and this mesh has none; " *
  "run FiniteVolume on it."

function spaceRefusal(space::PointValueFD, grid::CartesianGrid)
  any(g -> g.boundaryCondition isa GhostCellWall, values(grid.boundaryGroup)) &&
    return "PointValueFD is not built for a GhostCellWall, whose ghosts hold mirrored states " *
           "of cells off the box's lines; run FiniteVolume with CellBoundary()."
  hasBlockedCells(grid) &&
    return "PointValueFD differences point values along the box's lines, which this box's " *
           "blocked cells interrupt; run FiniteVolume on a blocked box."
  order = pointValueOrder(space)
  reach = pointValueReach(space)
  reach == 1 && return nothing
  name  = space.shocks isa NoShockCapturing ? "PointValueFD of order $order" :
                                               "PointValueFD's shock capturing"
  uniformBox(grid) || return gradedBoxRefusal(name)
  any(!iszero, grid.periodicImage) &&
    return "$name reads $reach cells across a periodic side, which the serial periodic box " *
           "keeps one ghost deep: build it as a one-rank decomposed box, which reaches across " *
           "through its halo (CartesianDecomposition with nRanks = 1)."
  return nothing
end

# Whether a box has cells blocked inside its ghost ring, as CartesianGridBlocked
# makes: a ghost within the ring of each side.
function hasBlockedCells(grid::CartesianGrid{D}) where {D}
  N, ring = grid.S_N, grid.S_nGhost
  for c = 1 : grid.nCells
    isGhost(grid, c) || continue
    ijk = ijkOfIndex(N, c)
    all(d -> ring < ijk[d] <= N[d] - ring, 1:D) && return true
  end
  return false
end

# The halo is what a face's flux reads, half the order, and with a transport
# term the order: the cell gradients along a face's line, each reading half the
# order further. The gradients are not exchanged.
haloDepth(problem::Problem{<:Any,<:PointValueFD}, scheme::MarchingScheme) =
  max(pointValueReach(problem.space), positivityReach(problem.space.positivity),
      gradientHaloDepth(problem, scheme))
gradientHaloDepth(problem::Problem{<:Any,<:PointValueFD}, scheme::MarchingScheme) =
  transportModel(problem.physics) isa Inviscid ? 0 : pointValueOrder(problem.space)

# The space is marched by an explicit scheme written against its residual and
# refuses what its flux refuses; above order 2 the flux must be a split form's.
function checkProblem(problem::Problem{<:Any,<:PointValueFD}, scheme::MarchingScheme)
  checkTransport(transportModel(problem.physics), problem.physics)
  checkSource(physicsSource(problem.physics), problem.physics)
  why = something(schemeSpaceRefusal(scheme, problem.space),
                  fluxRefusal(problem.space.flux, problem.physics),
                  splitFormRefusal(problem.space),
                  shockRefusal(problem.space.shocks, problem.physics),
                  positivityRefusal(problem.space.positivity, problem.physics),
                  closureRefusal(problem.space, problem.physics), Some(nothing))
  why === nothing || error(why)
  return nothing
end

function splitFormRefusal(space::PointValueFD)
  (pointValueOrder(space) == 2 || isSplitForm(space.flux)) && return nothing
  return "PointValueFD of order $(pointValueOrder(space)) sums its flux between cells up to " *
         "$(pointValueReach(space)) apart, which a split form's two-point flux, KEEPFlux or " *
         "RanochaFlux, states and $(stableName(space.flux)) does not: its dissipation would " *
         "act between cells several apart."
end

# Why a closure cannot serve, or nothing: at order 2 every face takes the
# two-point flux already, and a split flux adds no dissipation.
closureRefusal(space::PointValueFD, physics) = closureRefusal(space.closure, space, physics)
closureRefusal(::SplitClosure, space, physics) = nothing
function closureRefusal(c::RiemannClosure, space, physics)
  pointValueOrder(space) == 2 &&
    return "PointValueFD of order 2 takes its flux's two-point flux at every face, so a " *
           "RiemannClosure has no face of its own: state the Riemann flux as the space's flux."
  isSplitForm(c.flux) &&
    return "RiemannClosure($(stableName(c.flux))): a split form's flux adds no dissipation; " *
           "state a Riemann flux, HLLCFlux() say."
  return fluxRefusal(c.flux, physics)
end

# Why a physics cannot take the shock capturing, or nothing: Ducros' sensor
# reads a velocity, and the Riemann flux must serve the physics.
shockRefusal(::NoShockCapturing, physics) = nothing
function shockRefusal(sc::ShockCapturing, physics)
  any(s -> s isa Ducros, sc.sensors) && !velocityStated(physics) &&
    return "$(nameof(typeof(physics))) states no velocity for Ducros' sensor to read."
  return fluxRefusal(sc.flux, physics)
end

# Why a marching scheme cannot march a space, or nothing.
schemeSpaceRefusal(scheme, space) = nothing
schemeSpaceRefusal(scheme::ImplicitMarchingScheme, space::PointValueFD) =
  "PointValueFD is marched by an explicit scheme written against its residual, " *
  "EulerExplicit, MUSCLMidpoint, SSPRK2, SSPRK3, LSRK3 or LSRK4, and " *
  "$(stableName(scheme)) is not one."

# Nothing to stabilise: the box has no cut cells.
stabilise!(::PointValueFD, grid, U, ws, exec) = nothing

# The explicit step's share against the two-point flux's: the inverse of the
# largest magnitude of the central difference's symbol, 'sum_l 2 a_l sin(l t)',
# 1.3722, 1.5860 and 1.7306 at order 4, 6 and 8, so that a CFL number means the
# same at every order.
@inline convectiveFactor(space) = 1.0
@inline convectiveFactor(::PointValueFD{2}) = 1.0
@inline convectiveFactor(::PointValueFD{4}) = 0.728745068012
@inline convectiveFactor(::PointValueFD{6}) = 0.630525612678
@inline convectiveFactor(::PointValueFD{8}) = 0.577834804350

# The residual at one state, as the finite-volume 'rhs!' states it: F the
# difference of the face fluxes, S the source. The space has one order, its
# own, so a scheme's request for the first-order stage ('order = 1'), which a
# finite-volume reconstruction honours, does not change it; it reads no slope.
# The face states are the cells', which a condition that imposes its flux reads.
function rhs!(F, S, U, V, t, dt, problem::Problem{<:Any,<:PointValueFD}, grid::Grid, ws, exec;
              fresh::Bool, order::Int = 2, slope = nothing, reuseSlope::Bool = false, base = U,
              cache = NoCache())
  reuseSlope &&
    error("rhs!: PointValueFD builds no slope, and a stage cannot reuse one.")
  physics = problem.physics
  fresh || updateState!(grid, U, V, t, physics, ws, exec)

  nf = nComputedFaces(grid)
  nv = size(U, 2)

  m    = mark!(ws)
  U_fL = alloc!(ws, nf, nv)
  U_fR = alloc!(ws, nf, nv)
  F_f  = alloc!(ws, nf, nv)
  reconstruct1st!(U_fL, U_fR, grid, U, physics, exec)
  pointValueFluxes!(problem.space, F_f, grid, U_fL, U_fR, U, t, problem, dt, exec)
  shockFluxes!(problem.space.shocks, Val(pointValueOrder(problem.space) ÷ 2 - 1), F_f, grid, U, V,
               problem, dt, ws, exec)
  limitPositivity!(problem.space.positivity, F_f, grid, base, problem, dt, ws, exec)
  stress = stagePointValueTransport!(transportModel(physics), problem.space, F_f, grid, U, V, t,
                                     problem, ws, exec, cache)
  statedFluxes!(F_f, grid, V, physics, exec)
  fluxFaceToCell!(F, grid, F_f, exec)
  stageSource!(physics, U, V, S, notGhostMask(grid, exec), exec, stress)
  release!(ws, m)
  return
end

# At order 2 the face fluxes are the finite volumes' first-order ones. Above it
# each face takes the split form's sum, and a condition that imposes its flux
# overwrites its faces.
pointValueFluxes!(::PointValueFD{2}, F_f, grid, U_fL, U_fR, U, t, problem, dt, exec) =
  faceFlux!(F_f, grid, U_fL, U_fR, t, problem, dt, exec)

function pointValueFluxes!(space::PointValueFD, F_f, grid, U_fL, U_fR, U, t, problem, dt, exec)
  splitFormFluxes!(F_f, space, grid, U, problem.physics, dt, exec)
  closureFluxes!(space.closure, F_f, grid, U, problem.physics, dt, exec)
  imposeConditionFluxes!(F_f, grid, U_fL, U_fR, t, problem.physics, exec)
  return
end

# Under a Riemann closure, the faces between two cells holding a state of their
# own whose line holds no further cell on one side, the face before a
# condition's, take the closure's flux between the two cells' states.
closureFluxes!(::SplitClosure, F_f, hostGrid, U, physics, dt, exec) = nothing

function closureFluxes!(c::RiemannClosure, F_f, hostGrid::CartesianGrid, U, physics, dt, exec)
  grid = gridView(hostGrid, exec)
  flux = c.flux
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    (hasRealState(grid, cL) && hasRealState(grid, cR)) || return
    lineReach(Val(1), grid, f, cL, cR) == 0 || return
    storeState!(F_f, f, fluxBetweenCells(rotation(physics), physics, flux, grid, f, U, cL, cR, dt))
  end
  return
end

function splitFormFluxes!(F_f, space::PointValueFD{O}, hostGrid::CartesianGrid, U, physics, dt,
                          exec) where {O}
  grid = gridView(hostGrid, exec)
  flux = space.flux
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    storeState!(F_f, f, splitFormFlux(Val(O ÷ 2), flux, physics, grid, f, U, dt))
  end
  return
end

# The flux through face f at order 2L, between its cells L and R = L + s along
# the line of stride s:
#
#   F = sum_{l=1}^{n} w_l sum_{m=0}^{l-1} F~(u_{L-m s}, u_{L+(l-m) s}),
#
# F~ the two-point flux in the face's frame and w_l = 2 a_l, a_l the central
# difference's weights of order 2n. Their sum 'sum_l l w_l' is one, so this is
# written as a correction to the two-point flux of L and R, F_1:
#
#   F = F_1 + sum_{l=2}^{n} w_l sum_{m=0}^{l-1} (F~(u_{L-m s}, u_{L+(l-m) s}) - F_1),
#
# and a uniform state's flux is F_1 at every face exactly, whatever its n. The
# stencil is the widest that fits, n = L where the box holds L cells with a
# state of their own on either side, down to the two-point flux beside a
# condition, so that every face has one flux and the sum telescopes.
@inline function splitFormFlux(::Val{L}, flux, physics, grid, f, U::AbstractMatrix{T},
                               dt) where {L,T}
  cL, cR = LCell(grid, f), RCell(grid, f)
  n      = 1 + lineReach(Val(L - 1), grid, f, cL, cR)
  s      = pick(grid.S_stride, faceDirection(grid, f))
  frame  = faceFrame(grid, f)
  aux    = fluxAux(flux, grid, f, dt)
  F1     = twoPointFlux(flux, physics, frame, U, cL, cR, aux)
  F      = F1
  for l = 2 : n
    Fl = twoPointFlux(flux, physics, frame, U, cL, cL + l * s, aux) - F1
    for m = 1 : l - 1
      Fl = Fl + (twoPointFlux(flux, physics, frame, U, cL - m * s, cL + (l - m) * s, aux) - F1)
    end
    F = F + convert(T, splitWeight(n, l)) * Fl
  end
  return fromFaceFrame(frame, physics, F)
end

@inline function twoPointFlux(flux, physics, frame, U, a, b, aux)
  ua = toFaceFrame(frame, physics, loadState(U, a, physics))
  ub = toFaceFrame(frame, physics, loadState(U, b, physics))
  return numericalFlux(flux, physics, ua, primitives(physics, ua), ub, primitives(physics, ub), aux)
end

# The weights '2 a_l' of the two-point fluxes between cells l apart in the
# central difference of order 2n, from l = 2; the first, 4/3, 3/2 and 8/5, is
# what makes 'sum_l l w_l' one, which the correction form states.
@inline function splitWeight(n, l)
  n == 2 && return -1 / 6
  n == 3 && return l == 2 ? -3 / 10 : 1 / 30
  return l == 2 ? -2 / 5 : l == 3 ? 8 / 105 : -1 / 140
end

# The transport term: the viscous stress, the heat conduction and the species
# diffusion. At order 2 it is the finite volumes' own ('transportFlux!'), with
# the box's central cell gradient beneath the corrected face gradient. Above it
# a face's transport flux is the central difference of the cells' own fluxes
# along its line, each from the cell's state and its gradients of the space's
# order ('CentralDifference'), so a coefficient that varies with the state, a
# Sutherland viscosity or the work the stress does, keeps the order. That form
# reads each derivative twice, and a mode alternating cell by cell has no
# gradient; so each face also carries the flux of the difference between the
# face-normal derivative of its order taken narrowly, across the face, and the
# same derivative taken widely, which is of the order's size in a smooth field
# and the narrow derivative's whole where the field alternates. Beside a
# condition, where the stencil has narrowed to the face's own two cells, it is
# the finite volumes' face.
transportFaceGradient(space::PointValueFD{O}) where {O} = Corrected(CentralDifference{O}())

# The explicit diffusion limit's share: the inverse of the largest eigenvalue of
# the narrow second difference of the order against the two-point one's, 4/3,
# 68/45 and 512/315.
transportFourierFactor(space::PointValueFD{2}) = 1.0
transportFourierFactor(space::PointValueFD{4}) = 3 / 4
transportFourierFactor(space::PointValueFD{6}) = 45 / 68
transportFourierFactor(space::PointValueFD{8}) = 315 / 512

# The transport term at the space's order. 'stagePointValueTransport!' leaves
# what it took in the arena and returns it, for the stage's source.
pointValueTransport!(::Inviscid, space, F_f, grid, U, V, t, problem, ws, exec,
                     cache = NoCache()) = nothing
stagePointValueTransport!(::Inviscid, space, F_f, grid, U, V, t, problem, ws, exec,
                          cache = NoCache()) = nothing

function pointValueTransport!(model::TransportModel, space, F_f, grid, U, V, t, problem, ws, exec,
                              cache = NoCache())
  m = mark!(ws)
  transportAtOrder!(model, space, F_f, grid, U, V, t, problem, ws, exec, cache)
  release!(ws, m)
  return
end

stagePointValueTransport!(model::TransportModel, space, F_f, grid, U, V, t, problem, ws, exec,
                          cache = NoCache()) =
  transportAtOrder!(model, space, F_f, grid, U, V, t, problem, ws, exec, cache)

transportAtOrder!(model, space::PointValueFD{2}, F_f, grid::CartesianGrid, U, V, t, problem, ws,
                  exec, cache) =
  stageTransportFlux!(model, F_f, grid, U, V, t, problem, ws, exec, cache)

function transportAtOrder!(model, space::PointValueFD{O}, F_f, hostGrid::CartesianGrid{D}, U, V,
                           t, problem, ws, exec, cache) where {O,D}
  physics = problem.physics
  nc = hostGrid.nCells
  nf = nComputedFaces(hostGrid)
  nv = size(F_f, 2)
  NG = Val(nTransportGradients(model, physics))   # constants here, for the loops
  NV = Val(nVars(physics))
  NC = Val(nCoefficients(model, physics))

  grid = gridView(hostGrid, exec)
  real = realStateMask(hostGrid, exec)
  sgs  = subgridModel(model)
  W, G = transportGradients!(model, problem, hostGrid, V, real, ws, exec)
  C    = stageCoefficients(sgs, model, physics, hostGrid, U, G, ws, exec, cache)
  E    = eddyViscosity!(sgs, model, physics, hostGrid, U, V, G, real, ws, exec, coefficientCache(C, cache))
  E_f  = faceEddyViscosity!(E, hostGrid, ws, exec)
  m    = mark!(ws)
  P    = coefficientField!(model, physics, hostGrid, U, V, ws, exec)

  # Each cell's own transport flux along each axis, with its own eddy viscosity
  # and coefficients.
  Fc = alloc!(ws, nc, nv, D)
  forEachCell(exec, 1:nc) do c
    for d = 1 : D, k = 1 : nv
      Fc[c,k,d] = zero(eltype(Fc))
    end
    real[c] || return
    v     = loadPrimitives(V, c, physics)
    grads = ntuple(k -> SmallVec(d -> G[c,k,d], Val(D)), NG)
    for d = 1 : D
      g = transportFaceFlux(model, physics, v, v, grads, SmallVec(j -> j == d ? 1.0 : 0.0, Val(D)),
                            eddyAt(E, c), cellCoefficientsAt(P, c, NC))
      for k = 1 : nv
        Fc[c,k,d] = g[k]
      end
    end
  end

  T_f = alloc!(ws, nf, nv)
  fg  = transportFaceGradient(space)
  forEachCell(exec, 1:nf) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    n = 1 + lineReach(Val(O ÷ 2 - 1), grid, f, cL, cR)
    vL, vR = loadPrimitives(V, cL, physics), loadPrimitives(V, cR, physics)
    if n == 1
      grads = faceGradients(fg, grid, f, G, W, cL, cR, NG)
      storeState!(T_f, f, transportFaceFlux(model, physics, vL, vR, grads, faceNormal(grid, f),
                                            eddyAt(E_f, f), faceCoefficients(P, cL, cR, NC)))
    elseif nVars(physics) <= WIDE_TILE
      storeState!(T_f, f, wideTransportFlux(model, physics, grid, f, n, cL, cR, vL, vR, Fc, G, W,
                                            eddyAt(E_f, f), faceCoefficients(P, cL, cR, NC), NG, NV))
    else
      d = faceDirection(grid, f)
      s = pick(grid.S_stride, d)
      F = wideFluxSum(n, Fc, 0, d, cL, cR, s, Val(WIDE_TILE), NV)
      g = wideGradientFlux(model, physics, grid, f, d, s, n, cL, cR, vL, vR, G, W, eddyAt(E_f, f),
                           faceCoefficients(P, cL, cR, NC), NG)
      storeWideFlux!(T_f, f, F, g, n, Fc, d, cL, cR, s, NV)
    end
  end

  for group = values(hostGrid.boundaryGroup)
    evaluateTransportFlux!(group.boundaryCondition, group, T_f, model, physics, hostGrid, V,
                           G, E, exec)
  end

  forEachCell(exec, 1:nf) do f
    storeState!(F_f, f, loadState(F_f, f, physics) + loadState(T_f, f, physics))
  end
  release!(ws, m)
  return StressFields(hostGrid, real, G, E, C)
end

# A face's transport flux of order 2n is the sum of the cells' own fluxes 'Fc'
# along its axis d, as the split form's sum is written, about the two cells'
# mean,
#   F = F_1 + sum_{l=2}^{n} w_l sum_{m=0}^{l-1} ((Fc_a + Fc_b)/2 - F_1),
# and the flux of the narrow less the wide normal derivative of each gradient
# column, at the two cells' mean state, the face's eddy viscosity 'mut' and its
# coefficients 'coef': the part of the transport flux linear in the gradients,
# the cells' own fluxes carrying the rest. A state of at most 'WIDE_TILE'
# columns is summed whole ('wideTransportFlux'); a wider one that many columns
# at a time, so that it is not held whole ('wideFluxSum'). The two forms add
# the same numbers in the same order, and a device ran a flow's five columns
# 3.5% faster in the first.
const WIDE_TILE = 8

@inline function wideTransportFlux(model, physics, grid::CartesianGridView{D}, f, n, cL, cR, vL, vR,
                                   Fc::AbstractArray{T,3}, G, W, mut, coef, NG,
                                   ::Val{NV}) where {D,T,NV}
  d  = faceDirection(grid, f)
  s  = pick(grid.S_stride, d)
  h  = convert(T, pick(grid.C_dx, d))
  F1 = (cellFlux(Fc, cL, d, Val(NV)) + cellFlux(Fc, cR, d, Val(NV))) / 2
  F  = F1
  for l = 2 : n
    Fl = SmallVec(k -> zero(T), Val(NV))
    for m = 0 : l - 1
      a, b = cL - m * s, cL + (l - m) * s
      Fl = Fl + ((cellFlux(Fc, a, d, Val(NV)) + cellFlux(Fc, b, d, Val(NV))) / 2 - F1)
    end
    F = F + convert(T, splitWeight(n, l)) * Fl
  end
  nf    = convert(SmallVec{D,T}, faceNormal(grid, f))
  delta = ntuple(k -> (narrowDerivative(n, W, k, cL, cR, s, h) -
                       wideDerivative(n, G, k, d, cL, cR, s)) * nf, NG)
  return F + transportGradientFlux(model, physics, vL, vR, delta, faceNormal(grid, f), mut, coef)
end

@inline cellFlux(Fc, c, d, ::Val{NV}) where {NV} = SmallVec(k -> Fc[c,k,d], Val(NV))

# A wide state's flux stored a tile at a time, 'F' the first tile's sum and
# 'g' the gradients' part.
@inline function storeWideFlux!(T_f, f, F, g, n, Fc, d, cL, cR, s, NV::Val{N}) where {N}
  for k0 = 0 : WIDE_TILE : N - 1
    Fk = k0 == 0 ? F : wideFluxSum(n, Fc, k0, d, cL, cR, s, Val(WIDE_TILE), NV)
    for j = 1 : WIDE_TILE
      k0 + j <= N && (T_f[f,k0 + j] = Fk[j] + g[k0 + j])
    end
  end
  return
end

# The sum of columns k0 + 1 to k0 + W, a column past the last repeating it.
@inline function wideFluxSum(n, Fc::AbstractArray{T,3}, k0, d, cL, cR, s, ::Val{W},
                             ::Val{N}) where {T,W,N}
  column(c, j) = Fc[c, min(k0 + j, N), d]
  F1 = SmallVec(j -> (column(cL, j) + column(cR, j)) / 2, Val(W))
  F  = F1
  for l = 2 : n
    Fl = SmallVec(j -> zero(T), Val(W))
    for m = 0 : l - 1
      a, b = cL - m * s, cL + (l - m) * s
      Fl = Fl + (SmallVec(j -> (column(a, j) + column(b, j)) / 2, Val(W)) - F1)
    end
    F = F + convert(T, splitWeight(n, l)) * Fl
  end
  return F
end

@inline function wideGradientFlux(model, physics, grid::CartesianGridView{D}, f, d, s, n, cL, cR, vL,
                                  vR, G::AbstractArray{T,3}, W, mut, coef, NG) where {D,T}
  h     = convert(T, pick(grid.C_dx, d))
  nf    = convert(SmallVec{D,T}, faceNormal(grid, f))
  delta = ntuple(k -> (narrowDerivative(n, W, k, cL, cR, s, h) -
                       wideDerivative(n, G, k, d, cL, cR, s)) * nf, NG)
  return transportGradientFlux(model, physics, vL, vR, delta, faceNormal(grid, f), mut, coef)
end

# The face-normal derivative of column k of order 2n from the cells along the
# face's line, '(u_R - u_L)/h' and the correction the box's central face
# gradient adds, the second derivative's flux form.
@inline function narrowDerivative(n, W::AbstractMatrix{T}, k, cL, cR, s, h) where {T}
  d0 = W[cR,k] - W[cL,k]
  d1 = W[cR + s, k] - W[cL - s, k]
  n == 2 && return (d0 + (convert(T, 3 / 12) * d0 - convert(T, 1 / 12) * d1)) / h
  d2 = W[cR + 2s, k] - W[cL - 2s, k]
  n == 3 && return (d0 + (convert(T, 13 / 36) * d0 - convert(T, 5 / 36) * d1 +
                          convert(T, 1 / 90) * d2)) / h
  d3 = W[cR + 3s, k] - W[cL - 3s, k]
  return (d0 + (convert(T, 61 / 144) * d0 - convert(T, 127 / 720) * d1 + convert(T, 17 / 720) * d2 -
                convert(T, 1 / 560) * d3)) / h
end

# The same derivative as the central difference of the cells' own normal
# derivatives along the line, which the wide flux holds.
@inline function wideDerivative(n, G::AbstractArray{T,3}, k, d, cL, cR, s) where {T}
  D1 = (G[cL,k,d] + G[cR,k,d]) / 2
  Dn = D1
  for l = 2 : n
    Dl = zero(T)
    for m = 0 : l - 1
      Dl += (G[cL - m * s, k, d] + G[cL + (l - m) * s, k, d]) / 2 - D1
    end
    Dn += convert(T, splitWeight(n, l)) * Dl
  end
  return Dn
end

# The shock capturing's faces: a face between two cells holding a state that a
# sensor fails takes the shock capturing's flux in place of the central one; a
# face beside a condition's ghost keeps its own. 'reach' is how far past its
# two cells the split flux reads.
shockFluxes!(::NoShockCapturing, reach, F_f, grid, U, V, problem, dt, ws, exec) = nothing

function shockFluxes!(sc::ShockCapturing, reach::Val, F_f, hostGrid::CartesianGrid, U, V, problem, dt,
                      ws, exec)
  physics = problem.physics
  grid    = gridView(hostGrid, exec)
  m       = mark!(ws)
  data    = map(s -> sensorData!(s, hostGrid, U, V, problem, ws, exec), sc.sensors)
  sensors = sc.sensors
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    (hasRealState(grid, cL) && hasRealState(grid, cR)) || return
    allPassAlongLine(sensors, data, reach, grid, f, cL, cR, U, physics) && return
    storeState!(F_f, f, shockFaceFlux(sc, physics, grid, f, cL, cR, U, dt))
  end
  release!(ws, m)
  return
end

@inline allPassAlongLine(::Tuple{}, ::Tuple{}, reach, grid, f, cL, cR, U, physics) = true
@inline allPassAlongLine(sensors::Tuple, data::Tuple, reach, grid, f, cL, cR, U, physics) =
  passesAlongLine(first(sensors), first(data), reach, grid, f, cL, cR, U, physics) &&
  allPassAlongLine(Base.tail(sensors), Base.tail(data), reach, grid, f, cL, cR, U, physics)

# A sensor that reads a stencil of its own answers for the face; Ducros' sensor,
# which reads a cell, answers for the cells along the line the split flux reads.
@inline passesAlongLine(s, data, reach, grid, f, cL, cR, U, physics) =
  sensorPasses(s, data, grid, f, cL, cR, U, physics)

@inline function passesAlongLine(s::Ducros, sensed::AbstractVector{T}, reach::Val, grid, f, cL, cR, U,
                                 physics) where {T}
  n  = lineReach(reach, grid, f, cL, cR)
  st = pick(grid.S_stride, faceDirection(grid, f))
  worst = max(sensed[cL], sensed[cR])
  for m = 1 : n
    worst = max(worst, max(sensed[cL - m * st], sensed[cR + m * st]))
  end
  return worst < convert(T, s.threshold)
end

# The flux at face f: the Riemann flux between the states interpolated to it,
# in the face's frame, and where the stencil is smooth the correction to the
# flux function from the cells' own fluxes.
@inline function shockFaceFlux(sc::ShockCapturing, physics, grid, f, cL, cR, U, dt)
  d      = faceDirection(grid, f)
  frame  = faceFrame(grid, f)
  uL, uR = interpolatedStates(projectionFor(sc.weno.projection, physics), sc.weno, physics, grid, d,
                              frame, U, cL, cR)
  ul = toFaceFrame(frame, physics, faceState(physics, uL))
  ur = toFaceFrame(frame, physics, faceState(physics, uR))
  F = numericalFlux(sc.flux, physics, ul, primitives(physics, ul), ur, primitives(physics, ur),
                    fluxAux(sc.flux, grid, f, dt))
  if sensorPasses(sc.smooth, nothing, grid, f, cL, cR, U, physics)
    F = F + fluxFunctionCorrection(physics, grid, d, frame, U, cL, cR)
  end
  return fromFaceFrame(frame, physics, F)
end

# The two face states interpolated from each side's line, component by
# component or in the characteristic variables of the face's mean state; a state
# the physics would not admit is the cell's.
@inline function interpolatedStates(::ComponentWise, weno, physics, grid, d, frame, U, cL, cR)
  sL, lm2, lm1, l1, l2 = wenoLine(grid, cL, d, 1)
  sR, rm2, rm1, r1, r2 = wenoLine(grid, cR, d, -1)
  uL = SmallVec(k -> wenoFace(Interpolates(), weno, U, k, cL, sL, lm2, lm1, l1, l2), Val(nVars(physics)))
  uR = SmallVec(k -> wenoFace(Interpolates(), weno, U, k, cR, sR, rm2, rm1, r1, r2), Val(nVars(physics)))
  return admissibleOrCell(physics, uL, U, cL), admissibleOrCell(physics, uR, U, cR)
end

@inline function interpolatedStates(::Characteristic, weno, physics, grid, d, frame, U, cL, cR)
  uL, uR = loadState(U, cL, physics), loadState(U, cR, physics)
  mean   = toFaceFrame(frame, physics, (uL + uR) / 2)
  admissibleState(physics, mean) || return uL, uR
  basis = characteristicBasis(physics, mean, primitives(physics, mean))
  sL, lm2, lm1, l1, l2 = wenoLine(grid, cL, d, 1)
  sR, rm2, rm1, r1, r2 = wenoLine(grid, cR, d, -1)
  fL = characteristicFace(Interpolates(), weno, basis, frame, physics, U, cL, sL, lm2, lm1, l1, l2)
  fR = characteristicFace(Interpolates(), weno, basis, frame, physics, U, cR, sR, rm2, rm1, r1, r2)
  return admissibleOrCell(physics, fL, U, cL), admissibleOrCell(physics, fR, U, cR)
end

@inline admissibleOrCell(physics, u, U, c) = admissibleState(physics, u) ? u : loadState(U, c, physics)

# The flux function's correction at a face from the cells' own fluxes f_j along
# the line: of the flux at the face, 'f - h^2 f''/24 + 7 h^4 f''''/5760', the
# second and fourth derivatives taken from the three pairs of cells about the
# face, which sixth order asks for:
#   (59/1920)(f_L + f_R) - (137/3840)(f_L-1 + f_R+1) + (19/3840)(f_L-2 + f_R+2).
# The weights sum to zero, so it is written about f_L and is exactly zero for a
# uniform state.
@inline function fluxFunctionCorrection(physics, grid, d, frame, U::AbstractMatrix{T}, cL, cR) where {T}
  s  = pick(grid.S_stride, d)
  f0 = cellFrameFlux(physics, frame, U, cL)
  p0 = (cellFrameFlux(physics, frame, U, cR) - f0)
  p1 = (cellFrameFlux(physics, frame, U, cL - s) - f0) + (cellFrameFlux(physics, frame, U, cR + s) - f0)
  p2 = (cellFrameFlux(physics, frame, U, cL - 2s) - f0) + (cellFrameFlux(physics, frame, U, cR + 2s) - f0)
  return (convert(T, 59 / 1920) * p0 - convert(T, 137 / 3840) * p1) + convert(T, 19 / 3840) * p2
end

@inline function cellFrameFlux(physics, frame, U, c)
  u = toFaceFrame(frame, physics, loadState(U, c, physics))
  return physicalFlux(physics, u, primitives(physics, u))
end
