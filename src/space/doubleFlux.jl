# The double flux (Abgrall & Karni 2001; Billet & Abgrall 2003): each cell's gas
# frozen over a step as a gas whose energy per volume is linear in its
# conserved variables at a pressure, every face flux formed twice, once in each
# side's frozen gas, and each cell updated by its own side's. A contact at one
# pressure and velocity then keeps both, as in a single calorically perfect
# gas, and the total energy is no longer conserved exactly: the two sides'
# fluxes differ, and at the step's end each cell's energy is the gas's own at
# the pressure its frozen gas gives.
#
# The stages between hold the frozen gases' energies, so every update and
# combination a scheme makes is linear in them and a stage's pressure is its
# frozen gas's. A later stage reads a copy whose energies are the gas's own at
# those pressures ('stageState!'), from which its primitives, conditions,
# reconstruction, transport terms and source are what they would be.
#
# Across a shock the two cells' frozen gases differ, and their fluxes with
# them, so the scheme is not conservative there and a shock in a thermally
# perfect gas stands in the wrong place between the wrong states. A face across
# which the pressure at the step's start jumps by more than 'jump' of the lower
# is a shock's: it takes one flux, the gas's own, for both its cells, and a cell
# beside one keeps its energy (Wang, Deiterding & Liang): there the scheme is
# the conservative one. A contact carries no pressure jump and keeps the double
# flux.
abstract type DoubleFluxScheme end

"""
    NoDoubleFlux()

Every face flux formed once, from the gas's own thermodynamics: the default.
The scheme conserves the total energy exactly.
"""
struct NoDoubleFlux <: DoubleFluxScheme end

"""
    DoubleFlux(; jump = 0.1)

The double flux of Abgrall and Karni and of Billet and Abgrall
[AbgrallKarni2001](@cite) [BilletAbgrall2003](@cite): each cell's gas frozen over a
step at its state at the step's start, as the tangent plane of its energy per
volume in the density, the composition and the pressure, every face flux
formed once in each side's frozen gas and each cell updated by its own side's.
A contact between gases of different heat capacities, at one pressure and
velocity, then keeps both to round-off under every flux, where a conservative
scheme disturbs them. The price is the total energy's exact conservation: at
the step's end each cell takes its gas's own energy at the pressure its frozen
gas gives.

A face across which the pressure jumps by more than `jump` of the lower, a
shock, takes the gas's own flux for both its cells, and the cells beside it
keep their energy, so the scheme is conservative there; `jump = Inf` is the
double flux everywhere, which moves a strong shock in a thermally perfect gas.
The face states must keep the cells' pressure, so a second-order stage
reconstructs `PrimitiveVars()`. It runs under the explicit schemes but
`Richtmyer`, and is refused beside the positivity limiter, a hybrid,
`GaussPoints` and `RanochaFlux`.
"""
struct DoubleFlux <: DoubleFluxScheme
  jump :: Float64
end

function DoubleFlux(; jump::Real = 0.1)
  jump > 0 || error("DoubleFlux: the pressure jump marking a shock must be positive, not ", jump, ".")
  return DoubleFlux(Float64(jump))
end

# A restart names the double flux only where there is one, so a file written
# before the choice names its equation as it did.
doubleFluxSignature(::NoDoubleFlux) = ()
doubleFluxSignature(d::DoubleFlux) = ("doubleFlux DoubleFlux, jump " * string(d.jump),)

# What a physics states for the double flux: its frozen gases' table, a row of
# it from a cell's state and primitives, the physics with a cell's frozen gas,
# a face state's density, velocity, pressure and scalars, and a cell's state
# with the gas's own energy at its frozen pressure. A physics that states none
# has no gas to freeze.
frozenTable(physics, nCells, exec) = nothing
function freezeState end
function frozenGasPhysics end
function frozenFaceInput end
function thawedState end
function frozenPressure end
function atFrozenPressure end
function cellPressure end
frozenGasRefusal(physics) =
  "$(nameof(typeof(physics))) states no gas for the double flux to freeze."
frozenFluxRefusal(flux, physics) = nothing

# An explicit scheme's cache under the double flux: the frozen gases of the
# step's start, a row a cell, whether a cell is beside a shock (one or zero),
# the jump marking one, and what the scheme keeps besides.
mutable struct DoubleFluxCache{V,S,C}
  table   :: V
  shocked :: S
  jump    :: Float64
  inner   :: C
end

solverIterations(cache::DoubleFluxCache) = solverIterations(cache.inner)

# What a stage's transport term and the step's limit read of the cache.
innerCache(cache) = cache
innerCache(cache::DoubleFluxCache) = cache.inner

doubleFluxCache(::NoDoubleFlux, inner, problem, grid, exec) = inner
function doubleFluxCache(d::DoubleFlux, inner, problem, grid, exec)
  table = frozenTable(problem.physics, grid.nCells, exec)
  return DoubleFluxCache(table, shockFlags(table, grid.nCells, exec), d.jump, inner)
end

shockFlags(::Nothing, nCells, exec) = nothing
shockFlags(table, nCells, exec) = deviceStore(exec, zeros(eltype(table), nCells))

# What a cache does at a step's start, before its stages, from the synced
# state, and at its end.
beginStep!(cache, problem, grid, U, V, ws, exec) = nothing
endStep!(cache, problem, grid, U, ws, exec) = nothing

# The gases freeze and the shocks are found. A cell's flag is found by its
# owner and exchanged, so a halo cell's is its owner's.
function beginStep!(cache::DoubleFluxCache, problem, grid, U, V, ws, exec)
  physics = problem.physics
  if size(cache.table, 1) != grid.nCells
    cache.table   = frozenTable(physics, grid.nCells, exec)
    cache.shocked = shockFlags(cache.table, grid.nCells, exec)
  end
  freezeGases!(cache.table, physics, grid, U, V, exec)
  findShocks!(cache.shocked, cache.jump, physics, grid, V, exec)
  exchangeHalo!(grid, cache.shocked, ws, exec)
  return
end

# The step's state is bounded at its frozen pressures before its energies are
# the gas's own, so the state's bound after the step finds nothing to move.
function endStep!(cache::DoubleFluxCache, problem, grid, U, ws, exec)
  checkFailure(grid, constrainStage!(cache, problem.physics, grid, U, ws, exec), "the state bounds")
  thawStates!(U, U, cache.table, cache.shocked, problem.physics, grid, ownedMask(grid, exec), exec)
  return
end

# An owned cell is beside a shock where the pressure jumps by more than 'jump'
# of the lower across one of its faces to a cell holding a state, or where a
# pressure is not positive.
function findShocks!(shocked, jump, physics, hostGrid, V, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  rise  = convert(eltype(shocked), jump)
  forEachCell(exec, 1:hostGrid.nCells) do c
    owned[c] || return
    pc   = cellPressure(physics, V, c)
    flag = !(pc > 0)
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      n    = LCell(grid, f) == c ? RCell(grid, f) : LCell(grid, f)
      hasRealState(grid, n) || continue
      pn   = cellPressure(physics, V, n)
      flag |= !(pn > 0) || abs(pn - pc) > rise * min(pn, pc)
    end
    shocked[c] = flag ? one(eltype(shocked)) : zero(eltype(shocked))
  end
  return
end

# Every cell holding a state, owned and halo, freezes its gas: a halo cell's
# row is its owner's, from the same synced state.
function freezeGases!(table, physics, grid, U, V, exec)
  frozen = notGhostMask(grid, exec)
  forEachCell(exec, 1:grid.nCells) do c
    frozen[c] || return
    storeState!(table, c, freezeState(physics, loadState(U, c, physics),
                                      loadPrimitives(V, c, physics)))
  end
  return
end

# W's rows in 'cells' but beside a shock the gas's own energies at U's frozen
# pressures, the rest U's.
function thawStates!(W, U, table, shocked, physics, grid, cells, exec)
  forEachCell(exec, 1:grid.nCells) do c
    u = loadState(U, c, physics)
    storeState!(W, c, cells[c] && iszero(shocked[c]) ? thawedState(physics, table, c, u) : u)
  end
  return
end

# The state a stage reads. A fresh stage's is the synced state the step began
# from; a later stage's has its halo exchanged, its primitives derived and its
# conditions applied. Under the double flux a later stage's state holds the
# frozen gases' energies, and the stage reads an arena copy with the gas's own.
function stageState!(cache, U, V, t, fresh, physics, grid, ws, exec)
  fresh || updateState!(grid, U, V, t, physics, ws, exec)
  return U
end

function stageState!(cache::DoubleFluxCache, U, V, t, fresh, physics, grid, ws, exec)
  fresh && return U
  exchangeHalo!(grid, U, ws, exec)
  W    = alloc!(ws, size(U, 1), size(U, 2))
  mask = notGhostMask(grid, exec)
  thawStates!(W, U, cache.table, cache.shocked, physics, grid, mask, exec)
  updatePrimitives!(physics, W, V, mask, exec)
  updateBoundary!(grid, W, V, t, physics, exec)
  return W
end

# A stage's state bounded. Under the double flux it holds the frozen gases'
# energies, and a bound that moves the composition, a clamp of a negative
# partial density, keeps the pressure its cell's frozen gas gave before it:
# at fixed energy the clamp would move it, and a contact's pressure with it. A
# cell beside a shock keeps its energy.
constrainStage!(cache, physics, grid, U, ws, exec) =
  constrainU!(physics, U, ownedMask(grid, exec), exec)

function constrainStage!(cache::DoubleFluxCache, physics, grid, U, ws, exec)
  m       = mark!(ws)
  P       = alloc!(ws, size(U, 1))
  table   = cache.table
  shocked = cache.shocked
  owned   = ownedMask(grid, exec)
  forEachCell(exec, 1:grid.nCells) do c
    P[c] = owned[c] ? frozenPressure(physics, table, c, loadState(U, c, physics)) : zero(eltype(P))
  end
  fail = constrainU!(physics, U, owned, exec)
  forEachCell(exec, 1:grid.nCells) do c
    owned[c] && iszero(shocked[c]) || return
    u = loadState(U, c, physics)
    frozenPressure(physics, table, c, u) == P[c] && return
    storeState!(U, c, atFrozenPressure(physics, table, c, u, P[c]))
  end
  release!(ws, m)
  return fail
end

# Each face's fluxes, one array, or under the double flux each side's: 'left'
# the flux its L cell is updated by, 'right' its R cell's.
struct SidedFluxes{A}
  left  :: A
  right :: A
end

launchConverted!(SidedFluxes)

Base.size(F::SidedFluxes, i) = size(F.left, i)

@inline sideFlux(F::AbstractMatrix, grid, f, c, k) = F[f, k]
@inline sideFlux(F::SidedFluxes, grid, f, c, k) =
  LCell(grid, f) == c ? F.left[f, k] : F.right[f, k]

# A face flux added to every array of a stage's face fluxes.
function addFaceFluxes!(F_f::AbstractMatrix, T_f, nf, physics, exec)
  forEachCell(exec, 1:nf) do f
    storeState!(F_f, f, loadState(F_f, f, physics) + loadState(T_f, f, physics))
  end
  return
end

function addFaceFluxes!(F_f::SidedFluxes, T_f, nf, physics, exec)
  addFaceFluxes!(F_f.left, T_f, nf, physics, exec)
  addFaceFluxes!(F_f.right, T_f, nf, physics, exec)
  return
end

# The face fluxes a stage forms from its face states.
function stageFaceFluxes!(cache, F_f, grid, U_fL, U_fR, t, problem, dt, ws, exec)
  faceFlux!(F_f, grid, U_fL, U_fR, t, problem, dt, exec)
  return F_f
end

function stageFaceFluxes!(cache::DoubleFluxCache, F_f, grid, U_fL, U_fR, t, problem, dt, ws,
                          exec)
  F_R = alloc!(ws, size(F_f, 1), size(F_f, 2))
  doubleFaceFlux!(F_f, F_R, cache.table, cache.shocked, grid, U_fL, U_fR, t, problem, dt, exec)
  return SidedFluxes(F_f, F_R)
end

# Every face's flux in each side's frozen gas, between the face states rebuilt
# in that gas from their density, velocity, pressure and scalars, but beside a
# shock the gas's own flux for both. A side holding no state of its own, a
# condition's ghost, is updated by nothing and takes zero. A condition that
# imposes its flux writes both sides.
function doubleFaceFlux!(F_L, F_R, table, shocked, hostGrid, U_fL, U_fR, time, problem, dt, exec)
  physics = problem.physics
  flux    = problem.space.flux
  grid    = gridView(hostGrid, exec)
  frozen  = notGhostMask(hostGrid, exec)
  forEachCell(exec, 1:nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if !(iszero(shocked[cL]) && iszero(shocked[cR]))
      F = fluxAtFace(rotation(physics), physics, flux, grid, f, U_fL, U_fR, dt)
      storeState!(F_L, f, F)
      storeState!(F_R, f, F)
      return
    end
    wL = frozenFaceInput(physics, faceState(physics, loadState(U_fL, f, physics)))
    wR = frozenFaceInput(physics, faceState(physics, loadState(U_fR, f, physics)))
    zf = SmallVec(k -> zero(wL[1]), Val(nVars(physics)))
    storeState!(F_L, f, frozen[cL] ? frozenSideFlux(flux, physics, grid, f, table, cL, wL, wR, dt) : zf)
    storeState!(F_R, f, frozen[cR] ? frozenSideFlux(flux, physics, grid, f, table, cR, wL, wR, dt) : zf)
  end

  imposeConditionFluxes!(F_L, hostGrid, U_fL, U_fR, time, physics, exec)
  imposeConditionFluxes!(F_R, hostGrid, U_fL, U_fR, time, physics, exec)
  return
end

@inline function frozenSideFlux(flux, physics, grid, f, table, c, wL, wR, dt)
  gas   = frozenGasPhysics(physics, table, c)
  frame = faceFrame(grid, f)
  uL    = toFaceFrame(frame, gas, conservedState(PrimitiveVars(), gas, wL))
  uR    = toFaceFrame(frame, gas, conservedState(PrimitiveVars(), gas, wR))
  F     = numericalFlux(flux, gas, uL, primitives(gas, uL), uR, primitives(gas, uR),
                        fluxAux(flux, grid, f, dt))
  return fromFaceFrame(frame, gas, F)
end
