# The time loop. An integrator owns a run's state and advances it one step at a
# time; callbacks act on it between steps. Everything here is host control flow:
# no loop body captures an integrator or a callback.

# ---------------------------------------------------------------- callbacks

# When a callback acts. 'EveryTime' acts at the start of a run and then after
# the first step that reaches each multiple of its interval; a step is never
# shortened to land on one. 'EveryStep' acts after every n-th step of the run's
# count, and 'AtEnd' once after the last step.
abstract type Trigger end

"""
    EveryTime(dt)

A callback's trigger: at the start of a run, then after the first step that
reaches each multiple of `dt` of simulated time. A step is not shortened to
land on one.
"""
struct EveryTime <: Trigger
  interval :: Float64
end

"""
    EveryStep(n)

A callback's trigger: after every `n`-th step of the run's count, so a
continued run acts on the steps the uninterrupted one would.
"""
struct EveryStep <: Trigger
  interval :: Int64
end

"""
    AtEnd()

A callback's trigger: once, after a solve's last step.
"""
struct AtEnd <: Trigger end

# The callback interface:
#   checkCallback(cb, problem, grid, exec)  once, at init
#   initialize!(cb, integ)                  once, before the first step
#   afterStep!(cb, integ)                   after every step, in the order the callbacks are given
#   finalize!(cb, integ)                    after the last step of a solve and its final sync
checkCallback(cb, problem, grid, exec) = nothing
initialize!(cb, integ) = nothing
afterStep!(cb, integ)  = nothing
finalize!(cb, integ)   = nothing

"""
    Callback(trigger, action; sync = true)

Call `action(integ, n)` on `trigger`, `n` counting this callback's earlier
actions, so an output numbers its files by it. With `sync`, `V`, the halo and
the ghosts are brought up to date with `U` before the action; an action that
reads only the owned cells of `U` can pass `false`. The callbacks are given to
`init` and act in the order given, between steps.
"""
mutable struct Callback{T<:Trigger, A}
  const trigger :: T
  const action  :: A
  const sync    :: Bool
  next          :: Float64      # EveryTime: the time it acts at or after next
  count         :: Int64
end

Callback(trigger::Trigger, action; sync::Bool = true) =
  Callback(trigger, action, sync, NaN, 0)

function act!(cb::Callback, integ)
  cb.action(integ, cb.count)
  cb.count += 1
  return
end

function initialize!(cb::Callback{EveryTime}, integ)
  cb.next = integ.t + cb.trigger.interval
  act!(cb, integ)
  return
end

function afterStep!(cb::Callback{EveryTime}, integ)
  integ.t >= cb.next || return
  cb.sync && sync!(integ)
  act!(cb, integ)
  cb.next += cb.trigger.interval
  return
end

function afterStep!(cb::Callback{EveryStep}, integ)
  integ.step % cb.trigger.interval == 0 || return
  cb.sync && sync!(integ)
  act!(cb, integ)
  return
end

finalize!(cb::Callback{AtEnd}, integ) = act!(cb, integ)

"""
    Regrid(adaptation)

A callback that rebuilds an octree's mesh around the solution after every
`adaptation.interval`-th step of the run's count. It syncs first, so its
criterion reads `V` at the step's end whatever the callbacks before it did.
"""
struct Regrid{A<:Adaptation}
  adaptation :: A
end

function afterStep!(cb::Regrid, integ)
  integ.step % cb.adaptation.interval == 0 || return
  sync!(integ)
  regrid!(integ, cb.adaptation)
  return
end

"""
    Restart(dir; interval, shared = false)

A callback that writes a restart file to `dir` after every `interval`-th step,
and after a solve's last step, after any regrid, so the file holds the mesh the
next step uses. `shared` writes one file from every rank. It keeps a count, so
each run needs its own.
"""
mutable struct Restart
  const output :: RestartOutput
  lastStep     :: Int64
end

Restart(r::RestartOutput) = Restart(r, -1)
Restart(dirName::AbstractString; interval::Integer = 0, shared::Bool = false) =
  Restart(RestartOutput(dirName; interval = interval, shared = shared))

function restartNow!(cb::Restart, integ)
  writeRestart(integ, cb.output.dirName; shared = cb.output.shared)
  cb.lastStep = integ.step
  return
end

function afterStep!(cb::Restart, integ)
  restartDue(cb.output, integ.step) && restartNow!(cb, integ)
  return
end

function finalize!(cb::Restart, integ)
  integ.step == cb.lastStep || restartNow!(cb, integ)
  return
end

# ---------------------------------------------------------------- integrator

# A run: the problem, the marching scheme, the step control, the grid and the
# backend, the state they act on, the callbacks, and the clock. 't' is the
# state's time and 'step' the run's count, which a continuation carries on.
mutable struct Integrator{PR, MS, SC, G, EX, DS, CB, MT}
  const problem   :: PR
  const scheme    :: MS
  const control   :: SC
  const grid      :: G
  const exec      :: EX
  const data      :: DS      # U, V, the arena and the scheme's cache
  const callbacks :: CB      # a tuple, acting in order after every step
  t       :: Float64
  dt      :: Float64         # the last step's
  step    :: Int64
  started :: Bool            # whether the callbacks have been initialised
  # A stable step that depends on the mesh alone, and the mesh it was computed
  # for, so a regrid is what recomputes it.
  dtMesh   :: Union{Nothing, MT}
  dtStable :: Float64
end

Base.@constprop :aggressive @inline function Base.getproperty(integ::Integrator, s::Symbol)
  s === :U       && return getfield(integ, :data).U
  s === :V       && return getfield(integ, :data).V
  s === :physics && return getfield(integ, :problem).physics
  return getfield(integ, s)
end

"""
    init(problem, scheme, grid; ws, control, exec = SerialExec(), callbacks = (),
         t0 = 0.0, startStep = 0, checkHalo = true)

A run of `problem` under the marching `scheme` on `grid`, from the time `t0`,
returned as an integrator, which holds the state `integ.U` and `integ.V`, the
clock `integ.t`, `integ.dt` and `integ.step`, and `integ.grid`. The state is
built in the workspace `ws`'s storage and float type, the problem taken in that
type, and the scheme's cache built with them; `control` is the `StepControl`,
`exec` the backend, bound here to the grid, and `callbacks` act between steps.
Set `integ.U` and call `sync!(integ)` before the first step. `startStep`
continues an earlier run's step count. A pairing of the parts that cannot run
is refused here, by name.
"""
function init(problem::Problem, scheme::MarchingScheme, grid::Grid; ws::Workspace,
              control::StepControl, exec::ExecutionBackend = SerialExec(), callbacks = (),
              t0 = 0.0, startStep = 0, checkHalo = true)
  exec    = bindDevice(exec, grid)
  problem = withFloatType(eltype(ws.data), problem)
  # Checked on the host's tables, which a device's storage cannot be read from.
  checkProblem(problem, scheme)
  problem = withStorage(ws.data, problem)
  physics = problem.physics
  data    = BasicDataStruct(nVars(physics), nPrims(physics), grid.nCells,
                            init(scheme, problem, grid, exec); ws = ws)
  cbs     = Tuple(callbacks)
  checkGrid(problem, scheme, grid)
  checkBoundaries(grid, physics)
  checkHalo && checkGradientHalo(grid, problem, scheme)
  checkDeviceGrid(grid, exec)
  checkDeviceScheme(scheme, exec)
  foreach(cb -> checkCallback(cb, problem, grid, exec), cbs)
  return Integrator{typeof(problem), typeof(scheme), typeof(control), typeof(grid),
                    typeof(exec), typeof(data), typeof(cbs),
                    typeof(grid.mesh)}(problem, scheme, control, grid, exec, data, cbs,
                                       Float64(t0), 0.0, Int64(startStep), false, nothing,
                                       NaN)
end

# A run on a device binds its backend to its own grid, and that copy follows the
# grid's mesh by itself, through a regrid and its repartition alike, so what is
# left to refuse is a condition that reads the host's arrays. Checked at the
# top of a run rather than per call.
function checkDeviceGrid(grid, exec)
  runsOnDevice(exec) || return
  for (name, group) in grid.boundaryGroup
    bc  = group.boundaryCondition
    why = deviceRefusal(bc)
    why === nothing ||
      error("'", nameof(typeof(bc)), "' on :", name, " does not run on a device. ", why)
  end
  return
end

# A scheme whose linear solver is host code is refused on a device by name.
deviceRefusal(::MarchingScheme) = nothing

function checkDeviceScheme(scheme, exec)
  runsOnDevice(exec) || return
  why = deviceRefusal(scheme)
  why === nothing || error(nameof(typeof(scheme)), " does not run on a device: ", why)
  return
end

# A problem that cannot run on this grid is refused, saying why.
function checkGrid(problem, scheme, grid)
  why = gridRefusal(problem, scheme, grid)
  why === nothing ||
    error(nameof(typeof(problem.physics)), " cannot run on this grid: ", why)
  return
end

# A condition that cannot serve this physics on its group is refused by name.
# Every rank decides alike ('boundaryRefusal'), so this is not a collective.
function checkBoundaries(grid, physics)
  for (name, group) in grid.boundaryGroup
    bc  = group.boundaryCondition
    why = boundaryRefusal(bc, physics, grid, name)
    why === nothing ||
      error("'", nameof(typeof(bc)), "' on :", name, " cannot serve ",
            nameof(typeof(physics)), ": ", why)
  end
  return
end

"""
    sync!(integ)

Bring `V`, the halo and the ghosts up to date with `U` at the run's time:
derive the primitive variables, exchange the halo and apply the boundary
conditions. A driver ends its initial condition with it.
"""
sync!(integ::Integrator) =
  updateState!(integ.grid, integ.data.U, integ.data.V, integ.t,
               physicsAt(integ.problem.physics, integ.data.cache),
               integ.data.ws, integ.exec)

function start!(integ::Integrator)
  foreach(cb -> initialize!(cb, integ), integ.callbacks)
  integ.started = true
  return
end

"""
    step!(integ, tEnd = Inf)

Take one step: sync, the stable step bounded by `maxStep` and shortened by the
end policy to what remains of `tEnd`, the scheme, the check of the state's
bounds, the clock, and then the callbacks.
"""
function step!(integ::Integrator, tEnd::Real = Inf)
  integ.started || start!(integ)
  ws     = integ.data.ws
  wsMark = mark!(ws)

  sync!(integ)
  dt       = boundedStep(integ.control, stableTimeStep(integ.problem, integ))
  integ.dt = endStep(integ.control.endPolicy, dt, tEnd - integ.t)
  step!(integ.scheme, integ)
  checkStateBounds(integ.problem.physics, integ)

  integ.t    += integ.dt
  integ.step += 1
  release!(ws, wsMark)

  foreach(cb -> afterStep!(cb, integ), integ.callbacks)
  return
end

# How the integrator reaches a scheme. A marching scheme advances the state by
# one step of 'integ.dt', taken in the state's float type; the clock stays
# Float64. Its cache acts at the step's start, on the synced state, and at its
# end: the double flux freezes each cell's gas and restores the gas's energy. A
# scheme whose step is not a march implements this.
function step!(scheme::MarchingScheme, integ::Integrator)
  beginStep!(integ.data.cache, integ.problem, integ.grid, integ.U, integ.V, integ.data.ws, integ.exec)
  advance!(scheme, integ.data, integ.grid, integ.problem, integ.exec,
           convert(eltype(integ.U), integ.dt), integ.t)
  endStep!(integ.data.cache, integ.problem, integ.grid, integ.U, integ.data.ws, integ.exec)
  return
end

"""
    solve!(integ, tEnd)

Step until `tEnd`, sync, and return the time reached; call it again to go on.
"""
function solve!(integ::Integrator, tEnd::Real)
  # The arena starts empty: a run that raised leaves its marks for 'workspaceStat'
  # and nothing else.
  releaseAll!(integ.data.ws)
  integ.started || start!(integ)

  while integ.t < tEnd
    step!(integ, tEnd)
    stopsAfterOneStep(integ.control.endPolicy) && break
  end

  sync!(integ)
  foreach(cb -> finalize!(cb, integ), integ.callbacks)
  return integ.t
end

"""
    stableTimeStep(integ)

The step the next `step!` would take, before the end policy shortens it.
"""
function stableTimeStep(integ::Integrator)
  ws = integ.data.ws
  m  = mark!(ws)
  sync!(integ)
  dt = boundedStep(integ.control, stableTimeStep(integ.problem, integ))
  release!(ws, m)
  return dt
end

"""
    solverIterations(integ)

What the last step's linear solve cost in iterations: zero for a direct solve
and for a scheme that solves no system.
"""
solverIterations(integ::Integrator) = solverIterations(integ.data.cache)

# What a restart file records to check a continuation: the problem, the scheme,
# the float type of the state and the grid's dimension.
equationSignature(integ::Integrator) =
  equationSignature(integ.problem, integ.scheme, eltype(integ.data.ws.data), integ.grid.dim)

"""
    regrid!(integ, adaptation)

Rebuild an octree's mesh around the run's solution now, remap the state onto
it, and rebuild what the scheme keeps. It returns what it did, the same on
every rank: `changed`, `nCells` in the whole mesh, `nRefined`, `nCoarsened`,
`nBalance` added by the 2:1 balance, `nSweeps` and `nMoved`, the cells the
repartition sent. A regrid changes a cell by at most one level; both directions
are advisory, and the balance only refines.

Call it between solves, never from inside a callback's action, since it
resizes the arena; and hold no view of `integ.U` or `integ.V` across it, since
both arrays are replaced. A body is cut in again, so a uniform state survives
exactly and the mass moves by the change in fluid volume; only a criterion that
sees the body keeps its surface refined. It is a collective, and repartitions a
decomposed grid by an equal cut of the new Morton curve.
"""
regrid!(integ::Integrator, ad::Adaptation) =
  regrid!(integ.data, integ.grid, integ, ad; time = integ.t)

"""
    surfaceLoads(integ, name)

The force a named surface feels from the flow and the heat it takes in,
`(force, heat)`, per unit span in 2D, summed over its faces and across ranks:
the pressure, and with a transport model the viscous stress and the heat flux,
the heat positive into the surface. A moving wall's work on the flow is not
counted as heat. For incompressible flow the force is the pressure and viscous
stress, the hydrostatic part added back under buoyancy. It is a collective.
"""
surfaceLoads(integ::Integrator, name::Symbol) =
  surfaceLoads(integ.problem, integ.grid, integ.data.U, integ.data.V, integ.t,
               integ.data.ws, integ.exec, name)

"""
    eddyViscosity(integ)

The dynamic eddy viscosity of the run's subgrid model in every owned cell, in
Pa s: a host vector over the grid's cells, for an output's list, zero in a halo
or ghost cell. It is `evaluateField(integ, EddyViscosityField())`, which syncs
the run first. A run without a subgrid model refuses it.
"""
eddyViscosity(integ::Integrator) = evaluateField(integ, EddyViscosityField())

"""
    dynamicCoefficient(integ)

The coefficient `C = Cs^2` a `DynamicSmagorinsky` model gives every owned cell
from the state as it stands, before it is clipped to `[0, CsMax^2]`, so that
where and how far the clipping acts can be read: a host vector over the grid's
cells, zero in a halo or ghost cell. Under `DynamicKEquation` a matrix of two
columns, `Ck` and `Ce`, before they are bounded. A run whose model is not
dynamic refuses it.
"""
dynamicCoefficient(integ::Integrator) =
  dynamicCoefficientField(integ.problem, integ.grid, integ.data.U, integ.data.V, integ.data.ws,
                          integ.exec)

# The run's problem with the current cache-dependent physics (such as a low-Mach
# run's current thermodynamic pressure).
@inline problemAt(integ::Integrator) =
  Problem(physicsAt(integ.problem.physics, integ.data.cache), integ.problem.space)

# The run's problem, once each of 'fields' is checked against it and the run is
# synced if any of them needs a synced state: what every evaluation for a
# driver does first.
function prepareFields!(integ::Integrator, fields)
  prob     = problemAt(integ)
  needSync = false
  for f in fields
    checkField(f, prob)
    fieldNeeds(f) isa NeedsSyncedState && (needSync = true)
  end
  needSync && sync!(integ)
  return prob
end

"""
    evaluateField(integ, field)

Evaluate `field` on `integ`'s execution backend and return its values on the
host: a vector of length `integ.grid.nCells` for a scalar field or a matrix
`(nCells, width)` for a multi-component field, zero outside owned cells.
Pointwise fields read only each owned cell's `U` and derive primitives from it
without syncing; fields that read neighbours (such as `EddyViscosityField()`)
sync the run first. Refuses any field the run's physics cannot evaluate, by
name.
"""
function evaluateField(integ::Integrator, f::Field)
  prob = prepareFields!(integ, (f,))
  w    = fieldWidth(f, prob, integ.grid.dim)
  ws   = integ.data.ws
  m    = mark!(ws)
  buf  = alloc!(ws, integ.grid.nCells, w)
  evaluateField!(buf, 1, f, prob, integ.grid, integ.data.U, integ.data.V, ws, integ.exec)
  out  = w == 1 ? vec(Array(buf)) : Array(buf)
  release!(ws, m)
  return out
end

# An entry of an output's list: a field under its own name, or 'name => field'
# under the name given.
outputEntry(f::Field) = (nothing, f)
outputEntry(p::Pair{<:AbstractString,<:Field}) = (String(p.first), p.second)

function outputVTK(integ::Integrator, time, dirName, fields;
                   encoding = :binary, precision = :double, collection = nothing,
                   timestep = time, decimate = nothing, single = nothing)
  grid    = integ.grid
  dim     = grid.dim
  entries = [outputEntry(e) for e in fields]
  fs      = Field[f for (_, f) in entries]
  prob    = prepareFields!(integ, fs)
  total   = sum((fieldWidth(f, prob, dim) for f in fs); init = 0)

  scalarList = Any[]
  vectorList = Any[]
  if total > 0
    ws  = integ.data.ws
    m   = mark!(ws)
    buf = alloc!(ws, grid.nCells, total)
    evaluateFields!(buf, fs, prob, grid, integ.data.U, integ.data.V, ws, integ.exec)
    host = Array(buf)                 # one copy to the host for every field
    release!(ws, m)

    col = 1
    for (given, f) in entries
      w    = fieldWidth(f, prob, dim)
      name = given === nothing ? fieldName(f) : given
      if fieldIsVector(f, prob, dim)
        push!(vectorList, (var = view(host, :, col : col + w - 1), name = name))
      elseif w == 1
        push!(scalarList, (var = view(host, :, col), name = name))
      else
        names = given === nothing ? fieldComponentNames(f, prob, dim) :
                                    [string(given, "_", k) for k = 1 : w]
        for k = 1 : w
          push!(scalarList, (var = view(host, :, col + k - 1), name = names[k]))
        end
      end
      col += w
    end
  end

  return outputVTK(grid, time, dirName, scalarList, vectorList;
                   encoding = encoding, precision = precision, collection = collection,
                   timestep = timestep, decimate = decimate, single = single)
end

"""
    writeRestart(integ, dir; shared = false)

Write the run's state at its time and step to `dir`: `restart<step>.obq`, or
from a decomposed run one piece a rank, `restart<step>_<rank>.obq`, which any
rank count reads back. `shared = true` writes one file from every rank, the
one-rank run's byte for byte, as a collective. The file holds the owned cells'
state keyed by their identities, the clock, and what a scheme keeps between
steps, and records the problem, the mesh and any body to check a continuation.
"""
writeRestart(integ::Integrator, dirName::AbstractString; shared::Bool = false) =
  writeRestart(integ.data, integ.grid, integ, dirName, integ.t, integ.step;
               shared = shared)

"""
    readRestart!(integ, dir, step; checkEquation = true)
    readRestart!(integ, path; checkEquation = true)
    readRestart!(integ, paths; checkEquation = true)

Fill the run's state from a restart, sync, and set its time and step, so it
continues as the interrupted run would have, bit for bit, on any rank count:
cells are matched by their identities. A scheme's kept state is restored with
it. A continuation that does not match the file's dimension, grid, variables,
float type, equation, mesh or body is refused, naming what differs.
`checkEquation = false` skips the equation's check and prints both, for
starting a newer solver from older data. It is a collective.
"""
readRestart!(integ::Integrator, dirName::AbstractString, step::Integer;
             checkEquation::Bool = true) =
  readRestart!(integ, restartPieces(dirName, step); checkEquation = checkEquation)
readRestart!(integ::Integrator, path::AbstractString; checkEquation::Bool = true) =
  readRestart!(integ, String[path]; checkEquation = checkEquation)

function readRestart!(integ::Integrator, paths::AbstractVector{<:AbstractString};
                      checkEquation::Bool = true)
  r = readRestart!(integ.data, integ.grid, integ, paths; checkEquation = checkEquation)
  integ.t    = r.time
  integ.step = r.step
  return r
end
