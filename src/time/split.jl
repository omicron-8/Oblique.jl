# A marching scheme around a marching scheme: the reaction split from the
# rest of the step (Strang 1968). Half a step of the reaction cell by cell,
# each cell a constant-volume adiabatic reactor integrated by a stiff method,
# the inner scheme's step on the problem without its reaction, then the other
# half. A cell's density and energy are fixed through its halves, so the
# energy is conserved exactly whatever the integrator does, and each cell's
# integration writes that cell alone, so threads, ranks and a device need
# nothing of their own. Each cell's last substep is the scheme's state, which
# starts its next half at the chemistry's scale where the last one found it.

"""
    Strang(inner; integrator = Rodas5P(), sharing = ShareCells())

Strang's splitting [Strang1968](@cite) of the reaction from the rest: half a
step of the reaction, each cell integrated as a constant-volume adiabatic
reactor by the stiff `integrator`, the `inner` explicit scheme's step of the
problem without its reaction, and the other half. Second order in time, and
the chemistry imposes no limit on the step. Each cell's last substep is kept
between steps, written by a restart and started afresh by a regrid. The
problem's source is `Kinetics`, or none, when it is the inner scheme bit for
bit.

On a decomposed grid the ranks share each half's cells by `sharing`: under
[`ShareCells`](@ref) the ranks whose cells took the most substeps in the same
half a step before send some to the ranks whose cells took the fewest, which
integrate them; under [`KeepCells`](@ref) each rank integrates its own. Either
gives the same answer.
"""
struct Strang{S<:ExplicitMarchingScheme,I<:StiffMethod,C<:CellSharing} <: ExplicitMarchingScheme
  inner      :: S
  integrator :: I
  sharing    :: C
end

Strang(inner::ExplicitMarchingScheme; integrator::StiffMethod = Rodas5P(), sharing::CellSharing = ShareCells()) =
  Strang(inner, integrator, sharing)

# How the ranks share the cells changes no answer, so a restart's signature
# leaves it out, as it leaves out the backend.
stableName(s::Strang) = parametrisedName(typeof(s), (typeof(s.inner), typeof(s.integrator)))

# The problem the inner scheme steps: the physics with no reaction, a subgrid
# model's source and bound staying in its stages.
withoutReaction(problem::Problem) = Problem(withoutSource(problem.physics), problem.space)
withoutSource(physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ} =
  NavierStokes{D,NS,NZ}(physics.thermo, NoSource(), physics.transport)

# The split step's cache: the inner scheme's own, each cell's last substep,
# zero where a cell has none yet, and whether a step has made them; and the
# substeps each cell took in each half of the last step, by which the ranks
# share the half to come.
mutable struct StrangCache{C,V}
  inner      :: C
  substep    :: V
  firstCost  :: V
  secondCost :: V
  stepped    :: Bool
end

function init(scheme::Strang, problem, grid, exec)
  checkTolerance(scheme.integrator, thermoFloat(problem.physics.thermo))
  inner = init(scheme.inner, withoutReaction(problem), grid, exec)
  cells() = deviceStore(exec, zeros(thermoFloat(problem.physics.thermo), grid.nCells))
  return StrangCache(inner, cells(), cells(), cells(), false)
end

innerCache(cache::StrangCache) = innerCache(cache.inner)
solverIterations(cache::StrangCache) = solverIterations(cache.inner)

# The scheme's halo, its gradients and what it refuses are its inner
# scheme's, on the problem without its reaction, whose space and transport are
# the problem's.
@inline haloDepth(scheme::Strang, reconstruction, gradient) = haloDepth(scheme.inner, reconstruction, gradient)
@inline computesGradient(scheme::Strang) = computesGradient(scheme.inner)
firstOrderStages(scheme::Strang) = firstOrderStages(scheme.inner)
deviceRefusal(scheme::Strang) = deviceRefusal(scheme.inner)
splitsSource(::Strang) = true

checkProblem(problem::Problem{<:Any,<:FiniteVolume}, scheme::Strang) = checkSplit(problem, scheme)
checkProblem(problem::Problem{<:Any,<:PointValueFD}, scheme::Strang) = checkSplit(problem, scheme)

function checkSplit(problem, scheme)
  checkProblem(withoutReaction(problem), scheme.inner)
  source = physicsSource(problem.physics)
  source isa Union{NoSource,Kinetics} ||
    error("Strang integrates a mechanism's kinetics cell by cell; ", stableName(source),
          " stays in the stages of an explicit scheme.")
  return nothing
end

# Each cell's reaction over 'dt', its last substep kept and its substeps
# counted in 'cost', the half's own.
reactHalf!(::NoSource, scheme, cache, physics, integ, dt, cost) = nothing

function reactHalf!(::Kinetics, scheme, cache, physics, integ, dt, cost)
  grid, data = integ.grid, integ.data
  cache.stepped = true
  fail = reactCells!(scheme.integrator, physics, data.U, data.V, dt, cache.substep, grid, data.ws,
                     integ.exec; cost = cost, sharing = scheme.sharing)
  checkFailure(grid, fail, "the reaction's integration")
  return
end

function step!(scheme::Strang, integ::Integrator)
  data, grid, exec = integ.data, integ.grid, integ.exec
  cache   = data.cache
  physics = integ.problem.physics
  inner   = withoutReaction(integ.problem)
  dt      = convert(eltype(data.U), integ.dt)
  half    = dt / 2
  # The cells' substeps are the mesh's: a mesh of other cells starts them afresh.
  length(cache.substep) == grid.nCells || freshCells!(cache, grid, exec)
  reactHalf!(physicsSource(physics), scheme, cache, physics, integ, half, cache.firstCost)
  updateState!(grid, data.U, data.V, integ.t, physics, data.ws, exec)
  innerData = (U = data.U, V = data.V, ws = data.ws, cache = cache.inner)
  beginStep!(cache.inner, inner, grid, data.U, data.V, data.ws, exec)
  advance!(scheme.inner, innerData, grid, inner, exec, dt, integ.t)
  endStep!(cache.inner, inner, grid, data.U, data.ws, exec)
  updateState!(grid, data.U, data.V, integ.t + integ.dt, physics, data.ws, exec)
  reactHalf!(physicsSource(physics), scheme, cache, physics, integ, half, cache.secondCost)
  return
end

# The substeps through a restart and a regrid: a restart writes each owned
# cell's, a regrid starts every cell afresh.
keepsState(::StrangCache) = true
schemeState(cache::StrangCache, grid) =
  cache.stepped ? SchemeState(cells = (substep = cache.substep,)) : SchemeState()

function restoreSchemeState!(cache::StrangCache, grid, exec, state::SchemeState)
  haskey(state.cells, :substep) || return
  cache.substep = restoredArray(cache.substep, vec(state.cells.substep), exec)
  cache.stepped = true
  return
end

function freshCells!(cache::StrangCache, grid, exec)
  cells() = deviceStore(exec, zeros(eltype(cache.substep), grid.nCells))
  cache.substep, cache.firstCost, cache.secondCost = cells(), cells(), cells()
  return
end

function remapSchemeState!(cache::StrangCache, data, grid, run)
  freshCells!(cache, grid, run.exec)
  cache.stepped = false
  remapSchemeState!(cache.inner, data, grid, run)
  return
end
