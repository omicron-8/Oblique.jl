# A subgrid model's eddy viscosity as a field: the filter width of each cell,
# the cells' values from their velocity gradients, and the faces' values.

"""
    NoSubgrid()

No subgrid model: every scale the mesh holds is the solution's. The default of
a transport model's `subgrid`.
"""
struct NoSubgrid <: SubgridModel end

withFloatType(::Type{T}, m::NoSubgrid) where {T} = m

# The subgrid model a transport model carries.
subgridModel(model::TransportModel) = NoSubgrid()

# What a subgrid model states: its kinematic eddy viscosity from the velocity
# gradient, a 3 x 3 'SmallMat' with du_i/dx_j in row i, and the filter width;
# and how it measures the filter width. A transport model that carries one
# states the dynamic eddy viscosity of a cell from the cell's state and the
# gradients it reads, and the velocity gradient among those gradients; a
# physics states the density and the velocity a dynamic model filters.
function eddyViscosity end
function filterStrategy end
function dynamicEddyViscosity end
function subgridVelocityGradient end
function subgridDensity end
function subgridVelocity end

# The cells whose velocity gradient a subgrid model reads to give every owned
# cell its eddy viscosity: the owned cells for a pointwise model.
subgridGradientCells(::SubgridModel, hostGrid, exec) = ownedMask(hostGrid, exec)

# What the step's viscous limit, at the step's start, leaves in the scheme's
# cache for its stages: nothing for a pointwise model, whose explicit scheme
# keeps no cache.
refreshStepState!(cache, sgs::SubgridModel, model, physics, hostGrid, U, G, ws, exec) = nothing
stepCoefficientCache(::SubgridModel, grid, exec) = NoCache()

# The scalars a subgrid model carries of its own, the block of the state after
# the passive scalars, what it adds to a stage's source and how it bounds its
# scalars: none, nothing and no bound for an algebraic model.
nModelScalars(::SubgridModel) = 0
modelSource(::SubgridModel) = NoSource()
modelConstraint!(::SubgridModel, physics, U, mask, exec) = SolverFailure()

# Whether the flow diffuses a model's own scalars and a no-slip wall holds them
# at zero, as for the subgrid energy; averages carried along the pathlines are
# neither diffused nor held, a wall taking their cell's values.
diffusesModelScalars(::SubgridModel) = true
wallHoldsModelScalars(::SubgridModel) = true

# The subgrid kinetic energy in a primitive state, and the column of the
# conserved state that holds it, which a physics whose model carries it states.
function subgridEnergy end
function subgridEnergyColumn end

# The column of the state that holds a subgrid model's i-th scalar: times the
# density in a compressible state.
function modelScalarColumn end

# What an explicit scheme keeps under a dynamic model: the coefficients of the
# latest step's start in every owned cell, which that step's viscous limit
# computes and each of its stages reads, so the procedure runs once a step. They
# are a function of the state at the step's start, and a restart writes nothing
# of them. A regrid leaves them the old mesh's length until the next limit.
mutable struct StepCoefficient{V}
  coefficient :: V
end

solverIterations(::StepCoefficient) = 0

# What a stage's transport term took that a subgrid model's source reads in the
# same stage: the grid, the cells where the gradients are, the cell gradients
# of the transport model's variables, '(cell, variable, direction)', the cells'
# dynamic eddy viscosity, and a dynamic model's coefficients, or nothing. Arena
# arrays, held by host code.
struct StressFields{GR,C,G,E,K}
  grid         :: GR
  cells        :: C
  gradients    :: G
  eddy         :: E
  coefficients :: K
end

# A stage's coefficients, which its eddy viscosity and its source both read,
# computed once: nothing where the model's are constants, or where the eddy
# viscosity alone reads them. The scheme's cache, or one holding them, is what
# the eddy viscosity is then handed.
stageCoefficients(sgs::SubgridModel, model, physics, hostGrid, U, G, ws, exec, cache) = nothing
coefficientCache(::Nothing, cache) = cache
coefficientCache(C, cache) = StepCoefficient(C)

# The filter width of a cell, the length below which a subgrid model stands for
# the flow.
abstract type FilterWidth end

"""
    CubeRootVolume()

The filter width as the cube root of the cell's volume [Deardorff1970](@cite),
its square root in 2D: the default. A cut cell takes its uncut volume.
"""
struct CubeRootVolume <: FilterWidth end

"""
    MaxSpacing()

The filter width as the cell's largest spacing, the greatest distance to a
neighbour across one of its faces, for cells much longer than wide, where the
cube root of the volume is shorter than what the long side resolves.
"""
struct MaxSpacing <: FilterWidth end

@inline filterWidth(::CubeRootVolume, grid::GridOrView{1}, c) = cellVolumeUncut(grid, c)
@inline filterWidth(::CubeRootVolume, grid::GridOrView{2}, c) = sqrt(cellVolumeUncut(grid, c))
@inline filterWidth(::CubeRootVolume, grid::GridOrView{3}, c) = cbrt(cellVolumeUncut(grid, c))

@inline function filterWidth(::MaxSpacing, grid, c)
  h = 0.0
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    isWallFace(grid, f) || (h = max(h, faceDistance(grid, f)))
  end
  return h
end

# The velocity gradient as the 3 x 3 tensor a subgrid model reads, from the
# gradients of the D velocity components: a flow in fewer dimensions does not
# vary along the others.
@inline function velocityGradientTensor(gradU::NTuple{D,SmallVec{D,T}}) where {D,T}
  rows = ntuple(i -> SmallVec(j -> i <= D && j <= D ? gradU[min(i, D)][min(j, D)] : zero(T),
                              Val(3)), Val(3))
  return SmallMat{3,T}(rows)
end

# Twice the strain rate's contraction with itself, 2 S:S.
@inline function strainRateSquared(g::SmallMat{3,T}) where {T}
  ss = zero(T)
  for i = 1 : 3, j = 1 : 3
    s   = (g[i,j] + g[j,i]) / 2
    ss += s * s
  end
  return 2 * ss
end

# The dynamic eddy viscosity of the cells of 'cells', from the transport term's
# cell gradients 'G', '(cell, variable, direction)'; zero elsewhere. Without a
# subgrid model there is no field. 'cache' is the scheme's, which a model that
# keeps what the step's start gives its stages reads.
eddyViscosity!(::NoSubgrid, model, physics, hostGrid::Grid, U, V, G, cells, ws, exec,
               cache = NoCache()) = nothing

function eddyViscosity!(sgs::SubgridModel, model, physics, hostGrid::Grid{D}, U, V, G, cells, ws,
                        exec, cache = NoCache()) where {D}
  nc     = hostGrid.nCells
  NG     = Val(nTransportGradients(model, physics))
  grid   = gridView(hostGrid, exec)
  filter = filterStrategy(sgs)
  E      = alloc!(ws, nc)
  forEachCell(exec, 1:nc) do c
    E[c] = zero(eltype(E))
    cells[c] || return
    grads = ntuple(k -> SmallVec(d -> G[c,k,d], Val(D)), NG)
    delta = convert(eltype(E), filterWidth(filter, grid, c))
    E[c]  = dynamicEddyViscosity(model, physics, loadState(U, c, physics),
                                 loadPrimitives(V, c, physics), grads, delta)
  end
  return E
end

# Whether a condition's faces carry no eddy viscosity: a wall the flow sticks
# to, whose shear is the molecular one.
resolvesWallShear(bd::BoundaryCondition) = false

# The eddy viscosity at every computed face: the mean of the two cells', the
# cells whose gradients stand for the two sides ('gradientCell'), the one that
# has a value at a condition's face, and zero on a wall the flow sticks to.
faceEddyViscosity!(::Nothing, hostGrid::Grid, ws, exec) = nothing

function faceEddyViscosity!(E, hostGrid::Grid, ws, exec)
  grid = gridView(hostGrid, exec)
  nf   = nComputedFaces(hostGrid)
  E_f  = alloc!(ws, nf)
  forEachCell(exec, 1:nf) do f
    gL, gR = gradientCell(grid, LCell(grid, f)), gradientCell(grid, RCell(grid, f))
    E_f[f] = gL > 0 && gR > 0 ? (E[gL] + E[gR]) / 2 :
             gL > 0           ? E[gL] :
             gR > 0           ? E[gR] : zero(eltype(E_f))
  end
  for group = values(hostGrid.boundaryGroup)
    resolvesWallShear(group.boundaryCondition) || continue
    bfaces = boundaryArrays(hostGrid, group, exec).bface
    forEachCell(exec, eachindex(bfaces)) do ib
      f = bfaces[ib]
      f <= nf || return
      E_f[f] = zero(eltype(E_f))
    end
  end
  return E_f
end

# One entry of an eddy viscosity field, or nothing where there is no field.
@inline eddyAt(::Nothing, i) = nothing
@inline eddyAt(E, i) = E[i]

# What carries a problem's subgrid model, its transport model, and the cell
# gradients that model reads at 'cells', as a stage takes them.
stressModel(problem) = transportModel(problem.physics)

function stressGradients!(problem, hostGrid::Grid, U, V, cells, ws, exec)
  _, G = transportGradients!(stressModel(problem), problem, hostGrid, V, cells, ws, exec)
  return G
end

subgridHint(problem) = "give its transport model one, as in NewtonianFluid(...; subgrid = Smagorinsky())"

# The dynamic eddy viscosity of every owned cell from the state as it stands, a
# host vector, zero elsewhere.
function eddyViscosityField(problem, hostGrid::Grid, U, V, ws, exec)
  model = stressModel(problem)
  sgs   = subgridModel(model)
  sgs isa NoSubgrid &&
    error("eddyViscosity: the run's physics carries no subgrid model; ", subgridHint(problem), ".")
  m     = mark!(ws)
  owned = ownedMask(hostGrid, exec)
  G     = stressGradients!(problem, hostGrid, U, V, subgridGradientCells(sgs, hostGrid, exec), ws, exec)
  E     = Array(eddyViscosity!(sgs, model, problem.physics, hostGrid, U, V, G, owned, ws, exec))
  release!(ws, m)
  return onlyOwned!(E, hostGrid)
end

# A host array over the cells with every cell's row but the owned ones' zero.
function onlyOwned!(E, hostGrid::Grid)
  for c = 1 : hostGrid.nCells
    isOwned(hostGrid, c) || (E[c, :] .= zero(eltype(E)))
  end
  return E
end
