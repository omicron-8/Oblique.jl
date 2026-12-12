# The interface between a physics, its spatial discretisation and a marching
# scheme: what each must state, and the per-row code they share.

"""
    haloDepth(problem, scheme)

The layers of halo a decomposed grid needs for `problem` under `scheme`: how
far around an owned cell a step reads. Build a decomposed or periodic grid
with it. It has no default, since a halo too shallow raises no error but puts a
seam in the solution; `init` refuses one.
"""
haloDepth(scheme::MarchingScheme, reconstruction, gradient) =
  error("haloDepth is not defined for ", typeof(scheme), ". A marching scheme ",
        "must declare how many layers of neighbour cells it reads around an ",
        "owned cell, or it cannot be run decomposed.")

# Whether the scheme builds a cell gradient. There is no default because this
# determines whether a gradient exchange is required.
computesGradient(scheme::MarchingScheme) =
  error("computesGradient is not defined for ", typeof(scheme), ". A marching ",
        "scheme must declare whether it builds a cell gradient, or the halo ",
        "cannot be checked against what it reads.")

# What a marching scheme keeps between steps, built once for a run from the
# scheme, the problem, the grid and the backend: a scheme with nothing to keep
# answers NoCache(). Temporaries that live within one step come from the
# Workspace arena instead. There is no default, so a scheme says which it is.
init(scheme::MarchingScheme, problem, grid, exec) =
  error("init is not defined for ", typeof(scheme), ". A marching scheme must ",
        "say what it keeps between steps, or NoCache() if it keeps nothing.")

"""
    Problem(physics, space)

What is solved: the physics and its discretisation in space. It is immutable
and holds no state, storage, backend or step, so one problem serves several
runs. `init` checks that the two fit, and that the scheme and grid fit them.
"""
struct Problem{P,S}
  physics :: P
  space   :: S
end
launchConverted!(Problem)

# The problem in the float type of a run's state, which is the workspace's:
# 'init' converts it, so a driver writes its numbers once and a run computes in
# one type. A part with no float of its own is returned as it is, and so is one
# read like the mesh, which is Float64 and is converted where it meets the state.
withFloatType(::Type{T}, problem::Problem) where {T} =
  Problem(withFloatType(T, problem.physics), withFloatType(T, problem.space))
withFloatType(::Type, part) = part

# The problem with any table it holds in the storage of 'like', the
# workspace's, so a device run reads a device copy; 'init' places it so.
withStorage(like, problem::Problem) = Problem(withStorage(like, problem.physics), problem.space)
withStorage(like, part) = part

# The physics as the scheme's cache currently sees it: unchanged for most
# physics, or with the current thermodynamic pressure for low-Mach flow.
@inline physicsAt(physics, cache) = physics

# A reconstructed face state as the physics takes it before its flux, its
# primitives formed from it: as it is by default.
@inline faceState(physics, u) = u

# What a restart file records to check that a continuation runs the same
# equation: the variable layout, the float type and every strategy that selects
# behaviour, by name. The execution backend is left out, since no backend changes
# the answer, and so are the module prefixes, which say where a type is defined
# and not what it does. Each physics defines it for its discretisation.
equationSignature(problem, scheme, T, dim) =
  error("equationSignature is not defined for ", typeof(problem), ". A problem must ",
        "name what it computes, or a restart file cannot check a continuation.")

# A strategy's name: its type's name and parameters, recursively, with no module.
stableName(x) = stableTypeName(typeof(x))

stableTypeName(T::DataType) = parametrisedName(T, T.parameters)

# A type's name with the given parameters, each named recursively.
function parametrisedName(T::DataType, parameters)
  isempty(parameters) && return string(nameof(T))
  params = [p isa DataType ? stableTypeName(p) : string(p) for p in parameters]
  return string(nameof(T), "{", join(params, ","), "}")
end

# Optional state-bounds hook. Return a SolverFailure so the caller can check it
# collectively after visiting every cell.
constrainU!(physics, U, mask, exec) = SolverFailure()

# Whether a reconstructed face state may be used, or is replaced by its cell's.
# A physics without bounds accepts every state.
admissibleState(physics, u) = true

# How a reconstruction reads a physics' states: component by component,
# or projected on the characteristic variables at each face. A physics that
# states the eigenvectors of its flux Jacobian along the face frame's first axis
# answers 'Characteristic()' to 'characteristicProjection': 'characteristicBasis'
# at a state and its primitives, and 'toCharacteristic' and 'fromCharacteristic',
# its left and right eigenvectors applied to a vector. The default is the
# identity, so a physics that states none reconstructs component by component.
abstract type StateProjection end

"""
    ComponentWise()

A reconstruction of each variable on its own: the default `projection` of the
WENO reconstructions.
"""
struct ComponentWise  <: StateProjection end

"""
    Characteristic()

A reconstruction of the characteristic variables at each face, the conserved
variables projected on the eigenvectors of the face's mean state, each
correction taken back to the conserved variables. It removes the oscillations a
component-wise reconstruction leaves at a contact and behind a shock. A physics
that states no eigenvectors is reconstructed component by component.
"""
struct Characteristic <: StateProjection end

characteristicProjection(physics) = ComponentWise()
function characteristicBasis end
function toCharacteristic end
function fromCharacteristic end

# The two quantities a positivity-preserving limiter keeps positive, the first
# linear in the conserved state and the second concave in it where the first is
# positive, as compressible flow's density and pressure are. A physics that
# states them says so.
positivityStated(physics) = false
function boundedDensity end
function boundedPressure end

# Further quantities linear in the state that the limiter keeps non-negative,
# a mixture's partial densities, or nothing.
boundedPartials(physics, u) = nothing

# Groups of columns of 'U' a regrid's prolongation limits by one factor, the
# smallest of theirs, so a linear relation among them holds through it: a
# mixture's density and its species' partial densities, which sum to it. None
# by default.
limitedTogether(physics) = ()

# The columns of 'V' holding a physics' velocity, which a hybrid's sensor
# differentiates. A physics that has one says so.
velocityStated(physics) = false
function velocityColumns end

"""
    NoSource()

No source term: a physics's default `source`.
"""
struct NoSource <: SourceModel end

# A source adds its part of a stage's source to 'S', which the caller has
# zeroed ('addSource!'), so a physics' source is a list of members, each adding
# its own, and one member alone gives what it gave alone. 'stage' is what the
# stage's transport term took, which a subgrid model's source reads
# ('StressFields'), or nothing.
function addSource! end
addSource!(::NoSource, physics, U, V, S, mask, exec, stage) = nothing

# One source alone, written over 'S'.
function sourceTerm!(source::SourceModel, physics, U, V, S, mask, exec, stage = nothing)
  fill!(S, zero(eltype(S)))
  addSource!(source, physics, U, V, S, mask, exec, stage)
  return
end

"""
    Inviscid()

No transport model: the Euler equations. `Euler` builds `NavierStokes` with it.
"""
struct Inviscid <: TransportModel end

transportModel(physics) = Inviscid()

# Whether a marching scheme can run a problem, checked once when a run is built.
checkProblem(problem, scheme) = nothing

# Why a problem cannot run on a grid, or nothing, checked once when a run is
# built. It is decided from what every rank's piece holds alike, so the check is
# not a collective. A space may refuse a grid too ('spaceRefusal').
gridRefusal(problem, scheme, grid) = spaceRefusal(problem.space, grid)
spaceRefusal(space, grid) = nothing

# A flow in a duct with a cross-section feels the pressure on the duct's wall,
# which the gather takes from the physics ('ductWallFlux').
function gridRefusal(problem::Problem, scheme, grid::UnstructGrid{1})
  why = ductSection(grid) === nothing ? nothing : ductRefusal(problem.physics)
  return why === nothing ? spaceRefusal(problem.space, grid) : why
end

# Why a physics cannot flow in a duct with a cross-section, or nothing. One that
# states the flux on the duct's wall says it can.
ductRefusal(physics) =
  string("a flow in a duct with a cross-section feels the pressure on the duct's wall, ",
         "and ", nameof(typeof(physics)), " states no 'ductWallFlux'; compressible flow ",
         "does, and diffusion, to which the wall is adiabatic, needs none.")

# Whether a transport model can act on a physics, checked with the problem.
checkTransport(model, physics) = nothing

# Whether a source can act on a physics, checked with the problem; the
# physics' own source, none for one that states none.
checkSource(source, physics) = nothing
physicsSource(physics) = NoSource()

# A source's limit on the step, joined with the step 'dt' the space's limits
# give; none by default.
sourceLimit(physics, dt, problem, integ) = dt

# A physics has a source term only if it gives the term storage: 'sourceArray'
# is 'nothing' by default, and then the term is skipped. One that overrides it
# states its members ('sourceMembers'), its own 'SourceModel' in
# 'physics.source' and what its models add, and a stage's source is their sum
# ('stageSource!', with what the stage's transport term took).
sourceArray(physics, ws, n) = nothing
sourceMembers(physics) = (physics.source,)
sourceTerm!(physics, U, V, S, mask, exec) = stageSource!(physics, U, V, S, mask, exec, nothing)
stageSource!(physics, U, V, ::Nothing, mask, exec, stage) = nothing

function stageSource!(physics, U, V, S, mask, exec, stage)
  fill!(S, zero(eltype(S)))
  addSources!(sourceMembers(physics), physics, U, V, S, mask, exec, stage)
  return
end

@inline addSources!(::Tuple{}, physics, U, V, S, mask, exec, stage) = nothing
@inline function addSources!(members::Tuple, physics, U, V, S, mask, exec, stage)
  addSource!(first(members), physics, U, V, S, mask, exec, stage)
  addSources!(Base.tail(members), physics, U, V, S, mask, exec, stage)
  return
end

# What a physics states, declared where the discretisation calls it and
# implemented with the physics. A physics that misses one fails as a
# 'MethodError' naming it.
function nVars end              # the length of a cell's conserved vector
function nPrims end             # ...and of its primitive vector
function primitives end         # the primitive vector from the conserved one
function numericalFlux end      # the flux through a face, for a flux scheme
function physicalFlux end       # one state's flux along the face frame's first axis, or along n
function waveSpeeds end         # ...and the smallest and largest eigenvalue of its Jacobian there
function toFaceFrame end        # a state's components in a face's frame
function fromFaceFrame end      # ...and back
function vectorRanges end       # the state's vector-valued blocks, which a reflection turns
function ghostState end         # a 'GhostStateCondition''s ghost in the boundary's frame
function characteristicGhost end # ...and a 'CharacteristicCondition''s, from its waves
function boundaryFlux end       # the flux a condition imposes on its faces
function ductWallFlux end       # the flux through a duct's wall, in a face's frame
function faceStateOrCell end    # a reconstructed face state if usable, else the cell's
function usableFaceState end    # ...and whether it is usable
function conservedState end     # ...and the conserved state of a usable one
function thermalDiffusivity end # a diffusion model's diffusivity
function nTransportGradients end # how many of V's columns a transport model differentiates
function transportColumn end    # ...and which, by number
function transportFaceFlux end  # what a transport model adds to a face's flux
function transportGradientFlux end # ...and the part of it linear in the gradients
function transportDiffusivity end # ...and the largest diffusivity it has in a cell
function cellCoefficients end   # ...and the coefficients it takes from each cell, if it states any

# How many coefficients a transport model takes from each cell's state, which a
# face takes as its two cells' mean: none by default, the model forming what it
# needs at the face. A model writes them into row c of the stage's field from
# column at + 1, by default its pointwise answer, and bounds the step from
# them, by default from the state where it takes none.
nCoefficients(model, physics) = 0

@inline function cellCoefficients!(P, c, at, model, physics, u, v)
  p = cellCoefficients(model, physics, u, v)
  for k = 1 : length(p)
    P[c, at + k] = p[k]
  end
  return
end

@inline transportDiffusivity(model, physics, u, v, mut, ::Nothing) =
  transportDiffusivity(model, physics, u, v, mut)

# The velocity a condition imposes on its faces' flux, a wall's or an inflow's,
# or nothing where the flux through them is the solution's.
imposedVelocity(bd::BoundaryCondition, physics) = nothing

# Whether a scheme's cache keeps state between steps that 'U' does not
# determine. A restart carries the state the cache states, and a regrid, which
# remaps 'U' alone, asks the cache to rebuild it ('remapSchemeState!').
keepsState(cache) = false

# Such a cache's state as a restart carries it: named face arrays, cell arrays
# and numbers. A face array is a flux over the computed faces of the mesh it was
# built on, running from a face's L cell to its R cell; a cell array has a row
# per cell, and a restart carries the owned rows. Before a run's first step the
# state is still a function of 'U', and empty.
struct SchemeState{F<:NamedTuple, C<:NamedTuple, N<:NamedTuple}
  faces   :: F
  cells   :: C
  numbers :: N
end

SchemeState(; faces = NamedTuple(), cells = NamedTuple(), numbers = NamedTuple()) =
  SchemeState(faces, cells, numbers)

# 'schemeState(cache, grid)' gives a cache's state, and
# 'restoreSchemeState!(cache, grid, exec, state)' takes back what a restart read,
# on the host. A cache that keeps state states both.
function schemeState end
function restoreSchemeState! end

# Once a regrid has remapped 'U' onto the grid's new mesh, a cache that keeps
# state rebuilds it there, 'run' being the run it belongs to. A collective. A
# cache that keeps nothing has nothing to rebuild.
remapSchemeState!(cache, data, grid, run) = nothing

# Where a face flux is computed. A rotationally invariant system rotates its
# vector components into the face frame, takes a flux along the frame's first
# axis and rotates it back. A flux with a fixed direction is computed in the
# global frame and receives the face normal. There is no default because a
# fixed-direction flux in the rotated frame is silently wrong.
struct RotatedFrame end
struct GlobalFrame  end

rotation(physics) =
  error("rotation is not defined for ", typeof(physics), ". A physics must ",
        "declare whether its face flux is computed in the face frame.")

# One cell's row of U or V as a fixed-size vector, and back, for any physics
# whose lengths are constants of its type.
@inline loadState(U, c, physics)      = SmallVec(ntuple(k -> U[c, k], Val(nVars(physics))))
@inline loadPrimitives(V, c, physics) = SmallVec(ntuple(k -> V[c, k], Val(nPrims(physics))))

@inline function storeState!(U, c, u::SmallVec{N}) where {N}
  for k = 1:N
    U[c, k] = u[k]
  end
  return
end

@inline function storePrimitives!(V, c, v::SmallVec{N}) where {N}
  for k = 1:N
    V[c, k] = v[k]
  end
  return
end

@inline function updatePrimitives!(physics, U, V, mask, exec)
  # Updates V given U. One cell's V depends on that cell's U alone, so this is
  # write-disjoint and runs on any backend unchanged (execution.jl).

  forEachCell(exec, axes(U,1)) do c
    if mask[c]
      updatePrimitive!(physics, U, V, c)
    else
      V[c, :] .= 0.0
    end
  end

  return
end # updatePrimitives!

@inline function updatePrimitive!(physics, U, V, c::Integer)
  storePrimitives!(V, c, primitives(physics, loadState(U, c, physics)))
  return
end

# What a flux scheme needs from the face besides the two states: nothing, unless
# the scheme says otherwise.
@inline fluxAux(::FluxScheme, grid, f, dt) = nothing
