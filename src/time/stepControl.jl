# How a run chooses its steps: the fraction of the stability limit a step
# takes, the CFL number of a hyperbolic problem or the Fourier number of a
# diffusive one, what happens at the end time, and the longest step allowed.
abstract type EndPolicy end

"""
    LandOnEnd()

The end policy whose last step is shortened to land on the end time.
"""
struct LandOnEnd    <: EndPolicy end   # the last step is shortened to land on it

"""
    MayOvershoot()

The end policy that keeps every step whole, so the last may pass the end time:
the default.
"""
struct MayOvershoot <: EndPolicy end   # every step is whole; the run may pass it

"""
    SingleStep()

The end policy under which `solve!` takes one step, shortened if it would pass
the end time, and stops.
"""
struct SingleStep   <: EndPolicy end   # one step, shortened if it would pass it

"""
    StepControl(; cfl, endPolicy = MayOvershoot(), maxStep = Inf)
    StepControl(; fo, endPolicy = MayOvershoot(), maxStep = Inf)

How a run chooses its steps: `cfl`, for flow, or `fo`, for heat conduction, the
fraction of the stability limit a step takes, an end policy, `MayOvershoot()`,
`LandOnEnd()` or `SingleStep()`, and `maxStep`, which bounds every step. A
compressible step's limit is each cell's faces' sum of its fastest waves, so a
CFL number means the same in every dimension; an incompressible step's is the
Courant condition, which a flow at rest everywhere lacks and `maxStep` then
supplies; heat conduction's is the Fourier limit, which an implicit scheme may
exceed many times over.
"""
struct StepControl{T,EP<:EndPolicy}
  fraction  :: T
  endPolicy :: EP
  maxStep   :: Float64
end

function StepControl(; cfl = nothing, fo = nothing, endPolicy::EndPolicy = MayOvershoot(),
                     maxStep::Real = Inf)
  (cfl === nothing) == (fo === nothing) &&
    error("StepControl takes one of 'cfl' and 'fo', the fraction of the stability ",
          "limit a step takes.")
  fraction = cfl === nothing ? checkCourantNumber("fo", fo) : checkCourantNumber("cfl", cfl)
  maxStep > 0 || error("StepControl: maxStep must be positive, not ", maxStep)
  return StepControl(fraction, endPolicy, Float64(maxStep))
end

# The step a run takes from its stability limit: at most 'maxStep'.
@inline boundedStep(control::StepControl, dt) = min(dt, control.maxStep)

# A step fraction has to be positive and finite.
function checkCourantNumber(name, value)
  isfinite(value) && value > 0 ||
    error(name, " must be a positive, finite number, not ", value)
  return value
end

# The step as the end policy leaves it, given what remains of the run.
@inline endStep(::MayOvershoot, dt, remaining) = dt
@inline endStep(::Union{LandOnEnd,SingleStep}, dt, remaining) =
  dt > remaining ? remaining : dt

# Whether the run stops after its first step.
@inline stopsAfterOneStep(::EndPolicy)  = false
@inline stopsAfterOneStep(::SingleStep) = true


# The stable step of a finite-volume state, or a finite-difference one on the
# box: the CFL condition of its physics ('getTimeStep', each cell's faces' sum
# of its fastest waves), reduced over owned cells and then across ranks, at the
# space's share of it ('convectiveFactor'). min is exact and associative, so
# this is bit-identical on any number of ranks.
function stableTimeStep(problem::Problem{<:Any,<:Union{FiniteVolume,PointValueFD}}, integ)
  grid, data, exec = integ.grid, integ.data, integ.exec
  dt, fail = getTimeStep(problem.physics, data.U, data.V, gridView(grid, exec),
                         ownedMask(grid, exec),
                         integ.control.fraction * convectiveFactor(problem.space), exec)
  checkFailure(grid, fail, "the time step")
  dt = globalMin(grid, dt)
  checkTimeStep(dt, "CFL condition")
  dt = transportLimit(transportModel(problem.physics), dt, problem, integ)
  return splitsSource(integ.scheme) ? dt : sourceLimit(problem.physics, dt, problem, integ)
end

# Whether a scheme takes the source apart from the stages, so it sets no limit
# on the step.
splitsSource(scheme) = false

# A transport term bounds the step too, by the explicit diffusion limit of its
# largest diffusivity: V_c / sum_f (nu A_f / d_f), the face-form generalisation
# of h^2/(2 D nu), over owned cells. It depends on the state, so it is computed
# every step. The two limits combine harmonically, 1/dt = 1/dt_conv + 1/dt_visc:
# an explicit step's Courant and diffusion numbers add, and the smaller limit
# alone is unstable where the two are alike. On a cut mesh the limit takes the
# uncut scale, as an implicit diffusion step does, and state redistribution
# carries the slivers; but an embedded wall is a face like the box's, whose ghost
# couples to the cell across 'gradientDistance', and is counted with its own
# area. The geometry is the mesh's and Float64, and meets the state's float type
# once per cell. A subgrid model's eddy viscosity is part of the diffusivity, and
# is computed here from the state the step starts from, with a gradient of the
# limit's own, but under the k-equation, where it is pointwise in the state; a
# dynamic model's coefficient with it, which the step's stages read from the
# scheme's cache; and a model's coefficients where it takes a field, the
# stages' own arithmetic.
@inline transportLimit(::Inviscid, dt, problem, integ) = dt

limitEddyViscosity!(::NoSubgrid, model, problem, grid, U, V, mask, ws, exec, cache) = nothing
limitEddyViscosity!(sgs::KEquation, model, problem, grid, U, V, mask, ws, exec, cache) =
  eddyViscosity!(sgs, model, problem.physics, grid, U, V, nothing, mask, ws, exec)
function limitEddyViscosity!(sgs::SubgridModel, model, problem, grid, U, V, mask, ws, exec, cache)
  _, G = transportGradients!(model, problem, grid, V, subgridGradientCells(sgs, grid, exec), ws, exec)
  refreshStepState!(cache, sgs, model, problem.physics, grid, U, G, ws, exec)
  return eddyViscosity!(sgs, model, problem.physics, grid, U, V, G, mask, ws, exec, cache)
end

function transportLimit(model::TransportModel, dt, problem, integ)
  grid, data, exec = integ.grid, integ.data, integ.exec
  physics = problem.physics
  mesh = gridView(grid, exec)
  mask = ownedMask(grid, exec)
  U, V = data.U, data.V
  m    = mark!(data.ws)
  E    = limitEddyViscosity!(subgridModel(model), model, problem, grid, U, V, mask, data.ws, exec,
                             innerCache(data.cache))
  P    = coefficientField!(model, physics, grid, U, V, data.ws, exec)
  NC   = Val(nCoefficients(model, physics))
  big  = floatmax(eltype(U))     # a value, not a type: a body may not capture a Type
  tmin = reduceChunks(min, big, exec, grid.nCells) do lo, hi, _
    ts = big
    for c = lo : hi
      mask[c] || continue
      s = 0.0
      for i = 1 : nCellFaces(mesh, c)
        f, _ = cellFace(mesh, c, i)
        s += isWallFace(mesh, f) ? faceArea(mesh, f) / gradientDistance(mesh, f) :
                                   faceAreaUncut(mesh, f) / faceDistance(mesh, f)
      end
      s > 0 || continue
      nu = transportDiffusivity(model, physics, loadState(U, c, physics),
                                loadPrimitives(V, c, physics), eddyAt(E, c),
                                cellCoefficientsAt(P, c, NC))
      ts = min(ts, oftype(big, cellVolumeUncut(mesh, c) / s) / nu)
    end
    return ts
  end
  release!(data.ws, m)
  dtTransport = integ.control.fraction * transportFourierFactor(problem.space) *
                globalMin(grid, tmin)
  checkTimeStep(dtTransport, "viscous condition")
  return 1 / (1 / dt + 1 / dtTransport)
end

# Optional state bounds, after each step: a collective check.
checkStateBounds(physics, integ) =
  checkFailure(integ.grid, constrainU!(physics, integ.data.U, ownedMask(integ.grid, integ.exec),
                                       integ.exec), "the state bounds")

# It depends on the mesh alone, so a run computes it once per mesh.
function stableTimeStep(problem::Problem{<:Diffusion,<:DiffusionFV}, integ)
  grid = integ.grid
  if integ.dtMesh !== grid.mesh
    integ.dtStable = diffusionStableStep(problem, integ.scheme, integ.control, grid)
    integ.dtMesh   = grid.mesh
  end
  checkTimeStep(integ.dtStable, "Fourier condition")
  return integ.dtStable
end

# Diffusion states have no bounds to check.
checkStateBounds(::Diffusion, integ) = nothing

# The convective step of incompressible flow: 'cfl' times the least of the
# cells' steps at a Courant number of one, by the space's measure: a cell's
# narrowest width over the fastest speed it sees, or its faces' sum of the
# normal speed, each from its own velocity and its face neighbours', ghosts
# included. A face flux would serve as well once the flow moves, but a flow
# starting from rest has none, and a moving wall's ghost is what sets its first
# step. The viscous term is implicit and sets no limit. A flow at rest
# everywhere has no convective limit at all, so its step is the step control's
# 'maxStep'.
function stableTimeStep(problem::Problem{<:Union{IncompressibleNavierStokes,LowMachNavierStokes},
                                         <:PressureVelocityFV}, integ)
  grid, data, exec = integ.grid, integ.data, integ.exec
  measure = problem.space.courant
  dx   = courantWidths(measure, grid, data.ws, exec)       # within the step's mark
  mesh = gridView(grid, exec)
  mask = ownedMask(grid, exec)
  U    = data.U
  D    = Val(grid.dim)
  big  = typemax(eltype(U))      # a value, not a type: a body may not capture a Type
  init = (big, SolverFailure())
  tmin, fail = reduceChunks((a, b) -> (min(a[1], b[1]), mergeFailure(a[2], b[2])), init,
                            exec, grid.nCells) do lo, hi, _
    ts = big
    fl = SolverFailure()
    for c = lo : hi
      mask[c] || continue
      s, tc = cellCourantStep(measure, mesh, U, dx, c, D)
      if !isfinite(s)
        fl = recordFailure(fl, NONFINITE_STATE, c, s)
        continue
      end
      s > zero(s) && (ts = min(ts, tc))
    end
    return (ts, fl)
  end
  checkFailure(grid, fail, "the time step")
  tmin = globalMin(grid, tmin)
  isfinite(tmin) || isfinite(integ.control.maxStep) ||
    error("The flow is at rest everywhere, its walls and openings included, so it has ",
          "no Courant limit to take a step from. Give StepControl a maxStep, which ",
          "bounds every step.")
  return integ.control.fraction * tmin
end

# The cells' narrowest widths, which only the isotropic measure reads.
function courantWidths(::IsotropicCourant, grid, ws, exec)
  dx = alloc!(ws, grid.nCells)
  deltaX!(grid, dx, exec)
  return dx
end
courantWidths(::FaceCourant, grid, ws, exec) = nothing

# A cell's speed, by which a flow at rest is told apart, and its step at a
# Courant number of one.
@inline function cellCourantStep(::IsotropicCourant, mesh, U, dx, c, D)
  s = cellSpeed(U, c, D)
  for i = 1 : nCellFaces(mesh, c)
    f, _ = cellFace(mesh, c, i)
    s = max(s, cellSpeed(U, LCell(mesh, f) + RCell(mesh, f) - c, D))
  end
  return s, oftype(s, dx[c]) / s
end

@inline function cellCourantStep(::FaceCourant, mesh, U, dx, c, D)
  T = eltype(U)
  s = zero(T)
  for i = 1 : nCellFaces(mesh, c)
    f, _ = cellFace(mesh, c, i)
    isWallFace(mesh, f) && continue
    n  = LCell(mesh, f) + RCell(mesh, f) - c
    nf = faceNormal(mesh, f)
    a  = convert(T, faceAreaUncut(mesh, f))
    s += a * max(abs(normalSpeed(U, c, nf, D)), abs(normalSpeed(U, n, nf, D)))
  end
  return s, 2 * convert(T, cellVolumeUncut(mesh, c)) / s
end

@inline function normalSpeed(U, c, nf, ::Val{D}) where {D}
  s = zero(eltype(U))
  for k = 1 : D
    s += U[c, k] * convert(eltype(U), nf[k])
  end
  return s
end

@inline function cellSpeed(U, c, ::Val{D}) where {D}
  s = zero(eltype(U))
  for k = 1 : D
    s += U[c, k] * U[c, k]
  end
  return sqrt(s)
end
