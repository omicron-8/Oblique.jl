# The explicit marching schemes, written against the residual 'rhs!'.

# U + dt*F + dt*S on owned cells, or U + dt*F for a physics without a source.
function explicitUpdate!(U, F, S, dt, grid, exec)
  owned = ownedMask(grid, exec)       # a mask, not the grid: a body may not capture a 'Dict'
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = U[c, k] + dt*F[c, k] + dt*S[c, k]
    end
  end
  return
end

function explicitUpdate!(U, F, ::Nothing, dt, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = U[c, k] + dt*F[c, k]
    end
  end
  return
end

# The half-step state U + dt/2 (F + S), on every row.
function predictorState!(U_pred, U, F, S, dt, physics, exec)
  withSource = hasSource(physics)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      U_pred[c, k] = U[c, k] + dt / 2 * (withSource ? F[c, k] + S[c, k] : F[c, k])
    end
  end
  return
end

function predictorState!(U_pred, U, F, ::Nothing, dt, physics, exec)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      U_pred[c, k] = U[c, k] + dt / 2 * F[c, k]
    end
  end
  return
end


"""
    EulerExplicit()

The forward Euler step, first order in time, for any problem with a residual:
compressible flow at first order, explicit heat conduction.
"""
struct EulerExplicit <: ExplicitMarchingScheme end

firstOrderStages(::EulerExplicit) = true

function advance!(scheme::EulerExplicit, data, grid::Grid, problem::Problem,
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  ws = data.ws

  wsMark = mark!(ws)
  F = alloc!(ws, nc, nv)
  S = sourceArray(physics, ws, nc)

  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, order = 1, cache = data.cache)
  explicitUpdate!(U, F, S, dt, grid, exec)
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! EulerExplicit

"""
    MUSCLHancock()

The MUSCL-Hancock scheme, second order, for the finite-volume space: a
predictor from the limited slopes, then a corrector from the face states at the
half step, reusing the predictor's slope. The cheapest second-order step. A
reconstruction that builds no reusable slope, `CellStates`, CENO and CWENOZ,
is refused.
"""
struct MUSCLHancock <: ExplicitMarchingScheme end

function advance!(scheme::MUSCLHancock, data, grid::Grid, problem::Problem{<:Any,<:FiniteVolume},
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  np = size(V, 2)
  ws = data.ws

  wsMark = mark!(ws)
  F      = alloc!(ws, nc, nv)
  S      = sourceArray(physics, ws, nc)
  slope  = alloc!(ws, nc, nv, grid.dim)
  U_pred = alloc!(ws, nc, nv)
  V_pred = alloc!(ws, nc, np)

  # --- Predictor ---
  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, slope = slope,
       cache = data.cache)
  predictorState!(U_pred, U, F, S, dt, physics, exec)
  stageBounds!(problem, grid, U_pred, ws, exec, data.cache; what = "the predictor state bounds")

  # --- Corrector ---
  rhs!(F, S, U_pred, V_pred, time + 0.5*dt, dt, problem, grid, ws, exec;
       fresh = false, slope = slope, reuseSlope = true, base = U, cache = data.cache)
  explicitUpdate!(U, F, S, dt, grid, exec)
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! MUSCLHancock

"""
    MUSCLMidpoint()

The midpoint rule, second order, for any problem with a residual: a first-order
predictor to the half step and a second-order corrector from it.
"""
struct MUSCLMidpoint <: ExplicitMarchingScheme end

function advance!(scheme::MUSCLMidpoint, data, grid::Grid, problem::Problem,
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  np = size(V, 2)
  ws = data.ws

  wsMark = mark!(ws)
  F      = alloc!(ws, nc, nv)
  S      = sourceArray(physics, ws, nc)
  U_pred = alloc!(ws, nc, nv)
  V_pred = alloc!(ws, nc, np)

  # --- Predictor ---
  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, order = 1, cache = data.cache)
  predictorState!(U_pred, U, F, S, dt, physics, exec)
  stageBounds!(problem, grid, U_pred, ws, exec, data.cache; what = "the predictor state bounds")

  # --- Corrector ---
  rhs!(F, S, U_pred, V_pred, time + 0.5*dt, dt, problem, grid, ws, exec; fresh = false, base = U,
       cache = data.cache)
  midpointUpdate!(U, F, S, dt, grid, exec)
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! MUSCLMidpoint

# The midpoint rule's update groups the sum as U + (dt*F + dt*S), which rounds
# differently from the other schemes' U + dt*F + dt*S.
function midpointUpdate!(U, F, S, dt, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] += dt * F[c, k] + dt * S[c, k]
    end
  end
  return
end

function midpointUpdate!(U, F, ::Nothing, dt, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] += dt * F[c, k]
    end
  end
  return
end

"""
    SSPRK2()

Shu and Osher's two-stage strong-stability-preserving Runge-Kutta scheme
[ShuOsher1988](@cite), second order: every stage a forward Euler step and every
update a convex combination of them, so a bound a first-order step keeps under a
CFL number, a positive density or a bounded scalar, the scheme keeps under the
same number.
"""
struct SSPRK2 <: ExplicitMarchingScheme end

"""
    SSPRK3()

Shu and Osher's three-stage strong-stability-preserving Runge-Kutta scheme
[ShuOsher1988](@cite), third order, its stability region holding a stretch of
the imaginary axis, where a flux with little acoustic dissipation puts its
waves. The scheme for the WENO reconstructions, CENO and CWENOZ, the split
fluxes and the positivity limiter.
"""
struct SSPRK3 <: ExplicitMarchingScheme end

# U1 = U + dt L(U),  U = (U + U1 + dt L(U1)) / 2
function advance!(scheme::SSPRK2, data, grid::Grid, problem::Problem,
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  np = size(V, 2)
  ws = data.ws
  T  = eltype(U)

  wsMark = mark!(ws)
  F  = alloc!(ws, nc, nv)
  S  = sourceArray(physics, ws, nc)
  U1 = alloc!(ws, nc, nv)
  V1 = alloc!(ws, nc, np)

  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, cache = data.cache)
  eulerStage!(U1, U, F, S, dt, exec)
  stageBounds!(problem, grid, U1, ws, exec, data.cache)

  rhs!(F, S, U1, V1, time + dt, dt, problem, grid, ws, exec; fresh = false, cache = data.cache)
  sspUpdate!(U, U, U1, F, S, dt, one(T) / 2, one(T) / 2, grid, exec)
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! SSPRK2

# U1 = U + dt L(U),  U2 = 3/4 U + 1/4 (U1 + dt L(U1)),  U = 1/3 U + 2/3 (U2 + dt L(U2))
function advance!(scheme::SSPRK3, data, grid::Grid, problem::Problem,
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  np = size(V, 2)
  ws = data.ws
  T  = eltype(U)

  wsMark = mark!(ws)
  F  = alloc!(ws, nc, nv)
  S  = sourceArray(physics, ws, nc)
  U1 = alloc!(ws, nc, nv)
  V1 = alloc!(ws, nc, np)
  U2 = alloc!(ws, nc, nv)
  V2 = alloc!(ws, nc, np)

  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, cache = data.cache)
  eulerStage!(U1, U, F, S, dt, exec)
  stageBounds!(problem, grid, U1, ws, exec, data.cache)

  rhs!(F, S, U1, V1, time + dt, dt, problem, grid, ws, exec; fresh = false, cache = data.cache)
  sspStage!(U2, U, U1, F, S, dt, T(3) / 4, one(T) / 4, exec)
  stageBounds!(problem, grid, U2, ws, exec, data.cache)

  rhs!(F, S, U2, V2, time + dt / 2, dt, problem, grid, ws, exec; fresh = false, cache = data.cache)
  sspUpdate!(U, U, U2, F, S, dt, one(T) / 3, T(2) / 3, grid, exec)
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! SSPRK3

# A stage's or a predictor's state is redistributed and bounded, under the
# double flux at the pressure its frozen gases give ('constrainStage!').
function stageBounds!(problem, grid, U, ws, exec, cache; what = "the stage state bounds")
  stabilise!(problem.space, grid, U, ws, exec)
  checkFailure(grid, constrainStage!(cache, problem.physics, grid, U, ws, exec), what)
  return
end

# The first stage, U1 = U + dt (F + S), on every row: the halo and the ghosts are
# filled again by the next stage's exchange and conditions.
function eulerStage!(U1, U, F, S, dt, exec)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      U1[c, k] = U[c, k] + dt * F[c, k] + dt * S[c, k]
    end
  end
  return
end

function eulerStage!(U1, U, F, ::Nothing, dt, exec)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      U1[c, k] = U[c, k] + dt * F[c, k]
    end
  end
  return
end

# A later stage, a U0 + b (Us + dt (F + S)), on every row.
function sspStage!(Unew, U0, Us, F, S, dt, a, b, exec)
  forEachCell(exec, axes(U0, 1)) do c
    for k in axes(U0, 2)
      Unew[c, k] = a * U0[c, k] + b * (Us[c, k] + dt * F[c, k] + dt * S[c, k])
    end
  end
  return
end

function sspStage!(Unew, U0, Us, F, ::Nothing, dt, a, b, exec)
  forEachCell(exec, axes(U0, 1)) do c
    for k in axes(U0, 2)
      Unew[c, k] = a * U0[c, k] + b * (Us[c, k] + dt * F[c, k])
    end
  end
  return
end

# The last stage, the same combination, on owned cells only: a step leaves the
# rest to the next sync, as every scheme's update does.
function sspUpdate!(U, U0, Us, F, S, dt, a, b, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = a * U0[c, k] + b * (Us[c, k] + dt * F[c, k] + dt * S[c, k])
    end
  end
  return
end

function sspUpdate!(U, U0, Us, F, ::Nothing, dt, a, b, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = a * U0[c, k] + b * (Us[c, k] + dt * F[c, k])
    end
  end
  return
end

"""
    LSRK3()

Williamson's low-storage Runge-Kutta scheme of three stages, third order
[Williamson1980](@cite), holding one register beside the state. Not
strong-stability-preserving, so the positivity limiter guarantees nothing under
it.
"""
struct LSRK3 <: ExplicitMarchingScheme end

"""
    LSRK4()

Carpenter and Kennedy's low-storage Runge-Kutta scheme of five stages, fourth
order [CarpenterKennedy1994](@cite), holding one register beside the state, its
stability region reaching about 3.3 along the imaginary axis. Not
strong-stability-preserving.
"""
struct LSRK4 <: ExplicitMarchingScheme end

lowStorageTable(::LSRK3) = (a = (0.0, -5 / 9, -153 / 128),
                            b = (1 / 3, 15 / 16, 8 / 15),
                            c = (0.0, 1 / 3, 3 / 4))
lowStorageTable(::LSRK4) =
  (a = (0.0, -567301805773 / 1357537059087, -2404267990393 / 2016746695238,
        -3550918686646 / 2091501179385, -1275806237668 / 842570457699),
   b = (1432997174477 / 9575080441755, 5161836677717 / 13612068292357,
        1720146321549 / 2090206949498, 3134564353537 / 4481467310338,
        2277821191437 / 14882151754819),
   c = (0.0, 1432997174477 / 9575080441755, 2526269341429 / 6820363183100,
        2006345519317 / 3224310063776, 2802321613138 / 2924317926251))

function advance!(scheme::Union{LSRK3,LSRK4}, data, grid::Grid, problem::Problem,
                  exec::ExecutionBackend, dt, time)
  physics = problem.physics

  U  = view(data.U, :, :)
  V  = view(data.V, :, :)
  nc = grid.nCells
  nv = size(U, 2)
  np = size(V, 2)
  ws = data.ws
  T  = eltype(U)
  table   = lowStorageTable(scheme)
  nStages = length(table.b)

  wsMark = mark!(ws)
  F  = alloc!(ws, nc, nv)
  S  = sourceArray(physics, ws, nc)
  dU = alloc!(ws, nc, nv)
  W  = alloc!(ws, nc, nv)
  VW = alloc!(ws, nc, np)

  rhs!(F, S, U, V, time, dt, problem, grid, ws, exec; fresh = true, cache = data.cache)
  lowStorageFirst!(W, dU, U, F, S, dt, convert(T, table.b[1]), exec)
  stageBounds!(problem, grid, W, ws, exec, data.cache)
  for k = 2 : nStages
    a, b = convert(T, table.a[k]), convert(T, table.b[k])
    rhs!(F, S, W, VW, time + table.c[k] * dt, dt, problem, grid, ws, exec; fresh = false,
         cache = data.cache)
    if k < nStages
      lowStorageStage!(W, dU, W, F, S, dt, a, b, exec)
      stageBounds!(problem, grid, W, ws, exec, data.cache)
    else
      lowStorageUpdate!(U, dU, W, F, S, dt, a, b, grid, exec)
    end
  end
  stabilise!(problem.space, grid, U, ws, exec)

  release!(ws, wsMark)
  return
end # advance! LSRK3, LSRK4

# The first stage on every row, dU = dt (F + S) and W = U + b dU: the register
# is written before anything reads it.
function lowStorageFirst!(W, dU, U, F, S, dt, b, exec)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      d = dt * F[c, k] + dt * S[c, k]
      dU[c, k] = d
      W[c, k]  = U[c, k] + b * d
    end
  end
  return
end

function lowStorageFirst!(W, dU, U, F, ::Nothing, dt, b, exec)
  forEachCell(exec, axes(U, 1)) do c
    for k in axes(U, 2)
      d = dt * F[c, k]
      dU[c, k] = d
      W[c, k]  = U[c, k] + b * d
    end
  end
  return
end

# A later stage on every row: dU = a dU + dt (F + S), then Unew = U0 + b dU, which
# may be the same array.
function lowStorageStage!(Unew, dU, U0, F, S, dt, a, b, exec)
  forEachCell(exec, axes(U0, 1)) do c
    for k in axes(U0, 2)
      d = a * dU[c, k] + (dt * F[c, k] + dt * S[c, k])
      dU[c, k]   = d
      Unew[c, k] = U0[c, k] + b * d
    end
  end
  return
end

function lowStorageStage!(Unew, dU, U0, F, ::Nothing, dt, a, b, exec)
  forEachCell(exec, axes(U0, 1)) do c
    for k in axes(U0, 2)
      d = a * dU[c, k] + dt * F[c, k]
      dU[c, k]   = d
      Unew[c, k] = U0[c, k] + b * d
    end
  end
  return
end

# The last stage, on owned cells only, into the step's state.
function lowStorageUpdate!(U, dU, W, F, S, dt, a, b, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = W[c, k] + b * (a * dU[c, k] + (dt * F[c, k] + dt * S[c, k]))
    end
  end
  return
end

function lowStorageUpdate!(U, dU, W, F, ::Nothing, dt, a, b, grid, exec)
  owned = ownedMask(grid, exec)
  forEachCell(exec, axes(U, 1)) do c
    owned[c] || return
    for k in axes(U, 2)
      U[c, k] = W[c, k] + b * (a * dU[c, k] + dt * F[c, k])
    end
  end
  return
end

"""
    Richtmyer()

Richtmyer's two-step Lax-Wendroff scheme, second order, for compressible flow
on a serial 1D box that is not graded: a half step to the faces, then a full
step from their fluxes. It is there for teaching.
"""
struct Richtmyer <: ExplicitMarchingScheme end

# The physical flux of every row, Richtmyer's at the cells and at the staggered
# points. A 1D state needs no frame.
function physicalFluxRows!(F, physics::NavierStokes, U, V, exec)
  forEachCell(exec, axes(U, 1)) do c
    storeState!(F, c, physicalFlux(physics, loadState(U, c, physics),
                                   loadPrimitives(V, c, physics)))
  end
  return
end

function advance!(scheme::Richtmyer, data, grid::CartesianGrid{D},
                  problem::Problem{<:NavierStokes}, exec::ExecutionBackend, dt,
                  time) where {D}
  # Richtmyer two-step Lax-Wendroff: a Lax-Friedrichs half step onto the
  # staggered points, then a centred full step driven by the fluxes there.
  #
  # The staggered point i sits between cells i and i+1, which in 1D is exactly
  # face i, so the half-step arrays are face indexed in the grid's own
  # numbering and a flux-imposed boundary condition reaches them. The source is
  # carried through both steps, which makes it second order like the flux.

  D == 1 || error("Richtmyer is only available in 1D.")

  physics = problem.physics
  nc = grid.nCells
  nv = nVars(physics)

  U = view(data.U,:,:)
  V = view(data.V,:,:)

  # The half-step states live on the nc-1 staggered points, within the step.
  wsMark  = mark!(data.ws)
  U_tmp   = alloc!(data.ws, nc-1, nv)
  V_tmp   = alloc!(data.ws, nc-1, size(V, 2))
  F       = alloc!(data.ws, nc, nv)
  S       = alloc!(data.ws, nc, nv)
  S_tmp   = alloc!(data.ws, nc-1, nv)
  U_left  = view(U, 1:nc-1, :)
  F_left  = view(F, 1:nc-1, :)
  S_left  = view(S, 1:nc-1, :)
  U_right = view(U, 2:nc  , :)
  F_right = view(F, 2:nc  , :)
  S_right = view(S, 2:nc  , :)

  F_tmp   = view(F, 1:nc-1, :)
  F_tmp_l = view(F, 1:nc-2, :)
  F_tmp_r = view(F, 2:nc-1, :)
  S_tmp_l = view(S_tmp, 1:nc-2, :)
  S_tmp_r = view(S_tmp, 2:nc-1, :)
  U_cen   = view(U, 2:nc-1, :)
  T       = eltype(data.U)              # the spacing and the constants in the state's type
  dx      = convert(T, minimum(grid.C_dx))

  hasSource = !(physics.source isa NoSource)

  # Ghost rows too: the two edge staggered points average across a ghost.
  sourceTerm!(physics.source, physics, U, V, S, allMask, exec)

  # --- Predictor: half step onto the staggered points ---
  physicalFluxRows!(F, physics, U, V, exec)
  U_tmp .= T(0.5) .* (U_left .+ U_right) .-
           T(0.5) .* dt./dx .* ( F_right .- F_left )
  if hasSource
    U_tmp .+= T(0.25) .* dt .* ( S_left .+ S_right )
  end
  checkFailure(grid, constrainU!(physics, U_tmp, allMask, exec), "the predictor state bounds")
  updatePrimitives!(physics, U_tmp, V_tmp, allMask, exec)

  # The source re-evaluated on the half-step state, which is what makes it
  # second order; a no-op for NoSource, leaving S_tmp untouched and unread.
  refreshSource!(physics.source, physics, U_tmp, V_tmp, S_tmp, allMask, exec)

  # --- Corrector: the centred full step ---
  physicalFluxRows!(F_tmp, physics, U_tmp, V_tmp, exec)

  # Boundary faces
  for group = values(grid.boundaryGroup)
    evaluateBoundaryFlux!(group.boundaryCondition, group, F_tmp,
                          U_tmp, U_tmp, time + 0.5*dt, physics, grid, exec)
  end

  U_cen .= U_cen .+ dt./dx .* ( F_tmp_l .- F_tmp_r )
  if hasSource
    U_cen .+= T(0.5) .* dt .* ( S_tmp_l .+ S_tmp_r )
  end

  release!(data.ws, wsMark)

end # advance! Richtmyer

# The explicit schemes keep nothing between steps but what a dynamic subgrid
# model's coefficient needs: the coefficient of the step's start, which the
# step's viscous limit computes and every stage reads ('stepCoefficientCache').
explicitCache(problem, grid, exec) =
  spaceCache(problem.space, stepCoefficientCache(subgridModel(transportModel(problem.physics)), grid,
                                                 exec), problem, grid, exec)

init(::EulerExplicit, problem, grid, exec) = explicitCache(problem, grid, exec)
init(::MUSCLHancock,  problem, grid, exec) = explicitCache(problem, grid, exec)
init(::MUSCLMidpoint, problem, grid, exec) = explicitCache(problem, grid, exec)
init(::SSPRK2,        problem, grid, exec) = explicitCache(problem, grid, exec)
init(::SSPRK3,        problem, grid, exec) = explicitCache(problem, grid, exec)
init(::LSRK3,         problem, grid, exec) = explicitCache(problem, grid, exec)
init(::LSRK4,         problem, grid, exec) = explicitCache(problem, grid, exec)
init(::Richtmyer,     problem, grid, exec) = NoCache()

# Halo depth per scheme; a second-order depth is the reconstruction's reach
# ('stageReach': 1 + gradientReach where it builds slopes) rather than
# hardcoded. Which slope limiter is applied does not change which cells the
# gradient reads.
@inline haloDepth(::EulerExplicit, reconstruction, gradient) = 1  # first order: U across
                                                                  # a face, no gradient
@inline computesGradient(::EulerExplicit) = false  # reconstruct1st!
@inline computesGradient(::MUSCLHancock)  = true   # reconstruct2nd! -> buildSlopes!
@inline computesGradient(::MUSCLMidpoint) = true
@inline computesGradient(::SSPRK2)        = true
@inline computesGradient(::SSPRK3)        = true
@inline computesGradient(::LSRK3)         = true
@inline computesGradient(::LSRK4)         = true
@inline computesGradient(::Richtmyer)     = false  # 1D, and CartesianGrid only
@inline haloDepth(::MUSCLHancock,  reconstruction, gradient) = stageReach(reconstruction, gradient)
@inline haloDepth(::MUSCLMidpoint, reconstruction, gradient) = stageReach(reconstruction, gradient)
@inline haloDepth(::SSPRK2,        reconstruction, gradient) = stageReach(reconstruction, gradient)
@inline haloDepth(::SSPRK3,        reconstruction, gradient) = stageReach(reconstruction, gradient)
@inline haloDepth(::LSRK3,         reconstruction, gradient) = stageReach(reconstruction, gradient)
@inline haloDepth(::LSRK4,         reconstruction, gradient) = stageReach(reconstruction, gradient)
reusesSlope(::MUSCLHancock) = true
schemeSpaceRefusal(::MUSCLHancock, ::PointValueFD) =
  "MUSCLHancock's predictor extrapolates a finite-volume reconstruction's slopes, and " *
  "PointValueFD builds none; run it under SSPRK3, LSRK3 or LSRK4."
schemeSpaceRefusal(::Richtmyer, ::PointValueFD) =
  "Richtmyer takes its own staggered finite-volume step; run PointValueFD under SSPRK3, " *
  "LSRK3 or LSRK4."
@inline haloDepth(::Richtmyer, reconstruction, gradient) = 2  # 1D and serial, refused decomposed
schemeReconstructionRefusal(::Richtmyer, w::WENO) =
  "Richtmyer takes its own staggered step and reads no reconstruction; run $(stableName(w)) " *
  "under SSPRK3, SSPRK2 or MUSCLMidpoint."

# Richtmyer's staggered step takes one spacing, and indexes a serial box's rows
# by shifted ranges, which put its ghosts at the first and last rows: a
# decomposed box, whose halo those ranges would read as its own rows, is
# refused, on every rank alike.
function gridRefusal(problem, scheme::Richtmyer, grid::CartesianGrid)
  uniformBox(grid) ||
    return "Richtmyer's staggered step takes one spacing, and this box is graded."
  isDecomposed(grid) &&
    return "Richtmyer steps on shifted index ranges of a serial box, and this box is " *
           "decomposed; run it on one CartesianGrid."
  return spaceRefusal(problem.space, grid)
end

# 'Richtmyer' writes its own staggered step, which has no transport term, reads
# no reconstruction and limits or switches no face flux.
function checkProblem(problem::Problem{<:Any,<:FiniteVolume}, scheme::Richtmyer)
  transportModel(problem.physics) isa Inviscid ||
    error("Richtmyer is an inviscid scheme and has no transport term; run a ",
          "physics with a transport model under MUSCLHancock, MUSCLMidpoint or ",
          "EulerExplicit.")
  refusal = schemeReconstructionRefusal(scheme, problem.space.reconstruction)
  refusal === nothing || error(refusal)
  problem.space.doubleFlux isa NoDoubleFlux ||
    error("Richtmyer takes its own staggered step and forms one flux a face; run the double ",
          "flux under SSPRK3, SSPRK2, MUSCLMidpoint, MUSCLHancock or EulerExplicit.")
  problem.space.positivity isa NoPositivityLimit ||
    error("Richtmyer takes its own staggered step and limits no face flux; run the positivity ",
          "limiter under SSPRK3, SSPRK2, MUSCLMidpoint, MUSCLHancock or EulerExplicit.")
  problem.space.hybrid isa NoHybrid ||
    error("Richtmyer takes its own staggered step and switches no face flux; run a hybrid ",
          "under SSPRK3, SSPRK2, MUSCLMidpoint, MUSCLHancock or EulerExplicit.")
  return nothing
end
