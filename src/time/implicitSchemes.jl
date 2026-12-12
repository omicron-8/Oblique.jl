
# The implicit schemes of the diffusion physics. Each solves, one variable at a
# time,
#     (sigma*I - kappa*A) U_new = b,
# where A is the face-form operator: interior rows contain the stencil and ghost
# rows encode boundary conditions. A scheme states its two numbers for a step
# ('implicitWeights') and what its right-hand side adds to the old state
# ('explicitPart'). DirectLU is serial; matrix-free solvers distribute.
# Immutable, like every other strategy: what a scheme keeps between steps, the
# operator and the linear solver's cache, is the run's, from 'init'.

"""
    ImplicitEuler(solver)
    ImplicitEuler(; linearSolver = DirectLU())

Backward Euler for heat conduction, `(I - dt A) U_new = U_old`, solved by
`solver`: first order in time and L-stable, the scheme for few large steps.
"""
struct ImplicitEuler{LS <: LinearSolver} <: ImplicitMarchingScheme
  linearSolver :: LS
end

ImplicitEuler(; linearSolver = DirectLU()) = ImplicitEuler(linearSolver)

"""
    CrankNicolson(solver)
    CrankNicolson(; linearSolver = DirectLU())

The trapezoidal rule for heat conduction, `(I - dt/2 A) U_new = (I + dt/2 A)
U_old`: second order in time and A-stable, but not L-stable, so a mode far
faster than the step flips its sign each step rather than decaying, and it
keeps the maximum principle only to twice the explicit step.
"""
struct CrankNicolson{LS <: LinearSolver} <: ImplicitMarchingScheme
  linearSolver :: LS
end

CrankNicolson(; linearSolver = DirectLU()) = CrankNicolson(linearSolver)

# The schemes below share the cache, the operator and the step.
const ImplicitDiffusionScheme = Union{ImplicitEuler, CrankNicolson}

deviceRefusal(s::ImplicitDiffusionScheme) = deviceRefusal(s.linearSolver)

# Each needs one face-neighbour layer; implicit solves exchange each iteration.
@inline haloDepth(::ImplicitEuler, reconstruction, gradient) = 1
@inline haloDepth(::CrankNicolson, reconstruction, gradient) = 1
@inline computesGradient(::ImplicitEuler) = false
@inline computesGradient(::CrankNicolson) = false

# The system's two numbers for a step of 'dt'.
@inline implicitWeights(::ImplicitEuler, dt) = (1.0, Float64(dt))
@inline implicitWeights(::CrankNicolson, dt) = (1.0, Float64(dt) / 2)

# What an implicit scheme keeps between steps: the operator for the current
# (problem, backend, grid, sigma, kappa), and the linear solver's cache for it,
# which is invalidated whenever the operator is rebuilt.
mutable struct ImplicitCache{OP, LS, SC}
  const linearSolver :: LS                # the solver the cache was built for
  operator           :: Union{Nothing, OP}
  const solver       :: SC
end

function init(scheme::ImplicitDiffusionScheme, problem::Problem{<:Diffusion}, grid, exec)
  OP = diffusionOperatorType(problem, exec, grid)
  ls = scheme.linearSolver
  sc = init(ls)
  return ImplicitCache{OP, typeof(ls), typeof(sc)}(ls, nothing, sc)
end

# Whether a cache serves this step: the same solver, and an operator slot of the
# type this problem, backend and grid build.
fits(cache::ImplicitCache{<:DiffusionOperator{PR,EX,G}}, scheme::ImplicitDiffusionScheme,
     problem::PR, grid::G, exec::EX) where {PR,EX,G} =
  cache.linearSolver === scheme.linearSolver

# The solve is recorded on the operator, which the first step builds.
solverIterations(cache::ImplicitCache) = solverIterations(cache.operator)

# Rebuild the operator when sigma, kappa, the problem, the mesh or the boundary
# revision changes. A regrid replaces the mesh, so its identity is the test.
function implicitOperator!(cache::ImplicitCache, problem, exec, grid, sigma, kappa)
  op = cache.operator
  if op !== nothing && op.problem === problem && op.exec === exec &&
     op.grid === grid &&
     op.sigma == sigma && op.kappa == kappa && op.mesh === grid.mesh &&
     op.bcRevision == boundaryRevision(grid)
    return op
  end

  op = DiffusionOperator(problem, exec, grid, sigma, kappa)
  cache.operator = op
  invalidate!(cache.solver)
  return op
end

# Build one variable's right-hand side: old state on owned rows, boundary
# constants on local ghost rows, and zero elsewhere.
function implicitRhs!(b, op::DiffusionOperator, U, var::Integer)
  exec  = op.exec
  owned = ownedMask(op.grid, exec)     # a mask, not the grid
  rows, rhs = op.rows, op.rhs
  fill!(b, 0.0)
  forEachCell(exec, eachindex(rows)) do k
    c = rows[k]
    b[c] = owned[c] ? U[c, var] : rhs[c]
  end
  return
end

# What a scheme's right-hand side adds to the old state, as 'kappa' times the
# operator applied to it: nothing for backward Euler, and A*U_old for the
# trapezoidal rule, which is the explicit residual of the state the step starts
# from, synced before the scheme runs.
explicitPart(::ImplicitEuler, data, grid, problem, exec, dt, time) = nothing

function explicitPart(::CrankNicolson, data, grid, problem, exec, dt, time)
  F = alloc!(data.ws, grid.nCells, nVars(problem.physics))
  rhs!(F, nothing, data.U, data.V, time, dt, problem, grid, data.ws, exec; fresh = true)
  return F
end

addExplicitPart!(b, ::Nothing, op::DiffusionOperator, var::Integer, kappa) = nothing

function addExplicitPart!(b, F::AbstractMatrix, op::DiffusionOperator, var::Integer, kappa)
  owned = ownedMask(op.grid, op.exec)
  rows  = op.rows
  k     = convert(eltype(b), kappa)
  forEachCell(op.exec, eachindex(rows)) do i
    c = rows[i]
    owned[c] && (b[c] += k * F[c, var])
  end
  return
end

function advance!(scheme::ImplicitDiffusionScheme, data, grid, problem::Problem{<:Diffusion},
                  exec, dt, time)
  # Reject solvers that cannot apply the corrected operator as the top-level system.
  if carriesCorrection(problem.space.faceGradient) && !appliesGivenOperator(scheme.linearSolver)
    error(typeof(scheme.linearSolver), " cannot solve a system whose operator ",
          "carries more than the two-point face gradient, a non-orthogonal correction ",
          "or a central stencil's wide part: it reads the operator as an ",
          "assembled matrix or through a hand-written sweep, and it has not ",
          "asked for the assembly that carries the correction, so it would ",
          "converge to the uncorrected system without reporting anything. ",
          "Three ways out keep this solver: wrap it in DeferredCorrection, ",
          "which measures the defect with the operator's own apply and lets ",
          "this one answer the correction equation; use it as the ",
          "preconditioner of a BiCGStab, which builds its space from the ",
          "apply alone; or set faceGradient = Oblique.Uncorrected() and mean it. ",
          "A fourth replaces it: DirectLU or BlockLU built with ",
          "'wide = true' assembles the correction's own weights into the ",
          "sparsity, which makes the step one linear solve again.")
  end

  # The run's cache, which 'init' built for this scheme.
  cache = schemeCache!(data.cache, scheme, problem, grid, exec)
  implicitStep!(cache, scheme, data, grid, problem, exec, dt, time)
  return
end

function implicitStep!(cache::ImplicitCache, scheme::ImplicitDiffusionScheme, data, grid, problem,
                       exec, dt, time)
  U  = data.U
  nc = grid.nCells
  sigma, kappa = implicitWeights(scheme, dt)
  op = implicitOperator!(cache, problem, exec, grid, sigma, kappa)

  wsMark = mark!(data.ws)
  b  = alloc!(data.ws, nc)
  AU = explicitPart(scheme, data, grid, problem, exec, dt, time)

  # Solve one variable at a time because Krylov scalars belong to one right-hand side.
  for var = 1:nVars(problem.physics)
    implicitRhs!(b, op, U, var)
    addExplicitPart!(b, AU, op, var, kappa)

    # Use the previous step as the initial guess and destination.
    solve!(view(U, :, var), scheme.linearSolver, cache.solver, op, b, data.ws)
  end

  release!(data.ws, wsMark)
  return
end
