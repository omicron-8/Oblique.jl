# Conjugate gradients, plain and flexible, on a symmetric system: an
# operator's system with its ghost rows eliminated, the first level of its
# multigrid hierarchy, and the multigrid's own hierarchy when the multigrid
# preconditions it; and the K-cycle, whose coarse levels flexible conjugate
# gradients solve. An iteration takes one apply of the assembled level and one
# preconditioning, and the ghosts are recovered from their rows after. A row
# whose only entry is its diagonal, the pinned reference cell, is solved
# first, and its residual stays zero, so the system the iteration sees is
# symmetric.
"""
    ConjugateGradient(; preconditioner = NoPreconditioner(), tol = 1e-10, maxIter = 500,
                      norm = MaxNorm(), checkEvery = 1)

Conjugate gradients [HestenesStiefel1952](@cite) on a system that is symmetric
once its boundary rows are eliminated, which PISO's pressure operator is: it
runs on the multigrid's first level when the multigrid preconditions it, and
recovers the ghosts after. An iteration takes one apply and one
preconditioning, against `BiCGStab`'s two of each. The preconditioner must be
symmetric (`Jacobi`, `Chebyshev`, `GaussSeidel(symmetric = true)`, or the
multigrid with one of those) and is refused otherwise; another operator is
refused at its first solve.
"""
struct ConjugateGradient{P <: LinearSolver, NK <: NormKind} <: LinearSolver
  preconditioner :: P
  tol            :: Float64      # relative to the norm of the eliminated right-hand side
  maxIter        :: Int64
  norm           :: NK
  checkEvery     :: Int64
end

function ConjugateGradient(; preconditioner = NoPreconditioner(), tol = 1.0e-10,
                             maxIter = 500, norm = MaxNorm(), checkEvery = 1)
  checkEvery >= 1 || error("ConjugateGradient: checkEvery must be at least 1, got ", checkEvery)
  maxIter    >= 1 || error("ConjugateGradient: maxIter must be at least 1, got ", maxIter)
  symmetricPreconditioner(preconditioner) ||
    error("ConjugateGradient needs a symmetric preconditioner, and ",
          nameof(typeof(preconditioner)), " as given is not one. Use Jacobi, Chebyshev, ",
          "GaussSeidel(symmetric = true), AggregationAMG with one of those smoothers, ",
          "or NoPreconditioner; or solve with BiCGStab.")
  linearPreconditioner(preconditioner) ||
    error("ConjugateGradient needs a preconditioner that is a fixed linear operator, ",
          "and ", nameof(typeof(preconditioner)), " as given changes from one iteration ",
          "to the next. Use FlexibleCG.")
  return ConjugateGradient(preconditioner, Float64(tol), Int64(maxIter), norm,
                           Int64(checkEvery))
end

"""
    FlexibleCG(; preconditioner = NoPreconditioner(), tol = 1e-10, maxIter = 500,
               norm = MaxNorm(), checkEvery = 1)

Flexible conjugate gradients [Notay2000](@cite), keeping one previous
direction, which stay correct when the preconditioner changes from one
iteration to the next, as a K-cycle does. Under a fixed preconditioner it is
conjugate gradients iteration for iteration. It takes the systems and
preconditioners `ConjugateGradient` takes.
"""
struct FlexibleCG{P <: LinearSolver, NK <: NormKind} <: LinearSolver
  preconditioner :: P
  tol            :: Float64
  maxIter        :: Int64
  norm           :: NK
  checkEvery     :: Int64
end

function FlexibleCG(; preconditioner = NoPreconditioner(), tol = 1.0e-10,
                      maxIter = 500, norm = MaxNorm(), checkEvery = 1)
  checkEvery >= 1 || error("FlexibleCG: checkEvery must be at least 1, got ", checkEvery)
  maxIter    >= 1 || error("FlexibleCG: maxIter must be at least 1, got ", maxIter)
  symmetricPreconditioner(preconditioner) ||
    error("FlexibleCG needs a symmetric preconditioner, and ",
          nameof(typeof(preconditioner)), " as given is not one. Use Jacobi, Chebyshev, ",
          "GaussSeidel(symmetric = true), AggregationAMG with one of those smoothers ",
          "and any cycle, or NoPreconditioner; or solve with GCR.")
  return FlexibleCG(preconditioner, Float64(tol), Int64(maxIter), norm, Int64(checkEvery))
end

const EliminatedKrylov = Union{ConjugateGradient, FlexibleCG}

solverIterations(s::EliminatedKrylov) =
  error(nameof(typeof(s)), " records what a solve cost on the operator, because a ",
        "solver holding state is not a kernel argument. Read ",
        "'Oblique.solverIterations(integ)' for a run's last solve.")

# Whether an operator's system, its ghost rows eliminated, is symmetric. An
# operator says so where it is; any other is refused.
symmetricOnceEliminated(::LinearOperator) = false

# The preconditioner's cache, and the eliminated system of the operator last
# solved with, current while 'current' holds, when the preconditioner does not
# bring a hierarchy of its own.
mutable struct EliminatedCache{PC}
  preconditioner :: PC
  operator       :: Any
  hierarchy      :: Any
  current        :: Bool
end

init(s::EliminatedKrylov) = EliminatedCache(init(s.preconditioner), nothing, nothing, false)
invalidate!(c::EliminatedCache) = (c.current = false; invalidate!(c.preconditioner); return)

deviceRefusal(s::EliminatedKrylov) = deviceRefusal(s.preconditioner)

# The eliminated system is the operator's own system.
appliesGivenOperator(::EliminatedKrylov) = true
linearPreconditioner(::EliminatedKrylov) = false

# The system to iterate on: the multigrid's hierarchy, current for the
# operator, or one level of the cache's own.
eliminatedSystem!(cache, pre::AggregationAMG, preCache::AMGCache, op) =
  currentHierarchy!(preCache, pre, op)

function eliminatedSystem!(cache, ::LinearSolver, preCache, op)
  if cache.operator !== op
    cache.hierarchy = amgHierarchy(op; maxLevels = 1)
    cache.operator  = op
  elseif !cache.current
    reweightHierarchy!(cache.hierarchy, op)
  end
  cache.current = true
  return cache.hierarchy
end

# The preconditioner applied to a residual on the first level, from zero: the
# multigrid's cycles from that level, or any other solver on the level itself.
function preconditionLevel!(z, pre::AggregationAMG, preCache::AMGCache, h::AMGHierarchy, r, ws)
  fill!(z, zero(eltype(z)))
  for i = 1:pre.cycles
    multigridCycle!(z, r, 1, pre, preCache, h, ws; fromZero = i == 1)
  end
  return z
end

function preconditionLevel!(z, pre::LinearSolver, preCache, h::AMGHierarchy, r, ws)
  fill!(z, zero(eltype(z)))
  solveFromZero!(z, pre, preCache, h.levels[1], r, ws)
  return z
end

function solve!(x, s::EliminatedKrylov, cache::EliminatedCache, op::LinearOperator, b, ws)
  name = nameof(typeof(s))
  symmetricOnceEliminated(op) ||
    error(name, " solves a symmetric system, and ", nameof(typeof(op)),
          "'s is not one with its ghost rows eliminated; solve it with BiCGStab or GCR.")
  s.tol >= eps(eltype(x)) ||
    error(name, ": the tolerance ", s.tol, " is below what ", eltype(x), " resolves ",
          "(eps = ", eps(eltype(x)), "), so the solve cannot converge. Ask for one the ",
          "state's float type can reach, such as tol = 1.0e-5 for Float32.")

  h     = eliminatedSystem!(cache, s.preconditioner, cache.preconditioner, op)
  L     = h.levels[1]
  exec  = L.exec
  rows  = rowsOf(L)
  cells = h.cells
  n     = L.width

  m  = mark!(ws)
  b1 = alloc!(ws, nLevelRows(L))
  x1 = alloc!(ws, n);  r = alloc!(ws, n);  z = alloc!(ws, n)
  p  = alloc!(ws, n);  q = alloc!(ws, n)
  for a in (x1, r, z, p, q)
    fill!(a, zero(eltype(a)))
  end

  eliminatedRhs!(b1, h, b)
  rowptr, diag = L.rowptr, L.diagValues
  forEachCell(exec, rows) do i
    x1[i] = rowptr[i+1] - rowptr[i] == 1 ? b1[i] / diag[i] : x[cells[i]]
  end

  fail  = SolverFailure()
  broke = ""
  it    = 0
  resid = 0.0
  bnorm = rowNorm(s.norm, L, b1)
  if bnorm == 0.0
    fill!(x1, zero(eltype(x1)))
  else
    target = s.tol * bnorm
    applyOperator!(q, x1, L, ws)
    forEachCell(exec, rows) do i
      r[i] = b1[i] - q[i]
    end
    resid = rowNorm(s.norm, L, r)
    isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, 0, resid))
    succeeded(fail) && ((it, resid, fail, broke) = iterate!(s, x1, r, z, p, q, target, resid, cache, h, ws))
    if succeeded(fail) && !(resid <= target)
      fail = SolverFailure(SOLVER_NOT_CONVERGED, it, resid)
    end
  end

  forEachCell(exec, rows) do i
    x[cells[i]] = x1[i]
  end
  recoverGhosts!(x, h, b)
  recordSolve!(op, it, resid)
  release!(ws, m)

  # Check failures after releasing the arena.
  checkFailure(operatorGrid(op), fail, string(name), broke)
  return
end

# Conjugate gradients from the residual 'r' of the guess 'x1'. Collective
# branch values make every rank leave on the same iteration.
function iterate!(s::ConjugateGradient, x1, r, z, p, q, target, resid, cache, h, ws)
  L    = h.levels[1]
  exec = L.exec
  rows = rowsOf(L)
  fail  = SolverFailure()
  broke = ""
  it    = 0

  preconditionLevel!(z, s.preconditioner, cache.preconditioner, h, r, ws)
  forEachCell(exec, rows) do i
    p[i] = z[i]
  end
  rz = rowDot(L, r, z)

  while resid > target && it < s.maxIter
    it += 1
    applyOperator!(q, p, L, ws)
    pq = rowDot(L, p, q)
    if !(isfinite(pq) && pq > 0.0)
      fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
      broke = string("(p, A p) is ", pq, ", where it must be positive")
      break
    end
    let al = convert(eltype(x1), rz / pq)
      forEachCell(exec, rows) do i
        x1[i] += al * p[i]
        r[i]  -= al * q[i]
      end
    end
    if it % s.checkEvery == 0 || it == s.maxIter
      resid = rowNorm(s.norm, L, r)
      resid <= target && break
    end

    preconditionLevel!(z, s.preconditioner, cache.preconditioner, h, r, ws)
    rzNew = rowDot(L, r, z)
    if !(isfinite(rzNew) && rzNew >= 0.0)
      fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
      broke = string("(r, z) is ", rzNew, ", where the preconditioner makes it non-negative")
      break
    end
    if rzNew == 0.0
      resid = rowNorm(s.norm, L, r)
      break
    end
    let be = convert(eltype(p), rzNew / rz)
      forEachCell(exec, rows) do i
        p[i] = z[i] + be * p[i]
      end
    end
    rz = rzNew
  end
  return it, resid, fail, broke
end

# Flexible conjugate gradients from the residual 'r' of the guess 'x1': each
# preconditioned residual is made orthogonal to the last direction in the
# operator's inner product, 'q' holding that direction's image.
function iterate!(s::FlexibleCG, x1, r, z, p, q, target, resid, cache, h, ws)
  L    = h.levels[1]
  exec = L.exec
  rows = rowsOf(L)
  fail  = SolverFailure()
  broke = ""
  it    = 0
  pqLast = 0.0

  while resid > target && it < s.maxIter
    it += 1
    preconditionLevel!(z, s.preconditioner, cache.preconditioner, h, r, ws)
    be = it == 1 ? 0.0 : -rowDot(L, z, q) / pqLast
    let be = convert(eltype(p), be)
      forEachCell(exec, rows) do i
        p[i] = z[i] + be * p[i]
      end
    end
    applyOperator!(q, p, L, ws)
    pq = rowDot(L, p, q)
    if !(isfinite(pq) && pq > 0.0)
      fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
      broke = string("(p, A p) is ", pq, ", where it must be positive")
      break
    end
    let al = convert(eltype(x1), rowDot(L, p, r) / pq)
      forEachCell(exec, rows) do i
        x1[i] += al * p[i]
        r[i]  -= al * q[i]
      end
    end
    pqLast = pq
    if it % s.checkEvery == 0 || it == s.maxIter
      resid = rowNorm(s.norm, L, r)
    end
  end
  return it, resid, fail, broke
end

# A K-cycle's coarse correction (Notay & Vassilevski 2008): two
# flexible-CG iterations on the coarse level from zero, each preconditioned by
# a cycle there, which is again a K-cycle below; the coarsest level is solved.
# A level whose residual is zero leaves its correction zero.
function coarseCorrection!(e, r, k::Int, ::KCycle, s, cache, h, ws)
  k == length(h.levels) && return coarsestSolve!(e, cache, h, r)
  L    = h.levels[k]
  exec = L.exec
  rows = rowsOf(L)
  n    = L.width

  m  = mark!(ws)
  rr = alloc!(ws, n);  z = alloc!(ws, n);  p = alloc!(ws, n);  q = alloc!(ws, n)
  for a in (rr, z, p, q)
    fill!(a, zero(eltype(a)))
  end
  forEachCell(exec, rows) do i
    rr[i] = r[i]
  end

  pqLast = 0.0
  for j = 1:2
    fill!(z, zero(eltype(z)))
    multigridCycle!(z, rr, k, s, cache, h, ws; fromZero = true)
    be = j == 1 ? 0.0 : -rowDot(L, z, q) / pqLast
    let be = convert(eltype(p), be)
      forEachCell(exec, rows) do i
        p[i] = z[i] + be * p[i]
      end
    end
    applyOperator!(q, p, L, ws)
    pq = rowDot(L, p, q)
    isfinite(pq) && pq > 0.0 || break
    let al = convert(eltype(e), rowDot(L, p, rr) / pq)
      forEachCell(exec, rows) do i
        e[i]  += al * p[i]
        rr[i] -= al * q[i]
      end
    end
    pqLast = pq
  end

  release!(ws, m)
  return e
end
