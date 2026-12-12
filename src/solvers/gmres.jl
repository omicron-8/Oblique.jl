# Restarted GMRES (Saad & Schultz 1986), right-preconditioned, and its flexible
# form (Saad 1993). An iteration applies the preconditioner and the operator
# once and orthogonalises the result against the basis, so the residual it
# minimises over the basis is the system's own and does not break down; after
# 'restart' iterations, or once the minimised residual looks small enough, the
# guess is updated, the explicit residual is measured in the run's norm, and
# the basis starts again from it. Within a cycle the minimised residual is a
# 2-norm, read in the run's norm through the ratio of the two at the cycle's
# start; only the explicit residual decides that the solve has converged. The flexible form keeps every preconditioned
# vector as well, so the preconditioner may change from one iteration to the
# next. The restart is a type parameter, because the orthogonalisation that
# fuses its inner products returns them as a tuple of that length.

# How a new vector is made orthogonal to the basis. Modified Gram-Schmidt takes
# one inner product, and so one reduction, against each basis vector in turn;
# classical Gram-Schmidt twice takes them all against the vector at once, in
# one fused reduction, and repeats the pass to recover the orthogonality one
# pass loses, two reductions however large the basis.
abstract type Orthogonalisation end

"""
    ModifiedGramSchmidt()

GMRES's orthogonalisation by modified Gram-Schmidt, one reduction per basis
vector: the default.
"""
struct ModifiedGramSchmidt   <: Orthogonalisation end

"""
    ClassicalGramSchmidt2()

GMRES's orthogonalisation by classical Gram-Schmidt applied twice, which fuses
each pass's inner products into one reduction, two an iteration. It is meant
for a device, where reductions cost the most, though on a GH200 it was the
slower of the two.
"""
struct ClassicalGramSchmidt2 <: Orthogonalisation end

"""
    GMRES(; preconditioner = NoPreconditioner(), restart = 30, tol = 1e-10, maxIter = 500,
          norm = MaxNorm(), orthogonalisation = ModifiedGramSchmidt())

Restarted GMRES [SaadSchultz1986](@cite), right preconditioned, so the residual
it minimises is the system's own, for any system. It does not break down, but
with a short restart can stagnate on a hard system, which a longer restart or a
better preconditioner cures. The explicit residual in `norm` decides
convergence. A preconditioner that changes between iterations is refused; use
`FlexibleGMRES`.
"""
struct GMRES{M, P <: LinearSolver, NK <: NormKind, OG <: Orthogonalisation} <: LinearSolver
  preconditioner    :: P
  tol               :: Float64      # relative to the norm of the right-hand side
  maxIter           :: Int64        # iterations over every restart
  norm              :: NK
  orthogonalisation :: OG
end

"""
    FlexibleGMRES(; preconditioner = NoPreconditioner(), restart = 30, tol = 1e-10,
                  maxIter = 500, norm = MaxNorm(), orthogonalisation = ModifiedGramSchmidt())

Flexible GMRES [Saad1993](@cite): GMRES that keeps each preconditioned
direction, and so stays correct when the preconditioner changes from one
iteration to the next, as a K-cycle or an inner Krylov solve does.
"""
struct FlexibleGMRES{M, P <: LinearSolver, NK <: NormKind, OG <: Orthogonalisation} <: LinearSolver
  preconditioner    :: P
  tol               :: Float64
  maxIter           :: Int64
  norm              :: NK
  orthogonalisation :: OG
end

const AnyGMRES{M} = Union{GMRES{M}, FlexibleGMRES{M}}

function checkGMRES(name, restart, maxIter)
  restart >= 1 || error(name, ": restart counts the basis vectors kept, at least one, got ", restart)
  maxIter >= 1 || error(name, ": maxIter must be at least 1, got ", maxIter)
  return
end

function GMRES(; preconditioner = NoPreconditioner(), restart = 30, tol = 1.0e-10,
                 maxIter = 500, norm = MaxNorm(), orthogonalisation = ModifiedGramSchmidt())
  checkGMRES("GMRES", restart, maxIter)
  linearPreconditioner(preconditioner) ||
    error("GMRES needs a preconditioner that is a fixed linear operator, and ",
          nameof(typeof(preconditioner)), " as given changes from one iteration to the ",
          "next. Use FlexibleGMRES.")
  return GMRES{Int64(restart), typeof(preconditioner), typeof(norm), typeof(orthogonalisation)}(
           preconditioner, Float64(tol), Int64(maxIter), norm, orthogonalisation)
end

function FlexibleGMRES(; preconditioner = NoPreconditioner(), restart = 30, tol = 1.0e-10,
                         maxIter = 500, norm = MaxNorm(), orthogonalisation = ModifiedGramSchmidt())
  checkGMRES("FlexibleGMRES", restart, maxIter)
  return FlexibleGMRES{Int64(restart), typeof(preconditioner), typeof(norm), typeof(orthogonalisation)}(
           preconditioner, Float64(tol), Int64(maxIter), norm, orthogonalisation)
end

solverIterations(s::AnyGMRES) =
  error(nameof(typeof(s)), " records what a solve cost on the operator, because a ",
        "solver holding state is not a kernel argument. Read ",
        "'Oblique.solverIterations(integ)' for a run's last solve.")

struct GMRESCache{PC}
  preconditioner :: PC
end

init(s::AnyGMRES) = GMRESCache(init(s.preconditioner))
invalidate!(c::GMRESCache) = invalidate!(c.preconditioner)

deviceRefusal(s::AnyGMRES) = deviceRefusal(s.preconditioner)
appliesGivenOperator(::AnyGMRES) = true
linearPreconditioner(::AnyGMRES) = false

# Inner products of 'w' with the first 'j' columns of 'V', in one reduction,
# summed over the ranks; the tuple's other entries are zero.
function rowDots(op::LinearOperator, V, w, j, ::Val{M}) where {M}
  rows = rowsOf(op)
  part = reduceChunks((a, b) -> ntuple(i -> a[i] + b[i], Val(M)), ntuple(_ -> 0.0, Val(M)),
                      sumExec(operatorExec(op)), length(rows)) do lo, hi, _
    ntuple(Val(M)) do i
      acc = 0.0
      if i <= j
        for k = lo:hi
          c = rows[k]
          acc += V[c, i] * w[c]
        end
      end
      acc
    end
  end
  total = globalSum(operatorComm(op), collect(part))
  return ntuple(i -> total[i], Val(M))
end

# 'w' less the combination of the first 'j' columns of 'V' with coefficients 'h'.
function subtractColumns!(w, V, h::NTuple{M}, j, op) where {M}
  rows = rowsOf(op)
  let h = ntuple(i -> convert(eltype(w), h[i]), Val(M))
    forEachCell(operatorExec(op), eachindex(rows)) do k
      c   = rows[k]
      acc = w[c]
      for i = 1:j
        acc -= h[i] * V[c, i]
      end
      w[c] = acc
    end
  end
  return w
end

# The new vector, column 'j + 1' of 'V', made orthogonal to the first 'j', its
# coefficients written into column 'j' of the Hessenberg matrix 'H'.
function orthogonalise!(::ModifiedGramSchmidt, H, V, j, op, ::Val{M}) where {M}
  w = view(V, :, j + 1)
  rows = rowsOf(op)
  for i = 1:j
    hij = rowDot(op, w, view(V, :, i))
    H[i, j] = hij
    let a = convert(eltype(w), hij), v = view(V, :, i)
      forEachCell(operatorExec(op), eachindex(rows)) do k
        c = rows[k]
        w[c] -= a * v[c]
      end
    end
  end
  return
end

function orthogonalise!(::ClassicalGramSchmidt2, H, V, j, op, m::Val{M}) where {M}
  w = view(V, :, j + 1)
  for i = 1:j
    H[i, j] = 0.0
  end
  for _ = 1:2
    h = rowDots(op, V, w, j, m)
    subtractColumns!(w, V, h, j, op)
    for i = 1:j
      H[i, j] += h[i]
    end
  end
  return
end

# Where the preconditioned vector of iteration 'j' goes: the flexible form
# keeps each one; the other needs one at a time.
preconditionedColumn(::FlexibleGMRES, Z, j) = view(Z, :, j)
preconditionedColumn(::GMRES, Z, j)         = view(Z, :, 1)
preconditionedColumns(s::FlexibleGMRES{M}) where {M} = M
preconditionedColumns(::GMRES)                       = 2

# The guess updated by the basis's combination with coefficients 'y': the
# flexible form combines the kept preconditioned vectors, the other
# preconditions the basis's combination once.
function updateGuess!(x, s::FlexibleGMRES, cache, op, V, Z, y::NTuple{M}, j, ws) where {M}
  rows = rowsOf(op)
  let y = ntuple(i -> convert(eltype(x), y[i]), Val(M))
    forEachCell(operatorExec(op), eachindex(rows)) do k
      c   = rows[k]
      acc = x[c]
      for i = 1:j
        acc += y[i] * Z[c, i]
      end
      x[c] = acc
    end
  end
  return x
end

function updateGuess!(x, s::GMRES, cache, op, V, Z, y::NTuple{M}, j, ws) where {M}
  rows = rowsOf(op)
  u, z = view(Z, :, 1), view(Z, :, 2)
  let y = ntuple(i -> convert(eltype(u), y[i]), Val(M))
    forEachCell(operatorExec(op), eachindex(rows)) do k
      c   = rows[k]
      acc = zero(eltype(u))
      for i = 1:j
        acc += y[i] * V[c, i]
      end
      u[c] = acc
    end
  end
  fill!(z, zero(eltype(z)))
  solveFromZero!(z, s.preconditioner, cache.preconditioner, op, u, ws)
  forEachCell(operatorExec(op), eachindex(rows)) do k
    c = rows[k]
    x[c] += z[c]
  end
  return x
end

function solve!(x, s::AnyGMRES{M}, cache::GMRESCache, op::LinearOperator, b, ws) where {M}
  name = nameof(typeof(s))
  grid = operatorGrid(op)
  rows = rowsOf(op)
  exec = operatorExec(op)
  n    = length(x)
  s.tol >= eps(eltype(x)) ||
    error(name, ": the tolerance ", s.tol, " is below what ", eltype(x), " resolves ",
          "(eps = ", eps(eltype(x)), "), so the solve cannot converge. Ask for one the ",
          "state's float type can reach, such as tol = 1.0e-5 for Float32.")

  mk = mark!(ws)
  V  = alloc!(ws, n, M + 1)
  Z  = alloc!(ws, n, preconditionedColumns(s))
  fill!(V, zero(eltype(V)))
  fill!(Z, zero(eltype(Z)))
  H  = zeros(M + 1, M)
  g  = zeros(M + 1)
  cs = zeros(M)
  sn = zeros(M)

  fail  = SolverFailure()
  broke = ""
  it    = 0
  resid = 0.0
  bnorm = rowNorm(s.norm, op, b)
  if bnorm == 0.0
    forEachCell(exec, eachindex(rows)) do k
      x[rows[k]] = zero(eltype(x))
    end
  else
    target = s.tol * bnorm
    r      = view(V, :, 1)
    residual!(r, op, x, b, ws)
    resid  = rowNorm(s.norm, op, r)
    isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, 0, resid))

    # Collective branch values make every rank leave on the same iteration.
    while resid > target && it < s.maxIter && succeeded(fail)
      beta  = sqrt(rowDot(op, r, r))
      ratio = resid / beta
      let a = convert(eltype(r), 1 / beta)
        forEachCell(exec, eachindex(rows)) do k
          r[rows[k]] *= a
        end
      end
      fill!(g, 0.0)
      g[1] = beta
      j = 0
      while j < M && it < s.maxIter
        j  += 1
        it += 1
        z = preconditionedColumn(s, Z, j)
        fill!(z, zero(eltype(z)))
        solveFromZero!(z, s.preconditioner, cache.preconditioner, op, view(V, :, j), ws)
        applyOperator!(view(V, :, j + 1), z, op, ws)
        orthogonalise!(s.orthogonalisation, H, V, j, op, Val(M))
        w = view(V, :, j + 1)
        hn = sqrt(rowDot(op, w, w))
        H[j+1, j] = hn
        if !isfinite(hn)
          fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
          broke = string("the norm of the new Arnoldi vector is ", hn)
          break
        end
        if hn > 0.0
          let a = convert(eltype(w), 1 / hn)
            forEachCell(exec, eachindex(rows)) do k
              w[rows[k]] *= a
            end
          end
        end
        # The earlier rotations, then a new one zeroing the subdiagonal.
        for i = 1 : j - 1
          t         = cs[i] * H[i, j] + sn[i] * H[i+1, j]
          H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]
          H[i, j]   = t
        end
        den = hypot(H[j, j], H[j+1, j])
        cs[j], sn[j] = den == 0.0 ? (1.0, 0.0) : (H[j, j] / den, H[j+1, j] / den)
        H[j, j]   = den
        H[j+1, j] = 0.0
        g[j+1] = -sn[j] * g[j]
        g[j]   =  cs[j] * g[j]
        # A vanished new vector means the basis holds the solution.
        (hn == 0.0 || ratio * abs(g[j+1]) <= target) && break
      end
      succeeded(fail) || break

      # The basis's coefficients, by back substitution.
      y = zeros(M)
      for i = j:-1:1
        t = g[i]
        for l = i + 1 : j
          t -= H[i, l] * y[l]
        end
        y[i] = t / H[i, i]
      end
      updateGuess!(x, s, cache, op, V, Z, ntuple(i -> y[i], Val(M)), j, ws)
      residual!(r, op, x, b, ws)
      resid = rowNorm(s.norm, op, r)
      isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, it, resid))
    end
    if succeeded(fail) && !(resid <= target)
      fail = SolverFailure(SOLVER_NOT_CONVERGED, it, resid)
    end
  end

  recordSolve!(op, it, resid)
  release!(ws, mk)
  checkFailure(grid, fail, string(name), broke)
  return
end
