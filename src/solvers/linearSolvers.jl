
# Linear solvers for implicit marching schemes. Distributed and device solves
# use a matrix-free operator built from the explicit path's operator. The
# interface is in docs/src/developer/architecture.md, the cost in
# docs/src/methods/solvers.md:
#
#   applyOperator!(y, x, op, ws)   required: y = M*x on the operator's rows,
#                                  refreshing x's halo first.
#   operatorDiagonal(op)           required: diag(M), per cell.
#   rowsOf(op)                     required: the cells with an equation.
#   operatorGrid(op)               required: for collectives/ownership.
#   operatorComm(op)               optional: the ranks its reductions run over,
#                                  by default the grid's; an operator with no
#                                  grid states its own.
#   exchangeOperatorHalo!(op, x, ws) optional: refresh x's halo, by default the
#                                  grid's; an operator whose rows are not the
#                                  grid's cells states its own.
#   gaussSeidelSweep!(...)         optional: one matrix-free Gauss-Seidel/SOR
#                                  sweep; without it, GaussSeidel sweeps the
#                                  assembled matrix.
#   assembleOperator(op)           optional: the operator as a sparse matrix.
#
# Solver and preconditioner are one interface, solve!(x, solver, cache, op, b, ws).
# A solver is an immutable strategy; what it keeps for an operator, such as a
# factorisation, is in its cache, from 'init(solver)'.
#
# Every iterative-solver exit is collective. Record SolverFailure values and
# raise through checkFailure so one rank cannot leave its peers blocked.

using LinearAlgebra
using SparseArrays


# Norm used by stopping tests, selected by dispatch.
abstract type NormKind end

"""
    MaxNorm()

The largest absolute residual over the rows: a Krylov solver's default stopping
norm, exact on any rank count.
"""
struct MaxNorm <: NormKind end

"""
    TwoNorm()

The Euclidean norm of the residual, the usual one in the literature. Its sum
rounds differently on different rank counts.
"""
struct TwoNorm <: NormKind end

"""
    ScaledMaxNorm()

The largest of each row's residual over its diagonal: an estimate of each row's
error rather than its imbalance, so a row whose coefficients are small counts as
much as any. A pressure equation beside a cut cell with very little fluid has
rows far smaller than the rest, which the plain norm leaves unconverged. Exact
on any rank count.
"""
struct ScaledMaxNorm <: NormKind end


# Interface fallbacks that name missing methods before entering a solver.

applyOperator!(y, x, op::LinearOperator, ws) =
  error("applyOperator! is not implemented for $(typeof(op)): a linear operator ",
        "must be able to apply itself.")

operatorDiagonal(op::LinearOperator) =
  error("operatorDiagonal is not implemented for $(typeof(op)): every ",
        "stationary method and every Jacobi preconditioner needs the diagonal.")

rowsOf(op::LinearOperator) =
  error("rowsOf is not implemented for $(typeof(op)): an operator must say ",
        "which cells it states an equation for.")

operatorGrid(op::LinearOperator) =
  error("operatorGrid is not implemented for $(typeof(op)): the solvers reduce ",
        "over the grid's ranks and need to reach its communicator.")

exchangeOperatorHalo!(op::LinearOperator, x, ws) =
  exchangeHalo!(operatorGrid(op), x, ws, operatorExec(op))

operatorComm(op::LinearOperator) = communicator(operatorGrid(op))

sweep!(x, op::LinearOperator, b, omega, ws) =
  error("sweep! is not implemented for $(typeof(op)): it has no matrix-free ",
        "Gauss-Seidel sweep, so GaussSeidel sweeps its assembled matrix instead.")

assembleOperator(op::LinearOperator) =
  error("assembleOperator is not implemented for $(typeof(op)), so DirectLU ",
        "and BlockLU cannot be used with it.")

# The same operator's WHOLE system rather than its two-point part, for a solver
# built with 'wide = true'. It is a separate method for the reason the two
# assemblies are separate functions: the two-point one is what a
# deferred correction uses as its 'N', so widening it in place would erase that
# path instead of adding one. An operator that has not said cannot be asked,
# rather than quietly answering with the narrow system.
assembleWideOperator(op::LinearOperator) =
  error("assembleWideOperator is not implemented for $(typeof(op)), so ",
        "DirectLU(wide = true) and BlockLU(wide = true) cannot be used with ",
        "it. A wide assembly has to state every term the apply carries, which ",
        "is not something every operator can put in a sparsity pattern.")


# Vector operations cover operator-owned rows only, excluding duplicate halos
# and cells without equations.

# A SUM over rows, and therefore the one thing in this file whose answer depends
# on how the backend chunks: float addition is not associative, and 'reduceChunks'
# combines partials in chunk order. A device chunks differently from a host by
# design, so a solver steered by this cannot reproduce a serial one bit for
# bit -- which is why the 'BiCGStab' device row is held to a tolerance and the
# 'Jacobi' one, which has no reduction at all, is not. It accumulates in
# Float64 whatever the vectors' float type: the solver's scalars are Float64,
# like the clock, and are taken in the vectors' type where they update one.
function rowDot(op::LinearOperator, a, b)
  rows = rowsOf(op)
  s = reduceChunks(+, 0.0, sumExec(operatorExec(op)), length(rows)) do lo, hi, _
    acc = 0.0
    for k = lo:hi
      c = rows[k]
      acc += a[c] * b[c]
    end
    acc
  end
  return globalSum(operatorComm(op), s)
end

# 'max' is exact and associative, so this one IS chunk-independent. Being exact,
# it is taken in the vector's float type and returned as the solver's Float64.
function rowNorm(::MaxNorm, op::LinearOperator, r)
  rows = rowsOf(op)
  m = reduceChunks(max, zero(eltype(r)), operatorExec(op), length(rows)) do lo, hi, _
    acc = zero(eltype(r))
    for k = lo:hi
      acc = max(acc, abs(r[rows[k]]))
    end
    acc
  end
  return globalMax(operatorComm(op), Float64(m))
end

function rowNorm(::ScaledMaxNorm, op::LinearOperator, r)
  rows = rowsOf(op)
  d    = operatorDiagonal(op)
  m = reduceChunks(max, zero(eltype(r)), operatorExec(op), length(rows)) do lo, hi, _
    acc = zero(eltype(r))
    for k = lo:hi
      c   = rows[k]
      acc = max(acc, abs(r[c] / d[c]))
    end
    acc
  end
  return globalMax(operatorComm(op), Float64(m))
end

# A sum again, so 'rowDot''s note applies.
function rowNorm(::TwoNorm, op::LinearOperator, r)
  rows = rowsOf(op)
  s = reduceChunks(+, 0.0, sumExec(operatorExec(op)), length(rows)) do lo, hi, _
    acc = 0.0
    for k = lo:hi
      c = rows[k]
      acc += r[c] * r[c]
    end
    acc
  end
  return sqrt(globalSum(operatorComm(op), s))
end

# Residual r = b - M*x, requiring one operator application and halo exchange.
function residual!(r, op::LinearOperator, x, b, ws)
  applyOperator!(r, x, op, ws)
  rows = rowsOf(op)
  forEachCell(operatorExec(op), eachindex(rows)) do k
    c = rows[k]
    r[c] = b[c] - r[c]
  end
  return
end


# Linear solvers.

# What a solver keeps for the operator it solves with. Caches nest as solvers
# do: a preconditioner's and an inner solver's are inside their outer solver's.
# When the operator is rebuilt, 'invalidate!' drops what was derived from it.
init(::LinearSolver) = NoCache()
invalidate!(::NoCache) = nothing

# Where a solver's own per-row loops run. An operator that has not said is
# host control flow, which is the safe direction and what every assembled
# solver wants anyway.
operatorExec(op::LinearOperator) = SerialExec()

# What an iterative solve COST, recorded where the caller can read it. A solver
# is a strategy and a strategy holds no state -- the marching scheme carries it
# as a type parameter, and a mutable one is not a kernel argument. The
# operator is the one object the caller and the solver both hold; one that does
# not record is not asked to.
recordSolve!(::LinearOperator, iterations, residual) = nothing
solverIterations(op::LinearOperator) = 0

# No operator has been built yet, so no solve has happened. A driver's first
# diagnostic callback runs before the first 'advance!' and asks anyway.
solverIterations(::Nothing) = 0

# The cache of a scheme that solves no system.
solverIterations(::NoCache) = 0

# Number of iterations in the last solve; zero for direct solvers.
solverIterations(s::LinearSolver) = 0

# Whether the solver's answer is the system the operator STATES, rather than an
# approximation of it. There are two ways to be true and both are here: reaching
# the operator only through applyOperator!, which carries every term it has, or
# assembling the whole of it, which the factorising solvers can be asked to do
# ('wide = true'). Assembly and sweep methods otherwise approximate terms that are
# valid in a preconditioner but not in a top-level solve.
# Default to false so undeclared solvers are rejected.
appliesGivenOperator(s::LinearSolver) = false

# ...and whether it gets there by ASSEMBLING that system, which is the one thing
# a deferred correction may not wrap: its inner solver is meant to be a cheaper
# 'N', and one that assembles 'M' leaves the outer iteration nothing to do.
assemblesWideSystem(s::LinearSolver) = false

# Whether a solver, as a preconditioner from zero, is symmetric, which
# conjugate gradients need: damped Jacobi and Chebyshev are polynomials in
# D^-1 M, and Gauss-Seidel is when each forward sweep is followed by a backward
# one. A preconditioner that is not linear is symmetric when it approximates a
# symmetric operator, as a K-cycle does.
symmetricPreconditioner(::LinearSolver) = false

# Whether a solver, as a preconditioner from zero, is a fixed linear operator.
# A Krylov method, or a cycle with one inside, steers by inner products of
# what it is given, so it changes from one application to the next, and only a
# flexible method ('FlexibleCG', 'GCR') stays correct around it.
linearPreconditioner(::LinearSolver) = true

# Why a solver cannot run on a device, or nothing when it can. A solver that
# only applies the operator and reduces runs where its loops do; a
# factorisation or a sweep is host code that walks the system row by row, and
# a run on a device refuses it by name at its start ('checkDeviceScheme')
# rather than meeting a device array one element at a time.
deviceRefusal(::LinearSolver) = nothing


"""
    NoPreconditioner()

No preconditioning: a Krylov solver's default.
"""
struct NoPreconditioner <: LinearSolver end

appliesGivenOperator(::NoPreconditioner) = true    # it reads no operator at all
symmetricPreconditioner(::NoPreconditioner) = true

function solve!(x, ::NoPreconditioner, ::NoCache, op::LinearOperator, b, ws)
  rows = rowsOf(op)
  forEachCell(operatorExec(op), eachindex(rows)) do k
    c = rows[k]
    x[c] = b[c]
  end
  return
end


# Factorising solvers assemble owned rows, factorise, then substitute.
#
#   DirectLU  the whole DOMAIN, hence the exact solve, one rank only.
#   BlockLU   the local block with the halo held at zero: restricted additive
#             Schwarz, a preconditioner whose convergence depends on the
#             decomposition.
#
# The factors of the operator the cache was last invalidated for, made on the
# first solve after that.
# UMFPACK factorises Float64 only, so a solve in another float type goes
# through two Float64 vectors kept with the factors.
mutable struct FactorizationCache
  factored :: Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{Float64,Int64}}
  scratch  :: Union{Nothing, NTuple{2,Vector{Float64}}}
end

invalidate!(c::FactorizationCache) = (c.factored = nothing; return)

"""
    DirectLU(; wide = false)

An LU factorisation of the assembled matrix, by UMFPACK, made at the first solve
and kept until the step, the mesh, the model or a condition changes; each step
is then a substitution. It solves exactly, on one rank and on the host.

The assembled matrix is an operator's two-point part. Where the operator carries
a correction beyond it, a corrected face gradient's, `wide = true` assembles the
whole operator instead, the correction's weights in the matrix, so a corrected
step is one solve: worth it in 2D, where only cut and refinement faces widen, a
judgement in 3D, where the factors fill in.
"""
struct DirectLU <: LinearSolver
  wide :: Bool
end

DirectLU(; wide = false) = DirectLU(wide)

"""
    BlockLU(; wide = false)

The LU factorisation of each rank's own rows, its halo held at zero: restricted
additive Schwarz, a preconditioner whose effect depends on the decomposition.
On one rank it is `DirectLU`. `wide` as for `DirectLU`.
"""
struct BlockLU <: LinearSolver
  wide :: Bool
end

BlockLU(; wide = false) = BlockLU(wide)

init(::DirectLU) = FactorizationCache(nothing, nothing)
init(::BlockLU)  = FactorizationCache(nothing, nothing)

appliesGivenOperator(s::DirectLU) = s.wide
appliesGivenOperator(s::BlockLU)  = s.wide
assemblesWideSystem(s::DirectLU)  = s.wide
assemblesWideSystem(s::BlockLU)   = s.wide
deviceRefusal(s::Union{DirectLU,BlockLU}) =
  string(nameof(typeof(s)), " factorises the assembled system on the host; on a device, ",
         "solve with ConjugateGradient for a symmetric system, such as the pressure, or ",
         "BiCGStab or GMRES for any, preconditioned with AggregationAMG, Jacobi or Chebyshev.")

function factoredSolve!(x, cache::FactorizationCache, op::LinearOperator, b, ws,
                        wide::Bool)
  if cache.factored === nothing
    A = wide ? assembleWideOperator(op) : assembleOperator(op)
    cache.factored = lu(foldOwnHalo(A, operatorGrid(op)))
  end

  # Zero right-hand sides for halo and unused identity rows. Halo zero values
  # define the restricted additive-Schwarz local block.
  m   = mark!(ws)
  rhs = alloc!(ws, length(x))
  fill!(rhs, 0.0)
  for c in rowsOf(op)
    rhs[c] = b[c]
  end

  # Use ldiv! to avoid allocating and copying a new solution vector.
  if eltype(x) === Float64
    ldiv!(x, cache.factored, rhs)
  else
    n = length(x)
    if cache.scratch === nothing || length(cache.scratch[1]) != n
      cache.scratch = (zeros(n), zeros(n))
    end
    rhs64, x64 = cache.scratch
    copyto!(rhs64, rhs)
    ldiv!(x64, cache.factored, rhs64)
    copyto!(x, x64)
  end

  release!(ws, m)
  return
end

# A halo cell holding a cell this rank owns, as the copies across a periodic
# side do, is that cell. Its column moves onto the owned cell's, so the system
# couples across the periodic side as a decomposed one couples through its
# halo, and its row stays the identity, the copy filled by the next exchange.
# Without it a one-rank periodic grid is factorised with its halo held at zero.
function foldOwnHalo(A::SparseMatrixCSC, grid)
  isDecomposed(grid) || return A
  id      = grid.partition.globalCell
  ownedOf = Dict(id[c] => c for c = 1 : grid.nCells if isOwned(grid, c))
  target  = collect(1 : size(A, 2))
  for c = 1 : grid.nCells
    grid.cellType[c] === HALO && (target[c] = get(ownedOf, id[c], c))
  end
  target == 1 : size(A, 2) && return A
  I, J, V = findnz(A)
  for k in eachindex(J)
    grid.cellType[I[k]] === HALO || (J[k] = target[J[k]])
  end
  return sparse(I, J, V, size(A)...)
end

function solve!(x, s::DirectLU, cache::FactorizationCache, op::LinearOperator, b, ws)
  nRanks(operatorGrid(op)) > 1 &&
    error("DirectLU factorises the whole system, which one rank cannot do when ",
          "the domain is decomposed: it would silently solve its own block with ",
          "the halo held at zero. Use ConjugateGradient for a symmetric system, such as ",
          "the pressure, or BiCGStab or GMRES for any, preconditioned with ",
          "AggregationAMG, BlockLU or Jacobi.")
  factoredSolve!(x, cache, op, b, ws, s.wide)
  return
end

solve!(x, s::BlockLU, cache::FactorizationCache, op::LinearOperator, b, ws) =
  factoredSolve!(x, cache, op, b, ws, s.wide)


"""
    Jacobi(; nSweeps = 1, omega = 1.0)

`nSweeps` damped Jacobi sweeps, `x = x + omega D^-1 (b - M x)`, with no
convergence test. With no reduction it gives a decomposed run the serial answer
bit for bit, which makes it the reference for verification; one sweep from zero
is diagonal preconditioning.
"""
struct Jacobi <: LinearSolver
  nSweeps :: Int64
  omega   :: Float64
end

Jacobi(; nSweeps = 1, omega = 1.0) = Jacobi(nSweeps, omega)

solverIterations(s::Jacobi) = s.nSweeps

# An inexact diagonal changes convergence speed, not the fixed point Mx = b.
appliesGivenOperator(::Jacobi) = true
symmetricPreconditioner(::Jacobi) = true

function solve!(x, s::Jacobi, ::NoCache, op::LinearOperator, b, ws)
  d     = operatorDiagonal(op)
  rows  = rowsOf(op)
  exec  = operatorExec(op)
  omega = convert(eltype(x), s.omega)     # a body captures what it reads

  m = mark!(ws)
  y = alloc!(ws, length(x))

  for _ = 1:s.nSweeps
    applyOperator!(y, x, op, ws)          # exchanges the halo of x
    # A row is one cell and every row is distinct, so the writes are disjoint.
    forEachCell(exec, eachindex(rows)) do k
      c = rows[k]
      x[c] += omega * (b[c] - y[c]) / d[c]
    end
  end

  release!(ws, m)
  return
end

# A solve from a zero start, which a caller that has just zeroed 'x' asks for:
# by default the solve itself, and for 'Jacobi' its first sweep in closed form,
# 'x = 0 + omega b / d', the sweep's own arithmetic at x = 0, the sign of every
# zero included, with no apply and no halo exchange.
solveFromZero!(x, s::LinearSolver, cache, op::LinearOperator, b, ws) = solve!(x, s, cache, op, b, ws)

function solveFromZero!(x, s::Jacobi, cache::NoCache, op::LinearOperator, b, ws)
  s.nSweeps == 0 && return
  d     = operatorDiagonal(op)
  rows  = rowsOf(op)
  omega = convert(eltype(x), s.omega)
  forEachCell(operatorExec(op), eachindex(rows)) do k
    c = rows[k]
    x[c] = zero(eltype(x)) + omega * b[c] / d[c]
  end
  s.nSweeps > 1 && solve!(x, Jacobi(s.nSweeps - 1, s.omega), cache, op, b, ws)
  return
end


"""
    Gershgorin()

`Chebyshev`'s upper bound by Gershgorin's theorem: the largest of each row's
absolute sum over its diagonal, which bounds the spectrum of the diagonally
scaled operator.
"""
struct Gershgorin end

"""
    Chebyshev(; degree = 2, ratio = 4.0, upper = Gershgorin())

The Chebyshev polynomial of degree `degree` in the diagonally scaled operator
`D^-1 M` that is smallest over `[upper/ratio, upper]`, applied from the guess
[Saad2003](@cite). It takes no inner product, so at a fixed degree it is a fixed
linear operator, reproducible on any rank count, and needs nothing but applies.

As a multigrid smoother, its default use, the interval is the upper three
quarters of the spectrum, which aggregates of about four cells do not
represent. Alone it needs `ratio` near the system's condition number and a
degree near its square root. `upper` is `Gershgorin()` or a number, which must
bound the spectrum: the polynomial grows outside the interval.
"""
struct Chebyshev{U} <: LinearSolver
  degree :: Int64
  ratio  :: Float64
  upper  :: U
end

function Chebyshev(; degree = 2, ratio = 4.0, upper = Gershgorin())
  degree >= 1  || error("Chebyshev: the degree must be at least 1, got ", degree)
  ratio > 1    || error("Chebyshev: the ratio of the bounds must exceed 1, got ", ratio)
  upper isa Gershgorin || upper > 0 ||
    error("Chebyshev: the upper bound must be positive, got ", upper)
  return Chebyshev(Int64(degree), Float64(ratio), upper isa Gershgorin ? upper : Float64(upper))
end

solverIterations(s::Chebyshev) = s.degree

# The residual is the operator's own apply, so the fixed point is its system.
appliesGivenOperator(::Chebyshev) = true
symmetricPreconditioner(::Chebyshev) = true

# The upper bound of the operator last solved with, current while 'current'
# holds.
mutable struct ChebyshevCache
  operator :: Any
  upper    :: Float64
  current  :: Bool
end

init(::Chebyshev) = ChebyshevCache(nothing, 0.0, false)
invalidate!(c::ChebyshevCache) = (c.current = false; return)

upperBound(::Gershgorin, op::LinearOperator) = gershgorinBound(op)
upperBound(upper::Float64, ::LinearOperator) = upper

# An upper bound on the real part of every eigenvalue of D^-1 M, the largest
# of each row's absolute sum over its diagonal, from the assembled rows on the
# host and reduced over the ranks; a maximum, so exact on any rank count. An
# operator whose apply carries a term its assembly does not is bounded by the
# assembly.
function gershgorinBound(op::LinearOperator)
  At = sparse(transpose(assembleOperator(op)))
  vals, cols = nonzeros(At), rowvals(At)
  bound = 0.0
  for c in Array(rowsOf(op))
    total, d = 0.0, 0.0
    for p in nzrange(At, c)
      total += abs(vals[p])
      cols[p] == c && (d += vals[p])
    end
    bound = max(bound, total / abs(d))
  end
  return globalMax(operatorComm(op), bound)
end

function solve!(x, s::Chebyshev, cache::ChebyshevCache, op::LinearOperator, b, ws)
  if cache.operator !== op || !cache.current
    cache.upper    = upperBound(s.upper, op)
    cache.operator = op
    cache.current  = true
  end
  upper = cache.upper
  lower = upper / s.ratio
  theta = (upper + lower) / 2              # the interval's centre
  delta = (upper - lower) / 2              # ...and half its width
  sigma = theta / delta

  d    = operatorDiagonal(op)
  rows = rowsOf(op)
  exec = operatorExec(op)
  m = mark!(ws)
  r = alloc!(ws, length(x))
  p = alloc!(ws, length(x))

  residual!(r, op, x, b, ws)
  let a = convert(eltype(x), 1 / theta)
    forEachCell(exec, eachindex(rows)) do k
      c = rows[k]
      p[c] = a * r[c] / d[c]
    end
  end
  rho = 1 / sigma
  for k = 1:s.degree
    forEachCell(exec, eachindex(rows)) do j
      c = rows[j]
      x[c] += p[c]
    end
    k == s.degree && break
    residual!(r, op, x, b, ws)
    rhoNew = 1 / (2 * sigma - rho)
    let a = convert(eltype(x), rhoNew * rho), e = convert(eltype(x), 2 * rhoNew / delta)
      forEachCell(exec, eachindex(rows)) do j
        c = rows[j]
        p[c] = a * p[c] + e * r[c] / d[c]
      end
    end
    rho = rhoNew
  end

  release!(ws, m)
  return
end


"""
    GaussSeidel(; nSweeps = 1, omega = 1.0, symmetric = false)

`nSweeps` Gauss-Seidel sweeps, successive over-relaxation with `omega > 1`, and
with `symmetric` a backward sweep after each forward one, which makes it a
symmetric preconditioner. An operator that states a matrix-free sweep is swept
so, any other through its assembled matrix. Decomposed, the halo is held during
a sweep, so the result depends on the rank count. It runs on the host.
"""
struct GaussSeidel <: LinearSolver
  nSweeps   :: Int64
  omega     :: Float64
  symmetric :: Bool
end

deviceRefusal(::GaussSeidel) =
  string("GaussSeidel's sweep is sequential host code; on a device, solve with BiCGStab or ",
         "GMRES, preconditioned with AggregationAMG, Jacobi or Chebyshev.")

GaussSeidel(; nSweeps = 1, omega = 1.0, symmetric = false) =
  GaussSeidel(nSweeps, omega, symmetric)

solverIterations(s::GaussSeidel) = s.nSweeps
symmetricPreconditioner(s::GaussSeidel) = s.symmetric

# The assembled matrix by rows, as its transpose, made on the first sweep after
# the cache was last invalidated, and the operator's rows on the host.
mutable struct GaussSeidelCache
  byRows :: Union{Nothing, SparseMatrixCSC{Float64,Int64}}
  rows   :: Vector{Int64}
end

init(::GaussSeidel) = GaussSeidelCache(nothing, Int64[])
invalidate!(c::GaussSeidelCache) = (c.byRows = nothing; return)

function solve!(x, s::GaussSeidel, cache::GaussSeidelCache, op::LinearOperator, b, ws)
  for _ = 1:s.nSweeps
    gaussSeidelSweep!(x, op, b, s.omega, false, cache, ws)
    s.symmetric && gaussSeidelSweep!(x, op, b, s.omega, true, cache, ws)
  end
  return
end

# One sweep over the operator's rows, forward or backward, through its
# assembled matrix: x_c moves by omega times the step to the value its row
# gives with every other entry held at its latest value.
function gaussSeidelSweep!(x, op::LinearOperator, b, omega, backward::Bool,
                           cache::GaussSeidelCache, ws)
  if cache.byRows === nothing
    cache.byRows = sparse(transpose(assembleOperator(op)))
    cache.rows   = Array(rowsOf(op))
  end
  exchangeOperatorHalo!(op, x, ws)

  byRows, rows = cache.byRows, cache.rows
  vals, cols   = nonzeros(byRows), rowvals(byRows)
  order = backward ? (length(rows):-1:1) : (1:1:length(rows))
  for k in order
    c = rows[k]
    acc, d = Float64(b[c]), 0.0
    for p in nzrange(byRows, c)
      j = cols[p]
      j == c ? (d += vals[p]) : (acc -= vals[p] * x[j])
    end
    x[c] += omega * (acc / d - x[c])
  end
  return
end


"""
    BiCGStab(; preconditioner = NoPreconditioner(), tol = 1e-10, maxIter = 500,
             norm = MaxNorm(), checkEvery = 1)

The stabilised biconjugate gradient method [vanderVorst1992](@cite),
preconditioned, for any system. It stops when the residual in `norm` falls below
`tol` times the right-hand side's, or after `maxIter` iterations, checking every
`checkEvery`. Any solver with a fixed effect preconditions it; a flexible
preconditioner, such as a K-cycle, is refused.

Where its residual has become orthogonal to the initial one, so that `(r0, r)`
or `(r0, A p)` is exactly zero, it restarts from the current iterate with the
current residual in place of the initial one; a second breakdown before an
iteration completes is raised.
"""
struct BiCGStab{P <: LinearSolver, NK <: NormKind} <: LinearSolver
  preconditioner  :: P
  tol             :: Float64      # relative to the norm of the right-hand side
  maxIter         :: Int64
  norm            :: NK
  checkEvery      :: Int64
end

function BiCGStab(; preconditioner = NoPreconditioner(), tol = 1.0e-10,
                    maxIter = 500, norm = MaxNorm(), checkEvery = 1)
  # checkEvery is used as a modulus and must be positive.
  checkEvery >= 1 || error("BiCGStab: checkEvery must be at least 1, got ", checkEvery)
  maxIter    >= 1 || error("BiCGStab: maxIter must be at least 1, got ", maxIter)
  linearPreconditioner(preconditioner) ||
    error("BiCGStab needs a preconditioner that is a fixed linear operator, and ",
          nameof(typeof(preconditioner)), " as given changes from one iteration to the ",
          "next. Use a flexible method, FlexibleCG for a symmetric system or GCR.")

  return BiCGStab(preconditioner, Float64(tol), Int64(maxIter), norm,
                  Int64(checkEvery))
end

solverIterations(::BiCGStab) =
  error("BiCGStab records what a solve cost on the operator, because a solver ",
        "holding state is not a kernel argument. Read 'Oblique.solverIterations(integ)' ",
        "for a run's last solve.")

struct BiCGStabCache{PC}
  preconditioner :: PC
end

init(s::BiCGStab) = BiCGStabCache(init(s.preconditioner))
invalidate!(c::BiCGStabCache) = invalidate!(c.preconditioner)

deviceRefusal(s::BiCGStab) = deviceRefusal(s.preconditioner)

# Build the Krylov space only through applyOperator!; preconditioners may approximate.
appliesGivenOperator(::BiCGStab) = true
linearPreconditioner(::BiCGStab) = false

# A right-hand side whose norm is below this is solved scaled by it: a flow
# with nothing to drive a component, such as the velocity across a laminar
# periodic channel, leaves it a round-off that decays step by step.
const TINY_RIGHT_HAND_SIDE = 1.0e-100

# 'M x = b' solved as 'M (x / beta) = b / beta', 'beta' the norm of 'b'.
function scaledSolve!(x, s, cache, op, b, beta, ws)
  exec = operatorExec(op)
  m    = mark!(ws)
  bs   = alloc!(ws, length(b))
  T    = eltype(x)
  down, up = convert(T, 1 / beta), convert(T, beta)
  forEachCell(exec, eachindex(bs)) do i
    bs[i] = b[i] * down
    x[i]  = x[i] * down
  end
  solve!(x, s, cache, op, bs, ws)
  forEachCell(exec, eachindex(bs)) do i
    x[i] = x[i] * up
  end
  release!(ws, m)
  return
end

# BiCGStab's state at the start of a solve, with the residual 'r' as the
# initial one: the shadow residual 'rh' is 'r', and the search direction 'p'
# and its image 'v' are zero.
function restartShadow!(rh, p, v, r, rows, exec)
  forEachCell(exec, eachindex(rows)) do k
    c = rows[k]
    rh[c] = r[c]
    p[c]  = zero(eltype(p))
    v[c]  = zero(eltype(v))
  end
  return
end

function solve!(x, s::BiCGStab, cache::BiCGStabCache, op::LinearOperator, b, ws)
  grid = operatorGrid(op)
  rows = rowsOf(op)
  exec = operatorExec(op)
  n    = length(x)

  # A relative residual below one ulp of the state's type cannot be reached, and
  # the iteration would run to 'maxIter' saying only that it did not converge.
  # Every rank holds the same tolerance and type, so every rank refuses.
  s.tol >= eps(eltype(x)) ||
    error("BiCGStab: the tolerance ", s.tol, " is below what ", eltype(x), " resolves ",
          "(eps = ", eps(eltype(x)), "), so the solve cannot converge. Ask for one the ",
          "state's float type can reach, such as tol = 1.0e-5 for Float32.")

  m = mark!(ws)
  r  = alloc!(ws, n);  rh = alloc!(ws, n);  p = alloc!(ws, n);  v = alloc!(ws, n)
  sv = alloc!(ws, n);  t  = alloc!(ws, n);  y = alloc!(ws, n);  z = alloc!(ws, n)

  # Zero rows not written by the solver because local-block preconditioners read them.
  for a in (r, rh, p, v, sv, t, y, z)
    fill!(a, 0.0)
  end

  bnorm = rowNorm(s.norm, op, b)
  if bnorm == 0.0
    # Mx = 0 has x = 0; return immediately for a zero right-hand side.
    forEachCell(exec, eachindex(rows)) do k
      x[rows[k]] = 0.0
    end
    recordSolve!(op, 0, 0.0)
    release!(ws, m)
    return
  end
  if bnorm < TINY_RIGHT_HAND_SIDE
    # The iteration's inner products go as the right-hand side squared and would
    # underflow, taken for a breakdown: solve the system scaled to a unit one.
    release!(ws, m)
    scaledSolve!(x, s, cache, op, b, bnorm, ws)
    return
  end
  target = s.tol * bnorm

  residual!(r, op, x, b, ws)
  forEachCell(exec, eachindex(rows)) do k
    c = rows[k]
    rh[c] = r[c]
  end
  resid = rowNorm(s.norm, op, r)

  fail  = SolverFailure()
  broke = ""                                       # which coefficient broke down
  rho   = 1.0
  alpha = 1.0
  omega = 1.0
  it    = 0
  restarted = false                                # no iteration completed since a restart

  # Check finiteness explicitly because NaN comparisons do not enter the loop.
  isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, 0, resid))

  # Collective branch values make every rank leave on the same iteration.
  while resid > target && it < s.maxIter && succeeded(fail)
    it += 1
    check = (it % s.checkEvery == 0) || it == s.maxIter

    rhoNew = rowDot(op, rh, r)
    if isfinite(rhoNew) && abs(rhoNew) < floatmin() && !restarted
      # The residual is orthogonal to the initial one to the last bit, which no
      # summation order resolves: start again from here.
      restartShadow!(rh, p, v, r, rows, exec)
      rho, alpha, omega, restarted = 1.0, 1.0, 1.0, true
      rhoNew = rowDot(op, rh, r)
    end
    if !isfinite(rhoNew) || abs(rhoNew) < floatmin()
      fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
      broke = string("rho = (r0, r) is ", rhoNew)
      break
    end

    beta = (rhoNew / rho) * (alpha / omega)
    rho  = rhoNew
    # 'let' so the closure binds this iteration's values: a captured name that
    # the loop reassigns is a box, which allocates.
    let be = convert(eltype(p), beta), om = convert(eltype(p), omega)
      forEachCell(exec, eachindex(rows)) do k
        c = rows[k]
        p[c] = r[c] + be * (p[c] - om * v[c])
      end
    end

    fill!(y, 0.0)                                  # a preconditioner solves from zero
    solveFromZero!(y, s.preconditioner, cache.preconditioner, op, p, ws)
    applyOperator!(v, y, op, ws)

    rv = rowDot(op, rh, v)
    if isfinite(rv) && rv == 0.0 && !restarted
      restartShadow!(rh, p, v, r, rows, exec)
      rho, alpha, omega, restarted = 1.0, 1.0, 1.0, true
      continue
    end
    if !isfinite(rv) || rv == 0.0
      fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
      broke = string("(r0, v), the denominator of alpha, is ", rv)
      break
    end
    alpha = rho / rv

    let al = convert(eltype(sv), alpha)
      forEachCell(exec, eachindex(rows)) do k
        c = rows[k]
        sv[c] = r[c] - al * v[c]
      end
    end

    if check
      # Optional half-step convergence exit.
      snorm = rowNorm(s.norm, op, sv)
      if snorm <= target
        let al = convert(eltype(x), alpha)
          forEachCell(exec, eachindex(rows)) do k
            c = rows[k]
            x[c] += al * y[c]
            r[c]  = sv[c]
          end
        end
        resid = snorm
        break
      end
    end

    fill!(z, 0.0)
    solveFromZero!(z, s.preconditioner, cache.preconditioner, op, sv, ws)
    applyOperator!(t, z, op, ws)

    ts    = rowDot(op, t, sv)
    tt    = rowDot(op, t, t)
    omega = (isfinite(ts) && isfinite(tt) && tt != 0.0) ? ts / tt : 0.0

    if omega == 0.0
      # If t vanishes or is orthogonal to s, keep the valid alpha half-step and
      # let the residual determine convergence.
      let al = convert(eltype(x), alpha)
        forEachCell(exec, eachindex(rows)) do k
          c = rows[k]
          x[c] += al * y[c]
          r[c]  = sv[c]
        end
      end
      resid = rowNorm(s.norm, op, r)
      if resid > target
        fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
        broke = string("omega = (t, s) / (t, t) is 0, from (t, s) = ", ts, " and (t, t) = ", tt)
      end
      break
    end

    let al = convert(eltype(x), alpha), om = convert(eltype(x), omega)
      forEachCell(exec, eachindex(rows)) do k
        c = rows[k]
        x[c] += al * y[c] + om * z[c]
        r[c]  = sv[c] - om * t[c]
      end
    end

    resid = check ? rowNorm(s.norm, op, r) : resid
    isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, it, resid))
    restarted = false
  end

  # Negate the successful comparison so a non-finite residual is reported.
  if succeeded(fail) && !(resid <= target)
    fail = SolverFailure(SOLVER_NOT_CONVERGED, it, resid)
  end

  recordSolve!(op, it, resid)

  release!(ws, m)

  # Check failures after releasing the arena.
  checkFailure(grid, fail, "BiCGStab", broke)
  return
end


"""
    GCR(; preconditioner = NoPreconditioner(), restart = 20, tol = 1e-10, maxIter = 500,
        norm = MaxNorm())

The generalised conjugate residual method [EisenstatElmanSchultz1983](@cite),
restarted every `restart` directions: each preconditioned residual is made
orthogonal to the stored directions' images and the step minimises the
residual over them. It needs no symmetry, and stays correct when the
preconditioner changes from one iteration to the next, as a K-cycle does.
"""
struct GCR{P <: LinearSolver, NK <: NormKind} <: LinearSolver
  preconditioner :: P
  restart        :: Int64
  tol            :: Float64      # relative to the norm of the right-hand side
  maxIter        :: Int64
  norm           :: NK
end

function GCR(; preconditioner = NoPreconditioner(), restart = 20, tol = 1.0e-10,
               maxIter = 500, norm = MaxNorm())
  restart >= 1 || error("GCR: restart counts the directions kept, at least one, got ", restart)
  maxIter >= 1 || error("GCR: maxIter must be at least 1, got ", maxIter)
  return GCR(preconditioner, Int64(restart), Float64(tol), Int64(maxIter), norm)
end

solverIterations(::GCR) =
  error("GCR records what a solve cost on the operator, because a solver holding ",
        "state is not a kernel argument. Read 'Oblique.solverIterations(integ)' for a ",
        "run's last solve.")

struct GCRCache{PC}
  preconditioner :: PC
end

init(s::GCR) = GCRCache(init(s.preconditioner))
invalidate!(c::GCRCache) = invalidate!(c.preconditioner)

deviceRefusal(s::GCR) = deviceRefusal(s.preconditioner)
appliesGivenOperator(::GCR) = true
linearPreconditioner(::GCR) = false

function solve!(x, s::GCR, cache::GCRCache, op::LinearOperator, b, ws)
  grid = operatorGrid(op)
  rows = rowsOf(op)
  exec = operatorExec(op)
  n    = length(x)
  s.tol >= eps(eltype(x)) ||
    error("GCR: the tolerance ", s.tol, " is below what ", eltype(x), " resolves ",
          "(eps = ", eps(eltype(x)), "), so the solve cannot converge. Ask for one the ",
          "state's float type can reach, such as tol = 1.0e-5 for Float32.")

  m = mark!(ws)
  r = alloc!(ws, n)
  P = [alloc!(ws, n) for _ = 1:s.restart]
  Q = [alloc!(ws, n) for _ = 1:s.restart]
  fill!(r, zero(eltype(r)))
  for a in P; fill!(a, zero(eltype(a))); end
  for a in Q; fill!(a, zero(eltype(a))); end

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
    residual!(r, op, x, b, ws)
    resid = rowNorm(s.norm, op, r)
    isfinite(resid) || (fail = SolverFailure(SOLVER_BREAKDOWN, 0, resid))
    j = 0
    while resid > target && it < s.maxIter && succeeded(fail)
      it += 1
      j  = j == s.restart ? 1 : j + 1
      z, q = P[j], Q[j]
      fill!(z, zero(eltype(z)))
      solveFromZero!(z, s.preconditioner, cache.preconditioner, op, r, ws)
      applyOperator!(q, z, op, ws)
      for i = 1 : j - 1
        let be = convert(eltype(q), rowDot(op, q, Q[i])), Qi = Q[i], Pi = P[i]
          forEachCell(exec, eachindex(rows)) do k
            c = rows[k]
            q[c] -= be * Qi[c]
            z[c] -= be * Pi[c]
          end
        end
      end
      nq = sqrt(rowDot(op, q, q))
      if !(isfinite(nq) && nq > 0.0)
        fail  = SolverFailure(SOLVER_BREAKDOWN, it, resid)
        broke = string("the norm of the new direction's image is ", nq)
        break
      end
      let sc = convert(eltype(q), 1 / nq)
        forEachCell(exec, eachindex(rows)) do k
          c = rows[k]
          q[c] *= sc
          z[c] *= sc
        end
      end
      let al = convert(eltype(x), rowDot(op, r, q))
        forEachCell(exec, eachindex(rows)) do k
          c = rows[k]
          x[c] += al * z[c]
          r[c] -= al * q[c]
        end
      end
      resid = rowNorm(s.norm, op, r)
    end
    if succeeded(fail) && !(resid <= target)
      fail = SolverFailure(SOLVER_NOT_CONVERGED, it, resid)
    end
  end

  recordSolve!(op, it, resid)
  release!(ws, m)
  checkFailure(grid, fail, "GCR", broke)
  return
end


"""
    DeferredCorrection(inner; passes = 2, norm = MaxNorm())

A fixed number of passes `x = x + N^-1 (b - M x)`, `M` the operator as it is
applied, a correction included, and `N` the assembled solver `inner`, which
answers each pass's correction equation. Its fixed point is the corrected
system, so a steady state is exact at one pass; the passes buy the transient.
It lets `DirectLU`, `BlockLU` and `GaussSeidel` solve an operator their matrix
does not hold whole. A wide `inner` is refused, since it would make the
correction pointless.
"""
struct DeferredCorrection{S <: LinearSolver, NK <: NormKind} <: LinearSolver
  inner  :: S
  passes :: Int64
  norm   :: NK
end

mutable struct DeferredCorrectionCache{IC}
  inner   :: IC
  defect0 :: Float64   # ||b - M x|| entering the FIRST pass: what it started with
  defect  :: Float64   # ...and entering the LAST: while the iteration is
                       # converging, an upper bound on the remaining defect
end

init(s::DeferredCorrection) = DeferredCorrectionCache(init(s.inner), 0.0, 0.0)
invalidate!(c::DeferredCorrectionCache) = invalidate!(c.inner)

deviceRefusal(s::DeferredCorrection) = deviceRefusal(s.inner)
linearPreconditioner(s::DeferredCorrection) = linearPreconditioner(s.inner)

# Require a positional inner solver to avoid ambiguous zero-argument constructors.
function DeferredCorrection(inner::LinearSolver; passes = 2, norm = MaxNorm())
  passes >= 1 || error("DeferredCorrection: passes must be at least 1, got ", passes)
  assemblesWideSystem(inner) &&
    error("DeferredCorrection cannot wrap a solver that assembles the wide ",
          "system, because there is then nothing left to defer: 'N' would be ",
          "'M', the first pass would be exact, and every pass after it would ",
          "spend a whole substitution on a round-off defect. Use ",
          typeof(inner), "(wide = true) on its own, which is accepted as the ",
          "top-level solve of a corrected operator, or leave 'wide = false' ",
          "here and let this wrapper carry the correction.")
  return DeferredCorrection(inner, Int64(passes), norm)
end

DeferredCorrection(; inner = DirectLU(), passes = 2, norm = MaxNorm()) =
  DeferredCorrection(inner; passes = passes, norm = norm)

solverIterations(s::DeferredCorrection) = s.passes

# At the fixed point, the answer is defined by applyOperator!.
appliesGivenOperator(::DeferredCorrection) = true

function solve!(x, s::DeferredCorrection, cache::DeferredCorrectionCache,
                op::LinearOperator, b, ws)
  rows = rowsOf(op)
  n    = length(x)

  m = mark!(ws)
  r = alloc!(ws, n)
  d = alloc!(ws, n)

  for pass = 1 : s.passes
    # Measure r = b - Mx with the complete operator.
    residual!(r, op, x, b, ws)

    nrm = rowNorm(s.norm, op, r)
    pass == 1 && (cache.defect0 = nrm)
    cache.defect = nrm

    # Start each correction solve from zero so local factors cannot read stale rows.
    fill!(d, 0.0)
    solveFromZero!(d, s.inner, cache.inner, op, r, ws)

    forEachCell(operatorExec(op), eachindex(rows)) do k
      c = rows[k]
      x[c] += d[c]
    end
  end

  release!(ws, m)
  return
end
