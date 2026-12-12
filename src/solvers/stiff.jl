# One small stiff system integrated over an interval, a cell's chemistry: the
# parts every method shares (the Jacobian the problem states, a dense LU
# factorisation with partial pivoting, a weighted root-mean-square error norm
# and a PI step controller), and on them Rosenbrock's linearly implicit methods
# and the linearly implicit Euler, alone and extrapolated. Everything works in
# place on arrays the caller gives, slices of a chunk's scratch inside a loop
# body, and allocates nothing; a failure is a status, not an error, so a loop
# body can report it for the reduction to raise on every rank.

"""
    StiffMethod

How a cell's stiff system is integrated over an interval: `Rodas4`,
`Rodas5P`, `ROS34PW2`, `LinearlyImplicitEuler`, `SEULEX` or `AlphaQSS`. Each
takes the tolerances `rtol` and `atol` of its error test, a weighted
root-mean-square norm but for `AlphaQSS`'s largest entry, and `maxSteps`, the
substeps an interval may take.
"""
abstract type StiffMethod end

# What a problem states for the stiff integrator: its right-hand side at y into
# du, and its Jacobian at y into J with the right-hand side into du. Both read
# the problem's own scratch, which it holds.
function stiffRHS! end
function stiffJacobian! end

# A Rosenbrock method in the form whose stages solve one matrix: with
# W = I/(h gamma) - J, stage i's value u_i = y + sum_j a[i,j] k_j and
# k_i = W \ (f(u_i) + sum_j C[i,j] k_j / h), the solution y + sum_i b_i k_i and
# the error estimate sum_i btilde_i k_i.
struct RosenbrockTableau{S}
  a      :: SmallMat{S,Float64}
  C      :: SmallMat{S,Float64}
  b      :: SmallVec{S,Float64}
  btilde :: SmallVec{S,Float64}
  gamma  :: Float64
  order  :: Int
end

function RosenbrockTableau(a::Matrix, C::Matrix, b::Vector, btilde::Vector, gamma, order)
  S = length(b)
  rows(M) = SmallMat(ntuple(i -> SmallVec(ntuple(j -> Float64(M[i, j]), S)), S)...)
  return RosenbrockTableau{S}(rows(a), rows(C), SmallVec(ntuple(i -> Float64(b[i]), S)),
                              SmallVec(ntuple(i -> Float64(btilde[i]), S)), Float64(gamma), order)
end

# A stiffly accurate method of s stages, its solution its last stage's value
# plus its last increment and its error estimate that increment: the last row
# of 'a' is the solution's weights.
stifflyAccurate(a, C, gamma, order) =
  RosenbrockTableau(a, C, [a[end, 1:end-1]; 1.0], [zeros(size(a, 1) - 1); 1.0], gamma, order)

# Hairer & Wanner's RODAS, of order 4 and its estimate of order 3.
const RODAS4_TABLEAU = let
  a = zeros(6, 6); C = zeros(6, 6)
  a[2, 1] = 1.544000000000000
  a[3, 1:2] = [0.9466785280815826, 0.2557011698983284]
  a[4, 1:3] = [3.314825187068521, 2.896124015972201, 0.9986419139977817]
  a[5, 1:4] = [1.221224509226641, 6.019134481288629, 12.53708332932087, -0.6878860361058950]
  a[6, 1:5] = [a[5, 1:4]; 1.0]
  C[2, 1] = -5.668800000000000
  C[3, 1:2] = [-2.430093356833875, -0.2063599157091915]
  C[4, 1:3] = [-0.1073529058151375, -9.594562251023355, -20.47028614809616]
  C[5, 1:4] = [7.496443313967647, -10.24680431464352, -33.99990352819905, 11.70890893206160]
  C[6, 1:5] = [8.083246795921522, -7.981132988064893, -31.52159432874371, 16.31930543123136, -6.058818238834054]
  stifflyAccurate(a, C, 0.25, 4)
end

# Steinebach's Rodas5P, of order 5 and its estimate of order 4.
const RODAS5P_TABLEAU = let
  a = [0 0 0 0 0 0 0 0
       3.0 0 0 0 0 0 0 0
       2.849394379747939 0.45842242204463923 0 0 0 0 0 0
       -6.954028509809101 2.489845061869568 -10.358996098473584 0 0 0 0 0
       2.8029986275628964 0.5072464736228206 -0.3988312541770524 -0.04721187230404641 0 0 0 0
       -7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 0 0 0
       -7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 1 0 0
       -7.502846399306121 2.561846144803919 -11.627539656261098 -0.18268767659942256 0.030198172008377946 1 1 0]
  C = [0 0 0 0 0 0 0 0
       -14.155112264123755 0 0 0 0 0 0 0
       -17.97296035885952 -2.859693295451294 0 0 0 0 0 0
       147.12150275711716 -1.41221402718213 71.68940251302358 0 0 0 0 0
       165.43517024871676 -0.4592823456491126 42.90938336958603 -5.961986721573306 0 0 0 0
       24.854864614690072 -3.0009227002832186 47.4931110020768 5.5814197821558125 -0.6610691825249471 0 0 0
       30.91273214028599 -3.1208243349937974 77.79954646070892 34.28646028294783 -19.097331116725623 -28.087943162872662 0 0
       37.80277123390563 -3.2571969029072276 112.26918849496327 66.9347231244047 -40.06618937091002 -54.66780262877968 -9.48861652309627 0]
  stifflyAccurate(Float64.(a), Float64.(C), 0.21193756319429014, 5)
end

# Rang & Angermann's ROS34PW2, a W-method of order 3, stated in their form and
# taken into the form above: a = Alpha Gamma^-1, C = diag(Gamma^-1) - Gamma^-1,
# b = B Gamma^-1 and btilde = (B - Bhat) Gamma^-1.
const ROS34PW2_TABLEAU = let
  g = 4.3586652150845900e-1
  Alpha = [0 0 0 0
           8.7173304301691801e-1 0 0 0
           8.4457060015369423e-1 -1.1299064236484185e-1 0 0
           0 0 1 0]
  Gamma = [g 0 0 0
           -8.7173304301691801e-1 g 0 0
           -9.0338057013044082e-1 5.4180672388095326e-2 g 0
           2.4212380706095346e-1 -1.2232505839045147 5.4526025533510214e-1 g]
  B    = [2.4212380706095346e-1, -1.2232505839045147, 1.5452602553351020, 4.3586652150845900e-1]
  Bhat = [3.7810903145819369e-1, -9.6042292212423178e-2, 0.5, 2.1793326075422950e-1]
  iG = inv(Float64.(Gamma))
  a = Float64.(Alpha) * iG
  C = Diagonal(diag(iG)) - iG
  RosenbrockTableau(a, Matrix(C), vec(B' * iG), vec((B - Bhat)' * iG), g, 3)
end

abstract type RosenbrockMethod <: StiffMethod end

"""
    Rodas4(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000)

Hairer and Wanner's RODAS [HairerWanner1996](@cite), a stiffly accurate
Rosenbrock method of order 4 in six stages, L-stable: one Jacobian and one LU
factorisation a substep and no Newton iteration. It needs the exact Jacobian
for its order.
"""
struct Rodas4 <: RosenbrockMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
end
Rodas4(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000) = Rodas4(rtol, atol, maxSteps)

"""
    Rodas5P(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000)

Steinebach's Rodas5P [Steinebach2023](@cite), a stiffly accurate Rosenbrock
method of order 5 in eight stages, L-stable, its coefficients chosen to keep
its order on stiff problems.
"""
struct Rodas5P <: RosenbrockMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
end
Rodas5P(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000) = Rodas5P(rtol, atol, maxSteps)

"""
    ROS34PW2(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000)

Rang and Angermann's ROS34PW2 [RangAngermann2005](@cite), a Rosenbrock
W-method of order 3 in four stages: it keeps its order with an approximate
Jacobian.
"""
struct ROS34PW2 <: RosenbrockMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
end
ROS34PW2(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000) = ROS34PW2(rtol, atol, maxSteps)

tableau(::Rodas4)   = RODAS4_TABLEAU
tableau(::Rodas5P)  = RODAS5P_TABLEAU
tableau(::ROS34PW2) = ROS34PW2_TABLEAU

"""
    SEULEX(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000, columns = 8)

The linearly implicit Euler method extrapolated, Hairer and Wanner's SEULEX
[HairerWanner1996](@cite): a substep of the Euler method taken in 1, 2, 3, 4,
6, 8, ... pieces, one LU factorisation for each, and the results extrapolated
to an order chosen substep by substep, up to `columns`, from the Jacobian of
the substep's start.
"""
struct SEULEX <: StiffMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
  columns  :: Int
end
function SEULEX(; rtol = 1e-6, atol = 1e-12, maxSteps = 10_000, columns = 8)
  2 <= columns <= length(EULER_SEQUENCE) ||
    error("SEULEX: between 2 and ", length(EULER_SEQUENCE), " columns, not ", columns, ".")
  return SEULEX(rtol, atol, maxSteps, columns)
end

"""
    LinearlyImplicitEuler(; rtol = 1e-6, atol = 1e-12, maxSteps = 100_000)

The linearly implicit Euler method, first order and L-stable, the simplest of
its family: a substep taken whole and in two halves, the halves kept and their
difference the error estimate.
"""
struct LinearlyImplicitEuler <: StiffMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
end
LinearlyImplicitEuler(; rtol = 1e-6, atol = 1e-12, maxSteps = 100_000) =
  LinearlyImplicitEuler(rtol, atol, maxSteps)

# The pieces each column of the extrapolation takes.
const EULER_SEQUENCE = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

# What an integration over an interval reports: the substep to start the next
# one with, the outcome and the substeps taken and rejected.
const STIFF_DONE       = 0
const STIFF_TOO_MANY   = 1
const STIFF_TOO_SMALL  = 2

struct StiffOutcome{T}
  step     :: T
  status   :: Int
  steps    :: Int
  rejected :: Int
end

# A method's work arrays for a system of M unknowns, slices of one vector:
# the state at the substep's start and its end, the right-hand side, the
# error, the stages' increments (or the extrapolation's two rows and the
# right-hand side at the substep's start), the Jacobian, the matrix factorised
# and its pivots, held as numbers.
stiffColumns(method::RosenbrockMethod) = length(tableau(method).b) + 4
stiffColumns(method::SEULEX) = 2 * method.columns + 5
stiffColumns(::LinearlyImplicitEuler) = 2 * 2 + 5

"""
    stiffScratch(method, M)

The length of the scratch `method` takes for a system of `M` unknowns, which
`stiffWork` slices.
"""
stiffScratch(method::StiffMethod, M) = M * stiffColumns(method) + 2 * M * M + M

struct StiffWork{V,A}
  y0    :: V      # the substep's start
  y1    :: V      # its end
  f     :: V      # a right-hand side
  e     :: V      # the error estimate, or a stage's value
  k     :: A      # (M, columns): stages' increments, or the extrapolation's rows
  J     :: A      # (M, M)
  W     :: A      # (M, M), factorised in place
  pivot :: V      # the LU's row exchanges, as numbers
end

"""
    stiffWork(method, buf, M)

The work arrays of `method` for a system of `M` unknowns, slices of `buf`,
of `stiffScratch(method, M)` numbers at least.
"""
function stiffWork(method::StiffMethod, buf::AbstractVector, M)
  nc = stiffColumns(method) - 4
  ok = 4 * M
  oJ = ok + M * nc
  oW = oJ + M * M
  op = oW + M * M
  return StiffWork(view(buf, 1:M), view(buf, M + 1 : 2 * M), view(buf, 2 * M + 1 : 3 * M),
                   view(buf, 3 * M + 1 : 4 * M), reshape(view(buf, ok + 1 : oJ), M, nc),
                   reshape(view(buf, oJ + 1 : oW), M, M), reshape(view(buf, oW + 1 : op), M, M),
                   view(buf, op + 1 : op + M))
end

# --------------------------------------------------------------------------- the parts

# The weighted root-mean-square norm of 'e', each entry over atol plus rtol
# times the larger of its two states' magnitudes.
@inline function weightedNorm(e, ya, yb, rtol, atol)
  T = eltype(e)
  s = zero(T)
  for i in eachindex(e)
    w = convert(T, atol) + convert(T, rtol) * max(abs(ya[i]), abs(yb[i]))
    s += (e[i] / w)^2
  end
  return sqrt(s / length(e))
end

# W = I/(h gamma) - J, factorised in place with partial pivoting. False where a
# pivot is zero or not finite.
@inline function formAndFactor!(W, J, pivot, d)
  M = size(J, 1)
  for j = 1:M, i = 1:M
    W[i, j] = (i == j ? d : zero(d)) - J[i, j]
  end
  return luFactor!(W, pivot)
end

@inline function luFactor!(A, pivot)
  M = size(A, 1)
  T = eltype(A)
  for k = 1:M
    p, big = k, abs(A[k, k])
    for i = k+1:M
      if abs(A[i, k]) > big
        p, big = i, abs(A[i, k])
      end
    end
    pivot[k] = p
    (big > 0 && isfinite(big)) || return false
    if p != k
      for j = 1:M
        A[k, j], A[p, j] = A[p, j], A[k, j]
      end
    end
    inv = one(T) / A[k, k]
    for i = k+1:M
      A[i, k] *= inv
    end
    for j = k+1:M
      akj = A[k, j]
      iszero(akj) && continue
      for i = k+1:M
        A[i, j] -= A[i, k] * akj
      end
    end
  end
  return true
end

# x = A \ x, A factorised by luFactor!.
@inline function luSolve!(x, A, pivot)
  M = size(A, 1)
  for k = 1:M
    p = Int(pivot[k])
    if p != k
      x[k], x[p] = x[p], x[k]
    end
  end
  for j = 1:M
    xj = x[j]
    for i = j+1:M
      x[i] -= A[i, j] * xj
    end
  end
  for j = M:-1:1
    x[j] /= A[j, j]
    xj = x[j]
    for i = 1:j-1
      x[i] -= A[i, j] * xj
    end
  end
  return x
end

# Gustafsson's PI controller: the next substep's factor from this substep's
# error and the last accepted one's, for a method whose estimate is of order q.
@inline function piFactor(err, errOld, q)
  T = typeof(err)
  f = convert(T, 0.9) * err^(-convert(T, 0.7) / q) * errOld^(convert(T, 0.4) / q)
  return clamp(f, convert(T, 0.2), convert(T, 5))
end

@inline rejectFactor(err, q) =
  isfinite(err) ? clamp(convert(typeof(err), 0.9) * err^(-one(err) / q), convert(typeof(err), 0.1),
                        convert(typeof(err), 0.9)) : convert(typeof(err), 0.1)

@inline function copyState!(a, b)
  for i in eachindex(a)
    a[i] = b[i]
  end
  return a
end

# --------------------------------------------------------------------------- Rosenbrock

"""
    stiffIntegrate!(y, method, problem, interval, h, work)

Integrate `problem` from the state `y` over `interval`, in place, from a first
substep `h`, on the arrays of `work` (`stiffWork`). Returns the substep to
start the next interval with, the outcome (0 done; 1 too many substeps; 2 a
substep lost in the time's round-off), and the substeps taken and rejected.
"""
function stiffIntegrate!(y, method::RosenbrockMethod, problem, interval, h, w::StiffWork)
  tab = tableau(method)
  S   = length(tab.b)
  T   = eltype(y)
  tEnd = convert(T, interval)
  t, h = zero(T), min(convert(T, h), tEnd)
  q = convert(T, tab.order)
  errOld = one(T)
  steps = rejected = 0
  while t < tEnd
    steps + rejected >= method.maxSteps && return StiffOutcome(h, STIFF_TOO_MANY, steps, rejected)
    last = h >= tEnd - t
    hs = last ? tEnd - t : h
    t + hs == t && return StiffOutcome(h, STIFF_TOO_SMALL, steps, rejected)
    copyState!(w.y0, y)
    stiffJacobian!(w.J, w.f, problem, w.y0)
    if !formAndFactor!(w.W, w.J, w.pivot, one(T) / (hs * convert(T, tab.gamma)))
      h = hs / 4
      rejected += 1
      continue
    end
    rosenbrockStages!(w, tab, problem, hs, Val(S))
    err = weightedNorm(w.e, w.y0, w.y1, method.rtol, method.atol)
    if err <= 1 && allFinite(w.y1)
      copyState!(y, w.y1)
      t = last ? tEnd : t + hs
      steps += 1
      fac = piFactor(max(err, convert(T, 1e-10)), errOld, q)
      errOld = max(err, convert(T, 1e-4))
      h = last ? max(h, hs * fac) : hs * fac
    else
      rejected += 1
      h = hs * rejectFactor(err, q)
    end
  end
  return StiffOutcome(h, STIFF_DONE, steps, rejected)
end

@inline function allFinite(y)
  for i in eachindex(y)
    isfinite(y[i]) || return false
  end
  return true
end

# The stages of one substep: w.k's columns the increments, w.y1 the solution
# and w.e the error estimate. w.f holds f(y0) on entry.
@inline function rosenbrockStages!(w, tab::RosenbrockTableau{S}, problem, h, ::Val{S}) where {S}
  M = length(w.y0)
  T = eltype(w.y0)
  ih = one(T) / h
  for i = 1:S
    if i > 1
      for m = 1:M
        u = w.y0[m]
        for j = 1:i-1
          u += convert(T, tab.a[i, j]) * w.k[m, j]
        end
        w.e[m] = u
      end
      stiffRHS!(w.f, problem, w.e)
    end
    for m = 1:M
      r = w.f[m]
      for j = 1:i-1
        r += convert(T, tab.C[i, j]) * ih * w.k[m, j]
      end
      w.k[m, i] = r
    end
    luSolve!(view(w.k, :, i), w.W, w.pivot)
  end
  for m = 1:M
    s, e = w.y0[m], zero(T)
    for i = 1:S
      s += convert(T, tab.b[i]) * w.k[m, i]
      e += convert(T, tab.btilde[i]) * w.k[m, i]
    end
    w.y1[m] = s
    w.e[m]  = e
  end
  return w
end

# --------------------------------------------------------------------------- the Euler, extrapolated

# The linearly implicit Euler over h in n pieces from y0 into u, each piece
# (I/hn - J) d = f, u += d, with W factorised for hn and f(y0) in w.f.
@inline function eulerPieces!(u, w, problem, n, f0)
  copyState!(u, w.y0)
  for p = 1:n
    p > 1 && stiffRHS!(w.f, problem, u)
    if p == 1
      copyState!(w.e, f0)
    else
      copyState!(w.e, w.f)
    end
    luSolve!(w.e, w.W, w.pivot)
    for m in eachindex(u)
      u[m] += w.e[m]
    end
  end
  return u
end

function stiffIntegrate!(y, method::SEULEX, problem, interval, h, w::StiffWork)
  extrapolatedEuler!(y, method, problem, interval, h, w, method.columns, true)
end

function stiffIntegrate!(y, method::LinearlyImplicitEuler, problem, interval, h, w::StiffWork)
  extrapolatedEuler!(y, method, problem, interval, h, w, 2, false)
end

# Row r is the Euler in EULER_SEQUENCE[r] pieces, its column j extrapolated
# j - 1 times; the rows alternate between the first two blocks of w.k's
# columns, the right-hand side at the substep's start after them. A substep
# is accepted at the target column, the one before it or the one after, its
# error the difference of the row's last two columns, of order r, and the next
# target is the column whose work per unit of time is least of those beside it
# (Hairer & Wanner, IV.9), the work a right-hand side a piece and one for each
# factorisation. Without extrapolation the second row, the two halves, is kept,
# its error its difference from the whole.
function extrapolatedEuler!(y, method, problem, interval, h, w, columns, extrapolate)
  T    = eltype(y)
  M    = length(y)
  tEnd = convert(T, interval)
  t, h = zero(T), min(convert(T, h), tEnd)
  target = extrapolate ? min(3, columns - 1) : 1
  errOld = one(T)
  steps = rejected = 0
  f0 = view(w.k, :, 2 * columns + 1)
  while t < tEnd
    steps + rejected >= method.maxSteps && return StiffOutcome(h, STIFF_TOO_MANY, steps, rejected)
    last = h >= tEnd - t
    hs = last ? tEnd - t : h
    t + hs == t && return StiffOutcome(h, STIFF_TOO_SMALL, steps, rejected)
    copyState!(w.y0, y)
    stiffJacobian!(w.J, w.f, problem, w.y0)
    copyState!(f0, w.f)
    accepted, failed = false, false
    err = convert(T, Inf)
    hNext = hs / 4
    nextTarget = target
    ratePrev, hPrev = convert(T, Inf), hs
    rows = extrapolate ? target + 1 : 2
    for r = 1:rows
      n = EULER_SEQUENCE[r]
      if !formAndFactor!(w.W, w.J, w.pivot, n / hs)
        failed = true
        break
      end
      cur  = isodd(r) ? 0 : columns
      prev = isodd(r) ? columns : 0
      eulerPieces!(view(w.k, :, cur + 1), w, problem, n, f0)
      if extrapolate
        for j = 2:r
          ratio = convert(T, EULER_SEQUENCE[r]) / convert(T, EULER_SEQUENCE[r - j + 1]) - 1
          for m = 1:M
            a = w.k[m, cur + j - 1]
            w.k[m, cur + j] = a + (a - w.k[m, prev + j - 1]) / ratio
          end
        end
      end
      r == 1 && continue
      top, below = extrapolate ? (cur + r, cur + r - 1) : (cur + 1, prev + 1)
      for m = 1:M
        w.y1[m] = w.k[m, top]
        w.e[m]  = w.k[m, top] - w.k[m, below]
      end
      err = weightedNorm(w.e, w.y0, w.y1, method.rtol, method.atol)
      ok  = err <= 1 && allFinite(w.y1)
      if !extrapolate
        accepted = ok
        hNext = ok ? hs * piFactor(max(err, convert(T, 1e-10)), errOld, convert(T, 2)) :
                     hs * rejectFactor(err, convert(T, 2))
        break
      end
      hr   = hs * columnFactor(err, r)
      rate = convert(T, columnWork(r)) / hr
      if ok && r >= target - 1
        accepted = true
        if r >= 3 && ratePrev < convert(T, 0.8) * rate
          nextTarget, hNext = r - 1, hPrev
        elseif r < columns - 1 && rate < convert(T, 0.9) * ratePrev
          nextTarget, hNext = r + 1, hr * convert(T, columnWork(r + 1)) / convert(T, columnWork(r))
        else
          nextTarget, hNext = r, hr
        end
        break
      end
      if r == rows
        nextTarget, hNext = ratePrev < rate && r > 2 ? (r - 1, hPrev) : (min(r, columns - 1), hr)
      end
      ratePrev, hPrev = rate, hr
    end
    if accepted
      copyState!(y, w.y1)
      t = last ? tEnd : t + hs
      steps += 1
      errOld = max(err, convert(T, 1e-4))
      h = last ? max(h, hNext) : hNext
    else
      rejected += 1
      h = failed ? hs / 4 : min(hNext, hs * convert(T, 0.9))
    end
    extrapolate && (target = clamp(nextTarget, 2, columns - 1))
  end
  return StiffOutcome(h, STIFF_DONE, steps, rejected)
end

# A column's step factor, its estimate of order r, and the work through it.
@inline columnFactor(err, r) =
  isfinite(err) ? clamp(convert(typeof(err), 0.9) * max(err, convert(typeof(err), 1e-10))^(-one(err) / r),
                        convert(typeof(err), 0.1), convert(typeof(err), 4)) : convert(typeof(err), 0.1)

@inline function columnWork(r)
  a = 1
  for i = 1:r
    a += EULER_SEQUENCE[i] + 1
  end
  return a
end

# --------------------------------------------------------------------------- alpha-QSS

"""
    AlphaQSS(; rtol = 1e-3, atol = 1e-12, maxSteps = 100_000)

Mott, Oran and van Leer's quasi-steady-state method [Mott2000](@cite), alpha-QSS
as CHEMEQ2 takes it: each unknown relaxing at its own rate toward the value its
creation and destruction rates hold it at, a predictor and a corrector a
substep, explicit and second order, needing no Jacobian and no matrix. A
concentration stays positive, and a substep is accepted where the predictor
and the corrector agree within `rtol` of the larger and `atol`. It integrates a
problem that states its unknowns' creation and destruction rates, a cell's
reactor, whose temperature it takes from the reactor's energy after each
stage.
"""
struct AlphaQSS <: StiffMethod
  rtol     :: Float64
  atol     :: Float64
  maxSteps :: Int
end
AlphaQSS(; rtol = 1e-3, atol = 1e-12, maxSteps = 100_000) = AlphaQSS(rtol, atol, maxSteps)

# What a problem states for the quasi-steady-state method: how many of its
# leading unknowns the method advances, their creation and destruction rates at
# y into q and d, a destruction rate vanishing with its unknown, and the rest
# of y from those unknowns and the substep's start y0, by the problem's own
# invariants.
function quasiSteadyCount end
function stiffCreationDestruction! end
stiffClose!(y, problem, y0) = y

# Its work: the substep's start and the predictor, both of the system's
# length, and the rates at each, of the advanced unknowns' length.
struct QSSWork{V}
  y0 :: V
  yp :: V
  q0 :: V
  d0 :: V
  qp :: V
  dp :: V
end

stiffScratch(::AlphaQSS, M) = 6 * M

function stiffWork(::AlphaQSS, buf::AbstractVector, M)
  return QSSWork(view(buf, 1:M), view(buf, M + 1 : 2 * M), view(buf, 2 * M + 1 : 3 * M),
                 view(buf, 3 * M + 1 : 4 * M), view(buf, 4 * M + 1 : 5 * M), view(buf, 5 * M + 1 : 6 * M))
end

# The weight between the start's and the predictor's creation rates, Mott et
# al.'s Pade approximant in x = p h, one half where nothing is destroyed and one
# where the unknown relaxes far within the substep.
@inline qssAlpha(x) = (180 + x * (60 + x * (11 + x))) / (360 + x * (60 + x * (12 + x)))

# An unknown's destruction rate over its value, its relaxation rate.
@inline relaxationRate(d, y) = y > 0 ? d / y : zero(y)

function stiffIntegrate!(y, method::AlphaQSS, problem, interval, h, w::QSSWork)
  T    = eltype(y)
  n    = quasiSteadyCount(problem)
  tEnd = convert(T, interval)
  t, h = zero(T), min(convert(T, h), tEnd)
  rtol, atol = convert(T, method.rtol), convert(T, method.atol)
  steps = rejected = 0
  while t < tEnd
    steps + rejected >= method.maxSteps && return StiffOutcome(h, STIFF_TOO_MANY, steps, rejected)
    last = h >= tEnd - t
    hs = last ? tEnd - t : h
    t + hs == t && return StiffOutcome(h, STIFF_TOO_SMALL, steps, rejected)
    copyState!(w.y0, y)
    stiffCreationDestruction!(w.q0, w.d0, problem, w.y0)
    copyState!(w.yp, w.y0)
    for i = 1:n
      x = hs * relaxationRate(w.d0[i], w.y0[i])
      w.yp[i] = w.y0[i] + hs * (w.q0[i] - w.d0[i]) / (1 + qssAlpha(x) * x)
    end
    stiffClose!(w.yp, problem, w.y0)
    stiffCreationDestruction!(w.qp, w.dp, problem, w.yp)
    err = zero(T)
    for i = 1:n
      p = (relaxationRate(w.d0[i], w.y0[i]) + relaxationRate(w.dp[i], w.yp[i])) / 2
      x = hs * p
      a = qssAlpha(x)
      q = a * w.qp[i] + (1 - a) * w.q0[i]
      y[i] = w.y0[i] + hs * (q - p * w.y0[i]) / (1 + a * x)
      err = max(err, abs(y[i] - w.yp[i]) / (rtol * max(abs(y[i]), abs(w.yp[i])) + atol))
    end
    stiffClose!(y, problem, w.y0)
    if err <= 1 && allFinite(y)
      t = last ? tEnd : t + hs
      steps += 1
      fac = clamp(convert(T, 0.9) / sqrt(max(err, convert(T, 1e-10))), convert(T, 0.2), convert(T, 5))
      h = last ? max(h, hs * fac) : hs * fac
    else
      copyState!(y, w.y0)
      rejected += 1
      h = hs * rejectFactor(err, convert(T, 2))
    end
  end
  return StiffOutcome(h, STIFF_DONE, steps, rejected)
end
