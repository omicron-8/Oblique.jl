# Statistics over time: a running average of named fields and of their products,
# kept by a callback beside the run, and statistic fields formed from its sums
# on the backend (means, RMS, covariance and Favre mean). Sums live in Float64 in
# the run's storage; only average(), outputVTK() and average files touch the host.

asField(f::Field)   = f
asField(k::Integer) = ConservedField(k)

"""
    RunningAverage(fields; products = (), start = 0.0, every = 1, dir = nothing,
                   interval = 0)

A callback keeping, in every owned cell, the time average of `fields` and of
`products` (pairs `(a, b)` of fields) by the trapezoidal rule, accumulated in
`Float64` whatever the state's float type. Integers are shorthand for
`ConservedField(k)`. A steady field averages to itself and one linear in time
to its mean.

It samples the first state at or after `start` and then every step whose number
is a multiple of `every`, so the first trapezoid may be shorter than `every`
steps. The average ends at the last state sampled: up to `every - 1` steps at
the end of a solve are not in it until a later sample, which is what lets a
continued run reproduce the uninterrupted one.

A product of two multi-component fields keeps every pair of their components,
and a field paired with itself keeps the upper triangle (`i <= j`). Pointwise
fields are evaluated from each owned cell's `U` without syncing; if any averaged
field requires a synced state (such as `EddyViscosityField()` or
`GradientField`), the run syncs before each sample, which `every` amortises.

The sums stay in the run's storage (device memory on a GPU); `MeanField`,
`ProductMeanField`, `RMSField`, `CovarianceField` and `FavreMeanField` read
them on the backend, and `average(avg)` returns the host matrix. With `dir`, it
writes `average<step>.obq` recording the fields' names after every
`interval`-th step and after a solve's last, and `readAverage!` restores it for
a continuation. A mesh that changes under it is refused: keep refinement fixed
where statistics are taken. It keeps state, so each run needs its own.
"""
mutable struct RunningAverage
  const fields   :: Vector{Field}
  const products :: Vector{Tuple{Field,Field}}
  const start    :: Float64
  const every    :: Int64
  const dirName  :: Union{Nothing,String}
  const interval :: Int64
  # Populated once when bound to a run's problem and dimension:
  bound      :: Bool
  baseFields :: Vector{Field}
  baseCols   :: Vector{UnitRange{Int64}}
  fieldCols  :: Vector{UnitRange{Int64}}
  prodCols   :: Vector{UnitRange{Int64}}
  names      :: Vector{String}
  directU    :: Bool
  needSync   :: Bool
  sums       :: Any               # (nCells, nq) Float64 in the run's storage
  previous   :: Any               # (nCells, nq) Float64 in the run's storage
  factors    :: Any               # (nq, 2) Int64 in the run's storage: (a, 0) or (a, b)
  last       :: Float64           # last sample time, NaN before the first
  weight     :: Float64           # time integrated over
  mesh       :: Any               # mesh the sums belong to
  lastStep   :: Int64             # step of the last file written
end

function RunningAverage(fields; products = (), start::Real = 0.0, every::Integer = 1,
                        dir = nothing, interval::Integer = 0)
  fs    = Field[asField(f) for f in fields]
  prods = Tuple{Field,Field}[(asField(a), asField(b)) for (a, b) in products]
  isempty(fs) && isempty(prods) && error("RunningAverage: nothing to average.")
  every >= 1 || error("RunningAverage: every must be at least 1, not ", every, ".")
  interval >= 0 || error("RunningAverage: the interval counts steps, at least none.")
  return RunningAverage(fs, prods, Float64(start), Int64(every),
                        dir === nothing ? nothing : String(dir), Int64(interval),
                        false, Field[], UnitRange{Int64}[], UnitRange{Int64}[],
                        UnitRange{Int64}[], String[],
                        false, false, nothing, nothing, nothing, NaN, 0.0, nothing, -1)
end

nQuantities(avg::RunningAverage) = length(avg.names)

function findFieldIndex(avg::RunningAverage, f::Field)
  return findfirst(==(f), avg.fields)
end

# Find a product (f, g) or (g, f) in avg.products. Returns (index, transposed)
# or nothing.
function findProductIndex(avg::RunningAverage, f::Field, g::Field)
  for (i, (a, b)) in enumerate(avg.products)
    a == f && b == g && return (i, false)
    a == g && b == f && return (i, true)
  end
  return nothing
end

# Every field the average keeps is checked when the run is built, so one the
# run cannot give is refused by name before the first step.
function checkCallback(avg::RunningAverage, problem::Problem, grid::Grid, exec)
  for f in avg.fields
    checkField(f, problem)
  end
  for (a, b) in avg.products
    checkField(a, problem)
    checkField(b, problem)
  end
  return nothing
end

# Build the column layout, unique base fields, factor table and names for a
# run's problem and dimension, once; 'init' has checked every field.
function bindAverage!(avg::RunningAverage, problem::Problem, dim::Integer, like)
  if !avg.bound
    base = Field[]
    addBase!(f::Field) = any(==(f), base) || push!(base, f)

    for f in avg.fields
      addBase!(f)
    end
    for (a, b) in avg.products
      addBase!(a)
      addBase!(b)
    end

    direct = all(f -> f isa ConservedField, base)
    sync   = any(f -> fieldNeeds(f) isa NeedsSyncedState, base)

    baseCols = UnitRange{Int64}[]
    if direct
      for f in base
        c = Int64(f.column)
        push!(baseCols, c:c)
      end
    else
      col = Int64(1)
      for f in base
        w = Int64(fieldWidth(f, problem, dim))
        push!(baseCols, col : (col + w - 1))
        col += w
      end
    end

    fieldCols = UnitRange{Int64}[]
    prodCols  = UnitRange{Int64}[]
    names     = String[]
    facA      = Int64[]
    facB      = Int64[]

    scol = Int64(1)
    for f in avg.fields
      bi = findfirst(==(f), base)
      r  = baseCols[bi]
      ns = fieldComponentNames(f, problem, dim)
      for (k, c) in enumerate(r)
        push!(facA, c)
        push!(facB, Int64(0))
        push!(names, ns[k])
      end
      push!(fieldCols, scol : (scol + length(r) - 1))
      scol += length(r)
    end

    for (a, b) in avg.products
      ia, ib = findfirst(==(a), base), findfirst(==(b), base)
      ra, rb = baseCols[ia], baseCols[ib]
      na, nb = fieldComponentNames(a, problem, dim), fieldComponentNames(b, problem, dim)
      startCol = scol
      if a == b
        wa = length(ra)
        for i = 1 : wa, j = i : wa
          push!(facA, ra[i])
          push!(facB, ra[j])
          push!(names, string(na[i], "*", na[j]))
          scol += 1
        end
      else
        wa, wb = length(ra), length(rb)
        for i = 1 : wa, j = 1 : wb
          push!(facA, ra[i])
          push!(facB, rb[j])
          push!(names, string(na[i], "*", nb[j]))
          scol += 1
        end
      end
      push!(prodCols, startCol : (scol - 1))
    end

    avg.baseFields = base
    avg.baseCols   = baseCols
    avg.fieldCols  = fieldCols
    avg.prodCols   = prodCols
    avg.names      = names
    avg.directU    = direct
    avg.needSync   = sync
    avg.factors    = storeLike(like, Int64[facA facB])
    avg.bound      = true
  end
  return avg
end

# Every owned cell's quantities of the sampled array 'src' (either U directly
# or an arena matrix holding the evaluated base fields), each in Float64
# however the state is held, added to the sums by the trapezoidal rule over
# 'dt' from the last sample, or at the first sample only kept.
function accumulateAverage!(sums, previous, src, factors, owned, dt, initial, exec)
  nq = size(sums, 2)
  forEachCell(exec, 1 : size(sums, 1)) do c
    owned[c] || return
    for j = 1 : nq
      a, b = factors[j, 1], factors[j, 2]
      q = b == 0 ? Float64(src[c, a]) : Float64(src[c, a] * src[c, b])
      initial || (sums[c, j] += (previous[c, j] + q) / 2 * dt)
      previous[c, j] = q
    end
  end
  return
end

function sample!(avg::RunningAverage, integ)
  grid = integ.grid
  prob = problemAt(integ)
  avg.mesh === nothing || avg.mesh === grid.mesh ||
    error("RunningAverage: the mesh changed under the average, which a regrid does. ",
          "Keep the refinement fixed where a statistic is taken.")
  bindAverage!(avg, prob, grid.dim, integ.U)
  initial = isnan(avg.last)
  if initial
    avg.sums     = zerosLike(integ.U, Float64, grid.nCells, nQuantities(avg))
    avg.previous = zerosLike(integ.U, Float64, grid.nCells, nQuantities(avg))
    avg.mesh     = grid.mesh
  end
  dt = initial ? 0.0 : integ.t - avg.last
  owned = ownedMask(grid, integ.exec)
  if avg.directU
    accumulateAverage!(avg.sums, avg.previous, integ.U, avg.factors, owned, dt,
                       initial, integ.exec)
  else
    avg.needSync && sync!(integ)
    ws = integ.data.ws
    m  = mark!(ws)
    nBase = Int(last(avg.baseCols[end]))
    vals  = alloc!(ws, grid.nCells, nBase)
    evaluateFields!(vals, avg.baseFields, prob, grid, integ.data.U, integ.data.V, ws, integ.exec)
    accumulateAverage!(avg.sums, avg.previous, vals, avg.factors, owned, dt,
                       initial, integ.exec)
    release!(ws, m)
  end
  initial || (avg.weight += dt)
  avg.last = integ.t
  return
end

function initialize!(avg::RunningAverage, integ)
  isnan(avg.last) && integ.t >= avg.start && sample!(avg, integ)
  return
end

function afterStep!(avg::RunningAverage, integ)
  if integ.t >= avg.start && (isnan(avg.last) || integ.step % avg.every == 0)
    sample!(avg, integ)
  end
  avg.dirName !== nothing && avg.interval > 0 && integ.step % avg.interval == 0 &&
    writeAverage(avg, integ)
  return
end

function finalize!(avg::RunningAverage, integ)
  avg.dirName === nothing || integ.step == avg.lastStep || writeAverage(avg, integ)
  return
end

"""
    average(avg)

A `RunningAverage`'s averages, a matrix with a row for each of the grid's
cells, zero but on the owned ones, and a column for each component of `fields`
and then each product, in the order given.
"""
function average(avg::RunningAverage)
  avg.weight > 0 ||
    error("RunningAverage: no time has been averaged over yet, from t = ", avg.start, ".")
  return Array(avg.sums) ./ avg.weight
end

# This rank's piece of the average's file: the sums keyed by the cells, as a
# restart writes the state, the last sample beside them, and the field names.
function writeAverage(avg::RunningAverage, integ)
  grid = integ.grid
  isnan(avg.last) && return
  path = restartFileName(avg.dirName, integ.step; prefix = "average",
                         rank = nRanks(grid) > 1 ? myRank(grid) : nothing)
  mkpath(avg.dirName)
  writeRestartFile(path, grid, Array(avg.sums), integ.t, integ.step;
                   state = SchemeState(cells = (previous = Array(avg.previous),),
                                       numbers = (weight = avg.weight, last = avg.last)),
                   extraInfo = ("fields" => join(avg.names, "\t"),))
  avg.lastStep = integ.step
  return path
end

"""
    readAverage!(avg, integ, dir, step)

Take back the running average `avg`'s state from the file it wrote to `dir`
after `step`, every piece of it, after `readRestart!` has taken back the run
at that step, so the average goes on as the uninterrupted run's. Refuses a file
recording a different set of fields, by name. Any rank count reads any. A
collective.
"""
function readAverage!(avg::RunningAverage, integ, dirName::AbstractString, step::Integer)
  grid  = integ.grid
  prob  = problemAt(integ)
  checkCallback(avg, prob, grid, integ.exec)
  bindAverage!(avg, prob, grid.dim, integ.U)
  n     = nQuantities(avg)
  wantFields = join(avg.names, "\t")
  cells = restartOrder(grid)
  want  = [domainCellId(grid, c) for c in cells]
  got   = falses(length(cells))
  sums, previous = zeros(grid.nCells, n), zeros(grid.nCells, n)
  weight, last, fileTime = 0.0, NaN, NaN
  for path in restartPieces(dirName, step; prefix = "average")
    openRestartFile(path) do f
      if haskey(f.info, "fields")
        gotFields = restartInfo(f, "fields")
        gotFields == wantFields ||
          error("readAverage!: \"", path, "\" holds fields [",
                join(split(gotFields, "\t"), ", "), "] and this RunningAverage expects [",
                join(avg.names, ", "), "].")
      end
      restartVariables(f) == n ||
        error("readAverage!: \"", path, "\" holds ", restartVariables(f), " averages and this ",
              "one keeps ", n, ".")
      mine = restartRecords(restartKeys(f), want, cells, got)
      scatterSection!(sums, f, "state", mine)
      scatterSection!(previous, f, "cell.previous", mine)
      weight   = parse(Float64, restartInfo(f, "number.weight"))
      last     = parse(Float64, restartInfo(f, "number.last"))
      fileTime = restartTime(f)
    end
  end
  missing = globalSum(grid, count(!, got))
  missing == 0 ||
    error("readAverage!: the pieces in \"", dirName, "\" name all but ", missing,
          " of the ranks' owned cells.")
  fileTime == integ.t ||
    error("readAverage!: the average was written at t = ", fileTime, " and the run is at t = ",
          integ.t, ". Read the restart of the same step first.")
  avg.sums, avg.previous = storeLike(integ.U, sums), storeLike(integ.U, previous)
  avg.weight, avg.last = weight, last
  avg.mesh, avg.lastStep = grid.mesh, step
  return avg
end

# ---------------------------------------------------------------- statistic fields

function _checkAverageReady(what::AbstractString, avg::RunningAverage, hostGrid::Grid)
  avg.weight > 0 ||
    error(what, ": no time has been averaged over yet, from t = ", avg.start, ".")
  avg.mesh === hostGrid.mesh ||
    error(what, ": the RunningAverage belongs to a different mesh.")
  return
end

"""
    MeanField(avg, field)

The time average `<field>` formed on the backend from `avg`'s sums. Refused by
name if `field` is not averaged by `avg`.
"""
struct MeanField{F<:Field} <: Field
  avg   :: RunningAverage
  field :: F
end

MeanField(avg::RunningAverage, f) = MeanField(avg, asField(f))

fieldName(m::MeanField) = string("mean_", fieldName(m.field))
fieldWidth(m::MeanField, problem::Problem, dim::Integer) = fieldWidth(m.field, problem, dim)
fieldIsVector(m::MeanField, problem::Problem, dim::Int) = fieldIsVector(m.field, problem, dim)
fieldComponentNames(m::MeanField, problem::Problem, dim::Integer) =
  String[string("mean_", s) for s in fieldComponentNames(m.field, problem, dim)]

function fieldRefusal(m::MeanField, problem::Problem)
  why = fieldRefusal(m.field, problem)
  why === nothing || return why
  findFieldIndex(m.avg, m.field) === nothing &&
    return string("MeanField: ", fieldName(m.field), " is not averaged by this RunningAverage.")
  return nothing
end

function evaluateField!(out, col::Integer, m::MeanField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  _checkAverageReady(string("MeanField(", fieldName(m.field), ")"), m.avg, hostGrid)
  idx   = findFieldIndex(m.avg, m.field)
  r     = m.avg.fieldCols[idx]
  src0  = Int(first(r))
  w     = length(r)
  dst0  = Int(col)
  sums  = m.avg.sums
  invW  = 1.0 / m.avg.weight
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : size(out, 1)) do c
    if owned[c]
      for k = 0 : w - 1
        out[c, dst0 + k] = convert(eltype(out), sums[c, src0 + k] * invW)
      end
    else
      for k = 0 : w - 1
        out[c, dst0 + k] = zero(eltype(out))
      end
    end
  end
  return out
end

"""
    RMSField(avg, field)

The root-mean-square fluctuation `sqrt(<field'^2>) = sqrt(<field^2> - <field>^2)`
of each component of `field`, formed on the backend from `avg`'s sums. Refused
by name if `field` or `(field, field)` was not averaged by `avg`.
"""
struct RMSField{F<:Field} <: Field
  avg   :: RunningAverage
  field :: F
end

RMSField(avg::RunningAverage, f) = RMSField(avg, asField(f))

fieldName(m::RMSField) = string("rms_", fieldName(m.field))
fieldWidth(m::RMSField, problem::Problem, dim::Integer) = fieldWidth(m.field, problem, dim)
fieldIsVector(m::RMSField, problem::Problem, dim::Int) = fieldIsVector(m.field, problem, dim)
fieldComponentNames(m::RMSField, problem::Problem, dim::Integer) =
  String[string("rms_", s) for s in fieldComponentNames(m.field, problem, dim)]

function fieldRefusal(m::RMSField, problem::Problem)
  why = fieldRefusal(m.field, problem)
  why === nothing || return why
  findFieldIndex(m.avg, m.field) === nothing &&
    return string("RMSField: ", fieldName(m.field), " is not averaged by this RunningAverage.")
  findProductIndex(m.avg, m.field, m.field) === nothing &&
    return string("RMSField: the product (", fieldName(m.field), ", ", fieldName(m.field),
                  ") is not averaged by this RunningAverage.")
  return nothing
end

function evaluateField!(out, col::Integer, m::RMSField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  _checkAverageReady(string("RMSField(", fieldName(m.field), ")"), m.avg, hostGrid)
  fIdx   = findFieldIndex(m.avg, m.field)
  pIdx, _ = findProductIndex(m.avg, m.field, m.field)
  rf     = m.avg.fieldCols[fIdx]
  rp     = m.avg.prodCols[pIdx]
  srcF   = Int(first(rf))
  srcP   = Int(first(rp))
  w      = length(rf)
  dst0   = Int(col)
  sums   = m.avg.sums
  invW   = 1.0 / m.avg.weight
  owned  = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : size(out, 1)) do c
    if owned[c]
      for k = 1 : w
        diagOff = (k - 1) * w - ((k - 1) * (k - 2)) ÷ 2
        mu  = sums[c, srcF + k - 1] * invW
        sq  = sums[c, srcP + diagOff] * invW
        out[c, dst0 + k - 1] = convert(eltype(out), sqrt(max(sq - mu * mu, 0.0)))
      end
    else
      for k = 0 : w - 1
        out[c, dst0 + k] = zero(eltype(out))
      end
    end
  end
  return out
end

# The components a statistic of the product of 'f' and 'g' has: every pair
# (i, j) of theirs, or the upper triangle i <= j of a field's product with
# itself, which is how a RunningAverage keeps a product.
function productWidth(f::Field, g::Field, problem::Problem, dim::Integer)
  wa = fieldWidth(f, problem, dim)
  wb = fieldWidth(g, problem, dim)
  return f == g ? (wa * (wa + 1)) ÷ 2 : wa * wb
end

# Those components' names: 'name' alone for two scalars, else 'prefix' and the
# pair's own names.
function productComponentNames(name::String, prefix::String, f::Field, g::Field,
                               problem::Problem, dim::Integer)
  na = fieldComponentNames(f, problem, dim)
  nb = fieldComponentNames(g, problem, dim)
  length(na) == 1 && length(nb) == 1 && return String[name]
  out = String[]
  for i = 1 : length(na), j = (f == g ? i : 1) : length(nb)
    push!(out, string(prefix, na[i], "_", nb[j]))
  end
  return out
end

# Each of those components, its time mean from 'avg''s sums, less the product of
# the factors' means when 'centred', into columns from 'col' of 'out' on the
# owned cells, zero elsewhere. A product kept as (g, f) is read transposed.
function evaluateProduct!(out, col::Integer, avg::RunningAverage, f::Field, g::Field,
                          wa::Integer, wb::Integer, centred::Bool, hostGrid::Grid, exec)
  ip, transposed = findProductIndex(avg, f, g)
  srcP     = Int(first(avg.prodCols[ip]))
  srcA     = centred ? Int(first(avg.fieldCols[findFieldIndex(avg, f)])) : 0
  srcB     = centred ? Int(first(avg.fieldCols[findFieldIndex(avg, g)])) : 0
  selfProd = f == g
  nOut     = selfProd ? (wa * (wa + 1)) ÷ 2 : wa * wb
  dst0     = Int(col)
  sums     = avg.sums
  invW     = 1.0 / avg.weight
  owned    = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : size(out, 1)) do c
    if owned[c]
      p = 0
      for i = 1 : wa, j = (selfProd ? i : 1) : wb
        off = selfProd ? p : (transposed ? (j - 1) * wa + (i - 1) : (i - 1) * wb + (j - 1))
        s   = sums[c, srcP + off] * invW
        if centred
          s -= (sums[c, srcA + i - 1] * invW) * (sums[c, srcB + j - 1] * invW)
        end
        out[c, dst0 + p] = convert(eltype(out), s)
        p += 1
      end
    else
      for p = 0 : nOut - 1
        out[c, dst0 + p] = zero(eltype(out))
      end
    end
  end
  return out
end

"""
    ProductMeanField(avg, f, g)

The time average `<f g>` of the product of `f` and `g`, formed on the backend
from `avg`'s sums: every pair `(i, j)` of their components, or the upper
triangle (`i <= j`) for a field with itself, in the order `CovarianceField`
gives them. Refused by name if neither `(f, g)` nor `(g, f)` was averaged by
`avg`.
"""
struct ProductMeanField{FA<:Field,FB<:Field} <: Field
  avg    :: RunningAverage
  first  :: FA
  second :: FB
end

ProductMeanField(avg::RunningAverage, f, g) = ProductMeanField(avg, asField(f), asField(g))

fieldName(m::ProductMeanField) = string("mean_", fieldName(m.first), "_", fieldName(m.second))
fieldIsVector(::ProductMeanField, problem::Problem, dim::Int) = false
fieldWidth(m::ProductMeanField, problem::Problem, dim::Integer) =
  productWidth(m.first, m.second, problem, dim)
fieldComponentNames(m::ProductMeanField, problem::Problem, dim::Integer) =
  productComponentNames(fieldName(m), "mean_", m.first, m.second, problem, dim)

function fieldRefusal(m::ProductMeanField, problem::Problem)
  why = fieldRefusal(m.first, problem)
  why === nothing || return why
  why = fieldRefusal(m.second, problem)
  why === nothing || return why
  findProductIndex(m.avg, m.first, m.second) === nothing &&
    return string("ProductMeanField: the product (", fieldName(m.first), ", ",
                  fieldName(m.second), ") is not averaged by this RunningAverage.")
  return nothing
end

function evaluateField!(out, col::Integer, m::ProductMeanField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  _checkAverageReady(string("ProductMeanField(", fieldName(m.first), ", ", fieldName(m.second), ")"),
                     m.avg, hostGrid)
  wa = fieldWidth(m.first, problem, hostGrid.dim)
  wb = fieldWidth(m.second, problem, hostGrid.dim)
  return evaluateProduct!(out, col, m.avg, m.first, m.second, wa, wb, false, hostGrid, exec)
end

"""
    CovarianceField(avg, f, g)

The covariance `<f' g'> = <f g> - <f> <g>` formed on the backend from `avg`'s
sums. For a field with itself (`f == g`), keeps the upper triangle (`i <= j`) of
its components; for distinct fields, keeps every pair `(i, j)`. Refused by name
if `f`, `g` or their product was not averaged by `avg`.
"""
struct CovarianceField{FA<:Field,FB<:Field} <: Field
  avg    :: RunningAverage
  first  :: FA
  second :: FB
end

CovarianceField(avg::RunningAverage, f, g) = CovarianceField(avg, asField(f), asField(g))

fieldName(m::CovarianceField) = string("cov_", fieldName(m.first), "_", fieldName(m.second))
fieldIsVector(::CovarianceField, problem::Problem, dim::Int) = false

fieldWidth(m::CovarianceField, problem::Problem, dim::Integer) =
  productWidth(m.first, m.second, problem, dim)
fieldComponentNames(m::CovarianceField, problem::Problem, dim::Integer) =
  productComponentNames(fieldName(m), "cov_", m.first, m.second, problem, dim)

function fieldRefusal(m::CovarianceField, problem::Problem)
  why = fieldRefusal(m.first, problem)
  why === nothing || return why
  why = fieldRefusal(m.second, problem)
  why === nothing || return why
  findFieldIndex(m.avg, m.first) === nothing &&
    return string("CovarianceField: ", fieldName(m.first),
                  " is not averaged by this RunningAverage.")
  findFieldIndex(m.avg, m.second) === nothing &&
    return string("CovarianceField: ", fieldName(m.second),
                  " is not averaged by this RunningAverage.")
  findProductIndex(m.avg, m.first, m.second) === nothing &&
    return string("CovarianceField: the product (", fieldName(m.first), ", ",
                  fieldName(m.second), ") is not averaged by this RunningAverage.")
  return nothing
end

function evaluateField!(out, col::Integer, m::CovarianceField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  _checkAverageReady(string("CovarianceField(", fieldName(m.first), ", ", fieldName(m.second), ")"),
                     m.avg, hostGrid)
  wa = fieldWidth(m.first, problem, hostGrid.dim)
  wb = fieldWidth(m.second, problem, hostGrid.dim)
  return evaluateProduct!(out, col, m.avg, m.first, m.second, wa, wb, true, hostGrid, exec)
end

"""
    FavreMeanField(avg, field)

The density-weighted (Favre) mean `<rho field> / <rho>` formed on the backend
from `avg`'s sums. Refused by name if `DensityField()` or the product
`(DensityField(), field)` was not averaged by `avg`.
"""
struct FavreMeanField{F<:Field} <: Field
  avg   :: RunningAverage
  field :: F
end

FavreMeanField(avg::RunningAverage, f) = FavreMeanField(avg, asField(f))

fieldName(m::FavreMeanField) = string("favre_", fieldName(m.field))
fieldWidth(m::FavreMeanField, problem::Problem, dim::Integer) = fieldWidth(m.field, problem, dim)
fieldIsVector(m::FavreMeanField, problem::Problem, dim::Int) = fieldIsVector(m.field, problem, dim)
fieldComponentNames(m::FavreMeanField, problem::Problem, dim::Integer) =
  String[string("favre_", s) for s in fieldComponentNames(m.field, problem, dim)]

function fieldRefusal(m::FavreMeanField, problem::Problem)
  why = fieldRefusal(DensityField(), problem)
  why === nothing || return why
  why = fieldRefusal(m.field, problem)
  why === nothing || return why
  findFieldIndex(m.avg, DensityField()) === nothing &&
    return "FavreMeanField: DensityField() is not averaged by this RunningAverage."
  findProductIndex(m.avg, DensityField(), m.field) === nothing &&
    return string("FavreMeanField: the product (DensityField(), ", fieldName(m.field),
                  ") is not averaged by this RunningAverage.")
  return nothing
end

function evaluateField!(out, col::Integer, m::FavreMeanField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  _checkAverageReady(string("FavreMeanField(", fieldName(m.field), ")"), m.avg, hostGrid)
  iRho    = findFieldIndex(m.avg, DensityField())
  iProd, _ = findProductIndex(m.avg, DensityField(), m.field)
  srcRho  = Int(first(m.avg.fieldCols[iRho]))
  rp      = m.avg.prodCols[iProd]
  srcP    = Int(first(rp))
  w       = length(rp)
  dst0    = Int(col)
  sums    = m.avg.sums
  owned   = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : size(out, 1)) do c
    if owned[c]
      rhoSum = sums[c, srcRho]
      for k = 0 : w - 1
        out[c, dst0 + k] = convert(eltype(out), sums[c, srcP + k] / rhoSum)
      end
    else
      for k = 0 : w - 1
        out[c, dst0 + k] = zero(eltype(out))
      end
    end
  end
  return out
end

const StatisticField = Union{MeanField,ProductMeanField,RMSField,CovarianceField,FavreMeanField}

fieldReadsState(::StatisticField) = false

evaluateForGradient!(W, m::StatisticField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, m, problem, hostGrid, U, V, ws, exec)
