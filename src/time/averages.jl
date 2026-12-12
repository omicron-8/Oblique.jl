# Statistics over time: a running average of the state's columns and of their
# products, kept by a callback beside the run, from which a driver forms the
# mean flow and the Reynolds stresses. Its sums are in the run's storage and a
# loop over the owned cells advances them after each step; the host reads them
# only for the average and the file.

"""
    RunningAverage(columns; products = (), start = 0.0, dir = nothing, interval = 0)

A callback keeping, in every cell, the time average of the columns `columns` of
`U` and of the `products`, pairs of columns, by the trapezoidal rule over the
run's steps from its first state at or after `start`, so a steady field
averages to itself and one varying linearly in time to its mean, in `Float64`
whatever the state's float type. The sums are kept where the state is, on a
device in its memory, and `average(avg)` returns the average on the host. With
`dir`, it writes its own file there, `average<step>.obq`, after every
`interval`-th step and after a solve's last, beside a `Restart`'s, and
`readAverage!` takes it back for a continuation. A mesh that changes under it is
refused: keep refinement fixed where a statistic is taken. It keeps a sum, so
each run needs its own.
"""
mutable struct RunningAverage
  const columns  :: Vector{Int64}
  const products :: Vector{Tuple{Int64,Int64}}
  const start    :: Float64
  const dirName  :: Union{Nothing,String}
  const interval :: Int64
  sums     :: Any               # each cell's integral over time of each quantity, in the run's storage
  previous :: Any               # ...and its quantities at the last sample
  factors  :: Any               # each quantity's columns, '(a, b)' for a product and '(a, 0)' alone
  last     :: Float64           # the last sample's time, NaN before the first
  weight   :: Float64           # the time integrated over
  mesh     :: Any               # the mesh the sums belong to
  lastStep :: Int64             # the step of the last file written
end

function RunningAverage(columns; products = (), start::Real = 0.0, dir = nothing,
                        interval::Integer = 0)
  cols  = Int64.(collect(columns))
  prods = Tuple{Int64,Int64}[(Int64(a), Int64(b)) for (a, b) in products]
  isempty(cols) && isempty(prods) && error("RunningAverage: nothing to average.")
  interval >= 0 || error("RunningAverage: the interval counts steps, at least none.")
  return RunningAverage(cols, prods, Float64(start), dir === nothing ? nothing : String(dir),
                        Int64(interval), nothing, nothing, nothing, NaN, 0.0, nothing, -1)
end

nQuantities(avg::RunningAverage) = length(avg.columns) + length(avg.products)

# Each quantity's columns of U, a row each: '(k, 0)' for a column alone and
# '(a, b)' for a product.
quantityFactors(avg::RunningAverage) =
  Int64[[avg.columns; first.(avg.products)] [zeros(Int64, length(avg.columns)); last.(avg.products)]]

# Every owned cell's quantities of the state as it stands, each in 'Float64'
# however the state is held, added to the sums by the trapezoidal rule over
# 'dt' from the last sample, or at the first sample only kept.
function accumulateAverage!(sums, previous, U, factors, owned, dt, initial, exec)
  nq = size(sums, 2)
  forEachCell(exec, 1 : size(sums, 1)) do c
    owned[c] || return
    for j = 1 : nq
      a, b = factors[j, 1], factors[j, 2]
      q = b == 0 ? Float64(U[c, a]) : Float64(U[c, a] * U[c, b])
      initial || (sums[c, j] += (previous[c, j] + q) / 2 * dt)
      previous[c, j] = q
    end
  end
  return
end

function sample!(avg::RunningAverage, integ)
  grid = integ.grid
  avg.mesh === nothing || avg.mesh === grid.mesh ||
    error("RunningAverage: the mesh changed under the average, which a regrid does. ",
          "Keep the refinement fixed where a statistic is taken.")
  initial = isnan(avg.last)
  if initial
    avg.sums     = zerosLike(integ.U, Float64, grid.nCells, nQuantities(avg))
    avg.previous = zerosLike(integ.U, Float64, grid.nCells, nQuantities(avg))
    avg.mesh     = grid.mesh
  end
  avg.factors === nothing && (avg.factors = storeLike(integ.U, quantityFactors(avg)))
  dt = initial ? 0.0 : integ.t - avg.last
  accumulateAverage!(avg.sums, avg.previous, integ.U, avg.factors, ownedMask(grid, integ.exec), dt,
                     initial, integ.exec)
  initial || (avg.weight += dt)
  avg.last = integ.t
  return
end

function initialize!(avg::RunningAverage, integ)
  isnan(avg.last) && integ.t >= avg.start && sample!(avg, integ)
  return
end

function afterStep!(avg::RunningAverage, integ)
  integ.t >= avg.start && sample!(avg, integ)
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
cells, zero but on the owned ones, and a column for each column it averages
and then each product, in the order given.
"""
function average(avg::RunningAverage)
  avg.weight > 0 ||
    error("RunningAverage: no time has been averaged over yet, from t = ", avg.start, ".")
  return Array(avg.sums) ./ avg.weight
end

# This rank's piece of the average's file: the sums keyed by the cells, as a
# restart writes the state, and the last sample beside them.
function writeAverage(avg::RunningAverage, integ)
  grid = integ.grid
  isnan(avg.last) && return
  path = restartFileName(avg.dirName, integ.step; prefix = "average",
                         rank = nRanks(grid) > 1 ? myRank(grid) : nothing)
  mkpath(avg.dirName)
  writeRestartFile(path, grid, Array(avg.sums), integ.t, integ.step;
                   state = SchemeState(cells = (previous = Array(avg.previous),),
                                       numbers = (weight = avg.weight, last = avg.last)))
  avg.lastStep = integ.step
  return path
end

"""
    readAverage!(avg, integ, dir, step)

Take back the running average `avg`'s state from the file it wrote to `dir`
after `step`, every piece of it, after `readRestart!` has taken back the run
at that step, so the average goes on as the uninterrupted run's. Any rank
count reads any. A collective.
"""
function readAverage!(avg::RunningAverage, integ, dirName::AbstractString, step::Integer)
  grid  = integ.grid
  n     = nQuantities(avg)
  cells = restartOrder(grid)
  want  = [domainCellId(grid, c) for c in cells]
  got   = falses(length(cells))
  sums, previous = zeros(grid.nCells, n), zeros(grid.nCells, n)
  weight, last = 0.0, NaN
  for path in restartPieces(dirName, step; prefix = "average")
    openRestartFile(path) do f
      restartVariables(f) == n ||
        error("readAverage!: \"", path, "\" holds ", restartVariables(f), " averages and this ",
              "one keeps ", n, ".")
      mine = restartRecords(restartKeys(f), want, cells, got)
      scatterSection!(sums, f, "state", mine)
      scatterSection!(previous, f, "cell.previous", mine)
      weight = parse(Float64, restartInfo(f, "number.weight"))
      last   = parse(Float64, restartInfo(f, "number.last"))
    end
  end
  missing = globalSum(grid, count(!, got))
  missing == 0 ||
    error("readAverage!: the pieces in \"", dirName, "\" name all but ", missing,
          " of the ranks' owned cells.")
  last == integ.t ||
    error("readAverage!: the average was written at t = ", last, " and the run is at t = ",
          integ.t, ". Read the restart of the same step first.")
  avg.sums, avg.previous = storeLike(integ.U, sums), storeLike(integ.U, previous)
  avg.weight, avg.last = weight, last
  avg.mesh, avg.lastStep = grid.mesh, step
  return avg
end
