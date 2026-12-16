
# Serial runs execute the same collectives, differing only in their results.

"""
    SerialComm()

The communicator of a run in one process, the default. A grid built with it
is the one-rank decomposition, which is the serial run.
"""
struct SerialComm <: Communicator end

"""
    nRanks(comm)
    nRanks(grid)

The number of ranks of a communicator or a decomposed grid.
"""
@inline nRanks(::SerialComm) = 1

"""
    myRank(comm)
    myRank(grid)

This process's rank, from 0.
"""
@inline myRank(::SerialComm) = 0

# Min, max, and and or are exact and associative across rank counts.
# Floating-point sum is not associative.
@inline globalMin(::SerialComm, x) = x
@inline globalMax(::SerialComm, x) = x
@inline globalSum(::SerialComm, x) = x
@inline globalAnd(::SerialComm, x) = x
@inline globalOr(::SerialComm, x)  = x

@inline barrier(::SerialComm) = nothing

# Gather every rank's value in rank order.
@inline allGather(::SerialComm, x) = [x]

# Every rank's messages to every rank: 'send[s]' is what this rank sends rank
# s - 1, of any length, and the answer's r-th entry what rank r - 1 sent it.
allToAll(::SerialComm, send::Vector{Vector{T}}) where {T} = [copy(send[1])]

# The same in buffers the caller holds: 'send' this rank's messages one after
# another, 'sendCounts[s]' values for rank s - 1, and 'recv' every sender's in
# rank order, 'recvCounts[r]' values from rank r - 1, which the caller knows. A
# collective. Here through 'allToAll', a message a rank; MPI's exchanges the
# buffers themselves, so a run under it allocates nothing for what it sends.
function allToAll!(comm::Communicator, recv::AbstractVector, recvCounts, send::AbstractVector, sendCounts)
  messages = Vector{Vector{eltype(send)}}(undef, length(sendCounts))
  first = 0
  for s in eachindex(sendCounts)
    messages[s] = Array(view(send, first + 1 : first + sendCounts[s]))
    first += sendCounts[s]
  end
  got = allToAll(comm, messages)
  first = 0
  for r in eachindex(recvCounts)
    length(got[r]) == recvCounts[r] ||
      error("allToAll!: rank ", r - 1, " sent ", length(got[r]), " values where ", recvCounts[r], " were expected.")
    copyto!(view(recv, first + 1 : first + recvCounts[r]), got[r])
    first += recvCounts[r]
  end
  return recv
end


# Local send and receive indices built once by matching global ids.
struct HaloNeighbour
  rank      :: Int64          # who this is with
  sendCells :: Vector{Int64}  # local indices of owned cells to pack, in order
  recvCells :: Vector{Int64}  # local indices of halo cells to fill, same order
end

HaloNeighbour(rank::Integer) = HaloNeighbour(Int64(rank), Int64[], Int64[])

@inline nSend(n::HaloNeighbour) = length(n.sendCells)
@inline nRecv(n::HaloNeighbour) = length(n.recvCells)

# The halo's index lists, flat and in the partition's neighbour order, which the
# mesh carries so that a device holds its own copy. Where each neighbour's
# lists begin follows from their lengths, which the partition's host lists
# give: only the host reads it.
struct HaloLists{VI}
  sendCells :: VI
  recvCells :: VI
end
launchConverted!(HaloLists)

const HaloListsH = HaloLists{Vector{Int64}}

HaloLists(nbrs::AbstractVector{HaloNeighbour}) =
  HaloListsH(reduce(vcat, (n.sendCells for n in nbrs); init = Int64[]),
             reduce(vcat, (n.recvCells for n in nbrs); init = Int64[]))

emptyHalo() = HaloLists(HaloNeighbour[])

# Neighbour i's send and receive lists, as the loops that pack and unpack read
# them: the host lists themselves, or views of a mesh's flat lists.
@inline neighbourLists(nbrs, ::Nothing, i) = (nbrs[i].sendCells, nbrs[i].recvCells)

@inline function neighbourLists(nbrs, lists::HaloLists, i)
  so, ro = 0, 0
  for j = 1:i-1
    so += nSend(nbrs[j])
    ro += nRecv(nbrs[j])
  end
  return (view(lists.sendCells, so + 1 : so + nSend(nbrs[i])),
          view(lists.recvCells, ro + 1 : ro + nRecv(nbrs[i])))
end


# This rank's partition. 'comm' is abstractly typed because it is read once per
# collective rather than once per cell.
mutable struct Partition
  comm       :: Communicator
  rank       :: Int64
  nRanks     :: Int64
  neighbour  :: Vector{HaloNeighbour}
  haloDepth  :: Int64
  globalCell :: Vector{Int64}   # local index -> global id (a Morton code)
end

# The undecomposed partition: every cell is owned and there are no neighbours.
# A domain built with it takes each cell's global identity from its mesh.
emptyPartition() = Partition(SerialComm(), 0, 1, HaloNeighbour[], 0, Int64[])

@inline isDecomposed(part::Partition) = !isempty(part.neighbour)
@inline isDecomposed(grid::Grid)      = isDecomposed(grid.partition)

@inline globalCellId(grid::Grid, c::Integer) = grid.partition.globalCell[c]

# Total halo traffic, for reporting and for sizing exchange buffers.
haloSendCount(part::Partition) = sum(nSend(n) for n in part.neighbour; init = 0)
haloRecvCount(part::Partition) = sum(nRecv(n) for n in part.neighbour; init = 0)

"""
    partitionStat(grid.partition)

Print this rank's part of a decomposition: its rank, halo depth, neighbours and
the cells it sends and receives.
"""
function partitionStat(part::Partition)
  println("rank:        ", part.rank, " of ", part.nRanks)
  println("halo depth:  ", part.haloDepth)
  println("neighbours:  ", length(part.neighbour),
          "  (send ", haloSendCount(part), ", recv ", haloRecvCount(part), " cells)")
  for n in part.neighbour
    println("   rank ", n.rank, ": send ", nSend(n), ", recv ", nRecv(n))
  end
end


@inline communicator(grid) = grid.partition.comm

# Read rank counts from the partition so decomposed SerialComm grids work.
@inline nRanks(grid::Grid) = grid.partition.nRanks
@inline myRank(grid::Grid) = grid.partition.rank

@inline globalMin(grid::Grid, x) = globalMin(communicator(grid), x)
@inline globalMax(grid::Grid, x) = globalMax(communicator(grid), x)

"""
    globalSum(grid, x)

The sum of `x` over the ranks of `grid`, on every rank: a total each rank
formed over its own cells. It is a collective. A sum's rounding depends on the
rank count, where a minimum's and a maximum's do not.
"""
@inline globalSum(grid::Grid, x) = globalSum(communicator(grid), x)
@inline globalAnd(grid::Grid, x) = globalAnd(communicator(grid), x)
@inline globalOr(grid::Grid, x)  = globalOr(communicator(grid), x)
@inline barrier(grid::Grid)      = barrier(communicator(grid))

"""
    allGather(grid, x)

Every rank's `x`, in rank order, on every rank. It is a collective.
"""
function allGather(grid::Grid, x)
  vals = allGather(communicator(grid), x)
  length(vals) == nRanks(grid) ||
    error("allGather returned ", length(vals), " value(s) for a partition of ",
          nRanks(grid), " rank(s): this grid has no transport. ",
          "Use LoopbackComm for testing, or load MPI.jl (`using MPI`) and pass Oblique.MPIComm().")
  return vals
end


"""
    reduceSum(grid, A, cols)

The sum of the columns `cols` of `A`, one row per cell, over the owned cells
and every rank. It is a collective, and serial within a rank, so its order is
the same at any thread count. On cells of different sizes a conserved total is
weighted by `cellVolume`, which this does not do.
"""
function reduceSum(grid, A::AbstractMatrix, cols)
  s = zero(eltype(A))
  for c in axes(A, 1)
    isOwned(grid, c) || continue
    for k in cols
      s += A[c, k]
    end
  end
  return globalSum(grid, s)
end

"""
    reduceMax(grid, A, cols)

The largest value in the columns `cols` of `A` over the owned cells and every
rank. It is a collective, and exact on any rank count.
"""
function reduceMax(grid, A::AbstractMatrix, cols)
  m = typemin(eltype(A))
  for c in axes(A, 1)
    isOwned(grid, c) || continue
    for k in cols
      m = max(m, A[c, k])
    end
  end
  return globalMax(grid, m)
end

"""
    reduceMin(grid, A, cols)

The smallest value in the columns `cols` of `A` over the owned cells and every
rank. It is a collective, and exact on any rank count.
"""
function reduceMin(grid, A::AbstractMatrix, cols)
  m = typemax(eltype(A))
  for c in axes(A, 1)
    isOwned(grid, c) || continue
    for k in cols
      m = min(m, A[c, k])
    end
  end
  return globalMin(grid, m)
end


# Exchange halo values using index lists built at setup. Only U is exchanged;
# V and slopes are recomputed locally. Buffers remain live until the complete
# synchronisation finishes.

# Both walk the solution array one cell at a time, so on a device they are
# kernels and the list they walk has to live there too. The loop is over
# the LIST rather than over the columns, because the list is what the index
# arrays are indexed by and one work item per cell is the shape a device wants;
# 'ncols' is small and is the inner loop either way.
@inline function packCells!(buf, A, cells, ncols, exec)
  forEachCell(exec, eachindex(cells)) do i
    c = cells[i]
    for k = 1:ncols
      buf[i, k] = A[c, k]
    end
  end
  return
end

@inline function unpackCells!(A, buf, cells, ncols, exec)
  forEachCell(exec, eachindex(cells)) do i
    c = cells[i]
    for k = 1:ncols
      A[c, k] = buf[i, k]
    end
  end
  return
end

# Accept vectors for Krylov exchanges and matrices for state exchanges.
#
# The backend is explicit and has no default, for the reason 'haloDepth' has
# none: the pack and unpack walk the array one cell at a time, so where the
# array is a device's the exchange is a pair of kernels and where it is the
# host's it is host control flow. A solver loop passes the run's backend; the
# regrid and the setup exchanges are host-side by design and say 'SerialExec()'.
function exchangeHalo!(grid::Grid, A::AbstractVecOrMat, ws, exec::ExecutionBackend)
  part = grid.partition
  isempty(part.neighbour) && return     # undecomposed: one branch, nothing else

  m = mark!(ws)
  exchange!(part.comm, part.neighbour, gridView(grid, exec).halo, A, A, ws, exec)
  release!(ws, m)
  return
end

# Exchange between caller-supplied arrays and lists. Do not return early on an
# empty list because every rank must enter the collective.
function exchangeCells!(comm::Communicator, nbrs::Vector{HaloNeighbour},
                        Asend::AbstractVecOrMat, Arecv::AbstractVecOrMat, ws,
                        exec::ExecutionBackend)
  size(Asend, 2) == size(Arecv, 2) ||
    error("exchangeCells!: the send array has ", size(Asend, 2),
          " column(s) and the receive array ", size(Arecv, 2))

  m = mark!(ws)
  exchange!(comm, nbrs, nothing, Asend, Arecv, ws, exec)
  release!(ws, m)
  return
end

"""
    MPIComm()
    MPIComm(comm)

The communicator of a run over MPI ranks, `MPI.COMM_WORLD`'s when given no
argument. Available once MPI.jl is loaded (`using MPI`), which initialises MPI.
Every rank runs the same driver on its own piece of the grid, and every owned
cell matches the serial run bit for bit.
"""
struct MPIComm{C} <: Communicator
  comm :: C
end

MPIComm() = _mpiComm()
_mpiComm(args...) =
  error("MPIComm needs MPI.jl; load it with `using MPI` first.")

function stagesThroughHost end


# One rank's exchange with itself. A periodic grid on one rank is its own
# neighbour, its halo the copies of its own cells across the periodic sides, so
# each send list's cells are copied straight to its receive list's. Any other
# neighbour needs a transport.
function exchange!(comm::SerialComm, nbrs, lists, Asend, Arecv, ws, exec)
  ncols = size(Asend, 2)
  for (i, n) in enumerate(nbrs)
    n.rank == 0 ||
      error("SerialComm cannot exchange with rank ", n.rank, ": it has no transport. ",
            "Use LoopbackComm for testing, or load MPI.jl (`using MPI`) and pass Oblique.MPIComm().")
    send, recv = neighbourLists(nbrs, lists, i)
    forEachCell(exec, eachindex(recv)) do j
      r, s = recv[j], send[j]
      for k = 1:ncols
        Arecv[r, k] = Asend[s, k]
      end
    end
  end
  return
end


# Run every rank as an asynchronous task in one process for MPI-free tests.
# The same pack/unpack lists are used, reductions fold in rank order, and
# mismatched collectives raise instead of hanging.
mutable struct LoopbackWorld
  grids   :: Vector{Any}
  arrays  :: Vector{Any}     # (array, send lists, backend) each rank exchanges this round
  # Rendezvous state used only during a lockstep session.
  cond      :: Base.Condition   # Base, not Threads: single-threaded by construction
  inSession :: Bool
  nTotal    :: Int64
  nActive   :: Int64            # tasks not yet finished
  arrived   :: Int64            # tasks waiting in the current collective
  round     :: Int64            # completed collectives, the wake-up predicate
  tag       :: Symbol           # which collective, so a divergence can be named
  values    :: Vector{Any}
  result    :: Any
  failure   :: Union{Nothing,Tuple{Int64,Any}}
end

LoopbackWorld(n::Integer) =
  LoopbackWorld(Vector{Any}(nothing, n), Vector{Any}(nothing, n),
                Base.Condition(), false, Int64(n), 0, 0, 0, :none,
                Vector{Any}(nothing, n), nothing, nothing)

struct LoopbackComm <: Communicator
  world :: LoopbackWorld
  rank  :: Int64
end

@inline nRanks(c::LoopbackComm) = length(c.world.grids)
@inline myRank(c::LoopbackComm) = c.rank


"""
    lockstep(f, world::LoopbackWorld)

Run 'f(r)' for every rank 'r = 1:n' at once, so that the collectives inside them
can meet. Returns when all of them have; re-raises the first exception any rank
hit, with its own stack rather than a wrapper's.
"""
function lockstep(f, world::LoopbackWorld)
  n = world.nTotal
  world.inSession = true
  world.nActive   = n
  world.arrived   = 0
  world.round     = 0
  world.tag       = :none
  world.failure   = nothing
  fill!(world.values, nothing)

  tasks = map(1:n) do r
    @async begin
      try
        f(r)
      catch e
        world.failure === nothing && (world.failure = (Int64(r), e))
      finally
        world.nActive -= 1
        # Raise when a rank leaves while peers still wait in a collective.
        if world.arrived > 0 && world.failure === nothing
          world.failure = (Int64(r), ErrorException(
            "LoopbackComm: rank $(r-1) finished while $(world.arrived) rank(s) wait " *
            "in collective :$(world.tag). The ranks have diverged; under MPI this is a hang."))
        end
        world.failure === nothing || notify(world.cond; all = true)
      end
    end
  end

  try
    for t in tasks
      try
        wait(t)
      catch
        world.failure === nothing && rethrow()
      end
    end
  finally
    world.inSession = false
  end

  world.failure === nothing || throw(world.failure[2])
  return
end

# N-way rendezvous. The last rank folds the values and wakes the others.
function rendezvous!(comm::LoopbackComm, tag::Symbol, value, op; gather::Bool = false)
  world = comm.world

  world.inSession ||
    error("LoopbackComm: collective :", tag, " outside a lockstep session. ",
          "A sequential sweep cannot reduce over ranks that have not run yet; ",
          "drive the ranks with lockstep(f, world).")
  world.failure === nothing || throw(world.failure[2])

  # Reject a collective reached after another rank has finished the session.
  world.nActive == world.nTotal ||
    error("LoopbackComm: rank ", comm.rank, " reached collective :", tag, " after ",
          world.nTotal - world.nActive, " rank(s) had finished. ",
          "The ranks have diverged; under MPI this is a hang.")

  if world.arrived == 0
    world.tag = tag
  elseif world.tag !== tag
    error("LoopbackComm: rank ", comm.rank, " reached collective :", tag,
          " while other ranks are in :", world.tag,
          ". The ranks have diverged; under MPI this is a deadlock.")
  end

  world.values[comm.rank + 1] = value
  world.arrived += 1

  if world.arrived == world.nActive
    # Fold in rank order for reproducibility; gather keeps that ordered list.
    if gather
      world.result = copy(world.values)
    else
      acc = world.values[1]
      for r = 2:world.nTotal
        acc = op(acc, world.values[r])
      end
      world.result = acc
    end
    world.arrived = 0
    world.round  += 1
    notify(world.cond; all = true)
  else
    myRound = world.round
    while world.round == myRound
      world.failure === nothing || throw(world.failure[2])
      wait(world.cond)
    end
  end

  return world.result
end

# Fold across all ranks. Min and max match serial bit for bit; sums may not.
@inline globalMin(c::LoopbackComm, x) = rendezvous!(c, :globalMin, x, min)
@inline globalMax(c::LoopbackComm, x) = rendezvous!(c, :globalMax, x, max)
@inline globalSum(c::LoopbackComm, x) = rendezvous!(c, :globalSum, x, +)
@inline globalAnd(c::LoopbackComm, x) = rendezvous!(c, :globalAnd, x, &)
@inline globalOr(c::LoopbackComm, x)  = rendezvous!(c, :globalOr,  x, |)

# Collective that returns every rank's value instead of folding them.
@inline allGather(c::LoopbackComm, x) = rendezvous!(c, :allGather, x, _barrierOp; gather = true)

_barrierOp(a, b) = nothing

function allToAll(c::LoopbackComm, send::Vector{Vector{T}}) where {T}
  sent = rendezvous!(c, :allToAll, send, _barrierOp; gather = true)
  return Vector{T}[copy(sent[r][c.rank + 1]) for r in eachindex(sent)]
end

@inline barrier(c::LoopbackComm) = (rendezvous!(c, :barrier, nothing, _barrierOp); nothing)

function exchange!(comm::LoopbackComm, nbrs, lists, Asend, Arecv, ws, exec)
  world = comm.world
  ncols = size(Asend, 2)

  # Publish arrays and lists per round because both may change between exchanges.
  world.arrays[comm.rank + 1] = (Asend, nbrs, lists)
  rendezvous!(comm, :exchangePublish, nothing, _barrierOp)

  for (i, n) in enumerate(nbrs)
    published = world.arrays[n.rank + 1]
    published === nothing &&
      error("LoopbackComm: rank ", n.rank, " has not registered an array for this round")
    peerA, peerNbrs, peerLists = published

    # Read the peer's send list for this rank.
    back = findall(p -> p.rank == comm.rank, peerNbrs)
    length(back) == 1 ||
      error("LoopbackComm: rank ", n.rank, " has ", length(back),
            " neighbour entries for rank ", comm.rank, ", expected 1")
    peerSend = neighbourLists(peerNbrs, peerLists, back[1])[1]
    recv     = neighbourLists(nbrs, lists, i)[2]

    length(peerSend) == length(recv) ||
      error("LoopbackComm: rank ", comm.rank, " expects ", length(recv),
            " cells from rank ", n.rank, " but it sends ", length(peerSend))

    mb  = mark!(ws)
    buf = alloc!(ws, length(peerSend), ncols)
    packCells!(buf, peerA, peerSend, ncols, exec)
    unpackCells!(Arecv, buf, recv, ncols, exec)
    release!(ws, mb)
  end

  # Keep buffers alive until every rank has read them.
  rendezvous!(comm, :exchangeDone, nothing, _barrierOp)
  return
end

# Exchange one array per rank, also used to test halo lists directly.
function exchangeAll!(grids, world, arrays, wss)
  lockstep(world) do r
    exchangeHalo!(grids[r], arrays[r], wss[r], SerialExec())
  end
  return
end


# Raise recorded SolverFailure values only after a global reduction so all
# ranks take the same failure branch. 'detail' says more of the failure where
# the caller knows it, such as which coefficient of a solver broke down.
function checkFailure(grid, f::SolverFailure, what::AbstractString = "", detail::AbstractString = "")
  anyFailed = globalOr(grid, !succeeded(f))
  anyFailed || return

  where = isempty(what) ? "" : " in " * what
  if succeeded(f)
    # Another rank failed; raise here so all ranks stop together.
    error("Solver failure", where, " on another rank (rank ", myRank(grid), " was clean).")
  end

  more = f.count > 1 ? " ($(f.count) cells affected)" : ""
  rank = nRanks(grid) > 1 ? " on rank $(myRank(grid))" : ""
  said = isempty(detail) ? "" : ": " * detail
  error("Solver failure", where, rank, ": ", describeFailure(f), said, more)
end
