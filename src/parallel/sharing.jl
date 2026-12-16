# Sharing a pointwise loop's cells across ranks. The mesh's partition balances
# the flow, whose cost is the same in every cell; a loop whose cost varies by
# cell, a reaction's, is balanced apart from it: a rank predicted to cost more
# than the mean sends some of its cells' values to a rank predicted below it,
# which computes them and sends the results back.

abstract type CellSharing end

"""
    KeepCells()

Each rank of a decomposed run integrates its own cells' reaction. See
[`ShareCells`](@ref).
"""
struct KeepCells <: CellSharing end

"""
    ShareCells(; tolerance = 0.05)

The ranks of a decomposed run share each pass of their cells' reaction. Before
it, every rank's load is gathered, each cell counting the substeps it took in
the same pass a step before. Where the largest exceeds the mean by more than
`tolerance`, the ranks above the mean send some cells' states to the ranks
below it, which integrate them and send the results back. The mesh keeps its
partition. A cell's integration is the same arithmetic on any rank, so every
result is the one each rank would compute alone. One rank, or a balanced run,
moves nothing.
"""
struct ShareCells <: CellSharing
  tolerance :: Float64
  function ShareCells(tolerance::Real)
    tolerance >= 0 || error("ShareCells: the tolerance cannot be negative, not ", tolerance, ".")
    return new(Float64(tolerance))
  end
end

ShareCells(; tolerance::Real = 0.05) = ShareCells(tolerance)

# The transfers that bring every rank's load to the mean, '(from, to, load)'
# with ranks from 0: the ranks above the mean paired with those below in rank
# order, each transfer the smaller of the one's excess and the other's
# deficit, so no rank both sends and receives. Every rank makes the same list
# from the same loads. It is empty when the largest load is within
# 'tolerance' of the mean.
function sharingPlan(loads::AbstractVector, tolerance::Real)
  P    = length(loads)
  plan = Tuple{Int,Int,Float64}[]
  P > 1 || return plan
  mean = sum(Float64, loads) / P
  maximum(loads) > (1 + tolerance) * mean || return plan
  excess = [Float64(l) - mean for l in loads]
  s, r = 1, 1
  while true
    while s <= P && excess[s] <= 0
      s += 1
    end
    while r <= P && excess[r] >= 0
      r += 1
    end
    (s > P || r > P) && break
    # The smaller is taken whole, which leaves its side at zero exactly.
    amount = min(excess[s], -excess[r])
    push!(plan, (s - 1, r - 1, amount))
    excess[s] -= amount
    excess[r] += amount
  end
  return plan
end

# This rank's part of a shared pass: the owned cells it computes itself, which
# are its owned cells up to and with 'last', 'nKept' of them, and those it sends
# each rank, 'sent[r + 1]' to rank 'r'. The kept cells are a bound and not a
# list, so a pass allocates nothing for the cells a rank keeps.
struct CellShare
  last  :: Int
  nKept :: Int
  sent  :: Vector{Vector{Int}}
end

@inline nSent(share::CellShare) = sum(length, share.sent)

# How this rank's owned cells are shared in a pass, each costing its
# 'weight[c]', a vector over the cells on the backend, and at least one, every
# cell one where 'weight' is nothing: nothing when every rank keeps its own.
# Under 'ShareCells' on more than one rank it is a collective, and what it
# decides is decided alike on every rank. A sending rank gives each transfer
# the cells from the end of its owned cells that bring it nearest its load.
shareCells(::KeepCells, grid, weight) = nothing

function shareCells(sharing::ShareCells, grid, cost)
  P = nRanks(grid)
  P > 1 || return nothing
  weight = hostCells(cost)
  load   = Int64(0)
  nOwned = 0
  for c = 1:grid.nCells
    isOwned(grid, c) || continue
    load   += cellWeight(weight, c)
    nOwned += 1
  end
  plan = sharingPlan(allGather(grid, load), sharing.tolerance)
  isempty(plan) && return nothing
  me   = myRank(grid)
  sent = [Int[] for _ = 1:P]
  # 'last' is the last owned cell kept, of 'kept'; each cell given walks it down.
  last = grid.nCells
  while last > 0 && !isOwned(grid, last)
    last -= 1
  end
  kept = nOwned
  for (from, to, amount) in plan
    from == me || continue
    taken = 0.0
    while kept > 1 && taken + cellWeight(weight, last) / 2 < amount
      push!(sent[to + 1], last)
      taken += cellWeight(weight, last)
      kept  -= 1
      last  -= 1
      while !isOwned(grid, last)
        last -= 1
      end
    end
  end
  return CellShare(last, kept, sent)
end

@inline cellWeight(weight, c) = max(Int64(1), round(Int64, weight[c]))
@inline cellWeight(::Nothing, c) = Int64(1)

# A host list of cells where the backend's loops read it: the list itself on a
# host, or its first entries of a device array kept under 'key', 'capacity'
# long, from one pass to the next.
function storedList(exec, list::Vector{Int}, capacity::Integer, key)
  keepsBuffers(exec) || return deviceStore(exec, list)
  stored = keptFor(k -> length(k) == capacity, exec, key) do
    deviceStore(exec, zeros(Int, capacity))
  end
  isempty(list) || copyto!(stored, 1, list, 1, length(list))
  return view(stored, 1:length(list))
end

# The weights a share is decided by, on the host.
@inline hostCells(::Nothing) = nothing
@inline hostCells(A::Array)  = A
hostCells(A) = Array(A)

# The cells this rank sent away in a shared pass, on the backend in the order
# sent ('nothing' without a share), how many went to each rank, and the cells it
# received, a column of the arena each, every sender's in rank order, with how
# many came from each.
struct AwayCells{C,R}
  cells  :: C
  sentTo :: Vector{Int}
  rows   :: R
  got    :: Vector{Int}
end

# The cells this rank sends away in a shared pass: 'pack!(rows, i, c)' writes
# cell 'c''s 'ncols' values into column 'i' on the backend, each rank's cells
# together in rank order, so the arena's buffer under the columns is what goes,
# and the columns this rank receives come into another. A cell's values are
# written once, into the arena, and nothing is copied on the heap: a pass
# allocates nothing for the cells it moves, which matters because the exchange
# is a collective and a rank that stops to collect garbage holds every other.
# Without a share nothing moves.
sendCells(pack!, ::Nothing, grid, ws, exec, ncols) = AwayCells(nothing, Int[], alloc!(ws, ncols, 0), Int[])

function sendCells(pack!, share::CellShare, grid, ws, exec, ncols)
  comm   = communicator(grid)
  sent   = reduce(vcat, share.sent)       # one copy; with 'init' it copies once a rank
  sentTo = length.(share.sent)
  cells  = storedList(exec, sent, length(sent) + share.nKept, :sentCells)
  out    = alloc!(ws, ncols * length(sent))
  rows   = reshape(out, ncols, length(sent))
  forEachCell(exec, eachindex(sent)) do i
    pack!(rows, i, cells[i])
  end
  each = ones(Int, length(sentTo))
  got  = zeros(Int, length(sentTo))
  allToAll!(comm, got, each, sentTo, each)
  received = alloc!(ws, ncols * sum(got))
  deviceSync(exec)
  allToAll!(comm, received, ncols .* got, out, ncols .* sentTo)
  return AwayCells(cells, sentTo, reshape(received, ncols, sum(got)), got)
end

# The results of the cells received, 'results' a column of the arena each in
# the order they came ('alloc!(ws, nvalues, ncells)'), sent back to their ranks
# from the arena's buffer under them, where 'unpack!(rows, i, c)' writes column
# 'i' into the cell 'c' it was sent from. Each rank knows how many it sent and
# received, so no counts are exchanged.
returnCells(unpack!, ::AwayCells{Nothing}, grid, ws, exec, results) = nothing

function returnCells(unpack!, away::AwayCells, grid, ws, exec, results)
  ncols = size(results, 1)
  back  = alloc!(ws, ncols * sum(away.sentTo))
  deviceSync(exec)
  allToAll!(communicator(grid), back, ncols .* away.sentTo, vec(results), ncols .* away.got)
  rows  = reshape(back, ncols, sum(away.sentTo))
  cells = away.cells
  forEachCell(exec, eachindex(cells)) do i
    unpack!(rows, i, cells[i])
  end
  return
end
