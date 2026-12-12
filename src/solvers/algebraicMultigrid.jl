# Algebraic multigrid by aggregation (Hutchinson & Raithby 1986; Notay 2010).
# A hierarchy of levels over an operator's equations: the first is the operator
# with its ghost rows eliminated, and each next one its predecessor with the
# rows merged in pairs, twice, and the matrix summed over the merged rows,
# 'P' A P' with 'P' piecewise constant. Every level's values are a fixed linear
# combination of the operator's coefficients, its terms, so a step re-weights
# the hierarchy by gathers and allocates nothing; the aggregates are structure,
# built once for an operator. Decomposed, an aggregate never crosses ranks, each
# level has a halo of its own, and the coarsest level is solved on every rank.
# The hierarchy is built on the host and kept where the run's backend reads it,
# its values in the state's float type; every loop of a step is a loop form,
# and the coarsest level is factorised on the host.
#
# What an operator states for a hierarchy, beside 'assembleOperator', whose
# ghost rows the first level eliminates:
#
#   operatorTerms(op)            its owned rows' entries as (rows, columns),
#                                summed where they repeat, in a fixed order,
#                                each owned cell's together;
#   operatorTermValues!(v, op, first)  their current values, in that order,
#                                where 'first' is each cell's first term;
#   aggregationTermValues(op)    their values at the operator's geometry alone,
#                                which the rows are merged by and a step does
#                                not change;
#   aggregationKeys(op)          each cell's identity, the order rows are merged
#                                in, so that the merging does not depend on the
#                                cells' numbering.

operatorTerms(op::LinearOperator) =
  error("operatorTerms is not implemented for $(typeof(op)): a multigrid hierarchy ",
        "is built from the entries the operator's coefficients make.")

operatorTermValues!(v, op::LinearOperator, first) =
  error("operatorTermValues! is not implemented for $(typeof(op)): a multigrid ",
        "hierarchy is re-weighted from the operator's current entries.")

aggregationTermValues(op::LinearOperator) =
  error("aggregationTermValues is not implemented for $(typeof(op)): a multigrid ",
        "hierarchy merges rows by the operator's geometric weights.")

aggregationKeys(op::LinearOperator) =
  error("aggregationKeys is not implemented for $(typeof(op)): a multigrid hierarchy ",
        "merges rows in the order of the cells' identities.")


# One level: a CSR matrix whose pattern is fixed and whose every nonzero is a
# weighted sum of sources, the level above's nonzeros or, on the first level,
# the operator's terms; each row's aggregate on the next level, and each
# aggregate's rows. A level's vector holds its rows and then its halo, the
# other ranks' rows its own read, which 'halo' and its flat 'lists' fill. A
# level is an operator, so the solvers relax it.
struct AMGLevel{EX<:ExecutionBackend, VI<:AbstractVector{Int64},
                VF<:AbstractVector} <: LinearOperator
  exec       :: EX
  rowptr     :: VI
  colval     :: VI
  nzval      :: VF
  diag       :: VI              # each row's diagonal entry in 'nzval'
  diagValues :: VF              # ...and its value
  sources    :: CSRList{VI}     # each nonzero's sources
  weights    :: VF              # one per source
  parent     :: VI              # each row's aggregate on the next level; empty on the last
  children   :: CSRList{VI}     # each next-level row's rows here, in order
  width      :: Int64           # the rows and the halo, a level vector's length
  halo       :: Vector{HaloNeighbour}   # each neighbour's rows to send and slots to fill
  lists      :: HaloLists{VI}   # ...flat, where the backend reads them
  comm       :: Communicator
end

nLevelRows(l::AMGLevel) = length(l.rowptr) - 1

rowsOf(l::AMGLevel)            = Base.OneTo(nLevelRows(l))
operatorDiagonal(l::AMGLevel)  = l.diagValues
operatorExec(l::AMGLevel)      = l.exec
operatorComm(l::AMGLevel)      = l.comm
assembleOperator(l::AMGLevel)  = levelMatrix(l)

function exchangeOperatorHalo!(l::AMGLevel, x, ws)
  isempty(l.halo) && return
  m = mark!(ws)
  exchange!(l.comm, l.halo, l.lists, x, x, ws, l.exec)
  release!(ws, m)
  return
end

# The Gershgorin bound from the level's own rows, where its backend runs.
function gershgorinBound(l::AMGLevel)
  rowptr, nzval, diag = l.rowptr, l.nzval, l.diagValues
  m = reduceChunks(max, zero(eltype(nzval)), l.exec, nLevelRows(l)) do lo, hi, _
    acc = zero(eltype(nzval))
    for i = lo:hi
      total = zero(eltype(nzval))
      for e = rowptr[i] : rowptr[i+1] - 1
        total += abs(nzval[e])
      end
      acc = max(acc, total / abs(diag[i]))
    end
    acc
  end
  return globalMax(l.comm, Float64(m))
end

function applyOperator!(y, x, l::AMGLevel, ws)
  exchangeOperatorHalo!(l, x, ws)
  rowptr, colval, nzval = l.rowptr, l.colval, l.nzval
  forEachCell(l.exec, rowsOf(l)) do i
    acc = zero(eltype(y))
    for e = rowptr[i] : rowptr[i+1] - 1
      acc += nzval[e] * x[colval[e]]
    end
    y[i] = acc
  end
  return
end

# The ghost rows, eliminated exactly: 'd_g x_g + sum_j A_gj x_j = r_g' gives
# 'x_g = (r_g - sum_j A_gj x_j) / d_g', where 'd_g' is the number of relations a
# ghost serving several faces holds. 'reads' are the first-level rows each one
# reads and 'coef' their '-A_gj / d_g'; 'terms' are the operator's terms whose
# column is a ghost, with the ghost each reads, listed by the first-level row
# they lie in ('rowTerms'), which they carry a residual's ghost part to.
struct GhostElimination{VI<:AbstractVector{Int64}, VF<:AbstractVector}
  cell      :: VI
  diag      :: VF
  reads     :: CSRList{VI}
  coef      :: VF
  terms     :: VI
  termGhost :: VI
  rowTerms  :: CSRList{VI}
end

# A decomposed hierarchy's coarsest level, solved whole on every rank: its rows
# numbered across ranks in rank order, every rank's entries' global rows and
# columns in that order, and this rank's first row less one.
struct GatheredCoarsest
  rows   :: Vector{Int64}
  cols   :: Vector{Int64}
  n      :: Int64
  offset :: Int64
end

# A hierarchy for one operator: its levels, the first level's rows' cells, the
# eliminated ghost rows, the operator's current term values and each cell's
# first term, and on a decomposed grid the coarsest level's gathered pattern.
struct AMGHierarchy{L<:AMGLevel, GE<:GhostElimination, G, VI, VF}
  levels    :: Vector{L}
  cells     :: VI
  ghosts    :: GE
  terms     :: VF
  termFirst :: VI
  grid      :: G
  gathered  :: Union{Nothing, GatheredCoarsest}
end

# The weighted sums of 'src' that make 'dst', one per entry of 'sources'.
function gatherWeighted!(dst, src, sources::CSRList, weights, exec)
  offset, value = sources.offset, sources.value
  forEachCell(exec, eachindex(dst)) do e
    acc = zero(eltype(dst))
    for k = offset[e] : offset[e+1] - 1
      acc += weights[k] * src[value[k]]
    end
    dst[e] = acc
  end
  return dst
end

# A new step's values: the operator's terms, then every level from the one
# above it.
function reweightHierarchy!(h::AMGHierarchy, op::LinearOperator)
  operatorTermValues!(h.terms, op, h.termFirst)
  src = h.terms
  for l in h.levels
    gatherWeighted!(l.nzval, src, l.sources, l.weights, l.exec)
    nzval, diag, diagValues = l.nzval, l.diag, l.diagValues
    forEachCell(l.exec, rowsOf(l)) do i
      diagValues[i] = nzval[diag[i]]
    end
    src = l.nzval
  end
  return h
end

# A level's rows as a matrix on the host, its columns the rows and then the
# halo, in 'Float64' as every assembled matrix is.
function levelMatrix(l::AMGLevel)
  n = nLevelRows(l)
  return sparse(transpose(SparseMatrixCSC(l.width, n, Vector(l.rowptr), Vector(l.colval),
                                          Float64.(Vector(l.nzval)))))
end

# The first level's pattern from a list of contributions '(row, column, source,
# weight)': the nonzeros in row order and, within a row, column order, and
# each nonzero's sources in the order the contributions came.
function levelPattern(n::Integer, rows, cols, srcs, wts)
  order  = sortperm(collect(zip(rows, cols)))      # stable: ties keep their order
  rowptr = zeros(Int64, n + 1)
  rowptr[1] = 1
  colval = Int64[]
  lists  = Vector{Int64}[]
  weight = Vector{Float64}[]
  last   = (0, 0)
  for k in order
    rc = (rows[k], cols[k])
    if rc != last
      push!(colval, rc[2]); push!(lists, Int64[]); push!(weight, Float64[])
      rowptr[rc[1] + 1] += 1
      last = rc
    end
    push!(lists[end], srcs[k]); push!(weight[end], wts[k])
  end
  rowptr = cumsum(rowptr)
  flat   = Float64[]
  for w in weight
    append!(flat, w)
  end
  return rowptr, colval, CSRList(lists), flat
end

# Each row's diagonal entry; a level is refused if a row has none.
function diagonalEntries(rowptr, colval)
  n    = length(rowptr) - 1
  diag = zeros(Int64, n)
  for i = 1:n, e = rowptr[i] : rowptr[i+1] - 1
    colval[e] == i && (diag[i] = e)
  end
  all(>(0), diag) ||
    error("A multigrid level has a row with no diagonal entry, which no smoother can relax.")
  return diag
end

# Pairwise matching (Notay 2010): each row, in the order of its key, joins its
# strongest unmatched neighbour among those whose strength is at least 'beta'
# times its strongest, ties going to the lower key, or stays alone. A
# connection's strength is minus its entry, and only a row of this rank can be
# joined, a column beyond 'nRows' being another rank's. A row with no
# connection of its own, as a pinned cell's identity, stays alone and is joined
# by none, or a coarse level would lose the pin. Returns each row's aggregate,
# numbered in the order of the keys, and the aggregates' number.
function pairwiseMatching(rowptr, colval, values, keys; beta = 0.25)
  n        = length(rowptr) - 1
  strong   = zeros(n)
  for i = 1:n, e = rowptr[i] : rowptr[i+1] - 1
    colval[e] != i && (strong[i] = max(strong[i], -values[e]))
  end
  parent = zeros(Int64, n)
  nAgg   = 0
  for i in sortperm(keys)
    parent[i] == 0 || continue
    best, bestKey, partner = 0.0, typemax(Int64), 0
    if strong[i] > 0
      for e = rowptr[i] : rowptr[i+1] - 1
        j = colval[e]
        (j == i || j > n || parent[j] != 0 || strong[j] == 0) && continue
        s = -values[e]
        s >= beta * strong[i] || continue
        if s > best || (s == best && keys[j] < bestKey)
          best, bestKey, partner = s, keys[j], j
        end
      end
    end
    nAgg += 1
    parent[i] = nAgg
    partner > 0 && (parent[partner] = nAgg)
  end
  return parent, nAgg
end

# The pattern of 'P' A P' for aggregates 'parent' of the rows, a column going
# to 'colParent': each coarse nonzero and the fine nonzeros it sums, the
# members of an aggregate in their order.
function galerkinPattern(rowptr, colval, parent, nAgg, colParent)
  members = [Int64[] for _ = 1:nAgg]
  for i in eachindex(parent)
    push!(members[parent[i]], i)
  end
  crowptr = ones(Int64, nAgg + 1)
  ccolval = Int64[]
  lists   = Vector{Int64}[]
  for I = 1:nAgg
    cols  = Int64[]
    srcs  = Vector{Int64}[]
    for i in members[I], e = rowptr[i] : rowptr[i+1] - 1
      J = colParent[colval[e]]
      k = findfirst(==(J), cols)
      k === nothing ? (push!(cols, J); push!(srcs, [e])) : push!(srcs[k], e)
    end
    order = sortperm(cols)
    append!(ccolval, cols[order]); append!(lists, srcs[order])
    crowptr[I + 1] = length(ccolval) + 1
  end
  return crowptr, ccolval, CSRList(lists)
end

# Each aggregate's rows, in their order.
function aggregateRows(parent)
  members = [Int64[] for _ = 1 : (isempty(parent) ? 0 : maximum(parent))]
  for i in eachindex(parent)
    push!(members[parent[i]], i)
  end
  return CSRList(members)
end

# Each aggregate's lowest key, which names it.
function aggregateKeys(keys, parent, nAgg)
  out = fill(typemax(Int64), nAgg)
  for i in eachindex(parent)
    out[parent[i]] = min(out[parent[i]], keys[i])
  end
  return out
end

# The next level's halo: each rank sends its neighbour the aggregates of the
# rows it sends it, and receives the aggregates of the rows it receives, both
# in the order they first occur, which is one order since the rows are sent in
# the order they are received; so the lists follow from the parents, exchanged
# once. Returns where each column of this level goes on the next, the next
# level's halo and its width.
function coarseHalo(parent, nAgg, halo, width, comm, ws)
  nRows = length(parent)
  p = zeros(width)
  for i = 1:nRows
    p[i] = parent[i]
  end
  isempty(halo) || exchangeCells!(comm, halo, p, p, ws, SerialExec())
  colParent = zeros(Int64, width)
  colParent[1:nRows] .= parent
  next   = HaloNeighbour[]
  cwidth = nAgg
  for nb in halo
    slotOf = Dict{Int64,Int64}()
    recv   = Int64[]
    for j in nb.recvCells
      P    = Int64(p[j])
      slot = get(slotOf, P, 0)
      if slot == 0
        cwidth += 1
        slot = slotOf[P] = cwidth
        push!(recv, slot)
      end
      colParent[j] = slot
    end
    sent = Set{Int64}()
    send = Int64[]
    for i in nb.sendCells
      parent[i] in sent && continue
      push!(sent, parent[i]); push!(send, parent[i])
    end
    push!(next, HaloNeighbour(nb.rank, send, recv))
  end
  return colParent, next, cwidth
end

# Each rank's vector, its lengths gathered first, since a rank's rows are its own.
function gatherVaried(grid, x::Vector{T}) where {T}
  lengths = allGather(grid, length(x))
  padded  = zeros(T, maximum(lengths))
  padded[1:length(x)] .= x
  all = allGather(grid, padded)
  return [all[r][1:lengths[r]] for r in eachindex(lengths)]
end

# The coarsest level's rows numbered across ranks, and every rank's entries in
# those numbers, gathered once from its host pattern.
function gatherCoarsest(grid, rowptr, colval, width, halo, comm, ws)
  n       = length(rowptr) - 1
  counts  = gatherVaried(grid, [n])
  offset  = sum(counts[r][1] for r = 1 : myRank(grid); init = 0)
  ids     = zeros(width)
  for i = 1:n
    ids[i] = offset + i
  end
  isempty(halo) || exchangeCells!(comm, halo, ids, ids, ws, SerialExec())
  rows, cols = Int64[], Int64[]
  for i = 1:n, e = rowptr[i] : rowptr[i+1] - 1
    push!(rows, offset + i); push!(cols, Int64(ids[colval[e]]))
  end
  return GatheredCoarsest(reduce(vcat, gatherVaried(grid, rows)),
                          reduce(vcat, gatherVaried(grid, cols)),
                          sum(c[1] for c in counts), offset)
end

# The hierarchy of an operator: built on the host, once, from the host's copy
# of the operator, and kept where its backend reads it; re-weighted by
# 'reweightHierarchy!'. Coarsening stops at 'coarsest' rows over every rank,
# at 'maxLevels' levels, or where a level would keep more than nine tenths of
# them; each is decided alike on every rank, so every rank builds the same
# number of levels. One level asked for is the eliminated system alone, which
# nothing factorises, so nothing of it is gathered. A collective.
function amgHierarchy(op::LinearOperator; coarsest::Integer = 400,
                      maxLevels::Integer = typemax(Int64))
  grid = operatorGrid(op)
  exec = operatorExec(op)
  comm = communicator(grid)
  T    = eltype(operatorDiagonal(op))
  A    = assembleOperator(op)
  At   = sparse(transpose(A))
  n    = size(A, 1)
  ws   = Workspace(4 * n)

  hasRow = falses(n)
  for c in Array(rowsOf(op))
    hasRow[c] = true
  end
  cells = [c for c = 1:n if isOwned(grid, c)]
  rowOf = zeros(Int64, n)
  for (i, c) in enumerate(cells)
    rowOf[c] = i
  end

  # The first level's halo: the grid's, kept to the cells that hold a row on
  # their owner, which both ends of a list can tell.
  width   = length(cells)
  haloOf  = zeros(Int64, n)
  halo    = HaloNeighbour[]
  for nb in grid.partition.neighbour
    send = [rowOf[c] for c in nb.sendCells if rowOf[c] > 0]
    recv = Int64[]
    for c in nb.recvCells
      grid.cellType[c] === HALO || continue
      width += 1
      haloOf[c] = width
      push!(recv, width)
    end
    push!(halo, HaloNeighbour(nb.rank, send, recv))
  end

  # The ghost rows, from the assembled matrix, where they do not change.
  ghostCells = [c for c = 1:n if hasRow[c] && rowOf[c] == 0]
  ghostOf    = zeros(Int64, n)
  gdiag, greads, gcoef = Float64[], Vector{Int64}[], Float64[]
  for (k, g) in enumerate(ghostCells)
    ghostOf[g] = k
    d, reads = 0.0, Int64[]
    for p in nzrange(At, g)
      rowvals(At)[p] == g && (d = nonzeros(At)[p])
    end
    for p in nzrange(At, g)
      j, v = rowvals(At)[p], nonzeros(At)[p]
      (j == g || v == 0) && continue
      rowOf[j] > 0 ||
        error("A ghost row reads a cell that is not an owned cell, which an ",
              "elimination into the owned rows cannot express.")
      push!(reads, rowOf[j]); push!(gcoef, -v / d)
    end
    push!(gdiag, d); push!(greads, reads)
  end

  # The first level: each term into its own row and column, through the ghost
  # row it reads, or into the halo. A term reading a cell with no equation, a
  # covered neighbour another rank holds, is dropped where its geometry gives
  # it nothing.
  trows, tcols = operatorTerms(op)
  geometric    = aggregationTermValues(op)
  termFirst    = zeros(Int64, n)
  for t in eachindex(trows)
    termFirst[trows[t]] == 0 && (termFirst[trows[t]] = t)
  end
  rows, cols, srcs, wts = Int64[], Int64[], Int64[], Float64[]
  ghostTerms, termGhost = Int64[], Int64[]
  rowTermLists = [Int64[] for _ in cells]
  readsCSR     = CSRList(greads)
  for t in eachindex(trows)
    i = rowOf[trows[t]]
    i > 0 || error("An operator's term lies in a row that is not an owned cell.")
    c = tcols[t]
    if rowOf[c] > 0
      push!(rows, i); push!(cols, rowOf[c]); push!(srcs, t); push!(wts, 1.0)
    elseif ghostOf[c] > 0
      k = ghostOf[c]
      push!(ghostTerms, t); push!(termGhost, k)
      push!(rowTermLists[i], length(ghostTerms))
      for m = readsCSR.offset[k] : readsCSR.offset[k+1] - 1
        push!(rows, i); push!(cols, readsCSR.value[m]); push!(srcs, t); push!(wts, gcoef[m])
      end
    elseif haloOf[c] > 0
      push!(rows, i); push!(cols, haloOf[c]); push!(srcs, t); push!(wts, 1.0)
    elseif geometric[t] != 0
      error("An operator's term reads a cell with no equation on any rank.")
    end
  end

  # Each level's pattern, its sources and its strengths, coarsened until small.
  nRows   = length(cells)
  rowptr, colval, sources, weights = levelPattern(nRows, rows, cols, srcs, wts)
  strength = gatherWeighted!(zeros(length(colval)), geometric, sources, weights, SerialExec())
  keys     = aggregationKeys(op)[cells]
  parts    = Any[]
  while true
    parent, nAgg = Int64[], 0
    coarsen = length(parts) + 1 < maxLevels && globalSum(grid, nRows) > coarsest
    if coarsen
      # Twice pairwise; between the passes another rank's rows are kept apart.
      first, n1 = pairwiseMatching(rowptr, colval, strength, keys)
      mcols = vcat(first, n1 .+ (1 : width - nRows))
      mrowptr, mcolval, msources = galerkinPattern(rowptr, colval, first, n1, mcols)
      mstrength = gatherWeighted!(zeros(length(mcolval)), strength, msources,
                                  ones(length(msources.value)), SerialExec())
      second, n2 = pairwiseMatching(mrowptr, mcolval, mstrength, aggregateKeys(keys, first, n1))
      coarsen = globalSum(grid, n2) <= 0.9 * globalSum(grid, nRows)
      coarsen && ((parent, nAgg) = (second[first], n2))
    end
    push!(parts, (rowptr, colval, sources, weights, parent, width, halo))
    coarsen || break
    colParent, chalo, cwidth = coarseHalo(parent, nAgg, halo, width, comm, ws)
    crowptr, ccolval, csources = galerkinPattern(rowptr, colval, parent, nAgg, colParent)
    cweights = ones(length(csources.value))
    strength = gatherWeighted!(zeros(length(ccolval)), strength, csources, cweights, SerialExec())
    keys     = aggregateKeys(keys, parent, nAgg)
    rowptr, colval, sources, weights = crowptr, ccolval, csources, cweights
    nRows, width, halo = nAgg, cwidth, chalo
  end

  gathered = nothing
  if maxLevels > 1 && !isempty(grid.partition.neighbour)
    rp, cv, _, _, _, w, ha = last(parts)
    gathered = gatherCoarsest(grid, rp, cv, w, ha, comm, ws)
  end

  # Where the backend reads it, the values in the state's float type.
  st(a)     = deviceStore(exec, a)
  stList(l) = CSRList(st(l.offset), st(l.value))
  stHalo(h) = (flat = HaloLists(h); HaloLists(st(flat.sendCells), st(flat.recvCells)))
  levels = [AMGLevel(exec, st(rp), st(cv), st(zeros(T, length(cv))), st(diagonalEntries(rp, cv)),
                      st(zeros(T, length(rp) - 1)), stList(sr), st(T.(wt)), st(pa),
                      stList(aggregateRows(pa)), w, ha, stHalo(ha), comm)
            for (rp, cv, sr, wt, pa, w, ha) in parts]
  ghosts = GhostElimination(st(ghostCells), st(T.(gdiag)), stList(readsCSR), st(T.(gcoef)),
                            st(ghostTerms), st(termGhost), stList(CSRList(rowTermLists)))
  h = AMGHierarchy(levels, st(cells), ghosts, st(zeros(T, length(trows))), st(termFirst),
                   grid, gathered)
  return reweightHierarchy!(h, op)
end


# How a level reaches the next one. A V-cycle visits it once from each level
# and a W-cycle twice, which brings a deep hierarchy's convergence near two
# levels' at no more than twice the work, each level being about a quarter of
# the one above. A K-cycle solves each coarse level by two flexible-CG
# iterations preconditioned by the cycle there ('conjugateGradient.jl'). A
# cycle states 'coarseCorrection!'.
abstract type MultigridCycle end

"""
    VCycle()

The multigrid cycle that visits each coarse level once.
"""
struct VCycle <: MultigridCycle end

"""
    WCycle()

The multigrid cycle that visits each coarse level twice. Alone it converges
where a scaled V-cycle may not.
"""
struct WCycle <: MultigridCycle end

"""
    KCycle()

The multigrid cycle that solves each coarse level by two iterations of flexible
conjugate gradients preconditioned by the next [NotayVassilevski2008](@cite).
Its iterations hold as the mesh is refined without a scaled correction. It
changes from one application to the next, so it goes inside `FlexibleCG`,
`GCR` or `FlexibleGMRES`.
"""
struct KCycle <: MultigridCycle end

coarseVisits(::VCycle) = 1
coarseVisits(::WCycle) = 2

"""
    OperatorScaling()

A coarse correction scaled as the operator says: 1.8 for a pressure Laplacian,
whose piecewise-constant correction falls short by about half [Braess1995](@cite),
and 1.0 where a time term weighs on the diagonal.
"""
struct OperatorScaling end

coarseScaling(::LinearOperator) = 1.0

scalingFor(::OperatorScaling, op::LinearOperator) = coarseScaling(op)
scalingFor(scale::Float64, ::LinearOperator)      = scale

scalingOption(s::OperatorScaling) = s
scalingOption(scale::Real)        = Float64(scale)

"""
    AggregationAMG(; smoother = Jacobi(nSweeps = 2, omega = 0.7), cycle = VCycle(),
                   coarseCorrection = OperatorScaling(), cycles = 1, coarsest = 400)

Algebraic multigrid by aggregation [Notay2010](@cite). The levels are built once
for an operator, on the host: the first is the operator with its boundary rows
eliminated, each next one the Galerkin product over aggregates of pairwise
matching applied twice, until `coarsest` rows remain, which are factorised. A
new step re-weights the levels without rebuilding them.

A solve takes `cycles` cycles of the kind `cycle`, smoothing each level with
`smoother`, any solver, before and after its coarse correction, which is scaled
by `coarseCorrection`, `OperatorScaling()` or a number. A fixed number of V- or
W-cycles is a fixed linear operator, so it preconditions `BiCGStab` and
`ConjugateGradient`, its intended use. Alone a scaled V-cycle can diverge; give
it `coarseCorrection = 1` or a `WCycle()`.

It serves an operator that states its terms: PISO's pressure, momentum and
scalars and implicit diffusion. It runs threaded, decomposed, an aggregate
within a rank and the coarsest level gathered on every rank, and on a device,
the coarsest level solved on the host.
"""
struct AggregationAMG{SM<:LinearSolver, CY<:MultigridCycle, CC} <: LinearSolver
  smoother         :: SM
  cycle            :: CY
  coarseCorrection :: CC
  cycles           :: Int64
  coarsest         :: Int64
end

function AggregationAMG(; smoother::LinearSolver = Jacobi(nSweeps = 2, omega = 0.7),
                          cycle::MultigridCycle = VCycle(),
                          coarseCorrection = OperatorScaling(),
                          cycles::Integer = 1, coarsest::Integer = 400)
  cycles >= 1 || error("AggregationAMG: cycles counts the cycles a solve takes, at least one.")
  coarsest >= 1 || error("AggregationAMG: coarsest is the size coarsening stops at, at least one row.")
  return AggregationAMG(smoother, cycle, scalingOption(coarseCorrection), Int64(cycles),
                        Int64(coarsest))
end

solverIterations(s::AggregationAMG) = s.cycles

# A device runs every loop of a cycle; what it cannot run is a host smoother.
deviceRefusal(s::AggregationAMG) = deviceRefusal(s.smoother)

# A cycle smooths alike before and after and corrects by a Galerkin level, so
# it is symmetric when its smoother is; a K-cycle's coarse levels are solved by
# a Krylov method, so it is not linear.
symmetricPreconditioner(s::AggregationAMG) = symmetricPreconditioner(s.smoother)
linearPreconditioner(s::AggregationAMG) = linearCycle(s.cycle) && linearPreconditioner(s.smoother)

linearCycle(::MultigridCycle) = true
linearCycle(::KCycle)         = false

# The hierarchy of the operator last solved with, current while 'current' holds,
# the scale of its coarse corrections, its coarsest level's factors and the
# host vectors its solve goes through, and each level's smoother cache.
mutable struct AMGCache{SC}
  operator  :: Any
  hierarchy :: Any
  current   :: Bool
  scaling   :: Float64
  coarse    :: Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{Float64,Int64}}
  scratch   :: Any
  smoothers :: Vector{SC}
end

init(s::AggregationAMG) = AMGCache{typeof(init(s.smoother))}(nothing, nothing, false, 1.0, nothing,
                                                              nothing, typeof(init(s.smoother))[])
invalidate!(c::AMGCache) = (c.current = false; return)

# The hierarchy, built for an operator it has not seen and re-weighted for one
# whose values have changed since. A collective on a decomposed grid, as the
# coarsest level's factors are every rank's.
function currentHierarchy!(cache::AMGCache, s::AggregationAMG, op::LinearOperator)
  if cache.operator !== op
    cache.hierarchy = amgHierarchy(op; coarsest = s.coarsest)
    cache.operator  = op
    cache.scaling   = scalingFor(s.coarseCorrection, op)
    cache.smoothers = [init(s.smoother) for _ in cache.hierarchy.levels]
  elseif !cache.current
    reweightHierarchy!(cache.hierarchy, op)
    foreach(invalidate!, cache.smoothers)
  end
  if !cache.current
    cache.coarse  = factorCoarsest(cache.hierarchy)
    cache.current = true
  end
  return cache.hierarchy
end

factorCoarsest(h::AMGHierarchy) = factorCoarsest(h, h.gathered)
factorCoarsest(h::AMGHierarchy, ::Nothing) = lu(levelMatrix(last(h.levels)))

function factorCoarsest(h::AMGHierarchy, g::GatheredCoarsest)
  vals = reduce(vcat, gatherVaried(h.grid, Float64.(Vector(last(h.levels).nzval))))
  return lu(sparse(g.rows, g.cols, vals, g.n, g.n))
end

function solve!(x, s::AggregationAMG, cache::AMGCache, op::LinearOperator, b, ws)
  amgSolve!(x, s, cache, currentHierarchy!(cache, s, op), b, ws)
  return
end

# The first level's system, its ghost rows eliminated, solved by 'cycles'
# cycles from the guess's owned values; then each ghost from its own row.
function amgSolve!(x, s::AggregationAMG, cache::AMGCache, h::AMGHierarchy, b, ws)
  L     = h.levels[1]
  exec  = L.exec
  cells = h.cells
  m  = mark!(ws)
  b1 = alloc!(ws, nLevelRows(L))
  x1 = alloc!(ws, L.width)
  eliminatedRhs!(b1, h, b)
  forEachCell(exec, rowsOf(L)) do i
    x1[i] = x[cells[i]]
  end
  for _ = 1:s.cycles
    multigridCycle!(x1, b1, 1, s, cache, h, ws)
  end
  forEachCell(exec, rowsOf(L)) do i
    x[cells[i]] = x1[i]
  end
  recoverGhosts!(x, h, b)
  release!(ws, m)
  return
end

# 'b_I - A_IG D_G^-1 b_G': each term whose column is a ghost carries the ghost's
# right-hand side to its row.
function eliminatedRhs!(b1, h::AMGHierarchy, b)
  g      = h.ghosts
  cells  = h.cells
  terms  = h.terms
  offset, value = g.rowTerms.offset, g.rowTerms.value
  gterms, termGhost, gcell, gdiag = g.terms, g.termGhost, g.cell, g.diag
  forEachCell(h.levels[1].exec, eachindex(b1)) do i
    acc = b[cells[i]]
    for p = offset[i] : offset[i+1] - 1
      k     = value[p]
      ghost = termGhost[k]
      acc  -= terms[gterms[k]] * b[gcell[ghost]] / gdiag[ghost]
    end
    b1[i] = acc
  end
  return b1
end

# Each ghost from its row, 'x_g = b_g / d_g + sum_j coef_j x_j'.
function recoverGhosts!(x, h::AMGHierarchy, b)
  g     = h.ghosts
  cells = h.cells
  gcell, gdiag, coef = g.cell, g.diag, g.coef
  offset, value = g.reads.offset, g.reads.value
  forEachCell(h.levels[1].exec, eachindex(gcell)) do k
    acc = b[gcell[k]] / gdiag[k]
    for m = offset[k] : offset[k+1] - 1
      acc += coef[m] * x[cells[value[m]]]
    end
    x[gcell[k]] = acc
  end
  return x
end

# One cycle on level 'k' from the guess 'x': smooth, restrict the residual,
# correct from the next level, prolong the correction scaled, smooth again.
function multigridCycle!(x, b, k::Int, s::AggregationAMG, cache::AMGCache, h::AMGHierarchy, ws;
                         fromZero::Bool = false)
  L = h.levels[k]
  k == length(h.levels) && return coarsestSolve!(x, cache, h, b)

  # A correction that starts from zero is smoothed from zero, which a smoother
  # may take in closed form ('solveFromZero!').
  fromZero ? solveFromZero!(x, s.smoother, cache.smoothers[k], L, b, ws) :
             solve!(x, s.smoother, cache.smoothers[k], L, b, ws)
  C  = h.levels[k+1]
  m  = mark!(ws)
  r  = alloc!(ws, nLevelRows(L))
  bc = alloc!(ws, nLevelRows(C))
  ec = alloc!(ws, C.width)
  applyOperator!(r, x, L, ws)
  forEachCell(L.exec, rowsOf(L)) do i
    r[i] = b[i] - r[i]
  end
  offset, value = L.children.offset, L.children.value
  forEachCell(L.exec, rowsOf(C)) do I
    acc = zero(eltype(bc))
    for p = offset[I] : offset[I+1] - 1
      acc += r[value[p]]
    end
    bc[I] = acc
  end
  fill!(ec, zero(eltype(ec)))
  coarseCorrection!(ec, bc, k + 1, s.cycle, s, cache, h, ws)
  alpha  = convert(eltype(x), cache.scaling)
  parent = L.parent
  forEachCell(L.exec, rowsOf(L)) do i
    x[i] += alpha * ec[parent[i]]
  end
  release!(ws, m)
  solve!(x, s.smoother, cache.smoothers[k], L, b, ws)
  return x
end

# The next level's correction, by cycles of its own from zero; the coarsest is
# solved once whatever the cycle.
function coarseCorrection!(e, r, k::Int, cycle::Union{VCycle,WCycle}, s, cache, h, ws)
  visits = k == length(h.levels) ? 1 : coarseVisits(cycle)
  for v = 1:visits
    multigridCycle!(e, r, k, s, cache, h, ws; fromZero = v == 1)
  end
  return e
end

coarsestSolve!(x, cache::AMGCache, h::AMGHierarchy, b) =
  coarsestSolve!(x, cache, h, b, h.gathered)

# The coarsest level is the host's: its right-hand side comes across in one
# copy, through host vectors of the level's float type and of 'Float64', and
# its solution goes back in one.
function coarsestSolve!(x, cache::AMGCache, h::AMGHierarchy, b, ::Nothing)
  n = nLevelRows(last(h.levels))
  bT, xT, b64, x64 = coarsestScratch!(cache, eltype(x), n)
  copyto!(bT, view(b, 1:n))
  b64 === bT || (b64 .= bT)
  ldiv!(x64, cache.coarse, b64)
  xT === x64 || (xT .= x64)
  copyto!(view(x, 1:n), xT)
  return x
end

function coarsestScratch!(cache::AMGCache, ::Type{T}, n) where {T}
  s = cache.scratch
  s isa NTuple{4,Any} && eltype(s[1]) === T && length(s[1]) == n && return s
  b64, x64 = zeros(n), zeros(n)
  cache.scratch = T === Float64 ? (b64, x64, b64, x64) : (zeros(T, n), zeros(T, n), b64, x64)
  return cache.scratch
end

# Every rank's right-hand side gathered in rank order, the whole coarsest
# system solved on each, and each rank's own rows taken back. A collective.
function coarsestSolve!(x, cache::AMGCache, h::AMGHierarchy, b, g::GatheredCoarsest)
  n   = nLevelRows(last(h.levels))
  rhs = reduce(vcat, gatherVaried(h.grid, Float64.(Vector(view(b, 1:n)))))
  sol = cache.coarse \ rhs
  copyto!(view(x, 1:n), convert(Vector{eltype(x)}, sol[g.offset + 1 : g.offset + n]))
  return x
end
