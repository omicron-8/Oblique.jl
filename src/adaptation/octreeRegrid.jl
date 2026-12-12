
# Regridding: refinement that follows the solution.
# Build a new leaf set, then conservatively remap the solution onto it.

# Regrid flag for one cell.
@enum RegridFlag KEEP REFINE COARSEN


# Refinement criteria.
# A criterion produces a dimensionless, non-negative indicator for each cell.
# Thresholds, hysteresis and level limits are handled by 'Adaptation'. 'run' is
# the run the regrid acts on, for a criterion that needs more than the state.

function refinementIndicator!(crit::RefinementCriterion, ind, data, grid, run)
  error("Refinement criterion not implemented: $(typeof(crit)). Provide a ",
        "refinementIndicator!(crit, ind, data, grid, run) method filling ind[c] ",
        "for c = 1:grid.nInteriorCells with a dimensionless indicator.")
end

"""
    FunctionCriterion(f)

A refinement indicator from a function of a cell's centroid and level,
`f(x, level)`: the geometry alone, as a static refinement states it.
"""
struct FunctionCriterion{F} <: RefinementCriterion
  f :: F
end

function refinementIndicator!(crit::FunctionCriterion, ind, data, grid, run)
  for c = 1:grid.nInteriorCells
    ind[c] = Float64(crit.f(cellCentroid(grid, c), Int(grid.cellLevel[c])))
  end
  return
end

"""
    JumpCriterion(field)

The largest undivided jump of `field` across a cell's faces, over its largest
anywhere, so it is free of units and scale. An undivided jump, unlike a
gradient, falls as a feature is resolved. `field` is a function of the run's
state, `state -> view(state.V, :, L.iP)`.
"""
struct JumpCriterion{F} <: RefinementCriterion
  field :: F
end

function refinementIndicator!(crit::JumpCriterion, ind, data, grid, run)
  phi = crit.field(data)

  worst = 0.0
  for c = 1:grid.nInteriorCells
    j = 0.0
    for i = 1:nCellFaces(grid, c)
      nbr, _, _ = cellFaceGeom(grid, c, i)
      # Ghost cells contain boundary conditions, not solution samples.
      isNotGhost(grid, nbr) || continue
      j = max(j, abs(phi[nbr] - phi[c]))
    end
    ind[c] = j
    worst  = max(worst, j)
  end

  worst = globalMax(grid, worst)
  # A uniform field has no feature, so its indicator remains zero.
  if worst > 0.0
    for c = 1:grid.nInteriorCells
      ind[c] /= worst
    end
  end
  return
end

"""
    LohnerCriterion(field; epsilon = 0.01)

Löhner's indicator, `field`'s second difference over its first: dimensionless,
in `[0, 1]`, near one at a discontinuity whatever its strength and falling in
smooth regions as the mesh is refined. `epsilon` filters ripples, which too
small a value keeps on fine cells. It needs no reduction across ranks.
"""
struct LohnerCriterion{F} <: RefinementCriterion
  field   :: F
  epsilon :: Float64
end

LohnerCriterion(field; epsilon = 0.01) = LohnerCriterion(field, Float64(epsilon))

function refinementIndicator!(crit::LohnerCriterion, ind, data, grid, run)
  phi = crit.field(data)
  eps = crit.epsilon

  for c = 1:grid.nInteriorCells
    num   = 0.0
    den   = 0.0
    noise = 0.0
    for i = 1:nCellFaces(grid, c)
      nbr, _, _ = cellFaceGeom(grid, c, i)
      isNotGhost(grid, nbr) || continue
      d      = phi[nbr] - phi[c]
      num   += d
      den   += abs(d)
      noise += abs(phi[nbr]) + abs(phi[c])
    end
    total  = den + eps*noise
    ind[c] = total > 0.0 ? abs(num) / total : 0.0
  end
  return
end


# Refine near the body using the distance from the cell centre to the surface.
"""
    GeometryCriterion(geom; layers = 1, t = 0.0)

Nearness to a body's surface in the cell's own width,
`min(1, layers h / |phi(x)|)`: one on every cut cell, falling away from the
body. Beside a flow criterion in `MaxCriterion`, it refines at both a shock and
a wall; it cannot oscillate when `coarsenBelow <= refineAbove/2`, which
`Adaptation` enforces.
"""
struct GeometryCriterion{G} <: RefinementCriterion
  geom   :: G
  layers :: Float64
  t      :: Float64
end

GeometryCriterion(geom::ImplicitGeometry; layers = 1.0, t = 0.0) =
  GeometryCriterion(geom, Float64(layers), Float64(t))

function refinementIndicator!(crit::GeometryCriterion, ind, data, grid, run)
  for c = 1:grid.nInteriorCells
    h      = maximum(cellSize(grid, c))
    phi    = abs(signedDistance(crit.geom, cellCentroid(grid, c), crit.t))
    # A centre on the surface scores one; avoid a separate zero-distance case.
    ind[c] = phi <= crit.layers * h ? 1.0 : crit.layers * h / phi
  end
  return
end


"""
    MaxCriterion(a, b, ...)

The largest of several criteria's indicators: a cell refines where any asks
and coarsens only where all agree.
"""
struct MaxCriterion{C<:Tuple} <: RefinementCriterion
  criteria :: C
end

MaxCriterion(crits::RefinementCriterion...) = MaxCriterion(crits)

function refinementIndicator!(crit::MaxCriterion, ind, data, grid, run)
  fill!(ind, 0.0)
  # Regridding is host-side, so use ordinary scratch rather than the arena.
  part = similar(ind)
  for c in crit.criteria
    fill!(part, 0.0)
    refinementIndicator!(c, part, data, grid, run)
    for i in eachindex(ind)
      ind[i] = max(ind[i], part[i])
    end
  end
  return
end

# Prolongation: what a new fine cell inherits.
# Restriction is fixed by conservation: use the volume-weighted mean.
# Prolongation is an accuracy choice between piecewise constant and limited
# linear reconstruction. Limiting keeps a new value inside the parent's
# neighbourhood and avoids creating nonphysical states near shocks.

"""
    PiecewiseConstant()

A refined cell's children take their parent's value: first order, and exact in
both directions.
"""
struct PiecewiseConstant <: Prolongation end

"""
    LimitedLinear(; limiter = BarthJespersen())

A refined cell's children take a limited linear reconstruction of their parent,
`U_parent + phi G . (x_child - x_parent)`, `G` the parent's least-squares
gradient and `phi` the limiter's factor, which keeps every child within the
range of the parent's neighbourhood: second order where the solution is
smooth, the parent's value at a discontinuity and against a boundary, and
conserving. The default prolongation. Barth and Jespersen's limiter rather than
Venkatakrishnan's, since an overshoot written into the state stays. A
mixture's density and its species' partial densities take one factor, the
smallest of theirs, so they still sum to it. The limiter bounds at the
children's centroids, within the neighbourhood's range itself, so it states
no points, no coefficient and no `MultiDirectional`.
"""
struct LimitedLinear{L<:MultiDLimiter} <: Prolongation
  limiter :: L
  LimitedLinear(limiter::MultiDLimiter) = new{typeof(prolongationLimiter(limiter))}(limiter)
end

LimitedLinear(; limiter = BarthJespersen()) = LimitedLinear(limiter)

# The limiters a prolongation takes: one factor a cell, bounded at the
# children's centroids by the neighbourhood's range itself.
prolongationLimiter(limiter::BarthJespersen{Vertices,1.0}) = limiter
prolongationLimiter(limiter::Venkatakrishnan{<:Any,Vertices,1.0}) = limiter
prolongationLimiter(limiter::MultiDLimiter) =
  error("LimitedLinear scales a refined cell's gradient by one factor that keeps its children's ",
        "centroids within its neighbourhood's range, and takes BarthJespersen() or ",
        "Venkatakrishnan(K) as they are, not ", stableName(limiter), ".")

# The constant prolongation reads no neighbourhood.
_prolongationSlopes(::PiecewiseConstant, U, grid::OctreeGrid, together = ()) = nothing

# Build one limited slope per (cell, variable, direction) on the old mesh.
# Slopes are built for every cell so the covering relation needs no second pass.
# The columns of each group in 'together' take the smallest of their factors.
#
# Owned cells only: a rank is guaranteed the complete stencil of each cell it
# owns. A halo-cell gradient may be truncated. These are exactly the cells
# needed because the rank owning an old cell computes its children.
function _prolongationSlopes(pro::LimitedLinear, U::AbstractMatrix,
                             grid::OctreeGrid{D}, together = ()) where {D}
  nc, nv = grid.nCells, size(U, 2)
  # Pure scratch; it is never assigned to 'data'.
  slope  = zeros(eltype(U), nc, nv, D)

  # Use piecewise-constant prolongation at physical boundaries because the
  # stencil there includes ghost cells.
  usable = [isOwned(grid, c) && !cellHasBoundary(grid, c) for c = 1:nc]

  # One stencil traversal for every variable, written into 'slope' itself
  # and scaled in place below. LeastSquares/WideNeighbours are explicit:
  # prolongation must reproduce a linear field at a coarse-fine interface.
  _, gradFail = grad!(slope, LeastSquares(WideNeighbours()), grid, U, SerialExec();
                      cells = usable)
  checkFailure(grid, gradFail, "the prolongation gradient")

  phi = ones(eltype(U), nc, nv)
  for k = 1:nv
    for c = 1:nc
      usable[c] || continue

      # Bound the reconstruction by the parent and its widest stencil.
      umin = U[c,k]
      umax = U[c,k]
      for cc in stencil(grid, c, WideNeighbours())
        umin = min(umin, U[cc,k])
        umax = max(umax, U[cc,k])
      end

      # Child centroids are at +/-h/4 from the parent centre. Bit d-1 of i-1
      # selects the low or high half in direction d.
      G_c  = SmallVec(d -> slope[c,k,d], Val(D))
      cent = cellCentroid(grid, c)
      h    = cellSize(grid, c)
      phi[c,k] = limiterPhi(pro.limiter, G_c, U[c,k], umin, umax, 1 << D,
                            i -> SmallVec(d -> cent[d] + (((i-1) >> (d-1)) & 1 == 1 ?
                                                          0.25*h[d] : -0.25*h[d]), Val(D)),
                            cent)
    end
  end

  for group in together, c = 1:nc
    usable[c] || continue
    f = minimum(phi[c,k] for k in group)
    for k in group
      phi[c,k] = f
    end
  end

  for k = 1:nv, c = 1:nc
    usable[c] || continue
    for d = 1:D
      slope[c,k,d] = phi[c,k] * slope[c,k,d]
    end
  end
  return slope
end


# Convert the indicator to target levels.

"""
    Adaptation(; criterion, maxLevel, minLevel = 0, refineAbove = 0.7, coarsenBelow = 0.3,
               bufferLayers = 1, interval = 1, prolongation = LimitedLinear())

How a refinement criterion becomes a mesh. A cell refines where `criterion`'s
indicator exceeds `refineAbove` and coarsens where it falls below
`coarsenBelow`, keeping its level between them, a band so a cell near one
threshold does not refine and coarsen in turn. Nothing refines above
`maxLevel`, which may not exceed the grid's own, nor coarsens below
`minLevel`. The refined region grows by `bufferLayers` cells around everything
flagged, so a feature that moves between regrids stays on fine cells; zero lets
a shock walk off its patch. `interval` is the steps between regrids under the
`Regrid` callback, and `prolongation` what a refined cell inherits:
`LimitedLinear()` or `PiecewiseConstant()`. A coarsened cell takes its
children's volume-weighted mean.

A regrid changes a cell by at most one level, so starting refined takes that
many regrids at the start, the initial condition set again after each.
"""
@kwdef struct Adaptation{RC<:RefinementCriterion, PR<:Prolongation}
  criterion    :: RC
  maxLevel     :: Int64
  minLevel     :: Int64   = 0
  refineAbove  :: Float64 = 0.7
  coarsenBelow :: Float64 = 0.3
  bufferLayers :: Int64   = 1
  interval     :: Int64   = 1
  prolongation :: PR      = LimitedLinear()
end

function _checkAdaptation(ad::Adaptation, grid::OctreeGrid)
  ad.minLevel <= ad.maxLevel ||
    error("Adaptation needs minLevel <= maxLevel, got ", ad.minLevel, " and ", ad.maxLevel)
  ad.maxLevel <= grid.maxLevel ||
    error("Adaptation asks for level ", ad.maxLevel, " but the grid was built with ",
          "maxLevel = ", grid.maxLevel, ". Build the grid with the finest level the ",
          "adaptation may ever reach.")
  ad.coarsenBelow <= ad.refineAbove ||
    error("Adaptation needs coarsenBelow <= refineAbove, got ", ad.coarsenBelow,
          " and ", ad.refineAbove, ": the two are a hysteresis band, and inverting ",
          "them makes every cell both refine and coarsen.")
  ad.bufferLayers >= 0 || error("Adaptation needs bufferLayers >= 0")
  ad.interval >= 1     || error("Adaptation needs interval >= 1")
  _checkCriterion(ad.criterion, ad)
  return
end

# Additional checks for criteria that need more than the basic threshold rule.
_checkCriterion(::RefinementCriterion, ::Adaptation) = nothing

_checkCriterion(crit::MaxCriterion, ad::Adaptation) =
  foreach(c -> _checkCriterion(c, ad), crit.criteria)

# Geometry refinement must not oscillate between two levels.
function _checkCriterion(crit::GeometryCriterion, ad::Adaptation)
  ad.coarsenBelow <= 0.5 * ad.refineAbove ||
    error("GeometryCriterion needs coarsenBelow <= refineAbove/2, got ",
          ad.coarsenBelow, " and ", ad.refineAbove, ". Its indicator is measured ",
          "in the cell's own width, so coarsening a cell doubles the cell's own ",
          "score: with a narrower band than this a cell coarsens, comes back ",
          "above refineAbove, refines, and oscillates for ever.")
  return
end

# Mesh decision.
# The indicator exchange, buffer growth and 2:1 balance are collective steps.
# Each rank updates its owned cells, exchanges the result, and repeats. This
# Jacobi ordering keeps the result independent of local visit order and rank
# count. Coarsening is handled in complete sibling groups by the partitioner.

# Convert indicators to flags, then grow the refined set by the buffer.
# 'ind' must already be up to date on halo cells.
function _regridFlags(ind, grid::OctreeGrid, ad::Adaptation, ws)
  n     = grid.nInteriorCells
  flags = fill(KEEP, n)

  for c = 1:n
    if ind[c] > ad.refineAbove
      flags[c] = REFINE
    elseif ind[c] < ad.coarsenBelow
      flags[c] = COARSEN
    end
  end

  ad.bufferLayers == 0 && return flags

  # Use an integer 0/1 field for the halo exchange. Build each layer from the
  # previous layer so it does not grow more than one cell per pass.
  #
  # Pull from adjacent cells rather than pushing to the raw stencil. A rank
  # is guaranteed the stencils of its own cells only.
  #
  # The buffer follows owned cells. Covered cells are handled by 2:1 balance.
  isRef = Int64[flags[c] === REFINE ? 1 : 0 for c = 1:n]

  for _ = 1:ad.bufferLayers
    grown = copy(isRef)
    for c = 1:n
      (isOwned(grid, c) && isRef[c] == 0) || continue
      for nbr in stencil(grid, c, WideNeighbours())
        if isRef[nbr] == 1 && cellsAdjacent(grid, c, nbr)
          grown[c] = 1
          break
        end
      end
    end
    isRef = grown
    exchangeHalo!(grid, isRef, ws, SerialExec())
  end

  for c = 1:n
    isRef[c] == 1 && (flags[c] = REFINE)
  end
  return flags
end

# Check whether c:c+2^D-1 is a complete sibling group.
# Morton order makes the children consecutive, and 'siblingAligned' makes the
# complete group available on one rank.
function _isSiblingGroup(grid::OctreeGrid{D}, c::Int, level::Int,
                         ijk::NTuple{D,Int64}) where {D}
  parent = ntuple(d -> ijk[d] >> 1, Val(D))
  for k = 0 : (1 << D) - 1
    cc = c + k
    Int(grid.cellLevel[cc]) == level || return false
    child = octreeChild(parent, k, Val(D))
    for d = 1:D
      grid.cellIJK[cc,d] == child[d] || return false
    end
  end
  return true
end

# Convert flags to a target level for each old cell. A regrid changes a cell by
# at most one level, so the target is its current level or one of its neighbours.
# The target field lets 2:1 balance use the old grid's face adjacency.
#
# Only owned leaves are decided. Halo cells keep their level until exchange.
#
# A covered cell still represents a leaf in the mesh, so it needs a target
# level even though its indicator is zero.
#
# 'groupFirst[c]' identifies a coarsening group. Balance must raise the whole
# group because it represents one leaf.
function _targetLevels(grid::OctreeGrid{D}, flags, ad::Adaptation) where {D}
  n  = grid.nInteriorCells
  nc = 1 << D

  t          = Int64[Int64(grid.cellLevel[c]) for c = 1:n]
  groupFirst = zeros(Int64, n)

  nRefined   = 0
  nCoarsened = 0

  c = 1
  while c <= n
    if !_ownsLeaf(grid, c)
      c += 1
      continue
    end

    level = Int(grid.cellLevel[c])
    ijk   = ntuple(d -> grid.cellIJK[c,d], Val(D))

    if flags[c] === COARSEN && level > ad.minLevel && c + nc - 1 <= n &&
         _isSiblingGroup(grid, c, level, ijk) &&
         all(k -> flags[c+k] === COARSEN && _ownsLeaf(grid, c+k), 0 : nc-1)
      # All siblings must agree, and the partitioner keeps the group together.
      for k = 0 : nc - 1
        t[c+k]          = level - 1
        groupFirst[c+k] = c
      end
      nCoarsened += 1
      c += nc
      continue
    end

    if flags[c] === REFINE && level < ad.maxLevel
      t[c] = level + 1
      nRefined += 1
    end
    c += 1
  end

  return t, groupFirst, nRefined, nCoarsened
end

# Enforce 2:1 balance on the target levels. Each Jacobi sweep raises cells that
# are too coarse, exchanges the target field, and stops only after all ranks
# agree. A coarsened sibling group is raised as one unit.
function _balanceTargets!(t::Vector{Int64}, groupFirst::Vector{Int64},
                          grid::OctreeGrid{D}, ws) where {D}
  n  = grid.nInteriorCells
  nc = 1 << D

  nAdded = 0
  nSweep = 0
  raise  = falses(n)

  while true
    fill!(raise, false)

    for c = 1:n
      _ownsLeaf(grid, c) || continue
      for i = 1:nCellFaces(grid, c)
        nbr, _, _ = cellFaceGeom(grid, c, i)
        # Ghost cells are boundary conditions, not leaves. Covered cells are
        # still leaves and participate in the grading.
        _isLeaf(grid, nbr) || continue
        if t[nbr] > t[c] + 1
          raise[c] = true
          break
        end
      end
    end

    # Raise coarsened groups as units after the first sweep.
    for c = 1:n
      (raise[c] && groupFirst[c] != 0) || continue
      for k = 0 : nc - 1
        raise[groupFirst[c] + k] = true
      end
    end

    globalOr(grid, any(raise)) || return (nAdded, nSweep)

    for c = 1:n
      raise[c] || continue
      # Count one split per group or ordinary cell.
      (groupFirst[c] == 0 || groupFirst[c] == c) && (nAdded += nc - 1)
      t[c] += 1
      groupFirst[c] = 0
    end

    nSweep += 1
    exchangeHalo!(grid, t, ws, SerialExec())
  end
end

# Build the leaf set described by the target levels. Morton order already puts
# children and coarsened groups in the required order.
#
# 'owned' marks this rank's share. Coarsened groups are wholly owned.
function _leavesFromTargets(grid::OctreeGrid{D}, t::AbstractVector) where {D}
  n      = grid.nInteriorCells
  nc     = 1 << D
  leaves = Tuple{Int64,NTuple{D,Int64}}[]
  owned  = Bool[]
  sizehint!(leaves, n)

  for c = 1:n
    level = Int(grid.cellLevel[c])
    ijk   = ntuple(d -> grid.cellIJK[c,d], Val(D))
    mine  = _ownsLeaf(grid, c)

    if t[c] == level + 1
      for i = 0 : nc - 1
        push!(leaves, (Int64(level + 1), octreeChild(ijk, i, Val(D))))
        push!(owned, mine)
      end
    elseif t[c] == level
      push!(leaves, (Int64(level), ijk))
      push!(owned, mine)
    elseif t[c] == level - 1
      # Emit one parent for the whole group; its members are consecutive.
      parent = (Int64(level - 1), ntuple(d -> ijk[d] >> 1, Val(D)))
      if isempty(leaves) || leaves[end] != parent
        push!(leaves, parent)
        push!(owned, mine)
      end
    else
      error("internal error: cell ", c, " at level ", level,
            " has target level ", t[c])
    end
  end

  return leaves, owned
end

# Check whether the leaf set is unchanged. Both sets are Morton ordered.
function _sameLeaves(grid::OctreeGrid{D}, leaves) where {D}
  length(leaves) == grid.nInteriorCells || return false
  for (c, (l, ijk)) in enumerate(leaves)
    grid.cellLevel[c] == l || return false
    for d = 1:D
      grid.cellIJK[c,d] == ijk[d] || return false
    end
  end
  return true
end


# Conservative remap.
# A new cell is copied from one old cell, prolonged from a coarser cell, or
# volume-averaged from finer cells. All three cases conserve the solution.
# The remap works directly with leaf coordinates so serial and decomposed
# paths use the same cell lookup.
function _remapCells!(Unew::AbstractMatrix, Uold::AbstractMatrix, old::OctreeGrid{D},
                      newLevel::AbstractVector, newIJK::AbstractMatrix,
                      nNew::Integer, slope) where {D}
  nv = size(Uold, 2)

  leafOf = Dict{Int64,Int64}()
  for c = 1:old.nInteriorCells
    ijk = ntuple(d -> old.cellIJK[c,d], Val(D))
    leafOf[_leafKey(ijk, Int(old.cellLevel[c]), Val(D))] = Int64(c)
  end

  buf = Int64[]
  vol = Float64[]
  for c = 1:nNew
    ijk   = ntuple(d -> newIJK[c,d], Val(D))
    level = Int(newLevel[c])

    empty!(buf)
    _leavesCovering!(buf, leafOf, ijk, level, old.maxLevel, Val(D))
    isempty(buf) && error("internal error: no old leaf covers new cell ", c,
                          " at level ", level)

    if length(buf) == 1
      o = buf[1]
      Int(old.cellLevel[o]) <= level ||
        error("internal error: a single covering leaf must be same-level or coarser")

      if slope === nothing || Int(old.cellLevel[o]) == level
        # Copy unchanged cells and piecewise-constant prolongation.
        for k = 1:nv
          Unew[c,k] = Uold[o,k]
        end
      else
        # Evaluate the limited reconstruction at the new cell centre.
        dx = leafCentroid(old, level, ijk) - cellCentroid(old, o)
        for k = 1:nv
          d = zero(eltype(Unew))
          for j = 1:D
            d += slope[o,k,j] * dx[j]
          end
          Unew[c,k] = Uold[o,k] + d
        end
      end
    else
      # Add corrections to the first covering value so a uniform state remains
      # bit-identical instead of forming a bare weighted mean.
      o0   = buf[1]
      vTot = 0.0
      resize!(vol, length(buf))
      for (i, o) in enumerate(buf)
        vol[i] = cellVolume(old, o)
        vTot  += vol[i]
      end
      # A cell wholly inside the body has zero fluid volume. Use uncut volumes
      # to avoid 0/0; the value is not used by the solver.
      if vTot == 0.0
        for (i, o) in enumerate(buf)
          vol[i] = cellVolumeUncut(old, o)
          vTot  += vol[i]
        end
      end
      for k = 1:nv
        acc = zero(eltype(Unew))
        for (i, o) in enumerate(buf)
          acc += (Uold[o,k] - Uold[o0,k]) * vol[i]
        end
        Unew[c,k] = Uold[o0,k] + acc / vTot
      end
    end
  end

  return
end

# Seed ghosts until updateState! applies the boundary conditions.
function _seedGhosts!(U::AbstractMatrix, grid::OctreeGrid)
  for group in values(grid.boundaryGroup), ib = 1:group.nf
    g, b = group.gcell[ib], group.bcell[ib]
    for k in axes(U, 2)
      U[g,k] = U[b,k]
    end
  end
  return
end

# Remap onto the complete new grid, including seeded ghosts.
function _remapConserved(Uold::AbstractMatrix, old::OctreeGrid{D},
                         new::OctreeGrid{D}, pro::Prolongation, together = ()) where {D}
  # Preserve the array type because this becomes 'data.U'.
  Unew = zerosLike(Uold, new.nCells, size(Uold, 2))

  slope = _prolongationSlopes(pro, Uold, old, together)   # nothing for PiecewiseConstant

  # A copy across a periodic side is left to the halo exchange that follows.
  _remapCells!(Unew, Uold, old, new.cellLevel, new.cellIJK, _nRootLeaves(new), slope)
  _seedGhosts!(Unew, new)
  return Unew
end

# Remap onto a leaf list for repartitioning. There are no ghosts, and every
# covering old leaf is local by construction.
function _remapToLeaves(Uold::AbstractMatrix, old::OctreeGrid{D},
                        leaves::Vector{Tuple{Int64,NTuple{D,Int64}}},
                        pro::Prolongation, together = ()) where {D}
  n     = length(leaves)
  Umid  = zerosLike(Uold, n, size(Uold, 2))          # the migration's send side
  level = Int64[l for (l, _) in leaves]
  ijk   = Matrix{Int64}(undef, n, D)
  for (c, (_, x)) in enumerate(leaves), d = 1:D
    ijk[c,d] = x[d]
  end

  slope = _prolongationSlopes(pro, Uold, old, together)

  _remapCells!(Umid, Uold, old, level, ijk, n, slope)
  return Umid
end


# Replace the grid in place.

# Carry boundary conditions to the rebuilt groups by name. Conditions with
# mesh-specific geometry, such as 'GhostCellWall', cannot survive a regrid.
function _adoptBoundaryConditions!(new::OctreeGrid, old::OctreeGrid)
  for (name, group) in new.boundaryGroup
    haskey(old.boundaryGroup, name) ||
      error("the rebuilt octree has a boundary group :", name,
            " that the old grid does not")
    bc = old.boundaryGroup[name].boundaryCondition
    survivesRegrid(bc) ||
      error("regrid!: the boundary condition on group :", name, " is a ",
            typeof(bc), ", which caches per-face geometry of the mesh it was ",
            "built on and cannot be carried across a rebuild. Cut cells are ",
            "the adaptive embedded-boundary path; GhostCellWall is ",
            "for a static mesh.")
    setBoundaryCondition!(group, bc)
  end
  return
end



# Regrid the solution and mesh in place.

# The regrid reads the solution one element at a time -- the criterion, the
# prolongation's slopes and the remap alike -- and that is host-side by design.
# So on a backend whose storage the host cannot index, its passes read
# a COPY: a criterion reads 'U' or 'V', and the decision's exchanges take their
# buffers from a host arena, and nothing else of a 'DataStruct' is touched
# before the new arrays are built. Going back needs no copy of its own, the new
# array reaching the solution through 'data.U''s own typed field, which
# converts.
hostSolution(data, grid) = data.U isa Array ? data :
  (U = Array(data.U), V = Array(data.V),
   ws = hostArena(data.ws, grid.partition.neighbour, size(data.U, 2)))

# The arena a host-side exchange of 'ncols' columns with 'nbrs' takes its
# buffers from: the run's where the host can index it, otherwise one on the
# host that holds every send and receive buffer at once, as an MPI exchange
# takes them.
function hostArena(ws, nbrs, ncols)
  hostBacked(ws.data) && return ws
  return Workspace(ncols * sum(n -> nSend(n) + nRecv(n), nbrs; init = 0);
                   T = eltype(ws.data))
end

# regrid!(data, grid, run, adaptation; time): the integrator's 'regrid!' on the
# parts of a run. It decides the new leaf set ('_regridLeaves'), builds the
# mesh, remaps conservatively, resizes the solution arrays and the workspace,
# swaps the grid's mesh and lets the scheme's cache rebuild what it keeps
# ('remapSchemeState!'). The remap is conservative whatever the prolongation,
# which only distributes a parent's content among its children. A decomposed
# grid is repartitioned by an equal split of the new Morton curve
# ('_regridRepartition!').
function regrid!(data, grid::OctreeGrid{D}, run, ad::Adaptation; time = 0.0) where {D}
  host = hostSolution(data, grid)

  # Update U's halo before the prolongation reads its least-squares stencil.
  # Leave V unchanged so criteria see the same field as in the serial path.
  exchangeHalo!(grid, host.U, host.ws, SerialExec())

  leaves, owned, st = _regridLeaves(host, grid, run, ad)

  # All ranks must take the same unchanged-mesh branch before the rebuild's
  # collectives. 'globalAnd' makes that decision rank-independent.
  nOwned = count(c -> isOwned(grid, c), 1:grid.nInteriorCells)
  if globalAnd(grid, _sameLeaves(grid, leaves))
    return (changed = false, nCells = globalSum(grid, nOwned), nRefined = 0,
            nCoarsened = 0, nBalance = 0, nSweeps = 0, nMoved = 0)
  end

  if nRanks(grid) == 1
    _regridToLeaves!(data, grid, run, leaves; time = time,
                     prolongation = ad.prolongation, Uold = host.U)
    nCells, nMoved = grid.nInteriorCells, 0
  else
    rp = _regridRepartition!(data, grid, run, leaves, owned; time = time,
                             prolongation = ad.prolongation, Uold = host.U)
    nCells, nMoved = rp.nCells, rp.nMoved
  end
  remapSchemeState!(data.cache, data, grid, run)

  return (changed = true, nCells = nCells, nRefined = st.nRefined,
          nCoarsened = st.nCoarsened, nBalance = st.nBalance,
          nSweeps = st.nSweeps, nMoved = nMoved)
end

# Decide the new mesh: indicator, thresholds, buffer, target levels, balance
# and leaf set. The returned leaf set is independent of the rank count.
#
# Keep the decision separate from the rebuild so tests can compare leaf sets
# directly. Counts are reduced as integers and are rank-independent.
function _regridLeaves(data, grid::OctreeGrid{D}, run, ad::Adaptation) where {D}
  _checkAdaptation(ad, grid)
  ws = data.ws

  ind = zeros(Float64, grid.nInteriorCells)
  refinementIndicator!(ad.criterion, ind, data, grid, run)

  # Covered cells contain no solution, so let them coarsen with the grading.
  # 'GeometryCriterion' requests refinement at the cut cells themselves.
  if grid.recipe !== nothing
    for c = 1:grid.nInteriorCells
      isCoveredCell(grid.cut, c) && (ind[c] = 0.0)
    end
  end
  # Criteria are evaluated only on owned cells; exchange the result afterward.
  exchangeHalo!(grid, ind, ws, SerialExec())

  flags = _regridFlags(ind, grid, ad, ws)

  t, groupFirst, nRefined, nCoarsened = _targetLevels(grid, flags, ad)
  exchangeHalo!(grid, t, ws, SerialExec())
  nBalance, nSweeps = _balanceTargets!(t, groupFirst, grid, ws)

  leaves, owned = _leavesFromTargets(grid, t)

  return leaves, owned, (nRefined   = globalSum(grid, nRefined),
                         nCoarsened = globalSum(grid, nCoarsened),
                         nBalance   = globalSum(grid, nBalance),
                         nSweeps    = nSweeps)
end

# Rebuild and remap for a chosen leaf set. Keeping this separate lets tests
# distinguish remap errors from criterion errors.
function _regridToLeaves!(data, grid::OctreeGrid{D}, run,
                          leaves::Vector{Tuple{Int64,NTuple{D,Int64}}};
                          time = 0.0,
                          prolongation::Prolongation = LimitedLinear(),
                          Uold = data.U) where {D}

  oldExtent = max(grid.nCells, grid.nFaces)

  # Build the new grid first, with the body, so the remap knows its ghost count
  # and restricts by the fluid volumes 'cellVolume' returns. A periodic tree is
  # its new leaves' one-rank piece, its copies found again.
  new = if any(grid.periodic)
    roots = [lf for lf in leaves if _inRoot(lf[2], lf[1])]
    tree  = buildOctree(Val(D), roots, Int(grid.maxLevel), grid.x0, grid.x1)
    partitionedOctreeGrid(tree, zeros(Int64, length(roots)), 0;
                          haloDepth = Int(grid.partition.haloDepth), comm = grid.partition.comm,
                          nRanks = 1, recipe = grid.recipe, periodic = Tuple(grid.periodic))
  else
    buildOctree(Val(D), leaves, Int(grid.maxLevel), grid.x0, grid.x1; recipe = grid.recipe)
  end

  _adoptBoundaryConditions!(new, grid)

  # Keep the original communication settings, including the one-rank
  # decomposed-grid case.
  new.partition.comm      = grid.partition.comm
  new.partition.rank      = grid.partition.rank
  new.partition.nRanks    = grid.partition.nRanks
  new.partition.haloDepth = grid.partition.haloDepth

  Unew = _remapConserved(Uold, grid, new, prolongation, limitedTogether(run.physics))

  adoptDomain!(grid, new)
  _replaceSolutionArrays!(data, grid, Unew)
  _growArena!(data.ws, oldExtent, max(grid.nCells, grid.nFaces))

  # Finish by updating primitives and applying boundary conditions.
  updateState!(grid, data.U, data.V, time, physicsAt(run.physics, data.cache), data.ws, run.exec)

  return
end

# Replace the solution arrays. Use 'similar' to preserve the array type,
# including device arrays. 'Unew' is the host-side remap's own array, so
# 'data.V' -- still the old one, and still in the solution's storage -- is what
# says where it belongs.
function _replaceSolutionArrays!(data, grid::OctreeGrid, Unew::AbstractMatrix)
  nc = grid.nCells
  data.U = storeLike(data.V, Unew)
  data.V = similar(data.V, nc, size(data.V, 2))
  return
end

# Grow the arena in proportion to the largest cell or face count.
# Do not shrink it; released memory is not worth the cost of resizing.
function _growArena!(ws, oldExtent::Integer, newExtent::Integer)
  newExtent > oldExtent || return
  growWorkspace!(ws, ceil(Int, length(ws.data) * (newExtent / oldExtent)))
  return
end


# Repartition the rebuilt mesh.
# Each rank remaps the leaves inside its old cells, gathers the new leaf set,
# then exchanges the values that moved to another owner. The temporary global
# tree supplies the new Morton partition and is discarded before returning.
function _gatherLeaves(grid::OctreeGrid{D},
                       mine::Vector{Tuple{Int64,NTuple{D,Int64}}}) where {D}
  nR = Int(nRanks(grid))
  if nR == 1
    return copy(mine), zeros(Int64, length(mine))
  end

  counts = allGather(grid, length(mine))
  nmax   = maximum(counts)
  w      = 1 + D

  flat = zeros(Int64, w * nmax)
  for (i, (l, ijk)) in enumerate(mine)
    flat[(i-1)*w + 1] = l
    for d = 1:D
      flat[(i-1)*w + 1 + d] = ijk[d]
    end
  end
  parts = allGather(grid, flat)

  leaves   = Tuple{Int64,NTuple{D,Int64}}[]
  producer = Int64[]
  sizehint!(leaves, sum(counts))
  for r = 1:nR
    p = parts[r]
    for i = 1:counts[r]
      o = (i-1)*w
      push!(leaves, (p[o+1], ntuple(d -> p[o+1+d], Val(D))))
      push!(producer, Int64(r - 1))
    end
  end

  maxLevel = Int(grid.maxLevel)
  keys_ = [octreeSortKey(mortonEncode(SmallVec(ijk), Int(l)), l, maxLevel, Val(D))
           for (l, ijk) in leaves]
  if !issorted(keys_)
    p        = sortperm(keys_)
    leaves   = leaves[p]
    producer = producer[p]
    keys_    = keys_[p]
  end

  # Duplicate leaves indicate overlapping ownership; fail before building.
  for i = 2:length(keys_)
    keys_[i] == keys_[i-1] &&
      error("internal error: the gathered leaf set contains cell ", leaves[i],
            " twice; the ranks' owned sets overlap")
  end

  return leaves, producer
end

# Build the send and receive lists for migration.
#
# Both sides use global leaf order, so send and receive lists agree without a
# separate handshake.
#
# 'myG' locates this rank's rows in the global order. 'localOf' maps a global
# leaf to a cell in the new local mesh. Rows that stay local are returned in
# 'keep'.
function _migrationLists(nR::Int, rank::Int, myG::Vector{Int64}, localOf::Vector{Int64},
                         producer::Vector{Int64}, newOwner::AbstractVector)
  send = [Int64[] for _ = 1:nR]
  recv = [Int64[] for _ = 1:nR]
  keep = Tuple{Int64,Int64}[]

  for (i, g) in enumerate(myG)
    s = Int(newOwner[g])
    if s == rank
      push!(keep, (Int64(i), localOf[g]))
    else
      push!(send[s+1], Int64(i))
    end
  end

  for g in eachindex(producer)
    (Int(newOwner[g]) == rank && Int(producer[g]) != rank) || continue
    push!(recv[Int(producer[g])+1], localOf[g])
  end

  nbrs = HaloNeighbour[]
  for s = 0:nR-1
    s == rank && continue
    (isempty(send[s+1]) && isempty(recv[s+1])) && continue
    push!(nbrs, HaloNeighbour(Int64(s), send[s+1], recv[s+1]))
  end
  return nbrs, keep
end

# Rebuild and repartition a decomposed mesh.
function _regridRepartition!(data, grid::OctreeGrid{D}, run,
                             leaves::Vector{Tuple{Int64,NTuple{D,Int64}}},
                             owned::AbstractVector{Bool};
                             time = 0.0,
                             prolongation::Prolongation = LimitedLinear(),
                             Uold = data.U) where {D}
  part      = grid.partition
  nR        = Int(part.nRanks)
  rank      = Int(part.rank)
  oldExtent = max(grid.nCells, grid.nFaces)
  nv        = size(Uold, 2)

  # Remap the new leaves inside this rank's old cells.
  #
  # A halo cell's leaves are computed by its owner, which has the complete
  # stencil needed by limited-linear prolongation.
  mine = leaves[owned]
  Umid = _remapToLeaves(Uold, grid, mine, prolongation, limitedTogether(run.physics))

  # Build the complete new mesh to compute its partition.
  gLeaves, producer = _gatherLeaves(grid, mine)
  tree     = buildOctree(Val(D), gLeaves, Int(grid.maxLevel), grid.x0, grid.x1)
  newOwner = mortonPartition(tree, nR)

  # Every rank has the owner array, so no additional collective is needed.
  # Sibling alignment prevents the split from dividing a coarsened group.
  perRank = zeros(Int, nR)
  for o in newOwner
    perRank[Int(o) + 1] += 1
  end
  for s = 0:nR-1
    perRank[s+1] > 0 ||
      error("the repartition would leave rank ", s, " with no cells: the new mesh has ",
            length(gLeaves), " cells over ", nR, " ranks, and the Morton split is ",
            "aligned to groups of 2^D siblings, which a mesh this coarse ",
            "cannot be cut this finely. Raise minLevel, or use fewer ranks.")
  end

  # The new piece, with the body.
  new = partitionedOctreeGrid(tree, newOwner, rank; haloDepth = Int(part.haloDepth),
                              comm = part.comm, nRanks = nR, recipe = grid.recipe,
                              periodic = Tuple(grid.periodic))

  _adoptBoundaryConditions!(new, grid)

  # Move values to their new owners.
  #
  # 'myG' is this rank's part of the gathered leaf order and matches 'mine'.
  myG = [Int64(g) for g in eachindex(producer) if Int(producer[g]) == rank]
  length(myG) == length(mine) ||
    error("internal error: the gather returned ", length(myG), " leaves for rank ",
          rank, " which produced ", length(mine))

  # Map global leaves to local cells through their shared Morton identity; a
  # copy across a periodic side shares its leaf's and is not the leaf's place.
  gidOf = Dict{Int64,Int64}()
  for g = 1:tree.nInteriorCells
    gidOf[Int64(domainCellId(tree, g))] = Int64(g)
  end
  localOf = zeros(Int64, tree.nInteriorCells)
  for c = 1:_nRootLeaves(new)
    g = get(gidOf, Int64(globalCellId(new, c)), 0)
    g == 0 && error("internal error: cell ", c, " of the new piece is not a leaf ",
                    "of the tree it was cut from")
    localOf[g] = Int64(c)
  end

  nbrs, keep = _migrationLists(nR, rank, myG, localOf, producer, newOwner)

  Unew = zerosLike(Uold, new.nCells, nv)             # receive side

  # Grow the arena before the exchange takes its buffers.
  _growArena!(data.ws, oldExtent, max(new.nCells, new.nFaces))

  for (i, c) in keep
    for k = 1:nv
      Unew[c,k] = Umid[i,k]
    end
  end

  # Ranks with nothing to move still enter the collective exchange.
  nR > 1 && exchangeCells!(part.comm, nbrs, Umid, Unew, hostArena(data.ws, nbrs, nv),
                           SerialExec())

  _seedGhosts!(Unew, new)

  # Adopt the new piece in the grid held by the caller.
  adoptDomain!(grid, new)
  _replaceSolutionArrays!(data, grid, Unew)

  # updateState!'s exchange fills the halo cells.
  updateState!(grid, data.U, data.V, time, physicsAt(run.physics, data.cache), data.ws, run.exec)

  return (nCells = length(gLeaves), nMoved = globalSum(grid, sum(nSend(n) for n in nbrs; init = 0)))
end
